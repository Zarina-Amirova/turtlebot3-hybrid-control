#!/usr/bin/env python3
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from trajectory_tracking_env import TurtleBot3Env


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "compare"],
        help="train — обучение модели; compare — сравнение PID, PPO и PID+PPO.",
    )

    # Общие параметры
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")

    # Параметры обучения
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n_envs", type=int, default=8)

    p.add_argument("--log_root", type=str, default="logs")
    p.add_argument("--tb_log", type=str, default="tb")
    p.add_argument("--checkpoint_freq", type=int, default=100_000)
    p.add_argument("--eval_freq", type=int, default=20_000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--save_best_dir", type=str, default="best_model")

    p.add_argument(
        "--controller_mode",
        type=str,
        default="hybrid",
        choices=["pid", "ppo", "hybrid"],
        help="Какой контроллер обучать в режиме train.",
    )

    p.add_argument("--eval_difficulty", type=float, default=1.0)

    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--resume_total_timesteps", type=int, default=None)

    p.add_argument(
        "--start_method",
        type=str,
        default=None,
        choices=["fork", "spawn", "forkserver"],
        help="Метод запуска SubprocVecEnv. Обычно можно не указывать.",
    )

    # Параметры сравнения
    p.add_argument(
        "--pid",
        action="store_true",
        help="Добавить в compare обычный PID без обучения.",
    )
    p.add_argument(
        "--ppo_model",
        type=str,
        default=None,
        help="Путь к .zip модели PPO или к папке логов PPO.",
    )
    p.add_argument(
        "--hybrid_model",
        type=str,
        default=None,
        help="Путь к .zip модели PID+PPO или к папке логов hybrid.",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Количество эпизодов для compare.",
    )
    p.add_argument(
        "--compare_seed",
        type=int,
        default=10_000,
        help="Начальный seed для одинаковых тестовых траекторий.",
    )
    p.add_argument(
        "--compare_out",
        type=str,
        default="comparison_results",
        help="Папка для CSV-результатов compare.",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Использовать deterministic=True при model.predict() в compare.",
    )

    return p.parse_args()


# ============================================================
# CALLBACK: TRAINING PROGRESS
# ============================================================

class TrainingProgressCallback(BaseCallback):
    """
    Передаёт прогресс обучения внутрь среды.

    ВАЖНО:
    старый вариант через self.training_env.envs работает для DummyVecEnv,
    но не работает корректно для SubprocVecEnv при n_envs > 1.

    Новый вариант:
        1) env_method('set_training_progress', progress)
        2) set_attr('training_progress', progress) как дополнительная страховка

    Поэтому curriculum и adaptive penalties теперь обновляются и в subprocess-средах.
    """

    def __init__(self, total_timesteps: int, update_every_calls: int = 64, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = int(total_timesteps)
        self.update_every_calls = int(update_every_calls)

    def _calc_progress(self) -> float:
        global_steps = int(getattr(self.model, "num_timesteps", self.num_timesteps))
        return float(np.clip(global_steps / max(1, self.total_timesteps), 0.0, 1.0))

    def _push_progress(self) -> None:
        progress = self._calc_progress()

        ok = False

        try:
            self.training_env.env_method("set_training_progress", progress)
            ok = True
        except Exception:
            ok = False

        try:
            self.training_env.set_attr("training_progress", progress)
            ok = True
        except Exception:
            pass

        if self.verbose and not ok:
            print("[TrainingProgressCallback] Warning: could not push training_progress")

    def _on_training_start(self) -> None:
        self._push_progress()

    def _on_rollout_start(self) -> None:
        self._push_progress()

    def _on_step(self) -> bool:
        if self.n_calls % self.update_every_calls == 0:
            self._push_progress()
        return True


# ============================================================
# ENV FACTORY
# ============================================================

def make_env(rank, seed=0, eval_mode=False, controller_mode="hybrid", eval_difficulty=1.0):
    def _init():
        env = TurtleBot3Env(
            eval_mode=eval_mode,
            controller_mode=controller_mode,
            eval_difficulty=eval_difficulty,
        )

        env = Monitor(
            env,
            info_keywords=(
                "is_success",
                "success",
                "collision",
                "timeout",
                "cte",
                "d_cte",
                "heading_err",
                "progress",
                "delta_progress",
                "goal_dist",
                "track_following_score",
                "mean_track_following_score",
                "step_count",
                "backward",
                "adaptive_factor",
                "pid_av",
                "pid_aw",
            ),
        )

        env.reset(seed=seed + rank)
        return env

    return _init


# ============================================================
# PATH HELPERS
# ============================================================

def _resolve_resume_path(path_str):
    if not path_str:
        return None

    p = Path(path_str).expanduser()

    if p.is_file():
        return str(p)

    if p.is_dir():
        candidates = sorted(p.rglob("*.zip"), key=lambda x: x.stat().st_mtime)
        if candidates:
            return str(candidates[-1])

    if any(ch in path_str for ch in "*?[]"):
        matches = [Path(x) for x in Path().glob(path_str) if Path(x).is_file()]
        if matches:
            matches.sort(key=lambda x: x.stat().st_mtime)
            return str(matches[-1])

    if Path(str(p) + ".zip").is_file():
        return str(p) + ".zip"

    return str(p)


def _resolve_model_path(path_str):
    """
    Можно передавать:
      1) прямой путь к .zip;
      2) путь к папке запуска logs_.../YYYY-MM-DD_HH-MM-SS;
      3) путь к best_model;
      4) путь к checkpoints;
      5) glob-шаблон.
    """

    if not path_str:
        return None

    p = Path(path_str).expanduser()

    if p.is_file() and p.suffix == ".zip":
        return str(p)

    if any(ch in path_str for ch in "*?[]"):
        matches = [Path(x) for x in Path().glob(path_str) if Path(x).is_file() and Path(x).suffix == ".zip"]
        if matches:
            matches.sort(key=lambda x: x.stat().st_mtime)
            return str(matches[-1])

    if p.is_dir():
        preferred = [
            p / "best_model" / "best_model.zip",
            p / "best_model.zip",
            p / "final_model.zip",
        ]

        for candidate in preferred:
            if candidate.is_file():
                return str(candidate)

        checkpoint_dir = p / "checkpoints"
        if checkpoint_dir.is_dir():
            ckpts = sorted(checkpoint_dir.glob("*.zip"), key=lambda x: x.stat().st_mtime)
            if ckpts:
                return str(ckpts[-1])

        all_zips = sorted(p.rglob("*.zip"), key=lambda x: x.stat().st_mtime)
        if all_zips:
            return str(all_zips[-1])

    if Path(str(p) + ".zip").is_file():
        return str(p) + ".zip"

    raise FileNotFoundError(f"Cannot resolve model path: {path_str}")


def _make_dirs(args):
    run_name = time.strftime("%Y-%m-%d_%H-%M-%S")

    if args.resume_from:
        resume_path = _resolve_resume_path(args.resume_from)

        if resume_path is None or not Path(resume_path).exists():
            raise FileNotFoundError(f"Cannot resolve resume checkpoint: {args.resume_from}")

        resume_path = str(Path(resume_path).resolve())

        if Path(resume_path).parent.name == "checkpoints":
            log_dir = str(Path(resume_path).parent.parent)
        else:
            log_dir = str(Path(resume_path).parent)

        total_target = (
            args.resume_total_timesteps
            if args.resume_total_timesteps is not None
            else args.timesteps
        )
        start_from = resume_path

    else:
        log_dir = os.path.join(args.log_root, run_name)
        total_target = args.timesteps
        start_from = None

    tb_dir = os.path.join(log_dir, args.tb_log)
    ckpt_dir = os.path.join(log_dir, "checkpoints")

    if args.save_best_dir == "best_model":
        best_model_dir = os.path.join(log_dir, "best_model")
    else:
        best_model_dir = args.save_best_dir

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    return log_dir, tb_dir, ckpt_dir, best_model_dir, start_from, int(total_target)


# ============================================================
# TRAINING
# ============================================================

def _make_vec_envs(args, log_dir):
    env_fns = [
        make_env(
            i,
            args.seed,
            eval_mode=False,
            controller_mode=args.controller_mode,
            eval_difficulty=args.eval_difficulty,
        )
        for i in range(args.n_envs)
    ]

    if args.n_envs > 1:
        train_env = SubprocVecEnv(env_fns, start_method=args.start_method)
    else:
        train_env = DummyVecEnv(env_fns)

    train_env = VecMonitor(
        train_env,
        filename=os.path.join(log_dir, "vecmonitor.csv"),
    )

    eval_env = DummyVecEnv([
        make_env(
            10_000,
            args.seed,
            eval_mode=True,
            controller_mode=args.controller_mode,
            eval_difficulty=args.eval_difficulty,
        )
    ])

    eval_env = VecMonitor(
        eval_env,
        filename=os.path.join(log_dir, "eval_vecmonitor.csv"),
    )

    return train_env, eval_env


def _ppo_kwargs(controller_mode: str):
    """
    PPO-настройки под разные режимы.

    pure PPO:
        сложнее, потому что нет PID-поддержки;
        нужны более частые обновления и больше exploration.

    hybrid:
        PID уже создаёт базовое движение;
        PPO обучается остаточной поправке;
        exploration нужен, но меньше, чем в pure PPO.

    pid:
        PID не нужно обучать, но режим оставлен для единого pipeline.
    """

    if controller_mode == "ppo":
        return dict(
            learning_rate=2.5e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.20,
            ent_coef=0.025,
            vf_coef=0.50,
            max_grad_norm=0.50,
            target_kl=0.035,
        )

    if controller_mode == "hybrid":
        return dict(
            learning_rate=3.0e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.20,
            ent_coef=0.015,
            vf_coef=0.50,
            max_grad_norm=0.50,
            target_kl=0.030,
        )

    return dict(
        learning_rate=3.0e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.20,
        ent_coef=0.0,
        vf_coef=0.50,
        max_grad_norm=0.50,
        target_kl=0.030,
    )


def train(args):
    set_random_seed(args.seed)

    log_dir, tb_dir, ckpt_dir, best_model_dir, start_from, total_target = _make_dirs(args)
    train_env, eval_env = _make_vec_envs(args, log_dir)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=log_dir,
        eval_freq=max(args.eval_freq // max(1, args.n_envs), 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )

    ckpt_cb = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // max(1, args.n_envs), 1),
        save_path=ckpt_dir,
        name_prefix=f"ppo_tb3_{args.controller_mode}",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    progress_cb = TrainingProgressCallback(
        total_timesteps=total_target,
        update_every_calls=64,
        verbose=0,
    )

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=torch.nn.Tanh,
    )

    if start_from is not None:
        model = PPO.load(
            start_from,
            env=train_env,
            tensorboard_log=tb_dir,
            device=args.device,
            print_system_info=True,
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_dir,
            verbose=1,
            seed=args.seed,
            device=args.device,
            **_ppo_kwargs(args.controller_mode),
        )

    model.set_env(train_env)

    already_done = int(getattr(model, "num_timesteps", 0))
    remaining = max(0, total_target - already_done) if start_from else total_target

    print("=" * 80)
    print(f"MODE:            train")
    print(f"controller_mode: {args.controller_mode}")
    print(f"log_dir:         {log_dir}")
    print(f"tb_dir:          {tb_dir}")
    print(f"checkpoints:     {ckpt_dir}")
    print(f"best_model_dir:  {best_model_dir}")
    print(f"total_target:    {total_target}")
    print(f"already_done:    {already_done}")
    print(f"remaining:       {remaining}")
    print("=" * 80)

    if remaining == 0:
        print("Nothing to train: target timesteps already reached.")
        model.save(os.path.join(log_dir, "final_model.zip"))
        print("Saved to:", log_dir)
        train_env.close()
        eval_env.close()
        return

    try:
        model.learn(
            total_timesteps=remaining,
            callback=CallbackList([eval_cb, ckpt_cb, progress_cb]),
            tb_log_name=f"ppo_tb3_{args.controller_mode}",
            reset_num_timesteps=False,
        )

        model.save(os.path.join(log_dir, "final_model.zip"))
        print("Saved to:", log_dir)

    finally:
        train_env.close()
        eval_env.close()


# ============================================================
# COMPARISON MODE
# ============================================================

def _evaluate_one_controller(
    name,
    controller_mode,
    model_path,
    episodes,
    base_seed,
    eval_difficulty,
    deterministic,
    device,
):
    if controller_mode not in ("pid", "ppo", "hybrid"):
        raise ValueError(f"Unknown controller_mode: {controller_mode}")

    model = None

    if controller_mode in ("ppo", "hybrid"):
        if model_path is None:
            raise ValueError(f"model_path is required for {controller_mode}")

        resolved_model_path = _resolve_model_path(model_path)

        print(f"[compare] {name}: loading model from {resolved_model_path}")

        model = PPO.load(
            resolved_model_path,
            device=device,
        )
    else:
        resolved_model_path = "PID_NO_MODEL"

    env = TurtleBot3Env(
        eval_mode=True,
        controller_mode=controller_mode,
        eval_difficulty=eval_difficulty,
    )

    episode_rows = []

    for ep in range(episodes):
        seed = base_seed + ep

        # Одинаковые типы траекторий для всех контроллеров.
        # 0 — spline, 1 — polyline, 2 — spline с возможным сложным участком.
        mode = ep % 3

        obs, _ = env.reset(
            seed=seed,
            options={
                "difficulty": eval_difficulty,
                "mode": mode,
            },
        )

        done = False
        ep_reward = 0.0
        steps = 0

        cte_values = []
        heading_values = []
        track_values = []

        last_info = {}

        while not done:
            if controller_mode == "pid":
                action = np.zeros(2, dtype=np.float32)
            else:
                action, _ = model.predict(
                    obs,
                    deterministic=deterministic,
                )

            obs, reward, terminated, truncated, info = env.step(action)

            done = bool(terminated or truncated)
            ep_reward += float(reward)
            steps += 1

            cte_values.append(abs(float(info.get("cte", 0.0))))
            heading_values.append(abs(float(info.get("heading_err", 0.0))))
            track_values.append(float(info.get("track_following_score", 0.0)))

            last_info = info

        row = {
            "controller": name,
            "controller_mode": controller_mode,
            "model_path": resolved_model_path,
            "episode": ep,
            "seed": seed,
            "track_mode": mode,
            "success": int(bool(last_info.get("is_success", False))),
            "collision": int(bool(last_info.get("collision", False))),
            "timeout": int(bool(last_info.get("timeout", False))),
            "reward": ep_reward,
            "steps": steps,
            "progress": float(last_info.get("progress", 0.0)),
            "goal_dist": float(last_info.get("goal_dist", 0.0)),
            "mean_abs_cte": float(np.mean(cte_values)) if cte_values else 0.0,
            "max_abs_cte": float(np.max(cte_values)) if cte_values else 0.0,
            "mean_abs_heading_err": float(np.mean(heading_values)) if heading_values else 0.0,
            "mean_track_following_score": float(np.mean(track_values)) if track_values else 0.0,
        }

        episode_rows.append(row)

    env.close()

    return episode_rows


def _summarize_episode_rows(rows):
    controllers = sorted(set(row["controller"] for row in rows))

    summary = []

    for controller in controllers:
        subset = [row for row in rows if row["controller"] == controller]

        n = max(1, len(subset))

        success_rate = sum(row["success"] for row in subset) / n
        collision_rate = sum(row["collision"] for row in subset) / n
        timeout_rate = sum(row["timeout"] for row in subset) / n

        summary.append({
            "controller": controller,
            "episodes": n,
            "success_rate": success_rate,
            "collision_rate": collision_rate,
            "timeout_rate": timeout_rate,
            "mean_reward": float(np.mean([row["reward"] for row in subset])),
            "mean_steps": float(np.mean([row["steps"] for row in subset])),
            "mean_progress": float(np.mean([row["progress"] for row in subset])),
            "mean_goal_dist": float(np.mean([row["goal_dist"] for row in subset])),
            "mean_abs_cte": float(np.mean([row["mean_abs_cte"] for row in subset])),
            "max_abs_cte": float(np.mean([row["max_abs_cte"] for row in subset])),
            "mean_abs_heading_err": float(np.mean([row["mean_abs_heading_err"] for row in subset])),
            "mean_track_following_score": float(np.mean([row["mean_track_following_score"] for row in subset])),
        })

    summary.sort(
        key=lambda r: (
            r["success_rate"],
            r["mean_progress"],
            -r["mean_abs_cte"],
            -r["mean_goal_dist"],
        ),
        reverse=True,
    )

    return summary


def _write_csv(path, rows):
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary_table(summary_rows):
    if not summary_rows:
        print("No summary rows.")
        return

    columns = [
        "controller",
        "episodes",
        "success_rate",
        "collision_rate",
        "timeout_rate",
        "mean_reward",
        "mean_steps",
        "mean_progress",
        "mean_goal_dist",
        "mean_abs_cte",
        "mean_abs_heading_err",
        "mean_track_following_score",
    ]

    pretty_rows = []

    for row in summary_rows:
        pretty = {}

        for col in columns:
            value = row[col]

            if isinstance(value, float):
                if "rate" in col:
                    pretty[col] = f"{100.0 * value:.1f}%"
                else:
                    pretty[col] = f"{value:.4f}"
            else:
                pretty[col] = str(value)

        pretty_rows.append(pretty)

    widths = {
        col: max(len(col), max(len(row[col]) for row in pretty_rows))
        for col in columns
    }

    header = " | ".join(col.ljust(widths[col]) for col in columns)
    sep = "-+-".join("-" * widths[col] for col in columns)

    print(header)
    print(sep)

    for row in pretty_rows:
        print(" | ".join(row[col].ljust(widths[col]) for col in columns))


def compare(args):
    os.makedirs(args.compare_out, exist_ok=True)

    controllers = []

    if args.pid:
        controllers.append({
            "name": "PID",
            "controller_mode": "pid",
            "model_path": None,
        })

    if args.ppo_model:
        controllers.append({
            "name": "PPO",
            "controller_mode": "ppo",
            "model_path": args.ppo_model,
        })

    if args.hybrid_model:
        controllers.append({
            "name": "PID+PPO",
            "controller_mode": "hybrid",
            "model_path": args.hybrid_model,
        })

    if not controllers:
        raise ValueError(
            "No controllers selected. Use --pid and/or --ppo_model and/or --hybrid_model."
        )

    print("=" * 80)
    print("MODE: compare")
    print(f"episodes:         {args.episodes}")
    print(f"compare_seed:     {args.compare_seed}")
    print(f"eval_difficulty:  {args.eval_difficulty}")
    print(f"deterministic:    {args.deterministic}")
    print(f"compare_out:      {args.compare_out}")
    print("=" * 80)

    all_episode_rows = []

    for cfg in controllers:
        rows = _evaluate_one_controller(
            name=cfg["name"],
            controller_mode=cfg["controller_mode"],
            model_path=cfg["model_path"],
            episodes=args.episodes,
            base_seed=args.compare_seed,
            eval_difficulty=args.eval_difficulty,
            deterministic=args.deterministic,
            device=args.device,
        )

        all_episode_rows.extend(rows)

    summary_rows = _summarize_episode_rows(all_episode_rows)

    episode_csv = os.path.join(args.compare_out, "compare_episodes.csv")
    summary_csv = os.path.join(args.compare_out, "compare_summary.csv")

    _write_csv(episode_csv, all_episode_rows)
    _write_csv(summary_csv, summary_rows)

    print()
    print("SUMMARY")
    print("=" * 80)
    _print_summary_table(summary_rows)

    print()
    print(f"Saved episode results to: {episode_csv}")
    print(f"Saved summary results to: {summary_csv}")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "compare":
        compare(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()