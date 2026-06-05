"""
evaluate.py — Оценка обученных моделей PPO для TurtleBot3

Сравнивает три варианта:
  A_old  — Сценарий A (Residual PPO+PID), режим point
  A_traj — Сценарий A (Residual PPO+PID), режим trajectory (новый)
  B      — Сценарий B (Pure PPO),          режим trajectory

Использование:
  # Один сценарий:
  python evaluate.py --scenario A_old  --n_episodes 50
  python evaluate.py --scenario A_traj --n_episodes 50
  python evaluate.py --scenario B      --n_episodes 50

  # Все три сразу (таблица сравнения):
  python evaluate.py --scenario all --n_episodes 50

  # Кастомный чекпоинт:
  python evaluate.py --scenario A_traj \
      --checkpoint checkpoints/scenario_A_traj/ppo_best.pth

  # Визуализация (рендер + сохранение кадров):
  python evaluate.py --scenario B --render --n_episodes 5
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sashabot_env import SashabotEnv, V_MAX, W_MAX
from ppo_model import PPOActorCritic
from pid_controller import PIDController

# ── Константы ─────────────────────────────────────────────────────────────────
OBS_DIM = 41
ACT_DIM = 2

# Пути к чекпоинтам по умолчанию
DEFAULT_CHECKPOINTS = {
    "A_old":  "checkpoints/scenario_A/ppo_best.pth",
    "A_traj": "checkpoints/scenario_A_traj/ppo_best.pth",
    "B":      "checkpoints/scenario_B/ppo_best.pth",
}

# Режимы среды для каждого сценария
SCENARIO_ENV_MODE = {
    "A_old":  "point",
    "A_traj": "trajectory",
    "B":      "trajectory",
}

# Сценарий (A или B) для apply_residual_action
SCENARIO_TYPE = {
    "A_old":  "A",
    "A_traj": "A",
    "B":      "B",
}

# Метки для вывода
SCENARIO_LABEL = {
    "A_old":  "A (Point, Residual PPO+PID)",
    "A_traj": "A_traj (Trajectory, Residual PPO+PID)",
    "B":      "B (Trajectory, Pure PPO)",
}


# ── Residual action (Сценарий A) ───────────────────────────────────────────────
def apply_residual_action(ppo_action: np.ndarray,
                          pid: PIDController,
                          env_state: Tuple, env_goal: Tuple) -> np.ndarray:
    dv, dw   = float(ppo_action[0]), float(ppo_action[1])
    v_base, w_base = pid.compute(state=env_state, goal=env_goal)
    v_final  = np.clip(v_base + dv * 0.1,  0.0,   V_MAX)
    w_final  = np.clip(w_base + dw * 0.5, -W_MAX,  W_MAX)
    a_v = float(np.clip(v_final / V_MAX * 2.0 - 1.0, -1.0, 1.0))
    a_w = float(np.clip(w_final / W_MAX,              -1.0, 1.0))
    return np.array([a_v, a_w], dtype=np.float32)


# ── Загрузка модели ────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, device: str) -> PPOActorCritic:
    model = PPOActorCritic(obs_dim=OBS_DIM, act_dim=ACT_DIM).to(device)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Чекпоинт не найден: {checkpoint_path}\n"
            f"Сначала запусти обучение: python train_ppo.py --scenario ..."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        key = next(
            (k for k in ("model_state_dict", "actor_critic_state", "state_dict")
             if k in ckpt),
            None
        )
        state = ckpt[key] if key else ckpt
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()
    step = ckpt.get("step", "?") if isinstance(ckpt, dict) else "?"
    print(f"  Загружен: {checkpoint_path}  (шаг {step:,}" if isinstance(step, int)
          else f"  Загружен: {checkpoint_path}")
    return model


# ── Один эпизод ────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_episode(
    model:      PPOActorCritic,
    env:        SashabotEnv,
    scenario:   str,
    pid:        Optional[PIDController],
    device:     str,
    render:     bool = False,
    seed:       Optional[int] = None,
) -> Dict:
    obs, info = env.reset(seed=seed)
    if pid is not None:
        pid.reset()

    ep_reward    = 0.0
    min_lidar    = 1.0          # нормировано, 1.0 = LIDAR_MAX = далеко
    path_length  = 0.0
    prev_pos     = (env.x, env.y)
    frames       = []

    terminated = truncated = False
    while not (terminated or truncated):
        # Действие
        obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(device)
        action, _, _ = model.get_action(obs_t, deterministic=True)
        if hasattr(action, 'cpu'):
            action = action.squeeze(0).cpu().numpy()
        else:
            action = np.array(action).flatten()

        if scenario in ("A_old", "A_traj") and pid is not None:
            action = apply_residual_action(
                action, pid, (env.x, env.y, env.theta), env.goal
            )

        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward   += reward
        min_lidar    = min(min_lidar, float(obs[:36].min()))
        cur_pos      = (env.x, env.y)
        path_length += float(np.sqrt((cur_pos[0]-prev_pos[0])**2 +
                                     (cur_pos[1]-prev_pos[1])**2))
        prev_pos     = cur_pos

        if render:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

    return {
        "reward":       ep_reward,
        "success":      bool(info.get("success", False)),
        "collision":    bool(info.get("collision", False)),
        "timeout":      truncated and not terminated,
        "steps":        int(info.get("steps", info.get("step_count", 0))),
        "dist_to_goal": float(info.get("dist_to_goal", 0.0)),
        "waypoints_done": int(info.get("waypoint_idx", 0)),
        "n_waypoints":  int(info.get("n_waypoints", 1)),
        "min_lidar":    min_lidar,
        "path_length":  path_length,
        "frames":       frames,
    }


# ── N эпизодов → статистика ────────────────────────────────────────────────────
def evaluate_scenario(
    scenario:    str,
    checkpoint:  Optional[str],
    n_episodes:  int,
    device:      str,
    render:      bool = False,
    seed:        int  = 0,
    verbose:     bool = True,
) -> Dict:
    label    = SCENARIO_LABEL[scenario]
    env_mode = SCENARIO_ENV_MODE[scenario]
    sc_type  = SCENARIO_TYPE[scenario]
    ckpt_path = checkpoint or DEFAULT_CHECKPOINTS[scenario]

    print(f"\n{'='*62}")
    print(f"  Оценка: {label}")
    print(f"  Режим:  {env_mode}  |  Чекпоинт: {ckpt_path}")
    print(f"  Эпизодов: {n_episodes}  |  Устройство: {device}")
    print(f"{'='*62}")

    model = load_model(ckpt_path, device)
    env   = SashabotEnv(mode=env_mode, scenario=sc_type)
    pid   = PIDController() if sc_type == "A" else None

    results = []
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        ep_seed = seed + ep
        res = run_episode(model, env, scenario, pid, device,
                          render=render, seed=ep_seed)
        results.append(res)

        if verbose:
            wp_str = (f"  wp {res['waypoints_done']}/{res['n_waypoints']}"
                      if env_mode == "trajectory" else "")
            status = ("✓" if res["success"] else
                      "✗ coll" if res["collision"] else
                      "⏱ timeout")
            print(
                f"  [{ep:03d}/{n_episodes}]  {status:<10}"
                f"  reward={res['reward']:>8.1f}"
                f"  steps={res['steps']:>4}"
                f"  dist={res['dist_to_goal']:.3f}m"
                f"  lidar_min={res['min_lidar']:.2f}"
                f"{wp_str}"
            )

    elapsed = time.time() - t0
    env.close()

    # Агрегация
    n  = len(results)
    sr = sum(r["success"]   for r in results) / n
    cr = sum(r["collision"] for r in results) / n
    tr = sum(r["timeout"]   for r in results) / n

    stats = {
        "scenario":         scenario,
        "label":            label,
        "n_episodes":       n,
        "success_rate":     sr,
        "collision_rate":   cr,
        "timeout_rate":     tr,
        "mean_reward":      float(np.mean([r["reward"]       for r in results])),
        "std_reward":       float(np.std( [r["reward"]       for r in results])),
        "mean_steps":       float(np.mean([r["steps"]        for r in results])),
        "mean_dist_to_goal":float(np.mean([r["dist_to_goal"] for r in results])),
        "mean_min_lidar":   float(np.mean([r["min_lidar"]    for r in results])),
        "mean_path_length": float(np.mean([r["path_length"]  for r in results])),
        "elapsed_sec":      elapsed,
        "raw":              results,
    }

    # Вывод итогов
    print(f"\n  ── Итоги {label} ──")
    print(f"  Success rate  : {sr*100:>6.1f}%  ({sum(r['success']   for r in results)}/{n})")
    print(f"  Collision rate: {cr*100:>6.1f}%  ({sum(r['collision'] for r in results)}/{n})")
    print(f"  Timeout rate  : {tr*100:>6.1f}%  ({sum(r['timeout']   for r in results)}/{n})")
    print(f"  Mean reward   : {stats['mean_reward']:>8.2f}  ± {stats['std_reward']:.2f}")
    print(f"  Mean steps    : {stats['mean_steps']:>8.1f}")
    print(f"  Dist to goal  : {stats['mean_dist_to_goal']:>8.3f} м")
    print(f"  Min lidar     : {stats['mean_min_lidar']:>8.3f} (норм.)")
    print(f"  Path length   : {stats['mean_path_length']:>8.3f} м")
    print(f"  Время оценки  : {elapsed:.1f} сек")

    return stats


# ── Сравнительная таблица ──────────────────────────────────────────────────────
def print_comparison(all_stats: List[Dict]):
    print("\n" + "="*80)
    print("  СРАВНЕНИЕ СЦЕНАРИЕВ")
    print("="*80)
    header = f"{'Сценарий':<32} {'Success':>8} {'Collision':>10} {'Timeout':>8} {'Reward':>10} {'Steps':>7}"
    print(header)
    print("-"*80)
    for s in all_stats:
        print(
            f"  {s['label']:<30}"
            f"  {s['success_rate']*100:>6.1f}%"
            f"  {s['collision_rate']*100:>8.1f}%"
            f"  {s['timeout_rate']*100:>6.1f}%"
            f"  {s['mean_reward']:>9.1f}"
            f"  {s['mean_steps']:>6.0f}"
        )
    print("="*80)

    # Победитель по success rate
    best = max(all_stats, key=lambda s: s["success_rate"])
    print(f"  Лучший по Success Rate: {best['label']}  ({best['success_rate']*100:.1f}%)")
    print("="*80)


# ── Сохранение результатов ─────────────────────────────────────────────────────
def save_results(all_stats: List[Dict], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    try:
        import pandas as pd
        rows = []
        for s in all_stats:
            rows.append({
                "scenario":      s["scenario"],
                "label":         s["label"],
                "n_episodes":    s["n_episodes"],
                "success_rate":  round(s["success_rate"],  4),
                "collision_rate":round(s["collision_rate"],4),
                "timeout_rate":  round(s["timeout_rate"],  4),
                "mean_reward":   round(s["mean_reward"],   2),
                "std_reward":    round(s["std_reward"],    2),
                "mean_steps":    round(s["mean_steps"],    1),
                "mean_dist_to_goal": round(s["mean_dist_to_goal"], 4),
                "mean_min_lidar":    round(s["mean_min_lidar"],    4),
                "mean_path_length":  round(s["mean_path_length"],  4),
            })
        df = pd.DataFrame(rows)
        path = os.path.join(output_dir, "eval_results.csv")
        df.to_csv(path, index=False)
        print(f"\n  Сохранено: {path}")
    except ImportError:
        print("  [WARN] pandas не установлен — CSV не сохранён")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Оценка PPO моделей для TurtleBot3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--scenario", type=str, default="all",
        choices=["A_old", "A_traj", "B", "all"],
        help="Какой сценарий оценивать (default: all)",
    )
    p.add_argument("--n_episodes", type=int,   default=50,
                   help="Количество оценочных эпизодов (default: 50)")
    p.add_argument("--checkpoint",  type=str,   default=None,
                   help="Путь к чекпоинту (по умолчанию — из DEFAULT_CHECKPOINTS)")
    p.add_argument("--device",      type=str,   default="cpu",
                   choices=["cpu", "cuda"],
                   help="Устройство PyTorch")
    p.add_argument("--seed",        type=int,   default=100,
                   help="Начальный seed (default: 100)")
    p.add_argument("--render",      action="store_true",
                   help="Рендерить эпизоды (медленнее)")
    p.add_argument("--output_dir",  type=str,   default="results/metrics",
                   help="Папка для сохранения CSV (default: results/metrics)")
    p.add_argument("--quiet",       action="store_true",
                   help="Не выводить строки по каждому эпизоду")
    return p.parse_args()


def main():
    args    = parse_args()
    verbose = not args.quiet

    scenarios = (["A_old", "A_traj", "B"]
                 if args.scenario == "all"
                 else [args.scenario])

    # Если один сценарий и задан кастомный чекпоинт
    custom_ckpt = args.checkpoint if len(scenarios) == 1 else None

    all_stats = []
    for sc in scenarios:
        try:
            stats = evaluate_scenario(
                scenario   = sc,
                checkpoint = custom_ckpt,
                n_episodes = args.n_episodes,
                device     = args.device,
                render     = args.render,
                seed       = args.seed,
                verbose    = verbose,
            )
            all_stats.append(stats)
        except FileNotFoundError as e:
            print(f"\n  [SKIP] {e}")
        except Exception as e:
            print(f"\n  [ERROR] {sc}: {e}")
            import traceback; traceback.print_exc()

    if len(all_stats) > 1:
        print_comparison(all_stats)

    if all_stats:
        save_results(all_stats, args.output_dir)

    print("\nГотово!")


if __name__ == "__main__":
    main()