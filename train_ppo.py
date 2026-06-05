"""
train_ppo.py — Полный скрипт обучения PPO для TurtleBot3

Использование:
  python train_ppo.py --scenario A --total_steps 2000000
  python train_ppo.py --scenario B --total_steps 2000000
  python train_ppo.py --scenario A --checkpoint checkpoints/scenario_A/ppo_latest.pth
  tensorboard --logdir logs/ --port 6009  (в отдельном терминале)

Зависимости: sashabot_env.py, ppo_model.py, pid_controller.py
"""

import argparse
import os
import signal
import sys
import time
from collections import deque
from typing import Optional

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(__file__))
from sashabot_env import SashaBotEnv, V_MAX, W_MAX
from ppo_model import (
    PPOActorCritic, RolloutBuffer, compute_ppo_loss, get_device,
    GAMMA, GAE_LAMBDA, CLIP_EPS, ENTROPY_COEF, VALUE_COEF, MAX_GRAD_NORM, LR,
)
from pid_controller import PIDController


# ──────────────────────────────────────────────────────────────
#  Аргументы командной строки
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Обучение PPO для TurtleBot3")
    p.add_argument("--scenario",      type=str,   default="A", choices=["A","B"])
    p.add_argument("--total_steps",   type=int,   default=2_000_000)
    p.add_argument("--env_mode",      type=str,   default=None, choices=["point","trajectory"])
    p.add_argument("--checkpoint",    type=str,   default=None)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--no_cuda",       action="store_true")
    p.add_argument("--eval_freq",     type=int,   default=50_000)
    p.add_argument("--save_freq",     type=int,   default=100_000)
    p.add_argument("--log_dir",       type=str,   default="logs")
    p.add_argument("--checkpoint_dir",type=str,   default=None)
    p.add_argument("--lr",            type=float, default=LR)
    p.add_argument("--rollout_steps", type=int,   default=2048)
    p.add_argument("--n_epochs",      type=int,   default=10)
    p.add_argument("--batch_size",    type=int,   default=256)
    p.add_argument("--gamma",         type=float, default=GAMMA)
    p.add_argument("--gae_lambda",    type=float, default=GAE_LAMBDA)
    p.add_argument("--clip_eps",      type=float, default=CLIP_EPS)
    p.add_argument("--entropy_coef",  type=float, default=ENTROPY_COEF)
    p.add_argument("--value_coef",    type=float, default=VALUE_COEF)
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
#  Утилиты
# ──────────────────────────────────────────────────────────────
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def format_eta(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h {m:02d}m"


def save_checkpoint(path, model, optimizer, step, best_reward, args):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "step":                 step,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_reward":          best_reward,
        "scenario":             args.scenario,
        "config":               vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, device):
    """Загрузить чекпоинт. Возвращает (start_step, best_reward)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    step        = ckpt.get("step", 0)
    best_reward = ckpt.get("best_reward", -np.inf)
    total       = ckpt["config"].get("total_steps", "?")
    print(f"Чекпоинт найден: {path}")
    print(f"  -> Шаг: {step:,} / {total}")
    print(f"  -> Лучший reward: {best_reward:.2f}")
    print("  -> Продолжаем обучение...")
    print()
    return step, best_reward


# ──────────────────────────────────────────────────────────────
#  Сценарий A — Residual PPO+PID
# ──────────────────────────────────────────────────────────────
def apply_residual_action(ppo_action, pid, env_state, env_goal):
    """
    Сценарий A: PPO выдаёт остаток (dv, dw) in [-1, 1].
    Итоговая команда = PID_base + PPO_residual.

    v_final = clip(v_base + dv * 0.1,   0, V_MAX)
    w_final = clip(w_base + dw * 0.5, -W_MAX, W_MAX)
    """
    dv, dw = float(ppo_action[0]), float(ppo_action[1])
    v_base, w_base = pid.compute(state=env_state, goal=env_goal)
    v_final = np.clip(v_base + dv * 0.1,  0.0,   V_MAX)
    w_final = np.clip(w_base + dw * 0.5, -W_MAX, W_MAX)
    a_v = float(np.clip(v_final / V_MAX * 2.0 - 1.0, -1.0, 1.0))
    a_w = float(np.clip(w_final / W_MAX,              -1.0, 1.0))
    return np.array([a_v, a_w], dtype=np.float32)


# ──────────────────────────────────────────────────────────────
#  Evaluation (deterministic)
# ──────────────────────────────────────────────────────────────
def run_eval(model, env, n_episodes=20, scenario="A", pid=None):
    """Запустить N эпизодов в deterministic режиме."""
    model.eval()
    rewards, steps_list, successes = [], [], 0
    for _ in range(n_episodes):
        obs, info = env.reset()
        if pid is not None:
            pid.reset()
        ep_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _, _ = model.get_action(obs, deterministic=True)
            if scenario == "A" and pid is not None:
                action = apply_residual_action(
                    action, pid, (env.x, env.y, env.theta), env.goal)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
        rewards.append(ep_reward)
        steps_list.append(info["steps"])
        if info["success"]:
            successes += 1
    model.train()
    return {
        "eval/reward_mean":    float(np.mean(rewards)),
        "eval/reward_std":     float(np.std(rewards)),
        "eval/success_rate":   successes / n_episodes,
        "eval/episode_length": float(np.mean(steps_list)),
    }


# ──────────────────────────────────────────────────────────────
#  Основной цикл обучения
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    if args.env_mode is None:
        args.env_mode = "point" if args.scenario == "A" else "trajectory"
    if args.checkpoint_dir is None:
        args.checkpoint_dir = f"checkpoints/scenario_{args.scenario}"

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    set_seed(args.seed)
    device = get_device(args.no_cuda)

    SEP = "=" * 60
    scenario_name = "Residual PPO+PID" if args.scenario == "A" else "Pure PPO"
    print(SEP)
    print("  TurtleBot3 PPO -- Обучение")
    print(f"  Сценарий:    {args.scenario} ({scenario_name})")
    print(f"  Режим среды: {args.env_mode}")
    print(f"  Шагов:       {args.total_steps:,}")
    print(f"  Устройство:  {device}")
    print(f"  Seed:        {args.seed}")
    print(f"  TensorBoard: tensorboard --logdir {args.log_dir} --port 6009")
    print(SEP)
    print()

    # Среда и модель
    env      = SashaBotEnv(mode=args.env_mode, seed=args.seed)
    eval_env = SashaBotEnv(mode=args.env_mode, seed=args.seed + 1)
    obs_dim  = env.observation_space.shape[0]
    act_dim  = env.action_space.shape[0]

    model     = PPOActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer    = RolloutBuffer(
        buffer_size=args.rollout_steps, obs_dim=obs_dim, act_dim=act_dim, device=device)

    pid = PIDController() if args.scenario == "A" else None

    # Learning rate scheduler: LR -> LR*0.1 линейно
    def lr_lambda(step):
        return 1.0 - min(step / args.total_steps, 1.0) * 0.9
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Загрузка чекпоинта
    start_step   = 0
    best_reward  = -np.inf
    ckpt_path    = args.checkpoint or os.path.join(args.checkpoint_dir, "ppo_latest.pth")

    if os.path.exists(ckpt_path):
        start_step, best_reward = load_checkpoint(ckpt_path, model, optimizer, device)
    else:
        print("Чекпоинт не найден -- стартуем с нуля (шаг 0)")
        print()

    # TensorBoard
    tb_run_name = f"scenario_{args.scenario}_{int(time.time())}"
    writer = SummaryWriter(os.path.join(args.log_dir, tb_run_name))

    # Обработка Ctrl+C
    _interrupted = [False]
    def _signal_handler(sig, frame):
        print()
        print("Прерывание! Сохраняю чекпоинт...")
        _interrupted[0] = True
    signal.signal(signal.SIGINT, _signal_handler)

    # Статистика эпизодов
    ep_rewards_window = deque(maxlen=100)
    ep_lengths_window = deque(maxlen=100)
    ep_successes      = deque(maxlen=100)
    ep_collisions     = deque(maxlen=100)
    current_ep_reward = 0.0

    obs, _ = env.reset(seed=args.seed)
    if pid is not None:
        pid.reset()

    global_step     = start_step
    n_rollouts      = 0
    t_start         = time.time()
    last_eval_step  = start_step
    last_save_step  = start_step
    milestone_steps = {500_000, 1_000_000, 1_500_000, 2_000_000}
    model.train()

    # ════════════════════════════════════════════════════════
    #  ОСНОВНОЙ ЦИКЛ
    # ════════════════════════════════════════════════════════
    while global_step < args.total_steps and not _interrupted[0]:

        # 1. Сбор rollout
        buffer.reset()
        rollout_t0 = time.time()

        for _ in range(args.rollout_steps):
            with torch.no_grad():
                action, log_prob, value = model.get_action(obs, deterministic=False)

            if args.scenario == "A" and pid is not None:
                env_action = apply_residual_action(
                    action, pid, (env.x, env.y, env.theta), env.goal)
            else:
                env_action = action

            next_obs, reward, terminated, truncated, info = env.step(env_action)
            done = terminated or truncated
            current_ep_reward += reward

            buffer.add(
                obs=obs, action=action, reward=reward,
                value=float(value.item()),
                log_prob=float(log_prob.item()),
                done=done,
            )
            obs = next_obs
            global_step += 1

            if done:
                ep_rewards_window.append(current_ep_reward)
                ep_lengths_window.append(info["steps"])
                ep_successes.append(float(info["success"]))
                ep_collisions.append(float(info["collision"]))
                current_ep_reward = 0.0
                obs, _ = env.reset()
                if pid is not None:
                    pid.reset()

            if global_step >= args.total_steps:
                break

        # 2. GAE
        with torch.no_grad():
            last_obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            last_value = float(model.get_value(last_obs_t).item())
        buffer.compute_returns_and_advantages(
            last_value=last_value, gamma=args.gamma, gae_lambda=args.gae_lambda)

        # 3. PPO обновление
        all_metrics = {k: [] for k in
            ["policy_loss","value_loss","entropy","approx_kl","clip_fraction","explained_variance"]}

        for _ in range(args.n_epochs):
            for batch in buffer.get_batches(args.batch_size):
                loss, metrics = compute_ppo_loss(
                    batch, model,
                    clip_eps=args.clip_eps,
                    value_coef=args.value_coef,
                    entropy_coef=args.entropy_coef,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                for k, v in metrics.items():
                    all_metrics[k].append(v)

        scheduler.step(global_step)
        current_lr = optimizer.param_groups[0]["lr"]
        n_rollouts += 1
        rollout_time = time.time() - rollout_t0
        sps = args.rollout_steps / max(rollout_time, 1e-6)

        # 4. TensorBoard
        if ep_rewards_window:
            writer.add_scalar("train/reward_mean",        np.mean(ep_rewards_window), global_step)
            writer.add_scalar("train/reward_std",         np.std(ep_rewards_window),  global_step)
            writer.add_scalar("train/success_rate",       np.mean(ep_successes),      global_step)
            writer.add_scalar("train/episode_length_mean",np.mean(ep_lengths_window), global_step)
            writer.add_scalar("train/collision_rate",     np.mean(ep_collisions),     global_step)
        for k, vals in all_metrics.items():
            if vals:
                writer.add_scalar(f"train/{k}", np.mean(vals), global_step)
        writer.add_scalar("train/steps_per_second", sps,        global_step)
        writer.add_scalar("train/learning_rate",    current_lr, global_step)

        # 5. Прогресс в консоли (каждые 10 роллаутов)
        if n_rollouts % 10 == 0 and ep_rewards_window:
            pct     = global_step / args.total_steps * 100
            elapsed = time.time() - t_start
            eta_sec = (args.total_steps - global_step) / max(global_step - start_step, 1) * elapsed
            mean_r  = np.mean(ep_rewards_window)
            std_r   = np.std(ep_rewards_window)
            sr      = np.mean(ep_successes) * 100
            pl = np.mean(all_metrics["policy_loss"]) if all_metrics["policy_loss"] else 0.0
            vl = np.mean(all_metrics["value_loss"])  if all_metrics["value_loss"]  else 0.0
            print(
                f"Шаг: {global_step:>9,}/{args.total_steps:,} ({pct:5.1f}%) | "
                f"Reward: {mean_r:7.1f} +/- {std_r:.1f} | "
                f"Success: {sr:5.1f}% | "
                f"Loss P: {pl:.3f} V: {vl:.3f} | "
                f"SPS: {sps:5.0f} | "
                f"ETA: {format_eta(eta_sec)}"
            )

        # 6. Evaluation
        if global_step - last_eval_step >= args.eval_freq:
            eval_pid = PIDController() if args.scenario == "A" else None
            eval_metrics = run_eval(
                model, eval_env, n_episodes=20,
                scenario=args.scenario, pid=eval_pid,
            )
            for k, v in eval_metrics.items():
                writer.add_scalar(k, v, global_step)
            eval_reward = eval_metrics["eval/reward_mean"]
            eval_sr     = eval_metrics["eval/success_rate"] * 100
            print(f"  EVAL @ {global_step:,} | Reward: {eval_reward:.2f} | Success: {eval_sr:.1f}%")
            if eval_reward > best_reward:
                best_reward = eval_reward
                save_checkpoint(
                    os.path.join(args.checkpoint_dir, "ppo_best.pth"),
                    model, optimizer, global_step, best_reward, args,
                )
                print(f"  Новый лучший! Сохранён ppo_best.pth (reward={best_reward:.2f})")
            last_eval_step = global_step

        # 7. Регулярное сохранение
        if global_step - last_save_step >= args.save_freq:
            save_checkpoint(
                os.path.join(args.checkpoint_dir, "ppo_latest.pth"),
                model, optimizer, global_step, best_reward, args,
            )
            last_save_step = global_step

        # Milestone чекпоинты (каждые 500k шагов)
        for ms in list(milestone_steps):
            if global_step >= ms:
                ms_path = os.path.join(args.checkpoint_dir, f"ppo_step_{ms}.pth")
                if not os.path.exists(ms_path):
                    save_checkpoint(ms_path, model, optimizer, global_step, best_reward, args)
                    print(f"  Milestone checkpoint: ppo_step_{ms}.pth")
                milestone_steps.discard(ms)

    # Финальное сохранение
    save_checkpoint(
        os.path.join(args.checkpoint_dir, "ppo_latest.pth"),
        model, optimizer, global_step, best_reward, args,
    )
    writer.close()
    env.close()
    eval_env.close()

    if _interrupted[0]:
        print()
        print("Обучение прервано пользователем.")
        print(f"  Прогресс сохранён: {args.checkpoint_dir}/ppo_latest.pth")
    else:
        print()
        print("=" * 60)
        print("  Обучение завершено!")
        print(f"  Сценарий: {args.scenario} ({scenario_name})")
        print(f"  Всего шагов: {global_step:,}")
        print(f"  Лучший eval reward: {best_reward:.2f}")
        print(f"  Чекпоинт: {args.checkpoint_dir}/ppo_best.pth")
        print("=" * 60)


if __name__ == "__main__":
    main()
