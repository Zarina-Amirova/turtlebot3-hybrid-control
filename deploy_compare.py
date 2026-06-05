"""
deploy_compare.py — Деплой обученного PPO и сравнение сценариев A vs B vs PID

Использование:
  python deploy_compare.py --scenario both --n_episodes 50
  python deploy_compare.py --scenario A --checkpoint checkpoints/scenario_A/ppo_best.pth
  python deploy_compare.py --scenario B --env_mode trajectory --n_episodes 100

Зависимости: sashabot_env.py, ppo_model.py, pid_controller.py
"""

import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from sashabot_env import SashaBotEnv, V_MAX, W_MAX
from ppo_model import PPOActorCritic, get_device
from pid_controller import PIDController


# ──────────────────────────────────────────────────────────────
#  Аргументы
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Деплой и сравнение PPO A vs B vs PID")
    p.add_argument("--scenario",     type=str, default="both", choices=["A","B","both"])
    p.add_argument("--checkpoint",   type=str, default=None,
                   help="Путь к конкретному .pth (иначе берёт ppo_best.pth из папки сценария)")
    p.add_argument("--n_episodes",   type=int, default=50)
    p.add_argument("--env_mode",     type=str, default="trajectory", choices=["point","trajectory"])
    p.add_argument("--save_metrics", type=str, default="results/metrics/deploy_results.csv")
    p.add_argument("--seed",         type=int, default=0)
    p.add_argument("--no_cuda",      action="store_true")
    p.add_argument("--success_threshold", type=float, default=50.0,
                   help="Порог reward для сообщения о записи экрана")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
#  Загрузка модели
# ──────────────────────────────────────────────────────────────
def load_model(scenario: str, checkpoint_path: Optional[str],
               obs_dim: int, act_dim: int, device: torch.device) -> PPOActorCritic:
    """Загрузить PPOActorCritic из чекпоинта."""
    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            f"checkpoints/scenario_{scenario}", "ppo_best.pth"
        )
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Чекпоинт не найден: {checkpoint_path}\n"
            f"Сначала обучите модель: python train_ppo.py --scenario {scenario}"
        )
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = PPOActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Модель загружена: {checkpoint_path}")
    print(f"  Шаг обучения:     {ckpt.get('step', '?'):,}")
    print(f"  Лучший reward:    {ckpt.get('best_reward', '?'):.2f}")
    return model


# ──────────────────────────────────────────────────────────────
#  Сценарий A: residual PID + PPO
# ──────────────────────────────────────────────────────────────
def apply_residual(ppo_action: np.ndarray, pid: PIDController,
                   state: tuple, goal: tuple) -> np.ndarray:
    """Применить остаточную коррекцию PPO поверх PID."""
    dv, dw = float(ppo_action[0]), float(ppo_action[1])
    v_base, w_base = pid.compute(state=state, goal=goal)
    v_f = np.clip(v_base + dv * 0.1,  0.0,   V_MAX)
    w_f = np.clip(w_base + dw * 0.5, -W_MAX, W_MAX)
    a_v = float(np.clip(v_f / V_MAX * 2.0 - 1.0, -1.0, 1.0))
    a_w = float(np.clip(w_f / W_MAX,              -1.0, 1.0))
    return np.array([a_v, a_w], dtype=np.float32)


# ──────────────────────────────────────────────────────────────
#  Запуск одного эпизода
# ──────────────────────────────────────────────────────────────
def run_episode(env: SashaBotEnv, episode_idx: int, total: int,
                scenario: str, model: Optional[PPOActorCritic] = None,
                pid: Optional[PIDController] = None,
                success_threshold: float = 50.0) -> Dict:
    """
    Запустить один эпизод и вернуть episode_data.

    episode_data содержит:
      episode, scenario, total_reward, success, collision,
      steps, trajectory, actions, distances
    """
    obs, info = env.reset()
    if pid is not None:
        pid.reset()

    total_reward = 0.0
    trajectory:  List[Tuple[float, float, float]] = [(env.x, env.y, env.theta)]
    actions:     List[Tuple[float, float]]        = []
    distances:   List[float]                      = [info["distance_to_goal"]]

    terminated = truncated = False
    while not (terminated or truncated):
        if scenario in ("A", "B") and model is not None:
            with torch.no_grad():
                action, _, _ = model.get_action(obs, deterministic=True)
            if scenario == "A" and pid is not None:
                action = apply_residual(
                    action, pid, (env.x, env.y, env.theta), env.goal)
        else:
            # PID baseline
            x_g, y_g, theta_g = env.goal
            v_b, w_b = pid.compute((env.x, env.y, env.theta), (x_g, y_g, theta_g))
            a_v = float(np.clip(v_b / V_MAX * 2.0 - 1.0, -1.0, 1.0))
            a_w = float(np.clip(w_b / W_MAX,              -1.0, 1.0))
            action = np.array([a_v, a_w], dtype=np.float32)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        trajectory.append((env.x, env.y, env.theta))
        actions.append((float(action[0]), float(action[1])))
        distances.append(info["distance_to_goal"])

    # Статус эпизода
    status_icon  = "OK" if info["success"] else ("COLL" if info["collision"] else "TIMEOUT")
    status_emoji = "OK" if info["success"] else "X"

    print(
        f"Эпизод {episode_idx+1:>3}/{total} | "
        f"Сценарий {scenario:<3} | "
        f"Шагов: {info['steps']:>4} | "
        f"Reward: {total_reward:>8.2f} | "
        f"[{status_emoji}] {'Успех' if info['success'] else ('Столкновение' if info['collision'] else 'Таймаут')}"
    )

    # Сообщение о записи экрана при хорошем заезде
    if info["success"] and total_reward >= success_threshold:
        SEP = "=" * 60
        print(SEP)
        print(f"  ОТЛИЧНЫЙ ЗАЕЗД! Цель достигнута за {info['steps']} шагов")
        print(f"  Reward: {total_reward:.2f}")
        print()
        print("  --> НАЧИНАЙ ЗАПИСЬ ЭКРАНА ПРЯМО СЕЙЧАС!")
        print(f"  Следующий заезд через 3 секунды...")
        print(SEP)
        time.sleep(3)

    return {
        "episode":      episode_idx,
        "scenario":     scenario,
        "total_reward": total_reward,
        "success":      info["success"],
        "collision":    info["collision"],
        "steps":        info["steps"],
        "trajectory":   trajectory,
        "actions":      actions,
        "distances":    distances,
    }


# ──────────────────────────────────────────────────────────────
#  Оценка одного контроллера
# ──────────────────────────────────────────────────────────────
def evaluate_controller(scenario: str, env: SashaBotEnv, n_episodes: int,
                        model: Optional[PPOActorCritic] = None,
                        pid: Optional[PIDController] = None,
                        success_threshold: float = 50.0) -> List[Dict]:
    """Прогнать n_episodes и вернуть список episode_data."""
    label = scenario if scenario in ("A", "B") else "PID"
    print()
    print(f"{'='*60}")
    print(f"  Запуск: {'PPO-' + scenario if scenario in ('A','B') else 'PID baseline'}")
    print(f"  Эпизодов: {n_episodes}")
    print(f"{'='*60}")

    results = []
    pid_instance = PIDController() if (pid is not None or scenario == "PID") else None
    if scenario == "A":
        pid_instance = PIDController()

    for i in range(n_episodes):
        ep = run_episode(
            env=env,
            episode_idx=i,
            total=n_episodes,
            scenario=scenario,
            model=model,
            pid=pid_instance,
            success_threshold=success_threshold,
        )
        results.append(ep)

    return results


# ──────────────────────────────────────────────────────────────
#  Агрегация метрик
# ──────────────────────────────────────────────────────────────
def aggregate(results: List[Dict]) -> Dict:
    """Посчитать агрегированные метрики по списку эпизодов."""
    rewards    = [r["total_reward"] for r in results]
    steps      = [r["steps"]        for r in results]
    successes  = [r["success"]      for r in results]
    collisions = [r["collision"]    for r in results]
    # Средняя финальная дистанция (последнее значение distances)
    final_dists = [r["distances"][-1] for r in results if r["distances"]]
    return {
        "mean_reward":       float(np.mean(rewards)),
        "std_reward":        float(np.std(rewards)),
        "success_rate":      float(np.mean(successes)),
        "mean_steps":        float(np.mean(steps)),
        "collision_rate":    float(np.mean(collisions)),
        "mean_dist_error":   float(np.mean(final_dists)) if final_dists else 0.0,
    }


# ──────────────────────────────────────────────────────────────
#  Сохранение CSV
# ──────────────────────────────────────────────────────────────
def save_csv(all_results: List[Dict], path: str):
    """Сохранить все episode_data в CSV (без trajectory/actions — слишком большие)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = ["episode", "scenario", "total_reward", "success",
                  "collision", "steps", "mean_distance", "final_distance"]
    rows = []
    for r in all_results:
        rows.append({
            "episode":        r["episode"],
            "scenario":       r["scenario"],
            "total_reward":   round(r["total_reward"], 4),
            "success":        int(r["success"]),
            "collision":      int(r["collision"]),
            "steps":          r["steps"],
            "mean_distance":  round(float(np.mean(r["distances"])), 4) if r["distances"] else 0.0,
            "final_distance": round(r["distances"][-1], 4) if r["distances"] else 0.0,
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV сохранён: {path}  ({len(rows)} строк)")


# ──────────────────────────────────────────────────────────────
#  Сравнительная таблица
# ──────────────────────────────────────────────────────────────
def print_comparison_table(metrics_dict: Dict[str, Dict]):
    """Вывести финальную сравнительную таблицу в консоль."""
    labels = list(metrics_dict.keys())
    SEP = "=" * 66

    print()
    print(SEP)
    print("  ИТОГИ СРАВНЕНИЯ")
    print(SEP)

    # Заголовок
    header = f"{'Метрика':<30}"
    for lbl in labels:
        header += f"  {lbl:^10}"
    print(header)
    print("-" * 66)

    rows_def = [
        ("Mean reward",         "mean_reward",     "{:.1f}"),
        ("Success rate",        "success_rate",    "{:.1%}"),
        ("Mean steps",          "mean_steps",      "{:.0f}"),
        ("Collision rate",      "collision_rate",  "{:.1%}"),
        ("Mean dist error (m)", "mean_dist_error", "{:.3f}"),
    ]

    for row_name, key, fmt in rows_def:
        line = f"{row_name:<30}"
        for lbl in labels:
            val = metrics_dict[lbl].get(key, 0.0)
            line += f"  {fmt.format(val):^10}"
        print(line)

    print(SEP)

    # Определить лучший контроллер по mean_reward
    best_lbl = max(metrics_dict, key=lambda k: metrics_dict[k]["mean_reward"])
    print(f"  Лучший контроллер: {best_lbl}")
    print(SEP)
    print()


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = get_device(args.no_cuda)

    # Создать среду
    env = SashaBotEnv(mode=args.env_mode, seed=args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Определить сценарии для запуска
    scenarios_to_run = []
    if args.scenario == "both":
        scenarios_to_run = ["A", "B"]
    else:
        scenarios_to_run = [args.scenario]

    print()
    print("=" * 60)
    print("  TurtleBot3 PPO — Deploy & Compare")
    print(f"  Сценарии:   {', '.join(['PPO-' + s for s in scenarios_to_run]) + ' + PID baseline'}")
    print(f"  Режим:      {args.env_mode}")
    print(f"  Эпизодов:   {args.n_episodes} на контроллер")
    print(f"  Устройство: {device}")
    print("=" * 60)

    all_results: List[Dict] = []
    metrics_dict: Dict[str, Dict] = {}

    # ── Запуск PPO-A и/или PPO-B ──────────────────────────────
    for sc in scenarios_to_run:
        print(f"\nЗагрузка модели PPO-{sc}...")
        try:
            model = load_model(
                scenario=sc,
                checkpoint_path=args.checkpoint if len(scenarios_to_run) == 1 else None,
                obs_dim=obs_dim,
                act_dim=act_dim,
                device=device,
            )
        except FileNotFoundError as e:
            print(f"  ОШИБКА: {e}")
            print(f"  Пропускаем PPO-{sc}\n")
            continue

        env2 = SashaBotEnv(mode=args.env_mode, seed=args.seed)
        results = evaluate_controller(
            scenario=sc,
            env=env2,
            n_episodes=args.n_episodes,
            model=model,
            success_threshold=args.success_threshold,
        )
        env2.close()
        all_results.extend(results)
        metrics_dict[f"PPO-{sc}"] = aggregate(results)

    # ── Запуск PID baseline ───────────────────────────────────
    print("\nЗапуск PID baseline (те же начальные условия)...")
    pid_env = SashaBotEnv(mode=args.env_mode, seed=args.seed)
    pid = PIDController()
    pid_results = evaluate_controller(
        scenario="PID",
        env=pid_env,
        n_episodes=args.n_episodes,
        pid=pid,
        success_threshold=-np.inf,   # PID не триггерит сообщение о записи
    )
    pid_env.close()
    all_results.extend(pid_results)
    metrics_dict["PID"] = aggregate(pid_results)

    # ── Сравнительная таблица ─────────────────────────────────
    print_comparison_table(metrics_dict)

    # ── Сохранение CSV ────────────────────────────────────────
    if all_results:
        save_csv(all_results, args.save_metrics)

    env.close()
    print("Готово!")


if __name__ == "__main__":
    main()
