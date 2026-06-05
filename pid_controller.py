"""
pid_controller.py — PID-контроллер нижнего уровня для TurtleBot3

Используется:
  1. Как самостоятельный baseline для сравнения с PPO
  2. Как base controller в Сценарии А (Residual PPO+PID):
     итоговая команда = PID_base + PPO_residual

Зависимости: numpy, sashabot_env.py
"""

import math
import numpy as np
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────
#  Физические константы (должны совпадать с sashabot_env.py)
# ──────────────────────────────────────────────────────────────
V_MAX = 0.22   # м/с
W_MAX = 2.84   # рад/с


def _wrap_angle(angle: float) -> float:
    """Нормировать угол в диапазон [-π, π]."""
    return math.atan2(math.sin(angle), math.cos(angle))


# ──────────────────────────────────────────────────────────────
#  PIDController
# ──────────────────────────────────────────────────────────────
class PIDController:
    """
    PID-контроллер для управления мобильным роботом.

    Архитектура двух независимых PID-контуров:
      - Линейная скорость v: управляет по ρ (расстоянию до цели)
      - Угловая скорость ω: управляет по α (угловой ошибке)

    При ρ > goal_switch_dist — режим движения к цели:
        v = Kp_v·ρ + Ki_v·∫ρ dt + Kd_v·ρ̇     (насыщение v_max)
        ω = Kp_w·α + Ki_w·∫α dt + Kd_w·α̇     (насыщение w_max)

    При ρ ≤ goal_switch_dist — режим коррекции ориентации:
        v = 0
        ω = Kp_w·Δθ + Ki_w·∫Δθ dt + Kd_w·Δθ̇  (насыщение w_max)

    Args:
        kp_v, ki_v, kd_v: коэффициенты PID для линейной скорости
        kp_w, ki_w, kd_w: коэффициенты PID для угловой скорости
        v_max:  насыщение линейной скорости
        w_max:  насыщение угловой скорости
        dt:     шаг времени (секунды)
        goal_switch_dist: порог переключения в режим коррекции ориентации
    """

    def __init__(
        self,
        kp_v: float = 1.5,
        ki_v: float = 0.0,
        kd_v: float = 0.1,
        kp_w: float = 3.0,
        ki_w: float = 0.0,
        kd_w: float = 0.2,
        v_max: float = V_MAX,
        w_max: float = W_MAX,
        dt: float = 0.1,
        goal_switch_dist: float = 0.05,
    ):
        self.kp_v = kp_v
        self.ki_v = ki_v
        self.kd_v = kd_v
        self.kp_w = kp_w
        self.ki_w = ki_w
        self.kd_w = kd_w
        self.v_max = v_max
        self.w_max = w_max
        self.dt = dt
        self.goal_switch_dist = goal_switch_dist

        # Интегральные суммы
        self._integral_v: float = 0.0
        self._integral_w: float = 0.0
        # Предыдущие ошибки для D-члена
        self._prev_rho: float = 0.0
        self._prev_angle_err: float = 0.0
        # Первый вызов (не считать D-член)
        self._first_call: bool = True

    def reset(self):
        """Сбросить интегральные суммы и предыдущие ошибки."""
        self._integral_v = 0.0
        self._integral_w = 0.0
        self._prev_rho = 0.0
        self._prev_angle_err = 0.0
        self._first_call = True

    def compute(
        self,
        state: Tuple[float, float, float],
        goal:  Tuple[float, float, float],
    ) -> Tuple[float, float]:
        """
        Вычислить управляющую команду (v_base, w_base).

        Args:
            state: (x, y, theta) — текущая поза робота
            goal:  (x_g, y_g, theta_g) — целевая поза

        Returns:
            v_base: линейная скорость [0, v_max]
            w_base: угловая скорость  [-w_max, w_max]
        """
        x, y, theta = state
        x_g, y_g, theta_g = goal

        # Полярные координаты цели в СК робота
        dx = x_g - x
        dy = y_g - y
        rho = math.sqrt(dx ** 2 + dy ** 2)
        angle_to_goal = math.atan2(dy, dx)
        alpha = _wrap_angle(angle_to_goal - theta)    # угол к цели
        dtheta = _wrap_angle(theta_g - theta)          # ориентационная ошибка

        if self._first_call:
            d_rho   = 0.0
            d_angle = 0.0
            self._first_call = False
        else:
            d_rho   = (rho - self._prev_rho) / self.dt
            d_angle = _wrap_angle(alpha - self._prev_angle_err) / self.dt

        # Обновить интегралы (anti-windup: клип)
        self._integral_v = np.clip(
            self._integral_v + rho * self.dt, -1.0, 1.0
        )
        self._integral_w = np.clip(
            self._integral_w + alpha * self.dt, -1.0, 1.0
        )

        if rho > self.goal_switch_dist:
            # ── Режим движения к цели ────────────────────────
            v_raw = (
                self.kp_v * rho
                + self.ki_v * self._integral_v
                + self.kd_v * d_rho
            )
            w_raw = (
                self.kp_w * alpha
                + self.ki_w * self._integral_w
                + self.kd_w * d_angle
            )
            # v ≥ 0 (вперёд только)
            v_base = float(np.clip(v_raw, 0.0, self.v_max))
            w_base = float(np.clip(w_raw, -self.w_max, self.w_max))
        else:
            # ── Режим коррекции ориентации ───────────────────
            d_dtheta = _wrap_angle(dtheta - self._prev_angle_err) / self.dt
            self._integral_w = np.clip(
                self._integral_w + dtheta * self.dt, -1.0, 1.0
            )
            w_raw = (
                self.kp_w * dtheta
                + self.ki_w * self._integral_w
                + self.kd_w * d_dtheta
            )
            v_base = 0.0
            w_base = float(np.clip(w_raw, -self.w_max, self.w_max))

        # Сохранить предыдущие значения
        self._prev_rho        = rho
        self._prev_angle_err  = alpha if rho > self.goal_switch_dist else dtheta

        return v_base, w_base


# ──────────────────────────────────────────────────────────────
#  Запуск одного эпизода с PID
# ──────────────────────────────────────────────────────────────
def run_pid_episode(env, pid: PIDController) -> Dict:
    """
    Запустить один эпизод в среде используя только PID.

    Args:
        env: экземпляр SashaBotEnv
        pid: экземпляр PIDController

    Returns:
        dict с ключами:
          total_reward (float),  steps (int),
          success (bool),        collision (bool),
          trajectory (list[(x, y, theta)])
    """
    obs, info = env.reset()
    pid.reset()

    total_reward = 0.0
    trajectory: List[Tuple[float, float, float]] = [
        (env.x, env.y, env.theta)
    ]

    terminated = truncated = False
    while not (terminated or truncated):
        # Текущая цель из среды
        x_g, y_g, theta_g = env.goal

        # PID вычисляет команду
        v_base, w_base = pid.compute(
            state=(env.x, env.y, env.theta),
            goal=(x_g, y_g, theta_g),
        )

        # Конвертировать в нормированное действие [-1, 1]
        # v = (a[0]+1)/2 * V_MAX  →  a[0] = v/V_MAX*2 - 1
        # w = a[1] * W_MAX         →  a[1] = w/W_MAX
        a_v = float(np.clip(v_base / V_MAX * 2.0 - 1.0, -1.0, 1.0))
        a_w = float(np.clip(w_base / W_MAX, -1.0, 1.0))
        action = np.array([a_v, a_w], dtype=np.float32)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        trajectory.append((env.x, env.y, env.theta))

    return {
        "total_reward": total_reward,
        "steps":        info["steps"],
        "success":      info["success"],
        "collision":    info["collision"],
        "trajectory":   trajectory,
    }


# ──────────────────────────────────────────────────────────────
#  Оценка PID на N эпизодах
# ──────────────────────────────────────────────────────────────
def evaluate_pid(
    env,
    n_episodes: int = 100,
    verbose: bool = False,
) -> Dict:
    """
    Прогнать N эпизодов с PID и вернуть агрегированные метрики.

    Args:
        env:        экземпляр SashaBotEnv
        n_episodes: количество эпизодов
        verbose:    вывод прогресса в консоль

    Returns:
        dict с ключами:
          mean_reward, std_reward,
          success_rate, mean_steps,
          collision_rate, all_rewards
    """
    pid = PIDController()
    rewards:    List[float] = []
    steps_list: List[int]   = []
    successes:  int = 0
    collisions: int = 0

    for ep in range(n_episodes):
        result = run_pid_episode(env, pid)
        rewards.append(result["total_reward"])
        steps_list.append(result["steps"])
        if result["success"]:
            successes += 1
        if result["collision"]:
            collisions += 1

        if verbose and (ep + 1) % 10 == 0:
            sr = successes / (ep + 1) * 100
            print(
                f"  PID эпизод {ep+1}/{n_episodes} | "
                f"Reward: {np.mean(rewards):.1f} | "
                f"Success: {sr:.1f}%"
            )

    rewards_arr = np.array(rewards)
    return {
        "mean_reward":    float(rewards_arr.mean()),
        "std_reward":     float(rewards_arr.std()),
        "success_rate":   successes / n_episodes,
        "mean_steps":     float(np.mean(steps_list)),
        "collision_rate": collisions / n_episodes,
        "all_rewards":    rewards,
    }


# ──────────────────────────────────────────────────────────────
#  Тест
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from sashabot_env import SashaBotEnv

    print("=== Тест PIDController ===")

    pid = PIDController()

    # Тест базовой логики
    state = (0.0, 0.0, 0.0)
    goal  = (1.0, 1.0, 0.5)
    v, w = pid.compute(state, goal)
    print(f"compute() → v={v:.4f} м/с, w={w:.4f} рад/с")
    assert 0.0 <= v <= V_MAX,  f"v={v} вне диапазона [0, {V_MAX}]"
    assert -W_MAX <= w <= W_MAX, f"w={w} вне диапазона"

    # Тест reset
    pid.reset()
    v2, w2 = pid.compute(state, goal)
    print(f"После reset() → v={v2:.4f}, w={w2:.4f}")

    # Один эпизод
    print("\nЗапуск одного эпизода...")
    env = SashaBotEnv(mode="point", seed=42)
    result = run_pid_episode(env, PIDController())
    print(f"  Reward: {result['total_reward']:.2f}")
    print(f"  Steps:  {result['steps']}")
    print(f"  Success: {result['success']}")
    print(f"  Collision: {result['collision']}")
    print(f"  Trajectory len: {len(result['trajectory'])}")

    # Оценка на 20 эпизодах
    print("\nОценка на 20 эпизодах...")
    metrics = evaluate_pid(env, n_episodes=20, verbose=True)
    print(f"\n  mean_reward:    {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  success_rate:   {metrics['success_rate']*100:.1f}%")
    print(f"  mean_steps:     {metrics['mean_steps']:.1f}")
    print(f"  collision_rate: {metrics['collision_rate']*100:.1f}%")

    env.close()
    print("\n✓ Все тесты пройдены")
