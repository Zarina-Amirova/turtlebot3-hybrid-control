"""
sashabot_env.py — Gymnasium-среда для TurtleBot3 (Burger) PPO обучения.

Observation space R^41:
  [0:36]  — нормированный LiDAR (36 лучей, /LIDAR_MAX)
  [36]    — rho   (расстояние до цели, нормировано на ARENA_SIZE)
  [37]    — alpha (угол до цели / pi)
  [38]    — dtheta (разница курсов / pi)
  [39]    — v_prev / V_MAX
  [40]    — w_prev / W_MAX

Action space R^2 in [-1,1]:
  [0] — линейная скорость: v = (a[0]+1)/2 * V_MAX
  [1] — угловая скорость:  w = a[1] * W_MAX

Режимы:
  mode='point'      — стабилизация к одной цели
  mode='trajectory' — последовательный объезд waypoints + crosstrack penalty
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
from typing import Optional, List, Tuple, Dict, Any

# ── Константы среды ────────────────────────────────────────────────────────────
ARENA_SIZE        = 5.0       # арена 5×5 метров
MAX_STEPS         = 600       # максимум шагов за эпизод
DT                = 0.1       # шаг времени (сек)
N_LIDAR           = 36        # лучей лидара
LIDAR_MAX         = 3.5       # максимальная дальность (м)
MIN_OBSTACLE_DIST = 0.15      # минимальное безопасное расстояние (м)
V_MAX             = 0.22      # макс линейная скорость TurtleBot3 Burger (м/с)
W_MAX             = 2.84      # макс угловая скорость (рад/с)
ROBOT_RADIUS      = 0.105     # радиус робота (м)
OBSTACLE_RADIUS   = 0.15      # радиус круглого препятствия (м)
N_OBSTACLES       = 4         # количество препятствий

# Допуск достижения цели
GOAL_TOLERANCE_XY    = 0.20   # м
GOAL_TOLERANCE_THETA = math.pi  # рад (ориентация не важна)

# Награды
R_coll            = 10.0      # штраф за столкновение
GOAL_BONUS        = 100.0     # бонус за достижение цели
k_g               = 5.0       # вес прогресса к цели
k_u               = 0.01      # регуляризация управления
k_Delta           = 0.05      # штраф за рывки
beta              = 0.4       # относительный вес угловой скорости
eta               = 0.4       # относительный вес угловых рывков

# Crosstrack (только для mode='trajectory')
CROSSTRACK_WEIGHT = 2.0       # штраф за поперечное отклонение
CROSSTRACK_MAX    = 1.0       # максимальное расстояние до маршрута (м)

# Пространство наблюдений / действий
OBS_DIM = 41
ACT_DIM = 2


def _wrap_angle(a: float) -> float:
    """Нормализует угол в [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def _polar_to_goal(
    x: float, y: float, theta: float,
    gx: float, gy: float, gtheta: float
) -> Tuple[float, float, float]:
    """Полярные координаты цели относительно робота."""
    dx, dy = gx - x, gy - y
    rho    = math.sqrt(dx**2 + dy**2)
    alpha  = _wrap_angle(math.atan2(dy, dx) - theta)
    dtheta = _wrap_angle(gtheta - theta)
    return rho, alpha, dtheta


# ── Среда ─────────────────────────────────────────────────────────────────────
class SashabotEnv(gym.Env):
    """
    2D среда для обучения TurtleBot3 Burger методом PPO.

    Параметры:
        mode        — 'point' или 'trajectory'
        scenario    — 'A' (Residual PPO+PID) или 'B' (Pure PPO)
        render_mode — None или 'rgb_array'
        seed        — seed для воспроизводимости
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        mode: str = "point",
        scenario: str = "B",
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        assert mode in ("point", "trajectory"), f"Неверный mode: {mode}"
        assert scenario in ("A", "B"), f"Неверный scenario: {scenario}"

        self.mode        = mode
        self.scenario    = scenario
        self.render_mode = render_mode

        # Пространства
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32
        )

        # RNG
        self.np_random = np.random.default_rng(seed)

        # Состояние (инициализируется в reset)
        self.x = self.y = self.theta = 0.0
        self.v_prev = self.w_prev = 0.0
        self.goal: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self.waypoints: List[Tuple[float, float, float]] = []
        self._waypoint_idx = 0
        self.obstacles: List[Tuple[float, float]] = []
        self._step_count = 0
        self._rho_prev   = 0.0
        self._trajectory: List[Tuple[float, float]] = []

    # ── reset ──────────────────────────────────────────────────────────────────
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # Случайная позиция и ориентация робота
        half = ARENA_SIZE / 2 - 0.5
        self.x     = float(self.np_random.uniform(-half, half))
        self.y     = float(self.np_random.uniform(-half, half))
        self.theta = float(self.np_random.uniform(-math.pi, math.pi))
        self.v_prev = self.w_prev = 0.0
        self._step_count = 0
        self._trajectory = [(self.x, self.y)]

        # Препятствия — случайные, не перекрывающие робота
        self.obstacles = self._spawn_obstacles()

        # Waypoints / цель
        if self.mode == "point":
            self.waypoints = [self._random_goal()]
        else:
            self.waypoints = self._random_trajectory()

        self._waypoint_idx = 0
        self.goal = self.waypoints[0]

        x_g, y_g, theta_g = self.goal
        rho, _, _ = _polar_to_goal(self.x, self.y, self.theta, x_g, y_g, theta_g)
        self._rho_prev = rho

        obs  = self._get_obs()
        info = self._build_info(success=False, collision=False)
        return obs, info

    # ── step ───────────────────────────────────────────────────────────────────
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:

        # 1. Масштабировать действие
        a = np.clip(action, -1.0, 1.0)
        v = float((a[0] + 1.0) / 2.0 * V_MAX)   # ∈ [0, V_MAX]
        w = float(a[1] * W_MAX)                   # ∈ [-W_MAX, W_MAX]

        # 2. Кинематическая модель (unicycle)
        self.x     += v * math.cos(self.theta) * DT
        self.y     += v * math.sin(self.theta) * DT
        self.theta  = _wrap_angle(self.theta + w * DT)
        self._step_count += 1
        self._trajectory.append((self.x, self.y))

        # 3. Проверка столкновений
        collision = False
        if (abs(self.x) > ARENA_SIZE / 2.0 - ROBOT_RADIUS or
                abs(self.y) > ARENA_SIZE / 2.0 - ROBOT_RADIUS):
            collision = True
        for ox, oy in self.obstacles:
            if math.sqrt((self.x - ox)**2 + (self.y - oy)**2) < OBSTACLE_RADIUS + ROBOT_RADIUS:
                collision = True
                break

        # 4. Расстояние до текущей цели
        x_g, y_g, theta_g = self.goal
        rho, alpha, dtheta = _polar_to_goal(self.x, self.y, self.theta, x_g, y_g, theta_g)

        # 5. Функция награды
        r_goal  = k_g * (self._rho_prev - rho)
        r_safe  = -R_coll if collision else 0.0
        r_ctrl  = (
            -k_u * (v**2 + beta * w**2)
            - k_Delta * ((v - self.v_prev)**2 + eta * (w - self.w_prev)**2)
        )
        # Crosstrack штраф (только trajectory mode)
        r_track = 0.0
        if self.mode == "trajectory" and len(self.waypoints) > 1:
            r_track = self._crosstrack_reward()

        reward = r_goal + r_safe + r_ctrl + r_track

        # 6. Проверка достижения цели
        goal_reached = (rho < GOAL_TOLERANCE_XY and abs(dtheta) < GOAL_TOLERANCE_THETA)
        success = False

        if goal_reached:
            reward += GOAL_BONUS
            if self.mode == "point":
                success = True
            else:
                self._waypoint_idx += 1
                if self._waypoint_idx >= len(self.waypoints):
                    success = True
                else:
                    self.goal = self.waypoints[self._waypoint_idx]
                    x_g, y_g, theta_g = self.goal
                    rho, alpha, dtheta = _polar_to_goal(
                        self.x, self.y, self.theta, x_g, y_g, theta_g
                    )

        # 7. Обновить предыдущие значения
        self._rho_prev = rho
        self.v_prev = v
        self.w_prev = w

        # 8. Условия завершения
        terminated = success or collision
        truncated  = (self._step_count >= MAX_STEPS)

        obs  = self._get_obs()
        info = self._build_info(success=success, collision=collision)
        return obs, float(reward), terminated, truncated, info

    # ── Crosstrack reward ──────────────────────────────────────────────────────
    def _crosstrack_reward(self) -> float:
        """Штраф за поперечное отклонение от ближайшего сегмента маршрута."""
        idx = min(self._waypoint_idx, len(self.waypoints) - 1)
        if idx == 0:
            p1 = (self.waypoints[0][0], self.waypoints[0][1])
            p2 = p1
        else:
            p1 = (self.waypoints[idx - 1][0], self.waypoints[idx - 1][1])
            p2 = (self.waypoints[idx][0],     self.waypoints[idx][1])

        ax, ay = p1
        bx, by = p2
        dx, dy  = bx - ax, by - ay
        seg_len = math.sqrt(dx**2 + dy**2)
        if seg_len < 1e-6:
            return 0.0

        t = max(0.0, min(1.0,
            ((self.x - ax) * dx + (self.y - ay) * dy) / (seg_len**2)
        ))
        proj_x = ax + t * dx
        proj_y = ay + t * dy
        crosstrack = min(math.sqrt((self.x - proj_x)**2 + (self.y - proj_y)**2),
                         CROSSTRACK_MAX)
        return -CROSSTRACK_WEIGHT * (crosstrack / CROSSTRACK_MAX)

    # ── Observation ────────────────────────────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        """Собрать вектор наблюдения o_t ∈ R^41."""
        lidar = self._simulate_lidar()
        x_g, y_g, theta_g = self.goal
        rho, alpha, dtheta = _polar_to_goal(self.x, self.y, self.theta, x_g, y_g, theta_g)

        polar = np.array([
            rho / ARENA_SIZE,
            alpha / math.pi,
            dtheta / math.pi,
            np.clip(self.v_prev / V_MAX, -1.0, 1.0),
            np.clip(self.w_prev / W_MAX, -1.0, 1.0),
        ], dtype=np.float32)

        return np.concatenate([lidar, polar]).astype(np.float32)

    # ── LiDAR ──────────────────────────────────────────────────────────────────
    def _simulate_lidar(self) -> np.ndarray:
        """Симуляция 36-лучевого LiDAR."""
        angles  = np.linspace(0, 2 * math.pi, N_LIDAR, endpoint=False)
        ranges  = np.full(N_LIDAR, LIDAR_MAX, dtype=np.float32)

        for i, angle in enumerate(angles):
            ray_angle = self.theta + angle
            cos_a, sin_a = math.cos(ray_angle), math.sin(ray_angle)

            # Стены арены
            half = ARENA_SIZE / 2.0
            dists = []
            if cos_a != 0:
                dists += [
                    (half  - self.x) / cos_a,
                    (-half - self.x) / cos_a,
                ]
            if sin_a != 0:
                dists += [
                    (half  - self.y) / sin_a,
                    (-half - self.y) / sin_a,
                ]
            wall_dist = min((d for d in dists if d > 1e-4), default=LIDAR_MAX)
            wall_dist = min(wall_dist, LIDAR_MAX)

            # Препятствия
            obs_dist = LIDAR_MAX
            for ox, oy in self.obstacles:
                dx = ox - self.x
                dy = oy - self.y
                proj = dx * cos_a + dy * sin_a
                if proj <= 0:
                    continue
                perp2 = dx**2 + dy**2 - proj**2
                r2    = OBSTACLE_RADIUS**2
                if perp2 >= r2:
                    continue
                hit = proj - math.sqrt(max(r2 - perp2, 0.0))
                if 0 < hit < obs_dist:
                    obs_dist = hit

            ranges[i] = min(wall_dist, obs_dist) / LIDAR_MAX

        return np.clip(ranges, 0.0, 1.0)

    # ── Spawners ────────────────────────────────────────────────────────────────
    def _spawn_obstacles(self) -> List[Tuple[float, float]]:
        """Случайные препятствия, не пересекающиеся с роботом."""
        obstacles = []
        half = ARENA_SIZE / 2.0 - OBSTACLE_RADIUS - 0.1
        attempts = 0
        while len(obstacles) < N_OBSTACLES and attempts < 200:
            attempts += 1
            ox = float(self.np_random.uniform(-half, half))
            oy = float(self.np_random.uniform(-half, half))
            # Не накладываются на робота
            if math.sqrt((ox - self.x)**2 + (oy - self.y)**2) < OBSTACLE_RADIUS + ROBOT_RADIUS + 0.3:
                continue
            # Не накладываются друг на друга
            ok = all(
                math.sqrt((ox - ex)**2 + (oy - ey)**2) > 2 * OBSTACLE_RADIUS + 0.1
                for ex, ey in obstacles
            )
            if ok:
                obstacles.append((ox, oy))
        return obstacles

    def _random_goal(self) -> Tuple[float, float, float]:
        """Случайная цель, не совпадающая с роботом и не на препятствии."""
        half = ARENA_SIZE / 2.0 - 0.3
        for _ in range(100):
            gx = float(self.np_random.uniform(-half, half))
            gy = float(self.np_random.uniform(-half, half))
            if math.sqrt((gx - self.x)**2 + (gy - self.y)**2) < 0.5:
                continue
            if all(math.sqrt((gx - ox)**2 + (gy - oy)**2) > OBSTACLE_RADIUS + 0.2
                   for ox, oy in self.obstacles):
                return (gx, gy, 0.0)
        return (0.0, 0.0, 0.0)

    def _random_trajectory(self) -> List[Tuple[float, float, float]]:
        """4–6 случайных waypoints по арене."""
        n = int(self.np_random.integers(4, 7))
        wps = []
        for _ in range(n):
            wps.append(self._random_goal())
        return wps

    # ── Info ───────────────────────────────────────────────────────────────────
    def _build_info(self, success: bool, collision: bool) -> Dict[str, Any]:
        x_g, y_g, theta_g = self.goal
        rho, _, _ = _polar_to_goal(self.x, self.y, self.theta, x_g, y_g, theta_g)
        return {
            "success":         success,
            "collision":       collision,
            "dist_to_goal":    rho,
            "step_count":      self._step_count,
            "steps":           self._step_count,
            "waypoint_idx":    self._waypoint_idx,
            "n_waypoints":     len(self.waypoints),
            "robot_pos":       (self.x, self.y, self.theta),
            "trajectory":      list(self._trajectory),
        }

    # ── Render ─────────────────────────────────────────────────────────────────
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        try:
            import pygame
            import pygame.gfxdraw
        except ImportError:
            return self._render_numpy()
        return self._render_numpy()

    def _render_numpy(self) -> np.ndarray:
        """Рендер через NumPy без pygame."""
        size = 400
        img  = np.ones((size, size, 3), dtype=np.uint8) * 245  # светлый фон

        half  = ARENA_SIZE / 2.0
        scale = size / ARENA_SIZE

        def w2p(x, y):
            px = int((x + half) * scale)
            py = int((half - y) * scale)
            return np.clip(px, 0, size-1), np.clip(py, 0, size-1)

        def draw_circle(img, cx, cy, r, color):
            for dy in range(-r, r+1):
                for dx in range(-r, r+1):
                    if dx*dx + dy*dy <= r*r:
                        px, py = cx+dx, cy+dy
                        if 0 <= px < size and 0 <= py < size:
                            img[py, px] = color

        # Сетка
        for i in range(6):
            v = int(i * size / 5)
            img[v, :] = [210, 210, 210]
            img[:, v] = [210, 210, 210]

        # Стены
        img[0:3, :]    = [80, 80, 80]
        img[-3:, :]    = [80, 80, 80]
        img[:, 0:3]    = [80, 80, 80]
        img[:, -3:]    = [80, 80, 80]

        # Траектория
        if len(self._trajectory) > 1:
            for i in range(1, len(self._trajectory)):
                px1, py1 = w2p(*self._trajectory[i-1])
                px2, py2 = w2p(*self._trajectory[i])
                for t in np.linspace(0, 1, 8):
                    px = int(px1 + t*(px2-px1))
                    py = int(py1 + t*(py2-py1))
                    if 0 <= px < size and 0 <= py < size:
                        img[py, px] = [255, 180, 0]

        # Waypoints (маршрут)
        if self.mode == "trajectory" and len(self.waypoints) > 1:
            for i in range(1, len(self.waypoints)):
                px1, py1 = w2p(self.waypoints[i-1][0], self.waypoints[i-1][1])
                px2, py2 = w2p(self.waypoints[i][0],   self.waypoints[i][1])
                for t in np.linspace(0, 1, 20):
                    px = int(px1 + t*(px2-px1))
                    py = int(py1 + t*(py2-py1))
                    if 0 <= px < size and 0 <= py < size:
                        img[py, px] = [180, 220, 180]

        # Препятствия
        for ox, oy in self.obstacles:
            px, py = w2p(ox, oy)
            r = max(2, int(OBSTACLE_RADIUS * scale))
            draw_circle(img, px, py, r, [220, 60, 60])

        # Цели/waypoints — кружки
        for k, (gx, gy, _) in enumerate(self.waypoints):
            px, py = w2p(gx, gy)
            color  = [0, 180, 0] if k == self._waypoint_idx else [150, 200, 150]
            draw_circle(img, px, py, 6, color)

        # Робот (треугольник)
        rx, ry = w2p(self.x, self.y)
        tip_x  = int(rx + 10 * math.cos(self.theta))
        tip_y  = int(ry - 10 * math.sin(self.theta))
        for t in np.linspace(0, 1, 15):
            px = int(rx + t*(tip_x-rx))
            py = int(ry + t*(tip_y-ry))
            if 0 <= px < size and 0 <= py < size:
                img[py, px] = [30, 100, 200]
        draw_circle(img, rx, ry, 6, [30, 100, 200])

        return img

    def close(self):
        pass

# Алиас для обратной совместимости с train_ppo.py
SashaBotEnv = SashabotEnv