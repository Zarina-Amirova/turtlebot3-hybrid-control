#!/usr/bin/env python3
"""
turtlebot3_env.py — Gymnasium среда: слежение за сплайн-траекторией.

Задача: trajectory tracking, а не point-to-point навигация.
Роботу задаётся плавная кривая (кубический сплайн через 3-5 точек).
ППО учится подбирать ускорения, чтобы придерживаться кривой.

Архитектура управления (Residual PID + PPO):
    lookahead = ближайшая точка на сплайне впереди робота
    a_pid = PID(robot -> lookahead)
    a_total = a_pid + 0.3 * da_ppo
    v += a_v_total * A_V_MAX * DT
    w += a_w_total * A_W_MAX * DT

Наблюдение (34):
    [cte, d_cte, heading_err, v, w, progress,
     dx_la, dy_la, dist_wall, theta, lidar*24]

    cte          — поперечное отклонение от ближайшего сегмента кривой
    d_cte        — производная CTE
    heading_err  — угол между курсом робота и касательной к кривой
    v, w         — текущие скорости
    progress     — доля пройденной траектории [0, 1]
    dx_la, dy_la — направление на lookahead-точку (нормировано)
    dist_wall    — мин. расстояние до стены/препятствий из лидара
    theta        — ориентация робота
    lidar*24     — 24 луча лидара

Действие (2):
    [da_v, da_w] in [-1, 1] — остаточные ускорения PPO

Функция награды:
    r = -W_CTE*|cte| - W_DCTE*|d_cte| - W_HEAD*|heading_err|
      - W_ACTION*(|da_v|+|da_w|) + R_TIME
      + R_FINISH при завершении / R_COLLISION при столкновении

Параметры TurtleBot3 Burger:
    V_MAX=0.22 м/с, W_MAX=2.84 рад/с, DT=0.1 с
"""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.interpolate import CubicSpline


V_MAX       = 0.22
W_MAX       = 2.84
A_V_MAX     = 0.5
A_W_MAX     = 2.5
DT          = 0.1

ARENA_SIZE      = 5.0
LIDAR_MAX       = 3.5
N_LIDAR         = 24
OBS_DIM         = 34
ROBOT_RADIUS    = 0.11
OBSTACLE_RADIUS = 0.3
MAX_STEPS       = 800
N_OBSTACLES     = 4

N_SPLINE_CTRL   = 4
N_SPLINE_DENSE  = 200
LOOKAHEAD_DIST  = 0.4
FINISH_DIST     = 0.25

PPO_RESIDUAL_SCALE = 0.3

KP_V = 1.5
KI_V = 0.0
KD_V = 0.1
KP_W = 3.0
KI_W = 0.0
KD_W = 0.2

R_FINISH    = 100.0
R_COLLISION = -100.0
R_TIME      = -0.05
W_CTE       = 1.5
W_DCTE      = 0.3
W_HEAD      = 0.5
W_ACTION    = 0.1


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _dist(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _cte_and_heading_err(rx, ry, rtheta, pts, idx):
    ax, ay = pts[idx]
    bx, by = pts[min(idx + 1, len(pts) - 1)]
    dx = bx - ax
    dy = by - ay
    seg_len = math.sqrt(dx * dx + dy * dy)
    if seg_len < 1e-6:
        return 0.0, 0.0
    cte = ((rx - ax) * (-dy) + (ry - ay) * dx) / seg_len
    seg_angle = math.atan2(dy, dx)
    heading_err = _wrap(rtheta - seg_angle)
    return cte, heading_err


def _advance_lookahead(rx, ry, pts, idx, lookahead):
    n = len(pts)
    while idx < n - 1:
        lx, ly = pts[idx]
        if _dist(rx, ry, lx, ly) < lookahead:
            idx += 1
        else:
            break
    idx = min(idx, n - 1)
    return idx, pts[idx][0], pts[idx][1]


def _gen_spline_path(rng, n_ctrl=N_SPLINE_CTRL, n_dense=N_SPLINE_DENSE):
    half = ARENA_SIZE / 2.0 - 0.6
    pts = rng.uniform(-half, half, size=(n_ctrl, 2))
    t = np.zeros(n_ctrl)
    for i in range(1, n_ctrl):
        dx = pts[i, 0] - pts[i - 1, 0]
        dy = pts[i, 1] - pts[i - 1, 1]
        t[i] = t[i - 1] + math.sqrt(dx * dx + dy * dy)
    if t[-1] < 1e-6:
        t = np.linspace(0, 1, n_ctrl)
    cs_x = CubicSpline(t, pts[:, 0])
    cs_y = CubicSpline(t, pts[:, 1])
    t_dense = np.linspace(t[0], t[-1], n_dense)
    xs = cs_x(t_dense)
    ys = cs_y(t_dense)
    half2 = ARENA_SIZE / 2.0 - ROBOT_RADIUS
    xs = np.clip(xs, -half2, half2)
    ys = np.clip(ys, -half2, half2)
    return list(zip(xs.tolist(), ys.tolist()))


class _PIDController:
    def __init__(self):
        self._pev = 0.0
        self._pew = 0.0
        self._iv = 0.0
        self._iw = 0.0

    def reset(self):
        self._pev = self._pew = self._iv = self._iw = 0.0

    def compute(self, x, y, theta, gx, gy, v_cur, w_cur):
        rho = _dist(x, y, gx, gy)
        alpha = _wrap(math.atan2(gy - y, gx - x) - theta)
        v_des = min(V_MAX, KP_V * rho)
        w_des = KP_W * alpha
        ev = v_des - v_cur
        ew = w_des - w_cur
        self._iv += ev * DT
        self._iw += ew * DT
        av = KP_V * ev + KI_V * self._iv + KD_V * (ev - self._pev) / DT
        aw = KP_W * ew + KI_W * self._iw + KD_W * (ew - self._pew) / DT
        self._pev = ev
        self._pew = ew
        return float(np.clip(av / A_V_MAX, -1.0, 1.0)), float(np.clip(aw / A_W_MAX, -1.0, 1.0))


class TurtleBot3Env(gym.Env):
    """
    Trajectory tracking среда для TurtleBot3 Burger.

    Роботу задаётся случайный сплайн. Задача ППО:
    минимизировать CTE и угловую ошибку вдоль всей кривой.

    При деплое можно передать свои waypoints:
        env.reset(options={"waypoints": [(x0,y0), ..., (xN,yN)]})
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self._pid = _PIDController()
        self._rng = np.random.default_rng()
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        self.v = 0.0
        self.w = 0.0
        self.waypoints = []
        self.obstacles = []
        self._la_idx = 0
        self._prev_cte = 0.0
        self._step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options is not None and "waypoints" in options:
            self.waypoints = list(options["waypoints"])
        else:
            n_ctrl = int(self._rng.integers(3, N_SPLINE_CTRL + 1))
            self.waypoints = _gen_spline_path(self._rng, n_ctrl=n_ctrl)
        sx, sy = self.waypoints[0]
        self.robot_x = sx
        self.robot_y = sy
        if len(self.waypoints) > 1:
            nx, ny = self.waypoints[1]
            self.robot_theta = math.atan2(ny - sy, nx - sx)
        else:
            self.robot_theta = 0.0
        self.robot_theta += float(self._rng.uniform(-0.3, 0.3))
        self.v = 0.0
        self.w = 0.0
        self._la_idx = 1
        self._prev_cte = 0.0
        self._step_count = 0
        self._pid.reset()
        self.obstacles = []
        attempts = 0
        half = ARENA_SIZE / 2.0 - 0.5
        while len(self.obstacles) < N_OBSTACLES and attempts < 300:
            attempts += 1
            ox = float(self._rng.uniform(-half, half))
            oy = float(self._rng.uniform(-half, half))
            too_close = any(_dist(ox, oy, px, py) < OBSTACLE_RADIUS + 0.5 for px, py in self.waypoints[::10])
            if too_close:
                continue
            if all(_dist(ox, oy, ex, ey) >= 2 * OBSTACLE_RADIUS + 0.1 for ex, ey in self.obstacles):
                self.obstacles.append((ox, oy))
        return self._get_obs(), {}

    def step(self, action):
        da_v = float(np.clip(action[0], -1.0, 1.0))
        da_w = float(np.clip(action[1], -1.0, 1.0))
        self._la_idx, lx, ly = _advance_lookahead(self.robot_x, self.robot_y, self.waypoints, self._la_idx, LOOKAHEAD_DIST)
        a_v_pid, a_w_pid = self._pid.compute(self.robot_x, self.robot_y, self.robot_theta, lx, ly, self.v, self.w)
        a_v_total = a_v_pid + PPO_RESIDUAL_SCALE * da_v
        a_w_total = a_w_pid + PPO_RESIDUAL_SCALE * da_w
        self.v = float(np.clip(self.v + a_v_total * A_V_MAX * DT, 0.0, V_MAX))
        self.w = float(np.clip(self.w + a_w_total * A_W_MAX * DT, -W_MAX, W_MAX))
        self.robot_x += self.v * math.cos(self.robot_theta) * DT
        self.robot_y += self.v * math.sin(self.robot_theta) * DT
        self.robot_theta = _wrap(self.robot_theta + self.w * DT)
        half = ARENA_SIZE / 2.0
        self.robot_x = float(np.clip(self.robot_x, -half, half))
        self.robot_y = float(np.clip(self.robot_y, -half, half))
        self._step_count += 1
        seg_idx = max(0, self._la_idx - 1)
        cte, heading_err = _cte_and_heading_err(self.robot_x, self.robot_y, self.robot_theta, self.waypoints, seg_idx)
        d_cte = cte - self._prev_cte
        self._prev_cte = cte
        progress = self._la_idx / max(1, len(self.waypoints) - 1)
        collision = self._check_collision()
        last_x, last_y = self.waypoints[-1]
        finished = _dist(self.robot_x, self.robot_y, last_x, last_y) < FINISH_DIST
        timeout = self._step_count >= MAX_STEPS
        terminated = finished or collision
        truncated = timeout and not terminated
        reward = (-W_CTE * abs(cte) - W_DCTE * abs(d_cte) - W_HEAD * abs(heading_err) - W_ACTION * abs(da_v) - W_ACTION * abs(da_w) + R_TIME)
        if finished:
            reward += R_FINISH
        elif collision:
            reward += R_COLLISION
        info = {
            "is_success": finished,
            "success": finished,
            "collision": collision,
            "cte": cte,
            "d_cte": d_cte,
            "heading_err": heading_err,
            "progress": progress,
            "step_count": self._step_count,
            "v": self.v,
            "w": self.w,
            "la_idx": self._la_idx,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _check_collision(self):
        half = ARENA_SIZE / 2.0
        if abs(self.robot_x) > half - ROBOT_RADIUS or abs(self.robot_y) > half - ROBOT_RADIUS:
            return True
        for ox, oy in self.obstacles:
            if _dist(self.robot_x, self.robot_y, ox, oy) < ROBOT_RADIUS + OBSTACLE_RADIUS:
                return True
        return False

    def _lidar_scan(self):
        angles = np.linspace(0.0, 2 * math.pi, N_LIDAR, endpoint=False)
        distances = np.full(N_LIDAR, LIDAR_MAX, dtype=np.float32)
        for i, angle in enumerate(angles):
            ray = self.robot_theta + angle
            ca, sa = math.cos(ray), math.sin(ray)
            half = ARENA_SIZE / 2.0
            t_min = LIDAR_MAX
            for sign in (1, -1):
                if abs(sa) > 1e-9:
                    t = (sign * half - self.robot_y) / sa
                    if t > 0:
                        xh = self.robot_x + t * ca
                        if abs(xh) <= half:
                            t_min = min(t_min, t)
                if abs(ca) > 1e-9:
                    t = (sign * half - self.robot_x) / ca
                    if t > 0:
                        yh = self.robot_y + t * sa
                        if abs(yh) <= half:
                            t_min = min(t_min, t)
            dist = t_min
            for ox, oy in self.obstacles:
                dx = ox - self.robot_x
                dy = oy - self.robot_y
                proj = dx * ca + dy * sa
                if proj <= 0:
                    continue
                perp2 = dx * dx + dy * dy - proj * proj
                r2 = OBSTACLE_RADIUS ** 2
                if perp2 > r2:
                    continue
                t_ob = proj - math.sqrt(max(0.0, r2 - perp2))
                if 0 < t_ob < dist:
                    dist = t_ob
            distances[i] = min(dist, LIDAR_MAX)
        return distances / LIDAR_MAX

    def _get_obs(self):
        la_idx_safe = min(self._la_idx, len(self.waypoints) - 1)
        lx, ly = self.waypoints[la_idx_safe]
        dx_la = lx - self.robot_x
        dy_la = ly - self.robot_y
        la_dist = math.sqrt(dx_la ** 2 + dy_la ** 2)
        if la_dist > 1e-6:
            dx_la /= la_dist
            dy_la /= la_dist
        seg_idx = max(0, self._la_idx - 1)
        cte, heading_err = _cte_and_heading_err(self.robot_x, self.robot_y, self.robot_theta, self.waypoints, seg_idx)
        d_cte = cte - self._prev_cte
        progress = self._la_idx / max(1, len(self.waypoints) - 1)
        lidar = self._lidar_scan()
        dist_wall = float(np.min(lidar))
        scalars = np.array([
            float(np.clip(cte / ARENA_SIZE, -1.0, 1.0)),
            float(np.clip(d_cte / ARENA_SIZE, -1.0, 1.0)),
            float(np.clip(heading_err / math.pi, -1.0, 1.0)),
            float(np.clip(self.v / V_MAX, 0.0, 1.0)),
            float(np.clip(self.w / W_MAX, -1.0, 1.0)),
            float(np.clip(progress, 0.0, 1.0)),
            float(np.clip(dx_la, -1.0, 1.0)),
            float(np.clip(dy_la, -1.0, 1.0)),
            dist_wall,
            float(np.clip(self.robot_theta / math.pi, -1.0, 1.0)),
        ], dtype=np.float32)
        return np.concatenate([scalars, lidar]).astype(np.float32)

    def render(self): pass
    def close(self): pass


if __name__ == "__main__":
    import time
    print("=" * 55)
    print("  Тест TurtleBot3Env — trajectory tracking")
    print("=" * 55)
    env = TurtleBot3Env()
    print("  obs_dim : " + str(env.observation_space.shape[0]))
    print("  act_dim : " + str(env.action_space.shape[0]))
    assert env.observation_space.shape[0] == OBS_DIM
    obs, _ = env.reset(seed=42)
    print("  obs.shape : " + str(obs.shape))
    print("  waypoints : " + str(len(env.waypoints)) + " точек")
    print("  obstacles : " + str(len(env.obstacles)))
    t0 = time.time()
    total_r = 0.0
    for step in range(MAX_STEPS):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_r += reward
        if terminated or truncated:
            break
    elapsed = time.time() - t0
    print("  Шагов   : " + str(step + 1))
    print("  Reward  : " + str(round(total_r, 2)))
    print("  Progress: " + str(round(info["progress"] * 100, 1)) + "%")
    print("  CTE     : " + str(round(info["cte"], 4)) + " м")
    print("  Success : " + str(info["is_success"]))
    print("  Скорость: " + str(round((step + 1) / elapsed, 0)) + " шаг/с")
    custom_wpts = [(0.0, 0.0), (1.0, 0.5), (2.0, 0.0), (1.5, -0.5)]
    obs2, _ = env.reset(options={"waypoints": custom_wpts})
    print("  Тест пользовательских waypoints: OK, obs=" + str(obs2.shape))
    env.close()
    print()
    print("  OK! Все проверки пройдены.")
    print("=" * 55)