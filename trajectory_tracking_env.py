#!/usr/bin/env python3
# ДИНАМИКА: уравнения Ньютона-Эйлера. F = ma, T = Iα.
# Интеграция: a -> v -> (x, y, theta).
#
# Режимы:
#   pid    — классический PID-регулятор;
#   ppo    — чистый PPO без поддержки PID;
#   hybrid — PID + остаточная корректирующая политика PPO.
#
# Исправления:
#   1) PPO больше не получает выгоду от "долгого существования" без финиша.
#   2) Pure PPO получает полный диапазон силы и момента.
#   3) Hybrid PPO получает PID-поддержку, но учится полезной остаточной поправке.
#   4) Curriculum управляется через set_training_progress().
#   5) Наблюдение стало более информативным для PPO.
#   6) d_cte в observation теперь считается корректно.

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.interpolate import CubicSpline


# ============================================================
# ФИЗИЧЕСКИЕ ПАРАМЕТРЫ TURTLEBOT3
# ============================================================

MASS = 1.5
INERTIA_Z = 0.012

WHEEL_RADIUS = 0.033
WHEEL_BASE = 0.160

K_FRICTION_V = 0.8
K_FRICTION_W = 0.02
K_ROLLING_RES = 0.02

V_MAX = 0.22
W_MAX = 2.84

DT = 0.1

# Максимальные ускорения для нормировки управляющих воздействий
A_V_MAX = 0.5      # [м/с^2]
A_W_MAX = 6.0      # [рад/с^2]

F_MAX = MASS * A_V_MAX
T_MAX = INERTIA_Z * A_W_MAX


# ============================================================
# ПАРАМЕТРЫ СРЕДЫ
# ============================================================

ARENA_SIZE = 5.0

LIDAR_MAX = 3.5
N_LIDAR = 24

# 14 скаляров + 24 лидара = 38
OBS_DIM = 38

ROBOT_RADIUS = 0.11
OBSTACLE_RADIUS = 0.32

MAX_STEPS = 900
N_OBSTACLES = 6

N_SPLINE_CTRL = 6
N_SPLINE_DENSE = 240

LOOKAHEAD_DIST = 0.45
FINISH_DIST = 0.30


# ============================================================
# МАСШТАБЫ ДЕЙСТВИЙ PPO
# ============================================================

# В hybrid PPO — остаточный регулятор, поэтому действие должно быть меньше,
# чем в pure PPO. Но оно не должно быть слишком маленьким, иначе PPO почти
# не влияет на итоговое движение.
PPO_FORCE_SCALE_HYBRID = 0.40
PPO_TORQUE_SCALE_HYBRID = 0.40

# В pure PPO агент полностью управляет роботом.
PPO_FORCE_SCALE_PURE = 1.00
PPO_TORQUE_SCALE_PURE = 1.00


# ============================================================
# PID-ПАРАМЕТРЫ
# ============================================================

KP_V = 1.4
KI_V = 0.0
KD_V = 0.08

KP_W = 3.2
KI_W = 0.0
KD_W = 0.18


# ============================================================
# REWARD SHAPING
# ============================================================

R_FINISH = 320.0
R_COLLISION = -120.0
R_TIMEOUT = -90.0
R_TIME = -0.02

W_CTE = 0.45
W_DCTE = 0.08
W_HEAD = 0.18

W_ACTION_PPO = 0.010
W_ACTION_HYBRID = 0.006
W_DACTION = 0.006

W_BACK = 0.08
W_STAY = 0.04
W_INT_CTE = 0.010

CTE_SUCCESS_TOL = 0.18
HEAD_SUCCESS_TOL = 0.50

TRACK_SCORE_CTE = 0.25
TRACK_SCORE_HEAD = 0.45
TRACK_SCORE_PROGRESS = 0.30


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _smooth_sign(x: float, eps: float = 0.03) -> float:
    return math.tanh(x / max(eps, 1e-9))


def _cte_and_heading_err(rx, ry, rtheta, pts, idx):
    idx = int(np.clip(idx, 0, len(pts) - 1))

    ax, ay = pts[idx]
    bx, by = pts[min(idx + 1, len(pts) - 1)]

    dx = bx - ax
    dy = by - ay

    seg_len = math.sqrt(dx * dx + dy * dy)
    if seg_len < 1e-6:
        return 0.0, 0.0, 0.0

    cte = ((rx - ax) * (-dy) + (ry - ay) * dx) / seg_len
    seg_angle = math.atan2(dy, dx)
    heading_err = _wrap(rtheta - seg_angle)

    return cte, heading_err, seg_angle


def _advance_lookahead(rx, ry, pts, idx, lookahead):
    idx = int(np.clip(idx, 0, len(pts) - 1))

    while idx < len(pts) - 1:
        lx, ly = pts[idx]
        if _dist(rx, ry, lx, ly) < lookahead:
            idx += 1
        else:
            break

    idx = min(idx, len(pts) - 1)
    return idx, pts[idx][0], pts[idx][1]


def _nearest_waypoint_idx(rx, ry, pts, start_idx=0, back_window=8, forward_window=70):
    """
    Поиск ближайшей точки траектории в локальном окне.

    Это стабильнее, чем считать progress только по lookahead,
    потому что lookahead может перескочить или зависнуть при сложном движении.
    """
    n = len(pts)

    lo = max(0, int(start_idx) - back_window)
    hi = min(n, int(start_idx) + forward_window)

    if hi <= lo:
        lo, hi = 0, n

    best_i = lo
    best_d2 = float("inf")

    for i in range(lo, hi):
        dx = rx - pts[i][0]
        dy = ry - pts[i][1]
        d2 = dx * dx + dy * dy

        if d2 < best_d2:
            best_d2 = d2
            best_i = i

    return best_i


def _gen_spline(rng, dense=N_SPLINE_DENSE, difficulty=1.0):
    half = ARENA_SIZE / 2.0 - 0.7

    xs = np.linspace(
        float(rng.uniform(-half, -1.0)),
        float(rng.uniform(1.0, half)),
        N_SPLINE_CTRL,
    )

    if rng.random() < 0.5:
        xs = xs[::-1]

    ys = rng.uniform(-half * difficulty, half * difficulty, size=N_SPLINE_CTRL)

    noise = 0.5 * (1.0 - difficulty)
    ys[1:-1] += rng.uniform(
        -1.0 + noise,
        1.0 - noise,
        size=N_SPLINE_CTRL - 2,
    )

    xs = xs + 0.35 * np.sin(
        np.linspace(0, rng.uniform(1.5, 4.5) * np.pi, N_SPLINE_CTRL)
    )

    t = np.zeros(N_SPLINE_CTRL)

    for i in range(1, N_SPLINE_CTRL):
        dx = xs[i] - xs[i - 1]
        dy = ys[i] - ys[i - 1]
        t[i] = t[i - 1] + math.sqrt(dx * dx + dy * dy)

    if t[-1] < 1e-6:
        t = np.linspace(0, 1, N_SPLINE_CTRL)

    csx = CubicSpline(t, xs, bc_type="natural")
    csy = CubicSpline(t, ys, bc_type="natural")

    td = np.linspace(t[0], t[-1], dense)

    px = np.clip(csx(td), -half, half)
    py = np.clip(csy(td), -half, half)

    return list(zip(px.tolist(), py.tolist()))


def _gen_polyline(rng, dense=N_SPLINE_DENSE):
    half = ARENA_SIZE / 2.0 - 0.7
    n_ctrl = int(rng.integers(4, 7))

    ctrl = [
        (float(rng.uniform(-half, half)), float(rng.uniform(-half, half)))
        for _ in range(n_ctrl)
    ]

    ctrl[0] = (
        float(rng.uniform(-half, -1.0)),
        float(rng.uniform(-half, half)),
    )
    ctrl[-1] = (
        float(rng.uniform(1.0, half)),
        float(rng.uniform(-half, half)),
    )

    pts = []
    seg_n = max(15, dense // (n_ctrl - 1))

    for i in range(n_ctrl - 1):
        x1, y1 = ctrl[i]
        x2, y2 = ctrl[i + 1]

        for a in np.linspace(0.0, 1.0, seg_n, endpoint=False):
            pts.append((x1 * (1 - a) + x2 * a, y1 * (1 - a) + y2 * a))

    pts.append(ctrl[-1])

    xs = np.clip(np.array([p[0] for p in pts]), -half, half)
    ys = np.clip(np.array([p[1] for p in pts]), -half, half)

    return list(zip(xs.tolist(), ys.tolist()))


def _insert_reverse_section(pts, rng):
    pts = list(pts)

    if len(pts) < 8:
        return pts, False

    i1 = int(rng.integers(len(pts) // 4, len(pts) // 2))
    i2 = min(len(pts) - 2, i1 + int(rng.integers(8, 22)))

    bump = []

    for i, (x, y) in enumerate(pts[i1:i2]):
        k = (i - 0.5 * (i2 - i1)) / max(1, (i2 - i1))
        bump.append((x - 0.25 * k, y + 0.15 * math.sin(i * 0.5)))

    pts[i1:i2] = bump
    return pts, True


def _track_following_score(cte, heading_err, progress):
    c = math.exp(-abs(cte) / TRACK_SCORE_CTE)
    h = math.exp(-abs(heading_err) / TRACK_SCORE_HEAD)
    p = max(0.0, min(1.0, progress))

    return float(
        TRACK_SCORE_CTE * c
        + TRACK_SCORE_HEAD * h
        + TRACK_SCORE_PROGRESS * p
    )


class _PIDController:
    def __init__(self):
        self.reset()

    def reset(self):
        self._pev = 0.0
        self._pew = 0.0
        self._iv = 0.0
        self._iw = 0.0

    def compute(self, x, y, theta, gx, gy, v_cur, w_cur):
        rho = _dist(x, y, gx, gy)
        alpha = _wrap(math.atan2(gy - y, gx - x) - theta)

        # Если робот сильно не сонаправлен с целью, линейную скорость уменьшаем.
        align = max(0.15, math.cos(alpha))

        v_des = V_MAX * math.tanh(KP_V * rho) * align
        w_des = float(np.clip(KP_W * alpha, -W_MAX, W_MAX))

        ev = v_des - v_cur
        ew = w_des - w_cur

        self._iv += ev * DT
        self._iw += ew * DT

        # Anti-windup
        self._iv = float(np.clip(self._iv, -0.5, 0.5))
        self._iw = float(np.clip(self._iw, -1.0, 1.0))

        av = KP_V * ev + KI_V * self._iv + KD_V * (ev - self._pev) / DT
        aw = KP_W * ew + KI_W * self._iw + KD_W * (ew - self._pew) / DT

        self._pev = ev
        self._pew = ew

        return (
            float(np.clip(av / A_V_MAX, -1.0, 1.0)),
            float(np.clip(aw / A_W_MAX, -1.0, 1.0)),
        )


class TurtleBot3Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, eval_mode=False, controller_mode="hybrid", eval_difficulty=1.0):
        super().__init__()

        if controller_mode not in ("pid", "ppo", "hybrid"):
            raise ValueError("controller_mode must be one of: 'pid', 'ppo', 'hybrid'")

        self.eval_mode = bool(eval_mode)
        self.controller_mode = controller_mode
        self.eval_difficulty = float(np.clip(eval_difficulty, 0.25, 1.0))

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )

        self._pid = _PIDController()
        self._rng = np.random.default_rng()

        self.training_progress = 0.0

        self.waypoints = []
        self.obstacles = []

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

        self.v = 0.0
        self.w = 0.0

        self._path_idx = 0
        self._la_idx = 1

        self._prev_progress = 0.0
        self._prev_goal_dist = 0.0
        self._prev_cte = 0.0
        self._last_d_cte = 0.0
        self._prev_heading_err = None

        self._last_pid_av = 0.0
        self._last_pid_aw = 0.0

        self._prev_action = np.zeros(2, dtype=np.float32)

        self._step_count = 0
        self._track_score_sum = 0.0
        self._track_score_steps = 0
        self.integral_cte = 0.0

    def set_training_progress(self, progress: float):
        """
        Вызывается из TrainingProgressCallback.

        Важно:
        при SubprocVecEnv этот метод должен вызываться через env_method(),
        иначе curriculum и adaptive penalties не обновляются внутри рабочих процессов.
        """
        self.training_progress = float(np.clip(progress, 0.0, 1.0))

    def _sample_difficulty(self, options):
        if self.eval_mode:
            difficulty = self.eval_difficulty
        else:
            if self.controller_mode == "ppo":
                # Pure PPO начинает с более простой задачи.
                start = 0.25
            elif self.controller_mode == "hybrid":
                # Hybrid получает PID-поддержку, но PPO всё равно должен учиться.
                start = 0.35
            else:
                start = 0.45

            difficulty = start + (1.0 - start) * self.training_progress

        if options is not None:
            difficulty = float(options.get("difficulty", difficulty))

        return float(np.clip(difficulty, 0.25, 1.0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self._rng = np.random.default_rng(seed)

        difficulty = self._sample_difficulty(options)

        mode = options.get("mode") if options else None

        if mode is None:
            if (not self.eval_mode) and self.controller_mode == "ppo" and difficulty < 0.55:
                # На раннем обучении pure PPO чаще видит плавные траектории.
                mode = 0
            else:
                mode = int(self._rng.integers(0, 3))

        if options is not None and "waypoints" in options:
            self.waypoints = list(options["waypoints"])
        else:
            dense = 260 if self.eval_mode else N_SPLINE_DENSE

            if mode == 0:
                self.waypoints = _gen_spline(
                    self._rng,
                    dense=dense,
                    difficulty=difficulty,
                )
            elif mode == 1:
                self.waypoints = _gen_polyline(
                    self._rng,
                    dense=dense,
                )
            else:
                pts = _gen_spline(
                    self._rng,
                    dense=dense,
                    difficulty=difficulty,
                )

                if difficulty > 0.78:
                    self.waypoints, _ = _insert_reverse_section(pts, self._rng)
                else:
                    self.waypoints = pts

        sx, sy = self.waypoints[0]
        nx, ny = self.waypoints[1] if len(self.waypoints) > 1 else (sx + 0.1, sy)

        if self.eval_mode:
            heading_noise = 0.45
        else:
            heading_noise = 0.12 + 0.33 * difficulty

        self.robot_x = float(sx)
        self.robot_y = float(sy)
        self.robot_theta = (
            math.atan2(ny - sy, nx - sx)
            + float(self._rng.uniform(-heading_noise, heading_noise))
        )

        self.v = 0.0
        self.w = 0.0

        self._path_idx = 0
        self._la_idx = 1

        self._prev_progress = 0.0
        self._prev_cte = 0.0
        self._last_d_cte = 0.0
        self._prev_heading_err = None

        self._last_pid_av = 0.0
        self._last_pid_aw = 0.0

        self._prev_action = np.zeros(2, dtype=np.float32)

        self._step_count = 0
        self._track_score_sum = 0.0
        self._track_score_steps = 0
        self.integral_cte = 0.0

        self._pid.reset()
        self.obstacles = []

        if difficulty > 0.85:
            n_obs = int(round(N_OBSTACLES * difficulty))
        else:
            n_obs = 0

        half = ARENA_SIZE / 2.0 - 0.45
        attempts = 0

        while len(self.obstacles) < n_obs and attempts < 600:
            attempts += 1

            ox = float(self._rng.uniform(-half, half))
            oy = float(self._rng.uniform(-half, half))

            if any(
                _dist(ox, oy, px, py) < OBSTACLE_RADIUS + 0.50
                for px, py in self.waypoints[::12]
            ):
                continue

            if all(
                _dist(ox, oy, ex, ey) >= 2 * OBSTACLE_RADIUS + 0.15
                for ex, ey in self.obstacles
            ):
                self.obstacles.append((ox, oy))

        if not self.eval_mode:
            self._mass = float(self._rng.uniform(1.35, 1.65))
            self._inertia_z = float(self._rng.uniform(0.010, 0.014))
            self._k_friction_v = float(self._rng.uniform(0.65, 0.95))
            self._k_friction_w = float(self._rng.uniform(0.016, 0.024))
            self._k_rolling_res = float(self._rng.uniform(0.015, 0.025))
            self._f_max = self._mass * A_V_MAX
            self._t_max = self._inertia_z * A_W_MAX
        else:
            self._mass = MASS
            self._inertia_z = INERTIA_Z
            self._k_friction_v = K_FRICTION_V
            self._k_friction_w = K_FRICTION_W
            self._k_rolling_res = K_ROLLING_RES
            self._f_max = F_MAX
            self._t_max = T_MAX

        last_x, last_y = self.waypoints[-1]
        self._prev_goal_dist = _dist(self.robot_x, self.robot_y, last_x, last_y)

        return self._get_obs(), {}

    def _update_progress_indices(self):
        nearest_idx = _nearest_waypoint_idx(
            self.robot_x,
            self.robot_y,
            self.waypoints,
            start_idx=self._path_idx,
        )

        self._path_idx = max(self._path_idx, nearest_idx)
        self._la_idx = max(self._la_idx, self._path_idx + 1)

        self._la_idx, lx, ly = _advance_lookahead(
            self.robot_x,
            self.robot_y,
            self.waypoints,
            self._la_idx,
            LOOKAHEAD_DIST,
        )

        return lx, ly

    def _action_to_force_torque(self, da_v, da_w, lx, ly):
        a_v_pid = 0.0
        a_w_pid = 0.0

        if self.controller_mode in ("pid", "hybrid"):
            a_v_pid, a_w_pid = self._pid.compute(
                self.robot_x,
                self.robot_y,
                self.robot_theta,
                lx,
                ly,
                self.v,
                self.w,
            )

        self._last_pid_av = float(a_v_pid)
        self._last_pid_aw = float(a_w_pid)

        F_pid = a_v_pid * self._f_max
        T_pid = a_w_pid * self._t_max

        if self.controller_mode == "ppo":
            force_scale = PPO_FORCE_SCALE_PURE
            torque_scale = PPO_TORQUE_SCALE_PURE
        else:
            force_scale = PPO_FORCE_SCALE_HYBRID
            torque_scale = PPO_TORQUE_SCALE_HYBRID

        F_ppo = force_scale * da_v * self._f_max
        T_ppo = torque_scale * da_w * self._t_max

        if self.controller_mode == "pid":
            return F_pid, T_pid

        if self.controller_mode == "ppo":
            return F_ppo, T_ppo

        return F_pid + F_ppo, T_pid + T_ppo

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        da_v = float(np.clip(action[0], -1.0, 1.0))
        da_w = float(np.clip(action[1], -1.0, 1.0))

        old_progress = self._prev_progress

        lx, ly = self._update_progress_indices()
        old_la_dist = _dist(self.robot_x, self.robot_y, lx, ly)

        F_cmd, T_cmd = self._action_to_force_torque(da_v, da_w, lx, ly)

        F_fric_v = (
            -self._k_friction_v * self.v
            - self._k_rolling_res * self._mass * 9.81 * _smooth_sign(self.v)
        )
        T_fric_w = -self._k_friction_w * self.w

        a_linear = (F_cmd + F_fric_v) / self._mass
        a_angular = (T_cmd + T_fric_w) / self._inertia_z

        self.v = float(np.clip(self.v + a_linear * DT, -V_MAX, V_MAX))
        self.w = float(np.clip(self.w + a_angular * DT, -W_MAX, W_MAX))

        self.robot_x += self.v * math.cos(self.robot_theta) * DT
        self.robot_y += self.v * math.sin(self.robot_theta) * DT
        self.robot_theta = _wrap(self.robot_theta + self.w * DT)

        half = ARENA_SIZE / 2.0
        self.robot_x = float(np.clip(self.robot_x, -half, half))
        self.robot_y = float(np.clip(self.robot_y, -half, half))

        self._step_count += 1

        lx, ly = self._update_progress_indices()
        new_la_dist = _dist(self.robot_x, self.robot_y, lx, ly)

        seg_idx = max(0, self._path_idx)
        cte, heading_err, _ = _cte_and_heading_err(
            self.robot_x,
            self.robot_y,
            self.robot_theta,
            self.waypoints,
            seg_idx,
        )

        d_cte = cte - self._prev_cte
        self._last_d_cte = float(d_cte)

        curvature = (
            abs(_wrap(heading_err - self._prev_heading_err)) / DT
            if self._prev_heading_err is not None
            else 0.0
        )

        self._prev_heading_err = heading_err
        self._prev_cte = cte

        self.integral_cte += abs(cte) * DT

        progress = self._path_idx / max(1, len(self.waypoints) - 1)
        progress = float(np.clip(progress, 0.0, 1.0))

        delta_progress = progress - old_progress
        self._prev_progress = progress

        track_score = _track_following_score(cte, heading_err, progress)

        self._track_score_sum += track_score
        self._track_score_steps += 1

        last_x, last_y = self.waypoints[-1]
        goal_dist = _dist(self.robot_x, self.robot_y, last_x, last_y)

        d_goal = self._prev_goal_dist - goal_dist
        self._prev_goal_dist = goal_dist

        collision = self._check_collision()

        finished = (
            goal_dist < FINISH_DIST
            and abs(cte) < CTE_SUCCESS_TOL
            and abs(heading_err) < HEAD_SUCCESS_TOL
        ) or (
            progress >= 0.995
            and goal_dist < FINISH_DIST * 1.35
            and abs(cte) < CTE_SUCCESS_TOL * 1.35
        )

        timeout = self._step_count >= MAX_STEPS

        terminated = bool(finished or collision)
        truncated = bool(timeout and not terminated)

        adaptive = float(np.clip(0.45 + 0.55 * self.training_progress, 0.45, 1.0))

        progress_reward = 35.0 * max(0.0, delta_progress)

        lookahead_reward = 1.5 * float(
            np.clip(
                (old_la_dist - new_la_dist) / max(LOOKAHEAD_DIST, 1e-6),
                -1.0,
                1.0,
            )
        )

        if progress > 0.75:
            goal_reward = 2.0 * float(
                np.clip(
                    d_goal / max(V_MAX * DT, 1e-6),
                    -1.0,
                    1.0,
                )
            )
        else:
            goal_reward = 0.0

        alignment_reward = 0.05 * math.cos(heading_err)

        action_vec = np.array([da_v, da_w], dtype=np.float32)
        d_action = float(np.linalg.norm(action_vec - self._prev_action, ord=1))
        self._prev_action = action_vec

        if self.controller_mode == "hybrid":
            action_penalty = W_ACTION_HYBRID
        else:
            action_penalty = W_ACTION_PPO

        reward = (
            progress_reward
            + lookahead_reward
            + goal_reward
            + alignment_reward
            + 0.20 * track_score
            - W_CTE * adaptive * abs(cte)
            - W_DCTE * abs(d_cte)
            - W_HEAD * adaptive * abs(heading_err)
            - action_penalty * (abs(da_v) + abs(da_w))
            - W_DACTION * d_action
            - W_INT_CTE * self.integral_cte
            - 0.12 * curvature * abs(cte)
            + R_TIME
        )

        if self.v < -0.01:
            reward -= W_BACK * abs(self.v) / max(V_MAX, 1e-6)

        if abs(self.v) < 0.015 and progress < 0.95:
            reward -= W_STAY

        if delta_progress <= 1e-6 and new_la_dist >= old_la_dist:
            reward -= 0.03

        if finished:
            reward += R_FINISH
        elif collision:
            reward += R_COLLISION
        elif truncated:
            reward += R_TIMEOUT

        info = {
            "is_success": bool(finished),
            "success": bool(finished),
            "collision": bool(collision),
            "timeout": bool(truncated),
            "cte": float(cte),
            "d_cte": float(d_cte),
            "heading_err": float(heading_err),
            "progress": float(progress),
            "delta_progress": float(delta_progress),
            "goal_dist": float(goal_dist),
            "track_following_score": float(track_score),
            "mean_track_following_score": float(
                self._track_score_sum / max(1, self._track_score_steps)
            ),
            "step_count": int(self._step_count),
            "v": float(self.v),
            "w": float(self.w),
            "la_idx": int(self._la_idx),
            "path_idx": int(self._path_idx),
            "backward": bool(self.v < 0),
            "reverse_episode": False,
            "controller_mode": self.controller_mode,
            "adaptive_factor": float(adaptive),
            "pid_av": float(self._last_pid_av),
            "pid_aw": float(self._last_pid_aw),
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _check_collision(self):
        half = ARENA_SIZE / 2.0

        if abs(self.robot_x) > half - ROBOT_RADIUS:
            return True

        if abs(self.robot_y) > half - ROBOT_RADIUS:
            return True

        return any(
            _dist(self.robot_x, self.robot_y, ox, oy) < ROBOT_RADIUS + OBSTACLE_RADIUS
            for ox, oy in self.obstacles
        )

    def _lidar_scan(self):
        angles = np.linspace(0.0, 2 * math.pi, N_LIDAR, endpoint=False)
        distances = np.full(N_LIDAR, LIDAR_MAX, dtype=np.float32)

        half = ARENA_SIZE / 2.0

        for i, angle in enumerate(angles):
            ray = self.robot_theta + angle
            ca, sa = math.cos(ray), math.sin(ray)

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

        dx = lx - self.robot_x
        dy = ly - self.robot_y

        la_dist = math.sqrt(dx * dx + dy * dy)

        if la_dist > 1e-6:
            dx /= la_dist
            dy /= la_dist

        # Направление на lookahead в системе координат робота.
        c = math.cos(self.robot_theta)
        s = math.sin(self.robot_theta)

        dx_body = c * dx + s * dy
        dy_body = -s * dx + c * dy

        seg_idx = max(0, self._path_idx)

        cte, heading_err, _ = _cte_and_heading_err(
            self.robot_x,
            self.robot_y,
            self.robot_theta,
            self.waypoints,
            seg_idx,
        )

        progress = self._path_idx / max(1, len(self.waypoints) - 1)
        progress = float(np.clip(progress, 0.0, 1.0))

        lidar = self._lidar_scan()
        dist_wall = float(np.min(lidar))

        last_x, last_y = self.waypoints[-1]
        goal_dist = _dist(self.robot_x, self.robot_y, last_x, last_y)

        mean_track_score = self._track_score_sum / max(1, self._track_score_steps)

        # 14 скаляров + 24 лидара = 38.
        # Для hybrid добавлены pid_av и pid_aw, чтобы PPO видел действие базового PID
        # и учился именно остаточной поправке.
        # Для pure PPO эти признаки равны 0.
        scalars = np.array([
            np.clip(cte / ARENA_SIZE, -1.0, 1.0),
            np.clip(self._last_d_cte / ARENA_SIZE, -1.0, 1.0),
            np.clip(heading_err / math.pi, -1.0, 1.0),
            np.clip(self.v / V_MAX, -1.0, 1.0),
            np.clip(self.w / W_MAX, -1.0, 1.0),
            np.clip(progress, 0.0, 1.0),
            np.clip(dx_body, -1.0, 1.0),
            np.clip(dy_body, -1.0, 1.0),
            np.clip(dist_wall, 0.0, 1.0),
            np.clip(goal_dist / ARENA_SIZE, 0.0, 1.0),
            np.clip(la_dist / LOOKAHEAD_DIST, 0.0, 2.0) / 2.0,
            np.clip(mean_track_score, 0.0, 1.0),
            np.clip(self._last_pid_av, -1.0, 1.0),
            np.clip(self._last_pid_aw, -1.0, 1.0),
        ], dtype=np.float32)

        obs = np.concatenate([scalars, lidar]).astype(np.float32)

        assert obs.shape == (OBS_DIM,), f"obs shape mismatch: {obs.shape} != ({OBS_DIM},)"

        return obs

    def render(self):
        pass

    def close(self):
        pass