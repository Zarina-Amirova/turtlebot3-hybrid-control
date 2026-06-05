#!/usr/bin/env python3
"""
Запускает обученную PPO/Hybrid политику в Gazebo через ROS 2.

Использование:
  python3 run_policy_gazebo.py \
    --model logs/YYYY-MM-DD_HH-MM-SS/best_model/best_model.zip \
    --waypoints path/to/trajectory.csv \
    --mode hybrid
"""

import argparse
import csv
import math
import threading
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Path as NavPath
except ImportError:
    raise RuntimeError("ROS 2 не найден. source /opt/ros/humble/setup.bash")

from stable_baselines3 import PPO


# ============================================================
# Те же константы, что в trajectory_tracking_env.py
# ============================================================
ARENA_SIZE   = 5.0
V_MAX        = 0.22
W_MAX        = 2.84
LOOKAHEAD_DIST = 0.45
FINISH_DIST  = 0.30
LIDAR_MAX    = 3.5
N_LIDAR      = 24
OBS_DIM      = 38
DT           = 0.1

CTE_SUCCESS_TOL  = 0.18
HEAD_SUCCESS_TOL = 0.50

TRACK_SCORE_CTE      = 0.25
TRACK_SCORE_HEAD     = 0.45
TRACK_SCORE_PROGRESS = 0.30


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _dist(x1, y1, x2, y2):
    return math.sqrt((x1-x2)**2 + (y1-y2)**2)


def _cte_and_heading_err(rx, ry, rtheta, pts, idx):
    idx = int(np.clip(idx, 0, len(pts)-1))
    ax, ay = pts[idx]
    bx, by = pts[min(idx+1, len(pts)-1)]
    dx, dy = bx-ax, by-ay
    seg_len = math.sqrt(dx*dx + dy*dy)
    if seg_len < 1e-6:
        return 0.0, 0.0, 0.0
    cte = ((rx-ax)*(-dy) + (ry-ay)*dx) / seg_len
    seg_angle = math.atan2(dy, dx)
    heading_err = _wrap(rtheta - seg_angle)
    return cte, heading_err, seg_angle


def _nearest_waypoint_idx(rx, ry, pts, start_idx=0, back_window=8, forward_window=70):
    n = len(pts)
    lo = max(0, int(start_idx) - back_window)
    hi = min(n, int(start_idx) + forward_window)
    best_i, best_d2 = lo, float("inf")
    for i in range(lo, hi):
        d2 = (rx-pts[i][0])**2 + (ry-pts[i][1])**2
        if d2 < best_d2:
            best_d2, best_i = d2, i
    return best_i


def _advance_lookahead(rx, ry, pts, idx, lookahead):
    idx = int(np.clip(idx, 0, len(pts)-1))
    while idx < len(pts)-1:
        if _dist(rx, ry, pts[idx][0], pts[idx][1]) < lookahead:
            idx += 1
        else:
            break
    idx = min(idx, len(pts)-1)
    return idx, pts[idx][0], pts[idx][1]


def _track_following_score(cte, heading_err, progress):
    c = math.exp(-abs(cte) / TRACK_SCORE_CTE)
    h = math.exp(-abs(heading_err) / TRACK_SCORE_HEAD)
    p = max(0.0, min(1.0, progress))
    return TRACK_SCORE_CTE*c + TRACK_SCORE_HEAD*h + TRACK_SCORE_PROGRESS*p


def load_waypoints_csv(path):
    pts = []
    with open(path) as f:
        for row in csv.DictReader(f):
            pts.append((float(row["x_m"]), float(row["y_m"])))
    return pts


# ============================================================
# ROS 2 узел
# ============================================================
class PolicyNode(Node):
    def __init__(self, model, waypoints, controller_mode, deterministic):
        super().__init__("policy_gazebo_node")

        self.model = model
        self.waypoints = waypoints
        self.controller_mode = controller_mode
        self.deterministic = deterministic

        # Состояние робота (из /odom)
        self.robot_x     = 0.0
        self.robot_y     = 0.0
        self.robot_theta = 0.0
        self.v           = 0.0
        self.w           = 0.0

        # Лидар (из /scan)
        self.lidar_norm = np.ones(N_LIDAR, dtype=np.float32)

        # Внутренние индексы пути
        self._path_idx = 0
        self._la_idx   = 1

        # Для obs
        self._last_cte       = 0.0
        self._last_d_cte     = 0.0
        self._track_sum      = 0.0
        self._track_steps    = 0
        self._last_pid_av    = 0.0
        self._last_pid_aw    = 0.0

        self._lock = threading.Lock()
        self._odom_ready = False

        # Подписки
        self.create_subscription(Odometry,   "/odom", self._odom_cb,  10)
        self.create_subscription(LaserScan,  "/scan", self._lidar_cb, 10)
        self.create_subscription(NavPath,    "/waypoints", self._path_cb, 10)

        # Публикация
        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Таймер 10 Hz (DT=0.1)
        self._timer = self.create_timer(DT, self._step)

        self.get_logger().info(
            f"PolicyNode готов. Режим: {controller_mode}. "
            f"Waypoints: {len(waypoints)}. "
            f"Deterministic: {deterministic}"
        )

    # ----------------------------------------------------------
    def _odom_cb(self, msg):
        with self._lock:
            self.robot_x = msg.pose.pose.position.x
            self.robot_y = msg.pose.pose.position.y

            q = msg.pose.pose.orientation
            siny = 2.0*(q.w*q.z + q.x*q.y)
            cosy = 1.0 - 2.0*(q.y*q.y + q.z*q.z)
            self.robot_theta = math.atan2(siny, cosy)

            self.v = msg.twist.twist.linear.x
            self.w = msg.twist.twist.angular.z
            self._odom_ready = True

    def _lidar_cb(self, msg):
        """
        Конвертируем LaserScan в N_LIDAR=24 лучей.
        TurtleBot3 Burger имеет 360 лучей — берём каждый 15-й.
        """
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges = np.where(np.isfinite(ranges), ranges, LIDAR_MAX)
        ranges = np.clip(ranges, 0.0, LIDAR_MAX)

        n = len(ranges)
        if n == 0:
            return

        indices = np.round(np.linspace(0, n-1, N_LIDAR)).astype(int)
        sampled = ranges[indices]

        with self._lock:
            self.lidar_norm = (sampled / LIDAR_MAX).astype(np.float32)

    def _path_cb(self, msg):
        """Принимаем новую траекторию из Trajectory Painter."""
        pts = []
        for ps in msg.poses:
            pts.append((ps.pose.position.x, ps.pose.position.y))
        if len(pts) >= 2:
            with self._lock:
                self.waypoints  = pts
                self._path_idx  = 0
                self._la_idx    = 1
                self._last_cte  = 0.0
                self._last_d_cte = 0.0
                self._track_sum = 0.0
                self._track_steps = 0
            self.get_logger().info(f"Получена новая траектория: {len(pts)} точек")

    # ----------------------------------------------------------
    def _build_obs(self):
        """Строит observation ТОЧНО в формате TurtleBot3Env._get_obs()."""
        with self._lock:
            rx, ry, rtheta = self.robot_x, self.robot_y, self.robot_theta
            v, w = self.v, self.w
            lidar = self.lidar_norm.copy()
            pts = self.waypoints

        # Обновляем индексы прогресса
        nearest = _nearest_waypoint_idx(rx, ry, pts, self._path_idx)
        self._path_idx = max(self._path_idx, nearest)
        self._la_idx   = max(self._la_idx, self._path_idx + 1)
        self._la_idx, lx, ly = _advance_lookahead(rx, ry, pts, self._la_idx, LOOKAHEAD_DIST)

        la_dist = _dist(rx, ry, lx, ly)
        dx = (lx - rx) / max(la_dist, 1e-6)
        dy = (ly - ry) / max(la_dist, 1e-6)

        c, s = math.cos(rtheta), math.sin(rtheta)
        dx_body =  c*dx + s*dy
        dy_body = -s*dx + c*dy

        seg_idx = max(0, self._path_idx)
        cte, heading_err, _ = _cte_and_heading_err(rx, ry, rtheta, pts, seg_idx)

        d_cte = cte - self._last_cte
        self._last_d_cte = d_cte
        self._last_cte = cte

        progress = float(np.clip(self._path_idx / max(1, len(pts)-1), 0.0, 1.0))

        track_score = _track_following_score(cte, heading_err, progress)
        self._track_sum   += track_score
        self._track_steps += 1
        mean_track = self._track_sum / max(1, self._track_steps)

        dist_wall = float(np.min(lidar))
        goal_dist = _dist(rx, ry, pts[-1][0], pts[-1][1])

        # pid_av / pid_aw = 0 для pure PPO, 0 для hybrid если нет PID-узла
        # (PID работал только в симуляции; в Gazebo TurtleBot3 управляется через cmd_vel)
        pid_av = self._last_pid_av
        pid_aw = self._last_pid_aw

        scalars = np.array([
            np.clip(cte / ARENA_SIZE,         -1.0, 1.0),
            np.clip(d_cte / ARENA_SIZE,        -1.0, 1.0),
            np.clip(heading_err / math.pi,     -1.0, 1.0),
            np.clip(v / V_MAX,                 -1.0, 1.0),
            np.clip(w / W_MAX,                 -1.0, 1.0),
            np.clip(progress,                   0.0, 1.0),
            np.clip(dx_body,                   -1.0, 1.0),
            np.clip(dy_body,                   -1.0, 1.0),
            np.clip(dist_wall,                  0.0, 1.0),
            np.clip(goal_dist / ARENA_SIZE,     0.0, 1.0),
            np.clip(la_dist / LOOKAHEAD_DIST,   0.0, 2.0) / 2.0,
            np.clip(mean_track,                 0.0, 1.0),
            np.clip(pid_av,                    -1.0, 1.0),
            np.clip(pid_aw,                    -1.0, 1.0),
        ], dtype=np.float32)

        obs = np.concatenate([scalars, lidar]).astype(np.float32)
        assert obs.shape == (OBS_DIM,)
        return obs, lx, ly, cte, heading_err, progress, goal_dist

    def _step(self):
        if not self._odom_ready or len(self.waypoints) < 2:
            return

        obs, lx, ly, cte, heading_err, progress, goal_dist = self._build_obs()

        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        av = float(np.clip(action[0], -1.0, 1.0))
        aw = float(np.clip(action[1], -1.0, 1.0))

        # Конвертируем нормированное действие в реальные скорости
        # (политика обучалась на ускорениях, но в Gazebo удобнее слать скорости)
        cmd = Twist()
        cmd.linear.x  = float(np.clip(av * V_MAX, -V_MAX, V_MAX))
        cmd.angular.z = float(np.clip(aw * W_MAX, -W_MAX, W_MAX))
        self._cmd_pub.publish(cmd)

        # Проверка финиша
        finished = (
            goal_dist < FINISH_DIST
            and abs(cte) < CTE_SUCCESS_TOL
            and abs(heading_err) < HEAD_SUCCESS_TOL
        )

        if finished:
            stop = Twist()
            self._cmd_pub.publish(stop)
            self.get_logger().info(
                f"[DONE] Финиш! progress={progress:.3f} "
                f"cte={cte:.3f} goal_dist={goal_dist:.3f}"
            )
        else:
            self.get_logger().info(
                f"progress={progress:.2f}  cte={cte:.3f}  "
                f"heading={math.degrees(heading_err):.1f}°  "
                f"v={cmd.linear.x:.3f}  w={cmd.angular.z:.3f}",
                throttle_duration_sec=0.5,
            )


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       required=True,
                        help="Путь к best_model.zip")
    parser.add_argument("--waypoints",   default=None,
                        help="CSV с траекторией (x_m, y_m). "
                             "Если не указан — ждёт /waypoints от Trajectory Painter")
    parser.add_argument("--mode",        default="hybrid",
                        choices=["pid", "ppo", "hybrid"])
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    print(f"Загружаю модель: {args.model}")
    model = PPO.load(args.model, device="cpu")
    print("Модель загружена.")

    if args.waypoints:
        waypoints = load_waypoints_csv(args.waypoints)
        print(f"Загружено {len(waypoints)} waypoints из {args.waypoints}")
    else:
        # Временная заглушка — узел получит настоящий путь через /waypoints
        waypoints = [(0.0, 0.0), (0.1, 0.0)]
        print("Ожидаю траекторию через /waypoints (нажмите Send в Trajectory Painter)")

    rclpy.init()
    node = PolicyNode(model, waypoints, args.mode, args.deterministic)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop = Twist()
        node._cmd_pub.publish(stop)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()