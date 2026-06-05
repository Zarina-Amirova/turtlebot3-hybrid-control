"""
deploy_gazebo.py — Сценарий A: Residual PPO + PID для TurtleBot3 в Gazebo

Топики ROS2:
    SUB  /odom      (nav_msgs/Odometry)     — BEST_EFFORT + VOLATILE
    SUB  /scan      (sensor_msgs/LaserScan) — BEST_EFFORT + VOLATILE
    SUB  /waypoints (nav_msgs/Path)         — RELIABLE + VOLATILE, depth=10
    PUB  /cmd_vel   (geometry_msgs/Twist)   — RELIABLE + VOLATILE

Запуск:
    python3 deploy_gazebo.py --checkpoint checkpoints/scenario_A/ppo_best.pth
"""

import argparse
import math
import sys
import threading
import time
from typing import List, Tuple

import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSReliabilityPolicy,
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
)
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan

sys.path.insert(0, "/home/zarina/sashabot_project")
from ppo_model import PPOActorCritic
from pid_controller import PIDController

# ─────────────────────────────────────────────────────────────
#  Константы
# ─────────────────────────────────────────────────────────────
V_MAX        = 0.22
W_MAX        = 2.84
ARENA_SIZE   = 5.0
LIDAR_MAX    = 3.5
N_LIDAR      = 36
OBS_DIM      = 41
ACT_DIM      = 2
CTRL_HZ      = 10
DT           = 1.0 / CTRL_HZ
GOAL_TOL_XY  = 0.20

RESIDUAL_V_SCALE = 0.3
RESIDUAL_W_SCALE = 0.5


# ─────────────────────────────────────────────────────────────
#  Утилиты
# ─────────────────────────────────────────────────────────────
def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _lidar(ranges, n=N_LIDAR):
    r = np.array(ranges, dtype=np.float32)
    r = np.where(np.isfinite(r), r, LIDAR_MAX)
    r = np.clip(r, 0.0, LIDAR_MAX)
    n_in = len(r)
    if n_in == n:
        return r / LIDAR_MAX
    idx = np.linspace(0, n_in - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n_in - 1)
    f  = idx - lo
    return np.clip((r[lo] * (1 - f) + r[hi] * f) / LIDAR_MAX, 0.0, 1.0).astype(np.float32)


def _build_obs(lidar_norm, rho, alpha, dtheta, v_prev, w_prev):
    polar = np.array([
        rho   / ARENA_SIZE,
        alpha / math.pi,
        dtheta / math.pi,
        np.clip(v_prev / V_MAX, -1.0, 1.0),
        np.clip(w_prev / W_MAX, -1.0, 1.0),
    ], dtype=np.float32)
    return np.concatenate([lidar_norm, polar]).astype(np.float32)


def load_policy(path: str) -> PPOActorCritic:
    model = PPOActorCritic(obs_dim=OBS_DIM, act_dim=ACT_DIM)
    ckpt  = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict):
        sd = (ckpt.get("model_state_dict")
              or ckpt.get("policy")
              or ckpt.get("actor_critic")
              or ckpt)
    else:
        sd = ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"[OK] Политика загружена  obs_dim={OBS_DIM}  ctrl_hz={CTRL_HZ}")
    return model


# ─────────────────────────────────────────────────────────────
#  ROS2 нода
# ─────────────────────────────────────────────────────────────
class ScenarioANode(Node):

    def __init__(self, policy: PPOActorCritic, pid: PIDController):
        super().__init__("scenario_a_node")
        self.policy = policy
        self.pid    = pid

        self._x = self._y = self._theta = 0.0
        self._v_prev = self._w_prev = 0.0
        self._lidar_norm = np.ones(N_LIDAR, dtype=np.float32)

        self._waypoints: List[Tuple[float, float]] = []
        self._wp_idx   = 0
        self._running  = False

        self._odom_ok  = False
        self._scan_ok  = False

        # Буфер: waypoints пришли ДО готовности сенсоров
        self._pending_waypoints: List[Tuple[float, float]] = []

        # ── QoS ───────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        wp_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )
        cmd_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(Odometry,  "/odom",      self._odom_cb, sensor_qos)
        self.create_subscription(LaserScan, "/scan",      self._scan_cb, sensor_qos)
        self.create_subscription(Path,      "/waypoints", self._path_cb, wp_qos)

        self.pub_cmd = self.create_publisher(TwistStamped, "/cmd_vel", cmd_qos)
        self.create_timer(DT, self._loop)

        self.get_logger().info("Нода создана. Ожидаю /odom и /scan ...")

    # ── callbacks ─────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose
        self._x     = p.position.x
        self._y     = p.position.y
        self._theta = _yaw(p.orientation)
        if not self._odom_ok:
            self._odom_ok = True
            self.get_logger().info(
                f"[OK] /odom готов  x={self._x:.2f} y={self._y:.2f}"
            )
            self._try_start_pending()

    def _scan_cb(self, msg: LaserScan):
        self._lidar_norm = _lidar(msg.ranges)
        if not self._scan_ok:
            self._scan_ok = True
            self.get_logger().info("[OK] /scan готов")
            self.get_logger().info(
                "Жду /waypoints — нарисуй маршрут в trajectory_painter.py и нажми Send"
            )
            self._try_start_pending()

    def _path_cb(self, msg: Path):
        """Принять nav_msgs/Path из trajectory_painter.py."""
        wps = [(ps.pose.position.x, ps.pose.position.y)
               for ps in msg.poses]
        if not wps:
            self.get_logger().warn("/waypoints пустой, игнорирую")
            return

        # Прореживание до ~30 точек
        if len(wps) > 40:
            step = max(1, len(wps) // 30)
            wps  = wps[::step]
            # Финальная точка оригинала всегда включается
            last = (msg.poses[-1].pose.position.x,
                    msg.poses[-1].pose.position.y)
            if wps[-1] != last:
                wps.append(last)

        if self._odom_ok and self._scan_ok:
            # Сенсоры уже готовы — стартуем сразу
            self._start_route(wps)
        else:
            # Сенсоры ещё не готовы — кладём в буфер
            self._pending_waypoints = wps
            self.get_logger().info(
                f"[BUFFER] {len(wps)} waypoints сохранены, "
                "жду готовности сенсоров..."
            )

    def _try_start_pending(self):
        """Вызывается когда odom или scan стали готовы — проверяем буфер."""
        if self._odom_ok and self._scan_ok and self._pending_waypoints:
            wps = self._pending_waypoints
            self._pending_waypoints = []
            self.get_logger().info(
                f"[START] Сенсоры готовы, запускаю отложенный маршрут "
                f"({len(wps)} waypoints)"
            )
            self._start_route(wps)

    def _start_route(self, wps: List[Tuple[float, float]]):
        """Инициализировать новый маршрут."""
        self._waypoints = wps
        self._wp_idx   = 0
        self._running  = True
        self.pid.reset()
        self._v_prev = 0.0
        self._w_prev = 0.0
        self.get_logger().info(
            f"[GO] Маршрут начат: {len(wps)} точек. "
            f"Первая → ({wps[0][0]:.2f}, {wps[0][1]:.2f})"
        )

    # ── главный цикл 10 Гц ────────────────────────────────────

    def _loop(self):
        # Ждём сенсоров
        if not (self._odom_ok and self._scan_ok):
            return
        # Маршрут не активен
        if not self._running:
            return

        if self._wp_idx >= len(self._waypoints):
            self._stop()
            self._running   = False
            self._waypoints = []
            self.get_logger().info("✓ Маршрут пройден. Жду следующий.")
            return

        gx, gy = self._waypoints[self._wp_idx]
        dx = gx - self._x
        dy = gy - self._y
        dist = math.sqrt(dx * dx + dy * dy)

        # Достигли текущей точки → следующая
        if dist < GOAL_TOL_XY:
            self._wp_idx += 1
            self.pid.reset()
            if self._wp_idx < len(self._waypoints):
                nx, ny = self._waypoints[self._wp_idx]
                self.get_logger().info(
                    f"  [{self._wp_idx}/{len(self._waypoints)}] "
                    f"→ ({nx:.2f}, {ny:.2f})  dist_prev={dist:.2f}m"
                )
            return

        # ── PID base ──────────────────────────────────────────
        state = (self._x, self._y, self._theta)
        goal  = (gx, gy, 0.0)
        v_base, w_base = self.pid.compute(state, goal)

        # ── Наблюдение для PPO ────────────────────────────────
        alpha  = _wrap(math.atan2(dy, dx) - self._theta)
        dtheta = _wrap(0.0 - self._theta)

        ob = _build_obs(
            lidar_norm=self._lidar_norm,
            rho=dist,
            alpha=alpha,
            dtheta=dtheta,
            v_prev=self._v_prev,
            w_prev=self._w_prev,
        )

        # ── PPO residual ──────────────────────────────────────
        action, _, _ = self.policy.get_action(ob, deterministic=True)
        v_ppo = float((action[0] + 1.0) / 2.0 * V_MAX)
        w_ppo = float(action[1] * W_MAX)

        V_NEUTRAL = V_MAX / 2.0
        delta_v   = (v_ppo - V_NEUTRAL) * RESIDUAL_V_SCALE
        delta_w   =  w_ppo              * RESIDUAL_W_SCALE

        v_out = float(np.clip(v_base + delta_v,  0.0,   V_MAX))
        w_out = float(np.clip(w_base + delta_w, -W_MAX, W_MAX))

        # ── Публикация /cmd_vel ───────────────────────────────
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.twist.linear.x  = v_out
        cmd.twist.angular.z = w_out
        self.pub_cmd.publish(cmd)

        self._v_prev = v_out
        self._w_prev = w_out

    def _stop(self):
        try:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            self.pub_cmd.publish(msg)
        except Exception:
            pass

    def destroy_node(self):
        self._stop()
        super().destroy_node()


# ─────────────────────────────────────────────────────────────
#  Напоминание пока нет waypoints
# ─────────────────────────────────────────────────────────────
def _remind(node: ScenarioANode):
    while rclpy.ok():
        time.sleep(8.0)
        if not node._running and not node._pending_waypoints and node._scan_ok:
            print(
                "[INFO] Жду маршрут — нарисуй в trajectory_painter.py и нажми Send",
                flush=True,
            )


# ─────────────────────────────────────────────────────────────
#  main
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Сценарий A: Residual PPO+PID для TurtleBot3 в Gazebo"
    )
    ap.add_argument("--checkpoint", default="checkpoints/scenario_A/ppo_best.pth")
    ap.add_argument("--kp_v", type=float, default=1.5)
    ap.add_argument("--kd_v", type=float, default=0.1)
    ap.add_argument("--kp_w", type=float, default=3.0)
    ap.add_argument("--kd_w", type=float, default=0.2)
    args = ap.parse_args()

    policy = load_policy(args.checkpoint)
    pid    = PIDController(
        kp_v=args.kp_v, ki_v=0.0, kd_v=args.kd_v,
        kp_w=args.kp_w, ki_w=0.0, kd_w=args.kd_w,
        v_max=V_MAX, w_max=W_MAX, dt=DT,
        goal_switch_dist=0.05,
    )

    rclpy.init()
    node = ScenarioANode(policy=policy, pid=pid)

    threading.Thread(target=_remind, args=(node,), daemon=True).start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C — останавливаю")
    finally:
        node._stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("[INFO] Готово.")


if __name__ == "__main__":
    main()