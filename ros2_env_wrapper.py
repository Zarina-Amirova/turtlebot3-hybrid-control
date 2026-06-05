#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
import numpy as np
import time
import math
import subprocess


class Ros2EnvWrapper(Node):
    def __init__(self, target_v: float = 0.15):
        super().__init__('ros2_env_wrapper')

        self.target_v    = target_v
        self.current_v   = 0.0
        self.prev_u      = 0.0
        self.integral_e  = 0.0
        self.prev_e      = 0.0
        self.prev_time   = self.get_clock().now().nanoseconds / 1e9
        self.stuck_count = 0

        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)

        self.cmd_pub = self.create_publisher(
            TwistStamped, '/cmd_vel', 10)

        self.get_logger().info('Ros2EnvWrapper готов.')

    def _odom_cb(self, msg):
        self.current_v = msg.twist.twist.linear.x

    def _spin_once(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def _teleport_random(self): pass

    def reset(self, target_v: float = None):
        if target_v is not None:
            self.target_v = target_v

        # Остановить робота
        self._publish_cmd(0.0)
        time.sleep(0.5)

        # Обнулить внутренние переменные
        self.current_v   = 0.0
        self.prev_u      = 0.0
        self.integral_e  = 0.0
        self.prev_e      = 0.0
        self.stuck_count = 0
        self.prev_time   = self.get_clock().now().nanoseconds / 1e9

        self._spin_once()
        return self._get_obs()

    def step(self, action: float):
        u = float(np.clip(action, 0.0, 0.22))
        self._publish_cmd(u)
        time.sleep(0.05)
        self._spin_once()

        obs    = self._get_obs()
        reward = self._compute_reward(u)
        self.prev_u = u
        return obs, reward, False

    def _get_obs(self):
        now = self.get_clock().now().nanoseconds / 1e9
        dt  = max(now - self.prev_time, 1e-6)

        e_v              = self.target_v - self.current_v
        de_v             = (e_v - self.prev_e) / dt
        self.integral_e += e_v * dt
        self.integral_e  = float(np.clip(self.integral_e, -5.0, 5.0))

        self.prev_e    = e_v
        self.prev_time = now

        return np.array([e_v, de_v, self.integral_e], dtype=np.float32)

    def _compute_reward(self, u: float) -> float:
        e_v  = self.target_v - self.current_v
        jerk = abs(u - self.prev_u)

        r = -abs(e_v)      # точность
        r -= 0.1 * jerk    # плавность

        # Бонус за стабильность
        if abs(e_v) < 0.01:
            r += 0.5

        # Нарастающий штраф за застревание
        if u > 0.05 and abs(self.current_v) < 0.005:
            self.stuck_count += 1
            r -= 0.3 * min(self.stuck_count, 5)
        else:
            self.stuck_count = 0

        # Штраф за переворот
        if u > 0.05 and self.current_v < -0.01:
            r -= 1.0

        return float(r)

    def _publish_cmd(self, linear_x: float):
        cmd = TwistStamped()
        cmd.header.stamp    = self.get_clock().now().to_msg()
        cmd.twist.linear.x  = float(linear_x)
        cmd.twist.angular.z = 0.0
        self.cmd_pub.publish(cmd)


if __name__ == '__main__':
    rclpy.init()
    env = Ros2EnvWrapper(target_v=0.15)

    print('=== ТЕСТ: 50 шагов ===')
    obs = env.reset()
    print(f'Начальное obs: {obs}')

    total_reward = 0.0
    for i in range(50):
        obs, reward, _ = env.step(0.15)
        total_reward += reward
        print(f'Шаг {i+1:02d} | v={env.current_v:.3f} | e={obs[0]:.3f} | r={reward:.3f}')

    print(f'\nСумма наград: {total_reward:.2f}')
    env._publish_cmd(0.0)
    env.destroy_node()
    rclpy.shutdown()
