# test_model.py — загружаем обученную модель и смотрим как едет робот
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from stable_baselines3 import PPO
from sashabot_env import SashaBotEnv

# Загружаем лучшую сохранённую модель
model = PPO.load("best_model/best_model")
print("✅ Модель загружена")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for episode in range(6):
    env = SashaBotEnv()
    obs, _ = env.reset()

    trajectory_x = [env.robot_x]
    trajectory_y = [env.robot_y]
    total_reward = 0
    done = False

    while not done:
        # Модель выдаёт действие (v*, ω*) — это и есть управление!
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        trajectory_x.append(env.robot_x)
        trajectory_y.append(env.robot_y)

    # Рисуем траекторию
    ax = axes[episode]
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Препятствия
    for (ox, oy, r) in env.obstacles:
        circle = patches.Circle((ox, oy), r, color='gray', alpha=0.5)
        ax.add_patch(circle)

    # Траектория
    color = 'green' if info['success'] else ('red' if info['collision'] else 'orange')
    ax.plot(trajectory_x, trajectory_y, color=color, linewidth=2)

    # Старт и цель
    ax.plot(trajectory_x[0], trajectory_y[0], 'bs', markersize=10, label='Старт')
    ax.plot(env.goal_x, env.goal_y, 'g*', markersize=15, label='Цель')

    result = "✅ Успех" if info['success'] else ("💥 Стол." if info['collision'] else "⏱ Тайм.")
    ax.set_title(f"Эпизод {episode+1}: {result}\nНаграда: {total_reward:.1f}")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('trajectories.png', dpi=150)
plt.show()
print("✅ График сохранён: trajectories.png")
