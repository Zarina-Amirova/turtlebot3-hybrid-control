import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

pid = pd.read_csv("logs/pid_data.csv")
ppo = pd.read_csv("logs/ppo_data.csv")

targets = [0.05, 0.10, 0.20, 0.22]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("PID vs PPO: ошибка |e(t)|", fontsize=14)

for ax, vt in zip(axes.flat, targets):
    pid_e = pid[(pid['v_target'] == vt) & (pid['step'] <= 200)].groupby('step')['e'].apply(lambda x: np.abs(x).mean())
    ppo_e = ppo[(ppo['v_target'] == vt) & (ppo['step'] <= 200)].groupby('step')['e'].apply(lambda x: np.abs(x).mean())
    t = pid_e.index * 0.05

    ax.plot(t, pid_e.values, label='PID', color='steelblue')
    ax.plot(t, ppo_e.values, label='PPO', color='tomato')
    ax.set_title(f"v* = {vt} м/с")
    ax.set_xlabel("t, с")
    ax.set_ylabel("|e|, м/с")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig("logs/comparison_e.png", dpi=150)
print("Сохранено: logs/comparison_e.png")
