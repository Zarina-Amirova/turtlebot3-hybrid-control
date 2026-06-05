# train.py — запускает обучение PPO для СашаБота
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback
)
from stable_baselines3.common.monitor import Monitor
from sashabot_env import SashaBotEnv
import os

# Создаём папки для результатов
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("eval_logs", exist_ok=True)

# Запускаем 8 сред параллельно — все 8 ядер Ryzen 7 работают
# Это главное ускорение: 8 роботов учатся одновременно
print("Создаём 8 параллельных сред...")
env = make_vec_env(SashaBotEnv, n_envs=8)

# Отдельная среда для оценки (не смешиваем с обучением)
eval_env = Monitor(SashaBotEnv())

# Создаём PPO агента
model = PPO(
    policy="MlpPolicy",          # многослойный перцептрон (наша архитектура 41→256→256→2)
    env=env,
    learning_rate=3e-4,
    n_steps=512,                 # шагов на среду до обновления (512×8=4096 суммарно)
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(
        net_arch=[256, 256]      # два скрытых слоя по 256 нейронов
    ),
    verbose=1,                   # печатать прогресс в терминал
    tensorboard_log="./logs/"
)

# Автосохранение каждые 100 000 шагов
checkpoint_cb = CheckpointCallback(
    save_freq=100_000 // 8,      # делим на n_envs
    save_path="./checkpoints/",
    name_prefix="sashabot_ppo",
    verbose=1
)

# Автооценка каждые 50 000 шагов — сохраняет лучшую модель
eval_cb = EvalCallback(
    eval_env,
    best_model_save_path="./best_model/",
    log_path="./eval_logs/",
    eval_freq=50_000 // 8,
    n_eval_episodes=20,
    deterministic=True,
    verbose=1
)

print("\n" + "="*50)
print("НАЧИНАЕМ ОБУЧЕНИЕ САШАБОТА")
print("Ryzen 7 5700U, 8 ядер, CPU-only")
print("Ожидаемое время: 20-40 минут")
print("Прогресс обновляется каждые ~4000 шагов")
print("="*50 + "\n")

model.learn(
    total_timesteps=500_000,
    callback=[checkpoint_cb, eval_cb],
    progress_bar=True
)

# Сохраняем финальную модель
model.save("sashabot_ppo_final")
print("\n✅ Обучение завершено!")
print("✅ Модель сохранена: sashabot_ppo_final.zip")
print("✅ Лучшая модель: best_model/best_model.zip")


# ── Дополнительный график: управляющие воздействия (v*, ω*) ──────
# Это главное доказательство что мы решаем задачу УПРАВЛЕНИЯ:
# смотрим не только траекторию, но и сами сигналы (v*, ω*)

env2 = SashaBotEnv()
obs, _ = env2.reset()

v_history     = []   # история линейных скоростей
omega_history = []   # история угловых скоростей
rho_history   = []   # история расстояния до цели
reward_history = []
done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    v_history.append(action[0])        # v* от PPO
    omega_history.append(action[1])    # ω* от PPO
    rho_history.append(env2._rho())    # расстояние до цели
    obs, reward, terminated, truncated, info = env2.step(action)
    reward_history.append(reward)
    done = terminated or truncated

steps = range(len(v_history))

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 8))
fig2.suptitle('Анализ системы управления PPO (СашаБот)', fontsize=14)

# График 1: линейная скорость v*(t)
axes2[0,0].plot(steps, v_history, color='blue', linewidth=1.5)
axes2[0,0].axhline(y=0.22, color='red', linestyle='--', alpha=0.5, label='v_max')
axes2[0,0].set_title('Управляющий сигнал: линейная скорость v*(t)')
axes2[0,0].set_xlabel('Шаг управления')
axes2[0,0].set_ylabel('v*, м/с')
axes2[0,0].legend()
axes2[0,0].grid(True, alpha=0.3)

# График 2: угловая скорость ω*(t)
axes2[0,1].plot(steps, omega_history, color='orange', linewidth=1.5)
axes2[0,1].axhline(y=2.84,  color='red', linestyle='--', alpha=0.5, label='ω_max')
axes2[0,1].axhline(y=-2.84, color='red', linestyle='--', alpha=0.5)
axes2[0,1].set_title('Управляющий сигнал: угловая скорость ω*(t)')
axes2[0,1].set_xlabel('Шаг управления')
axes2[0,1].set_ylabel('ω*, рад/с')
axes2[0,1].legend()
axes2[0,1].grid(True, alpha=0.3)

# График 3: расстояние до цели ρ(t) — показывает сходимость системы
axes2[1,0].plot(steps, rho_history, color='green', linewidth=1.5)
axes2[1,0].axhline(y=0.15, color='red', linestyle='--', alpha=0.5, label='порог цели')
axes2[1,0].set_title('Расстояние до цели ρ(t) — сходимость системы')
axes2[1,0].set_xlabel('Шаг управления')
axes2[1,0].set_ylabel('ρ, м')
axes2[1,0].legend()
axes2[1,0].grid(True, alpha=0.3)

# График 4: награда r(t) — показывает качество управления
axes2[1,1].plot(steps, reward_history, color='purple', linewidth=1, alpha=0.7)
axes2[1,1].plot(steps,
    np.convolve(reward_history, np.ones(10)/10, mode='same'),
    color='purple', linewidth=2.5, label='скользящее среднее')
axes2[1,1].set_title('Награда r(t) — качество управляющего сигнала')
axes2[1,1].set_xlabel('Шаг управления')
axes2[1,1].set_ylabel('r_t')
axes2[1,1].legend()
axes2[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('control_signals.png', dpi=150)
plt.show()
print("✅ График управляющих воздействий: control_signals.png")
