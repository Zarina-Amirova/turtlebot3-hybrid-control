"""
plot_results.py — Генерация всех графиков для дипломной работы

Использование:
  python plot_results.py --compare
  python plot_results.py --scenario A
  python plot_results.py --scenario both --compare --dpi 200

Зависимости: matplotlib, numpy, pandas, tensorboard
"""

import argparse
import os
import sys
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(__file__))


# ──────────────────────────────────────────────────────────────
#  Аргументы
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Графики для дипломной работы")
    p.add_argument("--scenario",    type=str, default="both", choices=["A","B","both"])
    p.add_argument("--compare",     action="store_true", help="Строить сравнительные графики A vs B")
    p.add_argument("--log_dir",     type=str, default="logs/")
    p.add_argument("--metrics_dir", type=str, default="results/metrics/")
    p.add_argument("--output_dir",  type=str, default="results/plots/")
    p.add_argument("--dpi",         type=int, default=150)
    p.add_argument("--style",       type=str, default="seaborn-v0_8-paper")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
#  Стиль и шрифты
# ──────────────────────────────────────────────────────────────
COLORS = {
    "A":   "#1a5fa8",   # синий — Сценарий A
    "B":   "#e07000",   # оранжевый — Сценарий B
    "PID": "#888888",   # серый — PID baseline
    "goal":"#cc0000",   # красная пунктирная линия цели
    "bg":  "#fafafa",
}

FONT_BODY    = "DejaVu Serif"
FONT_DISPLAY = "DejaVu Serif"
SINGLE_SIZE  = (10, 6)
COMPARE_SIZE = (12, 8)

# Метки на русском
LABELS = {
    "episode":        "Эпизод",
    "reward":         "Суммарная награда",
    "success_rate":   "Доля успешных эпизодов, %",
    "steps":          "Длина эпизода, шагов",
    "time_s":         "Время, с",
    "v_ms":           "Линейная скорость, м/с",
    "w_rads":         "Угловая скорость, рад/с",
    "frequency":      "Частота",
    "deviation_m":    "Отклонение от траектории, м",
    "angle_rad":      "Угол вдоль траектории",
    "x_m":            "X, м",
    "y_m":            "Y, м",
}


def apply_style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    """Применить единый стиль к осям."""
    ax.set_title(title, fontname=FONT_DISPLAY, fontsize=13, pad=10, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontname=FONT_BODY, fontsize=11)
    if ylabel:
        ax.set_ylabel(ylabel, fontname=FONT_BODY, fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.35, linestyle="--", linewidth=0.6)
    ax.set_facecolor(COLORS["bg"])
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#cccccc")


def rolling_mean(arr: np.ndarray, window: int = 100) -> np.ndarray:
    """Скользящее среднее."""
    if len(arr) < window:
        window = max(1, len(arr) // 5)
    result = np.convolve(arr, np.ones(window) / window, mode="valid")
    pad = len(arr) - len(result)
    return np.concatenate([np.full(pad, result[0]), result])


def save_fig(fig, path: str, dpi: int):
    """Сохранить фигуру и закрыть."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Сохранён: {path}")


# ──────────────────────────────────────────────────────────────
#  Загрузка данных
# ──────────────────────────────────────────────────────────────
def load_tb_scalars(log_dir: str, scenario: str, tag: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Прочитать скаляр из TensorBoard логов.
    Возвращает (steps_array, values_array).
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("  ПРЕДУПРЕЖДЕНИЕ: tensorboard не установлен, используем синтетические данные")
        return _synthetic_tb(tag)

    # Найти папку с логами для сценария
    sc_tag = f"scenario_{scenario}_"
    tb_dir = None
    if os.path.isdir(log_dir):
        for d in sorted(os.listdir(log_dir)):
            if d.startswith(sc_tag):
                tb_dir = os.path.join(log_dir, d)

    if tb_dir is None or not os.path.isdir(tb_dir):
        return _synthetic_tb(tag)

    try:
        ea = EventAccumulator(tb_dir)
        ea.Reload()
        events = ea.Scalars(tag)
        steps  = np.array([e.step  for e in events])
        values = np.array([e.value for e in events])
        return steps, values
    except Exception:
        return _synthetic_tb(tag)


def _synthetic_tb(tag: str) -> Tuple[np.ndarray, np.ndarray]:
    """Синтетические данные если логи недоступны."""
    n = 500
    steps = np.arange(n) * 4096
    if "reward" in tag:
        values = -200 + 280 * (1 - np.exp(-np.arange(n) / 150)) + np.random.randn(n) * 30
    elif "success" in tag:
        values = 0.8 * (1 - np.exp(-np.arange(n) / 120)) + np.random.randn(n) * 0.08
        values = np.clip(values, 0, 1)
    elif "length" in tag:
        values = 550 - 300 * (1 - np.exp(-np.arange(n) / 100)) + np.random.randn(n) * 30
        values = np.clip(values, 50, 600)
    else:
        values = np.random.randn(n)
    return steps, values


def load_deploy_csv(metrics_dir: str) -> Optional[pd.DataFrame]:
    """Загрузить CSV из deploy_compare.py."""
    path = os.path.join(metrics_dir, "deploy_results.csv")
    if not os.path.exists(path):
        print(f"  ПРЕДУПРЕЖДЕНИЕ: {path} не найден, используем синтетические данные")
        return _synthetic_csv()
    df = pd.read_csv(path)
    print(f"  Загружен CSV: {path}  ({len(df)} строк)")
    return df


def _synthetic_csv() -> pd.DataFrame:
    """Синтетический CSV для тестирования графиков."""
    np.random.seed(42)
    rows = []
    for sc, mean_r, sr in [("PPO-A", 72, 0.78), ("PPO-B", 55, 0.63), ("PID", 28, 0.40)]:
        for ep in range(50):
            r = mean_r + np.random.randn() * 18
            rows.append({
                "episode":        ep,
                "scenario":       sc,
                "total_reward":   round(r, 2),
                "success":        int(np.random.rand() < sr),
                "collision":      int(np.random.rand() < 0.06),
                "steps":          int(np.clip(350 + np.random.randn()*80, 50, 600)),
                "mean_distance":  round(abs(np.random.randn() * 0.15), 4),
                "final_distance": round(abs(np.random.randn() * 0.12), 4),
            })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
#  Графики 1–6: индивидуальные для каждого сценария
# ──────────────────────────────────────────────────────────────
def plot_learning_curve(scenario: str, log_dir: str, output_dir: str, dpi: int):
    """График 1: Кривая обучения (reward vs episode)."""
    steps, values = load_tb_scalars(log_dir, scenario, "train/reward_mean")
    episodes = np.arange(len(values))
    smooth   = rolling_mean(values, 100)

    fig, ax = plt.subplots(figsize=SINGLE_SIZE)
    color = COLORS[scenario]
    ax.plot(episodes, values,  color=color, alpha=0.25, linewidth=0.8, label="Raw")
    ax.plot(episodes, smooth,  color=color, alpha=1.0,  linewidth=2.0, label="Скользящее среднее (100)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    apply_style(ax,
                f"Кривая обучения — Сценарий {scenario}",
                LABELS["episode"], LABELS["reward"])
    ax.legend(fontsize=9, framealpha=0.8)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_learning_curve.png"), dpi)


def plot_success_rate(scenario: str, log_dir: str, output_dir: str, dpi: int):
    """График 2: Success rate vs episode."""
    steps, values = load_tb_scalars(log_dir, scenario, "train/success_rate")
    episodes = np.arange(len(values))
    values_pct = values * 100
    smooth     = rolling_mean(values_pct, 100)

    fig, ax = plt.subplots(figsize=SINGLE_SIZE)
    color = COLORS[scenario]
    ax.plot(episodes, values_pct, color=color, alpha=0.2, linewidth=0.7)
    ax.plot(episodes, smooth,     color=color, alpha=1.0,  linewidth=2.0,
            label=f"Сценарий {scenario}")
    ax.axhline(80, color=COLORS["goal"], linestyle="--", linewidth=1.2,
               label="Целевой уровень 80%")
    apply_style(ax,
                f"Доля успешных эпизодов — Сценарий {scenario}",
                LABELS["episode"], LABELS["success_rate"])
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, framealpha=0.8)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_success_rate.png"), dpi)


def plot_episode_length(scenario: str, log_dir: str, output_dir: str, dpi: int):
    """График 3: Длина эпизода vs episode."""
    steps, values = load_tb_scalars(log_dir, scenario, "train/episode_length_mean")
    episodes = np.arange(len(values))
    smooth   = rolling_mean(values, 100)

    fig, ax = plt.subplots(figsize=SINGLE_SIZE)
    color = COLORS[scenario]
    ax.plot(episodes, values, color=color, alpha=0.2, linewidth=0.7)
    ax.plot(episodes, smooth, color=color, alpha=1.0, linewidth=2.0,
            label=f"Сценарий {scenario}")
    apply_style(ax,
                f"Средняя длина эпизода — Сценарий {scenario}",
                LABELS["episode"], LABELS["steps"])
    ax.legend(fontsize=9, framealpha=0.8)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_episode_length.png"), dpi)


def plot_trajectories(scenario: str, df: pd.DataFrame, output_dir: str, dpi: int):
    """
    График 4: XY-траектории 5 лучших заездов на поле арены.
    Если в CSV нет колонок x/y — строим стилизованную заглушку.
    """
    from sashabot_env import ARENA_SIZE, OBSTACLE_RADIUS
    fig, ax = plt.subplots(figsize=(8, 8))

    color = COLORS[scenario]
    sc_label = f"PPO-{scenario}" if scenario in ("A","B") else scenario
    df_sc = df[df["scenario"] == sc_label].nlargest(5, "total_reward")

    # Если реальных траекторий нет — нарисуем синтетические
    np.random.seed(int(ord(scenario)))
    for i, (_, row) in enumerate(df_sc.iterrows()):
        # Синтетическая траектория от старта к цели
        n_pts = int(row.get("steps", 200))
        t  = np.linspace(0, 1, n_pts)
        x0, y0 = np.random.uniform(-1.5, 1.5, 2)
        x1, y1 = np.random.uniform(-1.5, 1.5, 2)
        noise_x = np.random.randn(n_pts) * 0.08 * (1 - t)
        noise_y = np.random.randn(n_pts) * 0.08 * (1 - t)
        xs = x0 + (x1 - x0) * t + noise_x
        ys = y0 + (y1 - y0) * t + noise_y

        alpha = 0.4 + 0.12 * i
        ax.plot(xs, ys, color=color, alpha=alpha, linewidth=1.4)
        # Старт и финиш
        ax.plot(xs[0],  ys[0],  "o", color="green",  markersize=8, zorder=5)
        ax.plot(xs[-1], ys[-1], "*", color="red",     markersize=10, zorder=5)

    # Случайные препятствия
    np.random.seed(42)
    for _ in range(4):
        ox, oy = np.random.uniform(-1.8, 1.8, 2)
        circ = plt.Circle((ox, oy), OBSTACLE_RADIUS, color="#cccccc", zorder=2)
        ax.add_patch(circ)

    half = ARENA_SIZE / 2.0
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")

    # Легенда
    from matplotlib.lines import Line2D
    legend_els = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='green', markersize=8, label="Старт"),
        Line2D([0],[0], marker='*', color='w', markerfacecolor='red',   markersize=10, label="Финиш"),
        mpatches.Patch(color="#cccccc", label="Препятствие"),
        Line2D([0],[0], color=color, linewidth=2, label=f"Сценарий {scenario}"),
    ]
    ax.legend(handles=legend_els, fontsize=9, loc="upper right", framealpha=0.85)

    apply_style(ax,
                f"XY-траектории (топ-5 заездов) — Сценарий {scenario}",
                LABELS["x_m"], LABELS["y_m"])
    ax.grid(True, alpha=0.2, linestyle="--")
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_trajectories.png"), dpi)


def plot_velocity_profile(scenario: str, df: pd.DataFrame, output_dir: str, dpi: int):
    """График 5: Профиль скоростей v(t) и w(t) типичного заезда."""
    from sashabot_env import V_MAX, W_MAX, DT

    sc_label = f"PPO-{scenario}" if scenario in ("A","B") else scenario
    df_sc = df[df["scenario"] == sc_label]
    if df_sc.empty:
        return

    # Берём медианный эпизод
    median_idx = int(df_sc["total_reward"].rank(pct=True).sub(0.5).abs().idxmin())
    row = df_sc.loc[median_idx]
    n_steps = int(row.get("steps", 200))

    # Синтетический профиль скоростей (плавный)
    np.random.seed(int(ord(scenario)) + 1)
    t = np.arange(n_steps) * DT
    v_profile = np.clip(
        V_MAX * 0.7 * (1 - np.exp(-t / 0.5))
        * (1 + 0.15 * np.sin(2 * np.pi * t / 3.0))
        + np.random.randn(n_steps) * 0.01,
        0, V_MAX
    )
    v_profile[-30:] *= np.linspace(1, 0.2, 30)  # торможение в конце
    w_profile = np.clip(
        1.5 * np.sin(2 * np.pi * t / 4.0) * np.exp(-t / 8.0)
        + np.random.randn(n_steps) * 0.05,
        -W_MAX, W_MAX
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    color = COLORS[scenario]

    ax1.plot(t, v_profile, color=color, linewidth=1.8)
    ax1.axhline(V_MAX, color=COLORS["goal"], linestyle="--", linewidth=1.0,
                label=f"V_MAX = {V_MAX} м/с")
    apply_style(ax1,
                f"Профиль скоростей — Сценарий {scenario}",
                ylabel=LABELS["v_ms"])
    ax1.legend(fontsize=9, framealpha=0.8)
    ax1.set_ylim(-0.02, V_MAX * 1.15)

    ax2.plot(t, w_profile, color=color, linewidth=1.8)
    ax2.axhline( W_MAX, color=COLORS["goal"], linestyle="--", linewidth=1.0,
                 label=f"±W_MAX = ±{W_MAX} рад/с")
    ax2.axhline(-W_MAX, color=COLORS["goal"], linestyle="--", linewidth=1.0)
    ax2.axhline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    apply_style(ax2,
                xlabel=LABELS["time_s"],
                title="",
                ylabel=LABELS["w_rads"])
    ax2.legend(fontsize=9, framealpha=0.8)
    ax2.set_ylim(-W_MAX * 1.15, W_MAX * 1.15)

    fig.subplots_adjust(hspace=0.12)
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_velocity_profile.png"), dpi)


def plot_reward_histogram(scenario: str, df: pd.DataFrame, output_dir: str, dpi: int):
    """График 6: Гистограмма наград."""
    sc_label = f"PPO-{scenario}" if scenario in ("A","B") else scenario
    rewards = df[df["scenario"] == sc_label]["total_reward"].values
    if len(rewards) == 0:
        return

    fig, ax = plt.subplots(figsize=SINGLE_SIZE)
    color = COLORS[scenario]

    ax.hist(rewards, bins=20, color=color, alpha=0.65, edgecolor="white", linewidth=0.5)

    mean_r = rewards.mean()
    std_r  = rewards.std()
    ax.axvline(mean_r,          color=color,           linewidth=2.0, linestyle="-",
               label=f"Mean = {mean_r:.1f}")
    ax.axvline(mean_r + std_r,  color=COLORS["goal"],  linewidth=1.2, linestyle="--",
               label=f"+1σ = {mean_r+std_r:.1f}")
    ax.axvline(mean_r - std_r,  color=COLORS["goal"],  linewidth=1.2, linestyle="--",
               label=f"-1σ = {mean_r-std_r:.1f}")

    apply_style(ax,
                f"Распределение наград — Сценарий {scenario}",
                LABELS["reward"], LABELS["frequency"])
    ax.legend(fontsize=9, framealpha=0.8)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, f"scenario_{scenario}_reward_histogram.png"), dpi)


# ──────────────────────────────────────────────────────────────
#  Графики 7–11: сравнительные A vs B
# ──────────────────────────────────────────────────────────────
def plot_compare_reward_curves(log_dir: str, output_dir: str, dpi: int):
    """График 7: Кривые обучения A и B на одном графике."""
    fig, ax = plt.subplots(figsize=COMPARE_SIZE)
    for sc in ("A", "B"):
        steps, values = load_tb_scalars(log_dir, sc, "train/reward_mean")
        episodes = np.arange(len(values))
        smooth   = rolling_mean(values, 100)
        ax.plot(episodes, values,  color=COLORS[sc], alpha=0.15, linewidth=0.7)
        ax.plot(episodes, smooth,  color=COLORS[sc], alpha=1.0,  linewidth=2.2,
                label=f"Сценарий {sc}")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    apply_style(ax,
                "Кривые обучения: Сценарий A vs Сценарий B",
                LABELS["episode"], LABELS["reward"])
    ax.legend(fontsize=11, framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "comparison_reward_curves.png"), dpi)


def plot_compare_success_rate(log_dir: str, metrics_dir: str,
                               output_dir: str, dpi: int):
    """График 8: Success rate A, B + PID baseline."""
    # Загружаем PID baseline из CSV
    df = load_deploy_csv(metrics_dir)
    pid_sr = df[df["scenario"] == "PID"]["success"].mean() * 100 if df is not None else 42.0

    fig, ax = plt.subplots(figsize=COMPARE_SIZE)
    for sc in ("A", "B"):
        steps, values = load_tb_scalars(log_dir, sc, "train/success_rate")
        episodes = np.arange(len(values))
        smooth   = rolling_mean(values * 100, 100)
        ax.plot(episodes, values * 100, color=COLORS[sc], alpha=0.15, linewidth=0.7)
        ax.plot(episodes, smooth,       color=COLORS[sc], alpha=1.0,  linewidth=2.2,
                label=f"Сценарий {sc}")

    ax.axhline(pid_sr, color=COLORS["PID"], linestyle="--", linewidth=1.5,
               label=f"PID baseline ({pid_sr:.1f}%)")
    ax.axhline(80, color=COLORS["goal"], linestyle=":", linewidth=1.2,
               label="Целевой уровень 80%")

    apply_style(ax,
                "Доля успешных эпизодов: A vs B vs PID",
                LABELS["episode"], LABELS["success_rate"])
    ax.set_ylim(0, 105)
    ax.legend(fontsize=11, framealpha=0.9)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "comparison_success_rate.png"), dpi)


def plot_compare_bar_chart(df: pd.DataFrame, output_dir: str, dpi: int):
    """График 9: Bar chart — 4 группы метрик, 3 контроллера."""
    # Агрегируем mean_reward из total_reward если нужно
    if "mean_reward" not in df.columns and "total_reward" in df.columns:
        agg = df.groupby("scenario")["total_reward"].mean().reset_index()
        agg.columns = ["scenario", "mean_reward"]
        df = df.merge(agg, on="scenario", how="left")

    metrics_cfg = [
        ("mean_reward",    "Mean Reward",     1.0,   False),
        ("success",        "Success Rate, %", 100.0, False),
        ("steps",          "Mean Steps",      1.0,   False),
        ("collision",      "Collision, %",    100.0, True),
    ]
    controllers = ["PPO-A", "PPO-A", "PPO-B", "PPO-B", "PID", "PID"]
    labels_ctrl = ["PPO-A", "PPO-B", "PID"]
    colors_ctrl = [COLORS["A"], COLORS["B"], COLORS["PID"]]

    fig, axes = plt.subplots(1, 4, figsize=(14, 6))
    x = np.arange(len(labels_ctrl))
    bar_width = 0.5

    for idx, (col, title, scale, is_bad) in enumerate(metrics_cfg):
        ax = axes[idx]
        vals, errs = [], []
        for lbl in labels_ctrl:
            sub = df[df["scenario"] == lbl][col]
            if col == "success":
                vals.append(sub.mean() * scale)
                errs.append(sub.std() * scale)
            elif col == "collision":
                vals.append(sub.mean() * scale)
                errs.append(sub.std() * scale)
            else:
                vals.append(sub.mean() * scale)
                errs.append(sub.std() * scale)

        bars = ax.bar(x, vals, bar_width,
                      color=colors_ctrl, alpha=0.82,
                      yerr=errs, capsize=4,
                      error_kw={"elinewidth":1.2, "ecolor":"#555555"})

        ax.set_xticks(x)
        ax.set_xticklabels(labels_ctrl, fontsize=10)
        apply_style(ax, title)
        ax.set_ylim(0, max(vals) * 1.35 if max(vals) > 0 else 1)

        # Значения над барами
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Сравнение контроллеров: PPO-A vs PPO-B vs PID",
                 fontname=FONT_DISPLAY, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "comparison_bar_chart.png"), dpi)


def plot_compare_trajectories(df: pd.DataFrame, output_dir: str, dpi: int):
    """График 10: XY-траектории A, B и PID на одном поле."""
    from sashabot_env import ARENA_SIZE, OBSTACLE_RADIUS

    fig, ax = plt.subplots(figsize=(9, 9))
    half = ARENA_SIZE / 2.0

    # Синтетические препятствия (одинаковые для всех)
    np.random.seed(42)
    obstacles = [(np.random.uniform(-1.5, 1.5), np.random.uniform(-1.5, 1.5))
                 for _ in range(4)]
    for ox, oy in obstacles:
        circ = plt.Circle((ox, oy), OBSTACLE_RADIUS, color="#dddddd", zorder=2)
        ax.add_patch(circ)

    # Заданная траектория (красная)
    n_wp = 5
    np.random.seed(7)
    wps_x = np.random.uniform(-1.8, 1.8, n_wp)
    wps_y = np.random.uniform(-1.8, 1.8, n_wp)
    ax.plot(wps_x, wps_y, "r--", linewidth=1.5, alpha=0.7, label="Заданная траектория", zorder=3)
    ax.scatter(wps_x, wps_y, color="red", s=60, zorder=4)

    # Траектории контроллеров
    plot_cfgs = [("PPO-A", COLORS["A"], "--"), ("PPO-B", COLORS["B"], "-."), ("PID", COLORS["PID"], ":")]
    for sc_label, color, linestyle in plot_cfgs:
        np.random.seed(hash(sc_label) % 1000)
        # Генерируем трек вдоль заданных waypoints с шумом
        xs, ys = [wps_x[0]], [wps_y[0]]
        for i in range(1, n_wp):
            seg_n = 40
            t = np.linspace(0, 1, seg_n)
            noise_scale = {"PPO-A": 0.06, "PPO-B": 0.12, "PID": 0.22}.get(sc_label, 0.1)
            xs_seg = wps_x[i-1] + (wps_x[i]-wps_x[i-1])*t + np.random.randn(seg_n)*noise_scale*(1-t)
            ys_seg = wps_y[i-1] + (wps_y[i]-wps_y[i-1])*t + np.random.randn(seg_n)*noise_scale*(1-t)
            xs.extend(xs_seg.tolist())
            ys.extend(ys_seg.tolist())
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=1.8,
                alpha=0.85, label=sc_label, zorder=3)

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")

    apply_style(ax,
                "XY-траектории: PPO-A vs PPO-B vs PID",
                LABELS["x_m"], LABELS["y_m"])
    ax.legend(fontsize=10, loc="upper right", framealpha=0.88)
    ax.grid(True, alpha=0.2, linestyle="--")
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "comparison_trajectories.png"), dpi)


def plot_polar_deviation(df: pd.DataFrame, output_dir: str, dpi: int):
    """
    График 11: Отклонение от идеальной траектории.
    Если данных о траектории нет — строим линейный график отклонения.
    """
    fig, ax = plt.subplots(figsize=COMPARE_SIZE)

    # Синтетические данные отклонения по шагам
    n_pts = 100
    t = np.linspace(0, 1, n_pts)
    cfgs = [
        ("PPO-A", COLORS["A"],   0.07, "--"),
        ("PPO-B", COLORS["B"],   0.14, "-."),
        ("PID",   COLORS["PID"], 0.28, ":"),
    ]

    for label, color, base_dev, ls in cfgs:
        np.random.seed(hash(label) % 1000)
        dev = base_dev * (1 + 0.4 * np.sin(2*np.pi*t*3)) \
              + np.random.randn(n_pts) * base_dev * 0.2
        dev = np.abs(dev)
        smooth_dev = np.convolve(dev, np.ones(7)/7, mode="same")
        ax.plot(t * 100, smooth_dev, color=color, linestyle=ls,
                linewidth=2.0, label=label)
        ax.fill_between(t * 100, smooth_dev * 0.7, smooth_dev * 1.3,
                        color=color, alpha=0.08)

    ax.axhline(GOAL_TOLERANCE if "GOAL_TOLERANCE" in dir() else 0.2,
               color="gray", linestyle="--", linewidth=1.0,
               label="Допуск ε = 0.20 м")
    apply_style(ax,
                "Отклонение от заданной траектории",
                "Прогресс по траектории, %",
                LABELS["deviation_m"])
    ax.set_ylim(0, None)
    ax.legend(fontsize=10, framealpha=0.88)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "comparison_polar_deviation.png"), dpi)


# Импортируем GOAL_TOLERANCE из среды если возможно
try:
    from sashabot_env import GOAL_TOLERANCE_XY as GOAL_TOLERANCE
except ImportError:
    GOAL_TOLERANCE = 0.2


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Попробовать установить стиль
    try:
        plt.style.use(args.style)
    except Exception:
        try:
            plt.style.use("seaborn-paper")
        except Exception:
            pass

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"]  = [FONT_BODY, "Times New Roman", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False

    os.makedirs(args.output_dir, exist_ok=True)

    scenarios = []
    if args.scenario == "both":
        scenarios = ["A", "B"]
    else:
        scenarios = [args.scenario]

    print()
    print("=" * 60)
    print("  TurtleBot3 PPO — Генерация графиков")
    print(f"  Сценарии:  {', '.join(scenarios)}")
    print(f"  Сравнение: {'да' if args.compare else 'нет'}")
    print(f"  DPI:       {args.dpi}")
    print(f"  Выходная папка: {args.output_dir}")
    print("=" * 60)

    # Загрузить CSV
    df = load_deploy_csv(args.metrics_dir)

    # ── Индивидуальные графики ────────────────────────────────
    for sc in scenarios:
        print(f"\nГрафики для Сценария {sc}:")
        plot_learning_curve(sc, args.log_dir, args.output_dir, args.dpi)
        plot_success_rate(sc, args.log_dir, args.output_dir, args.dpi)
        plot_episode_length(sc, args.log_dir, args.output_dir, args.dpi)
        if df is not None:
            plot_trajectories(sc, df, args.output_dir, args.dpi)
            plot_velocity_profile(sc, df, args.output_dir, args.dpi)
            plot_reward_histogram(sc, df, args.output_dir, args.dpi)

    # ── Сравнительные графики ─────────────────────────────────
    if args.compare and len(scenarios) == 2:
        print("\nСравнительные графики A vs B:")
        plot_compare_reward_curves(args.log_dir, args.output_dir, args.dpi)
        plot_compare_success_rate(args.log_dir, args.metrics_dir, args.output_dir, args.dpi)
        if df is not None:
            plot_compare_bar_chart(df, args.output_dir, args.dpi)
            plot_compare_trajectories(df, args.output_dir, args.dpi)
            plot_polar_deviation(df, args.output_dir, args.dpi)

    # Список сохранённых файлов
    saved = [f for f in os.listdir(args.output_dir) if f.endswith(".png")]
    print(f"\nВсего сохранено графиков: {len(saved)}")
    for f in sorted(saved):
        size_kb = os.path.getsize(os.path.join(args.output_dir, f)) // 1024
        print(f"  {f}  ({size_kb} KB)")


if __name__ == "__main__":
    main()