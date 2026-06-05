#!/usr/bin/env python3
"""
plot_gazebo_results.py — читает все CSV из gazebo_runs/ и строит красивые графики.

Использование:
  python3 plot_gazebo_results.py                   # последняя сессия
  python3 plot_gazebo_results.py --session 2026-05-10_19-18-41
"""

import argparse, math, glob, csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOM        = 2.5
GOAL_RADIUS = 0.20
RUN_COLORS  = ['#2a9d8f','#e9c46a','#f4a261','#e76f51','#a8dadc',
               '#457b9d','#e63946','#52b788','#ff6b6b','#cdb4db']
BG, FG = '#0d0d14', '#ccccdd'


def load_session(session_dir):
    runs = []
    for csv_path in sorted(Path(session_dir).glob("run*_log.csv")):
        rows = list(csv.DictReader(open(csv_path)))
        if not rows:
            continue
        xs    = [float(r['x'])     for r in rows]
        ys    = [float(r['y'])     for r in rows]
        dists = [float(r['dist'])  for r in rows]
        vs    = [float(r['v'])     for r in rows]
        ws    = [float(r['omega']) for r in rows]
        # цель — точка где dist минимальна
        mi = dists.index(min(dists))
        gx = xs[mi] + min(dists) * 0.0  # из логов достать нельзя напрямую
        # берём из имени если есть, иначе оставляем 0
        runs.append({'xs': xs, 'ys': ys, 'dists': dists,
                     'vs': vs, 'ws': ws,
                     'steps': len(rows),
                     'success': dists[-1] < GOAL_RADIUS,
                     'path': csv_path})
    return runs


def plot(session_dir, out_path):
    runs = load_session(session_dir)
    if not runs:
        print(f"❌ CSV не найдены в {session_dir}")
        return

    n = len(runs)
    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    name = Path(session_dir).name
    fig.suptitle(f"Результаты Gazebo Deploy  |  {name}  |  {n} заездов",
                 color=FG, fontsize=12)

    # ── Траектории ────────────────────────────────────
    ax1 = fig.add_subplot(2, 3, (1, 4))
    ax1.set_facecolor('#12121a')
    ax1.set_xlim(-ROOM-0.2, ROOM+0.2)
    ax1.set_ylim(-ROOM-0.2, ROOM+0.2)
    ax1.set_aspect('equal')
    ax1.set_title("Траектории всех заездов", color=FG, fontsize=10)
    for v in np.arange(-ROOM+1, ROOM, 1):
        ax1.axvline(v, color='#1e1e2e', lw=0.4)
        ax1.axhline(v, color='#1e1e2e', lw=0.4)
    ax1.add_patch(plt.Polygon([[-ROOM,-ROOM],[ROOM,-ROOM],[ROOM,ROOM],[-ROOM,ROOM]],
                  closed=True, fill=False, edgecolor='#4a4a6a', lw=2))
    ax1.plot(0, 0, 'o', color='white', ms=8, zorder=9, label='Старт (0,0)')
    for i, rd in enumerate(runs):
        c = RUN_COLORS[i % len(RUN_COLORS)]
        ax1.plot(rd['xs'], rd['ys'], '-', color=c, lw=1.8, alpha=0.85,
                 label=f"#{i+1} {'✅' if rd['success'] else '❌'}")
        # финальная точка
        ax1.plot(rd['xs'][-1], rd['ys'][-1], 'o', color=c, ms=6, zorder=9)
    ax1.legend(fontsize=7.5, facecolor='#1a1a2a', labelcolor=FG,
               edgecolor='#3a3a5a', ncol=2)
    _style(ax1, FG)

    # ── Дистанции ─────────────────────────────────────
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_facecolor('#12121a')
    for i, rd in enumerate(runs):
        ax2.plot(rd['dists'], color=RUN_COLORS[i % len(RUN_COLORS)],
                 lw=1.5, label=f"#{i+1}", alpha=0.85)
    ax2.axhline(GOAL_RADIUS, color='#ff6b6b', lw=1.2, ls='--',
                label=f'порог={GOAL_RADIUS}м')
    ax2.set_title("Дистанция до цели (м)", color=FG, fontsize=9)
    ax2.set_xlabel("шаг", color=FG, fontsize=8)
    ax2.legend(fontsize=7, facecolor='#1a1a2a', labelcolor=FG,
               edgecolor='#3a3a5a', ncol=2)
    _style(ax2, FG)

    # ── Скорость v ────────────────────────────────────
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_facecolor('#12121a')
    for i, rd in enumerate(runs):
        ax3.plot(rd['vs'], color=RUN_COLORS[i % len(RUN_COLORS)],
                 lw=1.2, alpha=0.7)
    ax3.set_title("Линейная скорость v (м/с)", color=FG, fontsize=9)
    ax3.set_xlabel("шаг", color=FG, fontsize=8)
    _style(ax3, FG)

    # ── Угловая скорость ω ────────────────────────────
    ax4 = fig.add_subplot(2, 3, 5)
    ax4.set_facecolor('#12121a')
    for i, rd in enumerate(runs):
        ax4.plot(rd['ws'], color=RUN_COLORS[i % len(RUN_COLORS)],
                 lw=1.2, alpha=0.7)
    ax4.set_title("Угловая скорость ω (рад/с)", color=FG, fontsize=9)
    ax4.set_xlabel("шаг", color=FG, fontsize=8)
    _style(ax4, FG)

    # ── Таблица ───────────────────────────────────────
    ax5 = fig.add_subplot(2, 3, 6)
    ax5.set_facecolor('#12121a')
    ax5.axis('off')
    succ = sum(1 for r in runs if r['success'])
    rows_t = [["#", "Шагов", "d_fin", "v_ср", "|ω|_ср", "✓"]]
    for i, rd in enumerate(runs):
        path_m = sum(math.hypot(rd['xs'][j]-rd['xs'][j-1],
                                rd['ys'][j]-rd['ys'][j-1])
                     for j in range(1, len(rd['xs'])))
        rows_t.append([
            str(i+1),
            str(rd['steps']),
            f"{rd['dists'][-1]:.2f}",
            f"{np.mean(rd['vs']):.3f}",
            f"{np.mean(np.abs(rd['ws'])):.3f}",
            "✅" if rd['success'] else "❌"
        ])
    rows_t.append(["ΣΣ", "—", "—", "—", "—", f"{succ}/{n}"])
    tbl = ax5.table(cellText=rows_t[1:], colLabels=rows_t[0],
                    cellLoc='center', loc='center', bbox=[0,0,1,1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor('#1a1a2a' if r > 0 else '#2a2a3a')
        cell.set_edgecolor('#3a3a5a')
        cell.set_text_props(color=FG)
    ax5.set_title(f"Статистика  ({succ}/{n} успешно)", color=FG, fontsize=9, pad=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(out_path), dpi=130, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"✅ График сохранён: {out_path}")


def _style(ax, fg):
    for sp in ax.spines.values():
        sp.set_edgecolor('#3a3a5a')
    ax.tick_params(colors=fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.grid(True, color='#1e1e2e', lw=0.4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--session', default=None,
                   help='Имя папки сессии (по умолчанию — последняя)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    base = Path('gazebo_runs')
    if args.session:
        session_dir = base / args.session
    else:
        sessions = sorted(base.iterdir()) if base.exists() else []
        if not sessions:
            print("❌ Папка gazebo_runs/ пуста — сначала запусти deploy_gazebo.py")
            return
        session_dir = sessions[-1]

    print(f"Читаю сессию: {session_dir}")
    out_path = Path(args.out) if args.out else session_dir / "gazebo_plot.png"
    plot(session_dir, out_path)


if __name__ == '__main__':
    main()
