#!/usr/bin/env python3
import argparse, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import imageio.v2 as imageio
from stable_baselines3 import PPO
from trajectory_tracking_env import TurtleBot3Env, ARENA_SIZE, OBSTACLE_RADIUS, OBS_DIM

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})
BG, GRID, YELLOW, GREEN, BLUE, BLACK = "white", "#d3d3d3", "#f2c200", "#2ca02c", "#1f77b4", "#222222"

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--log_dir", required=True); p.add_argument("--model", default=None); p.add_argument("--n_episodes", type=int, default=3); p.add_argument("--fps", type=int, default=12); p.add_argument("--seed", type=int, default=100); return p.parse_args()

def style_ax(ax):
    ax.set_facecolor(BG); ax.grid(True, color=GRID, linewidth=1.0, alpha=0.9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8); ax.spines["bottom"].set_linewidth(1.8)
    ax.tick_params(axis="both", width=1.5, length=6, direction="out", colors=BLACK)

def draw_arrow(ax, x, y, theta, length=0.28):
    ax.add_patch(FancyArrowPatch((x,y),(x+length*math.cos(theta),y+length*math.sin(theta)),arrowstyle='-|>',mutation_scale=24,linewidth=2.2,color=BLUE,zorder=6))

def _to_obs(obs):
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape[0] == OBS_DIM:
        return obs
    if obs.shape[0] == OBS_DIM - 1:
        return np.concatenate([obs, np.array([0.0], dtype=np.float32)])
    if obs.shape[0] > OBS_DIM:
        return obs[:OBS_DIM]
    pad = np.zeros(OBS_DIM - obs.shape[0], dtype=np.float32)
    return np.concatenate([obs, pad])

def collect_episode(model, env, seed):
    obs, _ = env.reset(seed=seed)
    obs = _to_obs(obs)
    frames, done, path_x, path_y = [], False, [], []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, reward, terminated, truncated, info = env.step(action)
        obs = _to_obs(obs)
        done = terminated or truncated
        path_x.append(env.robot_x); path_y.append(env.robot_y)
        frames.append({"x":env.robot_x,"y":env.robot_y,"theta":env.robot_theta,"obstacles":list(env.obstacles),"waypoints":list(env.waypoints),"path_x":list(path_x),"path_y":list(path_y),"success":bool(info.get("is_success", False)),"collision":bool(info.get("collision", False)),"step":int(info.get("step_count", len(path_x))),"reward":float(reward),"progress":float(info.get("progress", 0.0))})
    return frames, info

def _canvas_to_rgb_array(fig):
    fig.canvas.draw()
    if hasattr(fig.canvas, "buffer_rgba"):
        return np.array(np.asarray(fig.canvas.buffer_rgba())[...,:3], copy=True)
    w,h = fig.canvas.get_width_height(); raw = fig.canvas.tostring_argb(); arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    return np.array(arr[:, :, 1:4][:, :, ::-1], copy=True)

def render_gif(frames, save_path, fps):
    fig, ax = plt.subplots(figsize=(6.4, 6.4)); fig.patch.set_facecolor(BG); style_ax(ax)
    half = ARENA_SIZE / 2.0; ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal", adjustable="box")
    for ox, oy in frames[0]["obstacles"]:
        ax.add_patch(Circle((ox, oy), OBSTACLE_RADIUS, facecolor="#cc3333", edgecolor="#8b1a1a", alpha=0.95, zorder=3))
    ref_x = [p[0] for p in frames[0]["waypoints"]]; ref_y = [p[1] for p in frames[0]["waypoints"]]
    ax.plot(ref_x, ref_y, color=YELLOW, linewidth=2.8, label="Заданная траектория", zorder=2)
    path_line, = ax.plot([], [], color=GREEN, linewidth=2.2, linestyle="--", label="Путь робота", zorder=4)
    robot_mark = ax.scatter([], [], s=180, c=BLUE, marker="^", edgecolors="#0f3554", linewidths=1.2, zorder=6)
    status_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=10, color=BLACK)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    imgs=[]
    for f in frames:
        path_line.set_data(f["path_x"], f["path_y"])
        robot_mark.set_offsets(np.array([[f["x"], f["y"]]]))
        for p in list(ax.patches):
            if isinstance(p, FancyArrowPatch): p.remove()
        draw_arrow(ax, f["x"], f["y"], f["theta"])
        status = "Успех" if f["success"] else ("Столкновение" if f["collision"] else "Выполняется")
        status_text.set_text(f"Шаг: {f['step']}\nНаграда: {f['reward']:.1f}\nПрогресс: {f['progress']*100:.1f}%\n{status}")
        imgs.append(_canvas_to_rgb_array(fig))
    imageio.mimsave(save_path, imgs, fps=fps); plt.close(fig)

def main():
    args=parse_args(); run_name=os.path.basename(args.log_dir.rstrip('/\\')); out_dir=os.path.join('results', run_name, 'gifs'); os.makedirs(out_dir, exist_ok=True)
    model_path=args.model or ('best_model/best_model.zip' if os.path.exists('best_model/best_model.zip') else os.path.join(args.log_dir, 'best_model.zip'))
    model=PPO.load(model_path)
    env=TurtleBot3Env(eval_mode=True)
    for i in range(args.n_episodes):
        frames, info = collect_episode(model, env, args.seed + i)
        status = 'success' if info.get('is_success', False) else ('collision' if info.get('collision', False) else 'timeout')
        save_path=os.path.join(out_dir, f'episode_{i+1:02d}_{status}.gif')
        render_gif(frames, save_path, args.fps)
        print(save_path)
    env.close()

if __name__=='__main__': main()