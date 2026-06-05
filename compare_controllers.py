#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from trajectory_tracking_env import TurtleBot3Env

MODES = ['pid', 'ppo', 'hybrid']

def _resolve_model_path(model_arg):
    p = Path(model_arg)
    if p.is_file():
        return str(p)
    if p.is_dir():
        candidates = sorted(p.rglob('best_model.zip'), key=lambda x: x.stat().st_mtime)
        if candidates:
            return str(candidates[-1])
        zips = sorted(p.rglob('*.zip'), key=lambda x: x.stat().st_mtime)
        if zips:
            return str(zips[-1])
    if '...' in model_arg:
        roots = []
        for root in ['logs_hybrid', 'logs_pid', 'logs_ppo', 'logs']:
            rp = Path(root)
            if rp.exists():
                roots.append(rp)
        for root in roots:
            candidates = sorted(root.rglob('best_model.zip'), key=lambda x: x.stat().st_mtime)
            if candidates:
                return str(candidates[-1])
            zips = sorted(root.rglob('*.zip'), key=lambda x: x.stat().st_mtime)
            if zips:
                return str(zips[-1])
    if any(ch in model_arg for ch in '*?[]'):
        matches = [Path(x) for x in glob.glob(model_arg) if Path(x).is_file()]
        if matches:
            matches.sort(key=lambda x: x.stat().st_mtime)
            return str(matches[-1])
    if str(p).endswith('.zip.zip') and Path(str(p)[:-4]).is_file():
        return str(p)[:-4]
    if Path(str(p) + '.zip').is_file():
        return str(p) + '.zip'
    for root in ['logs_hybrid', 'logs_pid', 'logs_ppo', 'logs']:
        rp = Path(root)
        if rp.exists():
            candidates = sorted(rp.rglob('best_model.zip'), key=lambda x: x.stat().st_mtime)
            if candidates:
                return str(candidates[-1])
    raise FileNotFoundError(f'Cannot resolve model path: {model_arg}')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='Path to best_model.zip or a directory containing it')
    p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--out_dir', type=str, default='comparison')
    return p.parse_args()

def _run_episode(model, mode, seed):
    env = TurtleBot3Env(eval_mode=True, controller_mode=mode)
    obs, _ = env.reset(seed=seed)
    done = False
    ctes = []
    heads = []
    tracks = []
    revs = []
    steps = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ctes.append(abs(float(info.get('cte', 0.0))))
        heads.append(abs(float(info.get('heading_err', 0.0))))
        tracks.append(float(info.get('track_following_score', 0.0)))
        revs.append(1.0 if bool(info.get('backward', False)) else 0.0)
        steps += 1
    env.close()
    return {
        'success': 1.0 if info.get('is_success', False) else 0.0,
        'mean_cte': float(np.mean(ctes)) if ctes else np.nan,
        'mean_heading_err': float(np.mean(heads)) if heads else np.nan,
        'mean_track_score': float(np.mean(tracks)) if tracks else np.nan,
        'mean_reverse_ratio': float(np.mean(revs)) if revs else np.nan,
        'mean_steps': float(steps),
        'integral_cte_final': float(getattr(env, 'integral_cte', np.nan)),
    }

def print_table(df):
    cols = ['mode', 'success_rate', 'mean_cte', 'mean_heading_err', 'mean_track_score', 'mean_reverse_ratio', 'mean_steps']
    widths = {c: max(len(c), max(len(f'{v}') for v in df[c])) for c in cols}
    header = ' | '.join(c.ljust(widths[c]) for c in cols)
    print(header)
    print('-' * len(header))
    for _, r in df.iterrows():
        print(
            f"{r['mode']:<{widths['mode']}} | "
            f"{r['success_rate']:<{widths['success_rate']}.3f} | "
            f"{r['mean_cte']:<{widths['mean_cte']}.4f} | "
            f"{r['mean_heading_err']:<{widths['mean_heading_err']}.4f} | "
            f"{r['mean_track_score']:<{widths['mean_track_score']}.4f} | "
            f"{r['mean_reverse_ratio']:<{widths['mean_reverse_ratio']}.4f} | "
            f"{r['mean_steps']:<{widths['mean_steps']}.1f}"
        )

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = _resolve_model_path(args.model)
    model = PPO.load(model_path)

    rows = []
    for mode in MODES:
        metrics = [_run_episode(model, mode, args.seed + i) for i in range(args.episodes)]
        dfm = pd.DataFrame(metrics)
        rows.append({
            'mode': mode,
            'success_rate': dfm['success'].mean(),
            'mean_cte': dfm['mean_cte'].mean(),
            'mean_heading_err': dfm['mean_heading_err'].mean(),
            'mean_track_score': dfm['mean_track_score'].mean(),
            'mean_reverse_ratio': dfm['mean_reverse_ratio'].mean(),
            'mean_steps': dfm['mean_steps'].mean(),
        })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out_dir, 'comparison_results.csv'), index=False)
    print_table(out)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    metrics = [
        ('success_rate', 'Success rate'),
        ('mean_cte', 'Mean CTE'),
        ('mean_track_score', 'Track score'),
        ('mean_reverse_ratio', 'Reverse ratio'),
    ]
    for ax, (col, title) in zip(axes.flat, metrics):
        ax.bar(out['mode'], out[col], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_title(title)
        ax.grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'comparison_bar.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()