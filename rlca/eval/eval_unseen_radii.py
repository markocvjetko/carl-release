#!/usr/bin/env python3
"""
Eval 2: Unseen Update Rule Radii.

Tests the DQN agent (and baseline methods) on training update rules with
different kernel radii (R).  R=10 is the training baseline; other R values
test generalization.

Usage:
    python eval_unseen_radii.py
    python eval_unseen_radii.py --radii 5 10 15 20
    python eval_unseen_radii.py --methods dqn noop mass_based_proximity_dz
"""

import os
import sys
import argparse

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from rlca.eval.lib.gif_utils import frames_to_gif, overlay_action_markers
from rlca.utils import viz_style


from rlca.automata import Lenia, BatchedLeniaParams
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import (
    load_all_params, make_automaton, build_eval_env,
    load_q_network, policy_dqn, slice_params, repeat_params,
)
from rlca.eval.lib.runner import run_episode_preconfigured
from rlca.eval.lib.metrics import compute_episode_metrics, aggregate_metrics
from rlca.eval.lib.io_utils import load_completed_keys, CSVWriter, save_eval_config
from rlca.eval.lib.plotting import plot_line_comparison
from rlca.eval.lib.policies import METHODS


def swap_action_radius(env, new_radius):
    """Replace the env's circle mask with one for a different action radius."""
    device = env.device
    y = torch.arange(-new_radius, new_radius + 1, device=device)
    x = torch.arange(-new_radius, new_radius + 1, device=device)
    dy, dx = torch.meshgrid(y, x, indexing='ij')
    mask = (dy**2 + dx**2 <= new_radius**2)
    env.circle_dy = dy[mask]
    env.circle_dx = dx[mask]
    env.action_radius = new_radius


def save_grids_as_gif(grids, batch_idx, gif_path, render_scale: int = 4):
    """Save per-batch grid frames as a GIF using the shared viridis palette.

    Args:
        grids: list of (B, H, W) numpy arrays.
        batch_idx: which batch element to extract.
        gif_path: output path.
        render_scale: NN upscale factor for the rendered frames.
    """
    frames = [np.clip(g[batch_idx], 0.0, 1.0) for g in grids]
    frames_to_gif(frames, gif_path, duration=50, render_scale=render_scale)


def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    # Load params once with training R to get conditioning_dim
    train_params, params_list = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    n_params = len(params_list)
    q_network, _ = load_q_network(cfg, args.checkpoint, train_params, device, dtype)

    base_reward_targets = args.reward_targets
    action_costs = args.action_costs
    radii = args.radii
    training_R = cfg.lenia.param_R_override or 10.0
    training_action_radius = cfg.env.action_radius
    training_board_size = list(cfg.lenia.board_size)
    scale_actions = args.scale_actions
    scale_targets = args.scale_targets

    # --max_mass_frac overrides --max_mass with frac * (training H * W).
    if args.max_mass_frac is not None:
        H, W = training_board_size
        args.max_mass = args.max_mass_frac * H * W
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {args.max_mass} (training board)")

    # Methods to evaluate
    methods_to_run = args.methods if args.methods else ['dqn', 'mass_based_proximity_dz', 'noop']
    for m in methods_to_run:
        if m not in METHODS:
            raise ValueError(f"Unknown method '{m}'. Choices: {list(METHODS.keys())}")
    print(f"Methods: {methods_to_run}")

    print(f"Radii: {radii} (training: {training_R})")
    print(f"Base RT: {base_reward_targets} | AC: {action_costs}")
    if scale_actions:
        print(f"Action scaling ON: action_radius = round(R / {training_R} * {training_action_radius})")
    if scale_targets:
        print(f"Target scaling ON: RT = base_RT * (R / {training_R})²")

    soliton = args.check_solitons
    # Per-R, per-method soliton stats
    soliton_stats = {} if soliton else None

    csv_path = os.path.join(args.output_dir, 'results.csv')
    completed = load_completed_keys(csv_path, ['method', 'R', 'rt', 'ac'])
    csv_header = ['method', 'R', 'rt', 'ac', 'mean_mass_error', 'std_mass_error',
                  'mean_return', 'std_return', 'mean_noop_frac']
    if soliton:
        csv_header.append('soliton_pct')

    n_trials = args.n_trials
    chunk_size = args.chunk_size or n_params

    with CSVWriter(csv_path, csv_header) as csv_out:
        for R in radii:
            # Scale action radius proportionally to kernel radius
            if scale_actions:
                scaled_action_radius = max(1, round(R / training_R * training_action_radius))
            else:
                scaled_action_radius = None  # use training default

            # Scale reward targets, max_mass, stability_window, and board_size
            r_ratio = R / training_R
            if scale_targets:
                scale_factor = r_ratio ** 2
                reward_targets = [rt * scale_factor for rt in base_reward_targets]
                scaled_max_mass = args.max_mass * scale_factor
                scaled_stability_window = max(1, round(args.stability_window * r_ratio))
                scaled_board_size = [max(8, round(s * r_ratio)) for s in training_board_size]
            else:
                reward_targets = list(base_reward_targets)
                scaled_max_mass = args.max_mass
                scaled_stability_window = args.stability_window
                scaled_board_size = training_board_size

            print(f"\n{'='*50}")
            print(f"  R = {R}  (n_trials={n_trials}"
                  f"{f', action_radius={scaled_action_radius}' if scale_actions else ''}"
                  f"{f', board={scaled_board_size}' if scale_targets else ''}"
                  f"{f', RT={[round(rt,1) for rt in reward_targets]}' if scale_targets else ''})")
            print(f"{'='*50}")

            # Load params with this R override
            R_params, _ = load_all_params(
                cfg.lenia.param_json_path,
                filter_quad4=cfg.lenia.param_filter_quad4,
                R_override=R,
                dt=cfg.lenia.dt,
                device=device,
            )

            save_videos = args.save_videos and soliton
            video_dir_R = os.path.join(args.output_dir, 'videos', f'R_{int(R)}')
            saved_rule_videos = set()  # track which rule indices already have a video
            if soliton_stats is not None:
                soliton_stats[R] = {}

            for method_name in methods_to_run:
                method_info = METHODS[method_name]
                policy_fn = method_info['policy']

                if soliton_stats is not None:
                    soliton_stats[R][method_name] = {'mass_means': [], 'velocities': []}

                print(f"\n  --- Method: {method_info['label']} ---")

                for chunk_start in range(0, n_params, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, n_params)
                    n_chunk = chunk_end - chunk_start
                    chunk_params = slice_params(R_params, chunk_start, chunk_end)
                    batch_params = repeat_params(chunk_params, n_trials)
                    B = n_chunk * n_trials

                    automaton = make_automaton(scaled_board_size, batch_params, device)
                    # Build env with training action radius so warm-up uses consistent blob sizes
                    env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype)

                    for rt in reward_targets:
                        for ac in action_costs:
                            key = (method_name, str(R), f'{rt:.6g}', f'{ac:.6g}')
                            if key in completed:
                                continue

                            print(f"  [{method_info['label']}] R={R} RT={rt} AC={ac} ...",
                                  end='', flush=True)

                            # After reset (warm-up uses training radius), swap to scaled radius
                            swap_cb = (lambda env, r=scaled_action_radius: swap_action_radius(env, r)
                                       if scaled_action_radius is not None else None)

                            result = run_episode_preconfigured(
                                env, policy_fn, q_network, cfg,
                                frame_stack=cfg.env.frame_stack,
                                action_cost=ac, reward_target=rt,
                                soliton_check=soliton,
                                n_post_steps=args.n_post_steps,
                                max_mass=scaled_max_mass,
                                save_last_n_grids=200 if (save_videos and method_name == 'dqn') else 0,
                                track_com=soliton,
                                post_reset_callback=swap_cb,
                                record_episode_grids=(save_videos and method_name == 'dqn'),
                            )
                            ep_metrics = compute_episode_metrics(result, rt)

                            row = [
                                method_name,
                                R, f'{rt:.6g}', f'{ac:.6g}',
                                f'{ep_metrics["time_avg_mass_error"].mean():.4f}',
                                f'{ep_metrics["time_avg_mass_error"].std():.4f}',
                                f'{ep_metrics["episode_return"].mean():.4f}',
                                f'{ep_metrics["episode_return"].std():.4f}',
                                f'{ep_metrics["noop_frac"].mean():.4f}',
                            ]
                            if soliton:
                                row.append(f'{ep_metrics["soliton_pct"]:.2f}')
                            csv_out.writerow(row)
                            print(f" err={ep_metrics['time_avg_mass_error'].mean():.2f}")

                            # Save two videos per rule that produced a soliton (DQN only):
                            # an agent-episode GIF with action markers and the
                            # post-rollout soliton GIF.
                            if (method_name == 'dqn' and save_videos
                                    and result.post_grids and result.is_soliton is not None):
                                action_values = env.action_value.cpu().tolist()
                                for i in range(n_chunk):
                                    rule_idx = chunk_start + i
                                    if rule_idx in saved_rule_videos:
                                        continue
                                    start = i * n_trials
                                    end = start + n_trials
                                    soliton_trials = np.where(result.is_soliton[start:end])[0]
                                    if len(soliton_trials) == 0:
                                        continue
                                    batch_el = start + soliton_trials[0]
                                    p = params_list[rule_idx]
                                    mu, sigma = p['mu'], p['sigma']
                                    beta_str = '_'.join(f'{b:.2f}' for b in p['beta'])
                                    stem = f'rule{rule_idx}_mu{mu:.4f}_s{sigma:.4f}_b{beta_str}'
                                    if result.episode_grids is not None:
                                        ep_grids = [g[batch_el] for g in result.episode_grids]
                                        ep_actions = (
                                            [int(a[batch_el]) for a in result.episode_actions]
                                            if result.episode_actions is not None else []
                                        )
                                        ep_rgb = overlay_action_markers(
                                            ep_grids, ep_actions,
                                            action_values=action_values,
                                            board_size=env.automaton.board_size,
                                            action_radius=getattr(env, 'action_radius', None),
                                            render_scale=args.render_scale,
                                        )
                                        frames_to_gif(
                                            ep_rgb,
                                            os.path.join(video_dir_R, f'{stem}_episode.gif'),
                                            duration=50,
                                        )
                                    soliton_path = os.path.join(video_dir_R, f'{stem}_soliton.gif')
                                    save_grids_as_gif(result.post_grids, batch_el, soliton_path,
                                                      render_scale=args.render_scale)
                                    saved_rule_videos.add(rule_idx)
                                    print(f"    Video saved: {soliton_path}")

                            # Collect per-soliton mass and velocity stats
                            if (soliton_stats is not None
                                    and result.is_soliton is not None
                                    and result.post_com is not None):
                                H_s, W_s = scaled_board_size
                                sol_mask = result.is_soliton  # (B,)
                                sol_idxs = np.where(sol_mask)[0]
                                for b in sol_idxs:
                                    # Mean mass in stability window
                                    window = min(scaled_stability_window, args.n_post_steps)
                                    mass_mean = result.post_mass_trajectory[-window:, b].mean()
                                    soliton_stats[R][method_name]['mass_means'].append(float(mass_mean))

                                    # Velocity: mean displacement per step (periodic boundary)
                                    com_traj = result.post_com[-window:, b]  # (window, 2)
                                    dy = np.diff(com_traj[:, 0])
                                    dx = np.diff(com_traj[:, 1])
                                    # Handle periodic wrapping
                                    dy = dy - H_s * np.round(dy / H_s)
                                    dx = dx - W_s * np.round(dx / W_s)
                                    speed = np.sqrt(dy**2 + dx**2).mean()
                                    soliton_stats[R][method_name]['velocities'].append(float(speed))

                    del automaton, env
                    torch.cuda.empty_cache()

    print(f"\nResults: {csv_path}")
    generate_plots(csv_path, args.output_dir, radii, training_R, methods_to_run,
                   soliton_stats)


def plot_soliton_distributions(soliton_stats, output_dir, training_R):
    """Plot overlaid distributions of soliton mass means and velocities per R.

    Uses the DQN method's stats if available, otherwise the first method with data.
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    # Flatten to per-R, picking DQN or first available method
    flat_stats = {}
    for R in sorted(soliton_stats):
        for method_name in ['dqn'] + list(soliton_stats[R].keys()):
            if method_name in soliton_stats[R] and soliton_stats[R][method_name]['mass_means']:
                flat_stats[R] = soliton_stats[R][method_name]
                break

    radii_with_data = [R for R in sorted(flat_stats) if flat_stats[R]['mass_means']]
    if not radii_with_data:
        return

    colors = plt.cm.viridis(np.linspace(0, 1, len(radii_with_data)))

    # Mass distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    for R, color in zip(radii_with_data, colors):
        vals = flat_stats[R]['mass_means']
        label = f'R={int(R)} (n={len(vals)})'
        ax.hist(vals, bins=20, alpha=0.4, color=color, label=label, density=True)
    if training_R in flat_stats:
        ax.axvline(np.mean(flat_stats[training_R]['mass_means']),
                   color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'Training R={int(training_R)} mean')
    ax.set_xlabel('Soliton Mean Mass', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Soliton Mass Distribution by Kernel Radius', fontsize=13)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'soliton_mass_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")

    # Velocity distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    for R, color in zip(radii_with_data, colors):
        vals = flat_stats[R]['velocities']
        label = f'R={int(R)} (n={len(vals)})'
        ax.hist(vals, bins=20, alpha=0.4, color=color, label=label, density=True)
    if training_R in flat_stats:
        ax.axvline(np.mean(flat_stats[training_R]['velocities']),
                   color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'Training R={int(training_R)} mean')
    ax.set_xlabel('Soliton Velocity (pixels/step)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Soliton Velocity Distribution by Kernel Radius', fontsize=13)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'soliton_velocity_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")


def generate_plots(csv_path, output_dir, radii, training_R, methods_to_run,
                   soliton_stats=None):
    """Generate comparison plots from CSV, one line per method."""
    import csv as csv_mod

    data = {}
    with open(csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            method = row['method']
            R = float(row['R'])
            rt = float(row['rt'])
            ac = float(row['ac'])
            data[(method, R, rt, ac)] = row

    # Build per-method line data: mean_mass_error vs R (averaged over RT, AC)
    lines_err = {}
    lines_sol = {}
    has_soliton = 'soliton_pct' in next(iter(data.values()), {})

    for method_name in methods_to_run:
        label = METHODS[method_name]['label']
        means = []
        stds = []
        sol_means = []
        for R in radii:
            errs = [float(v['mean_mass_error']) for k, v in data.items()
                    if k[0] == method_name and k[1] == R]
            means.append(np.mean(errs) if errs else np.nan)
            stds.append(np.std(errs) if errs else 0)
            if has_soliton:
                pcts = [float(v['soliton_pct']) for k, v in data.items()
                        if k[0] == method_name and k[1] == R]
                sol_means.append(np.mean(pcts) if pcts else np.nan)
        lines_err[label] = (np.array(means), np.array(stds))
        if has_soliton:
            lines_sol[label] = (np.array(sol_means), None)

    # 1. Mass error vs R — all methods
    plot_line_comparison(
        x_values=radii,
        lines_dict=lines_err,
        xlabel='Kernel Radius (R)',
        ylabel='Mean |M_t - τ|',
        title='Performance Degradation vs Kernel Radius',
        path=os.path.join(output_dir, 'radius_degradation.png'),
        highlight_x=training_R,
    )

    # 2. Soliton % vs R — all methods
    if has_soliton and lines_sol:
        plot_line_comparison(
            x_values=radii,
            lines_dict=lines_sol,
            xlabel='Kernel Radius (R)',
            ylabel='Soliton %',
            title='Soliton Formation Rate vs Kernel Radius',
            path=os.path.join(output_dir, 'radius_soliton_pct.png'),
            highlight_x=training_R,
        )

    if soliton_stats is not None:
        plot_soliton_distributions(soliton_stats, output_dir, training_R)


def main():
    default_run_dir = EXPERIMENTS_DIR / 'mass-best-run' / 'runs' / 'dqn_lenia_mass__mass_best_run__fresh-parody'
    default_config = str(default_run_dir / 'config.yaml')
    default_ckpt = None
    models_dir = default_run_dir / 'models'
    if models_dir.is_dir():
        ckpts = sorted(models_dir.glob('model_step_*.pth'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        if ckpts:
            default_ckpt = str(ckpts[-1])
    default_output = str(default_run_dir / 'eval_unseen_radii')

    parser = argparse.ArgumentParser(description='Eval 2: Unseen update rule radii')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--radii', nargs='+', type=float, default=[4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26])
    parser.add_argument('--scale_actions', action='store_true',
                        help='Scale action_radius proportionally to R (maintains R/action_radius ratio from training)')
    parser.add_argument('--scale_targets', action='store_true',
                        help='Scale reward_targets by (R/training_R)² to match pattern size')
    parser.add_argument('--reward_targets', nargs='+', type=float, default=[50, 100, 150, 200])
    parser.add_argument('--action_costs', nargs='+', type=float, default=[0.0, 0.1, 0.2])
    parser.add_argument('--methods', nargs='+', default=None,
                        choices=list(METHODS.keys()),
                        help='Methods to evaluate (default: dqn, mass_based_proximity_dz, noop)')
    parser.add_argument('--n_trials', type=int, default=1,
                        help='Trials per update rule (default: 1)')
    parser.add_argument('--chunk_size', type=int, default=None)
    parser.add_argument('--check_solitons', action='store_true')
    parser.add_argument('--render_scale', type=int, default=4,
                        help='NN upscale factor for GIF frames')
    parser.add_argument('--save_videos', action='store_true',
                        help='Save GIF of last 200 post-episode frames for each soliton-producing rule')
    parser.add_argument('--n_post_steps', type=int, default=1000)
    parser.add_argument('--stability_window', type=int, default=500,
                        help='Trailing post-episode window for soliton mass / '
                             'velocity statistics (scaled by R when '
                             '--scale_targets is set). Does not affect soliton '
                             'detection. Default: 500')
    parser.add_argument('--max_mass', type=float, default=400.0)
    parser.add_argument('--max_mass_frac', type=float, default=None,
                        help='If set, base max_mass = frac * H * W from the training '
                             'board (then per-R scaled by r_ratio² when --scale_targets). '
                             'Overrides --max_mass.')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_eval(args)


if __name__ == '__main__':
    main()
