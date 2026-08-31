#!/usr/bin/env python3
"""
Eval 4: Action Configuration Generalization.

Tests the DQN agent with different action_radius and action_value magnitudes.
The model still outputs 3 channels (same architecture), but the physical effect
of each action changes. The model is unaware of these changes (zero-shot transfer).

Pattern: [+mag, -mag, 0.0] (symmetric).

Usage:
    python eval_action_generalization.py
    python eval_action_generalization.py --action_radii 3 5 10 --action_magnitudes 0.1 0.3 0.5
"""

import os
import sys
import argparse

import numpy as np
import torch
from omegaconf import OmegaConf


from rlca.automata import Lenia
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import (
    load_all_params, make_automaton, build_eval_env,
    load_q_network, policy_dqn, slice_params, repeat_params,
)
from rlca.eval.lib.runner import run_episode_preconfigured
from rlca.eval.lib.metrics import compute_episode_metrics
from rlca.eval.lib.io_utils import load_completed_keys, CSVWriter, save_eval_config
from rlca.eval.lib.plotting import plot_grid_heatmap
from rlca.eval.lib.gif_utils import frames_to_gif, overlay_action_markers


def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    all_params, params_list = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    n_params = len(params_list)
    q_network, _ = load_q_network(cfg, args.checkpoint, all_params, device, dtype)

    action_radii = args.action_radii
    action_magnitudes = args.action_magnitudes
    reward_targets = args.reward_targets
    action_costs = args.action_costs
    training_radius = cfg.env.action_radius
    training_mag = abs(cfg.env.action_value[0])

    print(f"Action radii: {action_radii} (training: {training_radius})")
    print(f"Action magnitudes: {action_magnitudes} (training: {training_mag})")
    print(f"RT: {reward_targets} | AC: {action_costs}")

    # --max_mass_frac overrides --max_mass with frac * H * W
    if args.max_mass_frac is not None:
        H, W = cfg.lenia.board_size
        args.max_mass = args.max_mass_frac * H * W
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {args.max_mass}")

    soliton = args.check_solitons
    save_soliton_videos = args.save_soliton_videos
    if save_soliton_videos and not soliton:
        print("--save_soliton_videos requires --check_solitons, enabling it.")
        soliton = True
    if soliton:
        print(f"Soliton check ON: n_post_steps={args.n_post_steps}, "
              f"max_mass={args.max_mass}")
    if save_soliton_videos:
        print(f"Soliton video recording ON: saving last {args.video_n_frames} post-episode frames")

    csv_path = os.path.join(args.output_dir, 'results.csv')
    completed = load_completed_keys(csv_path, ['action_radius', 'action_magnitude', 'rt', 'ac'])
    csv_header = ['action_radius', 'action_magnitude', 'rt', 'ac',
                  'mean_mass_error', 'std_mass_error',
                  'mean_return', 'std_return', 'mean_noop_frac']
    if soliton:
        csv_header.append('soliton_pct')

    n_trials = args.n_trials
    chunk_size = args.chunk_size or n_params

    with CSVWriter(csv_path, csv_header) as csv_out:
        for radius in action_radii:
            for mag in action_magnitudes:
                action_value = [mag, -mag, 0.0]
                print(f"\n--- radius={radius}, mag={mag} "
                      f"(action_value={action_value}, n_trials={n_trials}) ---")

                for chunk_start in range(0, n_params, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, n_params)
                    chunk_params = slice_params(all_params, chunk_start, chunk_end)
                    batch_params = repeat_params(chunk_params, n_trials)
                    B = (chunk_end - chunk_start) * n_trials

                    automaton = make_automaton(
                        cfg.lenia.board_size, batch_params, device
                    )
                    env = build_eval_env(
                        cfg, automaton, batch_size=B, dtype=dtype,
                        action_radius_override=radius,
                        action_value_override=action_value,
                    )

                    for rt in reward_targets:
                        for ac in action_costs:
                            key = (str(radius), f'{mag:.6g}', f'{rt:.6g}', f'{ac:.6g}')
                            if key in completed:
                                continue

                            print(f"  r={radius} m={mag} RT={rt} AC={ac} ...",
                                  end='', flush=True)

                            result = run_episode_preconfigured(
                                env, policy_dqn, q_network, cfg,
                                frame_stack=cfg.env.frame_stack,
                                action_cost=ac, reward_target=rt,
                                soliton_check=soliton,
                                n_post_steps=args.n_post_steps,
                                max_mass=args.max_mass,
                                save_last_n_grids=args.video_n_frames if save_soliton_videos else 0,
                                record_episode_grids=save_soliton_videos,
                            )
                            ep_metrics = compute_episode_metrics(result, rt)

                            if (save_soliton_videos
                                    and result.is_soliton is not None
                                    and result.post_grids):
                                sol_mask = result.is_soliton.astype(bool)
                                vid_dir = os.path.join(
                                    args.output_dir, 'soliton_videos',
                                    f'r{radius}_m{mag:.3f}_rt{rt:.1f}_ac{ac:.3f}')
                                action_values = env.action_value.cpu().tolist()
                                n_chunk = (chunk_end - chunk_start)
                                for i in range(n_chunk):
                                    rule_idx = chunk_start + i
                                    start = i * n_trials
                                    end = start + n_trials
                                    sol_trials = np.where(sol_mask[start:end])[0]
                                    if len(sol_trials) == 0:
                                        continue
                                    b = start + sol_trials[0]
                                    # Agent-episode video with smooth action markers.
                                    if result.episode_grids is not None:
                                        ep_grids = [g[b] for g in result.episode_grids]
                                        ep_actions = (
                                            [int(a[b]) for a in result.episode_actions]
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
                                            os.path.join(vid_dir, f'rule_{rule_idx:03d}_episode.gif'),
                                            duration=50,
                                        )
                                    # Post-rollout soliton video.
                                    frames = [g[b] for g in result.post_grids]
                                    frames_to_gif(
                                        frames,
                                        os.path.join(vid_dir, f'rule_{rule_idx:03d}_soliton.gif'),
                                        duration=50,
                                        render_scale=args.render_scale,
                                    )

                            mass_errors = ep_metrics['time_avg_mass_error']
                            returns = ep_metrics['episode_return']
                            noop_fracs = ep_metrics['noop_frac']

                            row = [
                                radius, f'{mag:.6g}', f'{rt:.6g}', f'{ac:.6g}',
                                f'{mass_errors.mean():.4f}', f'{mass_errors.std():.4f}',
                                f'{returns.mean():.4f}', f'{returns.std():.4f}',
                                f'{noop_fracs.mean():.4f}',
                            ]
                            if soliton:
                                row.append(f'{ep_metrics["soliton_pct"]:.2f}')
                            csv_out.writerow(row)
                            print(f" err={mass_errors.mean():.2f}")

                    del automaton, env
                    torch.cuda.empty_cache()

    print(f"\nResults: {csv_path}")
    generate_plots(csv_path, args.output_dir, action_radii, action_magnitudes,
                   reward_targets, action_costs, training_radius, training_mag)


def generate_plots(csv_path, output_dir, action_radii, action_magnitudes,
                   reward_targets, action_costs, training_radius, training_mag):
    """Generate grid heatmap from CSV."""
    import csv as csv_mod

    data = {}
    with open(csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            key = (int(row['action_radius']), float(row['action_magnitude']),
                   float(row['rt']), float(row['ac']))
            data[key] = row

    # Grid heatmap: rows=radius, cols=magnitude, value=mean_mass_error averaged over RT/AC
    n_rows = len(action_radii)
    n_cols = len(action_magnitudes)
    matrix = np.full((n_rows, n_cols), np.nan)

    for i, radius in enumerate(action_radii):
        for j, mag in enumerate(action_magnitudes):
            errors = []
            for rt in reward_targets:
                for ac in action_costs:
                    key = (radius, mag, rt, ac)
                    if key in data:
                        errors.append(float(data[key]['mean_mass_error']))
            if errors:
                matrix[i, j] = np.mean(errors)

    # Find training cell
    highlight = None
    if training_radius in action_radii and training_mag in action_magnitudes:
        highlight = (action_radii.index(training_radius),
                     action_magnitudes.index(training_mag))

    plot_grid_heatmap(
        matrix,
        row_labels=action_radii,
        col_labels=action_magnitudes,
        row_title='Action Radius',
        col_title='Action Magnitude',
        title='Action Generalization: Mean |M_t - τ|',
        cbar_label='Mean |M_t - τ|',
        path=os.path.join(output_dir, 'grid_action_generalization.png'),
        highlight_cell=highlight,
        cmap='inferno',
    )

    # Soliton percentage grid (if data exists)
    has_soliton = 'soliton_pct' in next(iter(data.values()))
    if has_soliton:
        sol_matrix = np.full((n_rows, n_cols), np.nan)
        for i, radius in enumerate(action_radii):
            for j, mag in enumerate(action_magnitudes):
                pcts = []
                for rt in reward_targets:
                    for ac in action_costs:
                        key = (radius, mag, rt, ac)
                        if key in data:
                            pcts.append(float(data[key]['soliton_pct']))
                if pcts:
                    sol_matrix[i, j] = np.mean(pcts)

        plot_grid_heatmap(
            sol_matrix,
            row_labels=action_radii,
            col_labels=action_magnitudes,
            row_title='Action Radius',
            col_title='Action Magnitude',
            title='Action Generalization: Soliton %',
            cbar_label='Soliton %',
            path=os.path.join(output_dir, 'grid_soliton_pct.png'),
            highlight_cell=highlight,
            cmap='inferno',
            vmin=0, vmax=100,
            log_scale=False,
        )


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
    default_output = str(default_run_dir / 'eval_action_generalization')

    parser = argparse.ArgumentParser(description='Eval 4: Action configuration generalization')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--action_radii', nargs='+', type=int, default=[2, 3, 4, 5, 6, 7, 8, 9, 10])
    parser.add_argument('--action_magnitudes', nargs='+', type=float,
                        default=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
    parser.add_argument('--reward_targets', nargs='+', type=float, default=[150])
    parser.add_argument('--action_costs', nargs='+', type=float, default=[0.1])
    parser.add_argument('--n_trials', type=int, default=16,
                        help='Trials per update rule (default: 16)')
    parser.add_argument('--chunk_size', type=int, default=None)
    parser.add_argument('--check_solitons', action='store_true',
                        help='Run post-episode Lenia simulation and detect solitons')
    parser.add_argument('--save_soliton_videos', action='store_true',
                        help='Save GIF videos of post-episode dynamics for detected solitons')
    parser.add_argument('--render_scale', type=int, default=4,
                        help='NN upscale factor for soliton GIF frames')
    parser.add_argument('--video_n_frames', type=int, default=200,
                        help='Number of post-episode frames to save in soliton videos (default: 200)')
    parser.add_argument('--n_post_steps', type=int, default=1000,
                        help='Lenia steps after episode for soliton check (default: 1000)')
    parser.add_argument('--max_mass', type=float, default=400.0,
                        help='Max mass threshold for soliton (default: 400)')
    parser.add_argument('--max_mass_frac', type=float, default=None,
                        help='If set, max_mass = frac * H * W from cfg.lenia.board_size '
                             '(overrides --max_mass).')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_eval(args)


if __name__ == '__main__':
    main()
