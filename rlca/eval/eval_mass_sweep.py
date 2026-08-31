#!/usr/bin/env python3
"""
Eval 1: Mass Target x Action Cost performance sweep.

Sweeps reward_target and action_cost in a fine-grained grid, runs the DQN agent
on ALL training update rules for each (RT, AC) pair, and produces 2D heatmaps
of agent performance aggregated across update rules.

Primary metric: mean over params of [mean over timesteps of |M_t - tau|].

Usage:
    python eval_mass_sweep.py
    python eval_mass_sweep.py --rt_step 10 --ac_step 0.05   # coarse (dev)
    python eval_mass_sweep.py --chunk_size 32                # limit GPU memory
"""

import os
import sys
import argparse

import numpy as np
import torch
from omegaconf import OmegaConf

# Allow running from the eval/ directory

from rlca.automata import Lenia
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import (
    load_all_params, make_automaton, build_eval_env,
    load_q_network, policy_dqn, slice_params, repeat_params,
)
from rlca.eval.lib.runner import run_episode_preconfigured
from rlca.eval.lib.metrics import compute_episode_metrics, aggregate_metrics
from rlca.eval.lib.io_utils import load_completed_keys, CSVWriter, save_eval_config
from rlca.eval.lib.plotting import plot_heatmap
from rlca.eval.lib.gif_utils import frames_to_gif, overlay_action_markers


def run_sweep(args):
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
    n_trials = args.n_trials
    print(f"n_params={n_params}, n_trials={n_trials} "
          f"(B={n_params * n_trials} per chunk)")

    # --max_mass_frac overrides --max_mass with frac * H * W
    if args.max_mass_frac is not None:
        H, W = cfg.lenia.board_size
        args.max_mass = args.max_mass_frac * H * W
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {args.max_mass}")

    q_network, _ = load_q_network(cfg, args.checkpoint, all_params, device, dtype)

    reward_targets = np.arange(args.rt_min, args.rt_max + args.rt_step / 2, args.rt_step)
    action_costs = np.arange(args.ac_min, args.ac_max + args.ac_step / 2, args.ac_step)
    total_pairs = len(reward_targets) * len(action_costs)
    print(f"Sweep: {len(reward_targets)} RT x {len(action_costs)} AC = {total_pairs} pairs")

    # Resume support
    csv_path = os.path.join(args.output_dir, 'results.csv')
    completed = load_completed_keys(csv_path, ['rt', 'ac'])

    soliton = args.check_solitons
    save_soliton_videos = args.save_soliton_videos
    if save_soliton_videos and not soliton:
        print("--save_soliton_videos requires --check_solitons, enabling it.")
        soliton = True
    if soliton:
        print(f"Soliton check ON: n_post_steps={args.n_post_steps}, "
              f"max_mass={args.max_mass}")
        print(f"  Soliton characteristics ON: tracking post-episode COM for velocity "
              f"and using mean post-episode mass as a size proxy "
              f"(stats window = last {args.stability_window} post-steps).")
    if save_soliton_videos:
        video_n_frames = args.video_n_frames
        print(f"Soliton video recording ON: saving last {video_n_frames} post-episode frames")

    csv_header = ['rt', 'ac', 'mean_mass_error', 'std_mass_error',
                  'mean_return', 'std_return', 'mean_noop_frac',
                  'mean_action_rate', 'mean_action_efficiency',
                  'n_params', 'n_trials']
    if soliton:
        csv_header.extend([
            'soliton_pct',
            'soliton_mass_mean', 'soliton_mass_std',
            'soliton_speed_mean', 'soliton_speed_std',
            'n_solitons',
        ])

    chunk_size = args.chunk_size or n_params
    done_count = len(completed)

    # Process in chunks of params (each chunk is built once, then reused for all RT/AC)
    for chunk_start in range(0, n_params, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_params)
        n_chunk = chunk_end - chunk_start

        # Repeat each param n_trials times: [p0,p0,...,p1,p1,...]
        chunk_params = slice_params(all_params, chunk_start, chunk_end)
        batch_params = repeat_params(chunk_params, n_trials)
        B = n_chunk * n_trials

        automaton = make_automaton(cfg.lenia.board_size, batch_params, device)
        env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype)
        print(f"\nChunk [{chunk_start}:{chunk_end}] (B={B})")

        # Accumulate results per (RT, AC) across chunks
        # We store partial sums and combine after all chunks
        chunk_results = {}

        pair_count = 0
        for i, rt in enumerate(reward_targets):
            for j, ac in enumerate(action_costs):
                key_str = (f'{rt:.6g}', f'{ac:.6g}')
                if key_str in completed:
                    continue

                pair_count += 1
                pair_idx = i * len(action_costs) + j + 1
                print(f"  [{pair_idx}/{total_pairs}] RT={rt:.1f} AC={ac:.3f} ...",
                      end='', flush=True)

                result = run_episode_preconfigured(
                    env, policy_dqn, q_network, cfg,
                    frame_stack=cfg.env.frame_stack,
                    action_cost=ac, reward_target=rt,
                    soliton_check=soliton,
                    n_post_steps=args.n_post_steps,
                    max_mass=args.max_mass,
                    track_com=soliton,
                    save_last_n_grids=video_n_frames if save_soliton_videos else 0,
                    record_episode_grids=save_soliton_videos,
                )
                ep_metrics = compute_episode_metrics(result, rt)

                if (save_soliton_videos
                        and result.is_soliton is not None
                        and result.post_grids):
                    sol_mask = result.is_soliton.astype(bool)
                    vid_dir = os.path.join(
                        args.output_dir, 'soliton_videos',
                        f'rt_{rt:.1f}_ac_{ac:.3f}')
                    action_values = env.action_value.cpu().tolist()
                    # One GIF per rule: pick the first soliton trial for that rule.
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
                        # Post-rollout soliton video (no agent actions).
                        frames = [g[b] for g in result.post_grids]
                        frames_to_gif(
                            frames,
                            os.path.join(vid_dir, f'rule_{rule_idx:03d}_soliton.gif'),
                            duration=50,
                            render_scale=args.render_scale,
                        )

                if key_str not in chunk_results:
                    chunk_results[key_str] = {
                        'mass_errors': [], 'returns': [], 'noop_fracs': [],
                        'action_rates': [], 'action_efficiencies': [],
                        'solitons': [],
                        'soliton_mass_means': [], 'soliton_speeds': [],
                    }
                chunk_results[key_str]['mass_errors'].append(
                    ep_metrics['time_avg_mass_error'])
                chunk_results[key_str]['returns'].append(
                    ep_metrics['episode_return'])
                chunk_results[key_str]['noop_fracs'].append(
                    ep_metrics['noop_frac'])
                chunk_results[key_str]['action_rates'].append(
                    ep_metrics['action_rate'])
                chunk_results[key_str]['action_efficiencies'].append(
                    ep_metrics['action_efficiency'])
                if soliton:
                    chunk_results[key_str]['solitons'].append(
                        ep_metrics['is_soliton'])
                    # Collect per-soliton characteristics (post-episode rollout).
                    # - "size": mean post-episode mass over stability window
                    # - "speed": mean COM displacement per step over stability window
                    if (result.is_soliton is not None
                            and result.post_mass_trajectory is not None
                            and result.post_com is not None):
                        sol_mask = result.is_soliton.astype(bool)  # (B,)
                        sol_idxs = np.where(sol_mask)[0]
                        if len(sol_idxs):
                            window = min(args.stability_window, args.n_post_steps)
                            post_mass = result.post_mass_trajectory  # (T, B)
                            post_com = result.post_com              # (T, B, 2)
                            H, W = cfg.lenia.board_size
                            masses = post_mass[-window:, sol_idxs].mean(axis=0)  # (n_sol,)
                            # Velocity with periodic boundary handling
                            com_traj = post_com[-window:, sol_idxs, :]  # (window, n_sol, 2)
                            dy = np.diff(com_traj[:, :, 0], axis=0)  # (window-1, n_sol)
                            dx = np.diff(com_traj[:, :, 1], axis=0)
                            dy = dy - H * np.round(dy / H)
                            dx = dx - W * np.round(dx / W)
                            speeds = np.sqrt(dy**2 + dx**2).mean(axis=0)  # (n_sol,)
                            chunk_results[key_str]['soliton_mass_means'].append(masses.astype(np.float32))
                            chunk_results[key_str]['soliton_speeds'].append(speeds.astype(np.float32))

                err = ep_metrics['time_avg_mass_error'].mean()
                msg = f" err={err:.2f}"
                if soliton:
                    msg += f" sol={ep_metrics['soliton_pct']:.1f}%"
                print(msg)

        del automaton, env
        torch.cuda.empty_cache()

        def _write_results(results_dict, csv_out):
            count = 0
            for key_str, vals in results_dict.items():
                rt_s, ac_s = key_str
                me = np.concatenate(vals['mass_errors'])
                re = np.concatenate(vals['returns'])
                nf = np.concatenate(vals['noop_fracs'])
                ar = np.concatenate(vals['action_rates'])
                ae = np.concatenate(vals['action_efficiencies'])
                row = [
                    rt_s, ac_s,
                    f'{me.mean():.4f}', f'{me.std():.4f}',
                    f'{re.mean():.4f}', f'{re.std():.4f}',
                    f'{nf.mean():.4f}',
                    f'{ar.mean():.4f}', f'{ae.mean():.4f}',
                    n_params, n_trials,
                ]
                if soliton:
                    sol = np.concatenate(vals['solitons'])
                    sol_pct = sol.mean() * 100
                    # Soliton characteristics: may be empty if no solitons
                    if vals.get('soliton_mass_means') and vals.get('soliton_speeds'):
                        sm = np.concatenate(vals['soliton_mass_means']) if vals['soliton_mass_means'] else np.array([])
                        ss = np.concatenate(vals['soliton_speeds']) if vals['soliton_speeds'] else np.array([])
                    else:
                        sm = np.array([])
                        ss = np.array([])
                    n_sol = int(sm.shape[0]) if sm.size else 0
                    row.extend([
                        f'{sol_pct:.2f}',
                        f'{(float(sm.mean()) if n_sol else np.nan):.4f}',
                        f'{(float(sm.std()) if n_sol else np.nan):.4f}',
                        f'{(float(ss.mean()) if n_sol else np.nan):.4f}',
                        f'{(float(ss.std()) if n_sol else np.nan):.4f}',
                        n_sol,
                    ])
                csv_out.writerow(row)
                count += 1
            return count

        _ACCUM_KEYS = ('mass_errors', 'returns', 'noop_fracs',
                        'action_rates', 'action_efficiencies', 'solitons',
                        'soliton_mass_means', 'soliton_speeds')

        if chunk_size >= n_params:
            with CSVWriter(csv_path, csv_header) as csv_out:
                done_count += _write_results(chunk_results, csv_out)
            accumulated = chunk_results
        else:
            if chunk_start == 0:
                accumulated = chunk_results
            else:
                for key_str, vals in chunk_results.items():
                    if key_str in accumulated:
                        for k in _ACCUM_KEYS:
                            accumulated[key_str][k].extend(vals[k])
                    else:
                        accumulated[key_str] = vals

            if chunk_end >= n_params:
                with CSVWriter(csv_path, csv_header) as csv_out:
                    done_count += _write_results(accumulated, csv_out)

        print(f"  Chunk done: {len(chunk_results)} pairs computed")

    print(f"\nResults: {csv_path} ({done_count} pairs)")

    # Generate heatmaps
    generate_heatmaps(csv_path, args.output_dir, reward_targets, action_costs, cfg)


def generate_heatmaps(csv_path, output_dir, reward_targets, action_costs, cfg):
    """Read CSV and create heatmap plots.

    Axes are derived from the actual CSV data so that coarse and fine sweeps
    both produce correct plots without gaps.
    """
    import csv as csv_mod
    data = {}
    with open(csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            rt = float(row['rt'])
            ac = float(row['ac'])
            data[(rt, ac)] = row

    # Derive axes from data (handles coarse/fine sweeps correctly)
    rt_vals = sorted(set(rt for rt, _ in data.keys()))
    ac_vals = sorted(set(ac for _, ac in data.keys()))
    reward_targets = np.array(rt_vals)
    action_costs = np.array(ac_vals)

    rt_max_train = max(hi for _, hi in cfg.env.reward_target_range)
    ac_max_train = cfg.env.action_cost_range[1]

    # Check if soliton data exists
    has_soliton = 'soliton_pct' in next(iter(data.values()))
    has_soliton_mass = 'soliton_mass_mean' in next(iter(data.values()))
    has_soliton_speed = 'soliton_speed_mean' in next(iter(data.values()))

    # Check which optional columns exist
    sample_row = next(iter(data.values()))
    has_action_rate = 'mean_action_rate' in sample_row
    has_action_eff = 'mean_action_efficiency' in sample_row

    # (metric_key, title, colorbar_label, filename, cmap)
    plots = [
        ('mean_mass_error',
         'Mass Tracking Error Across Target Mass and Action Cost',
         'Mean |M_t - τ|', 'heatmap_mass_error.png', 'inferno'),
        ('mean_return',
         'Episode Return Across Target Mass and Action Cost',
         'Mean Episode Return', 'heatmap_return.png', 'inferno'),
    ]
    if has_action_rate:
        plots.append((
            'mean_action_rate',
            'Fraction of Non-Noop Actions Across Target Mass and Action Cost',
            'Action Rate', 'heatmap_action_rate.png', 'inferno',
        ))
    if has_action_eff:
        plots.append((
            'mean_action_efficiency',
            'Mean Mass Error per Non-Noop Action',
            'Error / Action', 'heatmap_action_efficiency.png', 'inferno',
        ))
    if has_soliton:
        plots.append((
            'soliton_pct',
            'Soliton Formation Rate Across Target Mass and Action Cost',
            'Soliton %', 'heatmap_soliton_pct.png', 'inferno',
        ))
    if has_soliton and has_soliton_mass:
        plots.append((
            'soliton_mass_mean',
            'Mean Soliton Mass (Size Proxy) Across Target Mass and Action Cost',
            'Mean Soliton Mass', 'heatmap_soliton_mass_mean.png', 'viridis',
        ))
    if has_soliton and has_soliton_speed:
        plots.append((
            'soliton_speed_mean',
            'Mean Soliton Speed Across Target Mass and Action Cost',
            'Mean Speed (cells/step)', 'heatmap_soliton_speed_mean.png', 'viridis',
        ))

    # Use log scale + annotations for mass error; linear for others
    use_log = {'mean_mass_error'}
    # Annotate when grid is small enough to be readable
    small_grid = len(reward_targets) <= 20 and len(action_costs) <= 20

    for metric, plot_title, cbar_label, fname, cmap in plots:
        matrix = np.full((len(action_costs), len(reward_targets)), np.nan)
        for i, ac in enumerate(action_costs):
            for j, rt in enumerate(reward_targets):
                key = (rt, ac)
                if key in data:
                    matrix[i, j] = float(data[key][metric])

        plot_heatmap(
            matrix,
            x_values=reward_targets,
            y_values=action_costs,
            xlabel='Target Mass (τ)',
            ylabel='Action Cost',
            title=plot_title,
            cbar_label=cbar_label,
            path=os.path.join(output_dir, fname),
            cmap=cmap,
            x_boundary=rt_max_train,
            y_boundary=ac_max_train,
            log_scale=(metric in use_log),
            annotate=small_grid,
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
    default_output = str(default_run_dir / 'eval_mass_sweep')

    parser = argparse.ArgumentParser(description='Eval 1: Mass Target x Action Cost sweep')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--rt_min', type=float, default=0)
    parser.add_argument('--rt_max', type=float, default=400)
    parser.add_argument('--rt_step', type=float, default=25)
    parser.add_argument('--ac_min', type=float, default=0.0)
    parser.add_argument('--ac_max', type=float, default=0.4)
    parser.add_argument('--ac_step', type=float, default=0.02)
    parser.add_argument('--n_trials', type=int, default=32,
                        help='Trials per update rule (different random seeds, default: 32)')
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='Max params per GPU batch before repeating (default: all)')
    parser.add_argument('--check_solitons', action='store_true',
                        help='Run post-episode Lenia simulation and detect solitons')
    parser.add_argument('--n_post_steps', type=int, default=5000,
                        help='Lenia steps after episode for soliton check (default: 1000)')
    parser.add_argument('--stability_window', type=int, default=1000,
                        help='Trailing post-episode window (in steps) used to '
                             'compute soliton size and speed statistics. Does '
                             'not affect soliton detection (which is a final-'
                             'mass range test). Default: 1000')
    parser.add_argument('--max_mass', type=float, default=614.4,
                        help='Max mass threshold for soliton (default: 614.4)')
    parser.add_argument('--max_mass_frac', type=float, default=None,
                        help='If set, max_mass = frac * H * W from cfg.lenia.board_size '
                             '(overrides --max_mass).')
    parser.add_argument('--save_soliton_videos', action='store_true',
                        help='Save GIF videos of post-episode dynamics for detected solitons')
    parser.add_argument('--render_scale', type=int, default=4,
                        help='NN upscale factor for soliton GIF frames')
    parser.add_argument('--video_n_frames', type=int, default=200,
                        help='Number of post-episode frames to save in soliton videos (default: 200)')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_sweep(args)


if __name__ == '__main__':
    main()
