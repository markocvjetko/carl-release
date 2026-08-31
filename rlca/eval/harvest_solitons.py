#!/usr/bin/env python3
"""
Harvest moving solitons from the trained mass-control DQN agent.

Runs the agent across all training update rules at a given kernel radius R,
detects solitons via post-episode simulation, filters for moving patterns,
centers them, and saves:

1. Per-soliton ``.npz`` files (compatible with ``SolitonParamSampler``)
2. A ``params.json`` index (compatible with ``LeniaParamsSampler`` format)
3. GIF videos of the post-episode soliton dynamics

Output .npz format (per soliton):
    state   : (H, W) float32 — centered soliton grid
    mu      : float
    sigma   : float
    beta    : 1D float array
    k_size  : int  (kernel diameter = 2 * R)

Output params.json format:
    [ {"params": {"mu": ..., "sigma": ..., "beta": [...], "k_size": ...,
                  "func_k": "quad4"},
       "speed": ..., "mass": ..., "npz_file": "...", "rule_idx": ...}, ... ]

Usage:
    python harvest_solitons.py
    python harvest_solitons.py --R 18 --scale_actions --scale_targets
    python harvest_solitons.py --R 18 --min_speed 0.1 --no_deduplicate
"""

import json
import os
import sys
import argparse

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf


from rlca.automata import Lenia, BatchedLeniaParams
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import (
    load_all_params, make_automaton, build_eval_env,
    load_q_network, policy_dqn, slice_params, repeat_params,
)
from rlca.eval.lib.runner import run_episode_preconfigured
from rlca.eval.lib.io_utils import save_eval_config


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


def center_grid(grid, com_y, com_x):
    """Roll a 2D grid so that (com_y, com_x) moves to the center."""
    H, W = grid.shape
    shift_y = int(round(H / 2 - com_y))
    shift_x = int(round(W / 2 - com_x))
    return np.roll(np.roll(grid, shift_y, axis=0), shift_x, axis=1)


def compute_com(grid):
    """Compute center of mass of a 2D grid."""
    H, W = grid.shape
    total = grid.sum()
    if total < 1e-10:
        return H / 2, W / 2
    ys = np.arange(H)
    xs = np.arange(W)
    com_y = (grid.sum(axis=1) * ys).sum() / total
    com_x = (grid.sum(axis=0) * xs).sum() / total
    return float(com_y), float(com_x)


def save_grids_as_gif(grids, batch_idx, gif_path):
    """Save grid frames for a single batch element as a GIF.

    Args:
        grids: list of (B, H, W) numpy arrays.
        batch_idx: which batch element to extract.
        gif_path: output path.
    """
    pil_frames = []
    for grid_batch in grids:
        arr = np.clip(grid_batch[batch_idx], 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
        img = img.resize((256, 256), Image.NEAREST)
        pil_frames.append(img)

    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=50, loop=0,
    )


def run_harvest(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    os.makedirs(args.output_dir, exist_ok=True)
    video_dir = os.path.join(args.output_dir, 'videos')
    os.makedirs(video_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    # Load params with training R (needed for model loading)
    train_params, params_list = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    n_params = len(params_list)
    q_network, _ = load_q_network(cfg, args.checkpoint, train_params, device, dtype)

    R = args.R
    training_R = cfg.lenia.param_R_override or 10.0
    training_action_radius = cfg.env.action_radius
    training_board_size = list(cfg.lenia.board_size)
    r_ratio = R / training_R

    # Scaling
    if args.scale_actions:
        scaled_action_radius = max(1, round(r_ratio * training_action_radius))
    else:
        scaled_action_radius = None

    if args.scale_targets:
        scale_factor = r_ratio ** 2
        reward_targets = [rt * scale_factor for rt in args.reward_targets]
        scaled_max_mass = args.max_mass * scale_factor
        scaled_board_size = [max(8, round(s * r_ratio)) for s in training_board_size]
    else:
        reward_targets = list(args.reward_targets)
        scaled_max_mass = args.max_mass
        scaled_board_size = training_board_size

    print(f"R = {R} (training: {training_R})")
    print(f"Board size: {scaled_board_size}")
    print(f"Reward targets: {[round(rt, 1) for rt in reward_targets]}")
    print(f"Action costs: {args.action_costs}")
    if args.scale_actions:
        print(f"Scaled action_radius: {scaled_action_radius}")
    print(f"Min speed filter: {args.min_speed} px/step")
    print(f"Min straightness: {args.min_straightness}")
    print(f"Convergence steps (skipped): {args.convergence_steps}")
    print(f"Deduplication: {'OFF' if args.no_deduplicate else 'ON (one per rule)'}")
    print(f"Video recording: {'ON' if args.save_videos else 'OFF'}")

    # Load params at target R
    R_params, _ = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=R,
        dt=cfg.lenia.dt,
        device=device,
    )

    n_trials = args.n_trials
    chunk_size = args.chunk_size or n_params
    saved_rules = set()
    total_saved = 0
    H_s, W_s = scaled_board_size

    # Accumulate entries for the JSON index
    json_entries = []

    # Number of post-episode frames to save for videos
    video_n_frames = 200

    for chunk_start in range(0, n_params, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_params)
        n_chunk = chunk_end - chunk_start
        chunk_params = slice_params(R_params, chunk_start, chunk_end)
        batch_params = repeat_params(chunk_params, n_trials)
        B = n_chunk * n_trials

        automaton = make_automaton(scaled_board_size, batch_params, device)
        env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype)

        for rt in reward_targets:
            for ac in args.action_costs:
                print(f"  R={R} RT={rt:.1f} AC={ac} chunk [{chunk_start}:{chunk_end}] ...",
                      end='', flush=True)

                swap_cb = (lambda env, r=scaled_action_radius: swap_action_radius(env, r)
                           if scaled_action_radius is not None else None)

                result = run_episode_preconfigured(
                    env, policy_dqn, q_network, cfg,
                    frame_stack=cfg.env.frame_stack,
                    action_cost=ac, reward_target=rt,
                    soliton_check=True,
                    n_post_steps=args.n_post_steps,
                    max_mass=scaled_max_mass,
                    track_com=True,
                    post_reset_callback=swap_cb,
                    save_last_n_grids=video_n_frames if args.save_videos else 0,
                )

                if result.is_soliton is None or result.post_com is None:
                    print(" (no soliton check)")
                    continue

                # Process each rule in the chunk
                n_saved_this_batch = 0
                for i in range(n_chunk):
                    rule_idx = chunk_start + i
                    if not args.no_deduplicate and rule_idx in saved_rules:
                        continue

                    start = i * n_trials
                    end = start + n_trials

                    for trial in range(n_trials):
                        b = start + trial
                        if not result.is_soliton[b]:
                            continue

                        # Measure velocity only AFTER warmup steps, once the
                        # initial pattern has converged.  We skip the first
                        # ``convergence_steps`` of the post-episode simulation
                        # and measure over the remaining window.
                        convergence_steps = args.convergence_steps
                        measure_start = max(
                            convergence_steps,
                            args.n_post_steps - args.stability_window,
                        )
                        com_traj = result.post_com[measure_start:, b, :]  # (W, 2)
                        if com_traj.shape[0] < 10:
                            continue

                        dy = np.diff(com_traj[:, 0])
                        dx = np.diff(com_traj[:, 1])
                        # Handle periodic wrapping
                        dy = dy - H_s * np.round(dy / H_s)
                        dx = dx - W_s * np.round(dx / W_s)

                        # Mean speed (total path length / steps)
                        step_speeds = np.sqrt(dy**2 + dx**2)
                        speed = float(step_speeds.mean())

                        if speed < args.min_speed:
                            continue

                        # Straightness: ratio of net displacement to total
                        # path length.  A perfectly straight trajectory has
                        # straightness == 1; circular motion → ~0.
                        net_disp = np.sqrt(dy.sum()**2 + dx.sum()**2)
                        total_path = float(step_speeds.sum())
                        straightness = float(net_disp / max(total_path, 1e-8))

                        if straightness < args.min_straightness:
                            continue

                        # Get the final state grid and center it
                        grid = result.post_final_state[b]  # (H, W)
                        com_y, com_x = compute_com(grid)
                        centered = center_grid(grid, com_y, com_x)

                        # Get params for this rule
                        p = params_list[rule_idx]
                        k_size = int(2 * R)
                        mass = float(grid.sum())

                        # Build filename stem (shared between .npz and .gif)
                        if args.no_deduplicate:
                            stem = (f"rule{rule_idx}_mu{p['mu']:.4f}_s{p['sigma']:.4f}"
                                    f"_R{int(R)}_rt{rt:.0f}_ac{ac:.2f}_t{trial}")
                        else:
                            stem = f"rule{rule_idx}_mu{p['mu']:.4f}_s{p['sigma']:.4f}_R{int(R)}"

                        # Save .npz
                        npz_path = os.path.join(args.output_dir, f"{stem}.npz")
                        np.savez(
                            npz_path,
                            state=centered.astype(np.float32),
                            mu=p['mu'],
                            sigma=p['sigma'],
                            beta=np.array(p['beta'], dtype=np.float32),
                            k_size=k_size,
                        )

                        # Save video GIF
                        if args.save_videos and result.post_grids:
                            gif_path = os.path.join(video_dir, f"{stem}.gif")
                            save_grids_as_gif(result.post_grids, b, gif_path)

                        # Add to JSON index
                        beta_list = [float(x) for x in p['beta']]
                        json_entries.append({
                            "params": {
                                "mu": p['mu'],
                                "sigma": p['sigma'],
                                "beta": beta_list,
                                "k_size": k_size,
                                "func_k": p.get('func_k', 'quad4'),
                            },
                            "speed": round(speed, 6),
                            "straightness": round(straightness, 4),
                            "mass": round(mass, 4),
                            "npz_file": f"{stem}.npz",
                            "rule_idx": rule_idx,
                        })

                        n_saved_this_batch += 1
                        total_saved += 1
                        saved_rules.add(rule_idx)

                        if not args.no_deduplicate:
                            break  # one per rule

                print(f" saved={n_saved_this_batch}")

        del automaton, env
        torch.cuda.empty_cache()

    # Write JSON index
    json_path = os.path.join(args.output_dir, 'params.json')
    with open(json_path, 'w') as f:
        json.dump(json_entries, f, indent=2)

    print(f"\nDone. Saved {total_saved} solitons from {len(saved_rules)} unique rules.")
    print(f"  .npz files: {args.output_dir}/")
    print(f"  params.json: {json_path}")
    if args.save_videos:
        print(f"  Videos: {video_dir}/")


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
    default_output = str(default_run_dir / 'harvested_solitons')

    parser = argparse.ArgumentParser(description='Harvest moving solitons from trained mass agent')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--R', type=float, default=18.0,
                        help='Kernel radius to evaluate at (default: 18)')
    parser.add_argument('--scale_actions', action='store_true',
                        help='Scale action_radius proportionally to R')
    parser.add_argument('--scale_targets', action='store_true',
                        help='Scale reward_targets by (R/training_R)^2')
    parser.add_argument('--reward_targets', nargs='+', type=float,
                        default=[50, 100, 150, 200])
    parser.add_argument('--action_costs', nargs='+', type=float,
                        default=[0.0, 0.1, 0.2])
    parser.add_argument('--n_trials', type=int, default=3,
                        help='Trials per update rule per (RT, AC) combo')
    parser.add_argument('--n_post_steps', type=int, default=1000,
                        help='Post-episode Lenia simulation steps')
    parser.add_argument('--stability_window', type=int, default=500,
                        help='Trailing post-episode window (in steps) over '
                             'which COM velocity is measured. Does not affect '
                             'soliton detection (which is a final-mass range '
                             'test). Default: 500')
    parser.add_argument('--max_mass', type=float, default=400.0,
                        help='Upper mass bound for soliton detection')
    parser.add_argument('--min_speed', type=float, default=0.15,
                        help='Minimum mean velocity (px/step) to qualify as moving soliton')
    parser.add_argument('--min_straightness', type=float, default=0.0,
                        help='Minimum straightness ratio (net displacement / path length). '
                             '1.0 = perfectly straight, 0.0 = circular (default: 0.8)')
    parser.add_argument('--convergence_steps', type=int, default=200,
                        help='Post-episode steps to skip before measuring velocity, '
                             'allowing the pattern to converge (default: 200)')
    parser.add_argument('--chunk_size', type=int, default=None)
    parser.add_argument('--no_deduplicate', action='store_true',
                        help='Save all solitons (not just one per rule)')
    parser.add_argument('--save_videos', action='store_true',
                        help='Save GIF videos of post-episode soliton dynamics')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_harvest(args)


if __name__ == '__main__':
    main()
