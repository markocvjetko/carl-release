#!/usr/bin/env python3
"""
Soliton filter visualisation: run the agent across a grid of (RT, AC) pairs,
apply the soliton filter, and save episode + post-episode videos into
two folders (soliton / non_soliton) for qualitative inspection.

Usage:
    python eval_soliton_videos.py
    python eval_soliton_videos.py --rt 100 150 175 200 --ac 0.0 0.05 0.10
    python eval_soliton_videos.py --chunk_size 16   # limit GPU memory
"""

import os
import sys
import argparse

import numpy as np
import torch
from PIL import Image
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
from rlca.eval.lib.io_utils import save_eval_config


def save_grids_as_gif(grids, batch_idx, gif_path, duration=50):
    """Save grid frames for a single batch element as a GIF."""
    pil_frames = []
    for grid_batch in grids:
        arr = np.clip(grid_batch[batch_idx], 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
        img = img.resize((256, 256), Image.NEAREST)
        pil_frames.append(img)

    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=duration, loop=0,
    )


def save_combined_gif(episode_grids, post_grids, batch_idx, gif_path,
                      ep_duration=50, post_duration=20):
    """Save episode + post-episode grids as a single GIF with a separator frame."""
    pil_frames = []
    durations = []

    # Episode frames
    if episode_grids is not None:
        for grid_batch in episode_grids:
            arr = np.clip(grid_batch[batch_idx], 0, 1)
            img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
            img = img.resize((256, 256), Image.NEAREST)
            pil_frames.append(img)
            durations.append(ep_duration)

    # Separator: black frame held for 300ms
    sep = Image.new('L', (256, 256), 0)
    pil_frames.append(sep)
    durations.append(300)

    # Post-episode frames
    if post_grids is not None:
        for grid_batch in post_grids:
            arr = np.clip(grid_batch[batch_idx], 0, 1)
            img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
            img = img.resize((256, 256), Image.NEAREST)
            pil_frames.append(img)
            durations.append(post_duration)

    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=durations, loop=0,
    )


def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    # Apply CLI overrides to cfg
    if args.board_size is not None:
        cfg.lenia.board_size = [args.board_size, args.board_size]
    if args.R_override is not None:
        cfg.lenia.param_R_override = args.R_override
    if args.action_radius is not None:
        cfg.env.action_radius = args.action_radius

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    soliton_dir = os.path.join(args.output_dir, 'soliton')
    non_soliton_dir = os.path.join(args.output_dir, 'non_soliton')
    os.makedirs(soliton_dir, exist_ok=True)
    os.makedirs(non_soliton_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")
    print(f"Board size: {list(cfg.lenia.board_size)} | "
          f"R_override: {cfg.lenia.param_R_override} | "
          f"Action radius: {cfg.env.action_radius}")

    all_params, params_list = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    n_params = len(params_list)
    n_trials = args.n_trials

    reward_targets = args.rt
    action_costs = args.ac
    total_pairs = len(reward_targets) * len(action_costs)

    print(f"n_params={n_params}, n_trials={n_trials}")
    print(f"RT values: {reward_targets}")
    print(f"AC values: {action_costs}")
    print(f"Total (RT, AC) pairs: {total_pairs}")
    print(f"Soliton check: n_post_steps={args.n_post_steps}, "
          f"max_mass={args.max_mass}")

    q_network, _ = load_q_network(cfg, args.checkpoint, all_params, device, dtype)

    chunk_size = args.chunk_size or n_params
    n_soliton = 0
    n_non_soliton = 0

    for rt in reward_targets:
        for ac in action_costs:
            print(f"\n=== RT={rt:.1f}  AC={ac:.3f} ===")

            for chunk_start in range(0, n_params, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n_params)
                n_chunk = chunk_end - chunk_start

                chunk_params = slice_params(all_params, chunk_start, chunk_end)
                batch_params = repeat_params(chunk_params, n_trials)
                B = n_chunk * n_trials

                automaton = make_automaton(cfg.lenia.board_size, batch_params, device)
                env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype)
                print(f"  Chunk [{chunk_start}:{chunk_end}] (B={B})")

                result = run_episode_preconfigured(
                    env, policy_dqn, q_network, cfg,
                    frame_stack=cfg.env.frame_stack,
                    action_cost=ac,
                    reward_target=rt,
                    soliton_check=True,
                    n_post_steps=args.n_post_steps,
                    max_mass=args.max_mass,
                    save_last_n_grids=args.n_post_steps,  # save all post frames
                    record_episode_grids=True,
                )

                ep_metrics = compute_episode_metrics(result, rt)

                for i in range(B):
                    param_idx = chunk_start + i // n_trials
                    trial_idx = i % n_trials
                    p = params_list[param_idx]
                    mu = p['mu']
                    sigma = p['sigma']

                    is_sol = result.is_soliton[i]
                    out_dir = soliton_dir if is_sol else non_soliton_dir

                    mass_err = ep_metrics['time_avg_mass_error'][i]
                    fname = (f'rt{rt:.0f}_ac{ac:.2f}_p{param_idx:04d}_t{trial_idx}'
                             f'_mu{mu:.4f}_sig{sigma:.4f}_err{mass_err:.1f}.gif')
                    gif_path = os.path.join(out_dir, fname)

                    save_combined_gif(
                        result.episode_grids, result.post_grids, i, gif_path,
                        ep_duration=50, post_duration=20,
                    )

                    # Save final frame as PNG
                    png_path = gif_path.replace('.gif', '.png')
                    if result.post_grids is not None and len(result.post_grids) > 0:
                        final_grid = result.post_grids[-1][i]
                    else:
                        final_grid = result.episode_grids[-1][i]
                    arr = np.clip(final_grid, 0, 1)
                    img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
                    img = img.resize((256, 256), Image.NEAREST)
                    img.save(png_path)

                    if is_sol:
                        n_soliton += 1
                    else:
                        n_non_soliton += 1

                print(f"  Chunk done: {n_soliton} soliton, {n_non_soliton} non-soliton so far")
                del automaton, env
                torch.cuda.empty_cache()

    print(f"\nDone! {n_soliton} soliton videos in {soliton_dir}")
    print(f"      {n_non_soliton} non-soliton videos in {non_soliton_dir}")
    print(f"      Soliton rate: {n_soliton / max(n_soliton + n_non_soliton, 1) * 100:.1f}%")


def main():
    default_run_dir = (EXPERIMENTS_DIR / 'mass-best-run' / 'runs'
                       / 'dqn_lenia_mass__mass_best_run__fresh-parody')
    default_config = str(default_run_dir / 'config.yaml')
    default_ckpt = None
    models_dir = default_run_dir / 'models'
    if models_dir.is_dir():
        ckpts = sorted(models_dir.glob('model_step_*.pth'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        if ckpts:
            default_ckpt = str(ckpts[-1])
    default_output = str(default_run_dir / 'eval_soliton_videos')

    parser = argparse.ArgumentParser(
        description='Soliton filter visualisation: save episode videos split by filter result')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--rt', type=float, nargs='+', default=[100, 200, 450],
                        help='Reward target values (default: [100, 150, 175, 200, 250])')
    parser.add_argument('--ac', type=float, nargs='+', default=[0.0, 0.2],
                        help='Action cost values (default: [0.0, 0.05, 0.10])')
    parser.add_argument('--n_trials', type=int, default=1,
                        help='Trials per update rule (default: 1)')
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='Max params per GPU batch (default: all)')
    parser.add_argument('--n_post_steps', type=int, default=1000,
                        help='Lenia steps after episode for soliton check (default: 1000)')
    parser.add_argument('--max_mass', type=float, default=400.0,
                        help='Max mass threshold for soliton (default: 400)')
    parser.add_argument('--board_size', type=int, default=None,
                        help='Override grid size (square), e.g. 64')
    parser.add_argument('--R_override', type=int, default=None,
                        help='Override update rule radius for all params')
    parser.add_argument('--action_radius', type=int, default=None,
                        help='Override action radius')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_eval(args)


if __name__ == '__main__':
    main()
