#!/usr/bin/env python3
"""
Open-loop Voronoi baseline for Novel Update Rules eval.

Instead of an RL policy, initializes grids with random Voronoi patterns
of controlled total mass, then runs free-running Lenia to check for solitons.
Produces the same (mu, sigma) heatmaps as eval_novel_rules.py for comparison.

Usage:
    python eval_novel_rules_voronoi_baseline.py
    python eval_novel_rules_voronoi_baseline.py --n_trials 64
    python eval_novel_rules_voronoi_baseline.py --n_seeds_min 2 --n_seeds_max 10
    python eval_novel_rules_voronoi_baseline.py --target_mass 200 350 500
"""

import os
import argparse
from itertools import product

import numpy as np
import torch
from rlca.automata import BatchedLeniaParams
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import make_automaton, slice_params, repeat_params
from rlca.eval.lib.runner import run_post_episode
from rlca.eval.lib.io_utils import load_completed_keys, CSVWriter, save_eval_config
from rlca.eval.lib.plotting import plot_grid_heatmap
from rlca.eval.eval_novel_rules import (
    build_sweep_params, apply_board_size_override, generate_plots,
)

from omegaconf import OmegaConf
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# Voronoi grid initialization
# ---------------------------------------------------------------------------

def generate_voronoi_grid(H, W, n_seeds, rng):
    """Generate a Voronoi partition on an (H, W) grid.

    Returns:
        labels: (H, W) int array with region index per pixel.
        n_regions: number of regions (== n_seeds).
    """
    seeds = rng.random((n_seeds, 2)) * np.array([H, W])
    yy, xx = np.mgrid[:H, :W]
    coords = np.stack([yy, xx], axis=-1).reshape(-1, 2)  # (H*W, 2)
    dists = np.linalg.norm(
        coords[:, None, :] - seeds[None, :, :], axis=-1
    )  # (H*W, n_seeds)
    labels = dists.argmin(axis=1).reshape(H, W)
    return labels, n_seeds


def voronoi_init_batch(B, H, W, target_mass, rng,
                       n_seeds_min=3, n_seeds_max=12,
                       center_frac=0.5):
    """Create a batch of Voronoi-initialized grids with controlled total mass.

    Each grid:
      1. Random number of Voronoi seeds in [n_seeds_min, n_seeds_max].
      2. Seeds placed within the central `center_frac` of the board.
      3. Each region assigned a random intensity in [0.1, 1.0].
      4. Pattern masked to the central region, then rescaled so
         total mass == target_mass (clamped to [0, 1]).

    Args:
        B: batch size.
        H, W: grid dimensions.
        target_mass: desired total mass per grid.
        rng: numpy Generator.
        n_seeds_min, n_seeds_max: range for number of Voronoi seeds.
        center_frac: fraction of board used for seed placement and masking.

    Returns:
        (B, 1, H, W) numpy float32 array.
    """
    grids = np.zeros((B, 1, H, W), dtype=np.float32)

    margin_h = int(H * (1 - center_frac) / 2)
    margin_w = int(W * (1 - center_frac) / 2)

    for b in range(B):
        n_seeds = rng.integers(n_seeds_min, n_seeds_max + 1)
        # Place seeds in the central region
        seeds_y = rng.uniform(margin_h, H - margin_h, size=n_seeds)
        seeds_x = rng.uniform(margin_w, W - margin_w, size=n_seeds)
        seeds = np.stack([seeds_y, seeds_x], axis=-1)

        # Voronoi assignment
        yy, xx = np.mgrid[:H, :W]
        coords = np.stack([yy, xx], axis=-1).reshape(-1, 2)
        dists = np.linalg.norm(
            coords[:, None, :] - seeds[None, :, :], axis=-1
        )
        labels = dists.argmin(axis=1).reshape(H, W)

        # Assign random intensity per region
        intensities = rng.uniform(0.1, 1.0, size=n_seeds).astype(np.float32)
        grid = intensities[labels]

        # Mask to central region
        mask = np.zeros((H, W), dtype=np.float32)
        mask[margin_h:H - margin_h, margin_w:W - margin_w] = 1.0
        grid *= mask

        # Rescale to target mass
        current_mass = grid.sum()
        if current_mass > 0:
            grid *= target_mass / current_mass

        grid = np.clip(grid, 0.0, 1.0)
        grids[b, 0] = grid

    return grids


# ---------------------------------------------------------------------------
# Lightweight env-like wrapper for run_post_episode compatibility
# ---------------------------------------------------------------------------

class FakeEnv:
    """Minimal object that satisfies run_post_episode(env, ...) interface."""
    def __init__(self, automaton, state):
        self.automaton = automaton
        self.state = state


# ---------------------------------------------------------------------------
# Main eval
# ---------------------------------------------------------------------------

def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    apply_board_size_override(cfg, args.grid_size)
    if args.grid_size is not None:
        print(f"Board size (override): {list(cfg.lenia.board_size)}")

    if args.max_mass_frac is not None:
        H, W = cfg.lenia.board_size
        args.max_mass = args.max_mass_frac * H * W
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {args.max_mass}")

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    H, W = cfg.lenia.board_size

    mu_values = np.arange(args.mu_min, args.mu_max + args.mu_step / 2, args.mu_step)
    sigma_values = np.arange(args.sigma_min, args.sigma_max + args.sigma_step / 2, args.sigma_step)

    all_params, pairs = build_sweep_params(
        mu_values, sigma_values, args.beta, args.R, cfg.lenia.dt, device
    )
    n_rules = len(pairs)
    n_trials = args.n_trials
    target_masses = args.target_mass

    print(f"Voronoi baseline sweep:")
    print(f"  {len(mu_values)} mu x {len(sigma_values)} sigma = {n_rules} rules")
    print(f"  mu: {mu_values}")
    print(f"  sigma: [{sigma_values[0]:.2f} ... {sigma_values[-1]:.2f}] ({len(sigma_values)} values)")
    print(f"  beta: {args.beta}, R: {args.R}")
    print(f"  target_masses: {target_masses}")
    print(f"  n_trials: {n_trials}")
    print(f"  n_seeds: [{args.n_seeds_min}, {args.n_seeds_max}]")
    print(f"  center_frac: {args.center_frac}")
    print(f"  Soliton: n_post_steps={args.n_post_steps}, max_mass={args.max_mass}")

    csv_path = os.path.join(args.output_dir, 'results.csv')
    completed = load_completed_keys(csv_path, ['mu', 'sigma', 'target_mass'])
    csv_header = ['mu', 'sigma', 'target_mass',
                  'soliton_pct', 'mean_final_mass', 'std_final_mass',
                  'n_trials']

    chunk_size = args.chunk_size or n_rules
    rng = np.random.default_rng(args.seed)

    with CSVWriter(csv_path, csv_header) as csv_out:
        for tm in target_masses:
            print(f"\n{'='*60}")
            print(f"Target mass = {tm:.1f}")
            print(f"{'='*60}")

            for chunk_start in range(0, n_rules, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n_rules)
                n_chunk = chunk_end - chunk_start
                B = n_chunk * n_trials

                chunk_params = slice_params(all_params, chunk_start, chunk_end)
                batch_params = repeat_params(chunk_params, n_trials)

                automaton = make_automaton(cfg.lenia.board_size, batch_params, device)

                # Generate Voronoi initial states
                init_grids = voronoi_init_batch(
                    B, H, W, target_mass=tm, rng=rng,
                    n_seeds_min=args.n_seeds_min,
                    n_seeds_max=args.n_seeds_max,
                    center_frac=args.center_frac,
                )
                state = torch.tensor(init_grids, device=device, dtype=dtype)

                fake_env = FakeEnv(automaton, state)

                print(f"\nChunk [{chunk_start}:{chunk_end}] (B={B})")

                post_mass, is_soliton, _, _, _ = run_post_episode(
                    fake_env, args.n_post_steps, args.max_mass,
                )

                for i in range(n_chunk):
                    rule_idx = chunk_start + i
                    mu, sigma = pairs[rule_idx]
                    key = (f'{mu:.6g}', f'{sigma:.6g}', f'{tm:.6g}')
                    if key in completed:
                        continue

                    start = i * n_trials
                    end = start + n_trials

                    soliton_pct = is_soliton[start:end].mean() * 100
                    final_mass = post_mass[-1, start:end]

                    row = [
                        f'{mu:.6g}', f'{sigma:.6g}', f'{tm:.6g}',
                        f'{soliton_pct:.2f}',
                        f'{final_mass.mean():.4f}', f'{final_mass.std():.4f}',
                        n_trials,
                    ]
                    csv_out.writerow(row)
                    print(f"  mu={mu:.3f} sigma={sigma:.2f}: "
                          f"soliton={soliton_pct:.1f}%  final_mass={final_mass.mean():.1f}")

                del automaton, fake_env, state
                torch.cuda.empty_cache()

    print(f"\nResults: {csv_path}")
    beta_str = ','.join(f'{b:.1f}' for b in args.beta)
    generate_baseline_plots(csv_path, args.output_dir, beta_str=beta_str, R=args.R)


def generate_baseline_plots(csv_path, output_dir, beta_str='', R=10.0):
    """Generate per-target_mass and aggregated heatmaps from CSV."""
    import csv as csv_mod

    rows = []
    with open(csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return

    mu_vals = sorted(set(float(r['mu']) for r in rows))
    sigma_vals = sorted(set(float(r['sigma']) for r in rows))
    tm_vals = sorted(set(float(r['target_mass']) for r in rows))

    data = {}
    for r in rows:
        key = (float(r['mu']), float(r['sigma']), float(r['target_mass']))
        data[key] = r

    for tm in tm_vals:
        suffix = f'_tm{tm:.0f}'
        sol_matrix = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        for i, mu in enumerate(mu_vals):
            for j, sigma in enumerate(sigma_vals):
                key = (mu, sigma, tm)
                if key in data:
                    sol_matrix[i, j] = float(data[key]['soliton_pct'])

        plot_grid_heatmap(
            sol_matrix,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Voronoi Baseline — Soliton Rate (β=[{beta_str}], R={R:.0f}, M={tm:.0f})',
            cbar_label='Soliton %',
            path=os.path.join(output_dir, f'heatmap_soliton_rate{suffix}.png'),
            cmap='inferno',
            vmin=0, vmax=100,
            log_scale=False,
        )

    if len(tm_vals) > 1:
        mean_sol = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        for i, mu in enumerate(mu_vals):
            for j, sigma in enumerate(sigma_vals):
                vals = []
                for tm in tm_vals:
                    key = (mu, sigma, tm)
                    if key in data:
                        vals.append(float(data[key]['soliton_pct']))
                if vals:
                    mean_sol[i, j] = float(np.mean(vals))

        plot_grid_heatmap(
            mean_sol,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Voronoi Baseline — Mean Soliton Rate (β=[{beta_str}], R={R:.0f})',
            cbar_label='Mean Soliton %',
            path=os.path.join(output_dir, 'heatmap_soliton_rate_mean.png'),
            cmap='inferno',
            vmin=0, vmax=100,
            log_scale=False,
        )


def main():
    default_run_dir = EXPERIMENTS_DIR / 'mass-best-run' / 'runs' / 'dqn_lenia_mass__mass_best_run__fresh-parody'
    default_config = str(default_run_dir / 'config.yaml')
    default_output = str(default_run_dir / 'eval_novel_rules_voronoi_baseline')

    parser = argparse.ArgumentParser(
        description='Open-loop Voronoi baseline for novel update rules eval'
    )
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=None,
                        help='Ignored (accepted for manifest dispatcher compatibility)')
    parser.add_argument('--output_dir', default=default_output)
    # Mu sweep (defaults match manifest: [0.20, 0.40] step 0.01 → 21 values)
    parser.add_argument('--mu_min', type=float, default=0.2)
    parser.add_argument('--mu_max', type=float, default=0.4)
    parser.add_argument('--mu_step', type=float, default=0.01)
    # Sigma sweep (defaults match manifest: [0.02, 0.06] step 0.002 → 21 values)
    parser.add_argument('--sigma_min', type=float, default=0.02)
    parser.add_argument('--sigma_max', type=float, default=0.06)
    parser.add_argument('--sigma_step', type=float, default=0.002)
    # Fixed rule params (defaults match manifest k5 variant)
    parser.add_argument('--beta', nargs='+', type=float, default=[0.8, 0.2, 0.5, 0.2])
    parser.add_argument('--R', type=float, default=14.0)
    # Voronoi params (target masses match manifest reward_targets)
    parser.add_argument('--target_mass', nargs='+', type=float,
                        default=[100, 200, 300, 400, 500],
                        help='Target total mass for Voronoi initialization')
    parser.add_argument('--n_seeds_min', type=int, default=3,
                        help='Min number of Voronoi seeds per grid')
    parser.add_argument('--n_seeds_max', type=int, default=12,
                        help='Max number of Voronoi seeds per grid')
    parser.add_argument('--center_frac', type=float, default=0.5,
                        help='Fraction of board for seed placement and masking')
    parser.add_argument('--grid_size', type=int, nargs='+', default=[90], metavar='N',
                        help='Override Lenia board: one N for N×N, or HEIGHT WIDTH.')
    parser.add_argument('--n_trials', type=int, default=16,
                        help='Trials per (mu, sigma, target_mass) combination')
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='Max rules per GPU batch (default: all)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for Voronoi generation')
    # Soliton params
    parser.add_argument('--n_post_steps', type=int, default=5000)
    parser.add_argument('--max_mass', type=float, default=1000.0)
    parser.add_argument('--max_mass_frac', type=float, default=None,
                        help='If set, max_mass = frac * H * W (overrides --max_mass).')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.grid_size is not None and len(args.grid_size) not in (1, 2):
        parser.error('--grid_size: pass 1 integer (square) or 2 integers (height width)')

    run_eval(args)


if __name__ == '__main__':
    main()
