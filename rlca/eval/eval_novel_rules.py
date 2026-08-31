#!/usr/bin/env python3
"""
Eval 3: Novel Update Rules — Systematic Lenia Parameter Sweep.

Sweeps mu and sigma with configurable beta and R.
For each (mu, sigma, reward_target, action_cost) combination, runs n_trials
episodes and reports soliton success rate.

Usage:
    python eval_novel_rules.py
    python eval_novel_rules.py --mu_min 0.01 --mu_max 0.05 --mu_step 0.01
    python eval_novel_rules.py --n_trials 32 --chunk_size 16
    python eval_novel_rules.py --grid_size 128
    python eval_novel_rules.py --grid_size 96 128
    python eval_novel_rules.py --reward_target 100 200 300 --action_cost 0.0 0.05 0.1
"""

import os
import sys
import argparse
from itertools import product

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf


from rlca.automata import BatchedLeniaParams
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
from rlca.eval.eval_unseen_radii import save_grids_as_gif


def apply_board_size_override(cfg, grid_size):
    """Set cfg.lenia.board_size from CLI: one int → square, two ints → (H, W)."""
    if grid_size is None:
        return
    gs = list(grid_size)
    if len(gs) == 1:
        cfg.lenia.board_size = [gs[0], gs[0]]
    elif len(gs) == 2:
        cfg.lenia.board_size = [gs[0], gs[1]]
    else:
        raise ValueError(
            '--grid_size: pass one integer (square board) or two integers (height width)'
        )


def build_sweep_params(mu_values, sigma_values, beta, R, dt, device):
    """Build BatchedLeniaParams for the full (mu, sigma) grid.

    Returns:
        (BatchedLeniaParams, list of (mu, sigma) tuples)
    """
    pairs = []
    for mu in mu_values:
        for sigma in sigma_values:
            pairs.append((mu, sigma))

    n = len(pairs)
    beta_tensor = torch.tensor(beta, dtype=torch.float32, device=device)

    params = BatchedLeniaParams(
        dt=torch.tensor([dt] * n, dtype=torch.float32, device=device),
        R=torch.tensor([R] * n, dtype=torch.float32, device=device),
        m=torch.tensor([p[0] for p in pairs], dtype=torch.float32, device=device),
        s=torch.tensor([p[1] for p in pairs], dtype=torch.float32, device=device),
        betas=[beta_tensor.clone() for _ in range(n)],
    )
    return params, pairs


def save_soliton_video(mu, sigma, beta, R, dt, cfg, q_network, device, dtype,
                       rt, ac, output_dir, n_post_steps,
                       max_mass, action_radius=None, video_batch=32):
    """Run a batch of trials, pick a confirmed soliton, and save as GIF.

    Uses the same soliton criterion as the CSV path:
    `0 < mass_final < max_mass` after `n_post_steps` free-running Lenia.
    """
    H, W = cfg.lenia.board_size
    B = video_batch

    params = BatchedLeniaParams(
        dt=torch.tensor([dt] * B, dtype=torch.float32, device=device),
        R=torch.tensor([R] * B, dtype=torch.float32, device=device),
        m=torch.tensor([mu] * B, dtype=torch.float32, device=device),
        s=torch.tensor([sigma] * B, dtype=torch.float32, device=device),
        betas=[torch.tensor(beta, dtype=torch.float32, device=device) for _ in range(B)],
    )
    automaton = make_automaton(cfg.lenia.board_size, params, device)
    env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype,
                         action_radius_override=action_radius)

    # Run episode (no frame recording)
    obs, _ = env.reset()
    env.action_cost.fill_(ac)
    env.reward_target.fill_(rt)
    obs['context'] = env._get_context()

    k = cfg.env.frame_stack
    frame_buf = obs['state'].repeat(1, k, 1, 1)

    done = False
    while not done:
        actions = policy_dqn(env, obs, frame_buf, q_network, cfg)
        obs, rewards, dones, _ = env.step(actions)
        frame_buf = torch.cat([frame_buf[:, 1:, :, :], obs['state']], dim=1)
        if dones.any():
            done = True

    # Post-episode: free-running Lenia, only record last 200 frames
    video_frames = 200
    state = env.state.clone()
    post_mass = np.empty((n_post_steps, B), dtype=np.float32)
    grids_all = []
    for t in range(n_post_steps):
        state = automaton.step(state)
        post_mass[t] = state.sum(dim=(1, 2, 3)).cpu().numpy()
        if t >= n_post_steps - video_frames:
            grids_all.append(state[:, 0].cpu().numpy())

    del automaton, env
    torch.cuda.empty_cache()

    # Find first soliton element: same check as the CSV path.
    soliton_idx = None
    for b in range(B):
        mass_final = float(post_mass[-1, b])
        if 0.0 < mass_final < max_mass:
            soliton_idx = b
            break

    if soliton_idx is None:
        print(f"  Video skipped (no soliton in {B} trials): "
              f"mu={mu:.4f} sigma={sigma:.4f}")
        return

    # Extract frames for the soliton element
    pil_frames = []
    for grid_batch in grids_all:
        arr = np.clip(grid_batch[soliton_idx], 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
        img = img.resize((256, 256), Image.NEAREST)
        pil_frames.append(img)

    video_dir = os.path.join(output_dir, 'videos', f'rt{rt:.2f}_ac{ac:.2f}')
    os.makedirs(video_dir, exist_ok=True)
    gif_path = os.path.join(video_dir, f'soliton_mu{mu:.4f}_sigma{sigma:.4f}.gif')

    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=50,
        loop=0,
    )
    print(f"  Video saved: {gif_path}")


def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    apply_board_size_override(cfg, args.grid_size)
    if args.grid_size is not None:
        print(f"Board size (override): {list(cfg.lenia.board_size)}")

    # --max_mass_frac overrides --max_mass with frac * H * W (uses post-override board)
    if args.max_mass_frac is not None:
        H, W = cfg.lenia.board_size
        args.max_mass = args.max_mass_frac * H * W
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {args.max_mass}")

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    # Load training params only for Q-network initialization
    train_params, _ = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    q_network, _ = load_q_network(cfg, args.checkpoint, train_params, device, dtype)

    mu_values = np.arange(args.mu_min, args.mu_max + args.mu_step / 2, args.mu_step)
    sigma_values = np.arange(args.sigma_min, args.sigma_max + args.sigma_step / 2, args.sigma_step)

    all_params, pairs = build_sweep_params(
        mu_values, sigma_values, args.beta, args.R, cfg.lenia.dt, device
    )
    n_rules = len(pairs)
    n_trials = args.n_trials
    rt_values = args.reward_target
    ac_values = args.action_cost
    rt_ac_pairs = list(product(rt_values, ac_values))

    print(f"Sweep: {len(mu_values)} mu x {len(sigma_values)} sigma = {n_rules} rules")
    print(f"  mu: {mu_values}")
    print(f"  sigma: [{sigma_values[0]:.2f} ... {sigma_values[-1]:.2f}] ({len(sigma_values)} values)")
    print(f"  beta: {args.beta}, R: {args.R}")
    print(f"  reward_targets: {rt_values}")
    print(f"  action_costs: {ac_values}")
    print(f"  (rt, ac) combinations: {len(rt_ac_pairs)}")
    print(f"  n_trials: {n_trials}")
    print(f"  Soliton: n_post_steps={args.n_post_steps}, max_mass={args.max_mass}")

    csv_path = os.path.join(args.output_dir, 'results.csv')
    completed = load_completed_keys(csv_path, ['mu', 'sigma', 'reward_target', 'action_cost'])
    csv_header = ['mu', 'sigma', 'reward_target', 'action_cost',
                  'soliton_pct', 'mean_mass_error', 'std_mass_error',
                  'mean_return', 'std_return', 'mean_action_rate',
                  'mean_final_mass', 'std_final_mass',
                  'mean_post_final_mass', 'std_post_final_mass',
                  'mean_final_mass_soliton', 'std_final_mass_soliton',
                  'mean_post_final_mass_soliton', 'std_post_final_mass_soliton',
                  'n_trials']

    chunk_size = args.chunk_size or n_rules

    with CSVWriter(csv_path, csv_header) as csv_out:
        for rt, ac in rt_ac_pairs:
            print(f"\n{'='*60}")
            print(f"RT={rt:.2f}  AC={ac:.2f}")
            print(f"{'='*60}")

            for chunk_start in range(0, n_rules, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n_rules)
                n_chunk = chunk_end - chunk_start
                B = n_chunk * n_trials

                chunk_params = slice_params(all_params, chunk_start, chunk_end)
                batch_params = repeat_params(chunk_params, n_trials)

                automaton = make_automaton(cfg.lenia.board_size, batch_params, device)
                env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype,
                                     action_radius_override=args.action_radius)
                print(f"\nChunk [{chunk_start}:{chunk_end}] (B={B})")

                result = run_episode_preconfigured(
                    env, policy_dqn, q_network, cfg,
                    frame_stack=cfg.env.frame_stack,
                    action_cost=ac, reward_target=rt,
                    soliton_check=True,
                    n_post_steps=args.n_post_steps,
                    max_mass=args.max_mass,
                )
                ep_metrics = compute_episode_metrics(result, rt)

                for i in range(n_chunk):
                    rule_idx = chunk_start + i
                    mu, sigma = pairs[rule_idx]
                    key = (f'{mu:.6g}', f'{sigma:.6g}', f'{rt:.6g}', f'{ac:.6g}')
                    if key in completed:
                        continue

                    start = i * n_trials
                    end = start + n_trials

                    soliton_pct = ep_metrics['is_soliton'][start:end].mean() * 100
                    mass_err = ep_metrics['time_avg_mass_error'][start:end]
                    returns = ep_metrics['episode_return'][start:end]
                    action_rate = ep_metrics['action_rate'][start:end]
                    final_mass = ep_metrics['final_mass'][start:end]

                    # Post-episode final mass (last step of soliton simulation)
                    post_mass_traj = result.post_mass_trajectory  # (n_post_steps, B)
                    post_final_mass = post_mass_traj[-1, start:end]

                    # Soliton-only stats
                    is_sol = ep_metrics['is_soliton'][start:end].astype(bool)
                    if is_sol.any():
                        fm_sol = final_mass[is_sol]
                        pfm_sol = post_final_mass[is_sol]
                        mean_fm_sol, std_fm_sol = fm_sol.mean(), fm_sol.std()
                        mean_pfm_sol, std_pfm_sol = pfm_sol.mean(), pfm_sol.std()
                    else:
                        mean_fm_sol = std_fm_sol = float('nan')
                        mean_pfm_sol = std_pfm_sol = float('nan')

                    row = [
                        f'{mu:.6g}', f'{sigma:.6g}',
                        f'{rt:.6g}', f'{ac:.6g}',
                        f'{soliton_pct:.2f}',
                        f'{mass_err.mean():.4f}', f'{mass_err.std():.4f}',
                        f'{returns.mean():.4f}', f'{returns.std():.4f}',
                        f'{action_rate.mean():.4f}',
                        f'{final_mass.mean():.4f}', f'{final_mass.std():.4f}',
                        f'{post_final_mass.mean():.4f}', f'{post_final_mass.std():.4f}',
                        f'{mean_fm_sol:.4f}', f'{std_fm_sol:.4f}',
                        f'{mean_pfm_sol:.4f}', f'{std_pfm_sol:.4f}',
                        n_trials,
                    ]
                    csv_out.writerow(row)
                    print(f"  mu={mu:.3f} sigma={sigma:.2f}: "
                          f"soliton={soliton_pct:.1f}% err={mass_err.mean():.2f}")

                    if soliton_pct > 0 and args.save_videos:
                        save_soliton_video(
                            float(mu), float(sigma), args.beta, args.R,
                            cfg.lenia.dt, cfg, q_network, device, dtype,
                            rt, ac, args.output_dir, args.n_post_steps,
                            args.max_mass,
                            action_radius=args.action_radius,
                        )

                del automaton, env
                torch.cuda.empty_cache()

                if args.save_episodes:
                    episode_dir = os.path.join(args.output_dir, 'episodes',
                                               f'rt{rt:.2f}_ac{ac:.2f}')
                    os.makedirs(episode_dir, exist_ok=True)

                    ep_chunk_params = slice_params(all_params, chunk_start, chunk_end)
                    ep_automaton = make_automaton(cfg.lenia.board_size, ep_chunk_params, device)
                    ep_env = build_eval_env(cfg, ep_automaton, batch_size=n_chunk, dtype=dtype,
                                            action_radius_override=args.action_radius)

                    ep_result = run_episode_preconfigured(
                        ep_env, policy_dqn, q_network, cfg,
                        frame_stack=cfg.env.frame_stack,
                        action_cost=ac, reward_target=rt,
                        record_episode_grids=True,
                    )

                    for i in range(n_chunk):
                        rule_idx = chunk_start + i
                        mu, sigma = pairs[rule_idx]
                        gif_path = os.path.join(episode_dir,
                                                f'episode_mu{mu:.4f}_sigma{sigma:.4f}.gif')
                        save_grids_as_gif(ep_result.episode_grids, i, gif_path)
                        print(f"    Episode saved: {gif_path}")

                    del ep_automaton, ep_env
                    torch.cuda.empty_cache()

    print(f"\nResults: {csv_path}")
    beta_str = ','.join(f'{b:.1f}' for b in args.beta)
    generate_plots(csv_path, args.output_dir, beta_str=beta_str, R=args.R)
    plot_resulting_mass(csv_path, args.output_dir, beta_str=beta_str, R=args.R)


def generate_plots(csv_path, output_dir, beta_str='', R=10.0):
    """Generate per-(rt, ac) and aggregated heatmaps from CSV."""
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
    rt_ac_pairs = sorted(set(
        (float(r['reward_target']), float(r['action_cost'])) for r in rows
    ))

    # Index rows by (mu, sigma, rt, ac)
    data = {}
    for r in rows:
        key = (float(r['mu']), float(r['sigma']),
               float(r['reward_target']), float(r['action_cost']))
        data[key] = r

    # Per-(rt, ac) heatmaps
    for rt, ac in rt_ac_pairs:
        suffix = f'_rt{rt:.2f}_ac{ac:.2f}'
        sub_title = f'τ={rt:.0f}, c={ac:.2f}'

        sol_matrix = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        err_matrix = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        for i, mu in enumerate(mu_vals):
            for j, sigma in enumerate(sigma_vals):
                key = (mu, sigma, rt, ac)
                if key in data:
                    sol_matrix[i, j] = float(data[key]['soliton_pct'])
                    err_matrix[i, j] = float(data[key]['mean_mass_error'])

        plot_grid_heatmap(
            sol_matrix,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Soliton Rate (β=[{beta_str}], R={R:.0f}, {sub_title})',
            cbar_label='Soliton %',
            path=os.path.join(output_dir, f'heatmap_soliton_rate{suffix}.png'),
            cmap='inferno',
            vmin=0, vmax=100,
            log_scale=False,
        )

        plot_grid_heatmap(
            err_matrix,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Mass Error (β=[{beta_str}], R={R:.0f}, {sub_title})',
            cbar_label='Mean |M_t − τ|',
            path=os.path.join(output_dir, f'heatmap_mass_error{suffix}.png'),
            cmap='inferno',
        )

    # Aggregated heatmaps: mean soliton rate and mean mass error
    # across all (rt, ac) for each (mu, sigma)
    if len(rt_ac_pairs) > 1:
        mean_sol = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        mean_err = np.full((len(mu_vals), len(sigma_vals)), np.nan)
        for i, mu in enumerate(mu_vals):
            for j, sigma in enumerate(sigma_vals):
                sol_vals = []
                err_vals = []
                for rt, ac in rt_ac_pairs:
                    key = (mu, sigma, rt, ac)
                    if key in data:
                        sol_vals.append(float(data[key]['soliton_pct']))
                        err_vals.append(float(data[key]['mean_mass_error']))
                if sol_vals:
                    mean_sol[i, j] = float(np.mean(sol_vals))
                    mean_err[i, j] = float(np.mean(err_vals))

        plot_grid_heatmap(
            mean_sol,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Mean Soliton Rate across (τ, c) (β=[{beta_str}], R={R:.0f})',
            cbar_label='Mean Soliton %',
            path=os.path.join(output_dir, 'heatmap_soliton_rate_mean.png'),
            cmap='inferno',
            vmin=0, vmax=100,
            log_scale=False,
        )

        plot_grid_heatmap(
            mean_err,
            row_labels=[f'{m:.3f}' for m in mu_vals],
            col_labels=[f'{s:.3f}' for s in sigma_vals],
            row_title='μ (growth center)',
            col_title='σ (growth width)',
            title=f'Mean Mass Error across (τ, c) (β=[{beta_str}], R={R:.0f})',
            cbar_label='Mean of Mean |M_t − τ|',
            path=os.path.join(output_dir, 'heatmap_mass_error_mean.png'),
            cmap='inferno',
        )


def plot_resulting_mass(csv_path, output_dir, beta_str='', R=10.0):
    """Plot resulting mass distributions per target mass.

    For each reward_target, produces two box plots:
      1. Post-episode final mass (all rules) vs target
      2. Post-episode final mass (solitons only) vs target
    Also plots the same for agent-episode final mass.
    """
    import csv as csv_mod
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = []
    with open(csv_path, 'r') as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return

    # Check if new columns exist (backward compat with old CSVs)
    if 'mean_final_mass' not in rows[0]:
        print("  Skipping resulting-mass plots (CSV missing final mass columns)")
        return

    rt_values = sorted(set(float(r['reward_target']) for r in rows))
    ac_values = sorted(set(float(r['action_cost']) for r in rows))

    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    for ac in ac_values:
        ac_rows = [r for r in rows if float(r['action_cost']) == ac]

        # Collect per-RT statistics
        all_means, all_stds = [], []
        sol_means, sol_stds = [], []
        post_all_means, post_all_stds = [], []
        post_sol_means, post_sol_stds = [], []

        for rt in rt_values:
            rt_rows = [r for r in ac_rows if float(r['reward_target']) == rt]
            if not rt_rows:
                all_means.append(np.nan)
                all_stds.append(np.nan)
                sol_means.append(np.nan)
                sol_stds.append(np.nan)
                post_all_means.append(np.nan)
                post_all_stds.append(np.nan)
                post_sol_means.append(np.nan)
                post_sol_stds.append(np.nan)
                continue

            # Pool across all (mu, sigma) rules: weighted by n_trials isn't
            # needed since each row is already the mean over n_trials.
            fm = np.array([float(r['mean_final_mass']) for r in rt_rows])
            pfm = np.array([float(r['mean_post_final_mass']) for r in rt_rows])
            all_means.append(fm.mean())
            all_stds.append(fm.std())
            post_all_means.append(pfm.mean())
            post_all_stds.append(pfm.std())

            # Soliton-only (filter out nan entries = no solitons for that rule)
            fm_sol = np.array([float(r['mean_final_mass_soliton']) for r in rt_rows])
            pfm_sol = np.array([float(r['mean_post_final_mass_soliton']) for r in rt_rows])
            valid = ~np.isnan(fm_sol)
            if valid.any():
                sol_means.append(fm_sol[valid].mean())
                sol_stds.append(fm_sol[valid].std())
                post_sol_means.append(pfm_sol[valid].mean())
                post_sol_stds.append(pfm_sol[valid].std())
            else:
                sol_means.append(np.nan)
                sol_stds.append(np.nan)
                post_sol_means.append(np.nan)
                post_sol_stds.append(np.nan)

        rt_arr = np.array(rt_values)

        # ── Plot 1: Agent-episode final mass ──
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(rt_arr, rt_arr, 'k--', alpha=0.4, label='target = actual')
        ax.errorbar(rt_arr, all_means, yerr=all_stds, fmt='o-',
                    capsize=3, label='All rules')
        ax.errorbar(rt_arr + 0.5, sol_means, yerr=sol_stds, fmt='s-',
                    capsize=3, label='Solitons only')
        ax.set_xlabel('Target mass (τ)')
        ax.set_ylabel('Agent-episode final mass')
        ax.set_title(f'Final mass vs target (β=[{beta_str}], R={R:.0f}, c={ac})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(plots_dir, f'final_mass_vs_target_ac{ac:.2f}.png')
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")

        # ── Plot 2: Post-episode (soliton sim) final mass ──
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(rt_arr, rt_arr, 'k--', alpha=0.4, label='target = actual')
        ax.errorbar(rt_arr, post_all_means, yerr=post_all_stds, fmt='o-',
                    capsize=3, label='All rules')
        ax.errorbar(rt_arr + 0.5, post_sol_means, yerr=post_sol_stds, fmt='s-',
                    capsize=3, label='Solitons only')
        ax.set_xlabel('Target mass (τ)')
        ax.set_ylabel('Post-episode final mass (after free-running Lenia)')
        ax.set_title(f'Post-sim mass vs target (β=[{beta_str}], R={R:.0f}, c={ac})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(plots_dir, f'post_final_mass_vs_target_ac{ac:.2f}.png')
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")

        # ── Plot 3: Combined (both episode and post on same axes) ──
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for ax, means_all, stds_all, means_sol, stds_sol, title_pfx in [
            (ax1, all_means, all_stds, sol_means, sol_stds, 'Agent-episode'),
            (ax2, post_all_means, post_all_stds, post_sol_means, post_sol_stds, 'Post-sim'),
        ]:
            ax.plot(rt_arr, rt_arr, 'k--', alpha=0.4, label='target = actual')
            ax.errorbar(rt_arr, means_all, yerr=stds_all, fmt='o-',
                        capsize=3, label='All rules')
            ax.errorbar(rt_arr + 0.5, means_sol, yerr=stds_sol, fmt='s-',
                        capsize=3, label='Solitons only')
            ax.set_xlabel('Target mass (τ)')
            ax.set_ylabel('Resulting mass')
            ax.set_title(f'{title_pfx} final mass')
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.suptitle(f'Resulting mass vs target (β=[{beta_str}], R={R:.0f}, c={ac})',
                     fontsize=13)
        fig.tight_layout()
        path = os.path.join(plots_dir, f'resulting_mass_combined_ac{ac:.2f}.png')
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")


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
    default_output = str(default_run_dir / 'eval_novel_rules_multi_targets')

    parser = argparse.ArgumentParser(description='Eval 3: Novel update rules — mu/sigma sweep')
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    # Mu sweep
    parser.add_argument('--mu_min', type=float, default=0.1)
    parser.add_argument('--mu_max', type=float, default=0.45)
    parser.add_argument('--mu_step', type=float, default=0.05)
    # Sigma sweep
    parser.add_argument('--sigma_min', type=float, default=0.01)
    parser.add_argument('--sigma_max', type=float, default=0.06)
    parser.add_argument('--sigma_step', type=float, default=0.005)
    # Fixed rule params
    parser.add_argument('--beta', nargs='+', type=float, default=[0.8, 0.2, 0.5, 0.2])
    parser.add_argument('--R', type=float, default=18.0)
    # Eval params (now multi-valued)
    parser.add_argument('--reward_target', nargs='+', type=float, default=[200, 350, 500, 650, 800, 100],
                        help='Mass target(s) to evaluate (default: 200)')
    parser.add_argument('--action_cost', nargs='+', type=float, default=[0.1],
                        help='Action cost(s) to evaluate (default: 0.05)')
    parser.add_argument('--action_radius', type=int, default=9,
                        help='Override action radius (default: use training config)')
    parser.add_argument('--grid_size', type=int, nargs='+', default=[128, 128], metavar='N',
                        help='Override Lenia board: one N for N×N, or HEIGHT WIDTH.')
    parser.add_argument('--n_trials', type=int, default=16,
                        help='Trials per (mu, sigma, rt, ac) combination (default: 16)')
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='Max rules per GPU batch (default: all)')
    # Soliton params
    parser.add_argument('--save_videos', action='store_true',
                        help='Save GIF video for each soliton-producing rule')
    parser.add_argument('--save_episodes', action='store_true',
                        help='Save GIF of agent episode for each (mu, sigma) rule')
    parser.add_argument('--n_post_steps', type=int, default=5000)
    parser.add_argument('--max_mass', type=float, default=1000.0)
    parser.add_argument('--max_mass_frac', type=float, default=None,
                        help='If set, max_mass = frac * H * W from post-override board '
                             '(overrides --max_mass).')
    parser.add_argument('--overrides', nargs='*', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
    if args.grid_size is not None and len(args.grid_size) not in (1, 2):
        parser.error('--grid_size: pass 1 integer (square) or 2 integers (height width)')

    run_eval(args)


if __name__ == '__main__':
    main()
