#!/usr/bin/env python3
"""
Eval: Velocity generalisation grid.

Mirrors the evaluation done during training for LeniaEnvTimeVelocityV3, plus
the 2x2 generalisation grid:

    {train solitons, holdout solitons} x {train quadrants, holdout quadrants}

For each cell we run N episodes with the appropriate soliton pool and direction
restriction, saving per-episode metrics, a few sample GIFs, and a summary heatmap.
Train vs. holdout split is read from the run's config (cfg.env.allowed_quadrants
and cfg.lenia.holdout_solitons); CLI flags can override.

Outputs (under --output_dir):
    results.csv          - one row per (cell, episode)
    summary.csv          - one row per cell (aggregated metrics)
    results.md           - same summary rendered as a markdown table
    grid_heatmap.png     - 2x2 cos_sim / return / velocity reward
    videos/<cell>/*.gif  - sample episode GIFs (unified palette via env.render)

Usage:
    python -m rlca.eval.eval_velocity \\
        --checkpoint <run_dir>/models/model_step_800000.pth \\
        --config     <run_dir>/config.yaml \\
        --output_dir <run_dir>/eval_velocity
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3
from rlca.environment.utils.wrappers import (
    RecordEpisodeStats, RecordVideoWrapper, FrameStack,
)
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.soliton_param_sampler import SolitonParamSampler
from rlca.eval.lib.io_utils import CSVWriter, save_eval_config


ALL_QUADRANTS = ["TL", "TR", "BL", "BR"]


@dataclass
class CellMetrics:
    name: str
    sampler_mode: str
    quadrants: List[str]
    n_episodes: int
    returns: List[float] = field(default_factory=list)
    cos_sims: List[float] = field(default_factory=list)
    vel_rewards: List[float] = field(default_factory=list)
    mass_penalties: List[float] = field(default_factory=list)
    action_costs: List[float] = field(default_factory=list)

    def mean_std(self, attr: str) -> tuple[float, float]:
        vals = getattr(self, attr)
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))


def _load_run(config_path: str, checkpoint_path: str, device: torch.device):
    cfg = OmegaConf.load(config_path)
    dtype = getattr(torch, cfg.dtype)
    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([cfg.lenia.R], device=device),
        m=torch.tensor([cfg.lenia.m], device=device),
        s=torch.tensor([cfg.lenia.s], device=device),
        betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
    )
    automaton = Lenia(board_size=tuple(cfg.lenia.board_size), params=params, device=device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    return cfg, dtype, automaton, state_dict


def _build_q_network(cfg, conditioning_dim: int, device, dtype) -> ConditionedUnet:
    input_channels = cfg.env.frame_stack if cfg.env.frame_stack > 1 else 1
    return ConditionedUnet(
        input_channels=input_channels,
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)


def _build_eval_env(cfg, automaton, dtype, batch_size, sampler, quadrants,
                    video_dir: Optional[str] = None, video_freq: int = 0):
    base_env = LeniaEnvTimeVelocityV3(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=batch_size,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        window_size=cfg.env.window_size,
        mass_penalty_weight=cfg.env.mass_penalty_weight,
        dtype=dtype,
        param_sampler=sampler,
        biased_sample=cfg.env.biased_sample,
        allowed_quadrants=quadrants,
    )
    wrapped = RecordEpisodeStats(base_env)
    video_wrapper = None
    if video_dir is not None and video_freq > 0:
        os.makedirs(video_dir, exist_ok=True)
        video_wrapper = RecordVideoWrapper(
            wrapped, video_folder=video_dir, rec_freq=video_freq,
            render_scale=4,
        )
        wrapped = video_wrapper
    if cfg.env.frame_stack > 1:
        wrapped = FrameStack(wrapped, k=cfg.env.frame_stack)
    return base_env, wrapped, video_wrapper


def _run_cell(
    cell_name: str,
    cfg,
    automaton,
    q_network,
    dtype,
    device,
    batch_size: int,
    n_episodes: int,
    sampler_mode: str,
    holdout_solitons: Optional[List[str]],
    quadrants: List[str],
    soliton_data_dir: str,
    n_sample_videos: int,
    out_dir: str,
) -> CellMetrics:
    sampler = SolitonParamSampler(
        data_dir=soliton_data_dir,
        holdout_names=holdout_solitons,
        mode=sampler_mode,
    )

    video_dir = os.path.join(out_dir, "videos", cell_name) if n_sample_videos > 0 else None
    video_freq = 1 if n_sample_videos > 0 else 0

    base_env, env, video_wrapper = _build_eval_env(
        cfg, automaton, dtype, batch_size, sampler, quadrants,
        video_dir=video_dir, video_freq=video_freq,
    )

    n_batches = (n_episodes + batch_size - 1) // batch_size
    metrics = CellMetrics(
        name=cell_name, sampler_mode=sampler_mode,
        quadrants=list(quadrants), n_episodes=n_batches * batch_size,
    )

    videos_saved = 0
    for batch_i in range(n_batches):
        if video_wrapper is not None and videos_saved < n_sample_videos:
            video_wrapper.set_file_name(f"{cell_name}_batch{batch_i}.gif")

        obs, _ = env.reset()
        ep_return = torch.zeros(batch_size, device=device, dtype=dtype)
        cos_buf, vel_buf, mass_buf, ac_buf = [], [], [], []

        done = False
        while not done:
            with torch.no_grad():
                q_values = q_network(obs).reshape(batch_size, -1)
                actions = q_values.argmax(dim=1, keepdim=True)
            obs, reward, dones, infos = env.step(actions)
            ep_return += reward
            r = infos["reward"]
            cos_buf.append(r["cos_sim"].detach())
            vel_buf.append(r["velocity"].detach())
            mass_buf.append(r["mass_penalty"].detach())
            ac_buf.append(r["action_cost"].detach())
            if dones.any():
                done = True

        metrics.returns.extend(ep_return.cpu().numpy().tolist())
        metrics.cos_sims.extend(torch.stack(cos_buf).mean(dim=0).cpu().numpy().tolist())
        metrics.vel_rewards.extend(torch.stack(vel_buf).mean(dim=0).cpu().numpy().tolist())
        metrics.mass_penalties.extend(torch.stack(mass_buf).mean(dim=0).cpu().numpy().tolist())
        metrics.action_costs.extend(torch.stack(ac_buf).mean(dim=0).cpu().numpy().tolist())

        if video_wrapper is not None and videos_saved < n_sample_videos:
            videos_saved += 1
            if videos_saved >= n_sample_videos:
                video_wrapper.rec_freq = 10 ** 9  # disable further recording

    # Trim to exactly n_episodes (batching may overshoot)
    for attr in ("returns", "cos_sims", "vel_rewards", "mass_penalties", "action_costs"):
        lst = getattr(metrics, attr)
        setattr(metrics, attr, lst[:n_episodes])
    metrics.n_episodes = len(metrics.returns)

    return metrics


def _write_summary(cells: List[CellMetrics], out_dir: str, ckpt_path: str,
                   train_quads: List[str], holdout_quads: List[str],
                   holdout_solitons: List[str]):
    # Per-episode CSV
    with CSVWriter(
        os.path.join(out_dir, "results.csv"),
        header=["cell", "sampler_mode", "quadrants", "episode",
                "return", "cos_sim", "velocity_reward", "mass_penalty", "action_cost"],
        append=False,
    ) as w:
        for c in cells:
            for i in range(c.n_episodes):
                w.writerow([
                    c.name, c.sampler_mode, ",".join(c.quadrants), i,
                    f"{c.returns[i]:.4f}", f"{c.cos_sims[i]:.4f}",
                    f"{c.vel_rewards[i]:.4f}", f"{c.mass_penalties[i]:.4f}",
                    f"{c.action_costs[i]:.4f}",
                ])

    # Summary CSV
    with CSVWriter(
        os.path.join(out_dir, "summary.csv"),
        header=["cell", "sampler_mode", "quadrants", "n_episodes",
                "mean_return", "std_return", "mean_cos_sim", "std_cos_sim",
                "mean_velocity_reward", "mean_mass_penalty", "mean_action_cost"],
        append=False,
    ) as w:
        for c in cells:
            mr, sr = c.mean_std("returns")
            mc, sc = c.mean_std("cos_sims")
            mv, _ = c.mean_std("vel_rewards")
            mm, _ = c.mean_std("mass_penalties")
            ma, _ = c.mean_std("action_costs")
            w.writerow([
                c.name, c.sampler_mode, ",".join(c.quadrants), c.n_episodes,
                f"{mr:.4f}", f"{sr:.4f}", f"{mc:.4f}", f"{sc:.4f}",
                f"{mv:.4f}", f"{mm:.4f}", f"{ma:.4f}",
            ])

    # Markdown table
    lines = [
        f"# Velocity generalisation grid",
        f"- Checkpoint: `{ckpt_path}`",
        f"- Train quadrants: `{train_quads}`",
        f"- Holdout quadrants: `{holdout_quads}`",
        f"- Holdout solitons ({len(holdout_solitons)}): `{holdout_solitons}`",
        "",
        "| cell | mode | quadrants | n | mean return ± std | mean cos_sim | mean vel_r | mean mass_pen | mean ac |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        mr, sr = c.mean_std("returns")
        mc, _ = c.mean_std("cos_sims")
        mv, _ = c.mean_std("vel_rewards")
        mm, _ = c.mean_std("mass_penalties")
        ma, _ = c.mean_std("action_costs")
        lines.append(
            f"| {c.name} | {c.sampler_mode} | {','.join(c.quadrants)} | {c.n_episodes} | "
            f"{mr:.3f} ± {sr:.3f} | {mc:.3f} | {mv:.3f} | {mm:.3f} | {ma:.3f} |"
        )
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _plot_heatmap(cells: List[CellMetrics], out_path: str):
    name_to = {c.name: c for c in cells}
    row_labels = ["train solitons", "holdout solitons"]
    col_labels = ["train quads", "holdout quads"]
    cell_keys = [
        ["train_solitons__train_quads", "train_solitons__holdout_quads"],
        ["holdout_solitons__train_quads", "holdout_solitons__holdout_quads"],
    ]
    metrics = [
        ("cos_sims", "Mean cosine similarity"),
        ("returns", "Mean episode return"),
        ("vel_rewards", "Mean velocity reward"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5),
                             constrained_layout=True)
    if len(metrics) == 1:
        axes = [axes]

    for ax, (attr, title) in zip(axes, metrics):
        mat = np.full((2, 2), np.nan)
        annot = [["-"] * 2 for _ in range(2)]
        for i in range(2):
            for j in range(2):
                key = cell_keys[i][j]
                if key in name_to:
                    vals = getattr(name_to[key], attr)
                    if vals:
                        mv = float(np.mean(vals))
                        mat[i, j] = mv
                        annot[i][j] = f"{mv:.3f}" if attr != "returns" else f"{mv:.1f}"
        valid = mat[~np.isnan(mat)]
        if len(valid):
            im = ax.imshow(mat, cmap="RdYlGn", vmin=float(valid.min()) - 0.01,
                           vmax=float(valid.max()) + 0.01, aspect="auto")
        else:
            im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, annot[i][j], ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="black" if not np.isnan(mat[i, j]) else "gray")
        ax.set_xticks([0, 1]); ax.set_xticklabels(col_labels)
        ax.set_yticks([0, 1]); ax.set_yticklabels(row_labels)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Path to run config.yaml")
    p.add_argument("--checkpoint", required=True, help="Path to model_step_*.pth")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--episodes", type=int, default=64,
                   help="Episodes per cell (default: 64)")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override env batch size (default: cfg.env.num_envs)")
    p.add_argument("--save_videos", type=int, default=2,
                   help="Number of sample GIFs per cell (default: 2; 0 disables)")
    p.add_argument("--train_quadrants", nargs="+", default=None, choices=ALL_QUADRANTS,
                   help="Override cfg.env.allowed_quadrants")
    p.add_argument("--holdout_solitons", nargs="+", default=None,
                   help="Override cfg.lenia.holdout_solitons (stems)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    p.add_argument("--overrides", nargs="*", default=None,
                   help="OmegaConf dotlist overrides applied to cfg (e.g. lenia.soliton_data_dir=...)")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    cfg, dtype, automaton, state_dict = _load_run(args.config, args.checkpoint, device)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    # Resolve quadrant split
    if args.train_quadrants is not None:
        train_quads = list(args.train_quadrants)
    else:
        cfg_q = cfg.env.get("allowed_quadrants", None)
        train_quads = list(cfg_q) if cfg_q is not None else list(ALL_QUADRANTS)
    holdout_quads = [q for q in ALL_QUADRANTS if q not in train_quads]
    if not holdout_quads:
        print(f"WARNING: train_quadrants={train_quads} covers the full circle; "
              f"skipping holdout-quadrant cells.")

    # Resolve soliton split
    if args.holdout_solitons is not None:
        holdout_solitons = list(args.holdout_solitons)
    else:
        cfg_h = cfg.lenia.get("holdout_solitons", None)
        holdout_solitons = list(cfg_h) if cfg_h is not None else []
    if not holdout_solitons:
        print("WARNING: no holdout_solitons; skipping holdout-soliton cells.")

    # Probe env to learn conditioning dim
    batch_size = args.batch_size or cfg.env.num_envs
    probe_env = LeniaEnvTimeVelocityV3(
        automaton, batch_size=batch_size, max_steps=cfg.env.max_steps,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        window_size=cfg.env.window_size,
        mass_penalty_weight=cfg.env.mass_penalty_weight,
        dtype=dtype,
        param_sampler=None,
        biased_sample=cfg.env.biased_sample,
        allowed_quadrants=None,
    )
    conditioning_dim = probe_env.observation_space()["context_shape"][1]
    del probe_env

    q_network = _build_q_network(cfg, conditioning_dim, device, dtype)
    q_network.load_state_dict(state_dict)
    q_network.eval()
    print(f"Loaded model ({sum(p.numel() for p in q_network.parameters()):,} params) "
          f"from {args.checkpoint}")

    # Build the grid of cells
    grid = [("train_solitons__train_quads", "train", train_quads)]
    if holdout_quads:
        grid.append(("train_solitons__holdout_quads", "train", holdout_quads))
    if holdout_solitons:
        grid.append(("holdout_solitons__train_quads", "holdout", train_quads))
        if holdout_quads:
            grid.append(("holdout_solitons__holdout_quads", "holdout", holdout_quads))

    print(f"\n=== Running {len(grid)} cells ({args.episodes} episodes each) ===")
    cells: List[CellMetrics] = []
    for cell_name, mode, quads in grid:
        print(f"  {cell_name}: mode={mode} quadrants={quads}")
        c = _run_cell(
            cell_name=cell_name, cfg=cfg, automaton=automaton,
            q_network=q_network, dtype=dtype, device=device,
            batch_size=batch_size, n_episodes=args.episodes,
            sampler_mode=mode,
            holdout_solitons=holdout_solitons or None,
            quadrants=quads,
            soliton_data_dir=cfg.lenia.soliton_data_dir,
            n_sample_videos=args.save_videos,
            out_dir=args.output_dir,
        )
        mr, sr = c.mean_std("returns")
        mc, _ = c.mean_std("cos_sims")
        print(f"    return={mr:+.2f}±{sr:.2f}  cos_sim={mc:+.3f}  n={c.n_episodes}")
        cells.append(c)

    _write_summary(cells, args.output_dir, args.checkpoint,
                   train_quads, holdout_quads, holdout_solitons)
    _plot_heatmap(cells, os.path.join(args.output_dir, "grid_heatmap.png"))
    print(f"\nResults written to {args.output_dir}")


if __name__ == "__main__":
    main()
