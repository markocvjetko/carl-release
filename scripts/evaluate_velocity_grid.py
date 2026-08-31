"""
2x2 generalisation-grid evaluation for a trained DQN velocity run.

Loads a checkpoint from a run produced by ``rlca/train/dqn_lenia_velocity_v3.py``
and evaluates the policy on the four cells of:

    {train solitons, holdout solitons}  x  {train quadrants, holdout quadrants}

The "train" split is whatever the run was trained on (read from the run's
``config.yaml`` — ``lenia.holdout_solitons`` and ``env.allowed_quadrants``).
For older runs that don't have those fields, you can provide them on the CLI.

Outputs:
    <run_dir>/eval_grid/results.json           - per-cell aggregated metrics
    <run_dir>/eval_grid/results.md             - same, as a markdown table
    <run_dir>/eval_grid/per_soliton.json       - per-soliton x per-quadrant-set metrics
    <run_dir>/eval_grid/grid_heatmap.png       - 2x2 heatmap of mean cos_sim / return
    <run_dir>/eval_grid/soliton_scatter.png    - (mu, sigma) scatter coloured by cos_sim
    <run_dir>/eval_grid/cell_distributions.png - per-cell return & cos_sim distributions
    <run_dir>/eval_grid/videos/...             - optional sample videos (--save-videos)

Usage:
    python scripts/evaluate_velocity_grid.py <run_dir>
    python scripts/evaluate_velocity_grid.py <run_dir> --episodes 128 --save-videos 2
    python scripts/evaluate_velocity_grid.py <run_dir> \\
        --train-quadrants TL BR \\
        --holdout-solitons rule34_mu0.1050_s0.0060_R18 rule32_mu0.4300_s0.0930_R18
"""

import argparse
import json
import os
import re
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3
from rlca.environment.utils.wrappers import RecordEpisodeStats, RecordVideoWrapper, FrameStack
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.soliton_param_sampler import SolitonParamSampler


ALL_QUADRANTS = ["TL", "TR", "BL", "BR"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=str, help="Path to the velocity run directory")
    p.add_argument("--model-step", type=int, default=None,
                   help="Model checkpoint step (default: latest in run_dir/models)")
    p.add_argument("--episodes", type=int, default=64,
                   help="Episodes per cell for aggregate eval (default: 64)")
    p.add_argument("--episodes-per-soliton", type=int, default=8,
                   help="Episodes per soliton per quadrant-set for per-soliton eval (default: 8)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override env batch size (default: cfg.env.num_envs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None, help="cuda|cpu (default: auto)")
    p.add_argument("--save-videos", type=int, default=0,
                   help="If >0, save this many sample episode gifs per cell")
    p.add_argument("--train-quadrants", nargs="+", default=None, choices=ALL_QUADRANTS,
                   help="Override cfg.env.allowed_quadrants (used to derive the holdout direction set)")
    p.add_argument("--holdout-solitons", nargs="+", default=None,
                   help="Override cfg.lenia.holdout_solitons (soliton .npz stems)")
    p.add_argument("--out-subdir", type=str, default="eval_grid",
                   help="Subdirectory of run_dir to write results into")
    p.add_argument("--skip-per-soliton", action="store_true",
                   help="Skip the per-soliton breakdown (faster)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def find_checkpoint(run_dir: str, model_step: Optional[int]) -> tuple[str, int]:
    model_dir = os.path.join(run_dir, "models")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"No models/ subdir in {run_dir}")
    if model_step is not None:
        path = os.path.join(model_dir, f"model_step_{model_step}.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path, model_step
    ckpts = [f for f in os.listdir(model_dir) if f.startswith("model_step_") and f.endswith(".pth")]
    if not ckpts:
        raise FileNotFoundError(f"No model_step_*.pth in {model_dir}")
    ckpts.sort(key=lambda f: int(f.split("_")[-1].split(".")[0]))
    last = ckpts[-1]
    return os.path.join(model_dir, last), int(last.split("_")[-1].split(".")[0])


def load_run(run_dir: str, model_step: Optional[int], device: torch.device):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    dtype = getattr(torch, cfg.dtype)

    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([cfg.lenia.R], device=device),
        m=torch.tensor([cfg.lenia.m], device=device),
        s=torch.tensor([cfg.lenia.s], device=device),
        betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
    )
    automaton = Lenia(board_size=tuple(cfg.lenia.board_size), params=params, device=device)

    ckpt_path, ckpt_step = find_checkpoint(run_dir, model_step)
    print(f"Loading checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)

    return cfg, dtype, automaton, state_dict, ckpt_step


def build_model(cfg, conditioning_dim: int, device, dtype) -> ConditionedUnet:
    input_channels = cfg.env.frame_stack if cfg.env.frame_stack > 1 else 1
    model = ConditionedUnet(
        input_channels=input_channels,
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)
    return model


# ---------------------------------------------------------------------------
# Per-cell evaluation (aggregate, random solitons)
# ---------------------------------------------------------------------------

@dataclass
class CellResult:
    name: str
    sampler_mode: str          # "train" or "holdout"
    quadrants: List[str]
    n_episodes: int
    mean_return: float
    std_return: float
    mean_cos_sim: float
    std_cos_sim: float
    mean_velocity_reward: float
    mean_mass_penalty: float
    mean_action_cost: float
    mean_episode_length: float
    all_returns: List[float] = field(default_factory=list, repr=False)
    all_cos_sims: List[float] = field(default_factory=list, repr=False)


def make_eval_env(cfg, automaton, dtype, batch_size, sampler, quadrants,
                  video_dir=None, video_freq=0):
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
    if video_dir is not None and video_freq > 0:
        os.makedirs(video_dir, exist_ok=True)
        wrapped = RecordVideoWrapper(wrapped, video_folder=video_dir, rec_freq=video_freq)
    if cfg.env.frame_stack > 1:
        wrapped = FrameStack(wrapped, k=cfg.env.frame_stack)
    return base_env, wrapped


def run_cell(
    cell_name: str,
    cfg,
    automaton,
    model,
    dtype,
    device,
    batch_size: int,
    n_episodes: int,
    sampler_mode: str,
    sampler_holdout: List[str],
    quadrants: List[str],
    soliton_data_dir: str,
    save_videos: int,
    out_dir: str,
) -> CellResult:
    sampler = SolitonParamSampler(
        data_dir=soliton_data_dir,
        holdout_names=sampler_holdout,
        mode=sampler_mode,
    )

    video_dir = None
    video_freq = 0
    if save_videos > 0:
        video_dir = os.path.join(out_dir, "videos", cell_name)
        video_freq = 1

    base_env, env = make_eval_env(
        cfg, automaton, dtype, batch_size, sampler, quadrants,
        video_dir=video_dir, video_freq=video_freq,
    )

    n_batches = (n_episodes + batch_size - 1) // batch_size
    actual_episodes = n_batches * batch_size
    print(f"  cell '{cell_name}': mode={sampler_mode} quadrants={quadrants} "
          f"-> {n_batches} batches x {batch_size} = {actual_episodes} episodes")

    returns = []
    cos_sims = []
    vel_rewards = []
    mass_penalties = []
    action_costs = []
    ep_lengths = []

    videos_saved_in_cell = 0

    for batch_i in range(n_batches):
        if save_videos > 0 and isinstance(env, FrameStack):
            inner = env.env
        else:
            inner = env if save_videos > 0 else None
        if inner is not None and save_videos > 0:
            inner.set_file_name(f"{cell_name}_batch{batch_i}.gif")

        obs, _ = env.reset()

        ep_return = torch.zeros(batch_size, device=device, dtype=dtype)
        ep_cos = []
        ep_vel = []
        ep_mass = []
        ep_ac = []

        done = False
        steps = 0
        while not done:
            with torch.no_grad():
                q_values = model(obs).reshape(batch_size, -1)
                actions = q_values.argmax(dim=1, keepdim=True)
            obs, reward, dones, infos = env.step(actions)
            ep_return += reward
            r = infos["reward"]
            ep_cos.append(r["cos_sim"].detach())
            ep_vel.append(r["velocity"].detach())
            ep_mass.append(r["mass_penalty"].detach())
            ep_ac.append(r["action_cost"].detach())
            steps += 1
            if dones.any():
                done = True

        ep_return_np = ep_return.cpu().numpy()
        ep_cos_np = torch.stack(ep_cos, dim=0).mean(dim=0).cpu().numpy()
        ep_vel_np = torch.stack(ep_vel, dim=0).mean(dim=0).cpu().numpy()
        ep_mass_np = torch.stack(ep_mass, dim=0).mean(dim=0).cpu().numpy()
        ep_ac_np = torch.stack(ep_ac, dim=0).mean(dim=0).cpu().numpy()

        returns.extend(ep_return_np.tolist())
        cos_sims.extend(ep_cos_np.tolist())
        vel_rewards.extend(ep_vel_np.tolist())
        mass_penalties.extend(ep_mass_np.tolist())
        action_costs.extend(ep_ac_np.tolist())
        ep_lengths.extend([steps] * batch_size)

        if save_videos > 0 and inner is not None:
            videos_saved_in_cell += 1
            if videos_saved_in_cell >= save_videos:
                inner.rec_freq = 10**9

    returns = returns[:n_episodes]
    cos_sims = cos_sims[:n_episodes]
    vel_rewards = vel_rewards[:n_episodes]
    mass_penalties = mass_penalties[:n_episodes]
    action_costs = action_costs[:n_episodes]
    ep_lengths = ep_lengths[:n_episodes]

    return CellResult(
        name=cell_name,
        sampler_mode=sampler_mode,
        quadrants=list(quadrants),
        n_episodes=len(returns),
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        mean_cos_sim=float(np.mean(cos_sims)),
        std_cos_sim=float(np.std(cos_sims)),
        mean_velocity_reward=float(np.mean(vel_rewards)),
        mean_mass_penalty=float(np.mean(mass_penalties)),
        mean_action_cost=float(np.mean(action_costs)),
        mean_episode_length=float(np.mean(ep_lengths)),
        all_returns=returns,
        all_cos_sims=cos_sims,
    )


# ---------------------------------------------------------------------------
# Per-soliton evaluation (one soliton at a time, both quadrant sets)
# ---------------------------------------------------------------------------

@dataclass
class SolitonResult:
    name: str
    mu: float
    sigma: float
    pool: str               # "train" or "holdout"
    quad_set: str           # "train_quads" or "holdout_quads"
    quadrants: List[str]
    n_episodes: int
    mean_return: float
    std_return: float
    mean_cos_sim: float
    std_cos_sim: float
    mean_velocity_reward: float
    mean_mass_penalty: float


def run_single_soliton(
    cfg, automaton, model, dtype, device,
    sampler: SolitonParamSampler,
    soliton_idx: int,
    quadrants: List[str],
    n_episodes: int,
    batch_size: int,
) -> dict:
    """Run n_episodes for a single soliton with given quadrants. Returns raw per-episode metrics."""
    # Build env WITHOUT the sampler — we'll inject soliton params manually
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
    env = RecordEpisodeStats(base_env)
    if cfg.env.frame_stack > 1:
        env = FrameStack(env, k=cfg.env.frame_stack)

    # Override sampler to always return the same soliton index
    original_sample = sampler.sample

    def fixed_sample(n, dt=0.1, device=torch.device("cuda"), replace=True):
        return sampler.sample_by_index([soliton_idx] * n, dt=dt, device=device)

    sampler.sample = fixed_sample

    n_batches = (n_episodes + batch_size - 1) // batch_size
    returns = []
    cos_sims = []
    vel_rewards = []
    mass_penalties = []

    for _ in range(n_batches):
        obs, _ = env.reset()
        ep_return = torch.zeros(batch_size, device=device, dtype=dtype)
        ep_cos = []
        ep_vel = []
        ep_mass = []

        done = False
        while not done:
            with torch.no_grad():
                q_values = model(obs).reshape(batch_size, -1)
                actions = q_values.argmax(dim=1, keepdim=True)
            obs, reward, dones, infos = env.step(actions)
            ep_return += reward
            r = infos["reward"]
            ep_cos.append(r["cos_sim"].detach())
            ep_vel.append(r["velocity"].detach())
            ep_mass.append(r["mass_penalty"].detach())
            if dones.any():
                done = True

        returns.extend(ep_return.cpu().numpy().tolist())
        cos_sims.extend(torch.stack(ep_cos, dim=0).mean(dim=0).cpu().numpy().tolist())
        vel_rewards.extend(torch.stack(ep_vel, dim=0).mean(dim=0).cpu().numpy().tolist())
        mass_penalties.extend(torch.stack(ep_mass, dim=0).mean(dim=0).cpu().numpy().tolist())

    sampler.sample = original_sample

    returns = returns[:n_episodes]
    cos_sims = cos_sims[:n_episodes]
    vel_rewards = vel_rewards[:n_episodes]
    mass_penalties = mass_penalties[:n_episodes]

    return {
        "returns": returns,
        "cos_sims": cos_sims,
        "vel_rewards": vel_rewards,
        "mass_penalties": mass_penalties,
    }


def run_per_soliton_eval(
    cfg, automaton, model, dtype, device, batch_size: int,
    soliton_data_dir: str, holdout_solitons: List[str],
    train_quads: List[str], holdout_quads: List[str],
    n_episodes_per_soliton: int,
) -> List[SolitonResult]:
    """Evaluate each soliton individually under train and holdout quadrant sets."""
    results = []

    for mode in ["train", "holdout"]:
        sampler = SolitonParamSampler(
            data_dir=soliton_data_dir,
            holdout_names=holdout_solitons or None,
            mode=mode,
        )

        quad_sets = [("train_quads", train_quads)]
        if holdout_quads:
            quad_sets.append(("holdout_quads", holdout_quads))

        for sol_idx, entry in enumerate(sampler.entries):
            for quad_name, quads in quad_sets:
                raw = run_single_soliton(
                    cfg, automaton, model, dtype, device,
                    sampler, sol_idx, quads, n_episodes_per_soliton, batch_size,
                )
                results.append(SolitonResult(
                    name=entry["name"],
                    mu=entry["mu"],
                    sigma=entry["sigma"],
                    pool=mode,
                    quad_set=quad_name,
                    quadrants=list(quads),
                    n_episodes=len(raw["returns"]),
                    mean_return=float(np.mean(raw["returns"])),
                    std_return=float(np.std(raw["returns"])),
                    mean_cos_sim=float(np.mean(raw["cos_sims"])),
                    std_cos_sim=float(np.std(raw["cos_sims"])),
                    mean_velocity_reward=float(np.mean(raw["vel_rewards"])),
                    mean_mass_penalty=float(np.mean(raw["mass_penalties"])),
                ))
                print(f"    {entry['name']:45s} | {mode:8s} | {quad_name:14s} | "
                      f"cos_sim={results[-1].mean_cos_sim:+.3f}  "
                      f"return={results[-1].mean_return:+.1f}")

    return results


# ---------------------------------------------------------------------------
# Reporting: text
# ---------------------------------------------------------------------------

def write_markdown_report(results: List[CellResult], path: str, ckpt_step: int,
                          train_quads: List[str], holdout_quads: List[str],
                          holdout_solitons: List[str], n_train_solitons: int):
    lines = []
    lines.append(f"# Velocity generalisation grid -- checkpoint step {ckpt_step}\n")
    lines.append(f"- **Train quadrants**: `{train_quads}`")
    lines.append(f"- **Holdout quadrants**: `{holdout_quads}`")
    lines.append(f"- **Train solitons**: {n_train_solitons}")
    lines.append(f"- **Holdout solitons** ({len(holdout_solitons)}): `{holdout_solitons}`\n")

    lines.append("| cell | mode | quadrants | n | mean return +/- std | mean cos_sim | mean vel_r | mean mass_pen | mean ac |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r.name} | {r.sampler_mode} | {','.join(r.quadrants)} | {r.n_episodes} | "
            f"{r.mean_return:.3f} +/- {r.std_return:.3f} | {r.mean_cos_sim:.3f} | "
            f"{r.mean_velocity_reward:.3f} | {r.mean_mass_penalty:.3f} | {r.mean_action_cost:.3f} |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Markdown report -> {path}")


# ---------------------------------------------------------------------------
# Visualisation: 2x2 heatmap
# ---------------------------------------------------------------------------

def plot_grid_heatmap(results: List[CellResult], out_path: str, ckpt_step: int):
    """Plot a 2x2 heatmap for mean_cos_sim and mean_return."""
    # Build 2x2 matrices. Rows: soliton pool (train, holdout), Cols: quadrant set (train, holdout).
    cell_map = {r.name: r for r in results}

    row_labels = ["train solitons", "holdout solitons"]
    col_labels = ["train quads", "holdout quads"]
    metrics = [
        ("mean_cos_sim", "Mean Cosine Similarity", "RdYlGn"),
        ("mean_return", "Mean Episode Return", "RdYlGn"),
        ("mean_velocity_reward", "Mean Velocity Reward", "RdYlGn"),
    ]

    cell_keys = [
        ["train_solitons__train_quads", "train_solitons__holdout_quads"],
        ["holdout_solitons__train_quads", "holdout_solitons__holdout_quads"],
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5),
                             constrained_layout=True)
    fig.suptitle(f"Generalisation Grid (step {ckpt_step})", fontsize=14)

    for ax, (metric_key, title, cmap) in zip(axes, metrics):
        mat = np.full((2, 2), np.nan)
        annot = [["-"] * 2 for _ in range(2)]
        for i in range(2):
            for j in range(2):
                key = cell_keys[i][j]
                if key in cell_map:
                    val = getattr(cell_map[key], metric_key)
                    mat[i, j] = val
                    if metric_key == "mean_return":
                        std = cell_map[key].std_return
                        annot[i][j] = f"{val:.1f}\n+/-{std:.1f}"
                    else:
                        annot[i][j] = f"{val:.3f}"

        valid = mat[~np.isnan(mat)]
        if len(valid) > 0:
            im = ax.imshow(mat, cmap=cmap, vmin=valid.min() - 0.01, vmax=valid.max() + 0.01,
                          aspect="auto")
        else:
            im = ax.imshow(mat, cmap=cmap, aspect="auto")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, annot[i][j], ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="black" if not np.isnan(mat[i, j]) else "gray")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(col_labels)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(row_labels)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grid heatmap -> {out_path}")


# ---------------------------------------------------------------------------
# Visualisation: cell distributions (violin / box)
# ---------------------------------------------------------------------------

def plot_cell_distributions(results: List[CellResult], out_path: str, ckpt_step: int):
    """Box plots of per-episode return and cos_sim for each cell."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f"Per-episode Distributions (step {ckpt_step})", fontsize=14)

    names = [r.name.replace("__", "\n") for r in results]

    for ax, metric, ylabel in [
        (axes[0], "all_returns", "Episode Return"),
        (axes[1], "all_cos_sims", "Mean Cosine Similarity"),
    ]:
        data = [getattr(r, metric) for r in results]
        bp = ax.boxplot(data, labels=names, patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="red", markersize=5))
        colors = []
        for r in results:
            if r.sampler_mode == "train" and "train" in r.name.split("__")[-1]:
                colors.append("#86c47c")  # in-distribution: green
            elif r.sampler_mode == "holdout" and "holdout" in r.name.split("__")[-1]:
                colors.append("#e07070")  # OOD both: red
            else:
                colors.append("#7cb5d4")  # mixed: blue
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)

        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, alpha=0.3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Cell distributions -> {out_path}")


# ---------------------------------------------------------------------------
# Visualisation: per-soliton scatter
# ---------------------------------------------------------------------------

def plot_soliton_scatter(soliton_results: List[SolitonResult], out_path: str, ckpt_step: int):
    """Scatter of (mu, sigma) coloured by mean_cos_sim, for each quadrant set."""
    quad_sets = sorted(set(r.quad_set for r in soliton_results))
    pools = ["train", "holdout"]

    fig, axes = plt.subplots(len(quad_sets), 1,
                             figsize=(10, 5 * len(quad_sets)),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f"Per-Soliton Cosine Similarity (step {ckpt_step})", fontsize=14)

    # Shared colour scale
    all_cos = [r.mean_cos_sim for r in soliton_results]
    vmin, vmax = min(all_cos), max(all_cos)
    norm = Normalize(vmin=max(vmin - 0.05, -1), vmax=min(vmax + 0.05, 1))

    markers = {"train": "o", "holdout": "^"}

    for ax_row, qset in zip(axes, quad_sets):
        ax = ax_row[0]
        for pool in pools:
            subset = [r for r in soliton_results if r.quad_set == qset and r.pool == pool]
            if not subset:
                continue
            mus = [r.mu for r in subset]
            sigmas = [r.sigma for r in subset]
            cos_vals = [r.mean_cos_sim for r in subset]

            sc = ax.scatter(mus, sigmas, c=cos_vals, cmap="RdYlGn", norm=norm,
                           s=80, marker=markers[pool], edgecolors="black", linewidths=0.5,
                           label=f"{pool} solitons", zorder=3)

        ax.set_xlabel("mu")
        ax.set_ylabel("sigma")
        ax.set_title(f"Quadrant set: {qset}")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        fig.colorbar(sc, ax=ax, label="mean cos_sim", shrink=0.8)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Soliton scatter -> {out_path}")


def plot_soliton_bar(soliton_results: List[SolitonResult], out_path: str, ckpt_step: int):
    """Bar chart: each soliton's cos_sim for train_quads vs holdout_quads, grouped by pool."""
    pools = ["train", "holdout"]
    quad_sets = sorted(set(r.quad_set for r in soliton_results))

    fig, axes = plt.subplots(len(pools), 1,
                             figsize=(max(16, len(soliton_results)), 5 * len(pools)),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f"Per-Soliton Cos Sim by Quadrant Set (step {ckpt_step})", fontsize=14)

    colours = {"train_quads": "#4c8fbf", "holdout_quads": "#e07070"}

    for ax_row, pool in zip(axes, pools):
        ax = ax_row[0]
        # Sort solitons by mu for consistent ordering
        pool_results = [r for r in soliton_results if r.pool == pool]
        # Group by soliton name
        soliton_names_ordered = []
        seen = set()
        for r in sorted(pool_results, key=lambda x: x.mu):
            if r.name not in seen:
                soliton_names_ordered.append(r.name)
                seen.add(r.name)

        x = np.arange(len(soliton_names_ordered))
        width = 0.35

        for i, qset in enumerate(quad_sets):
            vals = []
            errs = []
            for name in soliton_names_ordered:
                match = [r for r in pool_results if r.name == name and r.quad_set == qset]
                if match:
                    vals.append(match[0].mean_cos_sim)
                    errs.append(match[0].std_cos_sim)
                else:
                    vals.append(0)
                    errs.append(0)
            offset = (i - 0.5 * (len(quad_sets) - 1)) * width
            ax.bar(x + offset, vals, width, yerr=errs, label=qset,
                   color=colours.get(qset, "#999"), alpha=0.8, capsize=2)

        # Extract short rule name from full stem
        short_names = []
        for n in soliton_names_ordered:
            m = re.match(r"rule(\d+)_mu([\d.]+)_s([\d.]+)", n)
            if m:
                short_names.append(f"r{m.group(1)}\n{m.group(2)}")
            else:
                short_names.append(n[:12])

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=7, rotation=45, ha="right")
        ax.set_ylabel("Mean Cosine Similarity")
        ax.set_title(f"{pool} solitons")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_ylim(-0.2, 1.1)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Soliton bar chart -> {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg, dtype, automaton, state_dict, ckpt_step = load_run(
        args.run_dir, args.model_step, device,
    )

    # Resolve train quadrants and holdout solitons (CLI overrides config)
    if args.train_quadrants is not None:
        train_quads = list(args.train_quadrants)
    else:
        cfg_q = cfg.env.get("allowed_quadrants", None)
        train_quads = list(cfg_q) if cfg_q is not None else list(ALL_QUADRANTS)

    holdout_quads = [q for q in ALL_QUADRANTS if q not in train_quads]
    if not holdout_quads:
        print(f"WARNING: train_quadrants={train_quads} cover the full circle; "
              f"the 'holdout direction' cells will be empty. Skipping them.")

    if args.holdout_solitons is not None:
        holdout_solitons = list(args.holdout_solitons)
    else:
        cfg_h = cfg.lenia.get("holdout_solitons", None)
        holdout_solitons = list(cfg_h) if cfg_h is not None else []

    if not holdout_solitons:
        print("WARNING: no holdout_solitons provided; soliton-holdout cells will be empty. Skipping them.")

    # Inspect train pool size for the report
    train_sampler_for_count = SolitonParamSampler(
        data_dir=cfg.lenia.soliton_data_dir,
        holdout_names=holdout_solitons or None,
        mode="train",
    )
    n_train_solitons = len(train_sampler_for_count.entries)
    del train_sampler_for_count

    # Build env once to discover conditioning_dim, then load weights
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

    model = build_model(cfg, conditioning_dim, device, dtype)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    out_dir = os.path.join(args.run_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Aggregate 2x2 grid eval
    # -----------------------------------------------------------------------
    cells = []
    cells.append(("train_solitons__train_quads", "train", train_quads))
    if holdout_quads:
        cells.append(("train_solitons__holdout_quads", "train", holdout_quads))
    if holdout_solitons:
        cells.append(("holdout_solitons__train_quads", "holdout", train_quads))
        if holdout_quads:
            cells.append(("holdout_solitons__holdout_quads", "holdout", holdout_quads))

    print(f"\n=== Aggregate grid eval ({len(cells)} cells) ===")
    results: List[CellResult] = []
    for cell_name, sampler_mode, quads in cells:
        res = run_cell(
            cell_name=cell_name,
            cfg=cfg,
            automaton=automaton,
            model=model,
            dtype=dtype,
            device=device,
            batch_size=batch_size,
            n_episodes=args.episodes,
            sampler_mode=sampler_mode,
            sampler_holdout=holdout_solitons or None,
            quadrants=quads,
            soliton_data_dir=cfg.lenia.soliton_data_dir,
            save_videos=args.save_videos,
            out_dir=out_dir,
        )
        results.append(res)
        print(f"  -> return={res.mean_return:.3f}+/-{res.std_return:.3f}  "
              f"cos_sim={res.mean_cos_sim:.3f}  vel_r={res.mean_velocity_reward:.3f}")

    # Save aggregate results
    out_json = os.path.join(out_dir, "results.json")
    payload = {
        "run_dir": os.path.abspath(args.run_dir),
        "checkpoint_step": ckpt_step,
        "episodes_per_cell": args.episodes,
        "batch_size": batch_size,
        "seed": args.seed,
        "train_quadrants": train_quads,
        "holdout_quadrants": holdout_quads,
        "holdout_solitons": holdout_solitons,
        "n_train_solitons": n_train_solitons,
        "cells": [asdict(r) for r in results],
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"JSON results -> {out_json}")

    write_markdown_report(
        results,
        os.path.join(out_dir, "results.md"),
        ckpt_step=ckpt_step,
        train_quads=train_quads,
        holdout_quads=holdout_quads,
        holdout_solitons=holdout_solitons,
        n_train_solitons=n_train_solitons,
    )

    # Aggregate visualisations
    plot_grid_heatmap(results, os.path.join(out_dir, "grid_heatmap.png"), ckpt_step)
    plot_cell_distributions(results, os.path.join(out_dir, "cell_distributions.png"), ckpt_step)

    # -----------------------------------------------------------------------
    # 2. Per-soliton breakdown
    # -----------------------------------------------------------------------
    if not args.skip_per_soliton:
        print(f"\n=== Per-soliton eval ({args.episodes_per_soliton} eps/soliton) ===")
        soliton_results = run_per_soliton_eval(
            cfg, automaton, model, dtype, device, batch_size,
            soliton_data_dir=cfg.lenia.soliton_data_dir,
            holdout_solitons=holdout_solitons,
            train_quads=train_quads,
            holdout_quads=holdout_quads,
            n_episodes_per_soliton=args.episodes_per_soliton,
        )

        # Save per-soliton results
        sol_json = os.path.join(out_dir, "per_soliton.json")
        with open(sol_json, "w") as f:
            json.dump([asdict(r) for r in soliton_results], f, indent=2)
        print(f"Per-soliton JSON -> {sol_json}")

        # Per-soliton visualisations
        plot_soliton_scatter(soliton_results,
                            os.path.join(out_dir, "soliton_scatter.png"), ckpt_step)
        plot_soliton_bar(soliton_results,
                         os.path.join(out_dir, "soliton_bars.png"), ckpt_step)
    else:
        print("\nSkipping per-soliton eval (--skip-per-soliton)")

    print(f"\nAll results saved to {out_dir}")


if __name__ == "__main__":
    main()
