"""
Post-hoc evaluation of a trained DQN agent on Lenia environments.

Compares trained agent vs random policy vs no-op policy across
all (action_cost, reward_target) settings and optionally all Lenia
update rules. Detects agent-created self-organizing patterns.

Usage:
    python scripts/evaluate_run.py runs/dqn_lenia_mass__...__vivid-winning
    python scripts/evaluate_run.py runs/... --debug --episodes 2
    python scripts/evaluate_run.py runs/... --model-step 300000
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Callable

import numpy as np
import torch
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.environment.utils.wrappers import RecordEpisodeStats, FrameStack
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.lenia_param_sampler import LeniaParamsSampler


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SelfOrgMetrics:
    continuation_mass: List[float] = field(default_factory=list)
    continuation_pixel_diff: List[float] = field(default_factory=list)
    mass_cv: float = 0.0
    alive: bool = False
    self_sustaining: bool = False


@dataclass
class EpisodeResult:
    mass_trajectory: List[float] = field(default_factory=list)
    cumulative_return: float = 0.0
    final_mass_error: float = 0.0
    mean_mass_error: float = 0.0
    total_action_cost: float = 0.0
    self_org: Optional[SelfOrgMetrics] = None
    final_grid: Optional[object] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN agent on Lenia")
    parser.add_argument("run_dir", type=str, help="Path to the run directory")
    parser.add_argument("--model-step", type=int, default=None,
                        help="Model checkpoint step (default: latest)")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Episodes per (policy, ac, rt, param) combo")
    parser.add_argument("--no-intervention-steps", type=int, default=100,
                        help="Steps to run without actions for self-org detection")
    parser.add_argument("--debug", action="store_true",
                        help="Only evaluate on 5 param sets instead of all")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size for evaluation (default: from config)")
    return parser.parse_args()


def load_run(run_dir: str, model_step: Optional[int], device: torch.device):
    """Load config, model, automaton, and param sampler from a run directory."""
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    dtype = getattr(torch, cfg.dtype)

    # Create automaton
    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([cfg.lenia.R], device=device),
        m=torch.tensor([cfg.lenia.m], device=device),
        s=torch.tensor([cfg.lenia.s], device=device),
        betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
    )
    automaton = Lenia(board_size=tuple(cfg.lenia.board_size), params=params, device=device)

    # Find model checkpoint
    model_dir = os.path.join(run_dir, "models")
    if model_step is not None:
        model_path = os.path.join(model_dir, f"model_step_{model_step}.pth")
    else:
        checkpoints = sorted(
            [f for f in os.listdir(model_dir) if f.endswith(".pth")],
            key=lambda f: int(f.split("_")[-1].split(".")[0])
        )
        if not checkpoints:
            raise FileNotFoundError(f"No model checkpoints in {model_dir}")
        model_path = os.path.join(model_dir, checkpoints[-1])
        model_step = int(checkpoints[-1].split("_")[-1].split(".")[0])

    print(f"Loading model from {model_path}")

    # Create environment to infer conditioning_dim
    tmp_env = LeniaEnvTimev3(
        automaton, batch_size=1, max_steps=cfg.env.max_steps,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.get("return_params", False),
        dtype=dtype,
    )
    conditioning_dim = tmp_env.observation_space()["context_shape"][1]

    # Build model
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
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # Param sampler
    param_sampler = None
    if cfg.lenia.get("param_json_path") is not None:
        param_sampler = LeniaParamsSampler(
            cfg.lenia.param_json_path,
            filter_quad4_only=cfg.lenia.get("param_filter_quad4", True),
            R_override=cfg.lenia.get("param_R_override", None),
        )

    return cfg, model, automaton, param_sampler, model_step, dtype


def make_env(automaton, cfg, dtype, batch_size=None):
    """Create wrapped environment (no param_sampler — params set externally)."""
    bs = batch_size or cfg.env.num_envs
    base_env = LeniaEnvTimev3(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=bs,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.get("action_cost_changes", False),
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.get("return_params", False),
        dtype=dtype,
        sparse_reward=cfg.env.sparse_reward,
        negative_reward=cfg.env.negative_reward,
        no_time=cfg.env.get("no_time", False),
        param_sampler=None,  # We set params externally
    )
    wrapped = RecordEpisodeStats(base_env)
    if cfg.env.frame_stack > 1:
        wrapped = FrameStack(wrapped, k=cfg.env.frame_stack)
    return base_env, wrapped


def get_noop_action(cfg, device, batch_size):
    """Return the no-op action tensor (action_value=0.0 at position 0)."""
    action_values = list(cfg.env.action_value)
    noop_idx = None
    for i, v in enumerate(action_values):
        if abs(v) < 1e-6:
            noop_idx = i
            break
    if noop_idx is None:
        raise ValueError(f"No no-op action (value=0.0) found in action_value={action_values}")
    H, W = cfg.lenia.board_size
    noop_action = noop_idx * H * W  # position 0, doesn't matter since value is 0
    return torch.full((batch_size, 1), noop_action, device=device, dtype=torch.int64)


# ---------------------------------------------------------------------------
# Episode running
# ---------------------------------------------------------------------------

def set_params_for_index(automaton, sampler, param_idx, batch_size, device):
    """Set the automaton to use a specific param set (replicated across batch)."""
    p = sampler.params_list[param_idx]
    R_val = sampler.R_override if sampler.R_override is not None else p["k_size"] // 2
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1] * batch_size, dtype=torch.float32, device=device),
        R=torch.tensor([R_val] * batch_size, dtype=torch.float32, device=device),
        m=torch.tensor([p["mu"]] * batch_size, dtype=torch.float32, device=device),
        s=torch.tensor([p["sigma"]] * batch_size, dtype=torch.float32, device=device),
        betas=[torch.tensor(p["beta"], dtype=torch.float32, device=device) for _ in range(batch_size)],
    )
    automaton.update_params(params)


@torch.no_grad()
def run_episode(env, base_env, policy_fn, ac, rt, device):
    """Run one episode with a given policy, return EpisodeResult."""
    obs, _ = env.reset()

    # Override action cost and reward target
    base_env.action_cost.fill_(ac)
    base_env.reward_target.fill_(rt)
    obs["context"] = base_env._get_context()

    mass_trajectory = []
    total_action_cost = 0.0
    cumulative_reward = torch.zeros(base_env.batch_size, device=device)
    done = False

    while not done:
        actions = policy_fn(obs)
        next_obs, rewards, dones, infos = env.step(actions)
        cumulative_reward += rewards

        if "grid_sum" in infos:
            mass_trajectory.append(infos["grid_sum"].cpu().numpy().copy())
        if "reward" in infos and "action_cost" in infos["reward"]:
            total_action_cost += infos["reward"]["action_cost"].sum().item()

        obs = next_obs
        if dones.any():
            done = True

    # Get final return from wrapper
    cum_return = cumulative_reward.mean().item()

    # Compute mass errors
    mass_arr = np.array(mass_trajectory)  # (T, B)
    if mass_arr.size > 0:
        errors = np.abs(mass_arr - rt)
        final_mass_error = float(errors[-1].mean())
        mean_mass_error = float(errors.mean())
    else:
        final_mass_error = 0.0
        mean_mass_error = 0.0

    # Mean trajectory across batch
    mean_mass = mass_arr.mean(axis=1).tolist() if mass_arr.size > 0 else []

    return EpisodeResult(
        mass_trajectory=mean_mass,
        cumulative_return=cum_return,
        final_mass_error=final_mass_error,
        mean_mass_error=mean_mass_error,
        total_action_cost=total_action_cost / base_env.batch_size,
        final_grid=base_env.state.clone(),
    )


@torch.no_grad()
def run_self_org_check(automaton, final_grid, n_steps, record_frames=False):
    """Run automaton forward with no actions and measure stability.

    If record_frames=True, also returns a list of (H, W, C) numpy frames
    (first batch element only) for GIF creation.
    """
    grid = final_grid.clone()
    masses = []
    pixel_diffs = []
    frames = []
    prev_grid = grid.clone()

    if record_frames:
        frames.append(automaton.draw(grid, return_first=True))

    for _ in range(n_steps):
        grid = automaton.step(grid)
        grid = grid.clamp(0.0, 1.0)
        mass = grid.sum(dim=(1, 2, 3)).mean().item()
        masses.append(mass)

        diff = (grid - prev_grid).abs().mean().item()
        pixel_diffs.append(diff)
        prev_grid = grid.clone()

        if record_frames:
            frames.append(automaton.draw(grid, return_first=True))

    masses_arr = np.array(masses)
    mean_mass = masses_arr.mean()
    std_mass = masses_arr.std()
    cv = std_mass / (mean_mass + 1e-8)
    alive = mean_mass > 1.0
    self_sustaining = alive and cv < 0.1

    result = SelfOrgMetrics(
        continuation_mass=masses,
        continuation_pixel_diff=pixel_diffs,
        mass_cv=float(cv),
        alive=alive,
        self_sustaining=self_sustaining,
    )
    if record_frames:
        return result, frames
    return result


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def _save_continuation_gif(frames, path, fps=10):
    """Save list of (H, W, C) float frames as a GIF.

    Scalar/grayscale frames are mapped through the shared viridis palette
    so every eval GIF has a unified colormap.
    """
    from rlca.utils import viz_style

    uint8_frames = []
    for f in frames:
        f = np.asarray(f)
        if f.ndim == 3 and f.shape[-1] == 1:
            f = f[..., 0]
        if f.ndim == 2:
            rgb = viz_style.apply_state_cmap(np.clip(f, 0.0, 1.0))
        else:
            rgb = np.clip(f, 0, 1)
        uint8_frames.append((rgb * 255).astype(np.uint8))
    imageio.mimsave(path, uint8_frames, fps=fps, loop=0)


def collect_results(model, automaton, cfg, param_sampler, args, device, dtype, output_dir):
    """Run full evaluation grid and return structured results."""
    action_costs = list(cfg.training.eval_action_costs) if cfg.training.eval_action_costs else [0.0]
    reward_targets = list(cfg.training.eval_reward_targets) if cfg.training.get("eval_reward_targets") else [100.0]

    batch_size = args.batch_size or cfg.env.num_envs
    base_env, env = make_env(automaton, cfg, dtype, batch_size=batch_size)
    H, W = cfg.lenia.board_size

    # Policy functions
    def agent_policy(obs):
        q = model(obs).reshape(batch_size, -1)
        return torch.argmax(q, dim=1).unsqueeze(1)

    def random_policy(obs):
        return env.env.sample_action() if hasattr(env, 'env') else base_env.sample_action()

    noop_action = get_noop_action(cfg, device, batch_size)
    def noop_policy(obs):
        return noop_action

    policies = {"agent": agent_policy, "random": random_policy, "noop": noop_policy}

    # Determine param sets to evaluate
    if param_sampler is not None:
        n_params = len(param_sampler.params_list)
        if args.debug:
            # Pick evenly spaced indices
            param_indices = list(np.linspace(0, n_params - 1, min(5, n_params), dtype=int))
        else:
            param_indices = list(range(n_params))
        print(f"Evaluating {len(param_indices)} param sets (of {n_params} total)")
    else:
        param_indices = [None]

    results = {
        "action_costs": action_costs,
        "reward_targets": reward_targets,
        "param_indices": [int(i) if i is not None else None for i in param_indices],
        "episodes_per_setting": args.episodes,
        "model_step": args.model_step_used,
        "data": {},  # key: policy -> param_idx -> (ac, rt) -> list of episode dicts
        "self_org": {},  # key: policy -> param_idx -> (ac, rt) -> list of SelfOrgMetrics dicts
    }

    # Track self-org examples for GIF saving.
    # We want diverse examples: agent-sustaining, noop-sustaining, agent-decaying, noop-decaying
    # For each category, store up to N_EXAMPLES_PER_CATEGORY final grids + metadata.
    N_EXAMPLES = 3
    so_examples = {
        "agent_sustaining": [], "agent_decaying": [],
        "noop_sustaining": [], "noop_decaying": [],
    }

    total_combos = len(param_indices) * len(action_costs) * len(reward_targets)
    combo_idx = 0

    for pi in param_indices:
        pi_key = str(pi) if pi is not None else "default"

        if pi is not None:
            set_params_for_index(automaton, param_sampler, pi, batch_size, device)
            # Recreate env so it picks up new params in observation_space
            base_env, env = make_env(automaton, cfg, dtype, batch_size=batch_size)

        for ac in action_costs:
            for rt in reward_targets:
                combo_idx += 1
                print(f"  [{combo_idx}/{total_combos}] param={pi_key} ac={ac:.2f} rt={rt:.0f}")

                for policy_name, policy_fn in policies.items():
                    if policy_name not in results["data"]:
                        results["data"][policy_name] = {}
                        results["self_org"][policy_name] = {}
                    if pi_key not in results["data"][policy_name]:
                        results["data"][policy_name][pi_key] = {}
                        results["self_org"][policy_name][pi_key] = {}

                    key = f"{ac:.2f}_{rt:.0f}"
                    ep_results = []
                    so_results = []

                    for ep in range(args.episodes):
                        result = run_episode(env, base_env, policy_fn, ac, rt, device)

                        # Self-org check for agent and noop
                        if policy_name in ("agent", "noop") and result.final_grid is not None:
                            so = run_self_org_check(automaton, result.final_grid, args.no_intervention_steps)
                            result.self_org = so
                            so_results.append(asdict(so))

                            # Track candidate for GIF saving
                            bucket = f"{policy_name}_{'sustaining' if so.self_sustaining else 'decaying'}"
                            if len(so_examples[bucket]) < N_EXAMPLES:
                                so_examples[bucket].append({
                                    "policy": policy_name,
                                    "pi_key": pi_key,
                                    "ac": ac, "rt": rt, "ep": ep,
                                    "final_grid": result.final_grid.clone(),
                                    "self_sustaining": so.self_sustaining,
                                })

                        # Don't serialize the grid
                        result.final_grid = None
                        ep_results.append(asdict(result))

                    results["data"][policy_name][pi_key][key] = ep_results
                    if so_results:
                        results["self_org"][policy_name][pi_key][key] = so_results

    # --- Save self-org example GIFs ---
    gif_dir = os.path.join(output_dir, "self_org_examples")
    os.makedirs(gif_dir, exist_ok=True)
    saved_count = 0

    for bucket, examples in so_examples.items():
        for i, ex in enumerate(examples):
            # Need to set the right params on the automaton for this example
            if ex["pi_key"] != "default" and param_sampler is not None:
                set_params_for_index(automaton, param_sampler, int(ex["pi_key"]), batch_size, device)

            _, frames = run_self_org_check(
                automaton, ex["final_grid"], args.no_intervention_steps, record_frames=True
            )
            tag = "sustaining" if ex["self_sustaining"] else "decaying"
            fname = f"{ex['policy']}_p{ex['pi_key']}_ac{ex['ac']:.2f}_rt{ex['rt']:.0f}_ep{ex['ep']}_{tag}.gif"
            _save_continuation_gif(frames, os.path.join(gif_dir, fname))
            saved_count += 1

    print(f"  Saved {saved_count} self-org example GIFs to {gif_dir}")

    # --- Identify Turing-filtered (agent-created) examples ---
    # An agent-created pattern is one where agent sustains but noop doesn't for the same setting.
    # We find settings where agent has sustaining episodes and noop doesn't.
    turing_dir = os.path.join(output_dir, "self_org_agent_created")
    os.makedirs(turing_dir, exist_ok=True)
    turing_count = 0

    # Build lookup of noop sustaining rate per (pi_key, ac, rt)
    noop_so = results["self_org"].get("noop", {})
    agent_so = results["self_org"].get("agent", {})

    for pi_key in agent_so:
        for key in agent_so[pi_key]:
            agent_eps = agent_so[pi_key][key]
            noop_eps = noop_so.get(pi_key, {}).get(key, [])

            agent_rate = np.mean([e["self_sustaining"] for e in agent_eps]) if agent_eps else 0
            noop_rate = np.mean([e["self_sustaining"] for e in noop_eps]) if noop_eps else 0

            # Agent-created: agent sustains but noop mostly doesn't
            if agent_rate > 0.5 and noop_rate < 0.5 and turing_count < N_EXAMPLES:
                # Re-find an example with a saved grid from so_examples
                for ex in so_examples["agent_sustaining"]:
                    if ex["pi_key"] == pi_key and f"{ex['ac']:.2f}_{ex['rt']:.0f}" == key:
                        if param_sampler is not None and pi_key != "default":
                            set_params_for_index(automaton, param_sampler, int(pi_key), batch_size, device)
                        _, frames = run_self_org_check(
                            automaton, ex["final_grid"], args.no_intervention_steps, record_frames=True
                        )
                        fname = f"agent_created_p{pi_key}_{key}.gif"
                        _save_continuation_gif(frames, os.path.join(turing_dir, fname))
                        turing_count += 1
                        break

    if turing_count > 0:
        print(f"  Saved {turing_count} agent-created self-org GIFs to {turing_dir}")
    else:
        print(f"  No agent-created (Turing-filtered) self-org examples found")

    return results


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_metric(results, policy, metric, action_costs, reward_targets):
    """Build a 2D array (n_ac × n_rt) of mean values for a metric, averaged over param sets."""
    data = results["data"][policy]
    n_ac, n_rt = len(action_costs), len(reward_targets)
    grid = np.full((n_ac, n_rt), np.nan)

    for i, ac in enumerate(action_costs):
        for j, rt in enumerate(reward_targets):
            key = f"{ac:.2f}_{rt:.0f}"
            vals = []
            for pi_key in data:
                if key in data[pi_key]:
                    for ep in data[pi_key][key]:
                        vals.append(ep[metric])
            if vals:
                grid[i, j] = np.mean(vals)
    return grid


def aggregate_self_org(results, policy, action_costs, reward_targets):
    """Build 2D array of self-sustaining fraction."""
    so_data = results["self_org"].get(policy, {})
    n_ac, n_rt = len(action_costs), len(reward_targets)
    grid = np.full((n_ac, n_rt), np.nan)

    for i, ac in enumerate(action_costs):
        for j, rt in enumerate(reward_targets):
            key = f"{ac:.2f}_{rt:.0f}"
            flags = []
            for pi_key in so_data:
                if key in so_data[pi_key]:
                    for ep in so_data[pi_key][key]:
                        flags.append(ep["self_sustaining"])
            if flags:
                grid[i, j] = np.mean(flags)
    return grid


def aggregate_per_param(results, metric, action_costs, reward_targets):
    """Return dict: param_idx -> {policy -> mean metric} averaged over (ac, rt)."""
    per_param = {}
    for policy in results["data"]:
        for pi_key in results["data"][policy]:
            if pi_key not in per_param:
                per_param[pi_key] = {}
            vals = []
            for ac in action_costs:
                for rt in reward_targets:
                    key = f"{ac:.2f}_{rt:.0f}"
                    if key in results["data"][policy][pi_key]:
                        for ep in results["data"][policy][pi_key][key]:
                            vals.append(ep[metric])
            per_param[pi_key][policy] = np.mean(vals) if vals else np.nan
    return per_param


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _heatmap(ax, data, row_labels, col_labels, title, cmap="viridis", vmin=None, vmax=None, norm=None, fmt=".1f"):
    """Draw an annotated heatmap on ax."""
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax, norm=norm)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([f"{v:.0f}" for v in col_labels], fontsize=7, rotation=45)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([f"{v:.2f}" for v in row_labels], fontsize=7)
    ax.set_xlabel("Reward Target")
    ax.set_ylabel("Action Cost")
    ax.set_title(title, fontsize=10)

    # Annotate cells
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                color = "white" if abs(val - np.nanmin(data)) > 0.5 * (np.nanmax(data) - np.nanmin(data)) else "black"
                ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", fontsize=6, color=color)
    return im


def plot_performance_heatmaps(results, output_dir):
    """Fig 1: 2×3 grid of heatmaps (return and mass error for each policy)."""
    ac = results["action_costs"]
    rt = results["reward_targets"]

    fig, axes = plt.subplots(2, 3, figsize=(5 * 3, 4 * 2), constrained_layout=True)

    for col_idx, policy in enumerate(["agent", "random", "noop"]):
        # Row 0: return
        ret_grid = aggregate_metric(results, policy, "cumulative_return", ac, rt)
        _heatmap(axes[0, col_idx], ret_grid, ac, rt, f"{policy.capitalize()} — Mean Return", cmap="RdYlGn", fmt=".2f")

        # Row 1: mass error
        err_grid = aggregate_metric(results, policy, "final_mass_error", ac, rt)
        _heatmap(axes[1, col_idx], err_grid, ac, rt, f"{policy.capitalize()} — Mean Final Mass Error", cmap="RdYlGn_r", fmt=".1f")

    fig.suptitle("Performance Heatmaps", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(output_dir, "performance_heatmaps.png"), dpi=150)
    plt.close(fig)
    print("  Saved performance_heatmaps.png")


def plot_agent_advantage(results, output_dir):
    """Fig 2: agent advantage over random and noop."""
    ac = results["action_costs"]
    rt = results["reward_targets"]

    agent_ret = aggregate_metric(results, "agent", "cumulative_return", ac, rt)
    random_ret = aggregate_metric(results, "random", "cumulative_return", ac, rt)
    noop_ret = aggregate_metric(results, "noop", "cumulative_return", ac, rt)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax_idx, (baseline, baseline_name) in enumerate([(random_ret, "Random"), (noop_ret, "No-op")]):
        diff = agent_ret - baseline
        vmax = max(abs(np.nanmin(diff)), abs(np.nanmax(diff)), 0.01)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        _heatmap(axes[ax_idx], diff, ac, rt, f"Agent − {baseline_name}", cmap="RdBu", norm=norm, fmt=".2f")

    fig.suptitle("Agent Advantage (Return)", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(output_dir, "agent_advantage.png"), dpi=150)
    plt.close(fig)
    print("  Saved agent_advantage.png")


def plot_mass_trajectories(results, output_dir):
    """Fig 3: mass over time for representative (ac, rt) pairs."""
    ac_list = results["action_costs"]
    rt_list = results["reward_targets"]

    # Pick up to 4 representative (ac, rt) pairs: corners of the grid
    corners = []
    if len(ac_list) >= 1 and len(rt_list) >= 1:
        corners.append((ac_list[0], rt_list[0]))
    if len(ac_list) >= 1 and len(rt_list) >= 2:
        corners.append((ac_list[0], rt_list[-1]))
    if len(ac_list) >= 2 and len(rt_list) >= 1:
        corners.append((ac_list[-1], rt_list[0]))
    if len(ac_list) >= 2 and len(rt_list) >= 2:
        corners.append((ac_list[-1], rt_list[-1]))
    # Also add a middle point if grid is large enough
    if len(ac_list) >= 3 and len(rt_list) >= 3:
        corners.append((ac_list[len(ac_list) // 2], rt_list[len(rt_list) // 2]))

    n = len(corners)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), constrained_layout=True, squeeze=False)

    colors = {"agent": "tab:blue", "random": "tab:orange", "noop": "tab:gray"}

    for idx, (ac, rt) in enumerate(corners):
        ax = axes[idx // ncols, idx % ncols]
        key = f"{ac:.2f}_{rt:.0f}"

        for policy in ["agent", "random", "noop"]:
            all_traj = []
            for pi_key in results["data"].get(policy, {}):
                if key in results["data"][policy][pi_key]:
                    for ep in results["data"][policy][pi_key][key]:
                        all_traj.append(ep["mass_trajectory"])
            if not all_traj:
                continue

            # Pad to same length
            max_len = max(len(t) for t in all_traj)
            padded = np.full((len(all_traj), max_len), np.nan)
            for i, t in enumerate(all_traj):
                padded[i, :len(t)] = t

            mean = np.nanmean(padded, axis=0)
            std = np.nanstd(padded, axis=0)
            steps = np.arange(max_len)

            ax.plot(steps, mean, label=policy, color=colors[policy], linewidth=1.5)
            ax.fill_between(steps, mean - std, mean + std, color=colors[policy], alpha=0.15)

        ax.axhline(y=rt, color="red", linestyle="--", linewidth=1, alpha=0.7, label=f"target={rt:.0f}")
        ax.set_title(f"AC={ac:.2f}, RT={rt:.0f}", fontsize=10)
        ax.set_xlabel("Step")
        ax.set_ylabel("Grid Sum (Mass)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    fig.suptitle("Mass Trajectories", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(output_dir, "mass_trajectories.png"), dpi=150)
    plt.close(fig)
    print("  Saved mass_trajectories.png")


def plot_self_organization(results, output_dir):
    """Fig 4: self-organization analysis (2×2 grid)."""
    ac = results["action_costs"]
    rt = results["reward_targets"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    # Top-left: raw self-sustaining fraction for agent
    agent_so = aggregate_self_org(results, "agent", ac, rt)
    _heatmap(axes[0, 0], agent_so, ac, rt, "Agent — Self-Sustaining Fraction", cmap="YlOrRd", vmin=0, vmax=1, fmt=".2f")

    # Top-right: agent-created (Turing-filtered)
    noop_so = aggregate_self_org(results, "noop", ac, rt)
    agent_created = np.where(noop_so < 0.5, agent_so, 0.0)  # only count if noop doesn't sustain
    _heatmap(axes[0, 1], agent_created, ac, rt, "Agent-Created Self-Org (Turing-filtered)", cmap="YlOrRd", vmin=0, vmax=1, fmt=".2f")

    # Bottom-left: example continuation mass traces
    ax = axes[1, 0]
    _plot_example_continuations(results, ax, metric="continuation_mass", ylabel="Grid Sum")
    ax.set_title("Example Continuation (Mass)", fontsize=10)

    # Bottom-right: example pixel-diff traces
    ax = axes[1, 1]
    _plot_example_continuations(results, ax, metric="continuation_pixel_diff", ylabel="Mean Pixel Diff")
    ax.set_title("Example Continuation (Pixel Diff)", fontsize=10)

    fig.suptitle("Self-Organization Analysis", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(output_dir, "self_organization.png"), dpi=150)
    plt.close(fig)
    print("  Saved self_organization.png")


def _plot_example_continuations(results, ax, metric="continuation_mass", ylabel="Value"):
    """Plot a few example continuation traces on the given axis.

    Prioritizes showing diverse examples: sustaining agent, decaying agent,
    sustaining noop, decaying noop.
    """
    colors_cycle = plt.cm.tab10.colors

    # Collect candidate examples grouped by (policy, sustaining)
    candidates = {"agent_sustaining": [], "agent_decaying": [],
                  "noop_sustaining": [], "noop_decaying": []}

    for policy in ["agent", "noop"]:
        so_data = results["self_org"].get(policy, {})
        for pi_key in so_data:
            for key in so_data[pi_key]:
                for ep_so in so_data[pi_key][key]:
                    trace = ep_so.get(metric, [])
                    if not trace:
                        continue
                    bucket = f"{policy}_{'sustaining' if ep_so['self_sustaining'] else 'decaying'}"
                    candidates[bucket].append((policy, key, ep_so["self_sustaining"], trace))

    # Pick up to 2 from each bucket, prioritizing sustaining examples
    selected = []
    for bucket in ["agent_sustaining", "noop_sustaining", "agent_decaying", "noop_decaying"]:
        for item in candidates[bucket][:2]:
            if len(selected) < 6:
                selected.append(item)

    for idx, (policy, key, sustaining, trace) in enumerate(selected):
        label = f"{policy} {key} {'sustaining' if sustaining else 'decaying'}"
        linestyle = "-" if sustaining else "--"
        ax.plot(trace, label=label, color=colors_cycle[idx % len(colors_cycle)],
                linewidth=1.2, alpha=0.8, linestyle=linestyle)

    ax.set_xlabel("No-Intervention Step")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)


def plot_per_param_breakdown(results, output_dir):
    """Fig 5: per-param performance breakdown (bar chart)."""
    ac = results["action_costs"]
    rt = results["reward_targets"]
    param_indices = results["param_indices"]

    if param_indices == [None] or len(param_indices) <= 1:
        return  # No multi-param to plot

    per_param = aggregate_per_param(results, "final_mass_error", ac, rt)

    # Sort by agent performance
    sorted_params = sorted(per_param.keys(), key=lambda k: per_param[k].get("agent", float("inf")))

    agent_vals = [per_param[k].get("agent", np.nan) for k in sorted_params]
    random_vals = [per_param[k].get("random", np.nan) for k in sorted_params]
    noop_vals = [per_param[k].get("noop", np.nan) for k in sorted_params]

    x = np.arange(len(sorted_params))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(10, len(sorted_params) * 0.8), 5), constrained_layout=True)
    ax.bar(x - width, agent_vals, width, label="Agent", color="tab:blue", alpha=0.8)
    ax.bar(x, random_vals, width, label="Random", color="tab:orange", alpha=0.8)
    ax.bar(x + width, noop_vals, width, label="No-op", color="tab:gray", alpha=0.8)

    ax.set_xlabel("Param Set Index (sorted by agent performance)")
    ax.set_ylabel("Mean Final Mass Error")
    ax.set_title("Per-Param Performance Breakdown", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_params, fontsize=7, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    fig.savefig(os.path.join(output_dir, "per_param_breakdown.png"), dpi=150)
    plt.close(fig)
    print("  Saved per_param_breakdown.png")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def write_summary(results, output_dir):
    """Write a human-readable summary."""
    ac = results["action_costs"]
    rt = results["reward_targets"]
    lines = []
    lines.append(f"Evaluation Summary (model step {results['model_step']})")
    lines.append(f"{'=' * 60}")
    lines.append(f"Episodes per setting: {results['episodes_per_setting']}")
    lines.append(f"Action costs: {ac}")
    lines.append(f"Reward targets: {rt}")
    lines.append(f"Param sets evaluated: {len(results['param_indices'])}")
    lines.append("")

    for policy in ["agent", "random", "noop"]:
        ret_grid = aggregate_metric(results, policy, "cumulative_return", ac, rt)
        err_grid = aggregate_metric(results, policy, "final_mass_error", ac, rt)
        lines.append(f"{policy.upper()}:")
        lines.append(f"  Mean return:      {np.nanmean(ret_grid):.3f}")
        lines.append(f"  Mean mass error:  {np.nanmean(err_grid):.1f}")
        lines.append("")

    # Advantage
    agent_ret = aggregate_metric(results, "agent", "cumulative_return", ac, rt)
    random_ret = aggregate_metric(results, "random", "cumulative_return", ac, rt)
    noop_ret = aggregate_metric(results, "noop", "cumulative_return", ac, rt)
    lines.append(f"Agent advantage over random (return): {np.nanmean(agent_ret - random_ret):+.3f}")
    lines.append(f"Agent advantage over noop (return):   {np.nanmean(agent_ret - noop_ret):+.3f}")
    lines.append("")

    # Self-org
    agent_so = aggregate_self_org(results, "agent", ac, rt)
    noop_so = aggregate_self_org(results, "noop", ac, rt)
    lines.append(f"Agent self-sustaining rate: {np.nanmean(agent_so):.1%}")
    lines.append(f"Noop self-sustaining rate:  {np.nanmean(noop_so):.1%}")
    agent_created = np.where(noop_so < 0.5, agent_so, 0.0)
    lines.append(f"Agent-created self-org rate (Turing-filtered): {np.nanmean(agent_created):.1%}")

    summary = "\n".join(lines)
    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write(summary)
    print(f"\n{summary}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading run from {args.run_dir}")
    cfg, model, automaton, param_sampler, model_step, dtype = load_run(args.run_dir, args.model_step, device)
    args.model_step_used = model_step

    output_dir = os.path.join(args.run_dir, "evaluation")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Collecting results...")
    results = collect_results(model, automaton, cfg, param_sampler, args, device, dtype, output_dir)

    # Save raw results
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved raw results to {results_path}")

    # Generate figures
    print("Generating figures...")
    plot_performance_heatmaps(results, output_dir)
    plot_agent_advantage(results, output_dir)
    plot_mass_trajectories(results, output_dir)
    plot_self_organization(results, output_dir)
    plot_per_param_breakdown(results, output_dir)

    # Write summary
    write_summary(results, output_dir)

    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
