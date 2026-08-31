"""
Double-DQN training script for LeniaSteeringEnv.
"""

import argparse
import glob as globmod
import os
import random
import time
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from rlca.automata import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_steering import LeniaSteeringEnv
from rlca.environment.utils.wrappers import (
    FrameStack,
    RecordEpisodeStats,
    RecordVideoWrapper,
)
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.train.utils.replay_buffer import DictReplayBuffer
from rlca.utils import paths

# Default configuration - can be overridden by YAML file and CLI args
DEFAULT_CONFIG = {
    "exp_name": "steering",
    "seed": 1,
    "torch_deterministic": False,
    "cuda": True,
    "dtype": "float32",
    "use_wandb": True,
    "wandb_mode": "online",
    "wandb_project_name": "dqn_lenia_steering",
    "wandb_entity": None,
    "wandb_group": "1",
    "save_model": True,
    "output_dir": None,
    "lenia": {
        "board_size": [115, 115],
        "dt": 0.1,
        "R": 18.0,
        "m": 0.135,
        "s": 0.009,
        "betas": [1.0, 0.5, 0.4],
        "soliton_data_dir": str(
            paths.DATA_DIR / "solitons_R18"
        ),  # path to directory of .npz soliton files
        "holdout_solitons": None,  # optional list of soliton .npz stems to hold out from training
    },
    "env": {
        "max_steps": 200,
        "num_envs": 8,
        "action_radius": 7,
        "action_value": [0.3, -0.3, 0.0],
        "action_cost_range": [0.0, 5.0],
        "action_cost_changes": False,
        "window_size": 4,
        "mass_penalty_weight": 0.2,
        "biased_sample": True,
        "frame_stack": 4,
        "allowed_quadrants": None,  # optional list from {TL,TR,BL,BR}; None = full circle
    },
    "model": {
        "encoder_channels": [16, 32, 64],
        "conditioning_dim": 3,  # this should be inferred from the environment
        "bottleneck_channels": 128,
        "film_simple": False,
        "film_dim": 64,
    },
    "training": {
        "total_timesteps": 1000000,
        "learning_rate": 0.000103,
        "buffer_size": 40000,
        "buffer_device": "cpu",
        "gamma": 0.956,
        "tau": 0.841,
        "target_network_frequency": 4000,
        "batch_size": 128,
        "start_e": 1.0,
        "end_e": 0.01,
        "exploration_fraction": 0.3,
        "learning_starts": 10000,
        "train_frequency": 8,
        "eval_frequency": 50000,
        "eval_action_costs": None,  # if none, the eval costs are np.linspace(action_cost_range[0], action_cost_range[1], 5)
        "max_grad_norm": 10.0,
    },
}


def evaluate(
    q_network,
    automaton,
    cfg,
    device,
    dtype,
    global_step,
    writer,
    run_dir: str,
    param_sampler=None,
):
    """
    Evaluate the trained agent on different action costs.

    Since direction is random per episode, we run multiple episodes
    per action cost and report statistics.
    """
    print(f"Evaluating at step {global_step}...")
    q_network.eval()

    eval_video_folder = os.path.join(run_dir, "videos", "eval")
    os.makedirs(eval_video_folder, exist_ok=True)

    if cfg.training.eval_action_costs is not None:
        action_costs = list(cfg.training.eval_action_costs)
    else:
        action_costs = np.linspace(
            cfg.env.action_cost_range[0], cfg.env.action_cost_range[1], 5
        )
        action_costs = [float(x) for x in action_costs]
    n_eval_episodes = 1  # Episodes per action cost setting

    # Create eval environment (mirrors training distribution: same allowed
    # quadrants and same param_sampler split)
    allowed_quadrants = (
        OmegaConf.to_container(cfg.env.allowed_quadrants, resolve=True)
        if cfg.env.get("allowed_quadrants") is not None
        else None
    )
    base_env = LeniaSteeringEnv(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=cfg.env.num_envs,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        window_size=cfg.env.window_size,
        mass_penalty_weight=cfg.env.mass_penalty_weight,
        dtype=dtype,
        param_sampler=param_sampler,
        biased_sample=cfg.env.biased_sample,
        allowed_quadrants=allowed_quadrants,
    )

    eval_env = RecordEpisodeStats(base_env)

    wandb_run = None
    if cfg.use_wandb:
        import wandb

        wandb_run = wandb

    video_wrapper = RecordVideoWrapper(
        eval_env, video_folder=eval_video_folder, rec_freq=1, wandb_run=wandb_run
    )

    if cfg.env.frame_stack > 1:
        eval_env = FrameStack(video_wrapper, k=cfg.env.frame_stack)
    else:
        eval_env = video_wrapper

    rows, cols = cfg.lenia.board_size
    grid_size = rows * cols

    # Prepare figures
    n_cols = len(action_costs)
    fig_returns, axes_returns = plt.subplots(
        1, n_cols, figsize=(5 * n_cols, 4), constrained_layout=True
    )
    fig_velocity, axes_velocity = plt.subplots(
        1, n_cols, figsize=(5 * n_cols, 4), constrained_layout=True
    )
    fig_mass, axes_mass = plt.subplots(
        1, n_cols, figsize=(5 * n_cols, 4), constrained_layout=True
    )

    if n_cols == 1:
        axes_returns = [axes_returns]
        axes_velocity = [axes_velocity]
        axes_mass = [axes_mass]

    for c_idx, ac in enumerate(action_costs):
        all_returns = []
        all_velocities = []
        all_mass_penalties = []

        for ep in range(n_eval_episodes):
            obs, _ = eval_env.reset()

            # Override action cost
            base_env.action_cost.fill_(ac)
            obs["context"] = base_env._get_context()

            # Set video filename
            filename = f"eval_step_{global_step}_ac_{ac}_ep_{ep}.gif"
            video_wrapper.set_file_name(filename)

            done = False
            episode_returns = []
            episode_velocities = []
            episode_mass_penalties = []
            episode_infos = []  # Collect full infos for reward component plotting

            while not done:
                with torch.no_grad():
                    q_values = q_network(obs)
                    q_values = q_values.reshape(cfg.env.num_envs, -1)
                    actions = torch.argmax(q_values, dim=1).unsqueeze(1)

                next_obs, rewards, dones, infos = eval_env.step(actions)
                obs = next_obs

                if "return" in infos:
                    episode_returns.append(infos["return"].clone())

                # Track velocity reward component
                if "reward" in infos and "velocity" in infos["reward"]:
                    episode_velocities.append(infos["reward"]["velocity"].clone())

                # Track mass penalty component
                if "reward" in infos and "mass_penalty" in infos["reward"]:
                    episode_mass_penalties.append(
                        infos["reward"]["mass_penalty"].clone()
                    )

                # Detach tensors for reward component plotting
                episode_infos.append(
                    {
                        "reward": {
                            k: v.detach().cpu() if torch.is_tensor(v) else v
                            for k, v in infos["reward"].items()
                        },
                        "current_mass": infos["current_mass"].detach().cpu()
                        if "current_mass" in infos
                        else None,
                        "target_mass": infos["target_mass"].detach().cpu()
                        if "target_mass" in infos
                        else None,
                    }
                )

                if dones.any():
                    done = True

            if episode_returns:
                all_returns.append(torch.stack(episode_returns).cpu().numpy())
            if episode_velocities:
                all_velocities.append(torch.stack(episode_velocities).cpu().numpy())
            if episode_mass_penalties:
                all_mass_penalties.append(
                    torch.stack(episode_mass_penalties).cpu().numpy()
                )

            # Plot per-episode reward breakdown (first batch element)
            if episode_infos:
                comp_path = os.path.join(
                    eval_video_folder,
                    f"reward_components_step_{global_step}_ac_{ac}_ep_{ep}.png",
                )
                fig_comp = plot_episode_reward_components(
                    episode_infos,
                    batch_idx=0,
                    title_prefix=f"Step {global_step}, AC={ac}, Ep {ep} — ",
                    save_path=comp_path,
                )
                if cfg.use_wandb:
                    import wandb

                    wandb.log(
                        {
                            f"eval/reward_components_ac{ac}_ep{ep}": wandb.Image(
                                fig_comp
                            ),
                        },
                        step=global_step,
                    )
                plt.close(fig_comp)

        # Log final return
        if "final_info" in infos:
            avg_final_return = infos["final_info"]["episode"]["r"].mean().item()
            writer.add_scalar(f"eval/return_ac{ac}", avg_final_return, global_step)

        # Plot returns
        if all_returns:
            returns_arr = np.stack(all_returns)  # (n_episodes, T, B)
            mean_over_batch = returns_arr.mean(axis=2)  # (n_episodes, T)
            mean_returns = mean_over_batch.mean(axis=0)
            std_returns = mean_over_batch.std(axis=0)
            steps = np.arange(len(mean_returns))

            ax = axes_returns[c_idx]
            ax.plot(steps, mean_returns, label="Mean Return", color="blue")
            ax.fill_between(
                steps,
                mean_returns - std_returns,
                mean_returns + std_returns,
                color="blue",
                alpha=0.2,
            )
            ax.set_title(f"AC={ac}")
            ax.set_xlabel("Timestep")
            if c_idx == 0:
                ax.set_ylabel("Return")
            ax.grid(True, alpha=0.3)

        # Plot velocities
        if all_velocities:
            vel_arr = np.stack(all_velocities)  # (n_episodes, T, B)
            mean_over_batch = vel_arr.mean(axis=2)
            mean_vel = mean_over_batch.mean(axis=0)
            std_vel = mean_over_batch.std(axis=0)
            steps = np.arange(len(mean_vel))

            ax = axes_velocity[c_idx]
            ax.plot(steps, mean_vel, label="Mean Velocity Reward", color="green")
            ax.fill_between(
                steps, mean_vel - std_vel, mean_vel + std_vel, color="green", alpha=0.2
            )
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
            ax.set_title(f"AC={ac}")
            ax.set_xlabel("Timestep")
            if c_idx == 0:
                ax.set_ylabel("Velocity Reward")
            ax.grid(True, alpha=0.3)

        # Plot mass penalties
        if all_mass_penalties:
            mass_arr = np.stack(all_mass_penalties)  # (n_episodes, T, B)
            mean_over_batch = mass_arr.mean(axis=2)
            mean_mass = mean_over_batch.mean(axis=0)
            std_mass = mean_over_batch.std(axis=0)
            steps = np.arange(len(mean_mass))

            ax = axes_mass[c_idx]
            ax.plot(steps, mean_mass, label="Mean Mass Penalty", color="red")
            ax.fill_between(
                steps,
                mean_mass - std_mass,
                mean_mass + std_mass,
                color="red",
                alpha=0.2,
            )
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
            ax.set_title(f"AC={ac}")
            ax.set_xlabel("Timestep")
            if c_idx == 0:
                ax.set_ylabel("Mass Penalty")
            ax.grid(True, alpha=0.3)

    # Save model
    if cfg.save_model:
        model_dir = os.path.join(run_dir, "models")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"model_step_{global_step}.pth")
        torch.save(q_network.state_dict(), model_path)
        print(f"Model saved to {model_path}")

    # Log figures to WandB
    if cfg.use_wandb:
        import wandb

        wandb.log(
            {
                "eval/returns_over_time": wandb.Image(fig_returns),
                "eval/velocity_reward_over_time": wandb.Image(fig_velocity),
                "eval/mass_penalty_over_time": wandb.Image(fig_mass),
            },
            step=global_step,
        )

    plt.close(fig_returns)
    plt.close(fig_velocity)
    plt.close(fig_mass)
    q_network.train()


def plot_episode_reward_components(
    infos_list, batch_idx=0, title_prefix="", save_path=None
):
    """
    Plot per-step reward components for one episode (batch_idx) from the
    per-timestep info dicts returned by env.step(). Returns the Figure.
    """
    velocities, mass_penalties, action_costs, totals = [], [], [], []
    cos_sims, masses, target_masses = [], [], []

    for info in infos_list:
        r = info["reward"]
        velocities.append(r["velocity"][batch_idx].item())
        mass_penalties.append(r["mass_penalty"][batch_idx].item())
        action_costs.append(r["action_cost"][batch_idx].item())
        totals.append(r["total"][batch_idx].item())

        if "cos_sim" in r:
            cos_sims.append(r["cos_sim"][batch_idx].item())
        if "current_mass" in info:
            masses.append(info["current_mass"][batch_idx].item())
        if "target_mass" in info:
            target_masses.append(info["target_mass"][batch_idx].item())

    steps = np.arange(len(velocities))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(f"{title_prefix}Reward Components (batch {batch_idx})", fontsize=14)

    # --- Top-left: stacked reward components ---
    ax = axes[0, 0]
    ax.plot(steps, velocities, label="Velocity", color="green", linewidth=1.5)
    ax.plot(steps, mass_penalties, label="Mass Penalty", color="red", linewidth=1.5)
    neg_ac = [-c for c in action_costs]
    ax.plot(steps, neg_ac, label="-Action Cost", color="orange", linewidth=1.5)
    ax.plot(steps, totals, label="Total", color="blue", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.set_title("All Components")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Top-right: cumulative reward ---
    ax = axes[0, 1]
    cum_total = np.cumsum(totals)
    cum_vel = np.cumsum(velocities)
    cum_mass = np.cumsum(mass_penalties)
    cum_ac = np.cumsum(neg_ac)
    ax.plot(steps, cum_total, label="Cumulative Total", color="blue", linewidth=2)
    ax.plot(steps, cum_vel, label="Cumulative Velocity", color="green", linewidth=1.5)
    ax.plot(steps, cum_mass, label="Cumulative Mass Pen.", color="red", linewidth=1.5)
    ax.plot(steps, cum_ac, label="Cumulative -AC", color="orange", linewidth=1.5)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title("Cumulative Returns")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Bottom-left: cosine similarity ---
    ax = axes[1, 0]
    if cos_sims:
        ax.plot(steps, cos_sims, color="purple", linewidth=1.5)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.axhline(1.0, color="green", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.axhline(-1.0, color="red", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title("Cosine Similarity (movement vs target)")
    else:
        ax.set_title("Cosine Similarity (not available)")
    ax.set_xlabel("Step")
    ax.set_ylabel("cos(θ)")
    ax.grid(True, alpha=0.3)

    # --- Bottom-right: mass over time ---
    ax = axes[1, 1]
    if masses:
        ax.plot(steps, masses, label="Current Mass", color="blue", linewidth=1.5)
        if target_masses:
            ax.axhline(
                target_masses[0],
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"Target ({target_masses[0]:.1f})",
            )
        ax.set_title("Mass Over Time")
        ax.legend(fontsize=8)
    else:
        ax.set_title("Mass (not available)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mass")
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Reward component plot saved to {save_path}")

    return fig


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


def train(cfg) -> dict:
    """Train Double-DQN agent on LeniaSteeringEnv; returns dict with
    'avg_return' and 'final_avg_return'."""
    import randomname

    random_tag = randomname.get_name()
    run_name = f"dqn_lenia_steering__{cfg.exp_name}__{random_tag}"
    base_output_dir = cfg.output_dir or str(paths.RUNS_DIR)
    run_dir = os.path.join(base_output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Experiment outputs will be saved to: {run_dir}")

    # Create subdirectories
    model_dir = os.path.join(run_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    # Save resolved config to run directory
    OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))

    # Archive source files for reproducibility
    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    source_zip_path = os.path.join(run_dir, "source.zip")
    with zipfile.ZipFile(source_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for pattern in ["rlca/**/*.py", "rlca/configs/**/*.yaml", "pyproject.toml"]:
            for filepath in globmod.glob(
                os.path.join(project_root, pattern), recursive=True
            ):
                arcname = os.path.relpath(filepath, project_root)
                zf.write(filepath, arcname)
    print(f"Source archive saved to {source_zip_path}")

    if cfg.use_wandb:
        import wandb

        wandb_run = wandb.init(
            mode=cfg.wandb_mode,
            project=cfg.wandb_project_name,
            entity=cfg.wandb_entity,
            sync_tensorboard=True,
            config=OmegaConf.to_container(cfg, resolve=True),
            name=run_name,
            group=cfg.wandb_group,
            save_code=True,
            reinit="finish_previous",
            dir=run_dir,
        )

    writer = SummaryWriter(f"{run_dir}/tensorboard")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % (
            "\n".join(
                [
                    f"|{key}|{value}|"
                    for key, value in OmegaConf.to_container(cfg, resolve=True).items()
                ]
            )
        ),
    )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")
    dtype = getattr(torch, cfg.dtype)

    # Create soliton sampler if data directory is provided
    param_sampler = None
    if cfg.lenia.soliton_data_dir is not None:
        from rlca.utils.soliton_param_sampler import SolitonParamSampler

        holdout = (
            OmegaConf.to_container(cfg.lenia.holdout_solitons, resolve=True)
            if cfg.lenia.get("holdout_solitons") is not None
            else None
        )
        param_sampler = SolitonParamSampler(
            data_dir=cfg.lenia.soliton_data_dir,
            holdout_names=holdout,
            mode="train",
        )

    # Create Lenia automaton (placeholder params; overwritten by sampler at each reset)
    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([cfg.lenia.R], device=device),
        m=torch.tensor([cfg.lenia.m], device=device),
        s=torch.tensor([cfg.lenia.s], device=device),
        betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
    )
    automaton = Lenia(
        board_size=tuple(cfg.lenia.board_size), params=params, device=device
    )

    # Create environment
    allowed_quadrants = (
        OmegaConf.to_container(cfg.env.allowed_quadrants, resolve=True)
        if cfg.env.get("allowed_quadrants") is not None
        else None
    )
    envs = LeniaSteeringEnv(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=cfg.env.num_envs,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        window_size=cfg.env.window_size,
        mass_penalty_weight=cfg.env.mass_penalty_weight,
        dtype=dtype,
        param_sampler=param_sampler,
        biased_sample=cfg.env.biased_sample,
        allowed_quadrants=allowed_quadrants,
    )

    # Get context dimension from environment before wrapping
    obs_space = envs.observation_space()
    conditioning_dim = obs_space["context_shape"][1]
    print(f"Inferred conditioning_dim from environment: {conditioning_dim}")

    envs = RecordEpisodeStats(envs)
    envs = RecordVideoWrapper(envs, video_folder=f"{run_dir}/videos", rec_freq=3)
    if cfg.env.frame_stack > 1:
        envs = FrameStack(envs, k=cfg.env.frame_stack)

    # Create Q-network and target network
    q_network = ConditionedUnet(
        input_channels=envs.observation_space()["shape"][1],
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)

    target_network = ConditionedUnet(
        input_channels=envs.observation_space()["shape"][1],
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)

    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
    target_network.requires_grad = False

    print(f"Number of parameters: {sum(p.numel() for p in q_network.parameters()):,}")

    if torch.cuda.device_count() > 1 and cfg.cuda:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        q_network = nn.DataParallel(q_network)
        target_network = nn.DataParallel(target_network)

    optimizer = optim.AdamW(q_network.parameters(), lr=cfg.training.learning_rate)

    # Replay buffer
    if cfg.training.buffer_size > 50000 or cfg.training.buffer_device == "cpu":
        rb_device = torch.device("cpu")
    else:
        rb_device = device
    print(f"Replay buffer on: {rb_device}")

    rb_obs_shapes = {
        "state": envs.observation_space()["shape"][1:],
        "context": (conditioning_dim,),
    }
    rb_action_shape = envs.action_space()["shape"][1:]

    rb = DictReplayBuffer(
        cfg.training.buffer_size,
        rb_obs_shapes,
        rb_action_shape,
        device=rb_device,
        dtype=dtype,
    )

    start_time = time.time()
    training_start_time = None
    episodic_returns = []

    obs, _ = envs.reset()

    for global_step in range(0, cfg.training.total_timesteps, cfg.env.num_envs):
        if global_step % (100 * cfg.env.num_envs) == 0:
            print(f"global_step: {global_step}")

        # Evaluation
        if global_step > 0 and global_step % cfg.training.eval_frequency == 0:
            evaluate(
                q_network,
                automaton,
                cfg,
                device,
                dtype,
                global_step,
                writer,
                run_dir,
                param_sampler=param_sampler,
            )

        # Epsilon-greedy action selection
        epsilon = linear_schedule(
            cfg.training.start_e,
            cfg.training.end_e,
            cfg.training.exploration_fraction * cfg.training.total_timesteps,
            global_step,
        )

        if random.random() < epsilon:
            actions = envs.sample_action()
        else:
            with torch.no_grad():
                q_values = q_network(obs)

            # Log obs and q-values periodically
            if cfg.use_wandb and global_step % (49 * cfg.env.num_envs) == 0:
                obs_img = obs["state"][0, 0].cpu().numpy()
                q_img = q_values[0, 0].cpu().numpy()

                fig, axes = plt.subplots(1, 2, figsize=(8, 4))
                im_obs = axes[0].imshow(obs_img, vmin=0.0, vmax=1.0, cmap="viridis")
                axes[0].set_title(f"Obs @ step {global_step}")
                axes[0].axis("off")
                fig.colorbar(im_obs, ax=axes[0])

                im_q = axes[1].imshow(q_img, cmap="coolwarm")
                axes[1].set_title(f"Q-values @ step {global_step}")
                axes[1].axis("off")
                fig.colorbar(im_q, ax=axes[1])

                wandb.log({"debug/obs_q_values": wandb.Image(fig)}, step=global_step)
                plt.close(fig)

            q_values = q_values.reshape(cfg.env.num_envs, -1)
            actions = torch.argmax(q_values, dim=1).unsqueeze(1)

        next_obs, rewards, dones, infos = envs.step(actions)
        rb.add(obs, next_obs, actions, rewards, dones, infos)

        if dones.any():
            obs, _ = envs.reset()
        else:
            obs = next_obs

        if "final_info" in infos:
            ep_return = infos["final_info"]["episode"]["r"].mean().item()
            episodic_returns.append(ep_return)
            writer.add_scalar("charts/epsilon", epsilon, global_step)
            writer.add_scalar("charts/episodic_return", ep_return, global_step)
            writer.add_scalar(
                "charts/episodic_length",
                infos["final_info"]["episode"]["l"] / cfg.env.num_envs,
                global_step,
            )

        # Training
        if global_step > cfg.training.learning_starts:
            if training_start_time is None:
                training_start_time = time.time()
                training_start_step = global_step

            if global_step % cfg.training.train_frequency == 0:
                data = rb.sample(cfg.training.batch_size)

                # Move data to device
                data["obs"]["state"] = data["obs"]["state"].to(device)
                data["obs"]["context"] = data["obs"]["context"].to(device)
                data["next_obs"]["state"] = data["next_obs"]["state"].to(device)
                data["next_obs"]["context"] = data["next_obs"]["context"].to(device)
                data["action"] = data["action"].to(device)
                data["reward"] = data["reward"].to(device)
                data["done"] = data["done"].to(device)

                with torch.no_grad():
                    # Double DQN: online network selects, target network evaluates
                    next_q_online = q_network(data["next_obs"]).reshape(
                        cfg.training.batch_size, -1
                    )
                    best_actions = next_q_online.argmax(dim=1, keepdim=True)
                    target_q = target_network(data["next_obs"]).reshape(
                        cfg.training.batch_size, -1
                    )
                    target_max = target_q.gather(1, best_actions).squeeze(1)
                    td_target = data[
                        "reward"
                    ].flatten() + cfg.training.gamma * target_max * (
                        1 - data["done"].flatten()
                    )

                old_q = q_network(data["obs"])
                old_val = (
                    old_q.reshape(cfg.training.batch_size, -1)
                    .gather(1, data["action"].to(dtype=torch.int64))
                    .squeeze()
                )
                loss = F.mse_loss(td_target, old_val)

                if global_step % 1000 == 0:
                    writer.add_scalar("losses/td_loss", loss, global_step)
                    writer.add_scalar(
                        "losses/q_values", old_val.mean().item(), global_step
                    )
                    writer.add_scalar("losses/epsilon", epsilon, global_step)
                    writer.add_scalar(
                        "charts/SPS",
                        int(
                            (global_step - training_start_step)
                            / (time.time() - training_start_time + 1e-9)
                        ),
                        global_step,
                    )

                optimizer.zero_grad()
                loss.backward()
                if cfg.training.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        q_network.parameters(), cfg.training.max_grad_norm
                    )
                optimizer.step()

            # Update target network
            if global_step % cfg.training.target_network_frequency == 0:
                for target_param, q_param in zip(
                    target_network.parameters(), q_network.parameters()
                ):
                    target_param.data.copy_(
                        cfg.training.tau * q_param.data
                        + (1.0 - cfg.training.tau) * target_param.data
                    )

    writer.close()
    if cfg.use_wandb:
        wandb.finish()

    torch.cuda.empty_cache()

    avg_return = float(np.mean(episodic_returns)) if episodic_returns else 0.0
    final_avg_return = (
        float(np.mean(episodic_returns[-100:])) if episodic_returns else 0.0
    )

    return {
        "avg_return": avg_return,
        "final_avg_return": final_avg_return,
    }


if __name__ == "__main__":
    print("Starting DQN training for Lenia Steering Environment...")

    parser = argparse.ArgumentParser(description="Train DQN on LeniaSteeringEnv")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (optional, uses defaults if not provided)",
    )
    args, unknown = parser.parse_known_args()

    # Start with defaults
    cfg = OmegaConf.create(DEFAULT_CONFIG)

    # Merge YAML config if provided
    if args.config and os.path.exists(args.config):
        print(f"Loading config from {args.config}")
        file_cfg = OmegaConf.load(args.config)
        cfg = OmegaConf.merge(cfg, file_cfg)
    elif args.config:
        print(f"Config file {args.config} not found, using defaults")

    # Merge CLI overrides (e.g., python train.py training.learning_rate=0.001)
    if unknown:
        cli_cfg = OmegaConf.from_cli(unknown)
        cfg = OmegaConf.merge(cfg, cli_cfg)
        print(f"Applied CLI overrides: {cli_cfg}")

    metrics = train(cfg)
    print(f"Training complete: {metrics}")
