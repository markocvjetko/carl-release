"""
Double-DQN training script for LeniaMassEnv.
"""

import argparse
import glob as globmod
import os
import random
import time
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import randomname
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from rlca.automata import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_mass import LeniaMassEnv
from rlca.environment.utils.wrappers import (
    FrameStack,
    RecordEpisodeStats,
    RecordVideoWrapper,
)
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.train.utils.replay_buffer import DictReplayBuffer
from rlca.utils import paths
from rlca.utils.lenia_param_sampler import LeniaParamsSampler

# Default configuration - can be overridden by YAML file and CLI args
DEFAULT_CONFIG = {
    "exp_name": "cont_negative_no_time",
    "seed": 1,
    "torch_deterministic": False,
    "cuda": True,
    "dtype": "float32",
    "use_wandb": True,
    "wandb_mode": "offline",
    "wandb_project_name": "dqn_lenia_mass",
    "wandb_entity": None,
    "wandb_group": "1",
    "save_model": True,
    "record_train_video": False,
    "output_dir": None,
    "lenia": {
        "board_size": [64, 64],
        "dt": 0.1,
        "R": 8.0,
        "m": 0.1,
        "s": 0.009,
        "betas": [1.0],
        "param_json_path": str(paths.DATA_DIR / "lenia_params_diverse.json"),
        "param_R_override": 10.0,  # If set, override R for all sampled params (e.g. 10)
        "param_filter_quad4": True,  # Filter to only quad4 kernel params
    },
    "env": {
        "max_steps": 150,
        "num_envs": 8,
        "action_radius": 5,
        "action_value": [0.3, -0.3, 0.0],
        "action_cost_range": [0.0, 0.2],
        "action_cost_changes": False,
        "reward_target_range": [[0, 200]],
        "return_params": True,
        "frame_stack": 4,
        "sparse_reward": False,
        "negative_reward": True,
        "no_time": False,
    },
    "model": {
        "encoder_channels": [16, 32, 64],
        "conditioning_dim": 3,  # this should be inferred from the environment
        "bottleneck_channels": 128,
        "film_simple": False,
        "film_dim": 64,
    },
    "training": {
        "total_timesteps": 600001,
        "learning_rate": 0.0005,
        "buffer_size": 40000,
        "buffer_device": "cuda",
        "gamma": 0.99,
        "tau": 0.8,
        "target_network_frequency": 8000,
        "batch_size": 64,
        "start_e": 1.0,
        "end_e": 0.05,
        "exploration_fraction": 0.4,
        "learning_starts": 10000,
        "train_frequency": 8,
        "eval_frequency": 100000,
        "eval_action_costs": [
            0.0,
            0.05,
            0.1,
            0.15,
            0.2,
            0.3,
        ],  # if None, uses np.linspace(action_cost_range[0], action_cost_range[1], 5)
        "eval_reward_targets": [
            0,
            25,
            50,
            75,
            100,
            125,
            150,
            175,
            200,
            250,
        ],  # if None, uses np.linspace over the global reward_target_range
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
    Evaluate the trained agent on different action costs and reward targets.
    """
    print(f"Evaluating at step {global_step}...")
    q_network.eval()

    eval_video_folder = os.path.join(run_dir, "eval", "videos")
    os.makedirs(eval_video_folder, exist_ok=True)

    if cfg.training.eval_action_costs is not None:
        action_costs = list(cfg.training.eval_action_costs)
    else:
        action_costs = np.linspace(
            cfg.env.action_cost_range[0], cfg.env.action_cost_range[1], 5
        )
        action_costs = [float(x) for x in action_costs]

    # Get reward targets for evaluation
    if cfg.training.get("eval_reward_targets") is not None:
        reward_targets = list(cfg.training.eval_reward_targets)
    else:
        rt_min = min(lo for lo, hi in cfg.env.reward_target_range)
        rt_max = max(hi for lo, hi in cfg.env.reward_target_range)
        reward_targets = np.linspace(rt_min, rt_max, 5)
        reward_targets = [float(x) for x in reward_targets]

    # Create eval environment
    base_env = LeniaMassEnv(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=cfg.env.num_envs,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.return_params,
        dtype=dtype,
        sparse_reward=cfg.env.sparse_reward,
        negative_reward=cfg.env.negative_reward,
        no_time=cfg.env.no_time,
        param_sampler=param_sampler,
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
    n_rows = len(action_costs)
    n_cols = len(reward_targets)

    fig_returns, axes_returns = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), constrained_layout=True
    )
    fig_actions, axes_actions = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), constrained_layout=True
    )

    # Ensure axes are always 2D arrays for consistent indexing
    if n_rows == 1 and n_cols == 1:
        axes_returns = np.array([[axes_returns]])
        axes_actions = np.array([[axes_actions]])
    elif n_rows == 1:
        axes_returns = axes_returns.reshape(1, -1)
        axes_actions = axes_actions.reshape(1, -1)
    elif n_cols == 1:
        axes_returns = axes_returns.reshape(-1, 1)
        axes_actions = axes_actions.reshape(-1, 1)

    # Determine which reward targets are in-distribution
    rt_intervals = list(cfg.env.reward_target_range)

    def _is_in_distribution(val):
        return any(lo <= val <= hi for lo, hi in rt_intervals)

    # Storage for mass error plot: (ac, rt) -> (T, B) numpy array of grid sums
    mass_data = {}

    for r_idx, ac in enumerate(action_costs):
        for c_idx, rt in enumerate(reward_targets):
            obs, _ = eval_env.reset()

            # Override action cost and reward target
            base_env.action_cost.fill_(ac)
            base_env.reward_target.fill_(rt)
            obs["context"] = base_env._get_context()

            # Set video filename
            filename = f"eval_step_{global_step}_ac_{ac:.2f}_rt_{rt:.0f}.gif"
            video_wrapper.set_file_name(filename)

            done = False
            episode_returns = []
            episode_actions = []
            episode_grid_sums = []

            while not done:
                with torch.no_grad():
                    q_values = q_network(obs)
                    q_values = q_values.reshape(cfg.env.num_envs, -1)
                    actions = torch.argmax(q_values, dim=1).unsqueeze(1)

                # Store actions
                episode_actions.append(actions.squeeze(1))  # (B,)

                next_obs, rewards, dones, infos = eval_env.step(actions)
                obs = next_obs

                if "grid_sum" in infos:
                    episode_grid_sums.append(infos["grid_sum"].clone())

                if "return" in infos:
                    episode_returns.append(infos["return"].clone())

                if dones.any():
                    done = True

            # Log final return
            if "final_info" in infos:
                avg_final_return = infos["final_info"]["episode"]["r"].mean().item()
                writer.add_scalar(
                    f"eval/return_ac{ac:.2f}_rt{rt:.0f}", avg_final_return, global_step
                )

            # Plot returns
            if episode_returns:
                returns_tensor = torch.stack(episode_returns).cpu().numpy()  # (T, B)
                mean_returns = returns_tensor.mean(axis=1)
                std_returns = returns_tensor.std(axis=1)
                steps = np.arange(len(mean_returns))

                ax = axes_returns[r_idx, c_idx]
                ax.plot(steps, mean_returns, label="Mean Return", color="blue")
                ax.fill_between(
                    steps,
                    mean_returns - std_returns,
                    mean_returns + std_returns,
                    color="blue",
                    alpha=0.2,
                )
                ax.set_title(f"AC={ac:.2f}, RT={rt:.0f}")
                if r_idx == n_rows - 1:
                    ax.set_xlabel("Timestep")
                if c_idx == 0:
                    ax.set_ylabel("Return")
                ax.grid(True, alpha=0.3)

            # Plot action distributions
            if episode_actions:
                actions_tensor = torch.stack(episode_actions)  # (T, B)
                action_types = actions_tensor // grid_size

                ax = axes_actions[r_idx, c_idx]
                steps_arr = np.arange(len(episode_actions))

                num_actions = len(cfg.env.action_value)
                colors = ["red", "green", "blue", "orange", "purple", "brown", "gray"][
                    :num_actions
                ]
                labels = [
                    f"Action {i} ({cfg.env.action_value[i]:+.1f})"
                    for i in range(num_actions)
                ]

                for k in range(num_actions):
                    mask = (action_types == k).float().cpu().numpy()
                    mean_freq = mask.mean(axis=1)
                    std_freq = mask.std(axis=1)

                    ax.plot(steps_arr, mean_freq, label=labels[k], color=colors[k])
                    ax.fill_between(
                        steps_arr,
                        mean_freq - std_freq,
                        mean_freq + std_freq,
                        color=colors[k],
                        alpha=0.2,
                    )

                ax.set_title(f"AC={ac:.2f}, RT={rt:.0f}")
                if r_idx == n_rows - 1:
                    ax.set_xlabel("Timestep")
                if c_idx == 0:
                    ax.set_ylabel("Action Freq")
                ax.set_ylim(0, 1.0)
                ax.grid(True, alpha=0.3)

                if r_idx == 0 and c_idx == n_cols - 1:
                    ax.legend(fontsize=8)

            # Store grid sums for mass error plot
            if episode_grid_sums:
                mass_data[(ac, rt)] = (
                    torch.stack(episode_grid_sums).cpu().numpy()
                )  # (T, B)

    # --- Mass error over time plot (one subplot per action cost) ---
    fig_mass, axes_mass = plt.subplots(
        n_rows, 1, figsize=(10, 5 * n_rows), constrained_layout=True, squeeze=False
    )

    for r_idx, ac in enumerate(action_costs):
        ax = axes_mass[r_idx, 0]
        for rt in reward_targets:
            if (ac, rt) not in mass_data:
                continue
            grid_sums = mass_data[(ac, rt)]  # (T, B)
            mass_error = np.abs(grid_sums - rt)  # (T, B)
            mean_err = mass_error.mean(axis=1)
            std_err = mass_error.std(axis=1)
            steps = np.arange(len(mean_err))

            color = "tab:blue" if _is_in_distribution(rt) else "tab:red"
            ax.plot(steps, mean_err, label=f"RT={rt:.0f}", color=color, alpha=0.8)
            ax.fill_between(
                steps, mean_err - std_err, mean_err + std_err, color=color, alpha=0.1
            )

        ax.set_title(f"Mass Error |M - τ|  (AC={ac:.2f})")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("|M - τ|")
        ax.legend(fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)

    eval_plot_dir = os.path.join(run_dir, "eval", "plots")
    os.makedirs(eval_plot_dir, exist_ok=True)
    fig_returns.savefig(
        os.path.join(eval_plot_dir, f"returns_step_{global_step}.png"), dpi=150
    )
    fig_actions.savefig(
        os.path.join(eval_plot_dir, f"actions_step_{global_step}.png"), dpi=150
    )
    fig_mass.savefig(
        os.path.join(eval_plot_dir, f"mass_error_step_{global_step}.png"), dpi=150
    )

    # Save model
    if cfg.save_model:
        model_dir = os.path.join(run_dir, "models")
        os.makedirs(model_dir, exist_ok=True)  # no-op if already exists
        model_path = os.path.join(model_dir, f"model_step_{global_step}.pth")
        torch.save(q_network.state_dict(), model_path)
        print(f"Model saved to {model_path}")

    # Log figures to WandB
    if cfg.use_wandb:
        import wandb

        wandb.log(
            {
                "eval/returns_over_time": wandb.Image(fig_returns),
                "eval/action_distributions": wandb.Image(fig_actions),
                "eval/mass_error": wandb.Image(fig_mass),
            },
            step=global_step,
        )

    plt.close(fig_returns)
    plt.close(fig_actions)
    plt.close(fig_mass)
    q_network.train()


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


def train(cfg) -> dict:
    """Train DQN agent on LeniaMassEnv; returns dict with 'avg_return' and
    'final_avg_return'."""
    random_tag = randomname.get_name()
    run_name = f"dqn_lenia_mass__{cfg.exp_name}__{random_tag}"
    base_output_dir = cfg.output_dir or str(paths.RUNS_DIR)
    run_dir = os.path.join(base_output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Create subdirectories for train/eval trajectories and models
    train_video_dir = os.path.join(run_dir, "train", "videos")
    eval_video_dir = os.path.join(run_dir, "eval", "videos")
    model_dir = os.path.join(run_dir, "models")
    if cfg.record_train_video:
        os.makedirs(train_video_dir, exist_ok=True)
    os.makedirs(eval_video_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print(f"Experiment outputs will be saved to: {run_dir}")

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

    # Create Lenia automaton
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

    # Optionally create param sampler for per-episode resampling
    param_sampler = None
    if cfg.lenia.param_json_path is not None:
        param_sampler = LeniaParamsSampler(
            cfg.lenia.param_json_path,
            filter_quad4_only=cfg.lenia.param_filter_quad4,
            R_override=cfg.lenia.param_R_override,
        )
        print(f"Param sampler enabled: will resample Lenia params each episode")

    # Create environment
    envs = LeniaMassEnv(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=cfg.env.num_envs,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.return_params,
        dtype=dtype,
        sparse_reward=cfg.env.sparse_reward,
        negative_reward=cfg.env.negative_reward,
        no_time=cfg.env.no_time,
        param_sampler=param_sampler,
    )

    # Get context dimension from environment before wrapping
    obs_space = envs.observation_space()
    conditioning_dim = obs_space["context_shape"][1]
    print(f"Inferred conditioning_dim from environment: {conditioning_dim}")

    envs = RecordEpisodeStats(envs)
    if cfg.record_train_video:
        envs = RecordVideoWrapper(envs, video_folder=train_video_dir, rec_freq=3)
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
    total_episodes = 0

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
            total_episodes += 1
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
                    # td_target = (
                    #     data["reward"].flatten()
                    #     + cfg.training.gamma * target_max  # always bootstrap: all dones are timeouts, not true terminations
                    # )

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
        import wandb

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
    parser = argparse.ArgumentParser(description="Train DQN on LeniaMassEnv")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (optional, uses defaults if not provided)",
    )
    args, unknown = parser.parse_known_args()

    cfg = OmegaConf.create(DEFAULT_CONFIG)

    if args.config and os.path.exists(args.config):
        print(f"Loading config from {args.config}")
        file_cfg = OmegaConf.load(args.config)
        cfg = OmegaConf.merge(cfg, file_cfg)
    elif args.config:
        print(f"Config file {args.config} not found, using defaults")

    if unknown:
        cli_cfg = OmegaConf.from_cli(unknown)
        cfg = OmegaConf.merge(cfg, cli_cfg)
        print(f"Applied CLI overrides: {cli_cfg}")

    metrics = train(cfg)
    print(f"Training complete: {metrics}")
