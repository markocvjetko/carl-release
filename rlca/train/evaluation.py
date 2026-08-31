"""
Evaluation utilities for DQN training.

This module provides reusable evaluation functions that can be imported
into different training scripts.

Usage:
    from rlca.train.evaluation import run_evaluation

    # In training script
    if global_step % eval_frequency == 0:
        run_evaluation(
            q_network=q_network,
            automaton=automaton,
            env_class=LeniaEnvTimev3,
            env_kwargs={...},
            eval_action_costs=[0.0, 0.1, 0.2],
            eval_reward_targets=[0, 100, 200],
            global_step=global_step,
            writer=writer,
            video_folder=video_folder,
            ...
        )
"""

import os
import time
from typing import List, Optional, Type, Dict, Any, Callable

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from rlca.environment.utils.wrappers import RecordEpisodeStats, RecordVideoWrapper, FrameStack


def run_evaluation(
    q_network: torch.nn.Module,
    automaton,
    env_class: Type,
    env_kwargs: Dict[str, Any],
    eval_action_costs: List[float],
    eval_reward_targets: List[float],
    board_size: tuple,
    action_values: List[float],
    global_step: int,
    writer: SummaryWriter,
    video_folder: str,
    frame_stack: int = 4,
    use_wandb: bool = False,
    save_model: bool = False,
    model_save_path: Optional[str] = None,
    num_envs: int = 16,
):
    """
    Run evaluation episodes across different action costs and reward targets.

    This function:
    - Creates evaluation environments with specified parameters
    - Runs episodes and collects returns/actions
    - Logs videos, scalars, and plots to tensorboard/wandb
    - Optionally saves model checkpoints

    Args:
        q_network: The Q-network to evaluate
        automaton: The cellular automaton (Lenia, GoL, etc.)
        env_class: Environment class to instantiate (e.g., LeniaEnvTimev3)
        env_kwargs: Keyword arguments for environment constructor
        eval_action_costs: List of action costs to evaluate
        eval_reward_targets: List of reward targets to evaluate
        board_size: Tuple (rows, cols) for grid size
        action_values: List of action values (for labeling)
        global_step: Current training step (for logging)
        writer: TensorBoard SummaryWriter
        video_folder: Base folder for saving videos
        frame_stack: Number of frames to stack (default 4)
        use_wandb: Whether to log to Weights & Biases
        save_model: Whether to save model checkpoint
        model_save_path: Path template for saving models (must include {step})
        num_envs: Number of parallel environments
    """
    print(f"Evaluating at step {global_step}...")
    q_network.eval()

    eval_video_folder = os.path.join(video_folder, "eval")
    os.makedirs(eval_video_folder, exist_ok=True)

    # Create evaluation environment
    base_env = env_class(automaton, **env_kwargs)
    eval_env = RecordEpisodeStats(base_env)

    # Setup video recording
    wandb_run = None
    if use_wandb:
        import wandb
        wandb_run = wandb

    video_wrapper = RecordVideoWrapper(
        eval_env,
        video_folder=eval_video_folder,
        rec_freq=1,
        wandb_run=wandb_run
    )

    if frame_stack > 1:
        eval_env = FrameStack(video_wrapper, k=frame_stack)
    else:
        eval_env = video_wrapper

    rows, cols = board_size
    grid_size = rows * cols

    # Prepare figures
    n_rows = len(eval_action_costs)
    n_cols = len(eval_reward_targets)

    fig_actions, axes_actions = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        constrained_layout=True
    )
    fig_returns, axes_returns = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        constrained_layout=True
    )

    # Ensure axes are always 2D arrays for consistent indexing
    if n_rows == 1 and n_cols == 1:
        axes_actions = np.array([[axes_actions]])
        axes_returns = np.array([[axes_returns]])
    elif n_rows == 1:
        axes_actions = axes_actions.reshape(1, -1)
        axes_returns = axes_returns.reshape(1, -1)
    elif n_cols == 1:
        axes_actions = axes_actions.reshape(-1, 1)
        axes_returns = axes_returns.reshape(-1, 1)

    for r_idx, ac in enumerate(eval_action_costs):
        for c_idx, rt in enumerate(eval_reward_targets):
            obs, _ = eval_env.reset()

            # Update the specific values in the base env
            base_env.action_cost.fill_(ac)
            base_env.reward_target.fill_(rt)

            new_context = base_env._get_context()
            obs["context"] = new_context

            # Set the video filename
            filename = f"eval_step_{global_step}_ac_{ac}_rt_{rt}.gif"
            video_wrapper.set_file_name(filename)

            done = False
            collected_returns = []
            collected_actions = []

            while not done:
                with torch.no_grad():
                    q_values = q_network(obs)
                    q_values = q_values.reshape(num_envs, -1)
                    actions = torch.argmax(q_values, dim=1).unsqueeze(1)

                collected_actions.append(actions.squeeze(1))

                next_obs, rewards, dones, infos = eval_env.step(actions)
                obs = next_obs

                if "return" in infos:
                    collected_returns.append(infos["return"].clone())

                if dones.any():
                    done = True

            # Log scalar return
            if "final_info" in infos:
                avg_final_return = infos["final_info"]["episode"]["r"].mean().item()
                writer.add_scalar(f"eval/return_ac{ac}_rt{rt}", avg_final_return, global_step)

            # Process and plot returns
            if collected_returns:
                returns_tensor = torch.stack(collected_returns).cpu().numpy()
                mean_returns = returns_tensor.mean(axis=1)
                std_returns = returns_tensor.std(axis=1)
                steps_ret = np.arange(len(mean_returns))

                ax_ret = axes_returns[r_idx, c_idx]
                ax_ret.plot(steps_ret, mean_returns, label='Mean Return', color='blue')
                ax_ret.fill_between(
                    steps_ret,
                    mean_returns - std_returns,
                    mean_returns + std_returns,
                    color='blue',
                    alpha=0.2
                )
                ax_ret.set_title(f'AC={ac}, RT={rt}')
                if r_idx == n_rows - 1:
                    ax_ret.set_xlabel('Timestep')
                if c_idx == 0:
                    ax_ret.set_ylabel('Return')
                ax_ret.grid(True, alpha=0.3)

            # Process and plot actions
            if collected_actions:
                actions_tensor = torch.stack(collected_actions)
                action_types = actions_tensor // grid_size

                ax_act = axes_actions[r_idx, c_idx]
                steps_arr = np.arange(len(collected_actions))

                num_actions = len(action_values)
                colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'gray'][:num_actions]
                labels = [f'Action {i} ({action_values[i]:+.1f})' for i in range(num_actions)]

                for k in range(num_actions):
                    mask = (action_types == k).float().cpu().numpy()
                    mean_freq = mask.mean(axis=1)
                    std_freq = mask.std(axis=1)

                    ax_act.plot(steps_arr, mean_freq, label=labels[k], color=colors[k])
                    ax_act.fill_between(
                        steps_arr,
                        mean_freq - std_freq,
                        mean_freq + std_freq,
                        color=colors[k],
                        alpha=0.2
                    )

                ax_act.set_title(f'AC={ac}, RT={rt}')
                if r_idx == n_rows - 1:
                    ax_act.set_xlabel('Timestep')
                if c_idx == 0:
                    ax_act.set_ylabel('Action Freq')
                ax_act.set_ylim(0, 1.0)
                ax_act.grid(True, alpha=0.3)

                if r_idx == 0 and c_idx == n_cols - 1:
                    ax_act.legend()

    # Save model if requested
    if save_model and model_save_path:
        model_dir = os.path.dirname(model_save_path)
        os.makedirs(model_dir, exist_ok=True)
        torch.save(q_network.state_dict(), model_save_path.format(step=global_step))
        print(f"Model saved to {model_save_path.format(step=global_step)}")

    # Log figures to WandB
    if use_wandb:
        import wandb
        wandb.log({
            "eval/action_distributions": wandb.Image(fig_actions),
            "eval/returns_over_time": wandb.Image(fig_returns)
        }, step=global_step)

    plt.close(fig_actions)
    plt.close(fig_returns)

    q_network.train()


def create_eval_callback(
    automaton,
    env_class: Type,
    env_kwargs: Dict[str, Any],
    eval_action_costs: List[float],
    eval_reward_targets: List[float],
    board_size: tuple,
    action_values: List[float],
    writer: SummaryWriter,
    video_folder: str,
    frame_stack: int = 4,
    use_wandb: bool = False,
    save_model: bool = False,
    model_save_dir: Optional[str] = None,
    num_envs: int = 16,
) -> Callable:
    """
    Create an evaluation callback function that can be called during training.

    This is a convenience function that pre-configures evaluation parameters
    and returns a simple callback that only needs the q_network and global_step.

    Usage:
        eval_callback = create_eval_callback(...)

        # In training loop
        if global_step % eval_frequency == 0:
            eval_callback(q_network, global_step)

    Returns:
        Callable that takes (q_network, global_step) and runs evaluation.
    """
    def callback(q_network: torch.nn.Module, global_step: int):
        model_save_path = None
        if save_model and model_save_dir:
            model_save_path = os.path.join(model_save_dir, "model_step_{step}.pth")

        run_evaluation(
            q_network=q_network,
            automaton=automaton,
            env_class=env_class,
            env_kwargs=env_kwargs,
            eval_action_costs=eval_action_costs,
            eval_reward_targets=eval_reward_targets,
            board_size=board_size,
            action_values=action_values,
            global_step=global_step,
            writer=writer,
            video_folder=video_folder,
            frame_stack=frame_stack,
            use_wandb=use_wandb,
            save_model=save_model,
            model_save_path=model_save_path,
            num_envs=num_envs,
        )

    return callback
