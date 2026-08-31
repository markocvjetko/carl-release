"""Core episode runner for evaluation."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class EpisodeResult:
    """Results from running one batched episode."""
    episode_return: np.ndarray       # (B,)
    mass_trajectory: np.ndarray      # (T, B) - grid sum at each step
    final_mass: np.ndarray           # (B,)
    action_type_counts: np.ndarray   # (B, num_action_types)
    # Post-episode soliton detection (None if not run)
    post_mass_trajectory: np.ndarray | None = None  # (n_post_steps, B)
    is_soliton: np.ndarray | None = None             # (B,) bool
    post_grids: list | None = None                    # list of (B, H, W) arrays (last N frames)
    post_com: np.ndarray | None = None                # (n_post_steps, B, 2) center of mass [y, x]
    post_final_state: np.ndarray | None = None        # (B, H, W) grid state at end of post-episode sim
    # Agent episode grid recording (None if not recorded)
    episode_grids: list | None = None                  # list of (B, H, W) arrays (each agent step)
    episode_actions: list | None = None                # list of (B,) int arrays, one per step (flat action index)


def run_episode(env, policy_fn, q_network, cfg, frame_stack):
    """Run one full episode. Calls env.reset() itself; the caller is
    responsible for re-applying action_cost/reward_target overrides
    afterward, since reset() resamples them."""
    obs, _ = env.reset()

    k = frame_stack
    frame_buf = obs['state'].repeat(1, k, 1, 1)

    B = env.batch_size
    H, W = env.automaton.board_size
    grid_size = H * W
    num_action_types = len(env.action_value)

    mass_steps = []
    action_type_counts = np.zeros((B, num_action_types), dtype=np.float32)
    cumulative_reward = np.zeros(B, dtype=np.float32)

    done = False
    while not done:
        actions = policy_fn(env, obs, frame_buf, q_network, cfg)
        obs, rewards, dones, _ = env.step(actions)
        frame_buf = torch.cat([frame_buf[:, 1:, :, :], obs['state']], dim=1)

        # Track mass
        mass = env.state.sum(dim=(1, 2, 3)).cpu().numpy()
        mass_steps.append(mass)

        # Track rewards
        cumulative_reward += rewards.cpu().numpy()

        # Count action types
        atypes = (actions.squeeze(1) // grid_size).cpu().numpy()
        for b in range(B):
            action_type_counts[b, atypes[b]] += 1

        if dones.any():
            done = True

    mass_trajectory = np.stack(mass_steps, axis=0)  # (T, B)

    return EpisodeResult(
        episode_return=cumulative_reward,
        mass_trajectory=mass_trajectory,
        final_mass=mass_trajectory[-1],
        action_type_counts=action_type_counts,
    )


def _compute_com_batch(state):
    """Center of mass (y, x) for a batch of grids, as a (B, 2) numpy array."""
    grid = state[:, 0]  # (B, H, W)
    B, H, W = grid.shape
    mass = grid.sum(dim=(1, 2), keepdim=True).clamp(min=1e-10)  # (B, 1, 1)
    ys = torch.arange(H, device=grid.device, dtype=grid.dtype).view(1, H, 1)
    xs = torch.arange(W, device=grid.device, dtype=grid.dtype).view(1, 1, W)
    cy = (grid * ys).sum(dim=(1, 2)) / mass.squeeze()  # (B,)
    cx = (grid * xs).sum(dim=(1, 2)) / mass.squeeze()  # (B,)
    return torch.stack([cy, cx], dim=1).cpu().numpy()  # (B, 2)


def run_post_episode(env, n_post_steps, max_mass,
                     save_last_n_grids=0, track_com=False,
                     record_frame_skip=None):
    """Run Lenia forward without agent actions (must be called immediately
    after an episode ends, uses env.state) and detect solitons: final mass
    strictly positive and below max_mass after n_post_steps. Trailing-window
    statistics are the caller's responsibility — this returns the full
    post_mass_trajectory/post_com so callers can slice freely."""
    automaton = env.automaton
    state = env.state.clone()  # (B, 1, H, W)
    B = state.shape[0]
    post_mass = np.empty((n_post_steps, B), dtype=np.float32)

    if record_frame_skip is not None:
        grids = []
        use_frame_skip = True
    elif save_last_n_grids > 0:
        grids = []
        use_frame_skip = False
    else:
        grids = None
        use_frame_skip = False

    record_start = n_post_steps - save_last_n_grids
    com = np.empty((n_post_steps, B, 2), dtype=np.float32) if track_com else None

    for t in range(n_post_steps):
        state = automaton.step(state)
        post_mass[t] = state.sum(dim=(1, 2, 3)).cpu().numpy()
        if grids is not None:
            if use_frame_skip:
                if t % record_frame_skip == 0:
                    grids.append(state[:, 0].cpu().numpy())
            elif t >= record_start:
                grids.append(state[:, 0].cpu().numpy())
        if com is not None:
            com[t] = _compute_com_batch(state)

    # Soliton check per batch element
    is_soliton = np.zeros(B, dtype=bool)
    for b in range(B):
        mass_b = post_mass[:, b]
        mass_final = float(mass_b[-1])
        is_soliton[b] = (
            mass_final > 0.0
            and mass_final < max_mass
        )

    final_state = state[:, 0].cpu().numpy()  # (B, H, W)

    return post_mass, is_soliton, grids, com, final_state


def run_episode_preconfigured(env, policy_fn, q_network, cfg, frame_stack,
                              action_cost, reward_target,
                              soliton_check=False, n_post_steps=1000,
                              max_mass=400.0, save_last_n_grids=0,
                              track_com=False, post_reset_callback=None,
                              record_episode_grids=False,
                              record_frame_skip=None):
    """Reset env, override action_cost/reward_target, run episode. If
    soliton_check, also runs run_post_episode() and fills is_soliton /
    post_mass_trajectory. post_reset_callback, if given, runs after reset
    but before the episode loop (e.g. to swap action radius after warm-up)."""
    obs, _ = env.reset()
    if post_reset_callback is not None:
        post_reset_callback(env)
    env.action_cost.fill_(action_cost)
    env.reward_target.fill_(reward_target)
    obs['context'] = env._get_context()

    k = frame_stack
    frame_buf = obs['state'].repeat(1, k, 1, 1)

    B = env.batch_size
    H, W = env.automaton.board_size
    grid_size = H * W
    num_action_types = len(env.action_value)

    mass_steps = []
    action_type_counts = np.zeros((B, num_action_types), dtype=np.float32)
    cumulative_reward = np.zeros(B, dtype=np.float32)
    episode_grids = [] if record_episode_grids else None
    episode_actions = [] if record_episode_grids else None

    # Record initial state
    if episode_grids is not None:
        episode_grids.append(env.state[:, 0].cpu().numpy())

    done = False
    while not done:
        actions = policy_fn(env, obs, frame_buf, q_network, cfg)
        obs, rewards, dones, _ = env.step(actions)
        frame_buf = torch.cat([frame_buf[:, 1:, :, :], obs['state']], dim=1)

        mass = env.state.sum(dim=(1, 2, 3)).cpu().numpy()
        mass_steps.append(mass)
        cumulative_reward += rewards.cpu().numpy()

        if episode_grids is not None:
            episode_grids.append(env.state[:, 0].cpu().numpy())
            episode_actions.append(actions.squeeze(1).cpu().numpy())

        atypes = (actions.squeeze(1) // grid_size).cpu().numpy()
        for b in range(B):
            action_type_counts[b, atypes[b]] += 1

        if dones.any():
            done = True

    mass_trajectory = np.stack(mass_steps, axis=0)  # (T, B)

    post_mass_traj = None
    is_soliton = None
    post_grids = None
    post_com = None
    post_final_state = None
    if soliton_check:
        post_mass_traj, is_soliton, post_grids, post_com, post_final_state = run_post_episode(
            env, n_post_steps, max_mass,
            save_last_n_grids=save_last_n_grids, track_com=track_com,
            record_frame_skip=record_frame_skip,
        )

    return EpisodeResult(
        episode_return=cumulative_reward,
        mass_trajectory=mass_trajectory,
        final_mass=mass_trajectory[-1],
        action_type_counts=action_type_counts,
        post_mass_trajectory=post_mass_traj,
        is_soliton=is_soliton,
        post_grids=post_grids,
        post_com=post_com,
        post_final_state=post_final_state,
        episode_grids=episode_grids,
        episode_actions=episode_actions,
    )
