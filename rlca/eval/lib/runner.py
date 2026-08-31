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
    """Run one full episode on a pre-configured env.

    The caller must have already called env.reset() and set
    env.action_cost / env.reward_target / obs['context'] as needed.

    Args:
        env: LeniaEnvTimev3 instance (already reset, costs/targets set).
        policy_fn: Callable(env, obs, frame_buf, q_network, cfg) -> actions (B, 1).
        q_network: The Q-network (or None for model-free policies).
        cfg: OmegaConf config.
        frame_stack: Number of frames to stack (k).

    Returns:
        EpisodeResult with metrics from the episode.
    """
    obs, _ = env.reset()
    # Re-apply any overrides the caller set before this call
    # (reset() resamples action_cost and reward_target, so the caller
    #  should set them again after reset — but we accept obs from reset
    #  and let the caller handle context recomputation)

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
    """Compute center of mass for a batch of grids.

    Args:
        state: (B, 1, H, W) tensor.

    Returns:
        (B, 2) numpy array of [y, x] center of mass.
    """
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
    """Run Lenia forward without agent actions and detect solitons.

    Must be called immediately after an episode ends (uses env.state).

    Soliton detection criterion: an element is a soliton iff its final mass
    after `n_post_steps` of free-running Lenia is strictly positive and below
    `max_mass`. Patterns that die out (mass → 0) or blow up (mass ≥ max_mass)
    are rejected; everything else is accepted regardless of fluctuation
    amplitude. Trailing-window statistics (e.g. mean soliton mass, COM speed)
    are the caller's responsibility — this function returns the full
    post_mass_trajectory and post_com arrays so callers can slice freely.

    Args:
        env: Environment whose .state holds the post-episode grid.
        n_post_steps: Number of Lenia steps to simulate.
        max_mass: Discard patterns whose final mass exceeds this.
        save_last_n_grids: If > 0, save the last N grid frames as (B, H, W) arrays.
            Ignored when record_frame_skip is set.
        track_com: If True, track center of mass at each step.
        record_frame_skip: If set, record every Nth frame from step 0 as (B, H, W)
            arrays. Takes precedence over save_last_n_grids.

    Returns:
        (post_mass_trajectory, is_soliton, post_grids, post_com, final_state):
            post_mass_trajectory: (n_post_steps, B) float32
            is_soliton: (B,) bool
            post_grids: list of (B, H, W) arrays or None
            post_com: (n_post_steps, B, 2) float32 [y, x] or None
            final_state: (B, H, W) float32
    """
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
    """Reset env, override action_cost/reward_target, run episode.

    If soliton_check=True, also runs post-episode Lenia simulation and
    fills is_soliton / post_mass_trajectory on the result. The soliton check
    is a final-mass range test: `0 < mass_final < max_mass`. Any trailing
    window statistics (size, speed) are the caller's responsibility — slice
    `result.post_mass_trajectory` / `result.post_com` yourself.

    post_reset_callback: optional callable(env) invoked after reset but before
        the episode loop (e.g. to swap action radius after warm-up).
    record_episode_grids: if True, record the grid state at each step as
        (B, H, W) numpy arrays in result.episode_grids.
    """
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
