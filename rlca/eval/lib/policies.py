"""Baseline and ablation policy functions for evaluation."""

import torch
import torch.nn.functional as F

from .env_factory import policy_dqn


# Number of non-param context dims: time, reward_target, action_cost
_BASE_CONTEXT_DIM = 3


def make_policy_dqn_no_params(mean_param_features: torch.Tensor):
    """Return a DQN policy that replaces update-rule param features with their mean.

    The context vector is [time, reward_target, action_cost, *param_features(raw)].
    Substituting the mean feature vector keeps inputs in-distribution while removing
    parameter observability, isolating the performance gap from not knowing the rule.

    Args:
        mean_param_features: (1, n_param_features) tensor, broadcast over batch.
    """
    def policy(env, obs, frame_buf, q_network, cfg):
        ctx = obs['context'].clone()
        ctx[:, _BASE_CONTEXT_DIM:] = mean_param_features.to(ctx.device, ctx.dtype)
        stacked_obs = {'state': frame_buf, 'context': ctx}
        with torch.no_grad():
            q_values = q_network(stacked_obs).reshape(env.batch_size, -1)
        return torch.argmax(q_values, dim=1).unsqueeze(1)
    return policy


def policy_noop(env, obs, frame_buf, q_network, cfg):
    """Select the no-op action for every batch element."""
    B = env.batch_size
    H, W = env.automaton.board_size
    values = env.action_value.tolist()
    noop_candidates = [i for i, v in enumerate(values) if abs(v) < 1e-6]
    if not noop_candidates:
        raise RuntimeError(
            "No-op policy requires an action_value of exactly 0.0, "
            f"but action_value={values}"
        )
    noop_type = noop_candidates[0]
    return torch.full((B, 1), noop_type * H * W, device=env.device, dtype=torch.int64)


def policy_random(env, obs, frame_buf, q_network, cfg):
    """Uniformly random action selection."""
    return env.sample_action()


def _mass_based_action(env, near_living: bool, deadzone: float = 0.0):
    """Add mass when below target, remove when above; location random or near cells.

    Args:
        env: The Lenia environment.
        near_living: If True, place actions near living cells; otherwise random.
        deadzone: Fraction of reward_target within which the agent does nothing
            (no-ops). E.g. 0.1 means no action if mass is within 10% of target.
    """
    B = env.batch_size
    H, W = env.automaton.board_size
    device = env.device
    state = env.state  # (B, 1, H, W)
    mass = state.sum(dim=(1, 2, 3))  # (B,)

    values = env.action_value.tolist()
    add_types = [i for i, v in enumerate(values) if v > 1e-6]
    rem_types = [i for i, v in enumerate(values) if v < -1e-6]
    noop_types = [i for i, v in enumerate(values) if abs(v) < 1e-6]
    add_type = add_types[len(add_types) // 2] if add_types else 0
    rem_type = rem_types[len(rem_types) // 2] if rem_types else 0
    noop_type = noop_types[0] if noop_types else 0

    need_add = mass < env.reward_target  # (B,)
    type_idx = torch.where(
        need_add,
        torch.full((B,), add_type, device=device, dtype=torch.int64),
        torch.full((B,), rem_type, device=device, dtype=torch.int64),
    )

    # Deadzone: no-op when mass is within deadzone fraction of the target
    if deadzone > 0.0:
        margin = deadzone * env.reward_target  # (B,)
        in_deadzone = (mass - env.reward_target).abs() < margin  # (B,)
        type_idx = torch.where(
            in_deadzone,
            torch.full((B,), noop_type, device=device, dtype=torch.int64),
            type_idx,
        )

    if near_living:
        radius = max(1, int(env.automaton.params.R.max().item()) // 2)
        padded = F.pad(state, (radius,) * 4, mode='circular')
        alive_map = F.max_pool2d(
            padded, kernel_size=2 * radius + 1, stride=1
        ).squeeze(1)  # (B, H, W)
        alive_flat = (alive_map > 0).reshape(B, -1).float()  # (B, H*W)
        probs_sum = alive_flat.sum(dim=1, keepdim=True)
        uniform = torch.ones(B, H * W, device=device)
        alive_flat = torch.where(probs_sum == 0, uniform, alive_flat)
        alive_flat = alive_flat / alive_flat.sum(dim=1, keepdim=True)
        positions = torch.multinomial(alive_flat, 1)  # (B, 1)
    else:
        positions = torch.randint(0, H * W, (B, 1), device=device, dtype=torch.int64)

    return type_idx.unsqueeze(1) * (H * W) + positions  # (B, 1)


def policy_mass_based_random(env, obs, frame_buf, q_network, cfg):
    """Add/remove mass toward reward target; random action location."""
    return _mass_based_action(env, near_living=False)


def policy_mass_based_proximity(env, obs, frame_buf, q_network, cfg):
    """Add/remove mass toward reward target; action location near living cells."""
    return _mass_based_action(env, near_living=True)


def make_policy_mass_based_deadzone(near_living: bool, deadzone: float = 0.1):
    """Return a mass-based policy that only acts when mass deviates beyond a deadzone.

    Args:
        near_living: Place actions near living cells (True) or random (False).
        deadzone: Fraction of target mass within which the agent no-ops.
    """
    def policy(env, obs, frame_buf, q_network, cfg):
        return _mass_based_action(env, near_living=near_living, deadzone=deadzone)
    return policy


METHODS = {
    'dqn': {
        'label': 'CARL',
        'policy': policy_dqn,
        'needs_model': True,
        'category': 'agent',
    },
    'noop': {
        'label': 'No-op',
        'policy': policy_noop,
        'needs_model': False,
        'category': 'baseline',
    },
    'random': {
        'label': 'Random',
        'policy': policy_random,
        'needs_model': False,
        'category': 'baseline',
    },
    'mass_based_random': {
        'label': 'Mass (random)',
        'policy': policy_mass_based_random,
        'needs_model': False,
        'category': 'heuristic',
    },
    'mass_based_proximity': {
        'label': 'Mass (near)',
        'policy': policy_mass_based_proximity,
        'needs_model': False,
        'category': 'heuristic',
    },
    'mass_based_random_dz': {
        'label': 'Mass+dz (random)',
        'policy': make_policy_mass_based_deadzone(near_living=False, deadzone=0.1),
        'needs_model': False,
        'category': 'heuristic',
    },
    'mass_based_proximity_dz': {
        'label': 'Mass+dz (near)',
        'policy': make_policy_mass_based_deadzone(near_living=True, deadzone=0.1),
        'needs_model': False,
        'category': 'heuristic',
    },
}
