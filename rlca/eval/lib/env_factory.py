"""Environment, model, and parameter construction helpers for evaluation."""

import json
import torch

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG


def load_all_params(json_path, filter_quad4=True, R_override=None, dt=0.1, device=None):
    """Load ALL params from JSON deterministically (no random sampling).

    Args:
        json_path: Path to JSON parameter file.
        filter_quad4: If True, keep only quad4 kernels with k_size > 1.
        R_override: If set, override R for all params.
        dt: Time step.
        device: Torch device.

    Returns:
        (BatchedLeniaParams, list[dict]) — batched params and raw param dicts.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    params_list = [item['params'] for item in data]
    if filter_quad4:
        before = len(params_list)
        params_list = [
            p for p in params_list
            if p.get('func_k') == 'quad4' and p.get('k_size', 0) > 1
        ]
        print(f"Filtered {before - len(params_list)} non-quad4/degenerate params, "
              f"{len(params_list)} remaining")
    n = len(params_list)
    R_list = ([R_override] * n if R_override is not None
              else [p['k_size'] // 2 for p in params_list])
    all_params = BatchedLeniaParams(
        dt=torch.tensor([dt] * n, dtype=torch.float32, device=device),
        R=torch.tensor(R_list, dtype=torch.float32, device=device),
        m=torch.tensor([p['mu'] for p in params_list], dtype=torch.float32, device=device),
        s=torch.tensor([p['sigma'] for p in params_list], dtype=torch.float32, device=device),
        betas=[torch.tensor(p['beta'], dtype=torch.float32, device=device) for p in params_list],
    )
    return all_params, params_list


def load_filtered_out_params(json_path, R_override=None, dt=0.1, device=None):
    """Load params that are EXCLUDED by the quad4/k_size>1 filter (inverted filter).

    Returns:
        (BatchedLeniaParams, list[dict]) — batched params and raw param dicts.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    params_list = [item['params'] for item in data]
    params_list = [
        p for p in params_list
        if not (p.get('func_k') == 'quad4' and p.get('k_size', 0) > 1)
    ]
    if not params_list:
        raise ValueError("No filtered-out params found (all params pass the quad4 filter)")
    n = len(params_list)
    R_list = ([R_override] * n if R_override is not None
              else [max(p.get('k_size', 3) // 2, 1) for p in params_list])
    all_params = BatchedLeniaParams(
        dt=torch.tensor([dt] * n, dtype=torch.float32, device=device),
        R=torch.tensor(R_list, dtype=torch.float32, device=device),
        m=torch.tensor([p['mu'] for p in params_list], dtype=torch.float32, device=device),
        s=torch.tensor([p['sigma'] for p in params_list], dtype=torch.float32, device=device),
        betas=[torch.tensor(p['beta'], dtype=torch.float32, device=device) for p in params_list],
    )
    return all_params, params_list


def make_automaton(board_size, params, device):
    """Create a Lenia automaton from BatchedLeniaParams."""
    return Lenia(board_size=tuple(board_size), params=params, device=device)


def build_eval_env(cfg, automaton, batch_size, dtype,
                   action_radius_override=None, action_value_override=None):
    """Build LeniaEnvTimev3 for evaluation, optionally overriding action config."""
    action_radius = (action_radius_override if action_radius_override is not None
                     else cfg.env.action_radius)
    action_value = (action_value_override if action_value_override is not None
                    else list(cfg.env.action_value))
    return LeniaEnvTimev3(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=batch_size,
        action_radius=action_radius,
        action_value=action_value,
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.return_params,
        dtype=dtype,
        sparse_reward=cfg.env.sparse_reward,
        negative_reward=cfg.env.negative_reward,
        no_time=cfg.env.no_time,
        param_sampler=None,
    )


def get_conditioning_dim(cfg, device, dtype, all_params):
    """Infer context dimension from a single-element dummy environment."""
    dummy_params = BatchedLeniaParams(
        dt=all_params.dt[:1], R=all_params.R[:1],
        m=all_params.m[:1], s=all_params.s[:1],
        betas=[all_params.betas[0]],
    )
    dummy_automaton = Lenia(
        board_size=tuple(cfg.lenia.board_size), params=dummy_params, device=device
    )
    dummy_env = build_eval_env(cfg, dummy_automaton, batch_size=1, dtype=dtype)
    conditioning_dim = dummy_env.observation_space()['context_shape'][1]
    del dummy_automaton, dummy_env
    return conditioning_dim


def build_q_network(cfg, conditioning_dim, device, dtype):
    """Build the ConditionedUnet Q-network."""
    return ConditionedUnet(
        input_channels=cfg.env.frame_stack,
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)


def load_q_network(cfg, checkpoint_path, all_params, device, dtype):
    """Build Q-network, load weights from checkpoint.

    Returns:
        (q_network, conditioning_dim)
    """
    conditioning_dim = get_conditioning_dim(cfg, device, dtype, all_params)
    q_network = build_q_network(cfg, conditioning_dim, device, dtype)
    q_network.load_state_dict(torch.load(checkpoint_path, map_location=device))
    q_network.eval()
    n_params = sum(p.numel() for p in q_network.parameters())
    print(f"Loaded checkpoint: {checkpoint_path} ({n_params:,} params, "
          f"conditioning_dim={conditioning_dim})")
    return q_network, conditioning_dim


def policy_dqn(env, obs, frame_buf, q_network, cfg):
    """Greedy action from the trained Q-network."""
    stacked_obs = {'state': frame_buf, 'context': obs['context']}
    with torch.no_grad():
        q_values = q_network(stacked_obs).reshape(env.batch_size, -1)
    return torch.argmax(q_values, dim=1).unsqueeze(1)


def slice_params(all_params, start, end):
    """Slice BatchedLeniaParams from index start to end."""
    return BatchedLeniaParams(
        dt=all_params.dt[start:end],
        R=all_params.R[start:end],
        m=all_params.m[start:end],
        s=all_params.s[start:end],
        betas=all_params.betas[start:end],
    )


def repeat_params(params, n_trials):
    """Repeat each param n_trials times: [p0,p1,...] -> [p0,p0,...,p1,p1,...].

    Useful for running multiple trials per update rule in a single batch.
    Returns BatchedLeniaParams with B * n_trials elements.
    """
    if n_trials <= 1:
        return params
    return BatchedLeniaParams(
        dt=params.dt.repeat_interleave(n_trials),
        R=params.R.repeat_interleave(n_trials),
        m=params.m.repeat_interleave(n_trials),
        s=params.s.repeat_interleave(n_trials),
        betas=[b for b in params.betas for _ in range(n_trials)],
    )
