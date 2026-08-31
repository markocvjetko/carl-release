#!/usr/bin/env python3
"""Render one steering-episode GIF per soliton in the data dir.

Unlike eval_velocity (which samples a handful of random episodes per
generalisation cell), this runs a single batch_size=1 episode for *every*
soliton in `--soliton_data_dir` and saves a GIF named by the soliton. Each
frame is produced by the velocity env's own render(), so it includes the
target-direction arrow (orange), current-movement arrow (light blue), and
the add/remove action markers.

Usage:
    python -m scripts.render_per_soliton_steering \
        --config <run>/config.yaml --checkpoint <run>/models/model_step_800000.pth \
        --output_dir viz/soliton_steering_per_soliton
"""

import argparse
import os

import numpy as np
import torch

from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3
from rlca.environment.utils.wrappers import FrameStack
from rlca.utils.soliton_param_sampler import SolitonParamSampler
from rlca.eval.lib.gif_utils import frames_to_gif
from rlca.eval.eval_velocity import _load_run, _build_q_network


class _FixedSoliton(SolitonParamSampler):
    """SolitonParamSampler that always returns one chosen entry index."""

    force_index = 0

    def sample(self, n, dt=0.1, device=torch.device("cuda"), replace=True):
        return self.sample_by_index([self.force_index] * n, dt=dt, device=device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--soliton_data_dir", default=None,
                   help="Override cfg.lenia.soliton_data_dir")
    p.add_argument("--free_run_steps", type=int, default=0,
                   help="Let the soliton evolve under free Lenia dynamics (no-op "
                        "actions) for this many steps before the agent intervenes.")
    p.add_argument("--render_scale", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    cfg, dtype, automaton, state_dict = _load_run(args.config, args.checkpoint, device)
    data_dir = args.soliton_data_dir or cfg.lenia.soliton_data_dir
    os.makedirs(args.output_dir, exist_ok=True)

    sampler = _FixedSoliton(data_dir=data_dir, mode="train")
    n_solitons = len(sampler.entries)
    print(f"Rendering {n_solitons} solitons from {data_dir}")

    base_env = LeniaEnvTimeVelocityV3(
        automaton, batch_size=1, max_steps=cfg.env.max_steps,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        window_size=cfg.env.window_size,
        mass_penalty_weight=cfg.env.mass_penalty_weight,
        dtype=dtype, param_sampler=sampler,
        biased_sample=cfg.env.biased_sample,
        allowed_quadrants=None,
    )
    env = FrameStack(base_env, k=cfg.env.frame_stack) if cfg.env.frame_stack > 1 else base_env

    conditioning_dim = base_env.observation_space()["context_shape"][1]
    q_network = _build_q_network(cfg, conditioning_dim, device, dtype)
    q_network.load_state_dict(state_dict)
    q_network.eval()

    # No-op action: action_type with value 0.0, position 0. Encoded as
    # action_type_idx * (H * W) + pos. Evolves Lenia without editing mass.
    H, W = base_env.automaton.board_size
    noop_type = int(torch.argmin(base_env.action_value.abs()).item())
    noop_action = torch.full((1, 1), noop_type * H * W, dtype=torch.long, device=device)

    for idx in range(n_solitons):
        sampler.force_index = idx
        name = sampler.entries[idx]["name"]

        obs, _ = env.reset()
        frames = [base_env.render(render_scale=args.render_scale)]
        # Free-run: soliton evolves under its own dynamics, agent stays out.
        for _ in range(args.free_run_steps):
            obs, _, dones, _ = env.step(noop_action)
            frames.append(base_env.render(render_scale=args.render_scale))
            if dones.any():
                break
        # Agent intervenes for the remainder of the episode.
        done = bool(dones.any()) if args.free_run_steps else False
        while not done:
            with torch.no_grad():
                q = q_network(obs).reshape(1, -1)
                action = q.argmax(dim=1, keepdim=True)
            obs, _, dones, _ = env.step(action)
            frames.append(base_env.render(render_scale=args.render_scale))
            if dones.any():
                done = True

        gif_path = os.path.join(args.output_dir, f"{name}.gif")
        frames_to_gif(frames, gif_path, duration=50, colormap=False)
        print(f"[{idx + 1}/{n_solitons}] {name}: {len(frames)} frames")

    print(f"\nDone. {n_solitons} GIFs in {args.output_dir}")


if __name__ == "__main__":
    main()
