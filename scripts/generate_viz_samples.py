"""Generate sample videos of the mass, velocity, and maze envs with the
upgraded action markers (smooth X + scaled circle)."""

import os
import sys

import imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlca.automata import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_maze import LeniaEnvMaze
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3


OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viz")
os.makedirs(OUT_DIR, exist_ok=True)

# Upscale factor for state → drawing canvas so AA markers stay smooth.
RENDER_SCALE = 5


def _sample_nonzero_action(env):
    """Sample a random action that is not a no-op (index-0 action value is non-no-op
    only if action_value[0] != 0; we bias toward the first non-zero type).
    """
    grid_H, grid_W = env.automaton.board_size
    grid_size = grid_H * grid_W
    action_values = env.action_value
    nonzero_types = [i for i, v in enumerate(action_values.tolist()) if abs(v) > 1e-6]
    if not nonzero_types:
        type_idx = 0
    else:
        type_idx = int(np.random.choice(nonzero_types))
    pos = torch.randint(0, grid_size, (env.batch_size, 1), device=env.device)
    return type_idx * grid_size + pos


def _save_mp4(frames, path, fps=20):
    frames_u8 = [(np.clip(f, 0.0, 1.0) * 255).astype(np.uint8) for f in frames]
    imageio.mimsave(path, frames_u8, fps=fps)
    print(f"  wrote {path} ({len(frames_u8)} frames)")


def run_mass(n_steps=120, board=(128, 128), action_radius=8, seed=0):
    print("[mass]")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([10], device=device),
        m=torch.tensor([0.165], device=device),
        s=torch.tensor([0.016], device=device),
        betas=[torch.tensor([1.0, 0.75, 0.25, 0.75], device=device)],
    )
    automaton = Lenia(board_size=board, params=params, device=device)
    env = LeniaEnvTimev3(
        automaton,
        action_value=[0.5, -0.5, 0.0],
        action_radius=action_radius,
        max_steps=n_steps + 5,
        batch_size=1,
    )
    env.reset()
    frames = [env.render(return_first=True, render_scale=RENDER_SCALE)]
    for _ in range(n_steps):
        if np.random.rand() < 0.25:
            action = _sample_nonzero_action(env)
        else:
            action = env.sample_action()
        env.step(action)
        frames.append(env.render(return_first=True, render_scale=RENDER_SCALE))
    _save_mp4(frames, os.path.join(OUT_DIR, "mass_env_sample.mp4"))


def run_velocity(n_steps=120, board=(128, 128), action_radius=6, seed=0):
    print("[velocity]")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([13.0], device=device),
        m=torch.tensor([0.155], device=device),
        s=torch.tensor([0.016], device=device),
        betas=[torch.tensor([1.0], device=device)],
    )
    automaton = Lenia(board_size=board, params=params, device=device)
    env = LeniaEnvTimeVelocityV3(
        automaton=automaton,
        batch_size=1,
        max_steps=n_steps + 5,
        action_radius=action_radius,
        action_value=[0.5, 0.25, -0.25, -0.5, 0.0],
        action_cost_range=(0.1, 0.5),
        action_cost_changes=False,
        window_size=5,
    )
    env.reset()
    frames = [env.render(return_first=True, render_scale=RENDER_SCALE)]
    for _ in range(n_steps):
        if np.random.rand() < 0.25:
            action = _sample_nonzero_action(env)
        else:
            action = env.sample_action()
        env.step(action)
        frames.append(env.render(return_first=True, render_scale=RENDER_SCALE))
    _save_mp4(frames, os.path.join(OUT_DIR, "velocity_env_sample.mp4"))


def run_maze(n_steps=120, board=(150, 150), action_radius=4, seed=0):
    print("[maze]")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([7], device=device),
        m=torch.tensor([0.23], device=device),
        s=torch.tensor([0.029], device=device),
        betas=[torch.tensor([1.0, 0.5], device=device)],
    )
    automaton = Lenia(board_size=board, params=params, device=device)
    env = LeniaEnvMaze(
        automaton,
        batch_size=1,
        max_steps=n_steps + 5,
        action_radius=action_radius,
        corridor_width=12,
        collision_penalty_scale=0.5,
        distance_improvement_scale=0.1,
        goal_reward=10.0,
        early_termination_penalty=10.0,
        timeout_penalty=2.0,
    )
    env.reset()
    frames = [env.render(return_first=True, render_scale=RENDER_SCALE)]
    steps = 0
    while steps < n_steps:
        if np.random.rand() < 0.5:
            action = _sample_nonzero_action(env)
        else:
            action = env.sample_action()
        _, _, done, _ = env.step(action)
        frames.append(env.render(return_first=True, render_scale=RENDER_SCALE))
        steps += 1
        if done.any():
            env.reset()
    _save_mp4(frames, os.path.join(OUT_DIR, "maze_env_sample.mp4"))


if __name__ == "__main__":
    run_mass()
    run_velocity()
    run_maze()
    print(f"\nAll videos written to: {OUT_DIR}")
