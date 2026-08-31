"""Render single-frame snapshots with a clearly-placed action marker so the
upgraded X + enclosing circle can be inspected at a glance."""

import os
import sys

import numpy as np
import torch
import imageio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlca.automata import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_maze import LeniaEnvMaze
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3


OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viz")
os.makedirs(OUT_DIR, exist_ok=True)


def _center_action(env, action_type_idx=0):
    """Build an action hitting the grid center for deterministic visuals."""
    H, W = env.automaton.board_size
    row = H // 2
    col = W // 2
    flat = row * W + col
    return torch.full(
        (env.batch_size, 1),
        action_type_idx * H * W + flat,
        dtype=torch.long,
        device=env.device,
    )


def _save_png(img, path):
    arr = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
    imageio.imwrite(path, arr)
    print(f"  wrote {path}")


def snapshot_mass():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([10], device=device),
        m=torch.tensor([0.165], device=device),
        s=torch.tensor([0.016], device=device),
        betas=[torch.tensor([1.0, 0.75, 0.25, 0.75], device=device)],
    )
    automaton = Lenia(board_size=(128, 128), params=params, device=device)
    env = LeniaEnvTimev3(
        automaton,
        action_value=[0.5, -0.5, 0.0],
        action_radius=10,
        max_steps=50,
        batch_size=1,
    )
    env.reset()
    for _ in range(5):
        env.step(env.sample_action())
    env.step(_center_action(env, action_type_idx=0))  # +0.5 add
    _save_png(env.render(return_first=True, render_scale=5), os.path.join(OUT_DIR, "mass_marker_snapshot.png"))


def snapshot_velocity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([13.0], device=device),
        m=torch.tensor([0.155], device=device),
        s=torch.tensor([0.016], device=device),
        betas=[torch.tensor([1.0], device=device)],
    )
    automaton = Lenia(board_size=(128, 128), params=params, device=device)
    env = LeniaEnvTimeVelocityV3(
        automaton=automaton,
        batch_size=1,
        max_steps=50,
        action_radius=8,
        action_value=[0.5, 0.25, -0.25, -0.5, 0.0],
        action_cost_range=(0.1, 0.5),
        action_cost_changes=False,
        window_size=5,
    )
    env.reset()
    for _ in range(5):
        env.step(env.sample_action())
    env.step(_center_action(env, action_type_idx=3))  # -0.5 remove
    _save_png(env.render(return_first=True, render_scale=5), os.path.join(OUT_DIR, "velocity_marker_snapshot.png"))


def snapshot_maze():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([7], device=device),
        m=torch.tensor([0.23], device=device),
        s=torch.tensor([0.029], device=device),
        betas=[torch.tensor([1.0, 0.5], device=device)],
    )
    automaton = Lenia(board_size=(150, 150), params=params, device=device)
    env = LeniaEnvMaze(
        automaton,
        batch_size=1,
        max_steps=50,
        action_radius=5,
        corridor_width=12,
    )
    env.reset()
    env.step(_center_action(env, action_type_idx=0))  # first non-zero action type
    _save_png(env.render(return_first=True, render_scale=5), os.path.join(OUT_DIR, "maze_marker_snapshot.png"))


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    snapshot_mass()
    snapshot_velocity()
    snapshot_maze()
    print(f"\nAll snapshots written to: {OUT_DIR}")
