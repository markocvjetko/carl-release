"""
Interactive demo for trained DQN agents on LeniaEnvTimev3.

Usage:
    python -m rlca.train.interactive_demo <run_dir> [--model_step STEP]

Controls:
    - Reward Target slider: drag or scroll to change target mass
    - Action Cost slider: drag or scroll to change action cost
    - R / Space: reset the environment
    - P: pause / unpause
    - Q / Escape: quit
"""

import os
import sys
import argparse

import numpy as np
import torch
import pygame
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.environment.utils.wrappers import FrameStack
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.lenia_param_sampler import LeniaParamsSampler


# ── UI constants ──────────────────────────────────────────────────────────────
RENDER_SIZE = 512
PANEL_W = 300
FPS = 15
BG = (30, 30, 30)
SLIDER_BG = (60, 60, 60)
SLIDER_FG = (100, 180, 255)
SLIDER_HANDLE = (220, 220, 220)
TEXT_COLOR = (220, 220, 220)
INFO_COLOR = (180, 180, 180)


class Slider:
    def __init__(self, x, y, w, h, lo, hi, val, label, fmt=".1f"):
        self.rect = pygame.Rect(x, y, w, h)
        self.lo, self.hi = lo, hi
        self.val = val
        self.label = label
        self.fmt = fmt
        self.dragging = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_from_mouse(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_from_mouse(event.pos[0])
        elif event.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if self.rect.collidepoint(mx, my):
                step = (self.hi - self.lo) * 0.02
                self.val = max(self.lo, min(self.hi, self.val + event.y * step))

    def _update_from_mouse(self, mx):
        t = (mx - self.rect.x) / self.rect.w
        t = max(0.0, min(1.0, t))
        self.val = self.lo + t * (self.hi - self.lo)

    def draw(self, surface, font):
        # Label + value
        txt = font.render(f"{self.label}: {self.val:{self.fmt}}", True, TEXT_COLOR)
        surface.blit(txt, (self.rect.x, self.rect.y - 20))

        # Track
        pygame.draw.rect(surface, SLIDER_BG, self.rect, border_radius=4)

        # Filled portion
        t = (self.val - self.lo) / (self.hi - self.lo) if self.hi != self.lo else 0.0
        filled = pygame.Rect(self.rect.x, self.rect.y, int(self.rect.w * t), self.rect.h)
        pygame.draw.rect(surface, SLIDER_FG, filled, border_radius=4)

        # Handle
        hx = self.rect.x + int(self.rect.w * t)
        pygame.draw.circle(surface, SLIDER_HANDLE, (hx, self.rect.centery), self.rect.h // 2 + 2)


def load_run(run_dir, model_step=None):
    """Load config, model, and build environment from a run directory."""
    cfg_path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(cfg_path):
        sys.exit(f"Config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.cuda else "cpu")
    dtype = getattr(torch, cfg.dtype)

    # Find model checkpoint
    model_dir = os.path.join(run_dir, "models")
    if model_step is not None:
        model_path = os.path.join(model_dir, f"model_step_{model_step}.pth")
    else:
        # Pick latest
        ckpts = sorted(
            [f for f in os.listdir(model_dir) if f.endswith(".pth")],
            key=lambda f: int(f.split("_")[-1].split(".")[0]),
        )
        if not ckpts:
            sys.exit(f"No checkpoints in {model_dir}")
        model_path = os.path.join(model_dir, ckpts[-1])
    print(f"Loading model: {model_path}")

    # Automaton
    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([cfg.lenia.R], device=device),
        m=torch.tensor([cfg.lenia.m], device=device),
        s=torch.tensor([cfg.lenia.s], device=device),
        betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
    )
    automaton = Lenia(board_size=tuple(cfg.lenia.board_size), params=params, device=device)

    # Optionally create param sampler for per-episode resampling
    param_sampler = None
    if cfg.lenia.get("param_json_path") is not None:
        param_sampler = LeniaParamsSampler(
            cfg.lenia.param_json_path,
            filter_quad4_only=cfg.lenia.get("param_filter_quad4", False),
            R_override=cfg.lenia.get("param_R_override", None),
        )

    # Environment (batch_size=1 for interactive use)
    env = LeniaEnvTimev3(
        automaton,
        max_steps=cfg.env.max_steps,
        batch_size=1,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=cfg.env.get("return_params", False),
        dtype=dtype,
        sparse_reward=cfg.env.sparse_reward,
        negative_reward=cfg.env.negative_reward,
        no_time=cfg.env.get("no_time", False),
        param_sampler=param_sampler,
    )

    conditioning_dim = env.observation_space()["context_shape"][1]

    if cfg.env.frame_stack > 1:
        env = FrameStack(env, k=cfg.env.frame_stack)

    # Q-network
    q_network = ConditionedUnet(
        input_channels=env.observation_space()["shape"][1],
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    # Handle DataParallel prefix
    new_sd = {}
    for k, v in state_dict.items():
        new_sd[k.removeprefix("module.")] = v
    q_network.load_state_dict(new_sd)
    q_network.eval()

    return cfg, env, q_network, device, dtype


def get_base_env(env):
    """Walk wrapper chain to get the base LeniaEnvTimev3."""
    e = env
    while hasattr(e, "env"):
        e = e.env
    return e


def main():
    parser = argparse.ArgumentParser(description="Interactive Lenia DQN demo")
    parser.add_argument("run_dir", type=str, help="Path to the run directory")
    parser.add_argument("--model_step", type=int, default=None, help="Checkpoint step (default: latest)")
    args = parser.parse_args()

    cfg, env, q_network, device, dtype = load_run(args.run_dir, args.model_step)
    base_env = get_base_env(env)

    # Reward target range for slider
    rt_min = min(lo for lo, hi in cfg.env.reward_target_range)
    rt_max = max(hi for lo, hi in cfg.env.reward_target_range)
    # Extend slider range a bit beyond training distribution
    slider_rt_min = max(0, rt_min - 50)
    slider_rt_max = rt_max + 100

    ac_min, ac_max = cfg.env.action_cost_range
    slider_ac_max = max(ac_max, 1.0)

    # ── Pygame setup ──────────────────────────────────────────────────────────
    pygame.init()
    win_w = RENDER_SIZE + PANEL_W
    win_h = RENDER_SIZE
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("Lenia DQN Interactive Demo")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 16)
    font_big = pygame.font.SysFont("monospace", 20, bold=True)

    # Sliders
    sx = RENDER_SIZE + 20
    sw = PANEL_W - 40
    rt_init = (rt_min + rt_max) / 2
    slider_rt = Slider(sx, 80, sw, 16, slider_rt_min, slider_rt_max, rt_init, "Reward Target", ".0f")
    slider_ac = Slider(sx, 150, sw, 16, 0.0, slider_ac_max, (ac_min + ac_max) / 2, "Action Cost", ".2f")

    # Initial reset
    obs, _ = env.reset()
    base_env.reward_target.fill_(slider_rt.val)
    base_env.action_cost.fill_(slider_ac.val)
    obs["context"] = base_env._get_context()

    paused = False
    step_count = 0
    episode_return = 0.0
    last_reward = 0.0
    grid_sum = 0.0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key in (pygame.K_r, pygame.K_SPACE):
                    obs, _ = env.reset()
                    base_env.reward_target.fill_(slider_rt.val)
                    base_env.action_cost.fill_(slider_ac.val)
                    obs["context"] = base_env._get_context()
                    step_count = 0
                    episode_return = 0.0
                    last_reward = 0.0
                elif event.key == pygame.K_p:
                    paused = not paused

            slider_rt.handle_event(event)
            slider_ac.handle_event(event)

        # Update context live (even while stepping)
        base_env.reward_target.fill_(slider_rt.val)
        base_env.action_cost.fill_(slider_ac.val)
        obs["context"] = base_env._get_context()

        # Agent step
        if not paused and step_count < cfg.env.max_steps:
            with torch.no_grad():
                q_values = q_network(obs)
                q_flat = q_values.reshape(1, -1)
                action = torch.argmax(q_flat, dim=1).unsqueeze(1)

            next_obs, reward, done, info = env.step(action)
            # Rewrite context with current slider values
            base_env.reward_target.fill_(slider_rt.val)
            base_env.action_cost.fill_(slider_ac.val)
            next_obs["context"] = base_env._get_context()

            last_reward = reward.item()
            episode_return += last_reward
            grid_sum = info.get("grid_sum", base_env.state.sum()).item() if isinstance(info.get("grid_sum"), torch.Tensor) else base_env.state.sum().item()
            step_count += 1
            obs = next_obs

            if done.any():
                paused = True  # Auto-pause at episode end

        # ── Render grid ───────────────────────────────────────────────────────
        state_np = base_env.state[0, 0].detach().cpu().numpy()  # (H, W)
        # Colormap: viridis-like via simple mapping
        img = np.stack([state_np * 0.267, state_np * 0.675, state_np * 0.565 + 0.1 * (1 - state_np)], axis=-1)
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        surf = pygame.transform.scale(surf, (RENDER_SIZE, RENDER_SIZE))
        screen.blit(surf, (0, 0))

        # ── Panel ─────────────────────────────────────────────────────────────
        panel_rect = pygame.Rect(RENDER_SIZE, 0, PANEL_W, win_h)
        pygame.draw.rect(screen, BG, panel_rect)

        # Title
        title = font_big.render("Lenia DQN Demo", True, TEXT_COLOR)
        screen.blit(title, (sx, 20))

        # Sliders
        slider_rt.draw(screen, font)
        slider_ac.draw(screen, font)

        # Info
        y = 200
        lines = [
            f"Step: {step_count} / {cfg.env.max_steps}",
            f"Grid Sum (M): {grid_sum:.1f}",
            f"Target (tau): {slider_rt.val:.0f}",
            f"|M - tau|: {abs(grid_sum - slider_rt.val):.1f}",
            f"",
            f"Last reward: {last_reward:.4f}",
            f"Ep. return:  {episode_return:.3f}",
            f"",
            f"{'PAUSED' if paused else 'RUNNING'}",
            f"",
            f"[R/Space] Reset",
            f"[P] Pause/Resume",
            f"[Q/Esc] Quit",
        ]
        for line in lines:
            color = INFO_COLOR if not line.startswith("PAUSED") else (255, 200, 80)
            txt = font.render(line, True, color)
            screen.blit(txt, (sx, y))
            y += 22

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
