"""
Interactive Lenia sandbox demo.

The user acts as the agent: clicking on the canvas applies actions.
Update rules can be randomized or selected from a JSON parameter file.
Action radius, value, and mode are adjustable via the UI.

Usage:
    python -m rlca.train.interactive_sandbox [--json PATH] [--board-size 200] [--R-override 18]

Controls:
    - Left-click on canvas: apply action once at cursor
    - S: single step (advance one Lenia step, useful while paused)
    - R / Space: reset state (random pattern)
    - P: pause / resume evolution
    - N: randomize rule
    - Q / Escape: quit
"""

import argparse
import random as pyrandom

import numpy as np
import torch
import pygame

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.utils.lenia_param_sampler import LeniaParamsSampler


# ── UI constants ─────────────────────────────────────────────────────────────
RENDER_SIZE = 600
PANEL_W = 320
FPS = 30
BG = (30, 30, 30)
SLIDER_BG = (60, 60, 60)
SLIDER_FG = (100, 180, 255)
SLIDER_HANDLE = (220, 220, 220)
TEXT_COLOR = (220, 220, 220)
INFO_COLOR = (180, 180, 180)
BTN_BG = (70, 70, 70)
BTN_HOVER = (90, 90, 90)
BTN_TEXT = (230, 230, 230)
RADIO_ACTIVE = (100, 200, 120)
RADIO_INACTIVE = (80, 80, 80)


class Slider:
    def __init__(self, x, y, w, h, lo, hi, val, label, fmt=".1f", step=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.lo, self.hi = lo, hi
        self.val = val
        self.label = label
        self.fmt = fmt
        self.step = step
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
                inc = self.step if self.step else (self.hi - self.lo) * 0.02
                self.val = max(self.lo, min(self.hi, self.val + event.y * inc))

    def _update_from_mouse(self, mx):
        t = max(0.0, min(1.0, (mx - self.rect.x) / self.rect.w))
        self.val = self.lo + t * (self.hi - self.lo)
        if self.step:
            self.val = round(self.val / self.step) * self.step
            self.val = max(self.lo, min(self.hi, self.val))

    def draw(self, surface, font):
        txt = font.render(f"{self.label}: {self.val:{self.fmt}}", True, TEXT_COLOR)
        surface.blit(txt, (self.rect.x, self.rect.y - 18))
        pygame.draw.rect(surface, SLIDER_BG, self.rect, border_radius=4)
        t = (self.val - self.lo) / (self.hi - self.lo) if self.hi != self.lo else 0.0
        filled = pygame.Rect(self.rect.x, self.rect.y, int(self.rect.w * t), self.rect.h)
        pygame.draw.rect(surface, SLIDER_FG, filled, border_radius=4)
        hx = self.rect.x + int(self.rect.w * t)
        pygame.draw.circle(surface, SLIDER_HANDLE, (hx, self.rect.centery), self.rect.h // 2 + 2)


class Button:
    def __init__(self, x, y, w, h, label):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label

    def draw(self, surface, font):
        mx, my = pygame.mouse.get_pos()
        bg = BTN_HOVER if self.rect.collidepoint(mx, my) else BTN_BG
        pygame.draw.rect(surface, bg, self.rect, border_radius=5)
        pygame.draw.rect(surface, TEXT_COLOR, self.rect, width=1, border_radius=5)
        txt = font.render(self.label, True, BTN_TEXT)
        tx = self.rect.x + (self.rect.w - txt.get_width()) // 2
        ty = self.rect.y + (self.rect.h - txt.get_height()) // 2
        surface.blit(txt, (tx, ty))

    def clicked(self, event):
        return (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self.rect.collidepoint(event.pos)
        )


class RadioGroup:
    def __init__(self, x, y, w, h_each, labels, active=0):
        self.labels = labels
        self.active = active
        self.rects = []
        for i in range(len(labels)):
            self.rects.append(pygame.Rect(x, y + i * (h_each + 4), w, h_each))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, r in enumerate(self.rects):
                if r.collidepoint(event.pos):
                    self.active = i
                    return True
        return False

    def draw(self, surface, font):
        for i, (r, label) in enumerate(zip(self.rects, self.labels)):
            bg = RADIO_ACTIVE if i == self.active else RADIO_INACTIVE
            pygame.draw.rect(surface, bg, r, border_radius=4)
            txt = font.render(label, True, BTN_TEXT)
            tx = r.x + (r.w - txt.get_width()) // 2
            ty = r.y + (r.h - txt.get_height()) // 2
            surface.blit(txt, (tx, ty))


class InteractiveSandbox:

    def __init__(self, json_path, board_size=(200, 200), R_override=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.board_size = board_size

        self.sampler = LeniaParamsSampler(json_path, R_override=R_override)
        self.current_rule_idx = 0

        params = self._params_from_idx(0)
        self.automaton = Lenia(board_size=board_size, params=params, device=self.device)
        self.state = self.automaton.init_state_random(batch_size=1, pattern_size=50)

        self.action_radius = 8
        self.action_value = 0.5
        self.action_mode = 0  # 0=add, 1=remove, 2=set
        self.running = True
        self.steps_per_frame = 1

        self._update_circle_mask()

    def _params_from_idx(self, idx):
        p = self.sampler.params_list[idx]
        R = self.sampler.R_override if self.sampler.R_override else p["k_size"] // 2
        return BatchedLeniaParams(
            dt=torch.tensor([0.1], device=self.device),
            R=torch.tensor([float(R)], device=self.device),
            m=torch.tensor([p["mu"]], device=self.device),
            s=torch.tensor([p["sigma"]], device=self.device),
            betas=[torch.tensor(p["beta"], dtype=torch.float32, device=self.device)],
        )

    def _set_rule(self, idx):
        idx = max(0, min(idx, len(self.sampler.params_list) - 1))
        self.current_rule_idx = idx
        params = self._params_from_idx(idx)
        self.automaton.update_params(params)

    def _update_circle_mask(self):
        r = self.action_radius
        y = torch.arange(-r, r + 1, device=self.device)
        x = torch.arange(-r, r + 1, device=self.device)
        dy, dx = torch.meshgrid(y, x, indexing="ij")
        mask = (dy**2 + dx**2) <= r**2
        self.circle_dy = dy[mask]
        self.circle_dx = dx[mask]

    def _apply_click(self, row, col):
        rows, cols = self.board_size
        tr = (int(row) + self.circle_dy.long()) % rows
        tc = (int(col) + self.circle_dx.long()) % cols

        if self.action_mode == 0:  # add
            cur = self.state[0, 0, tr, tc]
            self.state[0, 0, tr, tc] = torch.clamp(cur + self.action_value, 0, 1)
        elif self.action_mode == 1:  # remove
            cur = self.state[0, 0, tr, tc]
            self.state[0, 0, tr, tc] = torch.clamp(cur - self.action_value, 0, 1)
        else:  # set
            self.state[0, 0, tr, tc] = self.action_value

    def _rule_info_lines(self):
        p = self.sampler.params_list[self.current_rule_idx]
        R = self.sampler.R_override if self.sampler.R_override else p["k_size"] // 2
        beta_str = ", ".join(f"{b:.2f}" for b in p["beta"])
        return [
            f"Rule #{self.current_rule_idx} / {len(self.sampler.params_list)-1}",
            f"  m = {p['mu']:.4f}",
            f"  s = {p['sigma']:.4f}",
            f"  R = {R}",
            f"  beta = [{beta_str}]",
        ]

    def run(self):
        pygame.init()
        win_w = RENDER_SIZE + PANEL_W
        win_h = RENDER_SIZE
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Lenia Interactive Sandbox")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("monospace", 14)
        font_title = pygame.font.SysFont("monospace", 18, bold=True)

        sx = RENDER_SIZE + 15
        sw = PANEL_W - 30

        # Action mode radio
        mode_radio = RadioGroup(sx, 50, sw // 3 - 4, 28, ["Add", "Remove", "Set"], active=0)

        # Sliders
        slider_radius = Slider(sx, 140, sw, 14, 1, 40, self.action_radius, "Action Radius", ".0f", step=1)
        slider_value = Slider(sx, 195, sw, 14, 0.0, 1.0, self.action_value, "Action Value", ".2f")
        slider_spf = Slider(sx, 250, sw, 14, 1, 20, self.steps_per_frame, "Steps/Frame", ".0f", step=1)
        slider_rule = Slider(
            sx, 305, sw, 14, 0, len(self.sampler.params_list) - 1,
            0, "Rule Index", ".0f", step=1
        )

        # Buttons
        btn_random = Button(sx, 345, sw // 2 - 5, 32, "Random Rule")
        btn_reset = Button(sx + sw // 2 + 5, 345, sw // 2 - 5, 32, "Reset State")
        btn_pause = Button(sx, 385, sw, 32, "Pause / Resume [P]")

        sliders = [slider_radius, slider_value, slider_spf, slider_rule]

        alive = True

        while alive:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    alive = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        alive = False
                    elif event.key in (pygame.K_r, pygame.K_SPACE):
                        self.state = self.automaton.init_state_random(batch_size=1, pattern_size=50)
                    elif event.key == pygame.K_p:
                        self.running = not self.running
                    elif event.key == pygame.K_s:
                        self.state = self.automaton.step(self.state)
                    elif event.key == pygame.K_n:
                        idx = pyrandom.randint(0, len(self.sampler.params_list) - 1)
                        self._set_rule(idx)
                        slider_rule.val = idx

                # Buttons
                if btn_random.clicked(event):
                    idx = pyrandom.randint(0, len(self.sampler.params_list) - 1)
                    self._set_rule(idx)
                    slider_rule.val = idx
                if btn_reset.clicked(event):
                    self.state = self.automaton.init_state_random(batch_size=1, pattern_size=50)
                if btn_pause.clicked(event):
                    self.running = not self.running

                # Radio
                mode_radio.handle_event(event)
                self.action_mode = mode_radio.active

                # Sliders
                for s in sliders:
                    s.handle_event(event)

                # Canvas click (single action per click)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if event.pos[0] < RENDER_SIZE:
                        scale = self.board_size[0] / RENDER_SIZE
                        row = event.pos[1] * scale
                        col = event.pos[0] * scale
                        self._apply_click(row, col)

            # Update from sliders
            self.action_radius = int(slider_radius.val)
            self.action_value = slider_value.val
            self.steps_per_frame = int(slider_spf.val)
            new_rule = int(slider_rule.val)
            if new_rule != self.current_rule_idx:
                self._set_rule(new_rule)

            self._update_circle_mask()

            # Evolve
            if self.running:
                for _ in range(self.steps_per_frame):
                    self.state = self.automaton.step(self.state)

            # ── Render ────────────────────────────────────────────────────────
            state_np = self.state[0, 0].detach().cpu().numpy()

            # Viridis-ish colormap
            r_ch = np.clip(state_np * 0.267 + 0.05, 0, 1)
            g_ch = np.clip(state_np * 0.675, 0, 1)
            b_ch = np.clip(state_np * 0.565 + 0.12 * (1 - state_np), 0, 1)
            img = np.stack([r_ch, g_ch, b_ch], axis=-1)
            img = (img * 255).astype(np.uint8)

            surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
            surf = pygame.transform.scale(surf, (RENDER_SIZE, RENDER_SIZE))
            screen.blit(surf, (0, 0))

            # Draw cursor circle on canvas
            mx, my = pygame.mouse.get_pos()
            if mx < RENDER_SIZE:
                pixel_radius = int(self.action_radius * RENDER_SIZE / self.board_size[0])
                pygame.draw.circle(screen, (255, 255, 255), (mx, my), pixel_radius, 1)

            # ── Panel ─────────────────────────────────────────────────────────
            panel_rect = pygame.Rect(RENDER_SIZE, 0, PANEL_W, win_h)
            pygame.draw.rect(screen, BG, panel_rect)

            # Title
            title = font_title.render("Lenia Sandbox", True, TEXT_COLOR)
            screen.blit(title, (sx, 15))

            # Action mode label
            lbl = font.render("Action Mode:", True, TEXT_COLOR)
            screen.blit(lbl, (sx, 36))
            mode_radio.draw(screen, font)

            # Sliders
            for s in sliders:
                s.draw(screen, font)

            # Buttons
            btn_random.draw(screen, font)
            btn_reset.draw(screen, font)
            btn_pause.draw(screen, font)

            # Rule info
            y = 430
            for line in self._rule_info_lines():
                txt = font.render(line, True, INFO_COLOR)
                screen.blit(txt, (sx, y))
                y += 18

            # Mass and status
            y += 10
            mass = state_np.sum()
            status_lines = [
                f"Mass: {mass:.1f}",
                f"Status: {'RUNNING' if self.running else 'PAUSED'}",
                "",
                "Keys: [S] Single step",
                "      [N] Random rule",
                "      [R/Space] Reset",
                "      [P] Pause/Resume",
                "      [Q/Esc] Quit",
            ]
            for line in status_lines:
                color = INFO_COLOR
                if "PAUSED" in line:
                    color = (255, 200, 80)
                elif "RUNNING" in line:
                    color = (100, 220, 120)
                txt = font.render(line, True, color)
                screen.blit(txt, (sx, y))
                y += 18

            pygame.display.flip()
            clock.tick(FPS)

        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Interactive Lenia Sandbox")
    parser.add_argument(
        "--json", type=str,
        default="rlca/utils/lenia-explorer/lenia_params_diverse.json",
        help="Path to parameter JSON file",
    )
    parser.add_argument("--board-size", type=int, default=200)
    parser.add_argument("--R-override", type=float, default=None)
    args = parser.parse_args()

    demo = InteractiveSandbox(
        json_path=args.json,
        board_size=(args.board_size, args.board_size),
        R_override=args.R_override,
    )
    demo.run()


if __name__ == "__main__":
    main()
