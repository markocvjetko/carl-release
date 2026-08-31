"""
Interactive demo for Lenia directional-velocity environment.

Uses LeniaEnvTimeVelocityV3:
- Click on the Lenia grid to apply actions.
- Shows current reward over time.
- Plots target direction (per-episode) and current velocity vector
  (CoM displacement over the last `window_size` frames).
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Circle
import matplotlib.gridspec as gridspec
from collections import deque

from rlca.automata.lenia import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_time_velocity_v3 import (
    LeniaEnvTimeVelocityV3,
)
from rlca.utils import viz_style


class InteractiveVelocityDemo:
    """Interactive demo for LeniaEnvTimeVelocityV3 with vector visualization."""

    def __init__(self, board_size=(128, 128), history_length=200, window_size=5):
        self.board_size = board_size
        self.history_length = history_length
        self.window_size = window_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Environment and automaton
        self._setup_environment()

        # State
        self.paused = False
        self.step_count = 0
        self._prev_state = None

        # History for plotting
        self.history = {
            "reward": deque(maxlen=history_length),
            "cos_sim": deque(maxlen=history_length),
        }

        # Matplotlib figure
        self._setup_figure()

    def _setup_environment(self):
        """Initialize Lenia automaton and velocity environment."""
        params = BatchedLeniaParams(
            dt=torch.tensor([0.1], device=self.device),
            R=torch.tensor([13.0], device=self.device),
            m=torch.tensor([0.155], device=self.device),
            s=torch.tensor([0.016], device=self.device),
            betas=[torch.tensor([1.0], device=self.device)],
        )
        self.automaton = Lenia(
            board_size=self.board_size,
            params=params,
            device=self.device,
        )

        self.env = LeniaEnvTimeVelocityV3(
            automaton=self.automaton,
            batch_size=1,
            max_steps=10_000,
            action_radius=5,
            action_value=[0.5, 0.25, -0.25, -0.5, 0.0],
            action_cost_range=(0.1, 0.5),
            action_cost_changes=False,
            window_size=self.window_size,
            dtype=torch.float32,
        )

        # Index of action type to apply on click (0..len(action_value)-1)
        self.current_action_idx = 0

    def _setup_figure(self):
        """Create the matplotlib figure layout."""
        self.fig = plt.figure(figsize=(14, 6))
        self.fig.suptitle(
            "Lenia Directional Velocity Demo", fontsize=14, fontweight="bold"
        )

        gs = gridspec.GridSpec(2, 3, figure=self.fig, hspace=0.35, wspace=0.35)

        # Main Lenia display
        self.ax_lenia = self.fig.add_subplot(gs[:, 0])
        self.ax_lenia.set_title("Lenia Grid (click to act)")
        self.im_lenia = self.ax_lenia.imshow(
            np.zeros((*self.board_size, 3)),
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        self.ax_lenia.set_xticks([])
        self.ax_lenia.set_yticks([])

        # Action radius indicator (edge color updates to add/remove per click)
        self.action_circle = Circle(
            (0, 0),
            self.env.action_radius,
            fill=False,
            color=viz_style.NOOP_COLOR_HEX,
            linewidth=2,
            visible=False,
        )
        self.ax_lenia.add_patch(self.action_circle)

        # Vectors plot: target direction vs current velocity
        self.ax_vectors = self.fig.add_subplot(gs[0, 1])
        self.ax_vectors.set_title("Target vs Current Velocity")
        self.ax_vectors.set_xlim(-1.1, 1.1)
        self.ax_vectors.set_ylim(-1.1, 1.1)
        self.ax_vectors.set_aspect("equal")
        self.ax_vectors.axhline(0, color="gray", linewidth=0.5)
        self.ax_vectors.axvline(0, color="gray", linewidth=0.5)
        self.vec_target = self.ax_vectors.quiver(
            [0], [0], [0], [0], angles="xy", scale_units="xy", scale=1,
            color=viz_style.TARGET_COLOR_HEX,
        )
        self.vec_current = self.ax_vectors.quiver(
            [0], [0], [0], [0], angles="xy", scale_units="xy", scale=1,
            color=viz_style.CURRENT_COLOR_HEX,
        )
        self.ax_vectors.legend(
            [self.vec_target, self.vec_current],
            ["Target direction", "Current velocity"],
            loc="upper left",
            fontsize=8,
        )

        # Reward history
        self.ax_reward = self.fig.add_subplot(gs[1, 1])
        self.ax_reward.set_title("Reward over time")
        self.ax_reward.set_xlabel("Steps")
        self.ax_reward.set_ylabel("Reward")
        self.line_reward, = self.ax_reward.plot([], [], "b-", linewidth=1, label="total")
        self.ax_reward.legend(fontsize=8, loc="upper left")

        # Raw projection history
        self.ax_proj = self.fig.add_subplot(gs[:, 2])
        self.ax_proj.set_title("Projected displacement (delta·dir)")
        self.ax_proj.set_xlabel("Steps")
        self.ax_proj.set_ylabel("Projection")
        self.line_proj, = self.ax_proj.plot([], [], "g-", linewidth=1, label="cos_sim")
        self.ax_proj.legend(fontsize=8, loc="upper left")

        # Buttons
        ax_reset = self.fig.add_axes([0.15, 0.02, 0.08, 0.05])
        self.btn_reset = Button(ax_reset, "Reset")
        self.btn_reset.on_clicked(self._on_reset)

        ax_pause = self.fig.add_axes([0.26, 0.02, 0.08, 0.05])
        self.btn_pause = Button(ax_pause, "Pause")
        self.btn_pause.on_clicked(self._on_pause)

        ax_step = self.fig.add_axes([0.37, 0.02, 0.08, 0.05])
        self.btn_step = Button(ax_step, "Step (no-op)")
        self.btn_step.on_clicked(self._on_step)

        ax_action_up = self.fig.add_axes([0.48, 0.02, 0.08, 0.05])
        self.btn_action_up = Button(ax_action_up, "Action+")
        self.btn_action_up.on_clicked(self._on_action_up)

        ax_action_down = self.fig.add_axes([0.59, 0.02, 0.08, 0.05])
        self.btn_action_down = Button(ax_action_down, "Action-")
        self.btn_action_down.on_clicked(self._on_action_down)

        # Action type label
        ax_action_label = self.fig.add_axes([0.70, 0.02, 0.15, 0.05])
        ax_action_label.axis("off")
        self.action_label_text = ax_action_label.text(
            0.5, 0.5, "", ha="center", va="center", fontsize=10, fontweight="bold"
        )
        self._update_action_label()

        # Connect click handler
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        # Initialize environment and plots
        self._reset_environment()
        self._update_display()

    def _reset_environment(self):
        """Reset the environment and clear histories."""
        self.obs, _ = self.env.reset()
        self.step_count = 0
        self._prev_state = None
        for key in self.history:
            self.history[key].clear()

    def _compute_velocity_vector(self):
        """
        Compute current velocity vector from env.com_history using
        toroidal displacement (shortest path on torus).

        Returns:
            numpy array (2,) giving displacement over window, normalized
            by grid extent to lie roughly in [-1, 1].
        """
        H, W = self.env.automaton.board_size
        grid_extent = float(max(H, W))
        history = self.env.com_history  # (B, window_size, 2)
        if history is None:
            return np.array([0.0, 0.0], dtype=np.float32)

        com_hist = history[0]  # (window_size, 2)
        com_new = com_hist[-1]
        com_old = com_hist[0]

        # Toroidal displacement: shortest path on torus
        delta = (com_new - com_old).detach().cpu().numpy()
        sizes = np.array([H, W], dtype=np.float32)

        # Wrap to shortest path
        delta = np.where(delta > sizes / 2, delta - sizes, delta)
        delta = np.where(delta < -sizes / 2, delta + sizes, delta)

        vel_vec = delta / grid_extent
        return vel_vec.astype(np.float32)

    def _update_display(self):
        """Update all visual elements."""
        # Lenia image
        image = self.env.render(return_first=True)
        if image.ndim == 3 and image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        self.im_lenia.set_data(image)

        # Update vectors
        direction = self.env.direction[0].detach().cpu().numpy()
        dir_norm = np.linalg.norm(direction) + 1e-8
        direction /= dir_norm

        vel_vec = self._compute_velocity_vector()

        # Remove old quivers and re-draw
        self.vec_target.remove()
        self.vec_current.remove()
        self.vec_target = self.ax_vectors.quiver(
            [0], [0], [direction[1]], [direction[0]],  # (dx, dy) in (x,y) coords
            angles="xy",
            scale_units="xy",
            scale=1,
            color=viz_style.TARGET_COLOR_HEX,
        )
        self.vec_current = self.ax_vectors.quiver(
            [0], [0], [vel_vec[1]], [vel_vec[0]],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=viz_style.CURRENT_COLOR_HEX,
        )

        # Reward history
        x = list(range(len(self.history["reward"])))
        self.line_reward.set_data(x, list(self.history["reward"]))
        if x:
            self.ax_reward.set_xlim(0, max(self.history_length, len(x)))
            self.ax_reward.relim()
            self.ax_reward.autoscale_view(scaley=True)

        # Projection history
        x_proj = list(range(len(self.history["cos_sim"])))
        self.line_proj.set_data(x_proj, list(self.history["cos_sim"]))
        if x_proj:
            self.ax_proj.set_xlim(0, max(self.history_length, len(x_proj)))
            self.ax_proj.relim()
            self.ax_proj.autoscale_view(scaley=True)

        # Update title with latest reward
        if self.history["reward"]:
            last_r = self.history["reward"][-1]
        else:
            last_r = 0.0
        self.ax_lenia.set_title(
            f"Lenia Grid (click to act) | Step {self.step_count} | Reward {last_r:.3f}"
        )

        self.fig.canvas.draw_idle()

    def _apply_action_at(self, row, col, action_type_idx=None):
        """Apply an action of a given type at grid coordinates (row, col)."""
        if action_type_idx is None:
            action_type_idx = self.current_action_idx

        rows, cols = self.board_size
        flat_idx = row * cols + col
        action = action_type_idx * (rows * cols) + flat_idx
        action_tensor = torch.tensor([[action]], device=self.device, dtype=torch.int64)

        self.obs, reward, done, info = self.env.step(action_tensor)
        self.step_count += 1

        # Update action circle (color reflects add/remove polarity)
        action_val = float(self.env.action_value[action_type_idx].item())
        self.action_circle.center = (col, row)
        self.action_circle.set_edgecolor(viz_style.action_color_hex(action_val))
        self.action_circle.set_visible(True)

        # Store reward info
        # total scalar reward (B=1)
        total_r = reward.detach().cpu().numpy()[0]
        self.history["reward"].append(float(total_r))

        cos_sim = info["reward"].get("cos_sim", torch.zeros_like(reward))
        cos_scalar = cos_sim.detach().cpu().numpy()[0]
        self.history["cos_sim"].append(float(cos_scalar))

    def _on_click(self, event):
        """Mouse click handler on Lenia grid."""
        if event.inaxes != self.ax_lenia:
            return
        if event.xdata is None or event.ydata is None:
            return

        x, y = event.xdata, event.ydata
        col = int(np.clip(x, 0, self.board_size[1] - 1))
        row = int(np.clip(y, 0, self.board_size[0] - 1))

        self._apply_action_at(row, col)
        self._update_display()

    def _on_reset(self, event):
        """Reset button callback."""
        self._reset_environment()
        self.action_circle.set_visible(False)
        self._update_display()

    def _on_pause(self, event):
        """Pause/resume button callback."""
        self.paused = not self.paused
        self.btn_pause.label.set_text("Resume" if self.paused else "Pause")

    def _on_step(self, event):
        """Manual step with no-op action (last action type)."""
        if not self.paused:
            # Only allow manual stepping while paused
            return

        rows, cols = self.board_size
        no_op_idx = len(self.env.action_value) - 1
        flat_idx = 0
        action = no_op_idx * (rows * cols) + flat_idx
        action_tensor = torch.tensor([[action]], device=self.device, dtype=torch.int64)

        self.obs, reward, done, info = self.env.step(action_tensor)
        self.step_count += 1

        total_r = reward.detach().cpu().numpy()[0]
        self.history["reward"].append(float(total_r))
        cos_sim = info["reward"].get("cos_sim", torch.zeros_like(reward))
        cos_scalar = cos_sim.detach().cpu().numpy()[0]
        self.history["cos_sim"].append(float(cos_scalar))

        self._update_display()

    def _update_action_label(self):
        """Update the action label text to show current action type."""
        val = self.env.action_value[self.current_action_idx].item()
        sign = "+" if val >= 0 else ""
        self.action_label_text.set_text(f"Action: {sign}{val:.2f}")
        self.fig.canvas.draw_idle()

    def _on_action_up(self, event):
        """Increase action type index."""
        self.current_action_idx = min(
            self.current_action_idx + 1, len(self.env.action_value) - 1
        )
        self._update_action_label()

    def _on_action_down(self, event):
        """Decrease action type index."""
        self.current_action_idx = max(self.current_action_idx - 1, 0)
        self._update_action_label()

    def run(self, auto_evolve=False, interval=100):
        """
        Run the interactive demo.

        Args:
            auto_evolve: If True, use a timer to auto-step with no-op actions.
            interval: Milliseconds between auto steps.
        """
        if auto_evolve:
            from matplotlib.animation import FuncAnimation

            def _anim_step(_frame):
                if not self.paused:
                    self._on_step(None)
                return [self.im_lenia]

            self.anim = FuncAnimation(
                self.fig,
                _anim_step,
                interval=interval,
                blit=False,
                cache_frame_data=False,
            )

        plt.show()


def main():
    print("Interactive Lenia Directional Velocity Demo")
    print("=" * 50)
    print("Controls:")
    print("  - Click on the grid to apply an action at that location.")
    print("  - Action+/Action-: cycle through discrete action magnitudes.")
    print("  - Reset: start a new episode (new random target direction).")
    print("  - Pause/Resume: toggle auto stepping when enabled.")
    print("  - Step (no-op): when paused, evolve without applying an action.")
    print()
    print("Plots:")
    print("  - Left: Lenia grid with last action location.")
    print("  - Top middle: target direction vector vs current velocity vector.")
    print("  - Bottom middle: total reward over time.")
    print("  - Right: raw projected displacement (delta·direction).")

    demo = InteractiveVelocityDemo(board_size=(64, 64), history_length=300, window_size=5)
    demo.run(auto_evolve=False, interval=100)


if __name__ == "__main__":
    main()

