"""
Interactive demo: watch the trained mass-task agent steer a Lenia pattern's
total mass toward a target value (Play/Step/Reset, target-mass and
action-cost sliders).
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
from collections import deque
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_mass import LeniaMassEnv
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils import viz_style, paths
from rlca.utils.lenia_param_sampler import LeniaParamsSampler


class FrameStackBuffer:
    """Simple frame stack buffer for observation stacking."""

    def __init__(self, k, channels, height, width, device, dtype):
        self.k = k
        self.channels = channels
        self.height = height
        self.width = width
        self.device = device
        self.dtype = dtype
        self.frames = None
        self._reset_buffer()

    def _reset_buffer(self):
        self.frames = torch.zeros(
            (1, self.channels * self.k, self.height, self.width),
            device=self.device, dtype=self.dtype,
        )

    def reset(self, initial_state):
        self._reset_buffer()
        for i in range(self.k):
            self.frames[:, i * self.channels:(i + 1) * self.channels, :, :] = initial_state

    def update(self, new_state):
        self.frames = torch.cat([self.frames[:, self.channels:, :, :], new_state], dim=1)

    def get(self):
        return self.frames.clone()


class InteractiveMassDemo:
    """Interactive demo: watch a trained agent maintain a Lenia pattern's target mass."""

    def __init__(self, checkpoint_path, config_path=None, history_length=300):
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.history_length = history_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cfg = self._load_config()
        self.dtype = getattr(torch, self.cfg.dtype)
        self._setup_environment()
        self._load_model()

        self.paused = True
        self.step_count = 0
        self._last_action = None
        self._last_q_values = None

        self.history = {
            "reward": deque(maxlen=history_length),
            "mass_reward": deque(maxlen=history_length),
            "action_cost": deque(maxlen=history_length),
            "current_mass": deque(maxlen=history_length),
            "target_mass": deque(maxlen=history_length),
        }

        self._reset_episode()
        self._setup_figure()

    # ------------------------------------------------------------------
    # Config & setup
    # ------------------------------------------------------------------

    def _load_config(self):
        if self.config_path:
            cfg = OmegaConf.load(self.config_path)
        else:
            checkpoint_dir = os.path.dirname(self.checkpoint_path)
            run_dir = os.path.dirname(checkpoint_dir)
            config_path = os.path.join(run_dir, "config.yaml")
            if not os.path.exists(config_path):
                raise FileNotFoundError(
                    f"Config not found at {config_path}. Provide --config."
                )
            cfg = OmegaConf.load(config_path)
            print(f"Loaded config from {config_path}")
        return cfg

    def _setup_environment(self):
        """Create the Lenia automaton and mass-maintenance environment."""
        params = BatchedLeniaParams(
            dt=torch.tensor([self.cfg.lenia.dt], device=self.device),
            R=torch.tensor([self.cfg.lenia.R], device=self.device),
            m=torch.tensor([self.cfg.lenia.m], device=self.device),
            s=torch.tensor([self.cfg.lenia.s], device=self.device),
            betas=[torch.tensor(list(self.cfg.lenia.betas), device=self.device)],
        )
        board_size = tuple(self.cfg.lenia.board_size)
        self.automaton = Lenia(board_size=board_size, params=params, device=self.device)

        # Resample a fresh Lenia rule from the same pool used in training on
        # every reset, so the agent sees the parameter distribution (and
        # per-episode context) it was actually trained on.
        default_param_json = str(paths.DATA_DIR / "lenia_params_diverse.json")
        param_json_path = self.cfg.lenia.get("param_json_path", default_param_json)
        param_sampler = LeniaParamsSampler(
            param_json_path,
            filter_quad4_only=self.cfg.lenia.get("param_filter_quad4", False),
            R_override=self.cfg.lenia.get("param_R_override", None),
        )

        self.env = LeniaMassEnv(
            automaton=self.automaton,
            batch_size=1,
            max_steps=self.cfg.env.max_steps,
            action_radius=self.cfg.env.action_radius,
            action_value=list(self.cfg.env.action_value),
            action_cost_range=tuple(self.cfg.env.action_cost_range),
            action_cost_changes=self.cfg.env.action_cost_changes,
            reward_target_range=tuple(tuple(iv) for iv in self.cfg.env.reward_target_range),
            return_params=self.cfg.env.get("return_params", False),
            dtype=self.dtype,
            sparse_reward=self.cfg.env.get("sparse_reward", False),
            negative_reward=self.cfg.env.get("negative_reward", False),
            no_time=self.cfg.env.get("no_time", False),
            param_sampler=param_sampler,
        )

        self.frame_stack_k = self.cfg.env.frame_stack
        H, W = board_size
        self.frame_buffer = FrameStackBuffer(
            k=self.frame_stack_k, channels=1, height=H, width=W,
            device=self.device, dtype=self.dtype,
        )

    def _load_model(self):
        obs_space = self.env.observation_space()
        conditioning_dim = obs_space["context_shape"][1]

        self.q_network = ConditionedUnet(
            input_channels=self.frame_stack_k,
            output_channels=len(self.cfg.env.action_value),
            encoder_channels=list(self.cfg.model.encoder_channels),
            conditioning_dim=conditioning_dim,
            bottleneck_channels=self.cfg.model.bottleneck_channels,
            film_simple=self.cfg.model.film_simple,
            film_dim=self.cfg.model.film_dim,
        ).to(self.device, self.dtype)

        state_dict = torch.load(self.checkpoint_path, map_location=self.device)
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.q_network.load_state_dict(state_dict)
        self.q_network.eval()
        print(f"Loaded model from {self.checkpoint_path}")
        print(f"Parameters: {sum(p.numel() for p in self.q_network.parameters()):,}")

    # ------------------------------------------------------------------
    # Episode handling
    # ------------------------------------------------------------------

    def _reset_episode(self):
        """Reset the environment (new Lenia rule) and clear histories.

        Target mass / action cost are re-pinned to the sliders (when they
        exist) rather than left at the freshly sampled random values, so an
        episode boundary during Play doesn't yank the dial out from under
        the user every `max_steps` steps.
        """
        self.obs, _ = self.env.reset()
        if hasattr(self, "slider_target_mass"):
            self.env.reward_target.fill_(self.slider_target_mass.val)
        if hasattr(self, "slider_action_cost"):
            self.env.action_cost.fill_(self.slider_action_cost.val)
        if hasattr(self, "slider_target_mass") or hasattr(self, "slider_action_cost"):
            self.obs["context"] = self.env._get_context()

        self.frame_buffer.reset(self.obs["state"])
        self.step_count = 0
        self._last_action = None
        self._last_q_values = None
        for key in self.history:
            self.history[key].clear()

    def _get_agent_action(self):
        with torch.no_grad():
            obs_dict = {
                "state": self.frame_buffer.get(),
                "context": self.obs["context"],
            }
            q_values = self.q_network(obs_dict)
            self._last_q_values = q_values.clone()
            q_flat = q_values.reshape(1, -1)
            action = torch.argmax(q_flat, dim=1).unsqueeze(1)
        return action

    def _step_environment(self, action):
        self.obs, reward, done, info = self.env.step(action)
        self.step_count += 1
        self._last_action = action
        self.frame_buffer.update(self.obs["state"])

        self.history["reward"].append(float(reward.detach().cpu().numpy()[0]))
        mass_r = info["reward"].get("value", torch.zeros_like(reward))
        self.history["mass_reward"].append(float(mass_r.detach().cpu().numpy()[0]))
        ac_r = info["reward"].get("action_cost", torch.zeros_like(reward))
        self.history["action_cost"].append(float(ac_r.detach().cpu().numpy()[0]))

        current_mass = self.env.state.sum(dim=(1, 2, 3))[0].item()
        self.history["current_mass"].append(current_mass)
        self.history["target_mass"].append(self.env.reward_target[0].item())

        if done.any():
            self._reset_episode()

    # ------------------------------------------------------------------
    # Figure setup
    # ------------------------------------------------------------------

    def _setup_figure(self):
        self.action_labels = []
        self.action_title_colors = []
        for v in (float(x) for x in self.env.action_value):
            if v > 1e-6:
                self.action_labels.append("Add (+)")
                self.action_title_colors.append("#1b9e1b")
            elif v < -1e-6:
                self.action_labels.append("Remove (-)")
                self.action_title_colors.append("#d62728")
            else:
                self.action_labels.append("No-op")
                self.action_title_colors.append("#b8860b")

        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        self.fig.suptitle(
            "Maintaining a Lenia pattern's mass with a trained agent",
            fontsize=16, fontweight="bold",
        )

        gs = self.fig.add_gridspec(
            nrows=3, ncols=2,
            width_ratios=[1.25, 1.0],
            height_ratios=[1.0, 1.0, 0.24],
            left=0.035, right=0.965, top=0.91, bottom=0.20,
            hspace=0.45, wspace=0.14,
        )

        # --- Main Lenia view (left, large) ---
        self.ax_lenia = self.fig.add_subplot(gs[0:2, 0])
        self.ax_lenia.set_title("Lenia Grid")
        self.im_lenia = self.ax_lenia.imshow(
            np.zeros((*self.automaton.board_size, 3)),
            interpolation="nearest", vmin=0, vmax=1,
        )
        self.ax_lenia.set_xticks([])
        self.ax_lenia.set_yticks([])
        for spine in self.ax_lenia.spines.values():
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.4)

        # --- Right column: mass tracking / Q-maps / reward ---
        right_gs = gs[0:2, 1].subgridspec(
            3, 1, height_ratios=[1.0, 0.85, 1.0], hspace=0.6,
        )

        # Mass tracking plot
        self.ax_mass = self.fig.add_subplot(right_gs[0])
        self.ax_mass.set_title("Mass Tracking")
        self.ax_mass.set_xlabel("Steps")
        self.ax_mass.set_ylabel("Mass")
        self.line_current_mass, = self.ax_mass.plot([], [], "b-", linewidth=2, label="Current")
        self.line_target_mass, = self.ax_mass.plot([], [], "r--", linewidth=2, label="Target")
        self.ax_mass.legend(fontsize=8, loc="upper left")

        # Per-action-type Q-value heatmaps sharing one colorbar
        n_actions = len(self.action_labels)
        q_gs = right_gs[1].subgridspec(1, n_actions, wspace=0.12)
        self.ax_qvalues = []
        self.im_qvalues = []
        for i in range(n_actions):
            ax = self.fig.add_subplot(q_gs[i])
            ax.set_title(self.action_labels[i], fontsize=9,
                         color=self.action_title_colors[i], fontweight="bold")
            im = ax.imshow(
                np.zeros(self.automaton.board_size), interpolation="nearest",
                cmap=viz_style.QVALUE_CMAP, vmin=-1, vmax=1,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(0.8)
            self.ax_qvalues.append(ax)
            self.im_qvalues.append(im)
        self.ax_qvalues[0].set_ylabel("Q-values", fontsize=9)
        self.cbar_qvalues = self.fig.colorbar(
            self.im_qvalues[-1], ax=self.ax_qvalues, fraction=0.05, pad=0.03,
        )
        self.cbar_qvalues.set_label("Q-value", fontsize=8)
        self.cbar_qvalues.ax.tick_params(labelsize=7)

        # Reward history
        self.ax_reward = self.fig.add_subplot(right_gs[2])
        self.ax_reward.set_title("Reward")
        self.ax_reward.set_xlabel("Steps")
        self.line_reward, = self.ax_reward.plot([], [], "b-", linewidth=1, label="Total reward")
        self.line_mass_reward, = self.ax_reward.plot([], [], "g--", linewidth=1, alpha=0.7, label="Mass reward")
        self.line_action_cost, = self.ax_reward.plot([], [], "r:", linewidth=1, alpha=0.7, label="Action cost")
        self.ax_reward.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        self.ax_reward.legend(fontsize=7, loc="upper left", framealpha=0.7)

        # Info text strip (full width, below the panels)
        self.ax_info = self.fig.add_subplot(gs[2, :])
        self.ax_info.axis("off")
        self.info_text = self.ax_info.text(
            0.5, 0.5, "", ha="center", va="center", fontsize=11,
            family="monospace", transform=self.ax_info.transAxes,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f5f5f5",
                      edgecolor="#cccccc"),
        )

        # --- Controls (centered below the figure) ---
        ax_slider_ac = self.fig.add_axes([0.30, 0.135, 0.40, 0.022])
        self.slider_action_cost = Slider(
            ax_slider_ac, "Action Cost",
            self.cfg.env.action_cost_range[0], self.cfg.env.action_cost_range[1],
            valinit=self.env.action_cost[0].item(),
            color="#6699cc",
        )
        self.slider_action_cost.on_changed(self._on_action_cost_change)

        rt_min = min(lo for lo, hi in self.cfg.env.reward_target_range)
        rt_max = max(hi for lo, hi in self.cfg.env.reward_target_range)
        ax_slider_mass = self.fig.add_axes([0.30, 0.095, 0.40, 0.022])
        self.slider_target_mass = Slider(
            ax_slider_mass, "Target Mass", rt_min, rt_max,
            valinit=self.env.reward_target[0].item(),
            color="#cc8866",
        )
        self.slider_target_mass.on_changed(self._on_target_mass_change)

        button_h, button_w, gap = 0.045, 0.10, 0.012
        total_w = 3 * button_w + 2 * gap
        x0 = 0.5 - total_w / 2
        by = 0.03
        ax_reset = self.fig.add_axes([x0, by, button_w, button_h])
        self.btn_reset = Button(ax_reset, "New Episode", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_reset.on_clicked(self._on_reset)
        ax_pause = self.fig.add_axes([x0 + button_w + gap, by, button_w, button_h])
        self.btn_pause = Button(ax_pause, "Play", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_pause.on_clicked(self._on_pause)
        ax_step = self.fig.add_axes([x0 + 2 * (button_w + gap), by, button_w, button_h])
        self.btn_step = Button(ax_step, "Step", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_step.on_clicked(self._on_step)

        self._update_display()

    # ------------------------------------------------------------------
    # Display update
    # ------------------------------------------------------------------

    def _update_display(self):
        """Update all visual elements."""
        image = self.env.render(return_first=True)
        self.im_lenia.set_data(image)

        # Mass tracking plot
        x = list(range(len(self.history["current_mass"])))
        self.line_current_mass.set_data(x, list(self.history["current_mass"]))
        self.line_target_mass.set_data(x, list(self.history["target_mass"]))
        if x:
            self.ax_mass.set_xlim(0, max(self.history_length, len(x)))
            self.ax_mass.relim()
            self.ax_mass.autoscale_view(scaley=True)

        # Per-action-type Q-value heatmaps, with a colored border on the
        # panel for the action the agent actually chose this step.
        if self._last_q_values is not None:
            q_all = self._last_q_values[0].detach().cpu().numpy()  # (n_actions, H, W)
            qmin, qmax = float(q_all.min()), float(q_all.max())
            if qmax - qmin < 1e-6:
                qmax = qmin + 1e-6
            rows, cols = self.automaton.board_size
            chosen = (
                self._last_action[0].item() // (rows * cols)
                if self._last_action is not None else -1
            )
            for i, im in enumerate(self.im_qvalues):
                im.set_data(q_all[i])
                im.set_clim(vmin=qmin, vmax=qmax)
                selected = (i == chosen)
                for spine in self.ax_qvalues[i].spines.values():
                    spine.set_edgecolor(
                        self.action_title_colors[i] if selected else "#cccccc")
                    spine.set_linewidth(2.5 if selected else 0.8)

        # Reward history
        x = list(range(len(self.history["reward"])))
        self.line_reward.set_data(x, list(self.history["reward"]))
        self.line_mass_reward.set_data(x, list(self.history["mass_reward"]))
        # Action cost is subtracted from reward, so plot it as negative.
        action_costs_neg = [-c for c in self.history["action_cost"]]
        self.line_action_cost.set_data(x, action_costs_neg)
        if x:
            self.ax_reward.set_xlim(0, max(self.history_length, len(x)))
            self.ax_reward.relim()
            self.ax_reward.autoscale_view(scaley=True)

        # Info text
        last_r = self.history["reward"][-1] if self.history["reward"] else 0.0
        last_mr = self.history["mass_reward"][-1] if self.history["mass_reward"] else 0.0
        last_ac = self.history["action_cost"][-1] if self.history["action_cost"] else 0.0
        current_mass = self.history["current_mass"][-1] if self.history["current_mass"] else 0.0
        target_mass = self.env.reward_target[0].item()

        status = "PAUSED" if self.paused else "RUNNING"
        info = (
            f"Step: {self.step_count}/{self.cfg.env.max_steps} | Status: {status}\n"
            f"Current Mass: {current_mass:.1f} | Target Mass: {target_mass:.1f} | "
            f"Error: {abs(current_mass - target_mass):.1f}\n"
            f"Reward: {last_r:.4f} | Mass Reward: {last_mr:.4f} | Action Cost: {last_ac:.4f}"
        )
        self.info_text.set_text(info)

        title = f"Lenia Grid | Step {self.step_count}"
        self.ax_lenia.set_title(title)

        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_reset(self, event):
        self._reset_episode()
        self._update_display()

    def _on_pause(self, event):
        self.paused = not self.paused
        self.btn_pause.label.set_text("Pause" if not self.paused else "Play")

    def _on_step(self, event):
        action = self._get_agent_action()
        self._step_environment(action)
        self._update_display()

    def _on_action_cost_change(self, val):
        self.env.action_cost.fill_(val)
        self.obs["context"] = self.env._get_context()

    def _on_target_mass_change(self, val):
        self.env.reward_target.fill_(val)
        self.obs["context"] = self.env._get_context()

    def _animation_step(self, frame):
        if not self.paused:
            action = self._get_agent_action()
            self._step_environment(action)
            self._update_display()
        return [self.im_lenia]

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self, interval=50):
        from matplotlib.animation import FuncAnimation

        self.anim = FuncAnimation(
            self.fig, self._animation_step,
            interval=interval, blit=False, cache_frame_data=False,
        )
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive demo for a trained DQN agent on the Lenia mass-maintenance environment"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pth file)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config.yaml (optional, inferred from checkpoint path otherwise)",
    )
    parser.add_argument(
        "--interval", type=int, default=50,
        help="Animation interval in milliseconds (default: 50)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Interactive DQN Agent Demo - Lenia Mass Maintenance")
    print("=" * 60)
    print()
    print("Controls:")
    print("  - Play/Pause: toggle automatic agent stepping")
    print("  - Step: take a single agent step")
    print("  - New Episode: sample a new Lenia rule for a fresh episode")
    print("  - Target Mass slider: adjust the mass the agent should maintain")
    print("  - Action Cost slider: adjust the action cost penalty")
    print()

    demo = InteractiveMassDemo(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        history_length=300,
    )
    demo.run(interval=args.interval)


if __name__ == "__main__":
    main()
