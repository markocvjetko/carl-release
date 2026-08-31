import numpy as np
import torch
import torch.nn.functional as F

from rlca import automata
from rlca.environment import environment
from rlca.utils import viz_style


class LeniaEnvTimev3(environment.Environment):
    """
    Lenia RL environment with time in context and multi-magnitude discrete actions.
    """

    def __init__(
        self, 
        automaton: automata.Lenia, 
        batch_size=1, 
        max_steps=200, 
        action_radius=5, 
        action_value=[0.3, 0.5, 0.7, -0.3, -0.5, -0.7, 0.0], 
        action_cost_range=(0, 2),
        action_cost_changes=False,
        reward_target_range=((0, 601),),
        dtype=torch.float32,
        return_params=False,
        sparse_reward=False,
        negative_reward=False,
        no_time=False,
        param_sampler=None):
        """
        Args:
            automaton: The Lenia automaton. Contains the update rules with which the environment evolves inbetween actions.
            batch_size: The batch size. Essentially it's the number of environments ran in parallel.
            max_steps: Length of an episode
            action_radius: The radius of the action circle.
            action_value: The value of the action.
            action_cost_range: Action cost that is applied to op actions. No-op actions have a cost of 0.
                                The range is used to sample the action cost for each environment.
            action_cost_change_rate: If True, the action cost increases linearly from 0 to max_action_cost
                                over the course of the episode.
            reward_target_range: Tuple of (min, max) intervals from which the reward target is uniformly sampled.
                                E.g. ((0, 50), (100, 200)) samples from [0,50] U [100,200].
            dtype: The data type.
            return_params: If True, the Lenia parameters are returned in the obs["context"] dictionary.
            sparse_reward: If True, reward is only given at the final step of the episode.
            param_sampler: If provided, resample Lenia params from this sampler on each reset().
        """

        super().__init__(automaton, batch_size, max_steps)
        self.param_sampler = param_sampler
        self.action_radius = action_radius
        self.action_value = torch.tensor(action_value, device=self.device, dtype=self.dtype)
        self.action_cost_range = action_cost_range
        self.action_cost_changes = action_cost_changes
        self.reward_target_intervals = torch.tensor(reward_target_range, device=self.device, dtype=self.dtype)  # (N, 2)
        self.reward_target_widths = self.reward_target_intervals[:, 1] - self.reward_target_intervals[:, 0]  # (N,)
        self.reward_target_min = self.reward_target_intervals[:, 0].min().item()
        self.reward_target_max = self.reward_target_intervals[:, 1].max().item()
        self.action_cost = None
        self.reward_target = None
        self._last_action = None
        self.return_params = return_params
        self.sparse_reward = sparse_reward
        self.negative_reward = negative_reward
        self.no_time = no_time

        # Precompute circle offsets for action application
        y = torch.arange(-self.action_radius, self.action_radius + 1, device=self.device)
        x = torch.arange(-self.action_radius, self.action_radius + 1, device=self.device)
        dy, dx = torch.meshgrid(y, x, indexing='ij')
        mask = (dy**2 + dx**2 <= self.action_radius**2)
        self.circle_dy = dy[mask]
        self.circle_dx = dx[mask]


    def observation_space(self):
        """Returns observation space with state and context shapes.

        Returns:
            dict with:
                - "shape": (B, 1, H, W) state tensor shape
                - "context_shape": (B, context_dim) context vector shape
                - "dtype": data type
        """
        # Context: [time, reward_target, action_cost] + optional params
        base_context_dim = 3  # time, reward_target, action_cost
        if self.return_params:
            params_dim = self.automaton.params.to_feature_vector().shape[1]
            context_dim = base_context_dim + params_dim
        else:
            context_dim = base_context_dim

        return {
            "shape": (self.batch_size, 1, self.automaton.board_size[0], self.automaton.board_size[1]),
            "context_shape": (self.batch_size, context_dim),
            "dtype": self.dtype
        }

    def action_space(self):
        """Returns action space: int in [0, num_action_types * H * W)."""
        return {"shape": (self.batch_size, 1),
                "dtype": torch.int64}

    def _get_obs(self, state):
        """
        Return the state observation.
        Shape: (B, 1, H, W)
        Channel 0: Lenia State

        Time is provided in context instead of as a spatial channel.
        """
        return state

    def _get_context(self):
        """Returns normalized context vector with time, reward target, and action cost."""
        # Normalized time (0 to 1 over episode)
        time_normalized = torch.full(
            (self.batch_size,),
            self.current_step / self.max_steps,
            device=self.device,
            dtype=self.dtype
        )
        if self.no_time:
            time_normalized.zero_()

        # Normalize reward target and action cost within bounds to 0-1
        # Guard against zero-width ranges (min == max), which would produce NaNs.
        rt_min, rt_max = self.reward_target_min, self.reward_target_max
        ac_min, ac_max = self.action_cost_range

        rt_den = rt_max - rt_min
        ac_den = ac_max - ac_min

        if rt_den == 0:
            reward_target_normalized = torch.zeros_like(self.reward_target)
        else:
            reward_target_normalized = (self.reward_target - rt_min) / rt_den

        if ac_den == 0:
            action_cost_normalized = torch.zeros_like(self.action_cost)
        else:
            action_cost_normalized = (self.action_cost - ac_min) / ac_den

        if self.return_params:
            context = torch.cat(
                [
                    time_normalized.unsqueeze(1),
                    reward_target_normalized.unsqueeze(1),
                    action_cost_normalized.unsqueeze(1),
                    self.automaton.params.to_feature_vector()
                ],
                dim=1,
            )
        else:
            context = torch.cat(
                [
                    time_normalized.unsqueeze(1),
                    reward_target_normalized.unsqueeze(1),
                    action_cost_normalized.unsqueeze(1)
                ],
                dim=1,
            )
        return context

    def reset(self):
        """Resets environment, samples new targets/costs, applies warm-up actions."""
        # Resample Lenia params if a sampler is provided
        if self.param_sampler is not None:
            new_params = self.param_sampler.sample_params(
                n=self.batch_size, device=self.device
            )
            self.automaton.update_params(new_params)

        # Sample reward target uniformly from the union of intervals
        probs = self.reward_target_widths / self.reward_target_widths.sum()
        chosen = torch.multinomial(probs.expand(self.batch_size, -1), 1).squeeze(1)  # (B,)
        lo = self.reward_target_intervals[chosen, 0]
        hi = self.reward_target_intervals[chosen, 1]
        self.reward_target = lo + (hi - lo) * torch.rand(self.batch_size, device=self.device, dtype=self.dtype)
        self.action_cost = (
            self.action_cost_range[0]
            + (self.action_cost_range[1] - self.action_cost_range[0])
            * torch.rand(self.batch_size, device=self.device, dtype=self.dtype)
        )
        # Call parent reset to initialize state and steps (this sets self.state)
        obs, info = super().reset()

        # Warm-up: apply a fixed number of random actions directly to the true state
        # so that both the internal dynamics and the first observation are consistent.
        grid_size = self.automaton.board_size[0] * self.automaton.board_size[1]
        num_action_types = len(self.action_value)
        # n_warmup = torch.randint(0, 21, (1,)).item()  # random warm-up length (optional)
        n_warmup = 20
        for _ in range(n_warmup):
            action = torch.randint(
                0,
                num_action_types * grid_size,
                (self.batch_size, 1),
                device=self.device,
                dtype=torch.int64,
            )
            self.state, _ = self._apply_action(self.state, action)

        # Rebuild observation and context from the warmed-up state
        obs["state"] = self._get_obs(self.state)
        obs["context"] = self._get_context()
        return obs, info


    def step(self, action):
        """Applies action, evolves automaton, computes reward minus action cost."""
        self._last_action = action
        self.state, action_costs = self._apply_action(self.state, action)
        self.state, _ = self._evolve_automaton(self.state)
        reward, info_dict = self._compute_reward(self.state, self.reward_target)
        reward -= action_costs

        self.current_step += 1
        self.done = (self.current_step >= self.max_steps) | self.done

        # If sparse reward, zero out reward on non-final steps
        if self.sparse_reward:
            is_final_step = (self.current_step >= self.max_steps)
            if not is_final_step:
                reward = torch.zeros_like(reward)

        state_dict = {
            "state": self._get_obs(self.state),
            #concatenate reward_target and action_cost
            "context": self._get_context()
        }
        info_dict["reward"]["action_cost"] = action_costs

        return state_dict, reward, self.done, info_dict
    

    def _apply_action(self, state, action):
        """Decodes action, modifies circular region on grid, returns cost proportional to magnitude."""

        batch_size, _, rows, cols = state.shape
        device = state.device
        action = action.view(batch_size)
        action_type_idx = action // (rows * cols)
        action_value = self.action_value[action_type_idx]
        action_costs = torch.abs(action_value) * self.action_cost
        
        if self.action_cost_changes:
            action_costs = action_costs * self.current_step / self.max_steps

        flat_index = action % (rows * cols)
        row = flat_index // cols
        col = flat_index % cols

        dy = self.circle_dy.to(device)
        dx = self.circle_dx.to(device)
        n_points = dy.shape[0]
        target_rows = (row.unsqueeze(1) + dy.view(1, n_points)) % rows
        target_cols = (col.unsqueeze(1) + dx.view(1, n_points)) % cols

        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, n_points)
        current_values = state[batch_indices, 0, target_rows, target_cols]

        delta = (action_value).unsqueeze(1)

        new_values = torch.clamp(current_values + delta, 0.0, 1.0)
        state[batch_indices, 0, target_rows, target_cols] = new_values

        return state, action_costs

    def sample_action(self):
        """Samples random actions uniformly over all action types and positions."""
        grid_size = self.automaton.board_size[0] * self.automaton.board_size[1]
        num_action_types = len(self.action_value)
        return torch.randint(0, num_action_types * grid_size, (self.batch_size, 1), device=self.device)

    # def sample_action_biased(self, toroidal: bool = True):
    #     """Samples random actions uniformly over valid positions and action types."""
    #
    #     radius = int(self.automaton.params.R)
    #     pad_mode = 'circular' if toroidal else 'constant'
    #     state_padded = F.pad(self.state, (radius, radius, radius, radius), mode=pad_mode)
    #     alive_mask = F.max_pool2d(state_padded.sum(dim=1, keepdim=True), kernel_size=2*radius+1, stride=1).squeeze(1) > 0
    #
    #     # Sample position from alive mask, fall back to uniform if empty
    #     probs = alive_mask.view(self.batch_size, -1).float()
    #     probs_sum = probs.sum(dim=1, keepdim=True)
    #     empty = (probs_sum == 0)
    #     probs = torch.where(empty, torch.ones_like(probs), probs)
    #     probs = probs / probs.sum(dim=1, keepdim=True)
    #     action_coordinate = torch.multinomial(probs, num_samples=1)
    #
    #     # Sample action type
    #     action_type = torch.randint(0, len(self.action_value), (self.batch_size, 1), device=self.device)
    #     action = action_type * (self.state.shape[2] * self.state.shape[3]) + action_coordinate
    #     return action

    def _compute_reward(self, state, reward_target):
        """Computes reward based on distance between grid sum and target.

        negative_reward=False: r = 1 - sqrt(|M - τ| / N)  (range: ~0.7 to 1.0)
        negative_reward=True:  r = -sqrt(|M - τ| / N)      (range: ~-0.3 to 0.0)
        """
        grid_size = state.shape[2] * state.shape[3]
        grid_sum = state.sum(dim=(1, 2, 3))
        dist = torch.sqrt(torch.abs(grid_sum - reward_target) / grid_size)
        if self.negative_reward:
            reward = -dist
        else:
            reward = 1.0 - dist
        info_dict = {"reward": {"value": reward}, "grid_sum": grid_sum}
        return reward, info_dict


    def render(self, return_first=True, render_scale: int = 1):
        """Renders state via the shared viridis colormap with action markers.

        Action markers use the unified add/remove palette:
        - green X + circle: positive action (add mass)
        - red X + circle: negative action (remove mass)
        - no marker: no-op

        Args:
            return_first: If True, returns a single (H, W, 3) image for batch element 0.
                          If False, returns (B, H, W, 3) for all batch elements.
            render_scale: Nearest-neighbor upscale factor for the state, with
                          markers drawn at the upscaled resolution so they
                          stay smooth. Use >=4 for videos, 1 for training.
        """
        rows, cols = self.automaton.board_size
        scale = int(max(1, render_scale))

        def _to_gray(img):
            if img.ndim == 3 and img.shape[-1] == 1:
                return img[..., 0]
            if img.ndim == 3 and img.shape[-1] == 3:
                return img.mean(axis=-1)
            return img

        def _colorize(gray):
            image = viz_style.apply_state_cmap(gray)
            if scale > 1:
                image = viz_style.upscale_nn(image, scale).copy()
            else:
                image = image.copy()
            return image

        def _draw_marker(image, action):
            action_type_idx = action.item() // (rows * cols)
            flat_index = action.item() % (rows * cols)
            row = (flat_index // cols) * scale + scale // 2
            col = (flat_index % cols) * scale + scale // 2
            action_val = self.action_value[action_type_idx].item()
            if abs(action_val) < 1e-6:
                return
            viz_style.draw_action_marker(
                image, row, col,
                color=viz_style.action_color(action_val),
                action_radius=self.action_radius * scale,
                board_size=image.shape[:2],
            )

        if return_first:
            raw = self.automaton.draw(self.state, return_first=True)
            image = _colorize(_to_gray(raw))
            if self._last_action is not None:
                _draw_marker(image, self._last_action[0])
            return image
        else:
            raw = self.automaton.draw(self.state, return_first=False)
            if raw.ndim == 3:
                raw = raw[None, ...]
            B = raw.shape[0]
            images = np.stack([_colorize(_to_gray(raw[b])) for b in range(B)], axis=0)
            if self._last_action is not None:
                for b in range(B):
                    _draw_marker(images[b], self._last_action[b])
            return images
            

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import torch
    import numpy as np
    import imageio
    from rlca.automata import Lenia, BatchedLeniaParams

    # Setup Lenia automaton
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1, 0.2], device=device),
        R=torch.tensor([10, 12], device=device),
        m=torch.tensor([0.165, 0.13], device=device),
        s=torch.tensor([0.016, 0.016], device=device),
        betas=[torch.tensor([[1.0, 0.75, 0.25, 0.75], [1.0, 0.75, 0.25, 0.75]], device=device)],
    )
    automaton = Lenia(board_size=(256, 256), params=params, device=device)
    
    # Create Environment with radius 5 and value 1.0
    env = LeniaEnvTimev3(automaton, action_value=[0.3, -0.2], action_radius=8, max_steps=500, batch_size=3)
    
    # Get action space info
    board_H, board_W = env.automaton.board_size[0], env.automaton.board_size[1]  # Should be int
    flat_size = board_H * board_W

    # Timing SPS * batch_size
    import time
    num_steps = 1000
    state, _ = env.reset()
    done = torch.zeros(env.batch_size, device=device, dtype=torch.bool)
    step_num = 0

    t0 = time.time()
    steps_done = 0

    # Collect frames for video
    frames = []
    save_every = 1  # save every Nth frame to keep video size reasonable

    while not done.any():
        # Randomly select a cell index (single batch)
        action_index = env.sample_action(toroidal=True)
        print(action_index)
        state, reward, done, info = env.step(action_index)
        steps_done += 1

        # Capture frame periodically
        if steps_done % save_every == 0:
            img = env.render(return_first=True)  # (H, W, C) with values in [0, 1]

            # Ensure 3 channels for video
            if img.ndim == 2:
                img_rgb = np.stack([img] * 3, axis=-1)
            elif img.shape[-1] == 1:
                img_rgb = np.repeat(img, 3, axis=-1)
            else:
                img_rgb = img

            frames.append((img_rgb * 255).astype(np.uint8))

    t1 = time.time()

    elapsed = t1 - t0
    sps = steps_done / elapsed if elapsed > 0 else float('inf')
    sps_times_batch = sps * env.batch_size
    print(f"SPS: {sps:.2f} | SPS * batch_size: {sps_times_batch:.2f} ({env.batch_size=})")

    # Save video
    video_path = "lenia_env_time_v2_simulation.mp4"
    if frames:
        print(f"Saving video to {video_path} with {len(frames)} frames...")
        imageio.mimsave(video_path, frames, fps=25)
        print("Video saved successfully!")
    else:
        print("No frames captured; video not saved.")

    # Plot last state for inspection
    plt.imshow(env.render(return_first=True), cmap='viridis', vmin=0, vmax=1)
    plt.axis('off')
    plt.show()