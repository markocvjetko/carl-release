import numpy as np
import torch
import torch.nn.functional as F

from rlca import automata
from rlca.environment import environment
from rlca.utils import viz_style


class LeniaMassEnv(environment.Environment):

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
        reward_target_range is a tuple of (min, max) intervals, uniformly
        sampled as their union, e.g. ((0, 50), (100, 200)) samples [0,50] U
        [100,200]. param_sampler, if given, resamples Lenia params on reset().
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
        """Render state (viz_style palette) with green/red add/remove action
        markers. render_scale upscales for high-res video output."""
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