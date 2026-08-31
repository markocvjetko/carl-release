import torch
import torch.nn.functional as F
import numpy as np

from rlca import automata
from rlca.environment import environment
from rlca.utils import viz_style


# Sign of (dy, dx) for each quadrant under the env's image-coordinate
# convention: row 0 is at the top, so dy<0 means "up", dx<0 means "left".
_QUADRANT_SIGNS = {
    "TL": (-1.0, -1.0),  # up-left
    "TR": (-1.0,  1.0),  # up-right
    "BL": ( 1.0, -1.0),  # down-left
    "BR": ( 1.0,  1.0),  # down-right
}


class LeniaEnvTimeVelocityV3(environment.Environment):
    """
    Lenia RL environment with time in context and multi-magnitude discrete actions.

    Reward is based on directional center-of-mass velocity over a sliding window
    of the last `window_size` frames. A random unit direction is sampled
    independently for each batch element at the start of every episode and
    exposed through the context vector.

    At each reset the environment samples update rules (and their paired initial
    soliton states) from a ``SolitonParamSampler``, so the agent must generalise
    across different Lenia dynamics.

    Time is provided as a normalized value in the context vector rather than as a spatial channel.
    """

    def __init__(
        self,
        automaton: automata.Lenia,
        batch_size: int = 1,
        max_steps: int = 200,
        action_radius: int = 5,
        action_value=[0.3, 0.5, 0.7, -0.3, -0.5, -0.7, 0.0],
        action_cost_range=(0.0, 2.0),
        action_cost_changes: bool = False,
        window_size: int = 5,
        mass_penalty_weight: float = 1.0,
        dtype=torch.float32,
        return_params: bool = False,
        param_sampler=None,
        biased_sample: bool = True,
        allowed_quadrants=None,
    ):
        """
        Args:
            automaton: The Lenia automaton. Contains the update rules with which
                the environment evolves inbetween actions.
            batch_size: Number of parallel environments.
            max_steps: Length of an episode.
            action_radius: Radius of the action circle.
            action_value: List of action magnitudes for discrete actions.
            action_cost_range: Range used to sample per-env action cost
                multiplier. No-op actions (value == 0) have zero cost.
            action_cost_changes: If True, action cost increases linearly with
                time from 0 to its sampled value over the episode.
            window_size: Number of steps over which to measure directional
                center-of-mass displacement (CoM_t - CoM_{t-window_size}).
            mass_penalty_weight: Weight for the mass deviation penalty. The penalty
                is scaled to match the magnitude of velocity reward.
            dtype: Data type.
            return_params: If True, Lenia parameters are returned in
                obs["context"].
            param_sampler: A ``SolitonParamSampler`` (or compatible object) whose
                ``sample(n, dt, device)`` method returns
                ``(BatchedLeniaParams, states_tensor)`` with
                ``states_tensor`` of shape ``(n, 1, H, W)``.
                When provided, each ``reset()`` resamples update rules and
                initial states from this sampler.
            biased_sample: If True, sample_action() biases positions toward
                cells within one kernel radius of existing mass.
                Falls back to uniform if no alive cells exist.
            allowed_quadrants: Optional list restricting which quadrants of
                the (dy, dx) plane the per-episode target direction may be
                sampled from. Each entry is one of ``"TL"``, ``"TR"``,
                ``"BL"``, ``"BR"`` under image coordinates (row 0 at top, so
                ``dy<0`` is "up" and ``dx<0`` is "left"). When ``None``
                (default), directions are sampled isotropically over the full
                unit circle, matching the original behaviour. When set,
                directions are still arc-uniform within the union of the
                allowed quadrants.
        """

        super().__init__(automaton, batch_size, max_steps)
        self.param_sampler = param_sampler
        self.biased_sample = biased_sample

        if allowed_quadrants is not None:
            unknown = [q for q in allowed_quadrants if q not in _QUADRANT_SIGNS]
            if unknown:
                raise ValueError(
                    f"allowed_quadrants entries must be in {sorted(_QUADRANT_SIGNS)}, "
                    f"got unknown entries {unknown}"
                )
            if len(allowed_quadrants) == 0:
                raise ValueError("allowed_quadrants must be None or a non-empty list")
            self.allowed_quadrants = list(allowed_quadrants)
            self._quadrant_signs = torch.tensor(
                [_QUADRANT_SIGNS[q] for q in self.allowed_quadrants],
                device=self.device,
                dtype=dtype,
            )  # (n_q, 2)
        else:
            self.allowed_quadrants = None
            self._quadrant_signs = None
        self.action_radius = action_radius
        self.action_value = torch.tensor(action_value, device=self.device, dtype=dtype)
        self.action_cost_range = action_cost_range
        self.action_cost_changes = action_cost_changes
        self.window_size = max(1, int(window_size))
        self.dtype = dtype

        self.action_cost = None
        self._last_action = None
        self.return_params = return_params
        self.mass_penalty_weight = mass_penalty_weight

        # Direction per batch element: shape (B, 2), sampled at reset.
        self.direction = None

        # Target mass for each batch element (set at reset from initial state)
        self.target_mass = None

        # Center-of-mass history: shape (B, window_size, 2)
        self.com_history = None

        # Precompute circle offsets for action application
        y = torch.arange(-self.action_radius, self.action_radius + 1, device=self.device)
        x = torch.arange(-self.action_radius, self.action_radius + 1, device=self.device)
        dy, dx = torch.meshgrid(y, x, indexing="ij")
        mask = (dy**2 + dx**2 <= self.action_radius**2)
        self.circle_dy = dy[mask]
        self.circle_dx = dx[mask]

        # Precompute coordinate grids for center-of-mass calculation
        H, W = self.automaton.board_size
        y_grid = torch.arange(H, device=self.device, dtype=self.dtype)
        x_grid = torch.arange(W, device=self.device, dtype=self.dtype)
        self.Y, self.X = torch.meshgrid(y_grid, x_grid, indexing="ij")

    def observation_space(self):
        """Returns observation space with state and context shapes.

        Returns:
            dict with:
                - "shape": (B, 1, H, W) state tensor shape
                - "context_shape": (B, context_dim) context vector shape
                - "dtype": data type
        """
        # Context: [time, direction_y, direction_x, action_cost] + optional params
        base_context_dim = 4  # time, direction_y, direction_x, action_cost
        if self.return_params:
            params_dim = self.automaton.params.to_feature_vector().shape[1]
            context_dim = base_context_dim + params_dim
        else:
            context_dim = base_context_dim

        return {
            "shape": (
                self.batch_size,
                1,
                self.automaton.board_size[0],
                self.automaton.board_size[1],
            ),
            "context_shape": (self.batch_size, context_dim),
            "dtype": self.dtype,
        }

    def action_space(self):
        """Returns action space: int in [0, num_action_types * H * W)."""
        return {
            "shape": (self.batch_size, 1),
            "dtype": torch.int64,
        }

    def _get_obs(self, state):
        """
        Return the state observation.
        Shape: (B, 1, H, W)
        Channel 0: Lenia state

        Time is provided in context instead of as a spatial channel.
        """
        return state

    def _get_context(self):
        """
        Returns context vector with time, direction components, and normalized action cost.

        Context columns:
            [time, direction_y, direction_x, action_cost, (optional Lenia params...)]
        """
        # Normalized time (0 to 1 over episode)
        time_normalized = torch.full(
            (self.batch_size, 1),
            self.current_step / self.max_steps,
            device=self.device,
            dtype=self.dtype,
        )

        ac_min, ac_max = self.action_cost_range
        ac_den = ac_max - ac_min

        if ac_den == 0:
            action_cost_normalized = torch.zeros_like(self.action_cost)
        else:
            action_cost_normalized = (self.action_cost - ac_min) / ac_den

        # Direction is already unit-length in [-1, 1]; we keep it as-is.
        direction = self.direction

        parts = [time_normalized, direction, action_cost_normalized.unsqueeze(1)]

        if self.return_params:
            parts.append(self.automaton.params.to_feature_vector())

        context = torch.cat(parts, dim=1)
        return context

    def _compute_center_of_mass(self, state):
        """
        Compute center of mass (CoM) of the batched state using circular
        statistics to handle toroidal topology.

        Maps coordinates to angles, computes weighted mean of sin/cos,
        then recovers the mean angle via atan2.

        Args:
            state: Tensor of shape (B, 1, H, W)

        Returns:
            Tensor of shape (B, 2) with (mean_y, mean_x) in grid coordinates.
        """
        B, _, H, W = state.shape
        S = state.squeeze(1)  # (B, H, W)
        total = S.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        P = S / total  # Normalized probability distribution

        # Map grid coordinates to angles in [0, 2π)
        theta_y = (2 * torch.pi * self.Y / H)  # (H, W)
        theta_x = (2 * torch.pi * self.X / W)  # (H, W)

        # Weighted mean of sin and cos for each dimension
        sin_y = (P * torch.sin(theta_y)).sum(dim=(1, 2))  # (B,)
        cos_y = (P * torch.cos(theta_y)).sum(dim=(1, 2))
        sin_x = (P * torch.sin(theta_x)).sum(dim=(1, 2))
        cos_x = (P * torch.cos(theta_x)).sum(dim=(1, 2))

        # Recover mean angle via atan2, result in (-π, π]
        mean_theta_y = torch.atan2(sin_y, cos_y)
        mean_theta_x = torch.atan2(sin_x, cos_x)

        # Map back to grid coordinates in [0, H) and [0, W)
        mean_y = (mean_theta_y / (2 * torch.pi)) * H
        mean_x = (mean_theta_x / (2 * torch.pi)) * W

        # atan2 returns values in (-π, π], so shift negative values
        mean_y = torch.where(mean_y < 0, mean_y + H, mean_y)
        mean_x = torch.where(mean_x < 0, mean_x + W, mean_x)

        return torch.stack([mean_y, mean_x], dim=1)  # (B, 2)

    def _toroidal_displacement(self, com_new, com_old):
        """
        Compute the shortest displacement vector on a torus between two CoMs.

        Args:
            com_new: Tensor (B, 2) with (y, x) coordinates
            com_old: Tensor (B, 2) with (y, x) coordinates

        Returns:
            Tensor (B, 2) displacement taking shortest path on torus.
        """
        H, W = self.automaton.board_size
        sizes = torch.tensor([H, W], device=com_new.device, dtype=com_new.dtype)

        delta = com_new - com_old  # (B, 2)

        # Wrap to shortest path: if |delta| > size/2, go the other way
        delta = torch.where(delta > sizes / 2, delta - sizes, delta)
        delta = torch.where(delta < -sizes / 2, delta + sizes, delta)

        return delta

    def _rotate_states(self, states):
        """Apply a random rotation to each batch element independently.

        Uses bilinear interpolation via ``affine_grid`` / ``grid_sample``
        with zero-padding (rotated-out regions become 0).

        Args:
            states: Tensor of shape (B, 1, H, W).

        Returns:
            Rotated tensor of same shape.
        """
        B = states.shape[0]
        angles = torch.rand(B, device=self.device, dtype=self.dtype) * (2 * torch.pi)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        # Build per-element 2x3 affine matrices (inverse rotation for grid_sample)
        theta = torch.zeros(B, 2, 3, device=self.device, dtype=self.dtype)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = sin_a
        theta[:, 1, 0] = -sin_a
        theta[:, 1, 1] = cos_a

        grid = F.affine_grid(theta, states.size(), align_corners=False)
        rotated = F.grid_sample(states, grid, mode='bilinear',
                                padding_mode='zeros', align_corners=False)
        return rotated

    def reset(self):
        """Resets environment, samples update rules + initial states, and direction/costs."""
        # Resample Lenia params and initial states from the sampler
        if self.param_sampler is not None:
            new_params, init_states = self.param_sampler.sample(
                n=self.batch_size, device=self.device,
            )
            self.automaton.update_params(new_params)
        else:
            init_states = None

        # Sample action cost per environment
        self.action_cost = (
            self.action_cost_range[0]
            + (self.action_cost_range[1] - self.action_cost_range[0])
            * torch.rand(self.batch_size, device=self.device, dtype=self.dtype)
        )

        # Sample random direction per environment (unit vector in R^2).
        # When allowed_quadrants is set, draw isotropically then fold into the
        # selected quadrants by taking |dy|, |dx| and applying per-batch signs.
        # Folding via abs() preserves the arc-uniform distribution within each
        # quadrant (the source is rotationally symmetric).
        dir_raw = torch.randn(self.batch_size, 2, device=self.device, dtype=self.dtype)
        norms = dir_raw.norm(dim=1, keepdim=True).clamp(min=1e-8)
        unit_dir = dir_raw / norms

        if self.allowed_quadrants is not None:
            n_q = self._quadrant_signs.shape[0]
            q_idx = torch.randint(
                0, n_q, (self.batch_size,), device=self.device,
            )
            signs = self._quadrant_signs[q_idx]  # (B, 2)
            self.direction = unit_dir.abs() * signs
        else:
            self.direction = unit_dir

        # Reset counters
        self.current_step = 0
        self.done = torch.zeros(self.batch_size, device=self.device, dtype=torch.bool)

        # Set initial state from sampler (or fall back to zeros),
        # applying a random rotation to each batch element.
        if init_states is not None:
            self.state = self._rotate_states(init_states.to(dtype=self.dtype))
        else:
            self.state = self.automaton.init_state(batch_size=self.batch_size)

        # Target mass from the loaded initial state (per batch element)
        self.target_mass = self.state.sum(dim=(1, 2, 3))  # (B,)

        # Initialize center-of-mass history
        com0 = self._compute_center_of_mass(self.state)  # (B, 2)
        self.com_history = com0.unsqueeze(1).repeat(1, self.window_size, 1)

        obs = {
            "state": self._get_obs(self.state),
            "context": self._get_context(),
        }
        info = {}
        return obs, info

    def _update_com_history(self, com_t):
        """
        Update center-of-mass history with new CoM value.

        Args:
            com_t: Tensor of shape (B, 2)
        """
        # Oldest CoM is at index 0
        self.com_history = torch.roll(self.com_history, shifts=-1, dims=1)
        self.com_history[:, -1, :] = com_t

    def _compute_reward(self, state):
        """
        Compute directional reward based on cosine similarity between CoM
        displacement and the target direction, plus a mass deviation penalty.

        Velocity reward: ``cos_sim * 3`` (range [-3, 3]).

        Mass penalty: sqrt-compressed fractional deviation from initial mass.
        ``-sqrt(|M - M0| / M0) * weight`` (range [-weight, 0]).
        The sqrt compression amplifies the gradient near the target (where
        it matters most) and saturates for large deviations, matching the
        reward shape that trained well in the mass-targeting task.

        Returns:
            reward_core: Tensor (B,) total reward before action cost.
            info_dict: Dict with detailed components.
        """
        com_old = self.com_history[:, 0, :].clone()  # (B, 2)
        com_t = self._compute_center_of_mass(state)  # (B, 2)

        # Update history for next step
        self._update_com_history(com_t)

        # Compute toroidal displacement (shortest path on torus)
        delta = self._toroidal_displacement(com_t, com_old)  # (B, 2)

        # Cosine similarity between movement vector and target direction.
        # self.direction is already unit-length, so target_norm == 1.
        movement_norm = delta.norm(dim=1)  # (B,)
        dot = (delta * self.direction).sum(dim=1)  # (B,)

        # When movement is (near-)zero, assign neutral similarity (0).
        cos_sim = torch.where(
            movement_norm < 1e-6,
            torch.zeros_like(dot),
            dot / movement_norm,
        )

        velocity_reward = cos_sim * 3  # in [-3, 3]

        # Mass penalty: sqrt-compressed fractional deviation from initial mass.
        # sqrt(deviation / target) gives range [0, 1] for deviations up to
        # the full mass, with steeper gradient near zero deviation.
        current_mass = state.sum(dim=(1, 2, 3))  # (B,)
        mass_deviation = torch.abs(current_mass - self.target_mass)  # (B,)
        safe_target = self.target_mass.clamp(min=1e-8)
        mass_penalty = -torch.sqrt(mass_deviation / safe_target) * self.mass_penalty_weight

        reward_core = velocity_reward + mass_penalty

        info_dict = {
            "reward": {
                "velocity": velocity_reward,
                "mass_penalty": mass_penalty,
                "cos_sim": cos_sim,
            },
            "com": com_t,
            "delta": delta,
            "direction": self.direction,
            "current_mass": current_mass,
            "target_mass": self.target_mass,
        }
        return reward_core, info_dict

    def step(self, action):
        """Applies action, evolves automaton, computes velocity reward minus action cost."""
        self._last_action = action
        self.state, action_costs = self._apply_action(self.state, action)
        self.state, _ = self._evolve_automaton(self.state)

        reward_core, info_dict = self._compute_reward(self.state)
        reward = reward_core - action_costs

        self.current_step += 1
        self.done = (self.current_step >= self.max_steps) | self.done

        state_dict = {
            "state": self._get_obs(self.state),
            "context": self._get_context(),
        }
        info_dict["reward"]["action_cost"] = action_costs
        info_dict["reward"]["total"] = reward

        return state_dict, reward, self.done, info_dict

    def _apply_action(self, state, action):
        """Decodes action, modifies circular region on grid, returns cost proportional to magnitude."""
        batch_size, _, rows, cols = state.shape
        device = state.device

        # Ensure action is (batch_size,)
        action = action.view(batch_size)

        # Decode action type and position
        action_type_idx = action // (rows * cols)  # (B,)
        action_value = self.action_value[action_type_idx]  # (B,)

        # Action cost is proportional to the magnitude of action value; no-op (zero) incurs zero cost.
        action_costs = torch.abs(action_value) * self.action_cost

        if self.action_cost_changes:
            action_costs = action_costs * self.current_step / self.max_steps

        flat_index = action % (rows * cols)
        row = flat_index // cols  # (B,)
        col = flat_index % cols  # (B,)

        # Cached circle offsets: shape (N_points,)
        dy = self.circle_dy.to(device)
        dx = self.circle_dx.to(device)
        n_points = dy.shape[0]

        # Target coordinates with torus wrapping: shapes (B, N_points)
        target_rows = (row.unsqueeze(1) + dy.view(1, n_points)) % rows
        target_cols = (col.unsqueeze(1) + dx.view(1, n_points)) % cols

        # Batch indices expanded to match (B, N_points)
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, n_points)

        # Current values at all circle locations
        current_values = state[batch_indices, 0, target_rows, target_cols]

        # Delta to apply, broadcast to (B, N_points)
        delta = action_value.unsqueeze(1)

        new_values = torch.clamp(current_values + delta, 0.0, 1.0)
        state[batch_indices, 0, target_rows, target_cols] = new_values

        return state, action_costs

    def sample_action(self):
        """Sample random actions. If biased_sample is True, positions are
        sampled near existing mass (within one kernel radius R); otherwise
        uniform over the full grid."""
        grid_size = self.automaton.board_size[0] * self.automaton.board_size[1]
        num_action_types = len(self.action_value)

        if not self.biased_sample:
            return torch.randint(
                0, num_action_types * grid_size,
                (self.batch_size, 1), device=self.device,
            )

        # Biased sampling: positions within kernel radius R of any alive cell
        radius = int(self.automaton.params.R[0].item())
        state_padded = F.pad(self.state, [radius] * 4, mode='circular')
        alive_mask = F.max_pool2d(
            state_padded.sum(dim=1, keepdim=True),
            kernel_size=2 * radius + 1, stride=1,
        ).squeeze(1) > 0  # (B, H, W)

        probs = alive_mask.view(self.batch_size, -1).float()  # (B, grid_size)
        probs_sum = probs.sum(dim=1, keepdim=True)
        empty = (probs_sum == 0)
        probs = torch.where(empty, torch.ones_like(probs), probs)
        probs = probs / probs.sum(dim=1, keepdim=True)
        action_coordinate = torch.multinomial(probs, num_samples=1)  # (B, 1)

        action_type = torch.randint(
            0, num_action_types, (self.batch_size, 1), device=self.device,
        )
        return action_type * grid_size + action_coordinate

    def render(self, return_first=True, render_scale: int = 1):
        """Renders state via the shared viridis colormap with direction arrows
        and action markers using the unified add/remove palette.

        Visualizes:
        - Light-blue arrow: target direction (from CoM)
        - Orange arrow: current movement direction (from CoM)
        - Green X + circle: action that added mass
        - Red X + circle: action that removed mass
        - No marker for no-op actions

        Args:
            render_scale: Nearest-neighbor upscale factor for the state so the
                AA arrows and action markers render at high resolution on
                top. Use >=4 for videos, 1 for training.
        """
        scale = int(max(1, render_scale))
        raw = self.automaton.draw(self.state, return_first)

        if raw.ndim == 3 and raw.shape[-1] == 1:
            gray = raw[..., 0]
        elif raw.ndim == 3 and raw.shape[-1] == 3:
            gray = raw.mean(axis=-1)
        elif raw.ndim == 4 and raw.shape[-1] == 1:
            gray = raw[..., 0]
        elif raw.ndim == 4 and raw.shape[-1] == 3:
            gray = raw.mean(axis=-1)
        else:
            gray = raw

        def _colorize(g):
            img = viz_style.apply_state_cmap(g)
            if scale > 1:
                img = viz_style.upscale_nn(img, scale)
            return img.copy()

        if not return_first:
            B = gray.shape[0]
            return np.stack([_colorize(gray[i]) for i in range(B)], axis=0)

        image = _colorize(gray)

        rows, cols = self.automaton.board_size
        b = 0  # first batch element

        # Compute CoM for arrow origin
        com = self._compute_center_of_mass(self.state)  # (B, 2) [y, x]
        com_y = float(com[b, 0].cpu()) * scale + scale / 2.0
        com_x = float(com[b, 1].cpu()) * scale + scale / 2.0

        arrow_length = max(rows, cols) * 0.18 * scale
        arrow_thickness = max(1.5, min(rows, cols) * scale / 110.0)

        # Target direction arrow — from CoM
        if self.direction is not None:
            target_dir = self.direction[b].cpu().numpy()  # [y, x]
            viz_style.draw_arrow_aa(
                image, com_y, com_x,
                target_dir[0], target_dir[1],
                length=arrow_length,
                color=viz_style.TARGET_COLOR,
                thickness=arrow_thickness,
            )

        # Current movement direction arrow (blue) — from CoM
        if self.com_history is not None:
            com_old = self.com_history[b, 0, :].cpu().numpy()  # oldest [y, x]
            com_new = np.array([float(com[b, 0].cpu()), float(com[b, 1].cpu())])
            # Toroidal displacement (in native grid units)
            delta = com_new - com_old
            if delta[0] > rows / 2:
                delta[0] -= rows
            elif delta[0] < -rows / 2:
                delta[0] += rows
            if delta[1] > cols / 2:
                delta[1] -= cols
            elif delta[1] < -cols / 2:
                delta[1] += cols

            movement_norm = np.sqrt(delta[0]**2 + delta[1]**2)
            if movement_norm > 1e-6:
                viz_style.draw_arrow_aa(
                    image, com_y, com_x,
                    delta[0], delta[1],
                    length=arrow_length,
                    color=viz_style.CURRENT_COLOR,
                    thickness=arrow_thickness,
                )

        # Action marker
        if self._last_action is not None:
            action = self._last_action[b]
            action_type_idx = action.item() // (rows * cols)
            flat_index = action.item() % (rows * cols)
            row = (flat_index // cols) * scale + scale // 2
            col = (flat_index % cols) * scale + scale // 2
            action_val = self.action_value[action_type_idx].item()

            if abs(action_val) >= 1e-6:
                viz_style.draw_action_marker(
                    image, row, col,
                    color=viz_style.action_color(action_val),
                    action_radius=self.action_radius * scale,
                    board_size=image.shape[:2],
                )

        return image


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import time
    import imageio
    from rlca.automata import BatchedLeniaParams
    from rlca.utils.soliton_param_sampler import SolitonParamSampler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create a placeholder automaton (params will be overwritten by sampler)
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([16], device=device),
        m=torch.tensor([0.1], device=device),
        s=torch.tensor([0.009], device=device),
        betas=[torch.tensor([1.0], device=device)],
    )
    automaton = automata.Lenia(board_size=(128, 128), params=params, device=device)

    # Load soliton sampler (update path to your data directory)
    sampler = SolitonParamSampler(data_dir="path/to/soliton_data")

    env = LeniaEnvTimeVelocityV3(
        automaton,
        max_steps=500,
        batch_size=3,
        action_radius=0,
        window_size=5,
        param_sampler=sampler,
    )

    state, _ = env.reset()

    done = torch.zeros(env.batch_size, device=device, dtype=torch.bool)
    counter = 0
    while not done.any():
        print(f"Step {counter}")
        action = env.sample_action()
        state, reward, done, info = env.step(action)
        counter += 1