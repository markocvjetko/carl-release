import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from rlca import automata
from rlca.environment import environment


class LeniaEnvTimeVelocityV3Sparse(environment.Environment):
    """
    Lenia RL environment with sparse end-of-episode reward.

    The agent interacts for `max_steps` steps with zero reward. After the
    final step the automaton is evolved for an additional `rollout_steps`
    steps without agent intervention. The reward is then computed from the
    center-of-mass displacement observed during this post-episode rollout
    compared to a randomly sampled target direction, plus a mass deviation
    penalty.

    Time and direction are provided in the context vector.
    """

    def __init__(
        self,
        automaton: automata.Lenia,
        batch_size: int = 1,
        max_steps: int = 200,
        action_radius: int = 5,
        action_value=[0.3, 0.5, 0.7, -0.3, -0.5, -0.7, 0.0],
        rollout_steps: int = 20,
        mass_penalty_weight: float = 1.0,
        dtype=torch.float32,
        return_params: bool = False,
    ):
        """
        Args:
            automaton: The Lenia automaton. Contains the update rules with which
                the environment evolves inbetween actions.
            batch_size: Number of parallel environments.
            max_steps: Length of the interactive episode (agent actions).
            action_radius: Radius of the action circle.
            action_value: List of action magnitudes for discrete actions.
            rollout_steps: Number of automaton steps to run after the last
                agent action (post-episode rollout) for reward computation.
            mass_penalty_weight: Weight for the mass deviation penalty. The
                penalty is scaled to match the magnitude of velocity reward.
            dtype: Data type.
            return_params: If True, Lenia parameters are returned in
                obs["context"].
        """

        super().__init__(automaton, batch_size, max_steps)
        self.action_radius = action_radius
        self.action_value = torch.tensor(action_value, device=self.device, dtype=dtype)
        self.rollout_steps = max(1, int(rollout_steps))
        self.dtype = dtype

        self._last_action = None
        self.return_params = return_params
        self.mass_penalty_weight = mass_penalty_weight

        # Direction per batch element: shape (B, 2), sampled at reset.
        self.direction = None

        # Target mass for each batch element (set at reset after glider init)
        self.target_mass = None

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

        # Load glider pattern for initialization
        glider_path = Path(__file__).parent / "glider_downscaled.npy"
        glider_np = np.load(glider_path)
        self.glider_template = torch.from_numpy(glider_np).to(device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------

    def observation_space(self):
        """Returns observation space with state and context shapes.

        Returns:
            dict with:
                - "shape": (B, 1, H, W) state tensor shape
                - "context_shape": (B, context_dim) context vector shape
                - "dtype": data type
        """
        # Context: [time, direction_y, direction_x] + optional params
        base_context_dim = 3  # time, direction_y, direction_x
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

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------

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
        Returns context vector with time and direction components.

        Context columns:
            [time, direction_y, direction_x, (optional Lenia params...)]
        """
        # Normalized time (0 to 1 over episode)
        time_normalized = torch.full(
            (self.batch_size, 1),
            self.current_step / self.max_steps,
            device=self.device,
            dtype=self.dtype,
        )

        # Direction is already unit-length in [-1, 1]; we keep it as-is.
        direction = self.direction

        parts = [time_normalized, direction]

        if self.return_params:
            parts.append(self.automaton.params.to_feature_vector())

        context = torch.cat(parts, dim=1)
        return context

    # ------------------------------------------------------------------
    # Center-of-mass utilities
    # ------------------------------------------------------------------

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

        # Map grid coordinates to angles in [0, 2pi)
        theta_y = (2 * torch.pi * self.Y / H)  # (H, W)
        theta_x = (2 * torch.pi * self.X / W)  # (H, W)

        # Weighted mean of sin and cos for each dimension
        sin_y = (P * torch.sin(theta_y)).sum(dim=(1, 2))  # (B,)
        cos_y = (P * torch.cos(theta_y)).sum(dim=(1, 2))
        sin_x = (P * torch.sin(theta_x)).sum(dim=(1, 2))
        cos_x = (P * torch.cos(theta_x)).sum(dim=(1, 2))

        # Recover mean angle via atan2, result in (-pi, pi]
        mean_theta_y = torch.atan2(sin_y, cos_y)
        mean_theta_x = torch.atan2(sin_x, cos_x)

        # Map back to grid coordinates in [0, H) and [0, W)
        mean_y = (mean_theta_y / (2 * torch.pi)) * H
        mean_x = (mean_theta_x / (2 * torch.pi)) * W

        # atan2 returns values in (-pi, pi], so shift negative values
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

    # ------------------------------------------------------------------
    # Glider initialisation
    # ------------------------------------------------------------------

    def _rotate_glider(self, glider: torch.Tensor, angle: float) -> torch.Tensor:
        """
        Rotate a 2D glider pattern by the given angle using bilinear interpolation.

        Args:
            glider: Tensor of shape (H, W)
            angle: Rotation angle in radians

        Returns:
            Rotated tensor of same shape (H, W)
        """
        h, w = glider.shape
        # Add batch and channel dims for grid_sample: (1, 1, H, W)
        glider_4d = glider.unsqueeze(0).unsqueeze(0)

        # Create rotation matrix (2x3 affine)
        cos_a = torch.cos(torch.tensor(angle, device=self.device, dtype=self.dtype))
        sin_a = torch.sin(torch.tensor(angle, device=self.device, dtype=self.dtype))

        # Rotation matrix for affine_grid (inverse rotation to sample correctly)
        theta = torch.tensor([
            [cos_a, sin_a, 0],
            [-sin_a, cos_a, 0]
        ], device=self.device, dtype=self.dtype).unsqueeze(0)

        grid = F.affine_grid(theta, glider_4d.size(), align_corners=False)
        rotated = F.grid_sample(glider_4d, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        return rotated.squeeze(0).squeeze(0)

    def _init_glider_state(self) -> torch.Tensor:
        """
        Initialize state with rotated gliders centered on the board.

        Returns:
            state: Tensor of shape (B, 1, H, W)
        """
        B = self.batch_size
        H, W = self.automaton.board_size
        gh, gw = self.glider_template.shape

        state = torch.zeros((B, 1, H, W), device=self.device, dtype=self.dtype)

        for b in range(B):
            # Random rotation angle for this batch element
            angle = torch.rand(1, device=self.device).item() * 2 * np.pi
            rotated_glider = self._rotate_glider(self.glider_template, angle)

            # Place glider at center of board
            start_row = (H - gh) // 2
            start_col = (W - gw) // 2

            state[b, 0, start_row:start_row + gh, start_col:start_col + gw] = rotated_glider

        return state

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self):
        """Resets environment, samples direction, initializes glider with random rotation and perturbation."""
        # Sample random direction per environment (unit vector in R^2)
        # Draw from Normal(0,1) and normalize.
        dir_raw = torch.randn(self.batch_size, 2, device=self.device, dtype=self.dtype)
        norms = dir_raw.norm(dim=1, keepdim=True).clamp(min=1e-8)
        self.direction = dir_raw / norms

        # Reset counters (from parent class logic)
        self.current_step = 0
        self.done = torch.zeros(self.batch_size, device=self.device, dtype=torch.bool)

        # Initialize state with rotated gliders
        self.state = self._init_glider_state() * 2

        # Store target mass from the freshly initialized glider (before perturbation)
        # Shape: (B,)
        self.target_mass = self.state.sum(dim=(1, 2, 3))
        #self.target_mass = torch.tensor([150], device=self.device, dtype=self.dtype)

        # Apply 1-3 random actions to perturb the glider
        grid_size = self.automaton.board_size[0] * self.automaton.board_size[1]
        num_action_types = len(self.action_value)
        n_warmup = torch.randint(1, 4, (1,)).item()  # 1, 2, or 3
        for _ in range(n_warmup):
            action = torch.randint(
                0,
                num_action_types * grid_size,
                (self.batch_size, 1),
                device=self.device,
                dtype=torch.int64,
            )
            self.state = self._apply_action(self.state, action)

        # Build observation and context
        obs = {
            "state": self._get_obs(self.state),
            "context": self._get_context(),
        }
        info = {}
        return obs, info

    # ------------------------------------------------------------------
    # Reward (sparse – only at end of episode)
    # ------------------------------------------------------------------

    def _compute_final_reward(self, state):
        """
        Run the automaton for `rollout_steps` steps without agent actions and
        compute the directional reward from the resulting CoM displacement,
        plus a mass deviation penalty from the post-rollout state.

        Args:
            state: Tensor (B, 1, H, W) – state after the last agent action
                and normal automaton step.

        Returns:
            reward: Tensor (B,) final sparse reward.
            info_dict: Dict with detailed reward components.
        """
        # Record CoM before the rollout
        com_before = self._compute_center_of_mass(state)  # (B, 2)

        # Post-episode rollout: evolve automaton without actions,
        # rendering each intermediate frame for video recording.
        rollout_state = state
        rollout_frames = []
        saved_state = self.state
        for _ in range(self.rollout_steps):
            rollout_state, _ = self._evolve_automaton(rollout_state)
            self.state = rollout_state
            rollout_frames.append(self.render(return_first=True))
        self.state = saved_state

        # Record CoM after the rollout
        com_after = self._compute_center_of_mass(rollout_state)  # (B, 2)

        # Compute toroidal displacement over the rollout
        delta = self._toroidal_displacement(com_after, com_before)  # (B, 2)

        # Cosine similarity between movement vector and target direction.
        # self.direction is already unit-length, so target_norm == 1.
        movement_norm = delta.norm(dim=1)  # (B,)
        dot = (delta * self.direction).sum(dim=1)  # (B,)

        # When movement is (near-)zero, assign worst similarity (-1).
        cos_sim = torch.where(
            movement_norm < 1e-6,
            torch.full_like(dot, -1.0),
            dot / movement_norm,
        )

        velocity_reward = cos_sim  # in [-1, 1]

        # Mass penalty: negative absolute deviation from target mass,
        # normalized by target mass so that the penalty is in a
        # comparable [-1, 0] range when deviation equals the full mass.
        current_mass = rollout_state.sum(dim=(1, 2, 3))  # (B,)
        mass_deviation = torch.abs(current_mass - self.target_mass)  # (B,)
        safe_target = self.target_mass.clamp(min=1e-8)
        mass_penalty = -(mass_deviation / safe_target) * self.mass_penalty_weight

        reward = velocity_reward + mass_penalty

        info_dict = {
            "reward": {
                "velocity": velocity_reward,
                "mass_penalty": mass_penalty,
                "cos_sim": cos_sim,
                "action_cost": torch.zeros(self.batch_size, device=self.device, dtype=self.dtype),
                "total": reward,
            },
            "com": com_after,
            "com_before_rollout": com_before,
            "delta": delta,
            "direction": self.direction,
            "current_mass": current_mass,
            "target_mass": self.target_mass,
            "rollout_frames": rollout_frames,
        }
        return reward, info_dict

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action):
        """
        Applies action, evolves automaton one step. Returns zero reward for
        all intermediate steps. On the final step, runs a post-episode
        rollout and returns the sparse directional reward.
        """
        self._last_action = action
        self.state = self._apply_action(self.state, action)
        self.state, _ = self._evolve_automaton(self.state)

        self.current_step += 1
        is_final = self.current_step >= self.max_steps
        self.done = is_final | self.done

        if is_final:
            reward, info_dict = self._compute_final_reward(self.state)
        else:
            reward = torch.zeros(self.batch_size, device=self.device, dtype=self.dtype)
            info_dict = {
                "reward": {
                    "velocity": torch.zeros(self.batch_size, device=self.device, dtype=self.dtype),
                    "mass_penalty": torch.zeros(self.batch_size, device=self.device, dtype=self.dtype),
                    "cos_sim": torch.zeros(self.batch_size, device=self.device, dtype=self.dtype),
                    "action_cost": torch.zeros(self.batch_size, device=self.device, dtype=self.dtype),
                    "total": reward,
                },
                "delta": torch.zeros(self.batch_size, 2, device=self.device, dtype=self.dtype),
                "current_mass": self.state.sum(dim=(1, 2, 3)),
                "target_mass": self.target_mass,
            }

        state_dict = {
            "state": self._get_obs(self.state),
            "context": self._get_context(),
        }

        return state_dict, reward, self.done, info_dict

    # ------------------------------------------------------------------
    # Action application (no cost)
    # ------------------------------------------------------------------

    def _apply_action(self, state, action):
        """Decodes action, modifies circular region on grid. No action cost."""
        batch_size, _, rows, cols = state.shape
        device = state.device

        # Ensure action is (batch_size,)
        action = action.view(batch_size)

        # Decode action type and position
        action_type_idx = action // (rows * cols)  # (B,)
        action_value = self.action_value[action_type_idx]  # (B,)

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

        return state

    def sample_action(self):
        """Samples random actions uniformly over all action types and positions."""
        grid_size = self.automaton.board_size[0] * self.automaton.board_size[1]
        num_action_types = len(self.action_value)
        return torch.randint(
            0,
            num_action_types * grid_size,
            (self.batch_size, 1),
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _draw_direction_arrow(self, image, direction, center_row, center_col, arrow_length=6, color=None):
        """Draw a direction arrow on the image.

        Args:
            image: RGB image array (H, W, 3)
            direction: (2,) array with [dir_y, dir_x] components
            center_row, center_col: Center position of the arrow
            arrow_length: Length of the arrow in pixels
            color: RGB color array, defaults to white
        """
        if color is None:
            color = np.array([1.0, 1.0, 1.0])  # White

        H, W = image.shape[:2]
        dir_y, dir_x = direction[0], direction[1]

        # Normalize direction (should already be unit length, but just in case)
        norm = np.sqrt(dir_y**2 + dir_x**2)
        if norm < 1e-6:
            return image
        dir_y, dir_x = dir_y / norm, dir_x / norm

        # Draw main arrow line from center to tip
        for t in np.linspace(0, arrow_length, int(arrow_length * 2)):
            r = int(center_row + t * dir_y)
            c = int(center_col + t * dir_x)
            if 0 <= r < H and 0 <= c < W:
                image[r, c] = color

        # Arrow head: two short lines at ~135 degrees from the direction
        head_length = arrow_length * 0.4
        tip_row = center_row + arrow_length * dir_y
        tip_col = center_col + arrow_length * dir_x

        # Rotate direction by +/- 135 degrees for arrow head
        angle = np.arctan2(dir_y, dir_x)
        for head_angle_offset in [2.5, -2.5]:  # ~143 degrees
            head_angle = angle + head_angle_offset
            head_dy = np.sin(head_angle)
            head_dx = np.cos(head_angle)
            for t in np.linspace(0, head_length, int(head_length * 2)):
                r = int(tip_row + t * head_dy)
                c = int(tip_col + t * head_dx)
                if 0 <= r < H and 0 <= c < W:
                    image[r, c] = color

        return image

    def render(self, return_first=True):
        """Renders state as RGB image with direction arrow and action marker."""
        image = self.automaton.draw(self.state, return_first)

        # Ensure image is RGB for colored markers (H, W, 3)
        if image.ndim == 3 and image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        rows, cols = self.automaton.board_size

        # Draw direction arrow in top-left corner
        if self.direction is not None and return_first:
            direction = self.direction[0].cpu().numpy()  # First batch element
            arrow_center_row = 12
            arrow_center_col = 12
            arrow_color = np.array([0.0, 1.0, 1.0])  # Cyan
            image = self._draw_direction_arrow(
                image, direction, arrow_center_row, arrow_center_col,
                arrow_length=8, color=arrow_color
            )

        # Plot where the action was applied
        if self._last_action is not None and return_first:
            action = self._last_action[0]

            # Decode action type and position
            action_type_idx = action.item() // (rows * cols)
            flat_index = action.item() % (rows * cols)
            row = flat_index // cols
            col = flat_index % cols

            # Skip drawing if action value is effectively zero (no-op)
            action_val = self.action_value[action_type_idx].item()
            if abs(action_val) < 1e-6:
                return image

            # Color palette for different action types
            color_palette = [
                np.array([1.0, 0.0, 0.0]),  # Red
                np.array([0.0, 1.0, 0.0]),  # Green
                np.array([0.0, 0.0, 1.0]),  # Blue
                np.array([1.0, 1.0, 0.0]),  # Yellow
                np.array([1.0, 0.0, 1.0]),  # Magenta
                np.array([0.0, 1.0, 1.0]),  # Cyan
                np.array([1.0, 0.5, 0.0]),  # Orange
                np.array([0.5, 0.0, 1.0]),  # Purple
            ]
            color = color_palette[action_type_idx % len(color_palette)]
            marker_size = 2

            for k in range(-marker_size, marker_size + 1):
                # Diagonal 1: (row+k, col+k)
                r1, c1 = row + k, col + k
                if 0 <= r1 < rows and 0 <= c1 < cols:
                    image[r1, c1] = color

                # Diagonal 2: (row+k, col-k)
                r2, c2 = row + k, col - k
                if 0 <= r2 < rows and 0 <= c2 < cols:
                    image[r2, c2] = color

        return image


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import time
    import imageio
    from rlca.automata import BatchedLeniaParams

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([16], device=device),
        m=torch.tensor([0.1], device=device),
        s=torch.tensor([0.009], device=device),
        betas=[torch.tensor([1.0], device=device)],
    )
    automaton = automata.Lenia(board_size=(128, 128), params=params, device=device)

    env = LeniaEnvTimeVelocityV3Sparse(
        automaton,
        max_steps=10,
        batch_size=3,
        action_radius=0,
        rollout_steps=20,
    )
    from rlca.environment.utils.wrappers import RecordVideoWrapper
    # video wrapper
    env = RecordVideoWrapper(env, video_folder="lenia_env_time_velocity_v3_sparse_simulation", rec_freq=1)

    state, _ = env.reset()

    done = torch.zeros(env.batch_size, device=device, dtype=torch.bool)
    counter = 0
    while not done.any():
        print(f"Step {counter}")
        action = env.sample_action()
        state, reward, done, info = env.step(action)
        counter += 1

    print(f"Final reward: {reward}")

    
