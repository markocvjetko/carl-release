"""
Interactive Maze Navigation Demo with Trained Velocity Agent.

Guide a Lenia soliton through procedurally generated mazes by setting the
trained DQN agent's target direction and action cost. The agent handles
low-level soliton steering; you provide high-level navigation.

Controls:
  - Click on maze view: set direction from soliton toward click point
  - Click on direction plot: set direction from unit circle
  - Play/Pause: toggle automatic agent stepping
  - Step: take a single agent step
  - Reset: generate a new maze and soliton
  - Action Cost slider: adjust the action cost penalty
"""

import os
import argparse
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
from collections import deque
from omegaconf import OmegaConf

from rlca.automata import Lenia, BatchedLeniaParams
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils import viz_style
from rlca.utils.soliton_param_sampler import SolitonParamSampler


# ---------------------------------------------------------------------------
# Maze generation via randomized DFS on a grid with thick corridors
# ---------------------------------------------------------------------------

def generate_maze_dfs(board_h, board_w, corridor_width, wall_width, device, dtype):
    """
    Generate a maze using randomized depth-first search on a coarse grid,
    then render it onto a fine pixel grid with thick corridors.

    Returns:
        maze: (H, W) tensor, 1=wall 0=free
        start_pos: (2,) tensor (row, col) center of the start cell
        target_pos: (2,) tensor (row, col) center of the target cell
    """
    cw = corridor_width
    ww = wall_width
    cell_size = cw + ww  # pitch between cell centers

    # Border padding: enough wall to prevent toroidal leakage
    border = max(ww, 10)

    # How many cells fit
    cols = (board_w - 2 * border + ww) // cell_size
    rows = (board_h - 2 * border + ww) // cell_size
    cols = max(2, cols)
    rows = max(2, rows)

    # Offsets so the grid is centered
    offset_y = (board_h - (rows * cell_size - ww)) // 2
    offset_x = (board_w - (cols * cell_size - ww)) // 2

    # --- Randomized DFS to carve a spanning tree ---
    visited = [[False] * cols for _ in range(rows)]
    # edges[r][c] = set of (nr, nc) neighbours connected by a passage
    edges = [[set() for _ in range(cols)] for _ in range(rows)]

    stack = [(0, 0)]
    visited[0][0] = True

    while stack:
        r, c = stack[-1]
        neighbours = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                neighbours.append((nr, nc))
        if neighbours:
            nr, nc = random.choice(neighbours)
            edges[r][c].add((nr, nc))
            edges[nr][nc].add((r, c))
            visited[nr][nc] = True
            stack.append((nr, nc))
        else:
            stack.pop()

    # --- Add extra passages (loops) to make the maze less of a perfect tree ---
    # This creates multiple paths and makes the maze more interesting.
    num_extra = max(1, (rows * cols) // 5)
    for _ in range(num_extra):
        r = random.randint(0, rows - 1)
        c = random.randint(0, cols - 1)
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        random.shuffle(dirs)
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in edges[r][c]:
                edges[r][c].add((nr, nc))
                edges[nr][nc].add((r, c))
                break

    # --- Render onto pixel grid ---
    maze = torch.ones((board_h, board_w), device=device, dtype=dtype)

    def cell_center(r, c):
        cy = offset_y + r * cell_size + cw // 2
        cx = offset_x + c * cell_size + cw // 2
        return cy, cx

    def carve_rect(y0, x0, y1, x1):
        """Set maze pixels to 0 in the rectangle [y0:y1, x0:x1]."""
        y0 = max(0, y0)
        x0 = max(0, x0)
        y1 = min(board_h, y1)
        x1 = min(board_w, x1)
        maze[y0:y1, x0:x1] = 0

    # Carve each cell
    for r in range(rows):
        for c in range(cols):
            top = offset_y + r * cell_size
            left = offset_x + c * cell_size
            carve_rect(top, left, top + cw, left + cw)

    # Carve passages between connected cells
    for r in range(rows):
        for c in range(cols):
            for nr, nc in edges[r][c]:
                if (nr, nc) > (r, c):  # avoid double-carving
                    top1 = offset_y + r * cell_size
                    left1 = offset_x + c * cell_size
                    top2 = offset_y + nr * cell_size
                    left2 = offset_x + nc * cell_size
                    # Carve the wall between the two cells
                    min_y = min(top1, top2)
                    min_x = min(left1, left2)
                    max_y = max(top1, top2) + cw
                    max_x = max(left1, left2) + cw
                    carve_rect(min_y, min_x, max_y, max_x)

    # --- Pick start and target ---
    # Use BFS to find the longest shortest-path for a challenging maze
    from collections import deque as bfs_deque

    def bfs_distances(start_r, start_c):
        dist = [[-1] * cols for _ in range(rows)]
        dist[start_r][start_c] = 0
        q = bfs_deque([(start_r, start_c)])
        while q:
            r, c = q.popleft()
            for nr, nc in edges[r][c]:
                if dist[nr][nc] == -1:
                    dist[nr][nc] = dist[r][c] + 1
                    q.append((nr, nc))
        return dist

    # First BFS from corner (0,0) to find farthest cell
    dist0 = bfs_distances(0, 0)
    max_d, far_r, far_c = -1, 0, 0
    for r in range(rows):
        for c in range(cols):
            if dist0[r][c] > max_d:
                max_d, far_r, far_c = dist0[r][c], r, c

    # Second BFS from farthest cell to find the other endpoint
    dist1 = bfs_distances(far_r, far_c)
    max_d2, end_r, end_c = -1, 0, 0
    for r in range(rows):
        for c in range(cols):
            if dist1[r][c] > max_d2:
                max_d2, end_r, end_c = dist1[r][c], r, c

    start_cy, start_cx = cell_center(far_r, far_c)
    target_cy, target_cx = cell_center(end_r, end_c)

    start_pos = torch.tensor([start_cy, start_cx], device=device, dtype=torch.long)
    target_pos = torch.tensor([target_cy, target_cx], device=device, dtype=torch.long)

    return maze, start_pos, target_pos


# ---------------------------------------------------------------------------
# Frame stack buffer
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main demo class
# ---------------------------------------------------------------------------

class InteractiveMazeAgentDemo:
    """Interactive demo: navigate a soliton through mazes using a trained velocity agent."""

    def __init__(
        self,
        checkpoint_path,
        config_path=None,
        board_size=(500, 500),
        corridor_width=40,
        wall_width=10,
        proximity_threshold=12.0,
        mass_death_fraction=0.3,
        history_length=400,
        target_sigma=8.0,
        rule_idx=None,
    ):
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.board_size = tuple(board_size)
        self.corridor_width = corridor_width
        self.wall_width = wall_width
        self.proximity_threshold = proximity_threshold
        self.mass_death_fraction = mass_death_fraction
        self.history_length = history_length
        self.target_sigma = target_sigma
        self.rule_idx = rule_idx
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load config, env, model
        self.cfg = self._load_config()
        self.dtype = getattr(torch, self.cfg.dtype)
        self._setup_environment()
        self._load_model()

        # State
        self.paused = True
        self.step_count = 0
        self.goal_reached = False
        self.soliton_dead = False
        self._last_action = None
        self._last_q_values = None

        # Maze state
        self.maze_wall_mask = None  # (H, W) tensor, 1=wall 0=free
        self.start_pos = None
        self.target_pos = None
        self.target_channel = None  # (H, W) Gaussian blob

        # History
        self.history = {
            "reward": deque(maxlen=history_length),
            "velocity": deque(maxlen=history_length),
            "mass_penalty": deque(maxlen=history_length),
            "action_cost": deque(maxlen=history_length),
            "collision": deque(maxlen=history_length),
            "distance": deque(maxlen=history_length),
        }

        # Initialize maze and figure
        self._reset_maze()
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
        """Create the Lenia automaton at the larger board size and the velocity env."""
        params = BatchedLeniaParams(
            dt=torch.tensor([self.cfg.lenia.dt], device=self.device),
            R=torch.tensor([self.cfg.lenia.R], device=self.device),
            m=torch.tensor([self.cfg.lenia.m], device=self.device),
            s=torch.tensor([self.cfg.lenia.s], device=self.device),
            betas=[torch.tensor(list(self.cfg.lenia.betas), device=self.device)],
        )
        # Use the larger board size instead of config's 115x115
        self.automaton = Lenia(
            board_size=self.board_size, params=params, device=self.device,
        )

        self.param_sampler = SolitonParamSampler(
            data_dir=self.cfg.lenia.soliton_data_dir,
        )
        # Original soliton state size (from the .npz files)
        self._soliton_state_size = tuple(self.param_sampler.entries[0]["state"].shape)

        mass_penalty_weight = getattr(self.cfg.env, "mass_penalty_weight", 1.0)
        self.env = LeniaEnvTimeVelocityV3(
            automaton=self.automaton,
            batch_size=1,
            max_steps=10_000,
            action_radius=self.cfg.env.action_radius,
            action_value=list(self.cfg.env.action_value),
            action_cost_range=tuple(self.cfg.env.action_cost_range),
            action_cost_changes=self.cfg.env.action_cost_changes,
            window_size=self.cfg.env.window_size,
            mass_penalty_weight=mass_penalty_weight,
            dtype=self.dtype,
            param_sampler=None,  # We handle sampling ourselves
        )

        self.frame_stack_k = self.cfg.env.frame_stack
        H, W = self.board_size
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
    # Soliton state handling (pad 115x115 -> board_size)
    # ------------------------------------------------------------------

    def _pad_soliton_state(self, small_state):
        """Pad a (1, 1, sH, sW) soliton state to (1, 1, H, W) by centering it."""
        _, _, sH, sW = small_state.shape
        H, W = self.board_size
        if sH == H and sW == W:
            return small_state
        padded = torch.zeros((1, 1, H, W), device=self.device, dtype=self.dtype)
        y0 = (H - sH) // 2
        x0 = (W - sW) // 2
        padded[:, :, y0:y0 + sH, x0:x0 + sW] = small_state
        return padded

    # ------------------------------------------------------------------
    # Maze generation
    # ------------------------------------------------------------------

    def _create_target_channel(self, target_pos):
        """Create Gaussian blob at target position. Returns (H, W) tensor."""
        H, W = self.board_size
        row_grid = torch.arange(H, device=self.device, dtype=self.dtype).view(H, 1)
        col_grid = torch.arange(W, device=self.device, dtype=self.dtype).view(1, W)
        dist_sq = (row_grid - target_pos[0].float()) ** 2 + (col_grid - target_pos[1].float()) ** 2
        return torch.exp(-dist_sq / (2 * self.target_sigma ** 2))

    # ------------------------------------------------------------------
    # Soliton placement & reset
    # ------------------------------------------------------------------

    def _place_soliton_at(self, state, target_pos):
        """Roll the soliton state so its center of mass is at target_pos."""
        com = self.env._compute_center_of_mass(state)  # (1, 2)
        shift_y = int(target_pos[0].item() - com[0, 0].item())
        shift_x = int(target_pos[1].item() - com[0, 1].item())
        return torch.roll(state, shifts=(shift_y, shift_x), dims=(2, 3))

    def _apply_wall_collision(self):
        """Zero out soliton mass at wall positions. Returns total mass lost."""
        wall_mask = self.maze_wall_mask > 0.5  # (H, W)
        collision_mass = (self.env.state[:, 0, :, :] * wall_mask.float()).sum().item()
        self.env.state[:, 0, :, :] *= (~wall_mask).float()
        return collision_mass

    def _reset_maze(self):
        """Generate a new maze, place soliton at start, reset all state."""
        H, W = self.board_size

        # Generate maze using DFS algorithm
        maze, start_pos, target_pos = generate_maze_dfs(
            H, W, self.corridor_width, self.wall_width, self.device, self.dtype,
        )
        self.maze_wall_mask = maze
        self.start_pos = start_pos
        self.target_pos = target_pos
        self.target_channel = self._create_target_channel(target_pos)
        self._build_maze_background()

        # Reset env (initializes action_cost, direction, com_history, etc.)
        self.obs, _ = self.env.reset()

        # Sample soliton params and state from the sampler
        if self.rule_idx is not None:
            new_params, init_states = self.param_sampler.sample_by_index(
                [self.rule_idx], device=self.device,
            )
        else:
            new_params, init_states = self.param_sampler.sample(n=1, device=self.device)
        self.automaton.update_params(new_params)

        # Pad small soliton state to board size, rotate, place at start
        init_states = self._pad_soliton_state(init_states.to(dtype=self.dtype))
        init_states = self.env._rotate_states(init_states)
        init_states = self._place_soliton_at(init_states, start_pos)
        self.env.state = init_states

        # Apply wall collision to initial placement
        self._apply_wall_collision()

        # Recompute env internals for post-collision state
        self.env.target_mass = self.env.state.sum(dim=(1, 2, 3))
        com0 = self.env._compute_center_of_mass(self.env.state)
        self.env.com_history = com0.unsqueeze(1).repeat(1, self.env.window_size, 1)

        # Pin the env timestep so the agent always sees a fixed time context
        self.env.current_step = 50

        # Build obs
        self.obs = {
            "state": self.env._get_obs(self.env.state),
            "context": self.env._get_context(),
        }
        self.frame_buffer.reset(self.obs["state"])

        # Reset tracking
        self.step_count = 0
        self.goal_reached = False
        self.soliton_dead = False
        self._last_action = None
        self._last_q_values = None
        for key in self.history:
            self.history[key].clear()

    # ------------------------------------------------------------------
    # Agent & stepping
    # ------------------------------------------------------------------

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

    def _compute_velocity_vector(self):
        H, W = self.board_size
        grid_extent = float(max(H, W))
        history = self.env.com_history
        if history is None:
            return np.array([0.0, 0.0], dtype=np.float32)
        com_hist = history[0]
        delta = (com_hist[-1] - com_hist[0]).detach().cpu().numpy()
        sizes = np.array([H, W], dtype=np.float32)
        delta = np.where(delta > sizes / 2, delta - sizes, delta)
        delta = np.where(delta < -sizes / 2, delta + sizes, delta)
        return (delta / grid_extent).astype(np.float32)

    def _step_environment(self, action):
        """Take one env step, apply wall collision, check goal."""
        self.obs, reward, done, info = self.env.step(action)
        self.step_count += 1
        self._last_action = action

        # Pin the env timestep so the agent always sees step 50
        self.env.current_step = 50

        # Apply wall collision
        collision_mass = self._apply_wall_collision()

        # Update obs to reflect post-collision state and pinned timestep
        self.obs["state"] = self.env._get_obs(self.env.state)
        self.obs["context"] = self.env._get_context()
        self.frame_buffer.update(self.obs["state"])

        # Compute distance to target
        com = self.env._compute_center_of_mass(self.env.state)
        com_y, com_x = com[0, 0].item(), com[0, 1].item()
        ty, tx = self.target_pos[0].item(), self.target_pos[1].item()
        distance = np.sqrt((com_y - ty) ** 2 + (com_x - tx) ** 2)

        # Check goal
        if distance < self.proximity_threshold and not self.goal_reached:
            self.goal_reached = True
            self.paused = True
            if hasattr(self, "btn_pause"):
                self.btn_pause.label.set_text("Play")

        # Terminate if the soliton has lost most of its mass (disintegrated).
        # The threshold is a fraction of the initial soliton mass rather than
        # ~0, so a hollowed-out soliton still counts as dead even while the
        # agent keeps pumping in small amounts of mass (which would otherwise
        # let it hack a near-zero criterion indefinitely).
        target_mass = (
            self.env.target_mass[0].item()
            if self.env.target_mass is not None else 0.0
        )
        mass_floor = self.mass_death_fraction * target_mass
        if self.env.state.sum().item() < mass_floor and not self.soliton_dead:
            self.soliton_dead = True
            self.paused = True
            if hasattr(self, "btn_pause"):
                self.btn_pause.label.set_text("Play")

        # Store history
        self.history["reward"].append(float(reward.cpu().numpy()[0]))
        vel_r = info["reward"].get("velocity", torch.zeros_like(reward))
        self.history["velocity"].append(float(vel_r.cpu().numpy()[0]))
        mass_p = info["reward"].get("mass_penalty", torch.zeros_like(reward))
        self.history["mass_penalty"].append(float(mass_p.cpu().numpy()[0]))
        ac = info["reward"].get("action_cost", torch.zeros_like(reward))
        self.history["action_cost"].append(float(ac.cpu().numpy()[0]))
        self.history["collision"].append(collision_mass)
        self.history["distance"].append(distance)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _build_maze_background(self):
        """Cache the static maze background (walls + target). Call on reset."""
        H, W = self.board_size
        self._maze_bg = np.zeros((H, W, 3), dtype=np.float32)

        # Walls in warm stone
        maze_np = self.maze_wall_mask.cpu().numpy().astype(np.float32)
        self._maze_bg += maze_np[..., None] * viz_style.WALL_COLOR[None, None, :]

        # Target blob in target accent (light blue)
        target_blob = self.target_channel.cpu().numpy().astype(np.float32)
        self._maze_bg = np.maximum(
            self._maze_bg,
            target_blob[..., None] * viz_style.TARGET_COLOR[None, None, :] * 0.9,
        )

        # Target position white dot
        tr, tc = self.target_pos[0].item(), self.target_pos[1].item()
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                r, c = tr + dr, tc + dc
                if 0 <= r < H and 0 <= c < W:
                    self._maze_bg[r, c] = [1.0, 1.0, 1.0]

    def _render_maze_view(self):
        """Composite RGB image: cached background + live soliton + arrows."""
        H, W = self.board_size
        image = self._maze_bg.copy()

        # Soliton in grayscale (overlay onto background)
        soliton = self.env.state[0, 0].detach().cpu().numpy().astype(np.float32)
        image = np.maximum(image, soliton[..., None])

        # Direction arrows from CoM (match velocity env defaults)
        com = self.env._compute_center_of_mass(self.env.state)
        com_y, com_x = float(com[0, 0].cpu()), float(com[0, 1].cpu())
        arrow_length = max(H, W) * 0.18
        arrow_thickness = max(1.5, min(H, W) / 110.0)

        # Target direction arrow (light blue)
        if self.env.direction is not None:
            d = self.env.direction[0].cpu().numpy()
            viz_style.draw_arrow_aa(
                image, com_y, com_x, d[0], d[1],
                length=arrow_length, color=viz_style.TARGET_COLOR,
                thickness=arrow_thickness,
            )

        # Current movement arrow (orange)
        if self.env.com_history is not None:
            com_old = self.env.com_history[0, 0, :].cpu().numpy()
            com_new = np.array([com_y, com_x])
            delta = com_new - com_old
            if delta[0] > H / 2: delta[0] -= H
            elif delta[0] < -H / 2: delta[0] += H
            if delta[1] > W / 2: delta[1] -= W
            elif delta[1] < -W / 2: delta[1] += W
            if np.sqrt(delta[0] ** 2 + delta[1] ** 2) > 1e-6:
                viz_style.draw_arrow_aa(
                    image, com_y, com_x, delta[0], delta[1],
                    length=arrow_length, color=viz_style.CURRENT_COLOR,
                    thickness=arrow_thickness,
                )

        # Action marker (scaled X + action-radius circle, matches env palette)
        if self._last_action is not None:
            action = self._last_action[0].item()
            action_type_idx = action // (H * W)
            flat_index = action % (H * W)
            row = flat_index // W
            col = flat_index % W
            action_val = self.env.action_value[action_type_idx].item()
            if abs(action_val) > 1e-6:
                viz_style.draw_action_marker(
                    image, row, col,
                    color=viz_style.action_color(action_val),
                    action_radius=float(self.env.action_radius),
                    board_size=(H, W),
                )

        return np.clip(image, 0, 1)

    # ------------------------------------------------------------------
    # Figure setup
    # ------------------------------------------------------------------

    def _setup_figure(self):
        # Per-action-type labels + legible title colors for the Q-value panels.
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
            "Steering a Lenia soliton through a maze with a trained agent",
            fontsize=16, fontweight="bold",
        )

        gs = self.fig.add_gridspec(
            nrows=3, ncols=2,
            width_ratios=[1.25, 1.0],
            height_ratios=[1.0, 1.0, 0.24],
            left=0.035, right=0.965, top=0.91, bottom=0.18,
            hspace=0.45, wspace=0.14,
        )

        # --- Main maze view (left, large) ---
        self.ax_maze = self.fig.add_subplot(gs[0:2, 0])
        self.ax_maze.set_title("Maze")
        self.im_maze = self.ax_maze.imshow(
            np.zeros((*self.board_size, 3)),
            interpolation="nearest", vmin=0, vmax=1,
        )
        self.ax_maze.set_xticks([])
        self.ax_maze.set_yticks([])
        for spine in self.ax_maze.spines.values():
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.4)

        # --- Right column: direction / Q-maps / reward ---
        right_gs = gs[0:2, 1].subgridspec(
            3, 1, height_ratios=[1.0, 0.85, 1.0], hspace=0.6,
        )

        # Direction vectors plot
        self.ax_vectors = self.fig.add_subplot(right_gs[0])
        self.ax_vectors.set_title("Direction (click to set)")
        self.ax_vectors.set_xlim(-1.3, 1.3)
        self.ax_vectors.set_ylim(-1.3, 1.3)
        self.ax_vectors.set_aspect("equal")
        self.ax_vectors.axhline(0, color="gray", linewidth=0.5)
        self.ax_vectors.axvline(0, color="gray", linewidth=0.5)
        theta = np.linspace(0, 2 * np.pi, 100)
        self.ax_vectors.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.3, linewidth=1)
        self.ax_vectors.set_xticks([])
        self.ax_vectors.set_yticks([])
        self.vec_target = self.ax_vectors.quiver(
            [0], [0], [0], [0], angles="xy", scale_units="xy", scale=1,
            color=viz_style.TARGET_COLOR, width=0.022,
        )
        self.vec_current = self.ax_vectors.quiver(
            [0], [0], [0], [0], angles="xy", scale_units="xy", scale=1,
            color=viz_style.CURRENT_COLOR, width=0.022,
        )
        self.ax_vectors.legend(
            [self.vec_target, self.vec_current],
            ["Target", "Current velocity"],
            loc="upper left", fontsize=7, framealpha=0.7,
        )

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
                np.zeros(self.board_size), interpolation="nearest",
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

        # Reward + distance history
        self.ax_reward = self.fig.add_subplot(right_gs[2])
        self.ax_reward.set_title("Reward & Distance")
        self.ax_reward.set_xlabel("Steps")
        self.line_reward, = self.ax_reward.plot([], [], "b-", linewidth=1, label="Total reward")
        self.line_velocity, = self.ax_reward.plot([], [], "g--", linewidth=1, alpha=0.7, label="Velocity")
        self.line_mass_penalty, = self.ax_reward.plot([], [], "r:", linewidth=1, alpha=0.7, label="Mass penalty")
        self.ax_reward.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        self.ax_reward.legend(fontsize=7, loc="upper left", framealpha=0.7)

        self.ax_distance = self.ax_reward.twinx()
        self.line_distance, = self.ax_distance.plot([], [], "m-", linewidth=1.5, alpha=0.8, label="Distance")
        self.ax_distance.set_ylabel("Distance to target", fontsize=8, color="m")
        self.ax_distance.tick_params(axis="y", labelcolor="m")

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
        ax_slider = self.fig.add_axes([0.30, 0.085, 0.40, 0.022])
        self.slider_action_cost = Slider(
            ax_slider, "Action Cost", 0.0, 10.0,
            valinit=self.env.action_cost[0].item() if self.env.action_cost is not None else 0.0,
            color="#6699cc",
        )
        self.slider_action_cost.on_changed(self._on_action_cost_change)

        button_h, button_w, gap = 0.045, 0.10, 0.012
        total_w = 3 * button_w + 2 * gap
        x0 = 0.5 - total_w / 2
        by = 0.025
        ax_reset = self.fig.add_axes([x0, by, button_w, button_h])
        self.btn_reset = Button(ax_reset, "New Maze", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_reset.on_clicked(self._on_reset)
        ax_pause = self.fig.add_axes([x0 + button_w + gap, by, button_w, button_h])
        self.btn_pause = Button(ax_pause, "Play", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_pause.on_clicked(self._on_pause)
        ax_step = self.fig.add_axes([x0 + 2 * (button_w + gap), by, button_w, button_h])
        self.btn_step = Button(ax_step, "Step", color="#f0f0f0", hovercolor="#dcdcdc")
        self.btn_step.on_clicked(self._on_step)

        # Connect clicks
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        self._update_display()

    def _add_marker_legend(self):
        """Compact legend on the maze explaining the marker / arrow colors."""
        from matplotlib.lines import Line2D

        handles = [
            Line2D([0], [0], marker="x", color=viz_style.ADD_COLOR_HEX, lw=0,
                   markeredgewidth=2, markersize=8, label="Add mass"),
            Line2D([0], [0], marker="x", color=viz_style.REMOVE_COLOR_HEX, lw=0,
                   markeredgewidth=2, markersize=8, label="Remove mass"),
            Line2D([0], [0], color=viz_style.TARGET_COLOR_HEX, lw=2.5, label="Target dir"),
            Line2D([0], [0], color=viz_style.CURRENT_COLOR_HEX, lw=2.5, label="Current dir"),
        ]
        leg = self.ax_maze.legend(
            handles=handles, loc="lower left", fontsize=8, ncol=2,
            framealpha=0.8, facecolor="white", edgecolor="#cccccc",
            handlelength=1.4, columnspacing=1.0, borderpad=0.6,
        )
        leg.set_zorder(20)

    # ------------------------------------------------------------------
    # Display update
    # ------------------------------------------------------------------

    def _update_fast(self):
        """Fast update: only the maze image (used during animation)."""
        self.im_maze.set_data(self._render_maze_view())

    def _update_panels(self):
        """Slow update: side panels, plots, info text. Call less frequently."""
        # Direction vectors
        direction = self.env.direction[0].detach().cpu().numpy() if self.env.direction is not None else np.zeros(2)
        vel_vec = self._compute_velocity_vector()

        self.vec_target.remove()
        self.vec_current.remove()
        self.vec_target = self.ax_vectors.quiver(
            [0], [0], [direction[1]], [direction[0]],
            angles="xy", scale_units="xy", scale=1,
            color=viz_style.TARGET_COLOR, width=0.022,
        )
        self.vec_current = self.ax_vectors.quiver(
            [0], [0], [vel_vec[1]], [vel_vec[0]],
            angles="xy", scale_units="xy", scale=1,
            color=viz_style.CURRENT_COLOR, width=0.022,
        )

        # Per-action-type Q-value heatmaps. All panels share one color scale
        # (combined min/max across action types) so magnitudes are directly
        # comparable; the panel for the action the agent actually chose this
        # step gets a coloured border.
        if self._last_q_values is not None:
            q_all = self._last_q_values[0].detach().cpu().numpy()  # (n_actions, H, W)
            qmin, qmax = float(q_all.min()), float(q_all.max())
            if qmax - qmin < 1e-6:
                qmax = qmin + 1e-6
            H, W = self.board_size
            chosen = (
                self._last_action[0].item() // (H * W)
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

        # Reward plot
        x = list(range(len(self.history["reward"])))
        self.line_reward.set_data(x, list(self.history["reward"]))
        self.line_velocity.set_data(x, list(self.history["velocity"]))
        self.line_mass_penalty.set_data(x, list(self.history["mass_penalty"]))
        if x:
            self.ax_reward.set_xlim(0, max(self.history_length, len(x)))
            self.ax_reward.relim()
            self.ax_reward.autoscale_view(scaley=True)

        # Distance plot
        self.line_distance.set_data(x, list(self.history["distance"]))
        if x:
            self.ax_distance.relim()
            self.ax_distance.autoscale_view(scaley=True)

        # Info text
        last_r = self.history["reward"][-1] if self.history["reward"] else 0.0
        last_d = self.history["distance"][-1] if self.history["distance"] else 0.0
        last_coll = self.history["collision"][-1] if self.history["collision"] else 0.0
        current_mass = self.env.state.sum().item()
        target_mass = self.env.target_mass[0].item() if self.env.target_mass is not None else 0.0

        if self.goal_reached:
            status = "GOAL REACHED!"
        elif self.soliton_dead:
            status = "SOLITON DIED"
        elif self.paused:
            status = "PAUSED"
        else:
            status = "RUNNING"
        direction = self.env.direction[0].detach().cpu().numpy() if self.env.direction is not None else np.zeros(2)
        info = (
            f"Step: {self.step_count} | Board: {self.board_size[0]}x{self.board_size[1]} | Status: {status}\n"
            f"Reward: {last_r:.3f} | Distance: {last_d:.1f} / {self.proximity_threshold:.1f} | "
            f"Wall loss: {last_coll:.2f}\n"
            f"Dir: ({direction[0]:.2f}, {direction[1]:.2f}) | "
            f"Mass: {current_mass:.1f}/{target_mass:.1f} "
            f"(terminate < {self.mass_death_fraction * target_mass:.1f})"
        )
        self.info_text.set_text(info)

        title = f"Maze ({self.board_size[0]}x{self.board_size[1]}) | Step {self.step_count}"
        if self.goal_reached:
            title += " | GOAL REACHED!"
        elif self.soliton_dead:
            title += " | SOLITON DIED"
        self.ax_maze.set_title(title)

    def _update_display(self):
        """Full display update (used for clicks, resets, single steps)."""
        self._update_fast()
        self._update_panels()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_click(self, event):
        if event.inaxes == self.ax_maze:
            # Click on maze: set direction from CoM to click point
            if event.xdata is not None and event.ydata is not None:
                com = self.env._compute_center_of_mass(self.env.state)
                com_y, com_x = com[0, 0].item(), com[0, 1].item()
                dy = event.ydata - com_y
                dx = event.xdata - com_x
                norm = np.sqrt(dy ** 2 + dx ** 2)
                if norm > 1e-6:
                    new_dir = torch.tensor(
                        [[dy / norm, dx / norm]],
                        device=self.device, dtype=self.dtype,
                    )
                    self.env.direction = new_dir
                    self.obs["context"] = self.env._get_context()
                    self._update_display()

        elif event.inaxes == self.ax_vectors:
            # Click on direction plot
            if event.xdata is not None and event.ydata is not None:
                x, y = event.xdata, event.ydata
                norm = np.sqrt(x ** 2 + y ** 2)
                if norm > 1e-6:
                    new_dir = torch.tensor(
                        [[y / norm, x / norm]],
                        device=self.device, dtype=self.dtype,
                    )
                    self.env.direction = new_dir
                    self.obs["context"] = self.env._get_context()
                    self._update_display()

    def _on_reset(self, event):
        self._reset_maze()
        self._update_display()

    def _on_pause(self, event):
        self.paused = not self.paused
        self.btn_pause.label.set_text("Pause" if not self.paused else "Play")

    def _on_step(self, event):
        if not self.goal_reached and not self.soliton_dead:
            action = self._get_agent_action()
            self._step_environment(action)
            self._update_display()

    def _on_action_cost_change(self, val):
        self.env.action_cost.fill_(val)
        self.obs["context"] = self.env._get_context()

    def _animation_init(self):
        """Init function for FuncAnimation blitting."""
        return [self.im_maze]

    def _animation_step(self, frame):
        if not self.paused and not self.goal_reached and not self.soliton_dead:
            action = self._get_agent_action()
            self._step_environment(action)
            self._update_fast()
            # Update side panels every 10 frames to save time
            if self.step_count % 10 == 0:
                self._update_panels()
                self.fig.canvas.draw_idle()
        return [self.im_maze]

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self, interval=16):
        from matplotlib.animation import FuncAnimation

        self.anim = FuncAnimation(
            self.fig, self._animation_step,
            init_func=self._animation_init,
            interval=interval, blit=True, cache_frame_data=False,
        )
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive maze navigation with trained DQN velocity agent"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pth file)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config.yaml (inferred from checkpoint path if omitted)",
    )
    parser.add_argument(
        "--board-size", type=int, nargs=2, default=[500, 500],
        help="Board size H W (default: 500 500)",
    )
    parser.add_argument(
        "--corridor-width", type=int, default=50,
        help="Maze corridor width in pixels (default: 40)",
    )
    parser.add_argument(
        "--wall-width", type=int, default=10,
        help="Maze wall thickness in pixels (default: 10)",
    )
    parser.add_argument(
        "--proximity-threshold", type=float, default=12.0,
        help="Distance threshold for goal detection (default: 12.0)",
    )
    parser.add_argument(
        "--mass-death-fraction", type=float, default=0.3,
        help="Terminate when soliton mass drops below this fraction of its "
             "initial mass (default: 0.3)",
    )
    parser.add_argument(
        "--rule-idx", type=int, default=None,
        help="Fixed soliton rule index (default: random each reset)",
    )
    parser.add_argument(
        "--interval", type=int, default=16,
        help="Animation interval in milliseconds (default: 16, ~60fps)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Interactive Maze Navigation Demo")
    print("=" * 60)
    print()
    print("Controls:")
    print("  - Click on maze: set direction from soliton toward click")
    print("  - Click on direction plot: set direction from unit circle")
    print("  - Play/Pause: toggle automatic stepping")
    print("  - Step: take a single step (when paused)")
    print("  - New Maze: generate a fresh maze and soliton")
    print("  - Action Cost slider: adjust action cost penalty")
    print()
    print(f"Board size: {args.board_size[0]}x{args.board_size[1]}")
    print(f"Corridor: {args.corridor_width}px, Wall: {args.wall_width}px")
    print("Goal: guide the green soliton to the blue target!")
    print("=" * 60)
    print()

    demo = InteractiveMazeAgentDemo(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        board_size=args.board_size,
        corridor_width=args.corridor_width,
        wall_width=args.wall_width,
        proximity_threshold=args.proximity_threshold,
        mass_death_fraction=args.mass_death_fraction,
        rule_idx=args.rule_idx,
    )
    demo.run(interval=args.interval)


if __name__ == "__main__":
    main()
