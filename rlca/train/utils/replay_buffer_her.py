from abc import ABC, abstractmethod

import torch

from rlca.train.utils.replay_buffer_og import DictReplayBuffer


class HERStrategy(ABC):
    """Defines how HER relabeling works for a particular environment."""

    @property
    @abstractmethod
    def extra_fields(self):
        """Extra per-transition fields to store, name -> shape (no batch dim)."""
        ...

    @abstractmethod
    def extract_extra(self, info):
        """Extract extra field tensors from the environment's info dict."""
        ...

    @abstractmethod
    def relabel(self, obs_context, next_obs_context, reward, done, extras):
        """
        Relabel a subset of transitions.

        Args:
            obs_context: (N, context_dim) cloned context from obs
            next_obs_context: (N, context_dim) cloned context from next_obs
            reward: (N,) cloned rewards
            done: (N,) done flags (1.0 for terminal transitions)
            extras: dict of extra field tensors for these N transitions

        Returns:
            (new_obs_context, new_next_obs_context, new_reward, valid_mask)
            valid_mask: (N,) bool tensor. False entries are kept as original.
        """
        ...

    def extract_extra_single(self, info, env_idx):
        """Extract per-transition extras for a single env index.

        Required by EpisodeDictReplayBufferHER. Default slices batch tensors
        returned by extract_extra.
        """
        batch = self.extract_extra(info)
        return {k: v[env_idx] for k, v in batch.items()}

    def compute_episode_extras(self, episode):
        """Annotate transitions with episode-level data after episode ends.

        Required by EpisodeDictReplayBufferHER.

        Args:
            episode: list of transition dicts, each with an "extras" sub-dict.

        Returns:
            list of dicts (one per timestep) with the final extra fields
            to store in the flat buffer.
        """
        # Default: just return per-transition extras unchanged
        return [tr["extras"] for tr in episode]


class DictReplayBufferHER(DictReplayBuffer):
    """Dict replay buffer with Hindsight Experience Replay.

    Delegates all environment-specific relabeling logic to a HERStrategy.
    """

    def __init__(
        self,
        buffer_size,
        obs_shapes,
        action_shape,
        device,
        dtype=torch.float32,
        her_ratio=0.8,
        her_strategy=None,
    ):
        super().__init__(
            buffer_size, obs_shapes, action_shape, device, dtype,
            extra_fields=her_strategy.extra_fields if her_strategy else {},
            extract_extra_fn=her_strategy.extract_extra if her_strategy else None,
        )
        self.her_ratio = her_ratio
        self.her_strategy = her_strategy

    def sample(self, batch_size):
        data = super().sample(batch_size)

        if self.her_ratio <= 0.0 or self.her_strategy is None:
            return data

        # Clone mutable fields
        data["obs"] = {k: v.clone() for k, v in data["obs"].items()}
        data["next_obs"] = {k: v.clone() for k, v in data["next_obs"].items()}
        data["reward"] = data["reward"].clone()

        her_mask = torch.rand(batch_size, device=self.device) < self.her_ratio
        if not her_mask.any():
            return data

        new_ctx, new_next_ctx, new_reward, valid = self.her_strategy.relabel(
            obs_context=data["obs"]["context"][her_mask],
            next_obs_context=data["next_obs"]["context"][her_mask],
            reward=data["reward"][her_mask],
            done=data["done"][her_mask],
            extras={k: v[her_mask] for k, v in data["extras"].items()},
        )

        # Apply only valid relabelings
        her_indices = her_mask.nonzero(as_tuple=True)[0]
        valid_indices = her_indices[valid]

        if valid_indices.numel() > 0:
            data["obs"]["context"][valid_indices] = new_ctx[valid]
            data["next_obs"]["context"][valid_indices] = new_next_ctx[valid]
            data["reward"][valid_indices] = new_reward[valid]

        return data


class EpisodeDictReplayBufferHER(DictReplayBuffer):
    """Episode-based HER replay buffer.

    Buffers transitions per-env in episode collectors. When an episode ends,
    the strategy annotates all transitions with episode-level metadata
    (e.g., final_grid_sum) before flushing to the flat buffer.

    During sampling, the strategy relabels a fraction of transitions using
    the episode-level data.
    """

    def __init__(
        self,
        buffer_size,
        obs_shapes,
        action_shape,
        num_envs,
        device,
        dtype=torch.float32,
        her_ratio=0.8,
        her_strategy=None,
    ):
        extra_fields = her_strategy.extra_fields if her_strategy else {}
        # Don't pass extract_extra_fn; we handle extraction ourselves
        super().__init__(
            buffer_size, obs_shapes, action_shape, device, dtype,
            extra_fields=extra_fields,
        )
        self.her_ratio = her_ratio
        self.her_strategy = her_strategy
        self.num_envs = num_envs
        self._collectors = [[] for _ in range(num_envs)]

    def add(self, obs, next_obs, action, reward, done, info=None):
        """Buffer transitions per-env. Flush complete episodes to flat storage."""
        batch_size = next(iter(obs.values())).shape[0]

        for i in range(batch_size):
            transition = {
                "obs": {k: v[i].detach() for k, v in obs.items()},
                "next_obs": {k: v[i].detach() for k, v in next_obs.items()},
                "action": action[i].detach(),
                "reward": reward[i].detach(),
                "done": done[i].detach().float(),
            }
            if self.her_strategy is not None and info is not None:
                transition["extras"] = self.her_strategy.extract_extra_single(info, i)
            else:
                transition["extras"] = {}

            self._collectors[i].append(transition)

            if done[i]:
                self._flush_episode(i)

    def _flush_episode(self, env_idx):
        episode = self._collectors[env_idx]
        if not episode:
            return

        # Let strategy add episode-level annotations (e.g. final_grid_sum)
        if self.her_strategy is not None:
            ep_extras = self.her_strategy.compute_episode_extras(episode)
        else:
            ep_extras = [tr["extras"] for tr in episode]

        for t, tr in enumerate(episode):
            idx = self.ptr
            for k in self.obs:
                self.obs[k][idx] = tr["obs"][k].to(self.device)
                self.next_obs[k][idx] = tr["next_obs"][k].to(self.device)
            self.action[idx] = tr["action"].to(self.device)
            self.reward[idx] = tr["reward"].to(self.device)
            self.done[idx] = tr["done"].to(self.device)
            for name in self.extras:
                self.extras[name][idx] = ep_extras[t][name].to(self.device)

            self.ptr = (self.ptr + 1) % self.buffer_size
            if not self.full and self.ptr == 0:
                self.full = True

        self._collectors[env_idx] = []

    def sample(self, batch_size):
        data = DictReplayBuffer.sample(self, batch_size)

        if self.her_ratio <= 0.0 or self.her_strategy is None:
            return data

        # Clone mutable fields
        data["obs"] = {k: v.clone() for k, v in data["obs"].items()}
        data["next_obs"] = {k: v.clone() for k, v in data["next_obs"].items()}
        data["reward"] = data["reward"].clone()

        her_mask = torch.rand(batch_size, device=self.device) < self.her_ratio
        if not her_mask.any():
            return data

        new_ctx, new_next_ctx, new_reward, valid = self.her_strategy.relabel(
            obs_context=data["obs"]["context"][her_mask],
            next_obs_context=data["next_obs"]["context"][her_mask],
            reward=data["reward"][her_mask],
            done=data["done"][her_mask],
            extras={k: v[her_mask] for k, v in data["extras"].items()},
        )

        her_indices = her_mask.nonzero(as_tuple=True)[0]
        valid_indices = her_indices[valid]

        if valid_indices.numel() > 0:
            data["obs"]["context"][valid_indices] = new_ctx[valid]
            data["next_obs"]["context"][valid_indices] = new_next_ctx[valid]
            data["reward"][valid_indices] = new_reward[valid]

        return data


# ---------------------------------------------------------------------------
# Concrete strategies
# ---------------------------------------------------------------------------

class VelocityHERStrategy(HERStrategy):
    """HER strategy for velocity/direction environments.

    Context layout: [time, direction_y, direction_x, action_cost, ...]
    Relabeling: replace direction with normalized achieved displacement;
    reward becomes 1.0 + mass_penalty - action_cost (cos_sim=1).
    """

    DIR_Y_IDX = 1
    DIR_X_IDX = 2

    @property
    def extra_fields(self):
        return {"displacement": (2,), "mass_penalty": (), "action_cost": ()}

    def extract_extra(self, info):
        return {
            "displacement": info["delta"].detach(),
            "mass_penalty": info["reward"]["mass_penalty"].detach(),
            "action_cost": info["reward"]["action_cost"].detach(),
        }

    def relabel(self, obs_context, next_obs_context, reward, done, extras):
        disp = extras["displacement"]       # (N, 2)
        disp_norm = disp.norm(dim=1)        # (N,)
        valid = disp_norm > 1e-6

        new_ctx = obs_context.clone()
        new_next_ctx = next_obs_context.clone()
        new_reward = reward.clone()

        if valid.any():
            new_dir = disp[valid] / disp_norm[valid].unsqueeze(1)
            new_ctx[valid, self.DIR_Y_IDX] = new_dir[:, 0]
            new_ctx[valid, self.DIR_X_IDX] = new_dir[:, 1]
            new_next_ctx[valid, self.DIR_Y_IDX] = new_dir[:, 0]
            new_next_ctx[valid, self.DIR_X_IDX] = new_dir[:, 1]
            mp = extras["mass_penalty"][valid]
            ac = extras["action_cost"][valid]
            new_reward[valid] = 1.0 + mp - ac

        return new_ctx, new_next_ctx, new_reward, valid


class MassGoalHERStrategy(HERStrategy):
    """Per-transition HER strategy for the goal-reaching mass environment.

    Uses 'achieved' strategy: relabels target with the grid_sum at the current
    step. Since the achieved mass *is* the new target, goal is reached by
    construction → reward = 1.0 - action_cost at every relabeled transition.

    Context layout: [time, reward_target_normalized, action_cost, ...]
    """

    REWARD_TARGET_IDX = 1

    def __init__(self, grid_size, rt_min, rt_max):
        self.grid_size = grid_size
        self.rt_min = rt_min
        self.rt_max = rt_max

    @property
    def extra_fields(self):
        return {"grid_sum": (), "action_cost": ()}

    def extract_extra(self, info):
        return {
            "grid_sum": info["grid_sum"].detach(),
            "action_cost": info["reward"]["action_cost"].detach(),
        }

    def relabel(self, obs_context, next_obs_context, reward, done, extras):
        grid_sum = extras["grid_sum"]      # (N,)
        ac = extras["action_cost"]         # (N,)

        # Normalize achieved mass as the new target
        rt_den = self.rt_max - self.rt_min
        if rt_den == 0:
            achieved_normalized = torch.zeros_like(grid_sum)
        else:
            achieved_normalized = (grid_sum - self.rt_min) / rt_den

        new_ctx = obs_context.clone()
        new_next_ctx = next_obs_context.clone()

        new_ctx[:, self.REWARD_TARGET_IDX] = achieved_normalized
        new_next_ctx[:, self.REWARD_TARGET_IDX] = achieved_normalized

        # Goal is reached by construction (target = achieved) → reward = 1.0 - ac
        new_reward = 1.0 - ac

        valid = torch.ones(obs_context.shape[0], dtype=torch.bool, device=obs_context.device)
        return new_ctx, new_next_ctx, new_reward, valid


class MassTargetHERStrategy(HERStrategy):
    """Episode-based HER strategy for the mass-target environment.

    Context layout: [time, reward_target_normalized, action_cost, ...]
    Uses 'final' strategy: relabels reward_target with the grid_sum achieved
    at the end of the episode, and recomputes reward at every step as
    1.0 - sqrt(|grid_sum_t - final_grid_sum| / grid_size).
    """

    REWARD_TARGET_IDX = 1

    def __init__(self, grid_size, rt_min, rt_max):
        self.grid_size = grid_size
        self.rt_min = rt_min
        self.rt_max = rt_max

    @property
    def extra_fields(self):
        return {"grid_sum": (), "final_grid_sum": (), "action_cost": ()}

    def extract_extra(self, info):
        return {
            "grid_sum": info["grid_sum"].detach(),
            "action_cost": info["reward"]["action_cost"].detach(),
        }

    def extract_extra_single(self, info, env_idx):
        return {
            "grid_sum": info["grid_sum"][env_idx].detach(),
            "action_cost": info["reward"]["action_cost"][env_idx].detach(),
        }

    def compute_episode_extras(self, episode):
        """Annotate each transition with the episode's final grid_sum."""
        final_grid_sum = episode[-1]["extras"]["grid_sum"]
        annotated = []
        for tr in episode:
            annotated.append({
                "grid_sum": tr["extras"]["grid_sum"],
                "final_grid_sum": final_grid_sum,
                "action_cost": tr["extras"]["action_cost"],
            })
        return annotated

    def relabel(self, obs_context, next_obs_context, reward, done, extras):
        grid_sum = extras["grid_sum"]              # (N,)
        final_grid_sum = extras["final_grid_sum"]  # (N,)
        ac = extras["action_cost"]                 # (N,)

        # Normalize the relabeled target
        rt_den = self.rt_max - self.rt_min
        if rt_den == 0:
            achieved_normalized = torch.zeros_like(final_grid_sum)
        else:
            achieved_normalized = (final_grid_sum - self.rt_min) / rt_den

        new_ctx = obs_context.clone()
        new_next_ctx = next_obs_context.clone()

        new_ctx[:, self.REWARD_TARGET_IDX] = achieved_normalized
        new_next_ctx[:, self.REWARD_TARGET_IDX] = achieved_normalized

        # Respect sparse reward: only terminal transitions get non-zero reward,
        # matching the original HER approach where binary reward structure is
        # preserved after relabeling.
        new_reward = torch.where(
            done.bool(),
            1.0 - torch.sqrt(torch.abs(grid_sum - final_grid_sum) / self.grid_size) - ac,
            torch.zeros_like(grid_sum),
        )

        valid = torch.ones(obs_context.shape[0], dtype=torch.bool, device=obs_context.device)
        return new_ctx, new_next_ctx, new_reward, valid
