import torch


class DictReplayBufferAutoReset:
    """
    Replay buffer that correctly handles auto-reset environments.

    In auto-reset environments, when an episode terminates, the environment
    automatically resets and returns the NEW episode's initial observation
    as next_obs. This is incorrect for TD learning - we need the FINAL
    observation from the terminated episode.

    This buffer expects the caller to pass the info dict containing:
    - info["final_observation"]: The actual terminal state (before reset)
    - info["_final_observation_mask"]: Boolean mask indicating which envs terminated

    For terminal transitions, we store the final_observation instead of next_obs.
    """

    def __init__(self, buffer_size, obs_shapes, action_shape, device, dtype=torch.float32):
        """
        Args:
            buffer_size: Maximum number of transitions to store
            obs_shapes: Dict of name -> shape (excluding batch dimension)
                        e.g., {"state": (4, 50, 50), "context": (1,)}
            action_shape: Shape of action (excluding batch), e.g., (1,)
            device: torch device to store tensors on
            dtype: torch dtype for tensors
        """
        self.buffer_size = buffer_size
        self.device = device
        self.dtype = dtype
        self.obs_shapes = obs_shapes

        self.ptr = 0
        self.full = False

        # Allocate storage for observations (dict of tensors)
        self.obs = {
            k: torch.zeros((buffer_size, *shape), device=device, dtype=dtype)
            for k, shape in obs_shapes.items()
        }
        self.next_obs = {
            k: torch.zeros((buffer_size, *shape), device=device, dtype=dtype)
            for k, shape in obs_shapes.items()
        }

        self.action = torch.zeros((buffer_size, *action_shape), device=device, dtype=dtype)
        self.reward = torch.zeros((buffer_size,), device=device, dtype=dtype)
        self.done = torch.zeros((buffer_size,), device=device, dtype=dtype)

    def add(self, obs, next_obs, action, reward, done, info=None):
        """
        Add a batch of transitions to the buffer.

        For auto-reset environments, this method checks if info contains
        final_observation and uses it for terminal transitions instead of next_obs.

        Args:
            obs: Dict of observation tensors, each with shape (batch, *obs_shape)
            next_obs: Dict of next observation tensors (may be post-reset for terminals)
            action: Action tensor with shape (batch, *action_shape)
            reward: Reward tensor with shape (batch,)
            done: Done tensor with shape (batch,), True for terminal transitions
            info: Optional info dict that may contain:
                  - "final_observation": Dict of actual terminal observations
                  - "_final_observation_mask": Boolean mask for which envs terminated
        """
        # Determine the correct next_obs for terminal transitions
        corrected_next_obs = {}
        for k in self.obs:
            corrected_next_obs[k] = next_obs[k].clone()

        # If we have final observation info, use it for terminal transitions
        if info is not None and "final_observation" in info and "_final_observation_mask" in info:
            final_obs = info["final_observation"]
            terminal_mask = info["_final_observation_mask"]

            if terminal_mask.any():
                # final_observation can be either:
                # 1. A tensor (B, C, H, W) - the raw observation (used by LeniaEnvMaze)
                # 2. A dict {"state": tensor, "context": tensor} - structured observation
                if isinstance(final_obs, dict):
                    # Structured observation dict
                    for k in self.obs:
                        if k in final_obs:
                            corrected_next_obs[k][terminal_mask] = final_obs[k][terminal_mask]
                else:
                    # Raw tensor observation - assume it's the "state" key
                    if "state" in self.obs:
                        corrected_next_obs["state"][terminal_mask] = final_obs[terminal_mask]
                    # Context for terminal states: since done=1, Q(s')=0 anyway,
                    # so the context value doesn't matter for the TD target.
                    # We keep the post-reset context from next_obs.

        num_samples = next(iter(obs.values())).shape[0]
        prev_ptr = self.ptr
        end_ptr = prev_ptr + num_samples

        if end_ptr <= self.buffer_size:
            # Fast path: no wrap-around
            for k in self.obs:
                self.obs[k][prev_ptr:end_ptr] = obs[k]
                self.next_obs[k][prev_ptr:end_ptr] = corrected_next_obs[k]
            self.action[prev_ptr:end_ptr] = action
            self.reward[prev_ptr:end_ptr] = reward
            self.done[prev_ptr:end_ptr] = done.float()
        else:
            # Wrap-around: split the write into two parts
            first_part = self.buffer_size - prev_ptr
            second_part = num_samples - first_part

            for k in self.obs:
                self.obs[k][prev_ptr:] = obs[k][:first_part]
                self.obs[k][:second_part] = obs[k][first_part:]
                self.next_obs[k][prev_ptr:] = corrected_next_obs[k][:first_part]
                self.next_obs[k][:second_part] = corrected_next_obs[k][first_part:]

            self.action[prev_ptr:] = action[:first_part]
            self.action[:second_part] = action[first_part:]

            self.reward[prev_ptr:] = reward[:first_part]
            self.reward[:second_part] = reward[first_part:]

            self.done[prev_ptr:] = done[:first_part].float()
            self.done[:second_part] = done[first_part:].float()

        self.ptr = end_ptr % self.buffer_size
        if not self.full and end_ptr >= self.buffer_size:
            self.full = True

    def sample(self, batch_size):
        """
        Sample a random batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Dict with keys: "obs", "next_obs", "action", "reward", "done", "info"
        """
        curr_size = self.buffer_size if self.full else self.ptr
        indices = torch.randint(0, curr_size, (batch_size,), device=self.device)

        return {
            "obs": {k: v[indices] for k, v in self.obs.items()},
            "next_obs": {k: v[indices] for k, v in self.next_obs.items()},
            "action": self.action[indices],
            "reward": self.reward[indices],
            "done": self.done[indices],
            "info": None,
        }

    def __len__(self):
        return self.buffer_size if self.full else self.ptr
