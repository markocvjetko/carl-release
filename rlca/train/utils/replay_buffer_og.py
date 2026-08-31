import torch

class ReplayBuffer:

    def __init__(self, buffer_size, obs_shape, action_shape, device, dtype=torch.float32):

        self.buffer_size = buffer_size
        self.ptr = 0
        self.full = False
        
        self.obs_shape = obs_shape # C, H, W
        self.action_shape = action_shape # (1,)
        self.device = device
        self.dtype = dtype
        self.obs = torch.zeros((buffer_size, *obs_shape), device=device, dtype=dtype)
        self.next_obs = torch.zeros((buffer_size, *obs_shape), device=device, dtype=dtype)
        self.action = torch.zeros((buffer_size, *action_shape), device=device, dtype=dtype)
        self.reward = torch.zeros((buffer_size,), device=device, dtype=dtype)
        self.done = torch.zeros((buffer_size,), device=device, dtype=dtype)
        self.ptr = 0
        self.full = False



    def add(self, obs, next_obs, action, reward, done, info=None):
        """
        Add a batch of transitions to the replay buffer.

        Handles wrap‑around when the current pointer + batch size exceeds the
        buffer size, so batch size does not need to evenly divide buffer size.
        """

        num_samples = obs.shape[0]
        prev_ptr = self.ptr
        end_ptr = prev_ptr + num_samples

        if end_ptr <= self.buffer_size:
            # Fast path: no wrap‑around
            self.obs[prev_ptr:end_ptr] = obs
            self.next_obs[prev_ptr:end_ptr] = next_obs
            self.action[prev_ptr:end_ptr] = action
            self.reward[prev_ptr:end_ptr] = reward
            self.done[prev_ptr:end_ptr] = done
            # self.info[prev_ptr:end_ptr] = info
        else:
            # Wrap‑around: split the write into two parts
            first_part = self.buffer_size - prev_ptr
            second_part = num_samples - first_part

            self.obs[prev_ptr:] = obs[:first_part]
            self.obs[:second_part] = obs[first_part:]

            self.next_obs[prev_ptr:] = next_obs[:first_part]
            self.next_obs[:second_part] = next_obs[first_part:]

            self.action[prev_ptr:] = action[:first_part]
            self.action[:second_part] = action[first_part:]

            self.reward[prev_ptr:] = reward[:first_part]
            self.reward[:second_part] = reward[first_part:]

            self.done[prev_ptr:] = done[:first_part]
            self.done[:second_part] = done[first_part:]

        self.ptr = end_ptr % self.buffer_size
        if not self.full and end_ptr >= self.buffer_size:
            self.full = True

    def sample(self, batch_size):
        curr_size = self.buffer_size if self.full else self.ptr
        indices = torch.randint(0, curr_size, (batch_size,))
        return {
            "obs": self.obs[indices],
            "next_obs": self.next_obs[indices],
            "action": self.action[indices],
            "reward": self.reward[indices],
            "done": self.done[indices],
            "info": None
        }

    def __len__(self):
        return self.buffer_size if self.full else self.ptr


class DictReplayBuffer:
    # obs_shapes: dict of name -> shape (excluding batch)
    def __init__(self, buffer_size, obs_shapes, action_shape, device, dtype=torch.float32,
                 extra_fields=None, extract_extra_fn=None):
        self.buffer_size = buffer_size
        self.device = device
        self.dtype = dtype

        self.ptr = 0
        self.full = False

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
        self.done   = torch.zeros((buffer_size,), device=device, dtype=dtype)

        self.extra_fields = extra_fields or {}
        self.extract_extra_fn = extract_extra_fn
        self.extras = {
            name: torch.zeros((buffer_size, *shape), device=device, dtype=dtype)
            for name, shape in self.extra_fields.items()
        }

    def add(self, obs, next_obs, action, reward, done, info=None):
        # obs / next_obs are dicts with same keys as obs_shapes
        num_samples = next(iter(obs.values())).shape[0]
        prev_ptr = self.ptr
        end_ptr = prev_ptr + num_samples

        # Extract extra fields from info
        if self.extract_extra_fn is not None and info is not None:
            extra_data = self.extract_extra_fn(info)
        else:
            extra_data = {}

        if end_ptr <= self.buffer_size:
            # Fast path: no wrap-around
            for k in self.obs:
                self.obs[k][prev_ptr:end_ptr] = obs[k]
                self.next_obs[k][prev_ptr:end_ptr] = next_obs[k]
            self.action[prev_ptr:end_ptr] = action
            self.reward[prev_ptr:end_ptr] = reward
            self.done[prev_ptr:end_ptr] = done
            for name, tensor in self.extras.items():
                tensor[prev_ptr:end_ptr] = extra_data[name].detach().to(self.device)
        else:
            # Wrap-around: split the write into two parts
            first_part = self.buffer_size - prev_ptr
            second_part = num_samples - first_part

            for k in self.obs:
                self.obs[k][prev_ptr:] = obs[k][:first_part]
                self.obs[k][:second_part] = obs[k][first_part:]
                self.next_obs[k][prev_ptr:] = next_obs[k][:first_part]
                self.next_obs[k][:second_part] = next_obs[k][first_part:]

            self.action[prev_ptr:] = action[:first_part]
            self.action[:second_part] = action[first_part:]

            self.reward[prev_ptr:] = reward[:first_part]
            self.reward[:second_part] = reward[first_part:]

            self.done[prev_ptr:] = done[:first_part]
            self.done[:second_part] = done[first_part:]

            for name, tensor in self.extras.items():
                data = extra_data[name].detach().to(self.device)
                tensor[prev_ptr:] = data[:first_part]
                tensor[:second_part] = data[first_part:]

        self.ptr = end_ptr % self.buffer_size
        if not self.full and end_ptr >= self.buffer_size:
            self.full = True

    def sample(self, batch_size):
        curr_size = self.buffer_size if self.full else self.ptr
        indices = torch.randint(0, curr_size, (batch_size,), device=self.device)
        return {
            "obs": {k: v[indices] for k, v in self.obs.items()},
            "next_obs": {k: v[indices] for k, v in self.next_obs.items()},
            "action": self.action[indices],
            "reward": self.reward[indices],
            "done": self.done[indices],
            "info": None,
            "extras": {name: tensor[indices] for name, tensor in self.extras.items()},
        }


