import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Literal

# Compilation modes for torch.compile
CompileMode = Literal["default", "reduce-overhead", "max-autotune", None]


@dataclass
class BatchedLeniaParams:
    dt: torch.Tensor  # (B,)
    R: torch.Tensor   # (B,)
    m: torch.Tensor   # (B,)
    s: torch.Tensor   # (B,)
    # Per-batch beta rings: list of length B, each a 1D tensor of variable length
    betas: list[torch.Tensor]

    def to(self, device):
        self.dt = self.dt.to(device)
        self.R = self.R.to(device)
        self.m = self.m.to(device)
        self.s = self.s.to(device)
        self.betas = [b.to(device) for b in self.betas]
        return self

    def to_feature_vector(self, beta_pad_len: int = 4):
        """
        Returns:
            features: (B, 4 + beta_pad_len + 1) tensor 
                      [dt, R, m, s, betas..., context_n_beta]
        """
        # Pad betas to beta_pad_len (default 4) and produce context_n_beta with the actual beta length for each sample
        padded_betas = []
        beta_lens = []
        for beta in self.betas:
            n = beta.shape[0]
            beta_lens.append(n)
            if n < beta_pad_len:
                # Pad with zeros to the right
                pad = torch.zeros(beta_pad_len - n, dtype=beta.dtype, device=beta.device)
                beta_padded = torch.cat([beta, pad], dim=0)
            else:
                beta_padded = beta[:beta_pad_len]
            padded_betas.append(beta_padded)
        betas_tensor = torch.stack(padded_betas, dim=0)  # (B, beta_pad_len)
        context_n_beta = torch.tensor(beta_lens, dtype=torch.float32, device=betas_tensor.device).unsqueeze(1)  # (B,1)

        dt = self.dt.unsqueeze(1)    # (B,1)
        R = self.R.unsqueeze(1)      # (B,1)
        m = self.m.unsqueeze(1)      # (B,1)
        s = self.s.unsqueeze(1)      # (B,1)

        # Concatenate [dt, R, m, s, betas_pad, n_beta] along last dim
        return torch.cat([dt, R, m, s, betas_tensor, context_n_beta], dim=1)


def _quad_kernel_core(r: torch.Tensor) -> torch.Tensor:
    """Quadratic kernel core function (quad4 in Bert Chan's implementation)."""
    return torch.pow(4 * r * (1 - r), 4)


def _compute_chan_kernel(
    k_size: int,
    betas,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute a Chan-style Lenia kernel on a square grid of size (k_size, k_size).

    This is a minimal adaptation of the notebook implementation:
    - Supports multiple beta rings
    - Works directly on the provided device
    """
    xyrange = torch.linspace(-1, 1, k_size, device=device)
    x, y = torch.meshgrid(xyrange, xyrange, indexing="xy")

    r = torch.sqrt(x ** 2 + y ** 2)
    r = torch.where(r > 1, torch.tensor(0.0, device=device), r)

    b = len(betas)
    if b > 1:
        Br = b * r
        beta_idx = torch.minimum(
            torch.floor(Br).long(),
            torch.tensor(b - 1, device=device),
        )
        betas_tensor = torch.as_tensor(betas, dtype=torch.float32, device=device)
        beta_weights = betas_tensor[beta_idx]

        r = Br % 1
        K = beta_weights * _quad_kernel_core(r)
    else:
        K = betas[0] * _quad_kernel_core(r)

    K_sum = K.sum()
    if K_sum < 1e-6:
        K_sum = torch.tensor(1.0, device=device)  # Avoid division by zero
    K = K / K_sum

    return K


class Lenia(nn.Module):

    def __init__(
        self,
        board_size: tuple[int, int],
        params: BatchedLeniaParams = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cuda"),
        compile_mode: CompileMode = None,
    ):
        super(Lenia, self).__init__()
        if params is None:
            params = BatchedLeniaParams(
                dt=torch.tensor([0.1], device=device),
                R=torch.tensor([17.0], device=device),
                m=torch.tensor([0.15], device=device),
                s=torch.tensor([0.02], device=device),
                betas=[torch.tensor([0.5, 0.75, 1.0], device=device)],
            )
        self.compile_mode = compile_mode
        self._is_compiled = False

        self.board_size = board_size
        self.params = params
        self.dtype = dtype
        self.device = device
        self.kernel = self._create_kernel(params)
        self.state = self.init_state()

    def update_params(self, params: BatchedLeniaParams):
        self.params = params
        self.kernel = self._create_kernel(params)

    def init_state(self, batch_size=1):
        return torch.zeros(
            (batch_size, 1, self.board_size[0], self.board_size[1]),
            device=self.device,
            dtype=self.dtype,
        )

    def init_state_random(self, batch_size=1, pattern_size=None):
        """
        Initialize state with random pattern inscribed in the center of the board.

        Args:
            batch_size (int): Number of states in the batch
            pattern_size (tuple or int or None): Size (height, width) of the random pattern.
                If None, fills the entire board.
                If int, uses square of that size.
                If tuple, interpreted as (h, w)
        Returns:
            torch.Tensor: State tensor of shape (batch_size, 1, H, W)
        """
        H, W = self.board_size

        if pattern_size is None:
            ph, pw = H, W
        elif isinstance(pattern_size, int):
            ph = pw = pattern_size
        else:
            ph, pw = pattern_size

        state = torch.zeros((batch_size, 1, H, W), device=self.device, dtype=self.dtype)
        # Place random patch in the center
        sy = (H - ph) // 2
        sx = (W - pw) // 2
        # Clamp region in case of oversized pattern
        ey = min(sy + ph, H)
        ex = min(sx + pw, W)
        # In case pattern exceeds, adjust start
        sy = max(sy, 0)
        sx = max(sx, 0)
        rh = ey - sy
        rw = ex - sx
        if rh > 0 and rw > 0:
            state[:, :, sy:ey, sx:ex] = torch.rand((batch_size, 1, rh, rw), device=self.device, dtype=self.dtype) * 0.8
        return state


    def step(self, state):
        """
        Args:
            board: Tensor of shape (B, 1, H, W) or (1, H, W) - The current state

        Returns:
            Tensor of shape (B, 1, H, W) - Updated state after one Lenia step
        """
        board_fft = torch.fft.fft2(state)

        kernel_fft = self.kernel[:, None, :, :]  # (B, 1, H, W)
        convolution_result = torch.real(torch.fft.ifft2(kernel_fft * board_fft))
        m = self.params.m.view(-1, 1, 1, 1)
        s = self.params.s.view(-1, 1, 1, 1)
        dt = self.params.dt.view(-1, 1, 1, 1)

        growth_input = (m - convolution_result) ** 2
        growth_variance = 2 * s ** 2
        growth_function = 2 * torch.exp(-growth_input / growth_variance) - 1

        delta = growth_function * dt
        new_board = state + delta

        result = torch.clamp(new_board, 0, 1)
        return result

    def _create_kernel(self, params: BatchedLeniaParams):
        """Implementation of kernel creation using Chan-style duplicated cores.

        Each batch element can have its own variable-length beta vector.
        """
        B = params.dt.shape[0]
        device = self.device

        R_max = int(params.R.max().item())
        # TODO CURRENTLY SMALLER KERNELS ARE INCREASED IN SIZE TO MATCH THE MAX SIZE KERNEL. FIX THIS.
        K = 2 * R_max + 1

        kernel_full = torch.zeros(
            B,
            self.board_size[0],
            self.board_size[1],
            device=device,
            dtype=self.dtype,
        )

        offset = 1 - (self.board_size[0] % 2)
        start_row = (self.board_size[0] - K) // 2 + offset
        start_col = (self.board_size[1] - K) // 2 + offset
        end_row = start_row + K
        end_col = start_col + K

        # Build a separate Chan-style kernel for each batch element
        for b in range(B):
            betas_b = params.betas[b]
            base_kernel = _compute_chan_kernel(K, betas_b, device=device)  # (K, K)
            kernel_full[b, start_row:end_row, start_col:end_col] = base_kernel

        kernel_fft = torch.fft.fft2(torch.fft.ifftshift(kernel_full, dim=(1, 2)))

        return kernel_fft.to(self.device, self.dtype)

    def draw(self, state, return_first=True):
        """
        Draws the state as an RGB image.
        If return_first is True, returns the first element of the batch.
        If return_first is False, returns the entire batch.
        """
        if len(state.shape) == 3:  # no batch dimension
            state = state.unsqueeze(0)
        if state.shape[0] > 1 and return_first:
            return state[0].cpu().numpy().transpose(1, 2, 0)
        elif state.shape[0] > 1 and not return_first:
            return state.cpu().numpy().transpose(0, 2, 3, 1)
        else:
            return state.squeeze(0).cpu().numpy().transpose(1, 2, 0)


if __name__ == "__main__":

    import matplotlib.pyplot as plt
    device = torch.device("cuda")
    params = BatchedLeniaParams(
        dt=torch.tensor([0.1, 0.1, 0.1], device=device),
        R=torch.tensor([18.0, 18.0, 18.0], device=device),
        m=torch.tensor([0.1, 0.105, 0.185], device=device),
        s=torch.tensor([0.027, 0.006, 0.042], device=device),
        betas=[
            torch.tensor([1.0, 0.5, 0.4], device=device),
            torch.tensor([1.0, 0.5, 0.4], device=device),
            torch.tensor([0.5, 1.0], device=device),
        ],
    )
    print(params.to_feature_vector())
    print(params.to_feature_vector().shape)

    lenia = Lenia(board_size=(100, 100), params=params, device=device)
    state = lenia.init_state_random(batch_size=3, pattern_size=(70, 70))
    import imageio
    import numpy as np

    frames = []
    n_steps = 500
    batch_size = state.shape[0]

    for i in range(n_steps):
        state = lenia.step(state)
        print(state.shape)

        # Joint figure with all batch elements
        images = []
        for b in range(batch_size):
            img = lenia.draw(state[b])
            if img.shape[-1] == 1:
                img = img[..., 0]
            images.append(img)
        joint_img = np.concatenate(images, axis=1)

        fig, ax = plt.subplots(figsize=(4 * batch_size, 4))
        ax.imshow(joint_img, cmap='viridis')
        ax.set_title(f"Batch 0-{batch_size-1}, Step {i}")
        ax.axis("off")
        fig.tight_layout()

        # Convert figure to image for the video (backend-agnostic)
        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()
        frames.append(frame)
        plt.close(fig)

    # Save video
    imageio.mimsave('joint_batch_evolution.mp4', frames, fps=50)
    print("Saved video to joint_batch_evolution.mp4")
#     import matplotlib.pyplot as plt
#     import time
#     import imageio
#     import numpy as np

#     # Set up initial state and parameters
#     device = torch.device("cuda")
#     batch_size = 32
#     state = torch.zeros((batch_size, 1, 200, 200), device=device)
#     # Create a random noise square of different size and location for each batch element
#     for b in range(batch_size):
#         # Random size between 20 and 60
#         size = torch.randint(20, 61, (1,)).item()
#         # Random top/left so that the square fits in 200x200
#         top = torch.randint(0, 200 - size + 1, (1,)).item()
#         left = torch.randint(0, 200 - size + 1, (1,)).item()
#         state[b, :, top:top+size, left:left+size] = torch.rand((1, size, size), device=device)

#     params = BatchedLeniaParams(
#         dt=torch.tensor([0.1], device=device),
#         R=torch.tensor([28], device=device),
#         m=torch.tensor([0.165], device=device),
#         s=torch.tensor([0.016], device=device),
#         betas=[torch.tensor([1.0, 0.75, 0.25, 0.75], device=device)],
#     )
#     lenia = Lenia(
#         board_size=(200, 200),
#         params=params,
#         device=device,
#     )

#     # test sps and create video
#     n_steps = 500
#     frames = []
#     start_time = time.time()
    
#     print(f"Simulating {n_steps} steps...")
#     for i in range(n_steps):
#         state = lenia.step(state)
        
#         # Create frame every N steps to reduce video size
#         if i % 5 == 0:  # Save every 10th frame
#             fig = plt.figure(figsize=(12, 12))
#             for j in range(min(batch_size, 64)):
#                 plt.subplot(8, 8, j + 1)
#                 plt.imshow(lenia.draw(state[j]))
#                 plt.axis("off")
#             plt.tight_layout()
            
#             # Convert figure to image
#             fig.canvas.draw()
#             frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
#             frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))
#             frames.append(frame[:, :, :3])  # Remove alpha channel
#             plt.close(fig)
            
#             if (i + 1) % 100 == 0:
#                 print(f"  Step {i + 1}/{n_steps}")
    
#     elapsed_time = time.time() - start_time
#     print(f"Time taken: {elapsed_time} seconds")
#     # SPS = states processed per second (steps * batch_size / elapsed_time)
#     print(f"SPS: {n_steps * batch_size / elapsed_time:.2f}")
    
#     # Save video
#     video_path = "lenia_simulation.mp4"
#     print(f"Saving video to {video_path}...")
#     imageio.mimsave(video_path, frames, fps=30)
#     print(f"Video saved successfully!")
    
