import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Literal

from rlca.automata.automaton import Automaton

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
    return torch.pow(4 * r * (1 - r), 4)


def _compute_kernel(
    k_size: int,
    betas,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute a Lenia kernel on a square grid of size (k_size, k_size).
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


class Lenia(Automaton, nn.Module):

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
        """Random pattern inscribed in the center of the board. pattern_size:
        None fills the whole board, an int gives a square, a tuple is (h, w)."""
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
        """One Lenia update step: convolve, apply the growth function, clamp to [0, 1]."""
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
        """
        Each batch element can have its own variable-length beta vector.
        """
        B = params.dt.shape[0]
        device = self.device

        R_max = int(params.R.max().item())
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
            base_kernel = _compute_kernel(K, betas_b, device=device)  # (K, K)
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