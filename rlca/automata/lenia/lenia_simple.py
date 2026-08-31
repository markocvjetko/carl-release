import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class BatchedLeniaSimpleParams:
    dt: torch.Tensor  # (B,)
    R: torch.Tensor   # (B,)
    a: torch.Tensor   # (B,)
    w: torch.Tensor   # (B,)
    m: torch.Tensor   # (B,)
    s: torch.Tensor   # (B,)

    def to(self, device):
        self.dt = self.dt.to(device)
        self.R = self.R.to(device)
        self.a = self.a.to(device)
        self.w = self.w.to(device)
        self.m = self.m.to(device)
        self.s = self.s.to(device)
        return self

class LeniaSimple(nn.Module):

    def __init__(
        self, 
        board_size: tuple[int, int],
        params: BatchedLeniaSimpleParams = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device('cuda')
        ):
        super(LeniaSimple, self).__init__()
        if params is None:
            params = BatchedLeniaSimpleParams(
                dt=torch.tensor([0.1], device=device),
                R=torch.tensor([17.1], device=device),
                a=torch.tensor([0.5], device=device),
                w=torch.tensor([0.15], device=device),
                m=torch.tensor([0.15], device=device),
                s=torch.tensor([0.02], device=device),
            )


        self.board_size = board_size
        self.params = params
        self.dtype = dtype
        self.device = device  
        self.kernel = self._create_kernel(params)
        self.state = self.init_state()

    def init_state(self, batch_size=1):
        return torch.zeros((batch_size, 1, self.board_size[0], self.board_size[1]), device=self.device, dtype=self.dtype)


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

    def _create_kernel(self, params: BatchedLeniaSimpleParams):
        """Implementation of kernel creation - separated for compilation"""
        B = params.a.shape[0]
        device = params.a.device if isinstance(params.a, torch.Tensor) else 'cpu'
        
        R_max = int(params.R.max().item())
        K = 2 * R_max + 1
        
        lin = torch.linspace(-1, 1, K, device=device)
        Y, X = torch.meshgrid(lin, lin, indexing='ij')  # (K, K)
        grid = torch.sqrt(X**2 + Y**2)  # (K, K)
        grid = grid.unsqueeze(0)  # (1, K, K)

        a = params.a.view(B, 1, 1)
        w = params.w.view(B, 1, 1)

        kernel = torch.exp(-((grid - a)**2) / (2 * w**2))
        mask = (grid <= 1.0).float()
        kernel = kernel * mask
        kernel = kernel / kernel.sum(dim=(1, 2), keepdim=True)
        
        kernel_full = torch.zeros(B, self.board_size[0], self.board_size[1], device=device)
        
        offset = 1 - (self.board_size[0] % 2)
        start_row = (self.board_size[0] - K) // 2 + offset
        start_col = (self.board_size[1] - K) // 2 + offset
        end_row = start_row + K
        end_col = start_col + K
        
        kernel_full[:, start_row:end_row, start_col:end_col] = kernel
        
        kernel_fft = torch.fft.fft2(torch.fft.ifftshift(kernel_full, dim=(1, 2)))
        
        return kernel_fft.to(self.device, self.dtype)

    def draw(self, state, return_first=True):
        """
        Draws the state as an RGB image.
        If return_first is True, returns the first element of the batch.
        If return_first is False, returns the entire batch as a numpy array.    
        """
        if len(state.shape) == 3: #no batch dimension
            state = state.unsqueeze(0)
        if state.shape[0] > 1 and return_first:
            return state[0].cpu().numpy().transpose(1, 2, 0)
        elif state.shape[0] > 1 and not return_first:
            return state.cpu().numpy().transpose(0, 2, 3, 1)
        else:
            return state.squeeze(0).cpu().numpy().transpose(1, 2, 0)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import time
    # Set up initial state and parameters
    device = torch.device('cuda')
    batch_size = 64
    state = torch.rand(batch_size, 1, 100, 100, device=device)
    # params = BatchedLeniaParams(
    #     dt=torch.tensor([0.1, 0.05], device=device),
    #     R=torch.tensor([17, 28], device=device),
    #     a=torch.tensor([0.5, 0.3], device=device),
    #     w=torch.tensor([0.15, 0.2], device=device),
    #     m=torch.tensor([0.15, 0.135], device=device),
    #     s=torch.tensor([0.02, 0.015], device=device),
    # )
    params = BatchedLeniaSimpleParams(
        dt=torch.tensor([0.1], device=device),
        R=torch.tensor([17], device=device),
        a=torch.tensor([0.5], device=device),
        w=torch.tensor([0.15], device=device),
        m=torch.tensor([0.15], device=device),
        s=torch.tensor([0.02], device=device),
    )
    lenia = LeniaSimple(board_size=(100, 100), params=params, device=device)

    #test sps
    n_steps = 1000
    start_time = time.time()
    for i in range(n_steps):
        state = lenia.step(state)
    elapsed_time = time.time() - start_time
    print(f"Time taken: {elapsed_time} seconds")
    # SPS = states processed per second (steps * batch_size / elapsed_time)
    print("SPS", n_steps * batch_size / elapsed_time)
    #plot final state of every batch in a joint plot
    for i in range(min(batch_size, 64)):
        plt.subplot(8, 8, i+1)
        plt.imshow(lenia.draw(state[i]))
        plt.axis('off')
    plt.show()

