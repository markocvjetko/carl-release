"""
Sample Lenia parameters paired with their pre-computed soliton initial states.

Each entry in the dataset is a .npz file containing:
    - 'state': 2D numpy array (H, W) — the initial soliton state
    - 'mu', 'sigma': scalar floats
    - 'beta': 1D array of beta coefficients
    - 'k_size': int (kernel diameter; R = k_size // 2)
    - (optional) 'func_k': str, defaults to 'quad4'
"""

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from rlca.automata import BatchedLeniaParams


class SolitonParamSampler:
    """Sample paired (Lenia params, initial state) from a directory of .npz files.

    Optionally splits the directory into a training pool and a held-out pool
    via ``holdout_names``. When ``mode="train"`` (default), held-out entries
    are excluded from sampling; when ``mode="holdout"``, only held-out entries
    are sampled. The same ``holdout_names`` list can therefore drive both the
    train sampler and its complementary eval sampler.
    """

    def __init__(
        self,
        data_dir: str,
        R_override: float = None,
        holdout_names: List[str] = None,
        mode: str = "train",
    ):
        if mode not in ("train", "holdout"):
            raise ValueError(f"mode must be 'train' or 'holdout', got {mode!r}")
        self.data_dir = Path(data_dir)
        self.R_override = R_override
        self.holdout_names = set(holdout_names) if holdout_names else set()
        self.mode = mode
        self.entries = self._load_entries()

    def _load_entries(self) -> List[dict]:
        npz_files = sorted(self.data_dir.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(
                f"No .npz files found in {self.data_dir}"
            )
        all_entries = []
        for path in npz_files:
            data = np.load(path, allow_pickle=True)
            entry = {
                "name": path.stem,
                "state": data["state"],           # (H, W)
                "mu": float(data["mu"]),
                "sigma": float(data["sigma"]),
                "beta": data["beta"].tolist(),     # list of floats
                "k_size": int(data["k_size"]),
            }
            all_entries.append(entry)

        if self.holdout_names:
            missing = self.holdout_names - {e["name"] for e in all_entries}
            if missing:
                raise ValueError(
                    f"holdout_names not found in {self.data_dir}: {sorted(missing)}"
                )
            if self.mode == "train":
                entries = [e for e in all_entries if e["name"] not in self.holdout_names]
            else:  # holdout
                entries = [e for e in all_entries if e["name"] in self.holdout_names]
            print(
                f"Loaded {len(all_entries)} soliton entries from {self.data_dir}; "
                f"{len(entries)} kept after applying mode='{self.mode}' "
                f"(holdout size={len(self.holdout_names)})"
            )
        else:
            entries = all_entries
            print(f"Loaded {len(entries)} soliton entries from {self.data_dir}")

        if not entries:
            raise ValueError(
                f"SolitonParamSampler ended up with 0 entries (mode={self.mode}, "
                f"holdout_names={sorted(self.holdout_names)})"
            )
        return entries

    def sample(
        self,
        n: int,
        dt: float = 0.1,
        device: torch.device = torch.device("cuda"),
        replace: bool = True,
    ) -> Tuple[BatchedLeniaParams, torch.Tensor]:
        """
        Sample N paired (params, initial_state) entries.

        Args:
            n: Number of entries to sample.
            dt: Lenia time step.
            device: Torch device.
            replace: Whether to sample with replacement.

        Returns:
            params: BatchedLeniaParams for the sampled entries.
            states: Tensor of shape (N, 1, H, W) with the initial states.
        """
        if not replace and n > len(self.entries):
            raise ValueError(
                f"Cannot sample {n} without replacement from {len(self.entries)} entries"
            )

        if replace:
            sampled = random.choices(self.entries, k=n)
        else:
            sampled = random.sample(self.entries, k=n)

        # Build BatchedLeniaParams
        dt_list = [dt] * n
        if self.R_override is not None:
            R_list = [self.R_override] * n
        else:
            R_list = [e["k_size"] // 2 for e in sampled]
        m_list = [e["mu"] for e in sampled]
        s_list = [e["sigma"] for e in sampled]

        params = BatchedLeniaParams(
            dt=torch.tensor(dt_list, dtype=torch.float32, device=device),
            R=torch.tensor(R_list, dtype=torch.float32, device=device),
            m=torch.tensor(m_list, dtype=torch.float32, device=device),
            s=torch.tensor(s_list, dtype=torch.float32, device=device),
            betas=[
                torch.tensor(e["beta"], dtype=torch.float32, device=device)
                for e in sampled
            ],
        )

        # Stack initial states: (N, 1, H, W)
        states = torch.stack(
            [
                torch.from_numpy(e["state"]).to(device=device, dtype=torch.float32)
                for e in sampled
            ],
            dim=0,
        ).unsqueeze(1)

        return params, states

    def sample_by_index(
        self,
        indices: List[int],
        dt: float = 0.1,
        device: torch.device = torch.device("cuda"),
    ) -> Tuple[BatchedLeniaParams, torch.Tensor]:
        """
        Return (params, states) for specific entry indices.

        Args:
            indices: List of integer indices into ``self.entries``.
            dt: Lenia time step.
            device: Torch device.

        Returns:
            params: BatchedLeniaParams for the selected entries.
            states: Tensor of shape (len(indices), 1, H, W).
        """
        sampled = [self.entries[i] for i in indices]
        n = len(sampled)

        if self.R_override is not None:
            R_list = [self.R_override] * n
        else:
            R_list = [e["k_size"] // 2 for e in sampled]

        params = BatchedLeniaParams(
            dt=torch.tensor([dt] * n, dtype=torch.float32, device=device),
            R=torch.tensor(R_list, dtype=torch.float32, device=device),
            m=torch.tensor([e["mu"] for e in sampled], dtype=torch.float32, device=device),
            s=torch.tensor([e["sigma"] for e in sampled], dtype=torch.float32, device=device),
            betas=[
                torch.tensor(e["beta"], dtype=torch.float32, device=device)
                for e in sampled
            ],
        )

        states = torch.stack(
            [
                torch.from_numpy(e["state"]).to(device=device, dtype=torch.float32)
                for e in sampled
            ],
            dim=0,
        ).unsqueeze(1)

        return params, states
