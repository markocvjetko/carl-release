"""
Sample Lenia parameters from a filtered JSON parameter file
and convert them to BatchedLeniaParams.
"""

import json
import random
import torch
from pathlib import Path
from typing import List

from rlca.automata import BatchedLeniaParams


class LeniaParamsSampler:
    """Sample Lenia parameters from a JSON dataset of known-good configurations."""

    def __init__(self, json_path: str, filter_quad4_only: bool = True, R_override: float = None):
        self.json_path = json_path
        self.filter_quad4_only = filter_quad4_only
        self.R_override = R_override
        self.params_list = self._load_params()

    def _load_params(self) -> List[dict]:
        with open(self.json_path, 'r') as f:
            data = json.load(f)
        params_list = [item['params'] for item in data]
        if self.filter_quad4_only:
            before = len(params_list)
            params_list = [
                p for p in params_list
                if p.get('func_k') == 'quad4' and p.get('k_size', 0) > 1
            ]
            print(f"Filtered {before - len(params_list)} non-quad4/degenerate params")
        print(f"Loaded {len(params_list)} parameter sets from {self.json_path}")
        return params_list

    def sample_params(
        self,
        n: int,
        dt: float = 0.1,
        device: torch.device = torch.device("cuda"),
        replace: bool = True
    ) -> BatchedLeniaParams:
        """
        Sample N parameter sets and convert to BatchedLeniaParams.

        Args:
            n: Number of parameter sets to sample
            dt: Time step (default 0.1)
            device: Torch device
            replace: Whether to sample with replacement
        """
        if not replace and n > len(self.params_list):
            raise ValueError(
                f"Cannot sample {n} items without replacement from {len(self.params_list)} items"
            )

        if replace:
            sampled = random.choices(self.params_list, k=n)
        else:
            sampled = random.sample(self.params_list, k=n)

        dt_list = [dt] * n if isinstance(dt, (float, int)) else dt
        if self.R_override is not None:
            R_list = [self.R_override] * n
        else:
            R_list = [p['k_size'] // 2 for p in sampled]
        m_list = [p['mu'] for p in sampled]
        s_list = [p['sigma'] for p in sampled]
        betas_list = [p['beta'] for p in sampled]

        dt_tensor = torch.tensor(dt_list, dtype=torch.float32, device=device)
        R_tensor = torch.tensor(R_list, dtype=torch.float32, device=device)
        m_tensor = torch.tensor(m_list, dtype=torch.float32, device=device)
        s_tensor = torch.tensor(s_list, dtype=torch.float32, device=device)
        betas_tensors = [
            torch.tensor(beta, dtype=torch.float32, device=device)
            for beta in betas_list
        ]

        return BatchedLeniaParams(
            dt=dt_tensor,
            R=R_tensor,
            m=m_tensor,
            s=s_tensor,
            betas=betas_tensors
        )
