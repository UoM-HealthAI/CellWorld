from typing import Tuple

import torch


class RandomMask:
    """Uniformly split cells into context and target sets."""

    def __init__(self, mask_ratio: float = 0.6):
        self.mask_ratio = mask_ratio

    def _mask_single(self, coordinates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = coordinates.shape[0]
        t = int(round(n * self.mask_ratio))
        perm = torch.randperm(n)
        return perm[t:], perm[:t]
