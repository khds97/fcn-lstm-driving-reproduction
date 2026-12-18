"""Loss for the paper's four-way discrete future-action prediction task."""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class DiscreteActionLoss(nn.Module):
    """Cross entropy over straight, stop, left-turn, and right-turn labels.

    The paper's reported discrete baseline is unweighted. Supplying class_weights
    is an explicit ablation, not the default reproduction setting.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        class_weights: Tensor | None = None,
    ) -> None:
        super().__init__()
        if class_weights is not None and class_weights.numel() != 4:
            raise ValueError("class_weights must contain exactly four values")
        self.ignore_index = ignore_index
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 3 or logits.shape[-1] != 4:
            raise ValueError("logits must have shape [B, T, 4]")
        if targets.shape != logits.shape[:2]:
            raise ValueError("targets must have shape [B, T]")
        return F.cross_entropy(
            logits.reshape(-1, 4),
            targets.long().reshape(-1),
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
