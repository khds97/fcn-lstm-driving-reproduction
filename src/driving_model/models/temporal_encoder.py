"""Temporal fusion module for sequential driving observations."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class TemporalEncoder(nn.Module):
    """LSTM over per-frame visual features and optional previous-motion state."""

    def __init__(
        self,
        visual_feature_dim: int = 4096,
        hidden_size: int = 64,
        previous_motion_dim: int = 0,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if previous_motion_dim < 0:
            raise ValueError("previous_motion_dim must be non-negative")
        self.visual_feature_dim = visual_feature_dim
        self.previous_motion_dim = previous_motion_dim
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=visual_feature_dim + previous_motion_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        visual_features: Tensor,
        previous_motion: Tensor | None = None,
    ) -> Tensor:
        if visual_features.ndim != 3:
            raise ValueError(
                "visual_features must have shape [B, T, C], "
                f"received {tuple(visual_features.shape)}"
            )
        if visual_features.shape[-1] != self.visual_feature_dim:
            raise ValueError(
                f"Expected {self.visual_feature_dim} visual features, "
                f"received {visual_features.shape[-1]}"
            )

        if self.previous_motion_dim:
            if previous_motion is None:
                raise ValueError("previous_motion is required by this encoder")
            expected = (*visual_features.shape[:2], self.previous_motion_dim)
            if tuple(previous_motion.shape) != expected:
                raise ValueError(
                    f"Expected previous_motion shape {expected}, "
                    f"received {tuple(previous_motion.shape)}"
                )
            visual_features = torch.cat((visual_features, previous_motion), dim=-1)
        elif previous_motion is not None:
            raise ValueError(
                "previous_motion was supplied, but previous_motion_dim is zero"
            )

        outputs, _ = self.lstm(visual_features)
        return outputs
