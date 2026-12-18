"""Prediction head for the paper's four-way discrete action experiment."""
from __future__ import annotations

from torch import Tensor, nn


DISCRETE_ACTIONS = ("straight", "stop", "left_turn", "right_turn")


class DiscreteMotionHead(nn.Module):
    """Map each LSTM state to four future-action logits."""

    def __init__(self, input_dim: int = 64, num_actions: int = 4) -> None:
        super().__init__()
        if num_actions != len(DISCRETE_ACTIONS):
            raise ValueError(
                "The paper's discrete-action task defines exactly four classes"
            )
        self.num_actions = num_actions
        self.classifier = nn.Linear(input_dim, num_actions)

    def forward(self, temporal_features: Tensor) -> Tensor:
        if temporal_features.ndim != 3:
            raise ValueError(
                "temporal_features must have shape [B, T, H], "
                f"received {tuple(temporal_features.shape)}"
            )
        return self.classifier(temporal_features)
