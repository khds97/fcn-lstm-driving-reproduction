"""Paper-aligned Dilated-FCN-LSTM model for discrete future actions."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .motion_head import DiscreteMotionHead
from .temporal_encoder import TemporalEncoder
from .visual_encoder import DilatedAlexNetEncoder


class FCNLSTM(nn.Module):
    """Dilated AlexNet FCN + LSTM(64) + four-way motion prediction.

    Args:
        previous_motion_dim: Set to 0 for the paper's FCN-LSTM row in Table 2,
            which does not use previous speed. Set explicitly for a separate
            sensor-conditioned ablation.
        visual_encoder: Optional encoder override, primarily for lightweight
            tests. It must expose output_channels and return [N,C,H,W].
    """

    def __init__(
        self,
        previous_motion_dim: int = 0,
        hidden_size: int = 64,
        visual_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.visual_encoder = visual_encoder or DilatedAlexNetEncoder()
        visual_dim = int(getattr(self.visual_encoder, "output_channels", 4096))
        self.temporal_encoder = TemporalEncoder(
            visual_feature_dim=visual_dim,
            hidden_size=hidden_size,
            previous_motion_dim=previous_motion_dim,
        )
        self.motion_head = DiscreteMotionHead(input_dim=hidden_size)

    def forward(
        self,
        video: Tensor,
        previous_motion: Tensor | None = None,
    ) -> Tensor:
        """Return action logits [B,T,4] for video [B,T,3,H,W]."""
        if video.ndim != 5:
            raise ValueError(
                "video must have shape [B, T, 3, H, W], "
                f"received {tuple(video.shape)}"
            )
        batch, frames, channels, height, width = video.shape
        if channels != 3:
            raise ValueError(f"Expected 3-channel RGB frames, received {channels}")

        flattened = video.reshape(batch * frames, channels, height, width)
        feature_map = self.visual_encoder(flattened)
        if feature_map.ndim != 4:
            raise ValueError(
                "visual_encoder must return [B*T, C, Hf, Wf] feature maps"
            )
        if feature_map.shape[0] != batch * frames:
            raise ValueError("visual_encoder changed the batch/frame dimension")

        frame_features = feature_map.mean(dim=(-2, -1))
        frame_features = frame_features.reshape(batch, frames, -1)
        temporal_features = self.temporal_encoder(frame_features, previous_motion)
        return self.motion_head(temporal_features)
