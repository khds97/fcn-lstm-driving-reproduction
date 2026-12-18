import pytest
import torch
from torch import nn

from driving_model.models.fcn_lstm import FCNLSTM
from driving_model.models.motion_head import DiscreteMotionHead
from driving_model.models.temporal_encoder import TemporalEncoder


class TinyFeatureEncoder(nn.Module):
    output_channels = 4096

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        # Keep the test small while preserving the real encoder's channel contract.
        return images.new_zeros((batch, self.output_channels, 2, 2))


def test_temporal_encoder_returns_one_state_per_frame() -> None:
    model = TemporalEncoder(visual_feature_dim=8, hidden_size=64)
    output = model(torch.randn(2, 5, 8))
    assert output.shape == (2, 5, 64)


def test_temporal_encoder_requires_configured_previous_motion() -> None:
    model = TemporalEncoder(
        visual_feature_dim=8, hidden_size=64, previous_motion_dim=2
    )
    with pytest.raises(ValueError, match="previous_motion is required"):
        model(torch.randn(2, 5, 8))


def test_discrete_motion_head_has_four_action_logits() -> None:
    head = DiscreteMotionHead(input_dim=64)
    logits = head(torch.randn(2, 5, 64))
    assert logits.shape == (2, 5, 4)


def test_fcn_lstm_preserves_batch_and_time_dimensions() -> None:
    model = FCNLSTM(visual_encoder=TinyFeatureEncoder())
    logits = model(torch.randn(2, 3, 3, 32, 32))
    assert logits.shape == (2, 3, 4)


def test_fcn_lstm_rejects_non_rgb_video() -> None:
    model = FCNLSTM(visual_encoder=TinyFeatureEncoder())
    with pytest.raises(ValueError, match="3-channel RGB"):
        model(torch.randn(2, 3, 1, 32, 32))
