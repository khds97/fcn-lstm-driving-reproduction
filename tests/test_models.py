import pytest
import torch
from torch import nn

from driving_model.losses.discrete_action_loss import DiscreteActionLoss
from driving_model.metrics.driving_metrics import action_accuracy, predictive_perplexity
from driving_model.models.fcn_lstm import FCNLSTM
from driving_model.models.motion_head import DiscreteMotionHead
from driving_model.models.temporal_encoder import TemporalEncoder
from driving_model.models.visual_encoder import DilatedAlexNetEncoder


class TinyFeatureEncoder(nn.Module):
    output_channels = 4096

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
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


def test_dilated_encoder_feature_map_shape_on_meta_device() -> None:
    with torch.device("meta"):
        encoder = DilatedAlexNetEncoder()
        images = torch.empty((1, 3, 228, 228), device="meta")
        features = encoder(images)
    assert features.shape == (1, 4096, 27, 27)


def test_discrete_action_loss_and_metrics() -> None:
    logits = torch.tensor([[[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]]])
    targets = torch.tensor([[0, 1]])
    loss = DiscreteActionLoss()(logits, targets)
    assert loss.item() > 0
    assert action_accuracy(logits, targets) == 1.0
    assert predictive_perplexity(logits, targets) >= 1.0
