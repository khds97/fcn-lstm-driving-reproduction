"""Joint motion and privileged semantic-segmentation objective."""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .discrete_action_loss import DiscreteActionLoss


class PrivilegedTrainingLoss(nn.Module):
    """Equal-weight motion and semantic-segmentation losses.

    The paper reports equal weighting of the driving and segmentation losses.
    Segmentation masks are resized with nearest-neighbor interpolation to the
    spatial resolution of the fc7 segmentation logits; label 255 is ignored.
    """

    def __init__(
        self,
        ignore_index: int = 255,
        motion_weight: float = 1.0,
        segmentation_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if motion_weight <= 0 or segmentation_weight <= 0:
            raise ValueError("Loss weights must be positive")
        self.ignore_index = ignore_index
        self.motion_weight = motion_weight
        self.segmentation_weight = segmentation_weight
        self.motion_loss = DiscreteActionLoss()

    def forward(
        self,
        motion_logits: Tensor,
        motion_targets: Tensor,
        segmentation_logits: Tensor,
        segmentation_masks: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if segmentation_logits.ndim != 4:
            raise ValueError("segmentation_logits must have shape [N,C,H,W]")
        if segmentation_masks.ndim == 5 and segmentation_masks.shape[-1] == 1:
            masks = segmentation_masks[..., 0].reshape(
                -1, segmentation_masks.shape[-3], segmentation_masks.shape[-2]
            )
        elif segmentation_masks.ndim == 4:
            masks = segmentation_masks.reshape(
                -1, segmentation_masks.shape[-2], segmentation_masks.shape[-1]
            )
        elif segmentation_masks.ndim == 3:
            masks = segmentation_masks
        else:
            raise ValueError(
                "segmentation_masks must be [N,H,W], [B,N,H,W], "
                "or source-style [B,N,H,W,1]"
            )

        if masks.shape[0] != segmentation_logits.shape[0]:
            raise ValueError(
                "Number of segmentation masks must match segmentation logits"
            )

        if masks.shape[-2:] != segmentation_logits.shape[-2:]:
            masks = F.interpolate(
                masks.unsqueeze(1).to(dtype=torch.float32),
                size=segmentation_logits.shape[-2:],
                mode="nearest",
            ).squeeze(1).long()
        else:
            masks = masks.long()

        valid = masks != self.ignore_index
        if not torch.any(valid):
            raise ValueError("Segmentation masks contain no valid pixels")

        if not torch.any(masks != self.ignore_index):
            raise ValueError("Resized segmentation masks contain no valid pixels")

        motion = self.motion_loss(motion_logits, motion_targets)
        segmentation = F.cross_entropy(
            segmentation_logits,
            masks,
            ignore_index=self.ignore_index,
            reduction="mean",
        )
        total = (
            self.motion_weight * motion
            + self.segmentation_weight * segmentation
        )
        return total, {
            "motion_loss": motion.detach(),
            "segmentation_loss": segmentation.detach(),
            "total_loss": total.detach(),
        }
