"""FCN-LSTM with privileged semantic-segmentation training supervision.

The segmentation images are a separate training stream (BDD Segmentation),
paired with each driving clip. Both streams pass through the same visual
encoder parameters. Segmentation labels are not required for inference.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .fcn_lstm import FCNLSTM
from .visual_encoder import DilatedAlexNetEncoder


class PrivilegedFCNLSTM(FCNLSTM):
    """Discrete FCN-LSTM with an auxiliary segmentation head after drop7.

    The visual encoder is shared between driving video frames and the
    independently sampled segmentation images. The segmentation head is a
    1x1 convolution, matching the paper's auxiliary classifier after fc7.

    Args:
        num_segmentation_classes: Number of semantic classes in the mask set.
            The BDD segmentation palette used by the source has 19 classes.
        ignore_index: Label value excluded from the segmentation objective.
            The original implementation uses 255.
    """

    def __init__(
        self,
        num_segmentation_classes: int = 19,
        ignore_index: int = 255,
        segmentation_reflection_pad: int = 86,
        previous_motion_dim: int = 0,
        hidden_size: int = 64,
        visual_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__(
            previous_motion_dim=previous_motion_dim,
            hidden_size=hidden_size,
            visual_encoder=visual_encoder,
        )
        if num_segmentation_classes <= 1:
            raise ValueError("num_segmentation_classes must be greater than one")
        self.num_segmentation_classes = num_segmentation_classes
        self.ignore_index = ignore_index
        if segmentation_reflection_pad < 0:
            raise ValueError("segmentation_reflection_pad must be non-negative")
        self.segmentation_reflection_pad = segmentation_reflection_pad
        feature_channels = int(getattr(self.visual_encoder, "output_channels", 4096))
        self.segmentation_head = nn.Conv2d(
            feature_channels, num_segmentation_classes, kernel_size=1
        )

    def forward_privileged(
        self,
        video: Tensor,
        segmentation_images: Tensor | None = None,
        previous_motion: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return motion logits and optional segmentation logits.

        Args:
            video: RGB video [B,T,3,H,W], values in [0,255].
            segmentation_images: Separate RGB segmentation images [B,N,3,H,W]
                or [N,3,H,W], values in [0,255]. Omit at inference.
            previous_motion: Optional aligned previous-state features [B,T,D].

        Returns:
            motion_logits [B,T,4], segmentation_logits [B*N,C,Hf,Wf] or None.
        """
        motion_logits = super().forward(video, previous_motion)
        if segmentation_images is None:
            return motion_logits, None

        if segmentation_images.ndim == 5:
            batch, count, channels, height, width = segmentation_images.shape
            if batch != video.shape[0]:
                raise ValueError(
                    "Segmentation image batch dimension must match video batch"
                )
            if channels != 3:
                raise ValueError("Segmentation images must have 3 RGB channels")
            flat_images = segmentation_images.reshape(
                batch * count, channels, height, width
            )
        elif segmentation_images.ndim == 4:
            if segmentation_images.shape[1] != 3:
                raise ValueError("Segmentation images must have 3 RGB channels")
            flat_images = segmentation_images
        else:
            raise ValueError(
                "segmentation_images must be [N,3,H,W] or [B,N,3,H,W]"
            )

        # Calling the same module reuses the exact FCN weights for both tasks.
        if isinstance(self.visual_encoder, DilatedAlexNetEncoder):
            segmentation_features = self.visual_encoder(
                flat_images, reflection_pad=self.segmentation_reflection_pad
            )
        else:
            segmentation_features = self.visual_encoder(flat_images)
        segmentation_logits = self.segmentation_head(segmentation_features)
        return motion_logits, segmentation_logits

    def forward(
        self,
        video: Tensor,
        previous_motion: Tensor | None = None,
        segmentation_images: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        """Inference accepts video alone; training may supply segmentation images."""
        if segmentation_images is None:
            return super().forward(video, previous_motion)
        return self.forward_privileged(video, segmentation_images, previous_motion)
