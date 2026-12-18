"""Dilated AlexNet visual encoder used by the paper's FCN-LSTM model.

Input images are RGB tensors in the original 0..255 pixel range. The encoder
converts them to BGR and subtracts the Caffe/ImageNet mean used by the source
implementation. It returns the spatial drop7 feature map, before global pooling.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class TensorFlowLocalResponseNorm(nn.Module):
    """Match tf.nn.local_response_normalization's channel-wise formula."""

    def __init__(
        self,
        depth_radius: int = 2,
        alpha: float = 2e-5,
        beta: float = 0.75,
        bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.depth_radius = depth_radius
        self.alpha = alpha
        self.beta = beta
        self.bias = bias

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"LRN expects NCHW input, got shape {tuple(x.shape)}")
        n, channels, height, width = x.shape
        # Apply a depth-wise window over channels. Zero padding at channel
        # boundaries matches TensorFlow's local response normalization.
        values = x.permute(0, 2, 3, 1).reshape(-1, 1, channels)
        squared = values.square()
        kernel = x.new_ones((1, 1, 2 * self.depth_radius + 1))
        summed = F.conv1d(squared, kernel, padding=self.depth_radius)
        scale = (self.bias + self.alpha * summed).pow(self.beta)
        normalized = values / scale
        return normalized.reshape(n, height, width, channels).permute(0, 3, 1, 2)


class DilatedAlexNetEncoder(nn.Module):
    """AlexNet-derived Dilated FCN from Section 3.2.1 of the paper.

    The source implementation removes POOL2 and POOL5, applies dilation 2 to
    conv3-conv5 and dilation 4 to fc6, and uses drop7 as the visual feature.
    The default input size in the authors' discrete_fcn_lstm configuration is
    228x228, with no extra reflection padding.
    """

    output_channels = 4096

    def __init__(self, dropout: float = 0.5, reflection_pad: int = 0) -> None:
        super().__init__()
        self.reflection_pad = reflection_pad

        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.norm1 = TensorFlowLocalResponseNorm()

        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, groups=2, padding=2)
        self.norm2 = TensorFlowLocalResponseNorm()

        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, dilation=2, padding=2)
        self.conv4 = nn.Conv2d(384, 384, kernel_size=3, dilation=2, groups=2, padding=2)
        self.conv5 = nn.Conv2d(384, 256, kernel_size=3, dilation=2, groups=2, padding=2)

        self.fc6 = nn.Conv2d(256, 4096, kernel_size=6, dilation=4, padding=0)
        self.drop6 = nn.Dropout(p=dropout)
        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.drop7 = nn.Dropout(p=dropout)

        self.relu = nn.ReLU(inplace=True)

        mean = torch.tensor([104.0069, 116.6687, 122.6789], dtype=torch.float32)
        self.register_buffer("mean_bgr", mean.view(1, 3, 1, 1), persistent=True)

    def load_original_tensorflow_weights(
        self,
        checkpoint_path: str | Path,
        strict: bool = True,
    ) -> list[str]:
        """Load the authors' NumPy-serialized TensorFlow AlexNet weights.

        The source repository stores convolution kernels in TensorFlow HWIO
        layout under layer dictionaries containing "weights" and "biases".
        This loader converts them to PyTorch OIHW layout. It expects the
        original converted .npy/.bin dictionary, not a raw Caffe checkpoint.
        """
        checkpoint = np.load(checkpoint_path, allow_pickle=True).item()
        layer_names = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc6", "fc7")
        loaded: list[str] = []

        with torch.no_grad():
            for name in layer_names:
                module = getattr(self, name)
                if name not in checkpoint:
                    if strict:
                        raise KeyError(f"Missing layer {name!r} in {checkpoint_path}")
                    continue

                layer_data = checkpoint[name]
                for source_key, parameter in (
                    ("weights", module.weight),
                    ("biases", module.bias),
                ):
                    if parameter is None:
                        continue
                    if source_key not in layer_data:
                        if strict:
                            raise KeyError(
                                f"Missing {name}.{source_key} in {checkpoint_path}"
                            )
                        continue

                    array = np.asarray(layer_data[source_key])
                    if source_key == "weights":
                        expected_hwio = (
                            module.kernel_size[0],
                            module.kernel_size[1],
                            module.in_channels // module.groups,
                            module.out_channels,
                        )
                        if array.size != int(np.prod(expected_hwio)):
                            raise ValueError(
                                f"{name} weights contain {array.size} values; "
                                f"expected {int(np.prod(expected_hwio))}"
                            )
                        array = array.reshape(expected_hwio).transpose(3, 2, 0, 1)
                    else:
                        if array.size != parameter.numel():
                            raise ValueError(
                                f"{name} biases contain {array.size} values; "
                                f"expected {parameter.numel()}"
                            )
                        array = array.reshape(tuple(parameter.shape))

                    tensor = torch.from_numpy(np.ascontiguousarray(array))
                    parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
                loaded.append(name)

        return loaded

    def preprocess(
        self, images: Tensor, reflection_pad: int | None = None
    ) -> Tensor:
        """Convert RGB [0,255] input to mean-subtracted BGR float input."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "Expected RGB images with shape [N, 3, H, W], "
                f"received {tuple(images.shape)}"
            )
        images = images.to(dtype=torch.float32)
        images = images[:, [2, 1, 0], :, :]
        images = images - self.mean_bgr
        pad = self.reflection_pad if reflection_pad is None else reflection_pad
        if pad < 0:
            raise ValueError("reflection_pad must be non-negative")
        if pad:
            images = F.pad(images, (pad, pad, pad, pad), mode="reflect")
        return images

    def forward(
        self, images: Tensor, reflection_pad: int | None = None
    ) -> Tensor:
        x = self.preprocess(images, reflection_pad=reflection_pad)

        x = self.relu(self.conv1(x))
        x = self.norm1(self.pool1(x))

        x = self.norm2(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))

        x = self.relu(self.fc6(x))
        x = self.drop6(x)
        x = self.relu(self.fc7(x))
        return self.drop7(x)
