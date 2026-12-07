"""ASPP + skip-connected transposed-convolution decoder heads.

The original ``model/aspp.py`` contained several copies of this head that differ only
in channel counts (``ASPP``, ``ASPP_50``, ``ASPP_Efficientnet_upsampled``). They are one
parametrised class here, with the same attribute names, so the official checkpoints
load unchanged. ``ASPP_non_binary_ablationstudy`` (radix ablation, separate mask and
code layers) is :class:`AsppDecoderHeadSplit`.

Removed: ``ASPP_Efficientnet`` (EfficientNet-B5) and ``ASPP_Efficientnetv2`` (no config or
checkpoint uses them), and the ``concat=False`` path (it could not run in the original:
the final layer always concatenated a skip feature that was ``None``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _upsample_block(in_channels: int, num_filters: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, num_filters, kernel_size=3, stride=2, padding=1, output_padding=1,
                           bias=False),
        nn.BatchNorm2d(num_filters),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(num_filters),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(num_filters),
        nn.ReLU(inplace=True),
    )


class AsppDecoderHead(nn.Module):
    """ASPP on the 1/8 feature map, then 2 x (upsample + skip) back to 1/2 resolution.

    Args:
        in_channels: channels of the high-level feature map (512 ResNet-34, 2048 ResNet-50, 448 EffNet-B4).
        skip_mid_channels: channels of the 1/4 skip feature (64, 256, 32).
        skip_out_channels: channels of the 1/2 skip feature (64, 64, 24).
        num_classes: output channels (1 mask + code bits).
        output_kernel_size: kernel size of the last convolution (1, 2 or 3).
    """

    def __init__(self, in_channels: int, skip_mid_channels: int, skip_out_channels: int, num_classes: int,
                 output_kernel_size: int = 1) -> None:
        super().__init__()
        self.conv_1x1_1 = nn.Conv2d(in_channels, 256, kernel_size=1)
        self.bn_conv_1x1_1 = nn.BatchNorm2d(256)
        self.conv_3x3_1 = nn.Conv2d(in_channels, 256, kernel_size=3, stride=1, padding=6, dilation=6)
        self.bn_conv_3x3_1 = nn.BatchNorm2d(256)
        self.conv_3x3_2 = nn.Conv2d(in_channels, 256, kernel_size=3, stride=1, padding=12, dilation=12)
        self.bn_conv_3x3_2 = nn.BatchNorm2d(256)
        self.conv_3x3_3 = nn.Conv2d(in_channels, 256, kernel_size=3, stride=1, padding=18, dilation=18)
        self.bn_conv_3x3_3 = nn.BatchNorm2d(256)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_1x1_2 = nn.Conv2d(in_channels, 256, kernel_size=1)
        self.bn_conv_1x1_2 = nn.BatchNorm2d(256)
        self.conv_1x1_3 = nn.Conv2d(1280, 256, kernel_size=1)  # 1280 = 5 * 256
        self.bn_conv_1x1_3 = nn.BatchNorm2d(256)

        self.upsample_1 = _upsample_block(256, 256)
        self.upsample_2 = _upsample_block(256 + skip_mid_channels, 256)
        self._make_output_layers(256 + skip_out_channels, num_classes, output_kernel_size)

    def _make_output_layers(self, in_channels: int, num_classes: int, kernel_size: int) -> None:
        padding = 1 if kernel_size == 3 else 0
        self.conv_1x1_4 = nn.Conv2d(in_channels, num_classes, kernel_size=kernel_size, padding=padding)

    def _decode(self, x_high: torch.Tensor, skip_mid: torch.Tensor, skip_out: torch.Tensor) -> torch.Tensor:
        h, w = x_high.shape[2], x_high.shape[3]
        out_1x1 = F.relu(self.bn_conv_1x1_1(self.conv_1x1_1(x_high)))
        out_3x3_1 = F.relu(self.bn_conv_3x3_1(self.conv_3x3_1(x_high)))
        out_3x3_2 = F.relu(self.bn_conv_3x3_2(self.conv_3x3_2(x_high)))
        out_3x3_3 = F.relu(self.bn_conv_3x3_3(self.conv_3x3_3(x_high)))
        out_img = self.avg_pool(x_high)
        out_img = F.relu(self.bn_conv_1x1_2(self.conv_1x1_2(out_img)))
        out_img = F.interpolate(out_img, size=(h, w), mode="bilinear")
        out = torch.cat([out_1x1, out_3x3_1, out_3x3_2, out_3x3_3, out_img], 1)
        out = F.relu(self.bn_conv_1x1_3(self.conv_1x1_3(out)))

        x = self.upsample_1(out)
        x = torch.cat([x, skip_mid], 1)
        x = self.upsample_2(x)
        return torch.cat([x, skip_out], 1)

    def forward(self, x_high: torch.Tensor, skip_mid: torch.Tensor, skip_out: torch.Tensor) -> torch.Tensor:
        return self.conv_1x1_4(self._decode(x_high, skip_mid, skip_out))


class AsppDecoderHeadSplit(AsppDecoderHead):
    """Head with separate mask and code layers (radix ablation, ``divisions_per_level != 2``)."""

    def __init__(self, code_length: int, divisions_per_level: int, output_kernel_size: int = 1) -> None:
        self._code_channels = code_length * divisions_per_level
        super().__init__(512, 64, 64, num_classes=0, output_kernel_size=output_kernel_size)

    def _make_output_layers(self, in_channels: int, num_classes: int, kernel_size: int) -> None:
        padding = 1 if kernel_size == 3 else 0
        self.conv_1x1_4_mask = nn.Conv2d(in_channels, 1, kernel_size=kernel_size, padding=padding)
        self.conv_1x1_4_code = nn.Conv2d(in_channels, self._code_channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x_high: torch.Tensor, skip_mid: torch.Tensor, skip_out: torch.Tensor):  # type: ignore[override]
        features = self._decode(x_high, skip_mid, skip_out)
        return self.conv_1x1_4_mask(features), self.conv_1x1_4_code(features)
