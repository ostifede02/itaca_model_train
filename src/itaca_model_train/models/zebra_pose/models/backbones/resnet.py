"""Dilated ResNet backbone (output stride 8) with skip outputs for the decoder.

Refactored from ``model/resnet.py`` of the original code (originally adapted from a DeepLabv3
implementation). Module attribute names are unchanged so that the
original checkpoints load without key remapping. Only the configurations that the
network actually uses are kept (ResNet-34 and ResNet-50, OS8, with skip
connections); the unused OS16 and ResNet-18/101/152 variants with hard-coded weight
paths were removed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from itaca_model_train.models.zebra_pose.models.weights import load_backbone_state_dict


def make_layer(block: type[nn.Module], in_channels: int, channels: int, num_blocks: int, stride: int = 1,
               dilation: int = 1) -> nn.Sequential:
    """Stack ``num_blocks`` residual blocks; only the first one may be strided."""
    strides = [stride] + [1] * (num_blocks - 1)
    blocks = []
    for block_stride in strides:
        blocks.append(block(in_channels=in_channels, channels=channels, stride=block_stride, dilation=dilation))
        in_channels = block.expansion * channels
    return nn.Sequential(*blocks)


class BasicBlock(nn.Module):
    """ResNet basic block with optional dilation."""

    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        out_channels = self.expansion * channels
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, stride=stride, padding=dilation,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=dilation, dilation=dilation,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.downsample(x)
        return F.relu(out)


class ResNetOS8(nn.Module):
    """ImageNet ResNet stem + layer1/2, followed by dilated layers trained from scratch.

    ``forward`` returns ``(x_high_feature, x_128, x_64, x_32, x_16)`` (feature maps at
    1/8, 1/2, 1/4, 1/8 and 1/8 of the input size; the names come from a 256 input).
    """

    def __init__(self, num_layers: int = 34, concat_decoder: bool = True, pretrained: bool = True) -> None:
        super().__init__()
        self.concat_decoder = concat_decoder
        if num_layers == 34:
            resnet = models.resnet34()
            weights = "resnet34-333f7ec4.pth"
            in_channels, channels_4, channels_5 = 128, 256, 512
        elif num_layers == 50:
            resnet = models.resnet50()
            weights = "resnet50-19c8e357.pth"
            # Kept as in the original: BasicBlocks after the Bottleneck stem.
            in_channels, channels_4, channels_5 = 512, 1024, 2048
        else:
            raise ValueError(f"ResNet-{num_layers} is not supported (use 34 or 50)")
        if pretrained:
            resnet.load_state_dict(load_backbone_state_dict(weights))

        children = list(resnet.children())
        # stem + layer1 + layer2 (fc, avgpool, layer4 and layer3 removed)
        self.resnet = nn.Sequential(*children[:-4])
        if concat_decoder:
            self.resnet_layer_1 = nn.Sequential(*children[:-7])  # conv1, bn1, relu          -> 1/2
            self.resnet_layer_2 = nn.Sequential(*children[-7:-5])  # maxpool, layer1          -> 1/4
            self.resnet_layer_3 = nn.Sequential(*children[-5:-4])  # layer2                   -> 1/8
        self.layer4 = make_layer(BasicBlock, in_channels=in_channels, channels=channels_4, num_blocks=6, stride=1,
                                 dilation=2)
        self.layer5 = make_layer(BasicBlock, in_channels=channels_4, channels=channels_5, num_blocks=3, stride=1,
                                 dilation=4)

    def forward(self, x: torch.Tensor):
        if self.concat_decoder:
            x_128 = self.resnet_layer_1(x)
            x_64 = self.resnet_layer_2(x_128)
            x_32 = self.resnet_layer_3(x_64)
            x_16 = self.layer4(x_32)
            x_high_feature = self.layer5(x_16)
            return x_high_feature, x_128, x_64, x_32, x_16
        c3 = self.resnet(x)
        output = self.layer4(c3)
        return self.layer5(output)
