"""The zebra_pose network: encoder-decoder predicting a visible mask and binary surface codes.

Refactored from ``model/BinaryCodeNet.py`` of the original code (``BinaryCodeNet_Deeplab``,
``DeepLabV3``, ``DeepLabV3_non_binary``). The module tree (``net.resnet``,
``net.efficientnet``, ``net.aspp``) is unchanged so official checkpoints load as-is.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from itaca_model_train.models.zebra_pose.models.backbones.efficientnet import EfficientNetB4Upsampled
from itaca_model_train.models.zebra_pose.models.backbones.resnet import ResNetOS8
from itaca_model_train.models.zebra_pose.models.heads import AsppDecoderHead, AsppDecoderHeadSplit

Backbone = Literal["resnet34", "resnet50", "efficientnet_b4"]
BACKBONES: tuple[str, ...] = ("resnet34", "resnet50", "efficientnet_b4")


class _BinaryDeepLab(nn.Module):
    """Backbone + ASPP head with ``code_length + 1`` output channels (mask first)."""

    def __init__(self, backbone: str, num_classes: int, output_kernel_size: int, pretrained: bool) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.concat = True
        self.backbone_name = backbone
        if backbone == "resnet34":
            self.resnet = ResNetOS8(34, concat_decoder=True, pretrained=pretrained)
            self.aspp = AsppDecoderHead(512, 64, 64, num_classes, output_kernel_size)
        elif backbone == "resnet50":
            self.resnet = ResNetOS8(50, concat_decoder=True, pretrained=pretrained)
            self.aspp = AsppDecoderHead(2048, 256, 64, num_classes, output_kernel_size)
        elif backbone == "efficientnet_b4":
            self.efficientnet = EfficientNetB4Upsampled(concat_decoder=True, pretrained=pretrained)
            self.aspp = AsppDecoderHead(448, 32, 24, num_classes, output_kernel_size)
        else:
            raise ValueError(f"unknown backbone {backbone!r}, expected one of {BACKBONES}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backbone_name == "efficientnet_b4":
            l9, l3, l2 = self.efficientnet(x)
            output = self.aspp(l9, l3, l2)
        else:
            x_high, x_128, x_64, _x_32, _x_16 = self.resnet(x)
            output = self.aspp(x_high, x_64, x_128)
        mask, code = torch.split(output, [1, self.num_classes - 1], 1)
        return mask, code


class _NonBinaryDeepLab(nn.Module):
    """ResNet-34 + head with separate mask and code layers (radix ablation)."""

    def __init__(self, code_length: int, divisions_per_level: int, output_kernel_size: int, pretrained: bool) -> None:
        super().__init__()
        self.concat = True
        self.resnet = ResNetOS8(34, concat_decoder=True, pretrained=pretrained)
        self.aspp = AsppDecoderHeadSplit(code_length, divisions_per_level, output_kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_high, x_128, x_64, _x_32, _x_16 = self.resnet(x)
        return self.aspp(x_high, x_64, x_128)


class SurfaceCodeNet(nn.Module):
    """Surface-code network.

    Input: normalised RGB crops ``(B, 3, 256, 256)``.
    Output: ``(mask_logits (B, 1, 128, 128), code_logits (B, C, 128, 128))`` with
    ``C = code_length`` for the binary code (``divisions_per_level == 2``) or
    ``code_length * divisions_per_level`` otherwise.

    Args:
        backbone: ``"resnet34"`` (paper default), ``"resnet50"`` or ``"efficientnet_b4"``.
        code_length: number of hierarchy levels / code bits (16).
        divisions_per_level: radix of the code (2 = binary).
        output_kernel_size: kernel size of the last layer (1).
        pretrained_backbone: load ImageNet weights into the backbone (training). Not
            needed when a trained checkpoint is loaded afterwards.
    """

    def __init__(self, backbone: Backbone = "resnet34", code_length: int = 16, divisions_per_level: int = 2,
                 output_kernel_size: int = 1, pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.backbone = backbone
        self.code_length = code_length
        self.divisions_per_level = divisions_per_level
        if divisions_per_level == 2:
            self.net = _BinaryDeepLab(backbone, code_length + 1, output_kernel_size, pretrained_backbone)
        else:
            if backbone != "resnet34":
                raise ValueError("non-binary codes are only implemented with the resnet34 backbone")
            self.net = _NonBinaryDeepLab(code_length, divisions_per_level, output_kernel_size, pretrained_backbone)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x)
