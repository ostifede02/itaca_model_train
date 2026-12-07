"""EfficientNet backbones (B4 "upsampled" variant used for the BOP challenge, and B5).

Refactored from ``model/efficientnet.py`` of the original code. Attribute names are unchanged so
that the official checkpoints load. ``ConvNormActivation`` (deprecated in torchvision)
is replaced by ``Conv2dNormActivation``, which has the same parameters and state-dict
keys.
"""

from __future__ import annotations

import copy
from functools import partial

import torch
from torch import nn
from torchvision import models
from torchvision.models.efficientnet import MBConv, MBConvConfig
from torchvision.ops.misc import Conv2dNormActivation

from itaca_model_train.models.zebra_pose.models.weights import load_backbone_state_dict


class EfficientNetB4Upsampled(nn.Module):
    """ImageNet EfficientNet-B4 stages 0-3, then stages 4-7 rebuilt with stride 1 (from scratch).

    ``forward`` returns ``(final, l3, l2)``.
    """

    def __init__(self, concat_decoder: bool = True, pretrained: bool = True) -> None:
        super().__init__()
        if not concat_decoder:
            raise ValueError("EfficientNet-B4 backbone requires concat_decoder=True")
        self.concat_decoder = concat_decoder

        efficientnet = models.efficientnet_b4()
        if pretrained:
            efficientnet.load_state_dict(load_backbone_state_dict("efficientnet_b4_rwightman-7eb33cd5.pth"))
        # features only (no avgpool / classifier)
        self.efficientnet = nn.Sequential(*list(efficientnet.children())[0])

        norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        stochastic_depth_prob = 0.2
        bneck_conf = partial(MBConvConfig, width_mult=1.4, depth_mult=1.8)
        inverted_residual_setting = [
            bneck_conf(6, 3, 1, 40, 80, 3),
            bneck_conf(6, 5, 1, 80, 112, 3),
            bneck_conf(6, 5, 1, 112, 192, 4),
            bneck_conf(6, 3, 1, 192, 320, 1),
        ]

        self.eff_layer_2 = nn.Sequential(*list(self.efficientnet.children())[:2])
        self.eff_layer_3 = nn.Sequential(*list(self.efficientnet.children())[2:3])
        self.eff_layer_4 = nn.Sequential(*list(self.efficientnet.children())[3:4])

        layers: list[nn.Module] = []
        total_stage_blocks = sum(cnf.num_layers for cnf in inverted_residual_setting)
        stage_block_id = 0
        for cnf in inverted_residual_setting:
            stage: list[nn.Module] = []
            for _ in range(cnf.num_layers):
                block_cnf = copy.copy(cnf)
                if stage:
                    block_cnf.input_channels = block_cnf.out_channels
                    block_cnf.stride = 1
                sd_prob = stochastic_depth_prob * float(stage_block_id) / total_stage_blocks
                stage.append(MBConv(block_cnf, sd_prob, norm_layer))
                stage_block_id += 1
            layers.append(nn.Sequential(*stage))
        last_channels = inverted_residual_setting[-1].out_channels
        layers.append(Conv2dNormActivation(last_channels, last_channels, kernel_size=1, norm_layer=norm_layer,
                                           activation_layer=nn.SiLU))
        self.final_layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        l2 = self.eff_layer_2(x)
        l3 = self.eff_layer_3(l2)
        l4 = self.eff_layer_4(l3)
        final = self.final_layer(l4)
        return final, l3, l2
