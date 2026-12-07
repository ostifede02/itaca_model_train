"""Training losses (``model/BinaryCodeNet.py``: ``MaskLoss``, ``BinaryCodeLoss``, ``HammingLoss``,
``BinaryLossWeighted``).

Behaviour is identical to the original, including details that differ from the paper:

* the code loss is restricted to the **predicted** mask (``sigmoid(mask_logit) > 0.5``,
  detached): logits outside it are multiplied by 0, which gives a constant BCE of log 2
  and no gradient there;
* the hierarchical bit weights use ``min(h, 0.51 - h)`` (0.51, not 0.5 as in the paper)
  with ``h`` the running bit-error histogram (EMA, momentum 0.05) and ``exp(3 * ...)``;
* the predicted mask is float64 (it came from NumPy), so the masked code loss is
  computed in float64.
"""

from __future__ import annotations

import torch
from torch import nn


class MaskLoss(nn.Module):
    """L1 between ``sigmoid(mask_logits)`` and the GT mask."""

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.L1Loss(reduction="mean")

    def forward(self, mask_logits: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        return self.loss(torch.sigmoid(mask_logits[:, 0, :, :]), gt_mask)


def bit_error_histogram(code_logits: torch.Tensor, gt_code: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
    """Per-bit error rate inside ``mask`` (``HammingLoss``'s histogram), detached."""
    mask_hard = mask.round().clamp(0, 1)
    code_hard = torch.sigmoid(code_logits).round().clamp(0, 1)
    gt_hard = gt_code.round().clamp(0, 1)
    hamming = torch.abs(code_hard - gt_hard) * mask_hard
    return (hamming.sum([0, 2, 3]) / (mask_hard.sum() + 1)).detach()


class CodeLoss(nn.Module):
    """Loss on the code channels.

    Args:
        loss_type: ``"BCE"`` (paper), ``"L1"`` or ``"CE"`` (radix ablation).
        masked: restrict the loss to the predicted mask.
        divisions_per_level: radix (CE only).
        histogram_weighted: weight bits by the running error histogram (BCE only).
    """

    def __init__(self, loss_type: str = "BCE", masked: bool = True, divisions_per_level: int = 2,
                 histogram_weighted: bool = True, histogram_momentum: float = 0.05, weight_offset: float = 0.51,
                 weight_scale: float = 3.0) -> None:
        super().__init__()
        if histogram_weighted and loss_type != "BCE":
            raise ValueError("the histogram-weighted loss is only implemented for BCE")
        if loss_type not in ("BCE", "L1", "CE"):
            raise ValueError(f"unknown code loss {loss_type!r}")
        self.loss_type = loss_type
        self.masked = masked
        self.divisions_per_level = divisions_per_level
        self.histogram_weighted = histogram_weighted
        self.histogram_momentum = histogram_momentum
        self.weight_offset = weight_offset
        self.weight_scale = weight_scale
        self.histogram: torch.Tensor | None = None
        if loss_type == "L1":
            self.loss = nn.L1Loss(reduction="mean")
        elif loss_type == "CE":
            self.loss = nn.CrossEntropyLoss(reduction="mean")
        else:
            self.loss = nn.BCEWithLogitsLoss(reduction="none" if histogram_weighted else "mean")

    def bit_weights(self, code_logits: torch.Tensor, gt_code: torch.Tensor, pred_mask: torch.Tensor) -> torch.Tensor:
        new = bit_error_histogram(code_logits, gt_code, pred_mask)
        m = self.histogram_momentum
        self.histogram = new if self.histogram is None else new * m + self.histogram * (1 - m)
        soft = torch.minimum(self.histogram, self.weight_offset - self.histogram)
        return torch.exp(soft * self.weight_scale).clone()

    def forward(self, code_logits: torch.Tensor, pred_mask: torch.Tensor, gt_code: torch.Tensor) -> torch.Tensor:
        """``code_logits (B, C, h, w)``, ``pred_mask (B, 1, h, w)`` hard predicted mask, ``gt_code (B, L, h, w)``."""
        pred_mask = pred_mask.detach()
        weights = self.bit_weights(code_logits, gt_code, pred_mask) if self.histogram_weighted else None
        if self.masked:
            code_logits = pred_mask * code_logits
        if self.loss_type == "L1":
            code_logits = torch.sigmoid(code_logits.reshape(-1, 1, *code_logits.shape[2:]))
            gt_code = gt_code.reshape(-1, 1, *gt_code.shape[2:])
        elif self.loss_type == "BCE" and weights is None:
            code_logits = code_logits.reshape(-1, *code_logits.shape[2:])
            gt_code = gt_code.reshape(-1, *gt_code.shape[2:])
        elif self.loss_type == "CE":
            code_logits = code_logits.reshape(-1, self.divisions_per_level, *code_logits.shape[2:])
            gt_code = gt_code.reshape(-1, *gt_code.shape[2:]).long()
        if weights is not None:
            per_bit = self.loss(code_logits, gt_code).mean([0, 2, 3])
            return torch.sum(per_bit * weights) / torch.sum(weights)
        return self.loss(code_logits, gt_code)


class SurfaceCodeLoss(nn.Module):
    """``code_loss_weight * code_loss + mask_loss`` (paper: weight 3)."""

    def __init__(self, code_loss: CodeLoss, code_loss_weight: float = 3.0, predict_entire_mask: bool = False) -> None:
        super().__init__()
        self.code_loss = code_loss
        self.mask_loss = MaskLoss()
        self.code_loss_weight = code_loss_weight
        self.predict_entire_mask = predict_entire_mask

    def forward(self, mask_logits: torch.Tensor, code_logits: torch.Tensor, gt_mask_visib: torch.Tensor,
                gt_mask_full: torch.Tensor, gt_code: torch.Tensor) -> dict[str, torch.Tensor]:
        # hard predicted mask, float64 as in the original (it went through NumPy)
        pred_mask = (torch.sigmoid(mask_logits.detach()) > 0.5).to(torch.float64)
        loss_code = self.code_loss(code_logits, pred_mask, gt_code)
        loss_mask = self.mask_loss(mask_logits, gt_mask_full if self.predict_entire_mask else gt_mask_visib)
        total = self.code_loss_weight * loss_code + loss_mask
        return {"loss": total, "loss_code": loss_code, "loss_mask": loss_mask}
