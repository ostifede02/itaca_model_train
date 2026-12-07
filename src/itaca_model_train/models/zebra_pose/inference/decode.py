"""Network logits -> binary mask and code digits (``common_ops.from_output_to_*``)."""

from __future__ import annotations

import numpy as np
import torch


def logits_to_mask(mask_logits: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    """``(B, 1, h, w)`` logits -> ``(B, h, w)`` uint8 mask (sigmoid > threshold)."""
    prob = torch.sigmoid(mask_logits).detach().cpu().numpy()
    return (prob > threshold).astype(np.uint8)[:, 0]


def logits_to_code(code_logits: torch.Tensor, loss_type: str = "BCE", code_length: int = 16,
                   divisions_per_level: int = 2, threshold: float = 0.5) -> np.ndarray:
    """Code logits -> ``(B, h, w, code_length)`` float64 digits.

    ``loss_type`` ``"BCE"``/``"L1"``: one sigmoid channel per bit. ``"CE"``: a softmax over
    ``divisions_per_level`` channels per level (radix ablation).
    """
    if loss_type in ("BCE", "L1"):
        prob = torch.sigmoid(code_logits).detach().cpu().numpy()
        code = (prob > threshold).astype(np.float64)
    elif loss_type == "CE":
        b, _, h, w = code_logits.shape
        prob = torch.softmax(code_logits.reshape(-1, divisions_per_level, h, w), dim=1).detach().cpu().numpy()
        code = np.argmax(prob, axis=1).reshape(b, code_length, h, w)
    else:
        raise ValueError(f"unknown code loss type {loss_type!r}")
    return code.transpose(0, 2, 3, 1)
