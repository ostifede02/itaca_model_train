"""Network input preparation.

The original fed OpenCV's **BGR** crops to ``PIL.Image.fromarray(...).convert("RGB")``,
which does not swap channels, and then normalised them with the ImageNet RGB
mean/std. The official checkpoints were trained that way, so the network input here is
also a BGR crop. Convert RGB frames (e.g. from RealSense) with ``cv2.cvtColor`` first.
"""

from __future__ import annotations

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_to_tensor(crop_bgr: np.ndarray) -> torch.Tensor:
    """``(H, W, 3)`` uint8 BGR crop -> normalised ``(3, H, W)`` float tensor.

    Bit-identical to ``transforms.Compose([ToTensor(), Normalize(mean, std)])``.
    """
    x = torch.from_numpy(np.ascontiguousarray(crop_bgr, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    x = x.to(torch.float32).div(255)
    mean = torch.as_tensor(IMAGENET_MEAN, dtype=torch.float32).view(-1, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, dtype=torch.float32).view(-1, 1, 1)
    return x.sub(mean).div(std)
