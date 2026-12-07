"""Pose of one object from an image and a 2D box: crop -> network -> codes -> PnP.

This is the per-object core shared by evaluation (:mod:`itaca_model_train.models.zebra_pose.evaluation.runner`)
and the end-to-end :class:`itaca_model_train.models.zebra_pose.inference.pipeline.PosePipeline`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from itaca_model_train.models.zebra_pose.config import PoseConfig
from itaca_model_train.models.zebra_pose.data.crop import final_bbox, get_roi, pad_bbox
from itaca_model_train.models.zebra_pose.encoding.codes import CorrespondenceTable
from itaca_model_train.models.zebra_pose.inference.decode import logits_to_code, logits_to_mask
from itaca_model_train.models.zebra_pose.inference.preprocess import crop_to_tensor
from itaca_model_train.models.zebra_pose.solvers.pnp import PnPResult, ProgressiveXParams, pose_from_network_output


@dataclass
class CropInput:
    """A prepared network input: the normalised crop and the image box it covers."""

    tensor: torch.Tensor
    bbox: np.ndarray  #: final crop box [x, y, w, h], used to map crop pixels to the image
    valid: bool = True


@dataclass
class ObjectEstimate:
    pnp: PnPResult
    mask: np.ndarray  #: (output_size, output_size) uint8 predicted visible mask in the crop
    bbox: np.ndarray  #: final crop box


class ObjectPoseEstimator:
    """Network, correspondence table and settings for one object.

    Args:
        net: a :class:`~itaca_model_train.models.zebra_pose.models.zebra_pose_net.SurfaceCodeNet` with loaded
            weights, or any callable mapping an image batch to ``(mask_logits, code_logits)`` tensors
            (e.g. :class:`~itaca_model_train.models.zebra_pose.inference.pipeline.OnnxNetwork`).
        table: correspondence table of the object.
        config: settings (crop size, resize method, padding, code layout).
        ignore_bits: drop the finest code levels at test time (paper ablation).
    """

    def __init__(self, net: torch.nn.Module | Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
                 table: CorrespondenceTable, config: PoseConfig, ignore_bits: int = 0,
                 device: str | torch.device = "cpu", pnp_params: ProgressiveXParams | None = None) -> None:
        self.net = net.to(device).eval() if isinstance(net, torch.nn.Module) else net
        self.config = config
        self.device = torch.device(device)
        self.ignore_bits = ignore_bits
        self.table = table.coarsened(ignore_bits)
        self.pnp_params = pnp_params or ProgressiveXParams()

    def prepare(self, image_bgr: np.ndarray, bbox: np.ndarray | None) -> CropInput:
        """Pad the detection box, crop and normalise. ``bbox=None`` gives the dummy input
        the original used for missing detections (zeros, box ``[0, 0, 0, 0]``)."""
        size = self.config.network.input_size
        if bbox is None:
            return CropInput(torch.zeros((3, size, size)), np.array([0, 0, 0, 0], dtype=int), valid=False)
        method = self.config.augmentation.resize_method
        padded = pad_bbox(np.asarray(bbox), self.config.augmentation.padding_ratio)
        crop = get_roi(image_bgr, padded, size, interpolation=cv2.INTER_LINEAR, resize_method=method)
        final = final_bbox(padded, method, image_bgr.shape[1], image_bgr.shape[0])
        return CropInput(crop_to_tensor(crop), final)

    @torch.no_grad()
    def predict(self, inputs: list[CropInput]) -> tuple[np.ndarray, np.ndarray]:
        """Run the network on a batch: ``masks (B, h, w)`` uint8 and ``codes (B, h, w, L)``."""
        batch = torch.stack([i.tensor for i in inputs]).to(self.device)
        mask_logits, code_logits = self.net(batch)
        n = self.config.network
        masks = logits_to_mask(mask_logits)
        codes = logits_to_code(code_logits, self.config.loss.code_loss, n.code_length, n.divisions_per_level)
        return masks, codes

    def solve(self, mask: np.ndarray, code: np.ndarray, bbox: np.ndarray, K: np.ndarray) -> PnPResult:
        """PnP for one network output (codes are cut to the levels kept by ``ignore_bits``)."""
        if self.ignore_bits:
            code = code[:, :, :-self.ignore_bits]
        return pose_from_network_output(mask, code, bbox, self.config.network.output_size, self.table, K,
                                        base=self.config.network.divisions_per_level, params=self.pnp_params)

    def estimate(self, image_bgr: np.ndarray, bboxes: list[np.ndarray | None], K: np.ndarray) -> list[ObjectEstimate]:
        """Poses for several boxes of this object in one image."""
        if not bboxes:
            return []
        inputs = [self.prepare(image_bgr, b) for b in bboxes]
        masks, codes = self.predict(inputs)
        return [ObjectEstimate(self.solve(masks[i], codes[i], inp.bbox, K), masks[i], inp.bbox)
                for i, inp in enumerate(inputs)]
