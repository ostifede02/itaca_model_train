"""Evaluate one object on a dataset split (refactored ``test.py`` of the original code).

Behaviour matches the original single-object evaluation:

* instances: every GT instance with ``visib_fract > 0.1``;
* box: the highest-scoring detection of the object in the image (detection file of
  ``itaca-train eval`` with fcos), or the GT ``bbox_visib`` without a detection file;
* a missing detection runs the network on a zero input with box ``[0, 0, 0, 0]`` and counts as failed;
* errors: ADD for non-symmetric and ADI for symmetric objects (plus the other one).

ICP only runs when requested, and depth is converted with the per-image ``depth_scale``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import trimesh

from itaca_model_train.models.zebra_pose.data.bop import BopDataset, BopInstance, symmetric_objects
from itaca_model_train.models.zebra_pose.data.crop import crop_mask_to_image
from itaca_model_train.models.zebra_pose.detection.precomputed import PrecomputedDetector, best_per_object
from itaca_model_train.models.zebra_pose.evaluation.metrics import ObjectScores
from itaca_model_train.models.zebra_pose.inference.estimator import ObjectPoseEstimator
from itaca_model_train.units import depth_to_mm

log = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    obj_id: int
    summary: dict[str, float]
    main_errors: list[float] = field(default_factory=list)
    seconds: float = 0.0


def load_model_points(path: Path) -> np.ndarray:
    """Vertices of a model (mm), as ``bop_toolkit_lib.inout.load_ply`` returns them."""
    return np.asarray(trimesh.load(path, force="mesh", process=False).vertices, dtype=np.float64)


def evaluate_object(dataset: BopDataset, obj_id: int, estimator: ObjectPoseEstimator, split: str, *,
                    detection_file: str | Path | None = None, score_threshold: float = 0.0, use_icp: bool = False,
                    max_instances: int | None = None, batch_size: int = 1) -> EvaluationResult:
    """Evaluate ``estimator`` on the instances of ``obj_id`` in ``split``.

    ``batch_size`` only batches the network; 1 reproduces the original exactly (CPU
    convolutions can differ in the last bit between batch sizes).
    """
    symmetric = obj_id in symmetric_objects(dataset.models_info)
    instances = dataset.object_instances(split, obj_id, visib_threshold=0.1)[:max_instances]
    detector = PrecomputedDetector(detection_file) if detection_file else None
    points = load_model_points(dataset.model_path(obj_id))
    scores = ObjectScores(diameter=dataset.diameter(obj_id), symmetric=symmetric)
    refiner = _make_refiner(dataset, obj_id, instances) if use_icp else None
    start = time.perf_counter()
    for first in range(0, len(instances), batch_size):
        chunk = instances[first:first + batch_size]
        images, inputs = [], []
        for inst in chunk:
            image = cv2.imread(str(inst.rgb_path))
            images.append(image)
            inputs.append(estimator.prepare(image, _box_for(inst, detector, score_threshold)))
        masks, codes = estimator.predict(inputs)
        for i, inst in enumerate(chunk):
            pnp = estimator.solve(masks[i], codes[i], inputs[i].bbox, inst.K)
            R, t, success = pnp.R, pnp.t, pnp.success and inputs[i].valid
            if success and refiner is not None:
                R, t = _refine(refiner, inst, inputs[i].bbox, masks[i], R, t, images[i].shape[:2],
                               estimator.config.augmentation.resize_method)
            if not success:
                R, t = np.eye(3), np.zeros((3, 1))
            scores.add(R, t, inst.R, inst.t, points, success)
    return EvaluationResult(obj_id, scores.summary(), scores.main_errors, time.perf_counter() - start)


def _box_for(inst: BopInstance, detector: PrecomputedDetector | None, score_threshold: float) -> np.ndarray | None:
    if detector is None:
        return inst.bbox_visib
    det = best_per_object(detector.detections(inst.scene_id, inst.im_id), inst.obj_id, score_threshold)
    return None if det is None else det.bbox


def _make_refiner(dataset: BopDataset, obj_id: int, instances: list[BopInstance]):
    from itaca_model_train.models.zebra_pose.solvers.icp import IcpRefiner

    if not instances:
        return None
    height, width = cv2.imread(str(instances[0].rgb_path)).shape[:2]
    return IcpRefiner(dataset.model_path(obj_id), width, height)


def _refine(refiner, inst: BopInstance, bbox: np.ndarray, mask: np.ndarray, R: np.ndarray, t: np.ndarray,
            shape: tuple[int, int], resize_method: str):
    depth_mm = depth_to_mm(cv2.imread(str(inst.depth_path), cv2.IMREAD_UNCHANGED), inst.depth_scale)
    full_mask = crop_mask_to_image(mask, bbox, resize_method, shape[0], shape[1])
    return refiner.refine(R, t, full_mask, depth_mm, inst.K)
