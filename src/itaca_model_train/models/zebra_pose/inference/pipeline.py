"""End-to-end pose estimation: detector -> crop -> network -> codes -> Progressive-X -> (depth ICP).

:meth:`PosePipeline.from_export` loads the folder written by ``itaca-train export`` of a zebra_pose
run (ONNX networks, correspondence tables, meshes) and takes any detector of
:mod:`itaca_model_train.inference` (an exported yolo26 or fcos run). Images are BGR (OpenCV order).
``max_instances_per_object=1`` is the single-instance mode of the paper (best detection per object);
``None`` estimates every detection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from itaca_model_train.inference import Detection, Detector
from itaca_model_train.models.zebra_pose.config import PoseConfig
from itaca_model_train.models.zebra_pose.data.crop import crop_mask_to_image
from itaca_model_train.models.zebra_pose.encoding.codes import CorrespondenceTable
from itaca_model_train.models.zebra_pose.inference.estimator import ObjectPoseEstimator
from itaca_model_train.units import mm_to_m


@dataclass
class PoseResult:
    """One estimated object pose.

    Attributes:
        obj_id: object id.
        score: detection score.
        R: (3, 3) rotation, model to camera.
        t_mm: (3,) translation in millimetres (model units).
        bbox: detection box ``[x, y, w, h]``.
        mask: (H, W) bool visible mask predicted by the pose network (image coordinates).
        refined: True if ICP changed the pose.
        name: object name.
    """

    obj_id: int
    score: float
    R: np.ndarray
    t_mm: np.ndarray
    bbox: np.ndarray
    mask: np.ndarray | None = None
    refined: bool = False
    name: str = ""
    num_correspondences: int = 0

    @property
    def t(self) -> np.ndarray:
        """Translation in metres."""
        return mm_to_m(self.t_mm)

    @property
    def T(self) -> np.ndarray:
        """4x4 model-to-camera transform in metres."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T


class OnnxNetwork:
    """An exported network run with ONNX Runtime, called like the PyTorch module."""

    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        available = ort.get_available_providers()
        wanted = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(path), providers=wanted)

    def __call__(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask, code = self.session.run(None, {"image": batch.cpu().numpy()})
        return torch.from_numpy(mask), torch.from_numpy(code)


@dataclass
class ObjectModel:
    """Everything the pipeline needs for one object."""

    obj_id: int
    estimator: ObjectPoseEstimator
    mesh_path: Path | None = None
    name: str = ""


@dataclass
class PosePipeline:
    """Detector + per-object pose networks (+ optional depth ICP).

    Args:
        detector: anything with ``detect(image_bgr) -> list[Detection]``.
        objects: ``obj_id -> ObjectModel``.
        max_instances_per_object: 1 = best detection per object, None = every detection.
        score_threshold: minimum detection score.
        use_icp: refine with depth (needs ``depth_mm`` and the object meshes).
        icp_depth_range_m: measured depth accepted by ICP (metres).
        icp_clip_planes_m: renderer near/far planes for ICP (metres).
    """

    detector: Detector
    objects: dict[int, ObjectModel]
    max_instances_per_object: int | None = 1
    score_threshold: float = 0.0
    use_icp: bool = False
    icp_depth_range_m: tuple[float, float] = (0.05, 2.0)
    icp_clip_planes_m: tuple[float, float] = (0.03, 2.5)
    _refiners: dict[tuple[int, int, int], object] = field(default_factory=dict, init=False, repr=False)

    def __call__(self, image_bgr: np.ndarray, K: np.ndarray, depth_mm: np.ndarray | None = None,
                 detections: list[Detection] | None = None) -> list[PoseResult]:
        return self.predict(image_bgr, K, depth_mm, detections)

    def predict(self, image_bgr: np.ndarray, K: np.ndarray, depth_mm: np.ndarray | None = None,
                detections: list[Detection] | None = None) -> list[PoseResult]:
        """Poses of all known objects in a BGR image.

        Args:
            image_bgr: (H, W, 3) uint8 BGR image.
            K: (3, 3) camera matrix of this image.
            depth_mm: (H, W) depth in millimetres, aligned to the colour image (for ICP).
            detections: use these instead of running the detector.
        """
        K = np.asarray(K, dtype=np.float64)
        if detections is None:
            detections = self.detector.detect(image_bgr)
        results = []
        for obj_id, dets in self._select(detections).items():
            model = self.objects[obj_id]
            estimates = model.estimator.estimate(image_bgr, [d.bbox for d in dets], K)
            method = model.estimator.config.augmentation.resize_method
            for det, est in zip(dets, estimates, strict=True):
                if not est.pnp.success:
                    continue
                mask = crop_mask_to_image(est.mask, est.bbox, method, image_bgr.shape[0], image_bgr.shape[1])
                R, t, refined = est.pnp.R, est.pnp.t.reshape(3), False
                if self.use_icp and depth_mm is not None:
                    R, t = self._refiner(model, image_bgr.shape).refine(R, t, mask, depth_mm, K)
                    t, refined = t.reshape(3), True
                results.append(PoseResult(obj_id, det.score, R, t, det.bbox, mask.astype(bool), refined,
                                          model.name, est.pnp.num_correspondences))
        return results

    def _select(self, detections: list[Detection]) -> dict[int, list[Detection]]:
        by_object: dict[int, list[Detection]] = {}
        for det in sorted(detections, key=lambda d: -d.score):
            if det.obj_id not in self.objects or det.score < self.score_threshold:
                continue
            chosen = by_object.setdefault(det.obj_id, [])
            if self.max_instances_per_object is None or len(chosen) < self.max_instances_per_object:
                chosen.append(det)
        return by_object

    def _refiner(self, model: ObjectModel, shape: tuple[int, ...]):
        key = (model.obj_id, shape[1], shape[0])
        if key not in self._refiners:
            if model.mesh_path is None:
                raise ValueError(f"ICP needs the mesh of object {model.obj_id}")
            from itaca_model_train.models.zebra_pose.solvers.icp import IcpRefiner

            self._refiners[key] = IcpRefiner(model.mesh_path, shape[1], shape[0],
                                             depth_range_m=self.icp_depth_range_m,
                                             clip_planes_m=self.icp_clip_planes_m)
        return self._refiners[key]

    @classmethod
    def from_export(cls, export_dir: str | Path, detector: Detector, objects: list[int] | None = None,
                    providers: list[str] | None = None, **kwargs) -> PosePipeline:
        """Pipeline from a zebra_pose export folder (``model.json`` + ONNX networks, tables, meshes)."""
        export_dir = Path(export_dir)
        info = json.loads((export_dir / "model.json").read_text())
        if info.get("model") != "zebra_pose":
            raise ValueError(f"{export_dir} is not a zebra_pose export")
        config = PoseConfig.from_dict(info["config"])
        models = {}
        for entry in info["objects"]:
            obj_id = int(entry["obj_id"])
            if objects is not None and obj_id not in objects:
                continue
            estimator = ObjectPoseEstimator(OnnxNetwork(export_dir / entry["network"], providers),
                                            CorrespondenceTable.load(export_dir / entry["table"]), config)
            models[obj_id] = ObjectModel(obj_id, estimator, export_dir / entry["mesh"], entry["name"])
        return cls(detector=detector, objects=models, **kwargs)
