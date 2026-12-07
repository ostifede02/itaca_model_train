"""Run exported detectors (``itaca-train export``) with ONNX Runtime.

``load_detector(export_dir)`` reads ``model.json`` and returns a detector whose ``detect(image_bgr)``
gives :class:`Detection` objects with object ids and ``[x, y, w, h]`` boxes in image pixels. The
zebra_pose pipeline accepts any of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detection:
    """A 2D detection of one object instance.

    Attributes:
        obj_id: object id (class id of the dataset).
        score: detector confidence.
        bbox: ``[x, y, w, h]`` in pixels (integers, as the pose network expects).
        name: class name.
    """

    obj_id: int
    score: float
    bbox: np.ndarray
    name: str = ""


class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...  # pragma: no cover - protocol


def _session(path: Path, providers: list[str] | None):
    import onnxruntime as ort

    available = ort.get_available_providers()
    wanted = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return ort.InferenceSession(str(path), providers=wanted)


def _xyxy_to_detection(x1: float, y1: float, x2: float, y2: float, obj_id: int, score: float,
                       names: dict[int, str]) -> Detection:
    box = np.array([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
    return Detection(obj_id, float(score), box, names.get(obj_id, ""))


class Yolo26Detector:
    """YOLO26 ONNX export: letterbox to the export size, NMS-free output ``(1, 300, 6)``."""

    def __init__(self, export_dir: str | Path, score_threshold: float = 0.25, providers: list[str] | None = None):
        export_dir = Path(export_dir)
        self.info = json.loads((export_dir / "model.json").read_text())
        self.session = _session(export_dir / "model.onnx", providers)
        self.size = self.info["input"]["shape"][2]
        self.obj_ids = {c["index"]: c["obj_id"] for c in self.info["classes"]}
        self.names = {c["obj_id"]: c["name"] for c in self.info["classes"]}
        self.score_threshold = score_threshold

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        h, w = image_bgr.shape[:2]
        scale = min(self.size / h, self.size / w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        (output,) = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        detections = []
        for x1, y1, x2, y2, score, cls in output[0]:
            if score < self.score_threshold:
                continue
            x1, x2 = np.clip(((x1 - left) / scale, (x2 - left) / scale), 0, w)
            y1, y2 = np.clip(((y1 - top) / scale, (y2 - top) / scale), 0, h)
            detections.append(_xyxy_to_detection(x1, y1, x2, y2, self.obj_ids[int(cls)], score, self.names))
        return detections


class FcosDetector:
    """FCOS ONNX export: the graph contains resizing, decoding and NMS; input is RGB in [0, 1]."""

    def __init__(self, export_dir: str | Path, score_threshold: float = 0.3, providers: list[str] | None = None):
        export_dir = Path(export_dir)
        self.info = json.loads((export_dir / "model.json").read_text())
        self.session = _session(export_dir / "model.onnx", providers)
        self.names = {c["obj_id"]: c["name"] for c in self.info["classes"]}
        self.score_threshold = score_threshold

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        blob = image_bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        boxes, scores, labels = self.session.run(None, {"image": blob})
        return [_xyxy_to_detection(*box, int(label), score, self.names)
                for box, score, label in zip(boxes, scores, labels, strict=True) if score >= self.score_threshold]


def load_detector(export_dir: str | Path, score_threshold: float | None = None,
                  providers: list[str] | None = None) -> Yolo26Detector | FcosDetector:
    """The detector of an export folder (``model.json`` says which model it is)."""
    model = json.loads((Path(export_dir) / "model.json").read_text())["model"]
    classes = {"yolo26": Yolo26Detector, "fcos": FcosDetector}
    if model not in classes:
        raise ValueError(f"{export_dir} is a {model!r} export, not a detector")
    kwargs = {"providers": providers} | ({"score_threshold": score_threshold} if score_threshold is not None else {})
    return classes[model](export_dir, **kwargs)
