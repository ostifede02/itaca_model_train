"""Detections read from a file (``detections_<split>.json`` written by ``itaca-train eval`` of fcos).

Format (GDR-Net's FCOS files): ``{"<scene_id>/<im_id>": [{"obj_id", "bbox_est" [x, y, w, h], "score"}]}``.
Boxes are truncated to integers, as in the original.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from itaca_model_train.inference import Detection


class PrecomputedDetector:
    """Look up detections by ``(scene_id, im_id)``."""

    def __init__(self, path: str | Path) -> None:
        with open(path) as f:
            data = json.load(f)
        self._by_image = {tuple(int(v) for v in key.split("/")): dets for key, dets in data.items()}

    def detections(self, scene_id: int, im_id: int) -> list[Detection]:
        """All detections of an image (empty list if the image is not in the file)."""
        return [Detection(int(d["obj_id"]), float(d["score"]), np.array([int(v) for v in d["bbox_est"]]))
                for d in self._by_image.get((scene_id, im_id), [])]


def best_per_object(detections: list[Detection], obj_id: int, score_threshold: float = 0.0) -> Detection | None:
    """Highest-scoring detection of ``obj_id`` (single-instance mode of the paper).

    Same rule as ``get_detection_results``: skip scores below the threshold and keep a detection
    only if its score is strictly greater than the best so far (starting at 0).
    """
    best, best_score = None, 0.0
    for det in detections:
        if det.score < score_threshold or det.obj_id != obj_id:
            continue
        if det.score > best_score:
            best, best_score = det, det.score
    return best
