"""Overlays: predicted masks, 3D bounding boxes and axes of estimated poses."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_COLORS = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 255, 0)]


@lru_cache(maxsize=64)
def model_box(mesh_path: str) -> np.ndarray:
    """(8, 3) corners of the axis-aligned box of a mesh (mm)."""
    import trimesh

    lo, hi = trimesh.load(mesh_path, force="mesh", process=False).bounds
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def project(points: np.ndarray, R: np.ndarray, t_mm: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (N, 3) model points (mm) to pixels."""
    cam = points @ R.T + np.asarray(t_mm).reshape(1, 3)
    uv = cam @ K.T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)


_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_pose(image: np.ndarray, R: np.ndarray, t_mm: np.ndarray, K: np.ndarray, box: np.ndarray | None,
              color: tuple[int, int, int] = (0, 255, 0), axis_mm: float | None = None) -> np.ndarray:
    """Draw a projected 3D box and the object axes (x red, y green, z blue)."""
    if box is not None:
        uv = project(box, R, t_mm, K).astype(int)
        for a, b in _EDGES:
            cv2.line(image, tuple(uv[a]), tuple(uv[b]), color, 2, cv2.LINE_AA)
        axis_mm = axis_mm or 0.5 * float(np.max(box.max(0) - box.min(0)))
    axis_mm = axis_mm or 50.0
    axes = np.array([[0, 0, 0], [axis_mm, 0, 0], [0, axis_mm, 0], [0, 0, axis_mm]], dtype=np.float64)
    uv = project(axes, R, t_mm, K).astype(int)
    for i, c in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(image, tuple(uv[0]), tuple(uv[i + 1]), c, 2, cv2.LINE_AA)
    return image


def draw_results(image_bgr: np.ndarray, results: list, K: np.ndarray, pipeline=None,
                 mask_alpha: float = 0.35) -> np.ndarray:
    """Overlay pose results (:class:`~.inference.pipeline.PoseResult`) on a copy of the image."""
    out = image_bgr.copy()
    for r in results:
        color = _COLORS[r.obj_id % len(_COLORS)]
        if r.mask is not None and r.mask.any():
            tint = np.zeros_like(out)
            tint[r.mask] = color
            out = cv2.addWeighted(out, 1.0, tint, mask_alpha, 0)
        box = None
        if pipeline is not None and r.obj_id in pipeline.objects and pipeline.objects[r.obj_id].mesh_path:
            box = model_box(str(Path(pipeline.objects[r.obj_id].mesh_path)))
        draw_pose(out, r.R, r.t_mm, K, box, color)
        x, y = int(r.bbox[0]), int(r.bbox[1])
        label = f"{r.name or r.obj_id} {r.score:.2f} z={r.t_mm[2] / 10:.1f}cm" + (" icp" if r.refined else "")
        cv2.putText(out, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out
