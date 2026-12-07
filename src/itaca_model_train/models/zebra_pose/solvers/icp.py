"""Depth-based ICP refinement (CosyPose / Pix2Pose style), refactored from ``icp_module/``.

The measured depth inside the predicted mask is registered to the depth rendered at
the current estimate with OpenCV's ``ppf_match_3d_ICP`` (point-to-plane, 4 levels).
The initial translation is first corrected with the difference of the centroids.

Changes from the original (numerics otherwise identical):

* the valid depth window (0.2-5 m) and the renderer clip planes (0.3-2.5 m) are
  parameters; for the D405 (7-50 cm) use e.g. ``depth_range_m=(0.05, 1.0)`` and
  ``clip_planes_m=(0.01, 2.0)``;
* rendering uses the headless EGL renderer (``itaca_model_train.models.zebra_pose._renderer``);
* poses go in and out in millimetres (the original mixed cm and m).
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)

_MODEL_SCALE = 0.1  # the renderer works in cm, as in the original


def get_normal(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, refine: bool = True) -> np.ndarray:
    """Per-pixel normals of a depth map (Pix2Pose ``get_normal``, without the bbox option)."""
    res_y, res_x = depth.shape
    constant_x, constant_y = 1 / fx, 1 / fy
    if refine:
        depth = np.nan_to_num(depth)
        mask = np.zeros_like(depth).astype(np.uint8)
        mask[depth == 0] = 1
        depth = cv2.inpaint(depth.astype(np.float32), mask, 2, cv2.INPAINT_NS).astype(np.float64)
        depth = ndimage.gaussian_filter(depth, 2)

    uv_table = np.zeros((res_y, res_x, 2), dtype=np.int16)
    column = np.arange(0, res_y)
    uv_table[:, :, 1] = np.arange(0, res_x) - cx
    uv_table[:, :, 0] = column[:, np.newaxis] - cy
    v_x = np.zeros((res_y, res_x, 3))
    v_y = np.zeros((res_y, res_x, 3))

    dig = np.gradient(depth, 2, edge_order=2)
    v_y[:, :, 0] = uv_table[:, :, 1] * constant_x * dig[0]
    v_y[:, :, 1] = depth * constant_y + (uv_table[:, :, 0] * constant_y) * dig[0]
    v_y[:, :, 2] = dig[0]
    v_x[:, :, 0] = depth * constant_x + uv_table[:, :, 1] * constant_x * dig[1]
    v_x[:, :, 1] = uv_table[:, :, 0] * constant_y * dig[1]
    v_x[:, :, 2] = dig[1]

    cross = np.cross(v_x.reshape(-1, 3), v_y.reshape(-1, 3))
    norm = np.expand_dims(np.linalg.norm(cross, axis=1), axis=1)
    norm[norm == 0] = 1
    cross = (cross / norm).reshape(res_y, res_x, 3)
    return np.nan_to_num(cross)


def get_xyz(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Back-project a depth map to an ``(H, W, 3)`` point map (Pix2Pose ``getXYZ``)."""
    uv_table = np.zeros((depth.shape[0], depth.shape[1], 2), dtype=np.int16)
    column = np.arange(0, depth.shape[0])
    uv_table[:, :, 1] = np.arange(0, depth.shape[1]) - cx
    uv_table[:, :, 0] = column[:, np.newaxis] - cy
    xyz = np.zeros((depth.shape[0], depth.shape[1], 3))
    xyz[:, :, 0] = uv_table[:, :, 1] * depth * 1 / fx
    xyz[:, :, 1] = uv_table[:, :, 0] * depth * 1 / fy
    xyz[:, :, 2] = depth
    return xyz


def icp_refinement(depth_measured: np.ndarray, depth_rendered: np.ndarray, mask: np.ndarray, K: np.ndarray,
                   T_init: np.ndarray, n_min_points: int = 1000, n_iters: int = 100,
                   depth_range_m: tuple[float, float] = (0.2, 5.0),
                   tolerance: float = 0.05) -> tuple[np.ndarray, int]:
    """Register rendered to measured depth (both in metres). Returns ``(T_refined, retval)``,
    ``retval == -1`` on failure."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    points_tgt = np.zeros((depth_measured.shape[0], depth_measured.shape[1], 6), np.float32)
    points_tgt[:, :, :3] = get_xyz(depth_measured, fx, fy, cx, cy)
    points_tgt[:, :, 3:] = get_normal(depth_measured, fx, fy, cx, cy, refine=True)
    depth_valid = np.logical_and(depth_measured > depth_range_m[0], depth_measured < depth_range_m[1])
    depth_valid = np.logical_and(depth_valid, mask)
    points_tgt = points_tgt[depth_valid]

    points_src = np.zeros((depth_measured.shape[0], depth_measured.shape[1], 6), np.float32)
    points_src[:, :, :3] = get_xyz(depth_rendered, fx, fy, cx, cy)
    points_src[:, :, 3:] = get_normal(depth_rendered, fx, fy, cx, cy, refine=True)
    points_src = points_src[np.logical_and(depth_valid, depth_rendered > 0)]

    if len(points_tgt) < n_min_points or len(points_src) < n_min_points:
        log.debug("not enough points for ICP (%d measured, %d rendered)", len(points_tgt), len(points_src))
        return np.eye(4) * float("nan"), -1

    T = T_init.copy()
    centroid_shift = np.mean(points_tgt[:, :3], axis=0) - np.mean(points_src[:, :3], axis=0)
    T[:3, -1] += centroid_shift.reshape(-1)
    points_src[:, :3] += centroid_shift[None]

    icp = cv2.ppf_match_3d_ICP(n_iters, tolerence=tolerance, numLevels=4)
    retval, residual, pose = icp.registerModelToScene(points_src.reshape(-1, 6), points_tgt.reshape(-1, 6))
    T = pose @ T
    if residual > tolerance or residual < 0:
        retval = -1
    return T, retval


class IcpRefiner:
    """Refine a pose with depth: renders the model at the estimate and runs ICP.

    Args:
        model_path: object mesh (BOP ``.ply``, mm).
        width, height: image size.
        num_iters: ICP iterations.
        depth_range_m: measured depth accepted for ICP, metres.
        clip_planes_m: near/far planes of the renderer, metres.
    """

    def __init__(self, model_path: str | Path, width: int, height: int, num_iters: int = 100,
                 depth_range_m: tuple[float, float] = (0.2, 5.0),
                 clip_planes_m: tuple[float, float] = (0.3, 2.5), n_min_points: int = 1000) -> None:
        from itaca_model_train.models.zebra_pose._renderer import Renderer

        self.width, self.height = width, height
        self.num_iters = num_iters
        self.depth_range_m = depth_range_m
        self.n_min_points = n_min_points
        self.renderer = Renderer(width, height, 1)
        self.renderer.set_clip_planes(clip_planes_m[0] * 100.0, clip_planes_m[1] * 100.0)  # cm
        self.renderer.bind_model(0, str(model_path), _MODEL_SCALE)

    def render_depth_m(self, R: np.ndarray, t_mm: np.ndarray, K: np.ndarray) -> np.ndarray:
        """Depth of the model at pose ``(R, t)`` in metres (0 = background)."""
        self.renderer.set_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        depth_cm = self.renderer.render_depth(0, np.asarray(R, dtype=np.float64).reshape(3, 3),
                                              np.asarray(t_mm, dtype=np.float64).reshape(3) * _MODEL_SCALE)
        return depth_cm / 100.0

    def refine(self, R: np.ndarray, t_mm: np.ndarray, mask: np.ndarray, depth_mm: np.ndarray,
               K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Refined ``(R, t_mm (3, 1))``; the input pose is returned if ICP fails."""
        t_m = np.asarray(t_mm, dtype=np.float64).reshape(3) / 1000.0
        T_init = np.eye(4)
        T_init[:3, :3] = R
        T_init[:3, 3] = t_m
        rendered = self.render_depth_m(R, t_mm, K)
        T, retval = icp_refinement(depth_mm / 1000.0, rendered, mask, K, T_init, self.n_min_points, self.num_iters,
                                   self.depth_range_m)
        if retval == -1:
            T = T_init
        return T[:3, :3], (T[:3, 3] * 1000.0).reshape(3, 1)

    def close(self) -> None:
        self.renderer.close()
