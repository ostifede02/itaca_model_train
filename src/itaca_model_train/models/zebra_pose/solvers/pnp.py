"""2D-3D correspondences from predicted codes, and pose from Progressive-X (or OpenCV RANSAC).

Refactored from ``binary_code_helper/CNN_output_to_pose.py``. Behaviour is identical,
including these quirks of the original, kept on purpose:

* a pixel whose code points to an empty class (NaN in the table) is still used, with
  the 3D point ``(0, 0, 0)``;
* crop pixels are mapped to the image with integer truncation;
* at least 6 correspondences are required.

On failure ``R`` and ``t`` are zero arrays (the original returned empty lists).
The OpenCV EPnP-RANSAC branch was dead code in the original (``if True:``); it is kept
as an option, ``solver="opencv_ransac"``.

Removed: the default LineMOD intrinsics used when no ``K`` was given (the camera matrix
is now always required).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from itaca_model_train.models.zebra_pose.data.crop import crop_to_image_coordinates
from itaca_model_train.models.zebra_pose.encoding.codes import CorrespondenceTable, code_bits_to_class_id

PnPSolver = Literal["progressive_x", "opencv_ransac"]


@dataclass(frozen=True)
class ProgressiveXParams:
    """Arguments of ``pyprogressivex.find6DPoses`` (defaults from the paper code)."""

    threshold: float = 2.0
    neighborhood_ball_radius: float = 20.0
    spatial_coherence_weight: float = 0.1
    maximum_tanimoto_similarity: float = 0.9
    max_iters: int = 400
    minimum_point_number: int = 6
    maximum_model_number: int = 1


@dataclass
class PnPResult:
    """Pose in model units (mm): ``x_cam = R @ x_model + t``."""

    R: np.ndarray
    t: np.ndarray
    success: bool
    num_correspondences: int


def build_correspondences(mask: np.ndarray, code_bits: np.ndarray, table: CorrespondenceTable,
                          base: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Correspondences for all mask pixels in the crop.

    Args:
        mask: ``(h, w)`` predicted visible mask (non-zero = object).
        code_bits: ``(h, w, L)`` predicted code digits.
        table: correspondence table matching ``L`` levels.

    Returns:
        ``points_2d`` ``(N, 2)`` integer ``(x, y)`` crop pixels and ``points_3d`` ``(N, 3)``.
    """
    rows, cols = mask.nonzero()
    points_2d = np.concatenate((cols.reshape(-1, 1), rows.reshape(-1, 1)), 1)
    class_ids = code_bits_to_class_id(code_bits[rows, cols][:, None, :], base)[:, 0]
    points_3d = table.points[class_ids]
    points_3d = np.where(np.isnan(points_3d).any(axis=1, keepdims=True), 0.0, points_3d)
    return points_2d, points_3d


def solve_pose(points_2d: np.ndarray, points_3d: np.ndarray, K: np.ndarray, solver: PnPSolver = "progressive_x",
               params: ProgressiveXParams | None = None) -> PnPResult:
    """Estimate the pose from image points ``(N, 2)`` and model points ``(N, 3)``."""
    n = len(points_2d)
    failure = PnPResult(np.zeros((3, 3)), np.zeros((3, 1)), False, n)
    if n < 6:
        return failure
    coord_2d = np.ascontiguousarray(points_2d.astype(np.float32)).astype(np.float64)
    coord_3d = np.ascontiguousarray(points_3d.astype(np.float32)).astype(np.float64)
    K = np.ascontiguousarray(K).astype(np.float64)
    if solver == "progressive_x":
        import pyprogressivex

        p = params or ProgressiveXParams()
        poses, _labels = pyprogressivex.find6DPoses(
            x1y1=coord_2d, x2y2z2=coord_3d, K=K, threshold=p.threshold,
            neighborhood_ball_radius=p.neighborhood_ball_radius,
            spatial_coherence_weight=p.spatial_coherence_weight,
            maximum_tanimoto_similarity=p.maximum_tanimoto_similarity, max_iters=p.max_iters,
            minimum_point_number=p.minimum_point_number, maximum_model_number=p.maximum_model_number)
        if poses.shape[0] == 0:
            return failure
        return PnPResult(poses[0:3, :3], poses[0:3, 3].reshape((3, 1)), True, n)
    if solver == "opencv_ransac":
        import cv2

        ok, rvec, tvec, _inliers = cv2.solvePnPRansac(points_3d.astype(np.float32), points_2d.astype(np.float32), K,
                                                      distCoeffs=None, reprojectionError=2, iterationsCount=150,
                                                      flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return failure
        R, _ = cv2.Rodrigues(rvec)
        return PnPResult(R, tvec.reshape((3, 1)), True, n)
    raise ValueError(f"unknown PnP solver {solver!r}")


def pose_from_network_output(mask: np.ndarray, code_bits: np.ndarray, bbox: np.ndarray, crop_size: int,
                             table: CorrespondenceTable, K: np.ndarray, base: int = 2,
                             solver: PnPSolver = "progressive_x",
                             params: ProgressiveXParams | None = None) -> PnPResult:
    """``CNN_outputs_to_object_pose``: decode codes, map pixels to the image, solve PnP.

    ``bbox`` is the final crop box (see :func:`itaca_model_train.models.zebra_pose.data.crop.final_bbox`) and
    ``crop_size`` the size of the network output (128).
    """
    if not mask.any():
        return PnPResult(np.zeros((3, 3)), np.zeros((3, 1)), False, 0)
    points_2d, points_3d = build_correspondences(mask, code_bits, table, base)
    image_points = crop_to_image_coordinates(points_2d, bbox, crop_size)
    return solve_pose(image_points, points_3d, K, solver, params)
