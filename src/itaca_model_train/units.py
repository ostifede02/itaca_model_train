"""Unit conversions. The single place where units change.

Conventions of the package:

* poses and model points: **millimetres** (BOP), ``x_cam = R @ x_model + t``;
* depth images: converted to millimetres with the BOP ``depth_scale`` (raw * scale = mm),
  or, for a RealSense camera, with the device depth unit (metres per raw unit);
* :class:`~itaca_model_train.models.zebra_pose.inference.pipeline.PoseResult` reports ``t`` in metres
  (``t_m``) and millimetres (``t_mm``).
"""

from __future__ import annotations

import numpy as np

MM_PER_M = 1000.0

#: working range of the Intel RealSense D405 (metres)
D405_MIN_DEPTH_M = 0.07
D405_MAX_DEPTH_M = 0.50


def mm_to_m(value: np.ndarray | float) -> np.ndarray | float:
    return value / MM_PER_M


def depth_to_mm(depth_raw: np.ndarray, depth_scale: float = 1.0) -> np.ndarray:
    """BOP depth image (uint16) to float64 millimetres: ``raw * depth_scale``."""
    return depth_raw.astype(np.float64) * depth_scale


def realsense_depth_to_mm(depth_raw: np.ndarray, depth_units_m: float) -> np.ndarray:
    """RealSense depth frame (uint16) to float64 millimetres (``depth_units_m`` metres per unit)."""
    return depth_raw.astype(np.float64) * (depth_units_m * MM_PER_M)


def outside_range(distance_m: float, min_m: float = D405_MIN_DEPTH_M, max_m: float = D405_MAX_DEPTH_M) -> bool:
    """True if a distance is outside the camera's specified working range."""
    return not (min_m <= distance_m <= max_m)
