"""Pose-error metrics as computed by the original ``test.py``.

* ADD / ADI (ADD-S) in mm, the formulas of ``bop_toolkit_lib.pose_error``;
* "ADD(-S) 0.1d": an instance passes if the error is below 10% of the model diameter;
* the threshold AUC of the original (fraction of the 10 thresholds 10..100 mm passed);
* the PoseCNN AUC (max 0.1 m).

A failed estimate counts as an error of 10000 mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

FAILED_ERROR = 10000.0


def _transform(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return points @ np.asarray(R).T + np.asarray(t).reshape(1, 3)


def add_error(R_est: np.ndarray, t_est: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray, points: np.ndarray) -> float:
    """Average distance between corresponding model points (mm)."""
    return float(np.linalg.norm(_transform(points, R_est, t_est) - _transform(points, R_gt, t_gt), axis=1).mean())


def adi_error(R_est: np.ndarray, t_est: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray, points: np.ndarray) -> float:
    """Average distance from each GT-posed point to the closest estimated-posed point (ADD-S, mm)."""
    distances, _ = cKDTree(_transform(points, R_est, t_est)).query(_transform(points, R_gt, t_gt), k=1)
    return float(distances.mean())


def threshold_auc(error: float) -> float:
    """Fraction of the thresholds 10, 20, ..., 100 mm that ``error`` is below."""
    return float(sum(error < t for t in np.linspace(10, 100, num=10)) / 10)


def auc_posecnn(errors_m: np.ndarray, max_threshold: float = 0.1) -> float:
    """Area under the accuracy-threshold curve up to ``max_threshold`` metres (PoseCNN), in [0, 1]."""
    d = np.sort(np.asarray(errors_m, dtype=np.float64))
    d[d > max_threshold] = np.inf
    accuracy = np.cumsum(np.ones(d.shape[0])) / d.shape[0]
    finite = np.isfinite(d)
    d, accuracy = d[finite], accuracy[finite]
    if finite.sum() == 0:
        return float("nan")
    mrec = np.concatenate(([0], d, [max_threshold]))
    mpre = np.concatenate(([0], accuracy, [accuracy[-1]]))
    for i in np.arange(1, len(mpre)):
        mpre[i] = max(mpre[i], mpre[i - 1])
    ids = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(((mrec[ids] - mrec[ids - 1]) * mpre[ids]).sum() / max_threshold)


@dataclass
class ObjectScores:
    """Accumulates per-instance errors of one object (main metric ADD or ADI, plus the other one)."""

    diameter: float
    symmetric: bool
    main_errors: list[float] = field(default_factory=list)
    supp_errors: list[float] = field(default_factory=list)

    @property
    def main_metric(self) -> str:
        return "ADI" if self.symmetric else "ADD"

    @property
    def supp_metric(self) -> str:
        return "ADD" if self.symmetric else "ADI"

    def add(self, R_est: np.ndarray, t_est: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray, points: np.ndarray,
            success: bool) -> tuple[float, float]:
        """Record one instance and return ``(main_error, supp_error)``."""
        main = supp = FAILED_ERROR
        if success:
            add = add_error(R_est, t_est, R_gt, t_gt, points)
            adi = adi_error(R_est, t_est, R_gt, t_gt, points)
            main, supp = (adi, add) if self.symmetric else (add, adi)
            main = FAILED_ERROR if np.isnan(main) else main
            supp = FAILED_ERROR if np.isnan(supp) else supp
        self.main_errors.append(main)
        self.supp_errors.append(supp)
        return main, supp

    def summary(self) -> dict[str, float]:
        """Same quantities as printed by the original ``test.py``."""
        out: dict[str, float] = {}
        for name, errors in ((self.main_metric, self.main_errors), (self.supp_metric, self.supp_errors)):
            e = np.asarray(errors, dtype=np.float64)
            out[f"{name}_0.1d"] = float(np.mean(e < self.diameter * 0.1)) if len(e) else float("nan")
            out[f"AUC_{name}"] = float(np.mean([threshold_auc(x) for x in e])) if len(e) else float("nan")
            out[f"AUC_posecnn_{name}"] = auc_posecnn(e / 1000.0) if len(e) else float("nan")
        out["num_instances"] = len(self.main_errors)
        return out
