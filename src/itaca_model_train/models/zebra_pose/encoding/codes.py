"""Hierarchical surface codes: colour <-> class id <-> code bits, and the 3D correspondence table.

Refactored from ``binary_code_helper/class_id_encoder_decoder.py``,
``binary_code_helper/generate_new_dict.py`` and ``load_dict_class_id_3D_points``. The
results are identical; the loops are vectorised.

Conventions (unchanged from the original):

* GT code images are stored as 8-bit BGR images where the class id is
  ``R + (G << 8) + (B << 16)``.
* Code bit ``i`` (0-based) is the digit of weight ``base ** (length - 1 - i)``: bit 0 is
  the coarsest level of the hierarchy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def bgr_to_class_id(image_bgr: np.ndarray) -> np.ndarray:
    """Class id image (int64) from a BGR GT code image (as read by ``cv2.imread``)."""
    image = image_bgr.astype(np.int64)
    return (image[:, :, 0] << 16) + (image[:, :, 1] << 8) + image[:, :, 2]


def class_id_to_code_bits(class_id: np.ndarray, base: int = 2, length: int = 16) -> np.ndarray:
    """Split a class id image ``(H, W)`` into ``(H, W, length)`` float64 digits in base ``base``."""
    if base & (base - 1):
        raise ValueError("base must be a power of two")
    bits_per_digit = int(math.log2(base))
    ids = class_id.astype(np.int64)
    shifts = bits_per_digit * np.arange(length - 1, -1, -1)
    digits = (ids[..., None] >> shifts) & (base - 1)
    return digits.astype(np.float64)


def code_bits_to_class_id(code_bits: np.ndarray, base: int = 2) -> np.ndarray:
    """Class id image from ``(H, W, length)`` digits (inverse of :func:`class_id_to_code_bits`)."""
    length = code_bits.shape[-1]
    weights = np.asarray([base ** (length - 1 - i) for i in range(length)], dtype=np.int64)
    return (code_bits.astype(np.int64) * weights).sum(axis=-1)


@dataclass
class CorrespondenceTable:
    """Mapping class id -> 3D point (model units, mm) of the surface region with that code.

    Attributes:
        points: ``(num_classes, 3)`` float64, NaN for classes without surface.
        divisions_per_level: radix of the code (2 for the binary code).
        code_length: number of hierarchy levels (16).
    """

    points: np.ndarray
    divisions_per_level: int
    code_length: int

    @property
    def num_classes(self) -> int:
        return self.points.shape[0]

    @classmethod
    def load(cls, path: str | Path) -> CorrespondenceTable:
        """Read a ``Class_CorresPoint*.txt`` file written by the surface encoder."""
        with open(path) as f:
            header = f.readline().split()
            num_classes, divisions, iterations = (int(float(v)) for v in header[:3])
            points = np.full((num_classes, 3), np.nan)
            for line in f:
                fields = line.split()
                if len(fields) != 4:
                    continue
                points[int(float(fields[0]))] = [float(fields[1]), float(fields[2]), float(fields[3])]
        return cls(points, divisions, iterations)

    def coarsened(self, ignore_bits: int) -> CorrespondenceTable:
        """Table for codes with the last ``ignore_bits`` levels dropped.

        Each coarse class gets the mean of its children (NaN if any child is empty),
        summed in the same order as the original ``generate_new_corres_dict``.
        """
        if ignore_bits == 0:
            return self
        if self.divisions_per_level != 2:
            raise ValueError("ignoring bits is only supported for binary codes")
        group = 2**ignore_bits
        children = self.points.reshape(-1, group, 3)
        total = np.zeros((children.shape[0], 3))
        for j in range(group):
            total = total + children[:, j]
        return CorrespondenceTable(total / group, 2, self.code_length - ignore_bits)
