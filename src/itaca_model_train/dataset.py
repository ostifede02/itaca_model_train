"""Datasets made by itaca_data_gen: BOP folders with ``dataset_info.json`` (format version 1).

This module is the training side of the contract in itaca_data_gen's ``docs/dataset_format.md``:
it reads the folder (never writes to it) and gives the models what they share: classes, splits,
images and annotations. Model-specific derived data (YOLO labels, surface-code GT, ...) goes to
:func:`cache_dir`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

FORMAT = "bop"
FORMAT_VERSION = 1
TRAIN_SPLIT = "train_pbr"
VAL_SPLIT = "val_pbr"


class DatasetError(ValueError):
    """The folder is not a usable itaca_data_gen dataset."""


def cache_root() -> Path:
    """``$ITACA_TRAIN_CACHE`` or ``~/.cache/itaca_model_train``: downloads and derived data."""
    root = os.environ.get("ITACA_TRAIN_CACHE")
    return Path(root).expanduser() if root else Path.home() / ".cache" / "itaca_model_train"


@dataclass(frozen=True)
class Annotation:
    """One object instance in one image (BOP ``scene_gt`` + ``scene_gt_info``)."""

    obj_id: int
    gt_index: int
    R: np.ndarray  #: (3, 3) model to camera
    t: np.ndarray  #: (3,) mm
    bbox_visib: tuple[int, int, int, int]  #: x, y, w, h in pixels
    visib_fract: float


@dataclass(frozen=True)
class Frame:
    """One image of a split with its camera and annotations."""

    split: str
    scene_id: int
    im_id: int
    rgb_path: Path
    depth_path: Path
    K: np.ndarray
    depth_scale: float
    annotations: tuple[Annotation, ...]

    @property
    def key(self) -> str:
        """``"<scene>/<im>"``, the image key of detection files."""
        return f"{self.scene_id}/{self.im_id}"


class Dataset:
    """A read-only itaca_data_gen BOP dataset folder."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        info_file = self.path / "dataset_info.json"
        if not info_file.is_file():
            raise DatasetError(f"{self.path} is not an itaca_data_gen dataset (no dataset_info.json)")
        self.info = json.loads(info_file.read_text())
        if self.info.get("format") != FORMAT or self.info.get("format_version") != FORMAT_VERSION:
            raise DatasetError(f"unsupported dataset format {self.info.get('format')!r} version "
                               f"{self.info.get('format_version')!r} (expected {FORMAT!r} {FORMAT_VERSION})")
        if not (self.path / TRAIN_SPLIT).is_dir():
            raise DatasetError(f"{self.path} has no {TRAIN_SPLIT}/ split")

    @property
    def name(self) -> str:
        return str(self.info.get("name") or self.path.name)

    @cached_property
    def classes(self) -> dict[int, str]:
        """``obj_id -> class name``, sorted by id."""
        return {int(k): v for k, v in sorted(self.info["classes"].items(), key=lambda kv: int(kv[0]))}

    @property
    def has_masks(self) -> bool:
        return bool(self.info.get("masks"))

    @property
    def splits(self) -> list[str]:
        return [s for s in (TRAIN_SPLIT, VAL_SPLIT) if (self.path / s).is_dir()]

    @property
    def val_split(self) -> str:
        """The validation split, or the training split when the dataset has none."""
        return VAL_SPLIT if VAL_SPLIT in self.splits else TRAIN_SPLIT

    def model_path(self, obj_id: int) -> Path:
        return self.path / "models" / f"obj_{obj_id:06d}.ply"

    @cached_property
    def models_info(self) -> dict[int, dict]:
        return {int(k): v for k, v in json.loads((self.path / "models" / "models_info.json").read_text()).items()}

    def scene_dirs(self, split: str) -> list[Path]:
        split_dir = self.path / split
        return sorted(d for d in split_dir.iterdir() if (d / "scene_gt.json").is_file()) if split_dir.is_dir() else []

    def frames(self, split: str) -> Iterator[Frame]:
        """All images of a split in (scene, image) order."""
        for scene_dir in self.scene_dirs(split):
            cameras = json.loads((scene_dir / "scene_camera.json").read_text())
            gts = json.loads((scene_dir / "scene_gt.json").read_text())
            infos = json.loads((scene_dir / "scene_gt_info.json").read_text())
            for im_key in sorted(gts, key=int):
                im_id = int(im_key)
                rgb = scene_dir / "rgb" / f"{im_id:06d}.png"
                if not rgb.exists():
                    rgb = rgb.with_suffix(".jpg")
                annotations = tuple(
                    Annotation(int(gt["obj_id"]), i, np.asarray(gt["cam_R_m2c"], np.float64).reshape(3, 3),
                               np.asarray(gt["cam_t_m2c"], np.float64).reshape(3),
                               tuple(int(v) for v in info["bbox_visib"]), float(info["visib_fract"]))
                    for i, (gt, info) in enumerate(zip(gts[im_key], infos[im_key], strict=True)))
                camera = cameras[im_key]
                yield Frame(split, int(scene_dir.name), im_id, rgb, scene_dir / "depth" / f"{im_id:06d}.png",
                            np.asarray(camera["cam_K"], np.float64).reshape(3, 3),
                            float(camera.get("depth_scale", 1.0)), annotations)

    def cache_dir(self, model: str) -> Path:
        """Folder for ``model``'s data derived from this dataset (keyed by the dataset path)."""
        key = hashlib.sha1(str(self.path).encode()).hexdigest()[:12]
        return cache_root() / model / f"{self.path.name}-{key}"
