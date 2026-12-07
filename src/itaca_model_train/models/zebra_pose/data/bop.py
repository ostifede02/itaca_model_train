"""BOP instances of one object, for training and evaluation (from ``tools_for_BOP/bop_io.py``, Pix2Pose).

The dataset folder is read-only; the derived data of zebra_pose (``models_GT_color/`` and
``<split>_GT[_v2]/``) lives in a separate ``derived`` folder (the dataset cache).
Scenes are visited in sorted order; each instance is a :class:`BopInstance`; the depth scale of
each image is kept so depth converts to millimetres exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BopInstance:
    """One annotated object instance in one image."""

    scene_id: int
    im_id: int
    obj_id: int
    rgb_path: Path
    depth_path: Path
    K: np.ndarray
    depth_scale: float
    gt_index: int
    R: np.ndarray
    t: np.ndarray  #: mm, (3,)
    bbox_visib: np.ndarray
    visib_fract: float
    mask_path: Path
    mask_visib_path: Path


@dataclass
class BopDataset:
    """A BOP dataset folder and the folder of its zebra_pose derived data."""

    path: Path
    derived: Path
    models_info: dict[int, dict] = field(init=False)

    def __post_init__(self) -> None:
        self.path, self.derived = Path(self.path), Path(self.derived)
        with open(self.models_dir / "models_info.json") as f:
            self.models_info = {int(k): v for k, v in json.load(f).items()}

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def models_dir(self) -> Path:
        return self.path / "models"

    @property
    def object_ids(self) -> list[int]:
        """Ids with a model file, sorted."""
        return sorted(i for i in self.models_info if self.model_path(i).exists())

    def model_path(self, obj_id: int) -> Path:
        return self.models_dir / f"obj_{obj_id:06d}.ply"

    def diameter(self, obj_id: int) -> float:
        return float(self.models_info[obj_id]["diameter"])

    def gt_folder(self, split: str, symmetry_aware: bool = False) -> Path:
        """Folder of the rendered code images of a split (``<split>_GT`` or ``<split>_GT_v2``)."""
        return self.derived / f"{split}_GT{'_v2' if symmetry_aware else ''}"

    @property
    def colored_models_dir(self) -> Path:
        return self.derived / "models_GT_color"

    def correspondence_table_path(self, obj_id: int) -> Path:
        return self.colored_models_dir / f"Class_CorresPoint{obj_id:06d}.txt"

    def scene_dirs(self, split: str) -> list[Path]:
        split_dir = self.path / split
        if not split_dir.is_dir():
            return []
        return sorted(d for d in split_dir.iterdir() if (d / "scene_camera.json").exists())

    def object_instances(self, split: str, obj_id: int, visib_threshold: float = 0.1) -> list[BopInstance]:
        """All GT instances of ``obj_id`` in a split with ``visib_fract > visib_threshold``,
        in (scene, image, GT index) order as ``bop_io.get_dataset``."""
        instances = []
        for scene_dir in self.scene_dirs(split):
            cameras = _load_json(scene_dir / "scene_camera.json")
            scene_gt = _load_json(scene_dir / "scene_gt.json")
            scene_gt_info = _load_json(scene_dir / "scene_gt_info.json")
            for im_key in sorted(cameras, key=int):
                for gt_index, gt in enumerate(scene_gt[im_key]):
                    info = scene_gt_info[im_key][gt_index]
                    if int(gt["obj_id"]) != obj_id or not info["visib_fract"] > visib_threshold:
                        continue
                    instances.append(_instance(scene_dir, int(im_key), obj_id, cameras[im_key], gt_index, gt, info))
        return instances


def _instance(scene_dir: Path, im_id: int, obj_id: int, camera: dict, gt_index: int, gt: dict,
              info: dict) -> BopInstance:
    rgb = scene_dir / "rgb" / f"{im_id:06d}.png"
    if not rgb.exists() and rgb.with_suffix(".jpg").exists():
        rgb = rgb.with_suffix(".jpg")
    name = f"{im_id:06d}_{gt_index:06d}.png"
    return BopInstance(
        scene_id=int(scene_dir.name), im_id=im_id, obj_id=obj_id, rgb_path=rgb,
        depth_path=scene_dir / "depth" / f"{im_id:06d}.png",
        K=np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3),
        depth_scale=float(camera.get("depth_scale", 1.0)), gt_index=gt_index,
        R=np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
        t=np.asarray(gt["cam_t_m2c"], dtype=np.float64).reshape(3),
        bbox_visib=np.asarray(info["bbox_visib"]), visib_fract=float(info["visib_fract"]),
        mask_path=scene_dir / "mask" / name, mask_visib_path=scene_dir / "mask_visib" / name)


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def symmetric_objects(models_info: dict[int, dict]) -> set[int]:
    """Objects evaluated with ADI (ADD-S): those with symmetries in ``models_info.json``."""
    return {k for k, v in models_info.items() if v.get("symmetries_discrete") or v.get("symmetries_continuous")}
