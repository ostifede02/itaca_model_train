import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("ITACA_TEST_DATASET"):
        return
    skip = pytest.mark.skip(reason="set ITACA_TEST_DATASET to a dataset made by itaca_data_gen")
    for item in items:
        if "smoke" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _cache(tmp_path_factory, monkeypatch):
    if not os.environ.get("ITACA_TEST_DATASET"):  # smoke tests reuse the real cache (downloads, prepared data)
        monkeypatch.setenv("ITACA_TRAIN_CACHE", str(tmp_path_factory.mktemp("cache")))


def make_dataset(root: Path, scenes: int = 2, images: int = 2, size: tuple[int, int] = (64, 48)) -> Path:
    """A minimal valid itaca_data_gen dataset: one cube (obj 1, "cube"), random images, one instance each."""
    import trimesh

    path = root / "mini"
    models = path / "models"
    models.mkdir(parents=True)
    trimesh.creation.box((40, 40, 40)).export(models / "obj_000001.ply")
    (models / "models_info.json").write_text(json.dumps({"1": {"diameter": 69.3, "min_x": -20, "min_y": -20,
                                                               "min_z": -20, "size_x": 40, "size_y": 40,
                                                               "size_z": 40}}))
    w, h = size
    rng = np.random.default_rng(0)
    for split, first in (("train_pbr", 0), ("val_pbr", scenes)):
        for scene in range(first, first + scenes):
            sdir = path / split / f"{scene:06d}"
            for sub in ("rgb", "depth", "mask", "mask_visib"):
                (sdir / sub).mkdir(parents=True)
            cams, gts, infos = {}, {}, {}
            for im in range(images):
                cv2.imwrite(str(sdir / "rgb" / f"{im:06d}.png"), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
                cv2.imwrite(str(sdir / "depth" / f"{im:06d}.png"), np.full((h, w), 5000, np.uint16))
                mask = np.zeros((h, w), np.uint8)
                mask[10:30, 12:40] = 255
                for sub in ("mask", "mask_visib"):
                    cv2.imwrite(str(sdir / sub / f"{im:06d}_000000.png"), mask)
                cams[str(im)] = {"cam_K": [50, 0, w / 2, 0, 50, h / 2, 0, 0, 1], "depth_scale": 0.1}
                gts[str(im)] = [{"obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [0, 0, 500]}]
                infos[str(im)] = [{"bbox_obj": [12, 10, 28, 20], "bbox_visib": [12, 10, 28, 20], "px_count_all": 560,
                                   "px_count_visib": 560, "visib_fract": 1.0 if im else 0.05}]
            for name, data in (("scene_camera", cams), ("scene_gt", gts), ("scene_gt_info", infos)):
                (sdir / f"{name}.json").write_text(json.dumps(data))
    (path / "dataset_info.json").write_text(json.dumps({
        "format": "bop", "format_version": 1, "name": "mini", "classes": {"1": "cube"},
        "splits": {"train_pbr": scenes * images, "val_pbr": scenes * images}, "masks": True}))
    return path


@pytest.fixture
def mini_dataset(tmp_path):
    return make_dataset(tmp_path)
