"""Conversion of a dataset to the YOLO detection layout (images + ``cls xc yc w h`` labels).

Images are symlinked; the labels use ``bbox_visib`` of every instance whose visible fraction
is at least ``min_visib_fract``. Class indices are the dataset's object ids in sorted order.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import yaml
from PIL import Image

from itaca_model_train.dataset import TRAIN_SPLIT, Dataset

LAYOUT_VERSION = 1


def class_ids(dataset: Dataset) -> list[int]:
    """Object id of each YOLO class index."""
    return list(dataset.classes)


def export_yolo(dataset: Dataset, out_dir: Path, min_visib_fract: float) -> Path:
    """Write (or reuse) the YOLO layout of ``dataset`` in ``out_dir``; return the data YAML."""
    data_yaml = out_dir / "data.yaml"
    stamp = {"layout": LAYOUT_VERSION, "dataset": str(dataset.path), "min_visib_fract": min_visib_fract,
             "info": dataset.info}
    stamp_file = out_dir / "source.json"
    if data_yaml.exists() and stamp_file.exists() and json.loads(stamp_file.read_text()) == stamp:
        return data_yaml
    ids = class_ids(dataset)
    index = {obj_id: i for i, obj_id in enumerate(ids)}
    parts = {"train": TRAIN_SPLIT, "val": dataset.val_split}
    for part, split in parts.items():
        images, labels = out_dir / "images" / part, out_dir / "labels" / part
        for folder in (images, labels):
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.iterdir():
                old.unlink()
        for frame in dataset.frames(split):
            stem = f"{frame.scene_id:06d}_{frame.im_id:06d}"
            link = images / f"{stem}{frame.rgb_path.suffix}"
            os.symlink(frame.rgb_path, link)
            with Image.open(frame.rgb_path) as im:
                width, height = im.size
            lines = []
            for a in frame.annotations:
                x, y, w, h = a.bbox_visib
                if a.visib_fract < min_visib_fract or w <= 0 or h <= 0 or a.obj_id not in index:
                    continue
                lines.append(f"{index[a.obj_id]} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} "
                             f"{w / width:.6f} {h / height:.6f}")
            (labels / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    with open(data_yaml, "w") as f:
        yaml.safe_dump({"path": str(out_dir), "train": "images/train", "val": "images/val",
                        "names": {i: dataset.classes[obj_id] for i, obj_id in enumerate(ids)}}, f, sort_keys=False)
    stamp_file.write_text(json.dumps(stamp))
    return data_yaml
