import json

import numpy as np
import pytest

from itaca_model_train.dataset import Dataset, DatasetError
from itaca_model_train.models.yolo_format import export_yolo


def test_reads_contract(mini_dataset):
    ds = Dataset(mini_dataset)
    assert ds.name == "mini" and ds.classes == {1: "cube"} and ds.has_masks
    assert ds.splits == ["train_pbr", "val_pbr"] and ds.val_split == "val_pbr"
    frames = list(ds.frames("train_pbr"))
    assert len(frames) == 4 and frames[0].key == "0/0"
    a = frames[1].annotations[0]
    assert a.obj_id == 1 and a.bbox_visib == (12, 10, 28, 20) and np.allclose(a.t, [0, 0, 500])
    assert ds.cache_dir("x") != Dataset(mini_dataset).cache_dir("y")


def test_refuses_other_versions(mini_dataset, tmp_path):
    info = json.loads((mini_dataset / "dataset_info.json").read_text())
    (mini_dataset / "dataset_info.json").write_text(json.dumps(info | {"format_version": 2}))
    with pytest.raises(DatasetError, match="version"):
        Dataset(mini_dataset)
    with pytest.raises(DatasetError, match="dataset_info.json"):
        Dataset(tmp_path)


def test_yolo_export(mini_dataset, tmp_path):
    ds = Dataset(mini_dataset)
    data_yaml = export_yolo(ds, tmp_path / "yolo", min_visib_fract=0.1)
    labels = sorted((tmp_path / "yolo" / "labels" / "train").glob("*.txt"))
    images = sorted((tmp_path / "yolo" / "images" / "train").iterdir())
    assert len(labels) == len(images) == 4
    # image 0 of each scene is 5% visible: no label; image 1 has the box
    assert labels[0].read_text() == ""
    cls, xc, yc, w, h = labels[1].read_text().split()
    assert cls == "0" and np.allclose([float(xc), float(yc), float(w), float(h)],
                                      [26 / 64, 20 / 48, 28 / 64, 20 / 48], atol=1e-6)
    assert export_yolo(ds, tmp_path / "yolo", 0.1) == data_yaml  # cached
    assert "cube" in data_yaml.read_text()
