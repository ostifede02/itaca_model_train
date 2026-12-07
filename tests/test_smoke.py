"""Each model trains for a few iterations on a real dataset, evaluates, exports and runs from ONNX.

Run with ``ITACA_TEST_DATASET=<itaca_data_gen dataset folder> pytest -m smoke`` (CPU is enough).
The runs are kept in ``$ITACA_TEST_RUNS`` (default: a temporary folder).
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pytest

from itaca_model_train.cli import main
from itaca_model_train.dataset import Dataset
from itaca_model_train.run import read_metrics, read_status

pytestmark = pytest.mark.smoke

SETTINGS = {
    "yolo26": ["epochs=2", "batch=2", "imgsz=320", "workers=0", "device=cpu"],
    "fcos": ["epochs=2", "batch=2", "min_size=240", "max_size=320", "workers=0", "device=cpu", "warmup_iterations=2"],
    "zebra_pose": ["iterations=4", "batch=2", "val_every=2", "val_max_instances=4", "workers=0", "log_every=1",
                   "device=cpu", "gt_workers=2"],
}


@pytest.fixture(scope="module")
def dataset():
    return Dataset(os.environ["ITACA_TEST_DATASET"])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = os.environ.get("ITACA_TEST_RUNS")
    return Path(root) if root else tmp_path_factory.mktemp("runs")


def _train(model, dataset, run_dir, extra=()):
    args = ["train", model, "--dataset", str(dataset.path), "--run-dir", str(run_dir)]
    for item in [*SETTINGS[model], *extra]:
        args += ["--set", item]
    assert main(args) == 0, read_status(run_dir)
    status = read_status(run_dir)
    assert status["state"] == "done" and status["progress"] == 1.0
    assert read_metrics(run_dir), "no metrics written"
    return json.loads((run_dir / "eval.json").read_text())


def _image(dataset):
    frame = next(dataset.frames(dataset.val_split))
    return frame, cv2.imread(str(frame.rgb_path))


def test_yolo26(dataset, runs):
    from itaca_model_train.inference import load_detector

    result = _train("yolo26", dataset, runs / "yolo26")
    assert 0.0 <= result["mAP50"] <= 1.0
    assert main(["export", str(runs / "yolo26")]) == 0
    detections = load_detector(runs / "yolo26" / "export", score_threshold=0.0).detect(_image(dataset)[1])
    assert all(d.obj_id in dataset.classes for d in detections)


def test_fcos_stop_resume_export(dataset, runs):
    from itaca_model_train.inference import load_detector

    run_dir = runs / "fcos"
    cmd = [sys.executable, "-m", "itaca_model_train.cli", "train", "fcos", "--dataset", str(dataset.path),
           "--run-dir", str(run_dir)]
    for item in SETTINGS["fcos"]:
        cmd += ["--set", item]
    proc = subprocess.Popen(cmd)
    for _ in range(1200):
        if (run_dir / "checkpoints" / "last.pt").exists():
            break
        time.sleep(0.5)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=600) in (0, 3)  # 0 if it finished before the signal arrived
    if read_status(run_dir)["state"] == "stopped":
        assert main(["train", "--resume", str(run_dir)]) == 0
    assert read_status(run_dir)["state"] == "done"
    result = json.loads((run_dir / "eval.json").read_text())
    assert 0.0 <= result["mAP50-95"] <= 1.0 and (run_dir / result["detections"]).exists()
    assert main(["export", str(run_dir)]) == 0
    detections = load_detector(run_dir / "export", score_threshold=0.0).detect(_image(dataset)[1])
    assert all(d.obj_id in dataset.classes for d in detections)


def test_zebra_pose(dataset, runs):
    from itaca_model_train.inference import load_detector
    from itaca_model_train.models.zebra_pose.inference.pipeline import PosePipeline

    result = _train("zebra_pose", dataset, runs / "zebra_pose")
    assert result["boxes"] == "ground truth" and set(result["per_object"]) == set(dataset.classes.values())
    fcos = runs / "fcos"
    if (fcos / f"detections_{dataset.val_split}.json").exists():  # evaluation with the fcos boxes
        spec = runs / "zebra_pose" / "run.yaml"
        spec.write_text(spec.read_text().replace("detection_run: ''", f"detection_run: {fcos}"))
        assert main(["eval", str(runs / "zebra_pose")]) == 0
        assert json.loads((runs / "zebra_pose" / "eval.json").read_text())["boxes"] == "fcos detections"
    assert main(["export", str(runs / "zebra_pose")]) == 0
    detector_dir = fcos / "export" if (fcos / "export").exists() else runs / "yolo26" / "export"
    pipeline = PosePipeline.from_export(runs / "zebra_pose" / "export", load_detector(detector_dir, 0.0))
    frame, image = _image(dataset)
    for pose in pipeline(image, frame.K):
        assert pose.R.shape == (3, 3) and pose.t_mm.shape == (3,)
