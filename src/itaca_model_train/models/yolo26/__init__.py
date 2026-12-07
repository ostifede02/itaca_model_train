"""YOLO26 object detection with the official Ultralytics package.

Training, resume, validation (mAP) and ONNX export are Ultralytics' own; this module converts
the dataset (:mod:`itaca_model_train.models.yolo_format`), maps the hyperparameters, streams the
per-epoch metrics into the run folder and turns a stop request into a resumable stop.

License note: Ultralytics YOLO is AGPL-3.0 (or an Ultralytics Enterprise License); that
applies to models trained and deployed with it.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from itaca_model_train.base import TrainConfig, TrainModel
from itaca_model_train.dataset import Dataset, cache_root
from itaca_model_train.models.yolo_format import class_ids, export_yolo
from itaca_model_train.run import Run

ULTRALYTICS_DIR = "checkpoints"  #: Ultralytics' run folder inside the run (weights/, results.csv, plots)


class Yolo26Config(TrainConfig):
    weights: Literal["yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"] = Field(
        "yolo26n.pt", description="COCO-pretrained starting weights (n = fastest, x = most accurate)")
    epochs: int = Field(100, ge=1, le=10000, description="training epochs")
    batch: int = Field(16, ge=1, le=512, description="images per batch")
    imgsz: int = Field(640, ge=64, le=2048, multiple_of=32, description="training and inference image size (px)")
    lr0: float = Field(0.01, gt=0, le=1, description="initial learning rate (SGD; Ultralytics picks the optimizer)")
    patience: int = Field(50, ge=0, le=10000, description="stop after this many epochs without improvement (0 = off)")
    min_visib_fract: float = Field(0.1, ge=0, le=1, description="ignore instances less visible than this")
    workers: int = Field(4, ge=0, le=64, description="data loader processes")
    device: str = Field("auto", description="auto, cpu, or CUDA device ids such as 0 or 0,1")
    seed: int = Field(0, ge=0, description="random seed")


def _ultralytics():
    # keep Ultralytics' settings (and its analytics opt-out) in our cache instead of the user's config
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_root() / "ultralytics"))
    import ultralytics
    from ultralytics import settings

    if settings.get("sync"):
        settings.update({"sync": False})
    return ultralytics


def _weights(name: str) -> Path:
    """COCO-pretrained weights, downloaded once into the cache."""
    from ultralytics.utils.downloads import attempt_download_asset

    path = cache_root() / "yolo26" / "weights" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return Path(attempt_download_asset(path))


def _device(device: str) -> str | None:
    return None if device == "auto" else device


class Yolo26(TrainModel):
    name = "yolo26"
    task = "detection"
    description = "YOLO26 object detector (Ultralytics), boxes of every object class"
    Config = Yolo26Config

    def prepare(self, dataset: Dataset, config: Yolo26Config) -> None:
        export_yolo(dataset, dataset.cache_dir("yolo"), config.min_visib_fract)

    def train(self, dataset: Dataset, config: Yolo26Config, run: Run, resume: bool) -> None:
        ultralytics = _ultralytics()
        weights_dir = run.dir / ULTRALYTICS_DIR / "weights"
        state = {"batches": 0}

        def on_train_epoch_start(trainer: Any) -> None:
            state["batches"] = 0

        def on_train_batch_end(trainer: Any) -> None:
            run.check_stop()  # raising keeps last.pt resumable (Ultralytics' own stop strips the optimizer)
            state["batches"] += 1
            nb = max(len(trainer.train_loader), 1)
            run.progress(trainer.epoch * nb + state["batches"], trainer.epochs * nb, epoch=trainer.epoch + 1,
                         epochs=trainer.epochs)

        def on_fit_epoch_end(trainer: Any) -> None:
            if trainer.epoch + 1 > trainer.epochs:  # Ultralytics' final evaluation calls this once more
                return
            losses = trainer.label_loss_items(trainer.tloss, prefix="train")
            values = {k.replace("(B)", "").replace("metrics/", ""): float(v)
                      for k, v in {**losses, **trainer.metrics}.items()}
            run.metrics("val", trainer.epoch + 1, values, epoch=trainer.epoch + 1)

        if resume and (weights_dir / "last.pt").exists():
            model = ultralytics.YOLO(str(weights_dir / "last.pt"))
            kwargs: dict[str, Any] = {"resume": True}
        else:
            model = ultralytics.YOLO(str(_weights(config.weights)))
            kwargs = {
                "data": str(dataset.cache_dir("yolo") / "data.yaml"), "epochs": config.epochs, "batch": config.batch,
                "imgsz": config.imgsz, "lr0": config.lr0, "patience": config.patience, "workers": config.workers,
                "device": _device(config.device), "seed": config.seed, "project": str(run.dir),
                "name": ULTRALYTICS_DIR, "exist_ok": True, "plots": True, "verbose": False,
            }
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(**kwargs)

    @staticmethod
    def _best(run: Run) -> Path:
        weights = run.dir / ULTRALYTICS_DIR / "weights"
        for name in ("best.pt", "last.pt"):
            if (weights / name).exists():
                return weights / name
        raise FileNotFoundError(f"no checkpoint in {weights}")

    def evaluate(self, dataset: Dataset, run: Run, split: str) -> dict[str, Any]:
        ultralytics = _ultralytics()
        config = Yolo26Config.model_validate(run.read_spec()["config"])
        data_yaml = export_yolo(dataset, dataset.cache_dir("yolo"), config.min_visib_fract)
        part = "train" if split == "train_pbr" else "val"
        result = ultralytics.YOLO(str(self._best(run))).val(
            data=str(data_yaml), split=part, imgsz=config.imgsz, batch=config.batch, device=_device(config.device),
            project=str(run.dir), name="eval", exist_ok=True, plots=False, verbose=False)
        names = dataset.classes
        ids = class_ids(dataset)
        return {
            "split": split, "mAP50": float(result.box.map50), "mAP50-95": float(result.box.map),
            "precision": float(result.box.mp), "recall": float(result.box.mr),
            "per_class_mAP50-95": {names[ids[int(c)]]: float(result.box.maps[c]) for c in result.box.ap_class_index},
        }

    def export(self, run: Run) -> Path:
        ultralytics = _ultralytics()
        spec = run.read_spec()
        config = Yolo26Config.model_validate(spec["config"])
        dataset = Dataset(spec["dataset"])
        out = run.dir / "export"
        out.mkdir(exist_ok=True)
        # nms=False selects YOLO26's NMS-free one-to-one head: the graph outputs the final detections
        onnx_path = Path(ultralytics.YOLO(str(self._best(run))).export(format="onnx", imgsz=config.imgsz, nms=False,
                                                                         simplify=True, device="cpu"))
        shutil.move(onnx_path, out / "model.onnx")
        ids = class_ids(dataset)
        (out / "model.json").write_text(json.dumps({
            "model": self.name, "task": self.task, "input": {"shape": [1, 3, config.imgsz, config.imgsz],
                                                           "format": "RGB float 0..1, letterboxed"},
            "output": "(1, 300, 6): x1, y1, x2, y2, score, class index (NMS-free, input pixel coordinates)",
            "classes": [{"index": i, "obj_id": obj_id, "name": dataset.classes[obj_id]}
                        for i, obj_id in enumerate(ids)],
        }, indent=1))
        return out
