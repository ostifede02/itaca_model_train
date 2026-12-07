"""FCOS object detection (torchvision ``fcos_resnet50_fpn``).

Why FCOS: zebra_pose estimates poses inside detection boxes, and its published results use the
FCOS detections of GDR-Net. FCOS is anchor-free, one-stage, and in torchvision (BSD licence), so it
trains with plain PyTorch and exports to ONNX without extra dependencies.

The class label of a box is the object id; ``evaluate`` writes the detections of the evaluated
split in the GDR-Net format read by zebra_pose (``detections_<split>.json``).
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from itaca_model_train.base import TrainConfig, TrainModel
from itaca_model_train.dataset import Dataset, Frame
from itaca_model_train.run import Run

log = logging.getLogger(__name__)


class FcosConfig(TrainConfig):
    pretrained: Literal["coco", "imagenet", "none"] = Field(
        "coco", description="start from COCO detection weights, an ImageNet backbone, or nothing")
    epochs: int = Field(20, ge=1, le=10000, description="training epochs")
    batch: int = Field(4, ge=1, le=256, description="images per batch")
    lr: float = Field(0.005, gt=0, le=1, description="SGD learning rate (momentum 0.9, weight decay 1e-4)")
    warmup_iterations: int = Field(500, ge=0, description="linear learning-rate warm-up")
    min_size: int = Field(640, ge=128, le=2048, description="shorter image side the network sees (px)")
    max_size: int = Field(1066, ge=128, le=4096, description="longest image side the network sees (px)")
    hflip: float = Field(0.5, ge=0, le=1, description="probability of a horizontal flip")
    min_visib_fract: float = Field(0.1, ge=0, le=1, description="ignore instances less visible than this")
    score_threshold: float = Field(0.05, ge=0, le=1, description="minimum score of kept detections")
    workers: int = Field(2, ge=0, le=64, description="data loader processes")
    device: str = Field("auto", description="auto, cpu or cuda[:index]")
    seed: int = Field(0, ge=0, description="random seed")


# ---------------------------------------------------------------------------- data
def _boxes(frame: Frame, min_visib: float) -> tuple[np.ndarray, np.ndarray]:
    boxes, labels = [], []
    for a in frame.annotations:
        x, y, w, h = a.bbox_visib
        if a.visib_fract >= min_visib and w >= 1 and h >= 1:
            boxes.append([x, y, x + w, y + h])
            labels.append(a.obj_id)
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64)


class FrameDataset(TorchDataset):
    """Images (RGB float in [0, 1]) and xyxy boxes labelled with object ids."""

    def __init__(self, frames: list[Frame], min_visib: float, hflip: float = 0.0) -> None:
        self.frames, self.min_visib, self.hflip = frames, min_visib, hflip

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        import cv2

        frame = self.frames[index]
        image = cv2.cvtColor(cv2.imread(str(frame.rgb_path)), cv2.COLOR_BGR2RGB)
        boxes, labels = _boxes(frame, self.min_visib)
        if self.hflip and random.random() < self.hflip:
            image = image[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        return tensor, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels)}


def _collate(batch: list) -> tuple[list, list]:
    return [b[0] for b in batch], [b[1] for b in batch]


# ---------------------------------------------------------------------------- model
def build_network(num_classes: int, config: FcosConfig) -> torch.nn.Module:
    """``fcos_resnet50_fpn`` with ``num_classes`` outputs (labels are object ids, so max id + 1)."""
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn
    from torchvision.models.detection.fcos import FCOSClassificationHead

    kwargs = {"min_size": config.min_size, "max_size": config.max_size, "score_thresh": config.score_threshold}
    if config.pretrained == "coco":
        net = fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.COCO_V1, **kwargs)
        net.head.classification_head = FCOSClassificationHead(
            net.backbone.out_channels, net.anchor_generator.num_anchors_per_location()[0], num_classes)
        return net
    backbone = ResNet50_Weights.IMAGENET1K_V1 if config.pretrained == "imagenet" else None
    return fcos_resnet50_fpn(weights=None, weights_backbone=backbone, num_classes=num_classes, **kwargs)


def _device(name: str) -> torch.device:
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def _num_classes(dataset: Dataset) -> int:
    return max(dataset.classes) + 1


def _load(path: Path, device: torch.device) -> tuple[torch.nn.Module, FcosConfig, dict]:
    state = torch.load(path, map_location=device, weights_only=False)
    config = FcosConfig.model_validate(state["config"])
    net = build_network(state["num_classes"], config.model_copy(update={"pretrained": "none"}))
    net.load_state_dict(state["model"])
    return net.to(device).eval(), config, state


# ---------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(net: torch.nn.Module, frames: list[Frame], device: torch.device, batch: int = 4,
            run: Run | None = None) -> dict[str, list[dict[str, Any]]]:
    """Detections per image key ``"<scene>/<im>"`` in the GDR-Net format (``bbox_est`` is x, y, w, h)."""
    net.eval()
    out: dict[str, list[dict[str, Any]]] = {}
    loader = DataLoader(FrameDataset(frames, 0.0), batch_size=batch, collate_fn=_collate)
    index = 0
    for images, _ in loader:
        if run is not None:
            run.check_stop()
        for result in net([im.to(device) for im in images]):
            frame = frames[index]
            index += 1
            out[frame.key] = [
                {"obj_id": int(label), "bbox_est": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                 "score": float(score)}
                for (x1, y1, x2, y2), label, score in zip(result["boxes"].tolist(), result["labels"].tolist(),
                                                          result["scores"].tolist(), strict=True)]
    return out


def coco_metrics(frames: list[Frame], detections: dict[str, list[dict]], classes: dict[int, str],
                 min_visib: float) -> dict[str, Any]:
    """COCO box AP (pycocotools) of ``detections`` against the visible GT boxes."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, annotations, results = [], [], []
    for image_id, frame in enumerate(frames):
        images.append({"id": image_id})
        boxes, labels = _boxes(frame, min_visib)
        for (x1, y1, x2, y2), label in zip(boxes.tolist(), labels.tolist(), strict=True):
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": label, "iscrowd": 0,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
        results += [{"image_id": image_id, "category_id": d["obj_id"], "bbox": d["bbox_est"], "score": d["score"]}
                    for d in detections.get(frame.key, [])]
    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations,
                  "categories": [{"id": i, "name": n} for i, n in classes.items()]}
    gt.createIndex()
    if not results or not annotations:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "per_class_mAP50-95": {}}
    evaluator = COCOeval(gt, gt.loadRes(results), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"]  # [iou, recall, class, area, max dets]
    per_class = {}
    for k, cat in enumerate(evaluator.params.catIds):
        p = precision[:, :, k, 0, -1]
        per_class[classes[cat]] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return {"mAP50-95": float(evaluator.stats[0]), "mAP50": float(evaluator.stats[1]),
            "per_class_mAP50-95": per_class}


# ---------------------------------------------------------------------------- model interface
class Fcos(TrainModel):
    name = "fcos"
    task = "detection"
    description = "FCOS object detector (torchvision, ResNet-50 FPN); its detections feed zebra_pose"
    Config = FcosConfig

    def train(self, dataset: Dataset, config: FcosConfig, run: Run, resume: bool) -> None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        device = _device(config.device)
        net = build_network(_num_classes(dataset), config).to(device)
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=config.lr, momentum=0.9, weight_decay=1e-4)
        train_frames = list(dataset.frames("train_pbr"))
        val_frames = list(dataset.frames(dataset.val_split))
        loader = DataLoader(FrameDataset(train_frames, config.min_visib_fract, config.hflip), batch_size=config.batch,
                            shuffle=True, num_workers=config.workers, collate_fn=_collate, drop_last=False,
                            generator=torch.Generator().manual_seed(config.seed))
        per_epoch = len(loader)
        total = config.epochs * per_epoch
        milestones = [int(config.epochs * 0.67) * per_epoch, int(config.epochs * 0.89) * per_epoch]

        def lr_factor(it: int) -> float:
            warm = min(1.0, (it + 1) / config.warmup_iterations) if config.warmup_iterations else 1.0
            return warm * 0.1 ** sum(it >= m for m in milestones)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        epoch, best = 0, -1.0
        last_path, best_path = run.checkpoints / "last.pt", run.checkpoints / "best.pt"
        if resume and last_path.exists():
            state = torch.load(last_path, map_location=device, weights_only=False)
            net.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            epoch, best = state["epoch"], state["best"]
            log.info("resumed from %s after epoch %d", last_path, epoch)

        def save(path: Path) -> None:
            torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best,
                        "num_classes": _num_classes(dataset), "config": config.model_dump(mode="json"),
                        "classes": dataset.classes}, path)

        while epoch < config.epochs:
            net.train()
            sums: dict[str, float] = {}
            start = time.perf_counter()
            for i, (images, targets) in enumerate(loader):
                run.check_stop()
                losses = net([im.to(device) for im in images], [{k: v.to(device) for k, v in t.items()}
                                                               for t in targets])
                loss = sum(losses.values())
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}: {losses}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0.0) + v.item()
                step = epoch * per_epoch + i + 1
                run.progress(step, total, epoch=epoch + 1, epochs=config.epochs)
            epoch += 1
            train = {f"loss_{k}": v / per_epoch for k, v in sums.items()}
            train["lr"] = optimizer.param_groups[0]["lr"]
            detections = predict(net, val_frames, device, config.batch, run)
            val = coco_metrics(val_frames, detections, dataset.classes, config.min_visib_fract)
            log.info("epoch %d/%d (%.0fs): loss %.4f, val mAP50-95 %.4f, mAP50 %.4f", epoch, config.epochs,
                     time.perf_counter() - start, sum(v for k, v in train.items() if k.startswith("loss")),
                     val["mAP50-95"], val["mAP50"])
            run.metrics("val", epoch, {**train, "mAP50-95": val["mAP50-95"], "mAP50": val["mAP50"]}, epoch=epoch)
            if val["mAP50-95"] >= best:
                best = val["mAP50-95"]
                save(best_path)
            save(last_path)

    def evaluate(self, dataset: Dataset, run: Run, split: str) -> dict[str, Any]:
        path = run.checkpoints / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"no checkpoint in {run.checkpoints}")
        device = _device(FcosConfig.model_validate(run.read_spec()["config"]).device)
        net, config, _ = _load(path, device)
        frames = list(dataset.frames(split))
        detections = predict(net, frames, device, config.batch)
        detection_file = run.dir / f"detections_{split}.json"
        detection_file.write_text(json.dumps(detections))
        return {"split": split, **coco_metrics(frames, detections, dataset.classes, config.min_visib_fract),
                "detections": detection_file.name}

    def export(self, run: Run) -> Path:
        """ONNX of the whole detector (resize, network, box decoding and NMS) for one RGB image."""
        net, config, state = _load(run.checkpoints / "best.pt", torch.device("cpu"))
        dataset = Dataset(run.read_spec()["dataset"])
        frame = next(dataset.frames("train_pbr"))
        import cv2

        height, width = cv2.imread(str(frame.rgb_path)).shape[:2]
        out = run.dir / "export"
        out.mkdir(exist_ok=True)
        example = torch.rand(3, height, width)
        torch.onnx.export(net, ([example],), out / "model.onnx", input_names=["image"],
                          output_names=["boxes", "scores", "labels"], opset_version=17, dynamo=False,
                          dynamic_axes={"image": {1: "height", 2: "width"}, "boxes": {0: "n"}, "scores": {0: "n"},
                                        "labels": {0: "n"}})
        (out / "model.json").write_text(json.dumps({
            "model": self.name, "task": self.task,
            "input": {"name": "image", "shape": [3, "height", "width"], "format": "RGB float 0..1, any size"},
            "output": "boxes (n, 4) x1 y1 x2 y2 in input pixels, scores (n,), labels (n,) = object id",
            "classes": [{"obj_id": i, "name": n} for i, n in state["classes"].items()],
        }, indent=1))
        return out
