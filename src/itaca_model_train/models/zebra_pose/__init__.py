"""zebra_pose: 6D object pose from hierarchical binary surface codes.

Port of ZebraPose (Su et al., CVPR 2022, https://github.com/suyz526/ZebraPose, MIT License, see
``LICENSE`` in this folder and the repository ``NOTICE``). The network, loss, training procedure,
ground-truth generation, Progressive-X PnP and metrics follow the original code; the imgaug colour
augmentation is reimplemented for NumPy 2 (:mod:`.data.color_aug`).

One network is trained per object. The detection boxes come from the GT at training time and from a
detector (yolo26 or fcos) at inference time.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import torch

from itaca_model_train.base import TrainModel
from itaca_model_train.dataset import Dataset
from itaca_model_train.models.zebra_pose.config import PoseConfig, SurfaceCodePoseConfig
from itaca_model_train.run import Run

log = logging.getLogger(__name__)

CODE_LEVELS = 16  #: the surface encoding always has 16 levels; the network may use fewer (code_length)


def _device(name: str) -> torch.device:
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


class SurfaceCodePose(TrainModel):
    name = "zebra_pose"
    task = "pose"
    description = "6D pose per object from binary surface codes (needs a detector at inference)"
    Config = SurfaceCodePoseConfig

    @staticmethod
    def _objects(dataset: Dataset, config: SurfaceCodePoseConfig) -> list[int]:
        unknown = sorted(set(config.objects) - set(dataset.classes))
        if unknown:
            raise ValueError(f"objects {unknown} are not in the dataset (classes {sorted(dataset.classes)})")
        return config.objects or list(dataset.classes)

    @staticmethod
    def _bop(dataset: Dataset):
        from itaca_model_train.models.zebra_pose.data.bop import BopDataset

        return BopDataset(dataset.path, dataset.cache_dir("zebra_pose"))

    def prepare(self, dataset: Dataset, config: SurfaceCodePoseConfig) -> None:
        from itaca_model_train.models.zebra_pose.prepare import prepare_dataset

        prepare_dataset(dataset, dataset.cache_dir("zebra_pose"), self._objects(dataset, config),
                        symmetry_aware=config.symmetry_aware, workers=config.gt_workers, levels=CODE_LEVELS)

    def train(self, dataset: Dataset, config: SurfaceCodePoseConfig, run: Run, resume: bool) -> None:
        from itaca_model_train.models.zebra_pose.engine.trainer import Trainer

        objects = self._objects(dataset, config)
        pose_config = config.pose_config(dataset.val_split)
        bop = self._bop(dataset)
        device = _device(config.device)
        for index, obj_id in enumerate(objects):
            run.update(object=obj_id, objects=objects)

            def on_step(iteration: int, total: int, index: int = index) -> None:
                if iteration % 10 == 0 or iteration == total:
                    run.progress(index * total + iteration, len(objects) * total)

            result = Trainer(pose_config, bop, obj_id, run.checkpoints / f"obj_{obj_id:06d}", device).train(
                run, resume=resume, on_step=on_step)
            log.info("object %d: best validation score %.4f at iteration %d", obj_id, result.best_score,
                     result.best_iteration)

    def evaluate(self, dataset: Dataset, run: Run, split: str) -> dict[str, Any]:
        from itaca_model_train.models.zebra_pose.encoding.codes import CorrespondenceTable
        from itaca_model_train.models.zebra_pose.evaluation.runner import evaluate_object
        from itaca_model_train.models.zebra_pose.inference.estimator import ObjectPoseEstimator
        from itaca_model_train.models.zebra_pose.models.checkpoint import load_checkpoint, load_network

        config = SurfaceCodePoseConfig.model_validate(run.read_spec()["config"])
        detection_file = None
        if config.detection_run:
            detection_file = Path(config.detection_run) / f"detections_{split}.json"
            if not detection_file.exists():
                raise FileNotFoundError(f"{detection_file} not found: run `itaca-train eval {config.detection_run} "
                                        f"--split {split}` first")
        bop, device = self._bop(dataset), _device(config.device)
        per_object, summary = {}, {}
        for obj_id in self._objects(dataset, config):
            checkpoint = run.checkpoints / f"obj_{obj_id:06d}" / "best.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(f"no checkpoint for object {obj_id}: {checkpoint}")
            pose_config = PoseConfig.from_dict(load_checkpoint(checkpoint)["config"])
            estimator = ObjectPoseEstimator(load_network(checkpoint, pose_config.network, device),
                                            CorrespondenceTable.load(bop.correspondence_table_path(obj_id)),
                                            pose_config, device=device)
            result = evaluate_object(bop, obj_id, estimator, split, detection_file=detection_file)
            per_object[dataset.classes[obj_id]] = result.summary
            log.info("object %d (%s): %s", obj_id, dataset.classes[obj_id], result.summary)
        for key in ("ADD_0.1d", "ADI_0.1d"):
            values = [s[key] for s in per_object.values() if s.get("num_instances")]
            summary[f"mean_{key}"] = sum(values) / len(values) if values else float("nan")
        return {"split": split, "boxes": "fcos detections" if detection_file else "ground truth", **summary,
                "per_object": per_object}

    def export(self, run: Run) -> Path:
        from itaca_model_train.models.zebra_pose.data.bop import BopDataset
        from itaca_model_train.models.zebra_pose.models.checkpoint import load_checkpoint, load_network

        spec = run.read_spec()
        dataset = Dataset(spec["dataset"])
        bop: BopDataset = self._bop(dataset)
        config = SurfaceCodePoseConfig.model_validate(spec["config"])
        out = run.dir / "export"
        out.mkdir(exist_ok=True)
        objects, pose_config = [], None
        for obj_id in self._objects(dataset, config):
            checkpoint = run.checkpoints / f"obj_{obj_id:06d}" / "best.pt"
            pose_config = PoseConfig.from_dict(load_checkpoint(checkpoint)["config"])
            net = load_network(checkpoint, pose_config.network)
            size = pose_config.network.input_size
            stem = f"obj_{obj_id:06d}"
            torch.onnx.export(net, torch.zeros(1, 3, size, size), out / f"{stem}.onnx", input_names=["image"],
                              output_names=["mask_logits", "code_logits"], opset_version=17, dynamo=False,
                              dynamic_axes={"image": {0: "batch"}, "mask_logits": {0: "batch"},
                                            "code_logits": {0: "batch"}})
            shutil.copy(bop.correspondence_table_path(obj_id), out / f"{stem}_table.txt")
            shutil.copy(dataset.model_path(obj_id), out / f"{stem}.ply")
            objects.append({"obj_id": obj_id, "name": dataset.classes[obj_id], "network": f"{stem}.onnx",
                            "table": f"{stem}_table.txt", "mesh": f"{stem}.ply"})
        size = pose_config.network.input_size if pose_config else 256
        (out / "model.json").write_text(json.dumps({
            "model": self.name, "task": self.task,
            "input": {"name": "image", "shape": ["batch", 3, size, size],
                      "format": "BGR crop, ImageNet mean/std normalised (see inference/preprocess.py)"},
            "output": "mask_logits (batch, 1, h, w), code_logits (batch, levels, h, w)",
            "config": pose_config.to_dict() if pose_config else {}, "objects": objects,
        }, indent=1))
        return out
