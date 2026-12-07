"""Training of one zebra_pose network (one object), refactored from the original ``train.py``.

Same procedure as the paper code: Adam (lr 2e-4), batch 32 made of ``(1 - second_dataset_ratio)``
samples from ``train_folders[0]`` and the rest from ``train_folders[1]``, loss
``3 * code_loss + mask_loss``, a fixed number of iterations, and selection of the best checkpoint
by ADD(-S) 0.1d on the validation split every ``val_every`` iterations.

Added: resume (``last.pt``, also written when a stop is requested), seed, optional AMP,
``best.pt``/``last.pt`` checkpoints that store the config, per-worker seeding, and progress and
metrics written to the run folder.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from itaca_model_train.models.zebra_pose.config import PoseConfig
from itaca_model_train.models.zebra_pose.data.bop import BopDataset, symmetric_objects
from itaca_model_train.models.zebra_pose.data.train_dataset import SurfaceCodeTrainDataset, seed_worker
from itaca_model_train.models.zebra_pose.encoding.codes import CorrespondenceTable
from itaca_model_train.models.zebra_pose.evaluation.runner import evaluate_object
from itaca_model_train.models.zebra_pose.gt.symmetry import has_symmetry
from itaca_model_train.models.zebra_pose.inference.estimator import ObjectPoseEstimator
from itaca_model_train.models.zebra_pose.losses.zebra_pose_loss import CodeLoss, SurfaceCodeLoss
from itaca_model_train.models.zebra_pose.models.checkpoint import build_network, load_checkpoint, save_checkpoint
from itaca_model_train.run import Run, StopRequested

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_batch_size(batch_size: int, second_ratio: float) -> tuple[int, int]:
    """``get_batch_size``: samples per batch from the first and the second training split."""
    second = int(batch_size * second_ratio)
    return batch_size - second, second


def _cycle(loader: DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    while True:
        yield from loader


@dataclass
class TrainResult:
    best_score: float
    best_iteration: int
    iterations: int


class Trainer:
    """Train the network of one object into ``output_dir`` (``last.pt``, ``best.pt``)."""

    def __init__(self, config: PoseConfig, dataset: BopDataset, obj_id: int, output_dir: str | Path,
                 device: torch.device) -> None:
        self.config = config
        self.dataset = dataset
        self.obj_id = obj_id
        self.output_dir = Path(output_dir)
        self.device = device
        self.symmetric = obj_id in symmetric_objects(dataset.models_info)
        # _GT_v2 exists for objects with symmetries in models_info.json (same rule as the generator)
        self.has_v2_labels = has_symmetry(dataset.models_info.get(obj_id, {}))

    def _loaders(self) -> list[DataLoader]:
        cfg = self.config
        folders = cfg.dataset.train_folders
        if len(folders) == 1:
            sizes = [cfg.optim.batch_size]
        elif len(folders) == 2:
            sizes = list(split_batch_size(cfg.optim.batch_size, cfg.dataset.second_dataset_ratio))
        else:
            raise ValueError("dataset.train_folders must list one or two folders")
        loaders = []
        generator = torch.Generator().manual_seed(cfg.training.seed)
        for folder, size in zip(folders, sizes, strict=True):
            if size == 0:
                continue
            ds = SurfaceCodeTrainDataset(
                self.dataset, folder, self.obj_id, symmetric=self.has_v2_labels,
                visib_threshold=cfg.dataset.train_visib_threshold, input_size=cfg.network.input_size,
                output_size=cfg.network.output_size, code_length=cfg.network.code_length,
                divisions_per_level=cfg.network.divisions_per_level, padding_ratio=cfg.augmentation.padding_ratio,
                resize_method=cfg.augmentation.resize_method, pepper_salt=cfg.augmentation.pepper_salt,
                motion_blur=cfg.augmentation.motion_blur, symmetry_aware=cfg.training.symmetry_aware)
            log.info("object %d: %d training instances in %s (%d per batch)", self.obj_id, len(ds), folder, size)
            loaders.append(DataLoader(ds, batch_size=min(size, len(ds)), shuffle=True,
                                      num_workers=cfg.dataset.num_workers, drop_last=True, worker_init_fn=seed_worker,
                                      generator=generator, pin_memory=self.device.type == "cuda",
                                      persistent_workers=cfg.dataset.num_workers > 0))
        return loaders

    def validate(self, net: torch.nn.Module) -> float:
        """ADD(-S) 0.1d of the current network on ``dataset.val_folder``."""
        table = CorrespondenceTable.load(self.dataset.correspondence_table_path(self.obj_id))
        estimator = ObjectPoseEstimator(net, table, self.config, device=self.device)
        result = evaluate_object(self.dataset, self.obj_id, estimator, self.config.dataset.val_folder,
                                 batch_size=8, max_instances=self.config.training.val_max_instances)
        net.train()
        return result.summary[f"{'ADI' if self.symmetric else 'ADD'}_0.1d"]

    def train(self, run: Run, resume: bool = False,
              on_step: Callable[[int, int], None] | None = None) -> TrainResult:
        cfg = self.config
        set_seed(cfg.training.seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        net = build_network(cfg.network, pretrained_backbone=True).to(self.device)
        if cfg.optim.optimizer == "Adam":
            optimizer = torch.optim.Adam(net.parameters(), lr=cfg.optim.learning_rate)
        elif cfg.optim.optimizer == "SGD":
            optimizer = torch.optim.SGD(net.parameters(), lr=cfg.optim.learning_rate, momentum=0.9)
        else:
            raise ValueError(f"unknown optimizer {cfg.optim.optimizer!r}")
        criterion = SurfaceCodeLoss(
            CodeLoss(cfg.loss.code_loss, cfg.loss.mask_code_loss, cfg.network.divisions_per_level,
                     cfg.loss.histogram_weighted),
            cfg.loss.code_loss_weight, cfg.loss.predict_entire_mask)

        iteration, best_score, best_iteration = 0, 0.0, -1
        last_path, best_path = self.output_dir / "last.pt", self.output_dir / "best.pt"
        if resume and last_path.exists():
            state = load_checkpoint(last_path, self.device)
            net.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            iteration, best_score = state["iteration_step"] + 1, state["best_score"]
            best_iteration = state.get("best_iteration", -1)
            if state.get("histogram") is not None:
                criterion.code_loss.histogram = state["histogram"].to(self.device)
            log.info("object %d: resumed from %s at iteration %d", self.obj_id, last_path, iteration)

        total = cfg.optim.total_iterations
        scaler = torch.amp.GradScaler(self.device.type, enabled=cfg.training.amp and self.device.type == "cuda")

        def checkpoint(path: Path, it: int) -> None:
            save_checkpoint(path, net, optimizer, it, best_score, cfg.to_dict(), self.obj_id,
                            best_iteration=best_iteration, histogram=criterion.code_loss.histogram)

        if iteration >= total:
            return TrainResult(best_score, best_iteration, iteration)
        loaders = [_cycle(loader) for loader in self._loaders()]
        net.train()
        start, first_iteration = time.perf_counter(), iteration
        while iteration < total:
            if run.stop_requested:
                checkpoint(last_path, iteration - 1)
                raise StopRequested
            parts = [next(it) for it in loaders]
            batch = {k: torch.cat([p[k] for p in parts], 0).to(self.device, non_blocking=True) for k in parts[0]}
            optimizer.zero_grad()
            with torch.autocast(self.device.type, enabled=scaler.is_enabled()):
                mask_logits, code_logits = net(batch["image"])
            losses = criterion(mask_logits.float(), code_logits.float(), batch["mask_visib"], batch["mask_full"],
                               batch["code"])
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()

            if not math.isfinite(losses["loss"].item()):
                raise FloatingPointError(f"non-finite loss at iteration {iteration}")
            if iteration % cfg.training.log_every == 0:
                values = {k: v.item() for k, v in losses.items()}
                rate = (iteration + 1 - first_iteration) / max(time.perf_counter() - start, 1e-9)
                log.info("object %d it %d/%d loss %.4f (code %.4f, mask %.4f) %.2f it/s", self.obj_id, iteration,
                         total, values["loss"], values["loss_code"], values["loss_mask"], rate)
                run.metrics("train", iteration, values, obj_id=self.obj_id)
            if iteration % cfg.training.val_every == 0 or iteration == total - 1:
                score = self.validate(net)
                metric = f"{'ADI' if self.symmetric else 'ADD'}_0.1d"
                log.info("object %d it %d validation %s = %.4f (best %.4f)", self.obj_id, iteration, metric, score,
                         best_score)
                if score >= best_score:  # >= as in the original: later checkpoints win ties
                    best_score, best_iteration = score, iteration
                    checkpoint(best_path, iteration)
                checkpoint(last_path, iteration)
                run.metrics("val", iteration, {metric: score, "best": best_score}, obj_id=self.obj_id)
            iteration += 1
            if on_step is not None:
                on_step(iteration, total)
        return TrainResult(best_score, best_iteration, iteration)
