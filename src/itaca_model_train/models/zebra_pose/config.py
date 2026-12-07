"""Settings of the zebra_pose network, training and inference.

:class:`PoseConfig` keeps the sections of the original experiment configs (stored in every
checkpoint and in the export's ``model.json``); :class:`SurfaceCodePoseConfig` is the flat set of hyperparameters
exposed to ``itaca-train`` and the dashboard, converted with :meth:`SurfaceCodePoseConfig.pose_config`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field

from itaca_model_train.base import TrainConfig


@dataclass
class DatasetConfig:
    train_folders: list[str] = field(default_factory=lambda: ["train_pbr"])
    second_dataset_ratio: float = 0.75  #: fraction of each batch from train_folders[1]
    train_visib_threshold: float = 0.2
    val_folder: str = "val_pbr"
    num_workers: int = 4


@dataclass
class NetworkConfig:
    backbone: str = "resnet34"  #: resnet34 | resnet50 | efficientnet_b4
    input_size: int = 256
    output_size: int = 128
    output_kernel_size: int = 1
    code_length: int = 16  #: number of code levels
    divisions_per_level: int = 2


@dataclass
class LossConfig:
    code_loss: str = "BCE"  #: BCE | L1 | CE
    mask_code_loss: bool = True  #: compute the code loss only inside the GT mask
    predict_entire_mask: bool = False  #: supervise the full (amodal) mask instead of the visible one
    histogram_weighted: bool = True
    code_loss_weight: float = 3.0


@dataclass
class OptimConfig:
    optimizer: str = "Adam"
    learning_rate: float = 2e-4
    batch_size: int = 32
    total_iterations: int = 380000


@dataclass
class AugmentationConfig:
    padding_ratio: float = 1.5
    resize_method: str = "crop_resize"  #: crop_resize | crop_square_resize | crop_resize_by_warp_affine
    pepper_salt: bool = True
    motion_blur: bool = True


@dataclass
class TrainingConfig:
    seed: int = 0
    amp: bool = False
    symmetry_aware: bool = False  #: train on the _GT_v2 labels for symmetric objects
    log_every: int = 100
    val_every: int = 1000  #: validate and save every N iterations
    val_max_instances: int | None = None  #: limit the validation set (None = all)


@dataclass
class PoseConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PoseConfig:
        sections = {f.name: f.type for f in dataclasses.fields(cls)}
        known = {"dataset": DatasetConfig, "network": NetworkConfig, "loss": LossConfig, "optim": OptimConfig,
                 "augmentation": AugmentationConfig, "training": TrainingConfig}
        unknown = set(data) - set(sections)
        if unknown:
            raise KeyError(f"unknown config sections: {sorted(unknown)}")
        return cls(**{name: known[name](**(value or {})) for name, value in data.items()})


class SurfaceCodePoseConfig(TrainConfig):
    """Hyperparameters of a zebra_pose run (one network per object, trained one after the other)."""

    objects: list[int] = Field(default_factory=list, description="object ids to train (empty = all)")
    iterations: int = Field(380000, ge=1, description="training iterations per object (paper: 380000)")
    batch: int = Field(32, ge=1, le=256, description="crops per batch")
    lr: float = Field(2e-4, gt=0, le=1, description="Adam learning rate")
    backbone: Literal["resnet34", "resnet50", "efficientnet_b4"] = Field("resnet34", description="encoder backbone")
    resize_method: Literal["crop_resize", "crop_square_resize", "crop_resize_by_warp_affine"] = Field(
        "crop_resize", description="how a detection box becomes the network crop")
    code_length: int = Field(16, ge=1, le=16, description="surface code levels (2^levels surface classes)")
    padding_ratio: float = Field(1.5, ge=1, le=3, description="crop size relative to the box")
    visib_threshold: float = Field(0.2, ge=0, le=1, description="train only on instances more visible than this")
    pepper_salt: bool = Field(True, description="salt-and-pepper noise augmentation")
    motion_blur: bool = Field(True, description="motion blur augmentation")
    symmetry_aware: bool = Field(False, description="symmetry-aware labels for symmetric objects")
    amp: bool = Field(False, description="mixed precision (CUDA only)")
    val_every: int = Field(1000, ge=1, description="validate and checkpoint every N iterations")
    val_max_instances: int = Field(200, ge=0, description="validation instances per check (0 = all)")
    log_every: int = Field(50, ge=1, description="log the losses every N iterations")
    workers: int = Field(4, ge=0, le=64, description="data loader processes")
    device: str = Field("auto", description="auto, cpu or cuda[:index]")
    seed: int = Field(0, ge=0, description="random seed")
    gt_workers: int = Field(1, ge=1, le=64, description="processes rendering the ground-truth code images")
    detection_run: str = Field("", description="fcos run folder whose detections_<split>.json gives the boxes at "
                                               "evaluation (empty = ground-truth boxes)")

    def pose_config(self, val_folder: str) -> PoseConfig:
        return PoseConfig(
            dataset=DatasetConfig(train_folders=["train_pbr"], train_visib_threshold=self.visib_threshold,
                                  val_folder=val_folder, num_workers=self.workers),
            network=NetworkConfig(backbone=self.backbone, code_length=self.code_length),
            optim=OptimConfig(learning_rate=self.lr, batch_size=self.batch, total_iterations=self.iterations),
            augmentation=AugmentationConfig(padding_ratio=self.padding_ratio, resize_method=self.resize_method,
                                            pepper_salt=self.pepper_salt, motion_blur=self.motion_blur),
            training=TrainingConfig(seed=self.seed, amp=self.amp, symmetry_aware=self.symmetry_aware,
                                    log_every=self.log_every, val_every=self.val_every,
                                    val_max_instances=self.val_max_instances or None))
