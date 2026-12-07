"""Training dataset: augmented crops, GT masks and GT code bits for one object.

Refactored from ``bop_dataset_single_obj_pytorch`` (training mode) and
``GDR_Net_Augmentation.build_augmentations``. The sampling and augmentations are the
same. Changes:

* the colour augmentation is :mod:`~itaca_model_train.models.zebra_pose.data.color_aug` (same
  augmenters and distributions as the imgaug sequence of the original, without imgaug);
* each DataLoader worker seeds NumPy from the PyTorch worker seed (:func:`seed_worker`); in the
  original all workers started from the same NumPy/imgaug state, so box jitter and colour
  augmentation repeated across workers;
* with ``symmetry_aware=True`` only symmetric objects read ``<split>_GT_v2``; the others
  read ``<split>_GT`` (the v2 generator only renders symmetric objects, so the original
  could not train non-symmetric objects with the flag).
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from itaca_model_train.models.zebra_pose.data.bop import BopDataset, BopInstance
from itaca_model_train.models.zebra_pose.data.color_aug import ColorAugmentation
from itaca_model_train.models.zebra_pose.data.crop import final_bbox, get_roi, jitter_bbox, pad_bbox
from itaca_model_train.models.zebra_pose.encoding.codes import bgr_to_class_id, class_id_to_code_bits
from itaca_model_train.models.zebra_pose.inference.preprocess import crop_to_tensor

COLOR_AUG_PROB = 0.8


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn``: distinct NumPy and ``random`` streams per worker."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


class SurfaceCodeTrainDataset(Dataset):
    """Samples of one object from one BOP training split.

    Each item is a dict with ``image`` (3, 256, 256) float32, ``mask_visib`` and
    ``mask_full`` (128, 128) float32 in [0, 1], ``code`` (L, 128, 128) float64 bits,
    ``R`` (3, 3), ``t`` (3,), ``bbox`` (4,) final crop box and ``K`` (3, 3).
    """

    def __init__(self, dataset: BopDataset, split: str, obj_id: int, *, symmetric: bool,
                 visib_threshold: float = 0.2, input_size: int = 256, output_size: int = 128,
                 code_length: int = 16, divisions_per_level: int = 2, padding_ratio: float = 1.5,
                 resize_method: str = "crop_resize", pepper_salt: bool = True, motion_blur: bool = True,
                 symmetry_aware: bool = False, augment: bool = True) -> None:
        self.instances: list[BopInstance] = dataset.object_instances(split, obj_id, visib_threshold)
        if not self.instances:
            raise ValueError(f"no instances of object {obj_id} in {dataset.path / split}")
        self.gt_dir: Path = dataset.gt_folder(split, symmetry_aware=symmetry_aware and symmetric)
        self.input_size, self.output_size = input_size, output_size
        self.code_length, self.divisions_per_level = code_length, divisions_per_level
        self.padding_ratio, self.resize_method = padding_ratio, resize_method
        self.pepper_salt, self.motion_blur = pepper_salt, motion_blur
        self.augment = augment

    def __len__(self) -> int:
        return len(self.instances)

    def gt_code_path(self, inst: BopInstance) -> Path:
        return self.gt_dir / f"{inst.scene_id:06d}" / f"{inst.im_id:06d}_{inst.gt_index:06d}.png"

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        inst = self.instances[index]
        image = cv2.imread(str(inst.rgb_path))
        mask_visib = cv2.imread(str(inst.mask_visib_path), 0)
        mask_full = cv2.imread(str(inst.mask_path), 0)
        gt_code_image = cv2.imread(str(self.gt_code_path(inst)))
        if image is None or mask_visib is None or mask_full is None or gt_code_image is None:
            raise FileNotFoundError(f"missing image, mask or GT code for {inst.rgb_path} (instance {inst.gt_index}); "
                                    f"GT codes are expected in {self.gt_dir}")

        bbox = inst.bbox_visib
        if self.augment:
            # same order of random draws as the original: build (draws the blur sigma), then 0.8
            augmentation = ColorAugmentation(self.pepper_salt, self.motion_blur)
            if np.random.rand() < COLOR_AUG_PROB:
                image = augmentation(image)
            bbox = jitter_bbox(bbox, self.padding_ratio)
        else:
            bbox = pad_bbox(bbox, self.padding_ratio)

        method = self.resize_method
        roi_image = get_roi(image, bbox, self.input_size, cv2.INTER_LINEAR, method)
        roi_code = get_roi(gt_code_image, bbox, self.output_size, cv2.INTER_NEAREST, method)
        roi_mask = get_roi(mask_visib, bbox, self.output_size, cv2.INTER_NEAREST, method)
        roi_full = get_roi(mask_full, bbox, self.output_size, cv2.INTER_NEAREST, method)
        crop_box = final_bbox(bbox, method, image.shape[1], image.shape[0])

        code_bits = class_id_to_code_bits(bgr_to_class_id(roi_code), self.divisions_per_level, self.code_length)
        return {
            "image": crop_to_tensor(roi_image),
            "mask_visib": torch.from_numpy(roi_mask / 255.0).float(),
            "mask_full": torch.from_numpy(roi_full / 255.0).float(),
            "code": torch.from_numpy(code_bits).permute(2, 0, 1),
            "R": torch.from_numpy(inst.R),
            "t": torch.from_numpy(inst.t),
            "bbox": torch.from_numpy(crop_box),
            "K": torch.from_numpy(inst.K),
        }
