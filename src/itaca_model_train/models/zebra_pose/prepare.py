"""Everything zebra_pose needs before training, built in the dataset cache (the dataset stays read-only).

1. ``encode``: up-sample each object mesh and compute its surface codes
   (``models_GT_color/Class_CorresPointXXXXXX.txt`` and the coloured ``obj_XXXXXX.ply``);
2. ``render``: render the code image of every GT instance (``<split>_GT/``), and the
   symmetry-aware ``<split>_GT_v2/`` for symmetric objects when requested.

Both steps resume: finished outputs are kept.
"""

from __future__ import annotations

import logging
from pathlib import Path

from itaca_model_train.dataset import Dataset, DatasetError
from itaca_model_train.models.zebra_pose.encoding.encoder import encode_object
from itaca_model_train.models.zebra_pose.gt.render import render_gt_images

log = logging.getLogger(__name__)


def check_dataset(dataset: Dataset) -> None:
    """zebra_pose needs masks and the object models."""
    if not dataset.has_masks:
        raise DatasetError("zebra_pose needs the mask/ and mask_visib/ images (dataset_info.json: masks = false)")
    missing = [i for i in dataset.classes if not dataset.model_path(i).exists()]
    if missing:
        raise DatasetError(f"no model file for objects {missing} in {dataset.path / 'models'}")


def prepare_dataset(dataset: Dataset, derived: Path, obj_ids: list[int], *, symmetry_aware: bool = False,
                    workers: int = 1, divisions_per_level: int = 2, levels: int = 16) -> None:
    check_dataset(dataset)
    for obj_id in obj_ids:
        log.info("object %d: surface encoding", obj_id)
        encode_object(dataset.path / "models", derived / "models_GT_color", obj_id, divisions_per_level, levels)
    for split in dataset.splits:
        totals = render_gt_images(dataset.path, derived, split, obj_ids, workers=workers)
        log.info("%s_GT: %d rendered, %d already present", split, totals["rendered"], totals["skipped"])
        if symmetry_aware:
            render_gt_images(dataset.path, derived, split, obj_ids, symmetry_aware=True, workers=workers)
