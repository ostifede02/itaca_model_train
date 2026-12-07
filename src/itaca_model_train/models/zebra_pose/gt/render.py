"""Render the GT code images (``<split>_GT`` and ``<split>_GT_v2``) of a BOP split.

Refactored from ``generate_training_labels_for_BOP.py`` and ``..._v2.py``. For every GT
instance of an object (all instances, without a visibility filter, as the original) the
coloured mesh ``<derived>/models_GT_color/obj_XXXXXX.ply`` is rendered at the GT pose and saved
as ``<derived>/<split>_GT[_v2]/<scene>/<im>_<gt index>.png`` (same names as the BOP masks).

Changes from the original:

* headless EGL renderer (no window), one per worker process; jobs are (object, scene);
* resume: existing images are skipped unless ``overwrite=True``; files are written
  atomically, so an interrupted run never leaves a truncated PNG;
* objects are selected by id (the original compared a list index with ``obj_id - 1``,
  which is wrong when the ids are not 1..N, as in LM-O);
* the image size is read from the scene images (the original hard-coded T-LESS sizes);
* ``_GT_v2`` is only rendered for objects with symmetries in ``models_info.json``.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from itaca_model_train.models.zebra_pose.gt.symmetry import canonical_symmetric_pose, has_symmetry

log = logging.getLogger(__name__)

MODEL_SCALE = 0.1  # the renderer works in cm, as in the original
#: near/far planes (cm) of the original renderer; objects outside are clipped
DEFAULT_CLIP_PLANES_CM = (30.0, 250.0)


@dataclass(frozen=True)
class RenderJob:
    dataset_dir: str
    derived_dir: str
    split: str
    scene_id: int
    obj_id: int
    symmetry_aware: bool
    overwrite: bool
    clip_planes_cm: tuple[float, float]


def _image_size(scene_dir: Path) -> tuple[int, int]:
    for sub in ("rgb", "gray", "mask_visib", "depth"):
        files = sorted((scene_dir / sub).glob("*.*")) if (scene_dir / sub).is_dir() else []
        if files:
            image = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
            if image is not None:
                return image.shape[1], image.shape[0]
    raise FileNotFoundError(f"no images found in {scene_dir} to read the image size")


def _write_atomic(path: Path, image: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), image):
        raise OSError(f"could not write {tmp}")
    os.replace(tmp, path)


_RENDERERS: dict[tuple[int, int], object] = {}
_BOUND_MESH: dict[tuple[int, int], str] = {}  #: mesh bound to each cached renderer


def _renderer(width: int, height: int, mesh: Path, clip_planes_cm: tuple[float, float]):
    from itaca_model_train.models.zebra_pose._renderer import Renderer

    key = (width, height)
    if key not in _RENDERERS:
        _RENDERERS[key] = Renderer(width, height, 1)
    r = _RENDERERS[key]
    if _BOUND_MESH.get(key) != str(mesh):
        r.bind_model(0, str(mesh), MODEL_SCALE)
        _BOUND_MESH[key] = str(mesh)
    r.set_clip_planes(*clip_planes_cm)
    return r


def render_scene(job: RenderJob) -> tuple[int, int]:
    """Render all instances of one object in one scene. Returns ``(rendered, skipped)``."""
    dataset_dir, derived_dir = Path(job.dataset_dir), Path(job.derived_dir)
    scene_dir = dataset_dir / job.split / f"{job.scene_id:06d}"
    out_dir = derived_dir / f"{job.split}_GT{'_v2' if job.symmetry_aware else ''}" / f"{job.scene_id:06d}"
    with open(scene_dir / "scene_gt.json") as f:
        scene_gt = json.load(f)
    with open(scene_dir / "scene_camera.json") as f:
        scene_camera = json.load(f)
    model_info = None
    if job.symmetry_aware:
        with open(dataset_dir / "models" / "models_info.json") as f:
            model_info = json.load(f)[str(job.obj_id)]

    todo = []
    for im_key in sorted(scene_gt, key=int):
        for index, gt in enumerate(scene_gt[im_key]):
            if int(gt["obj_id"]) != job.obj_id:
                continue
            path = out_dir / f"{int(im_key):06d}_{index:06d}.png"
            if job.overwrite or not path.exists():
                todo.append((im_key, gt, path))
    skipped = sum(1 for im in scene_gt.values() for gt in im if int(gt["obj_id"]) == job.obj_id) - len(todo)
    if not todo:
        return 0, skipped

    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = _image_size(scene_dir)
    mesh = derived_dir / "models_GT_color" / f"obj_{job.obj_id:06d}.ply"
    renderer = _renderer(width, height, mesh, job.clip_planes_cm)
    for im_key, gt, path in todo:
        K = np.asarray(scene_camera[im_key]["cam_K"], dtype=np.float64).reshape(3, 3)
        renderer.set_intrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        R = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(gt["cam_t_m2c"], dtype=np.float64).reshape(3, 1)
        if model_info is not None:
            R, t = canonical_symmetric_pose(R, t, model_info)
        image = renderer.render_code_image(0, R, np.asarray(t).reshape(3) * MODEL_SCALE)
        _write_atomic(path, image)
    return len(todo), skipped


def render_gt_images(dataset_dir: str | Path, derived_dir: str | Path, split: str, obj_ids: list[int] | None = None,
                     symmetry_aware: bool = False, workers: int = 1, overwrite: bool = False,
                     clip_planes_cm: tuple[float, float] = DEFAULT_CLIP_PLANES_CM,
                     progress: bool = False) -> dict[str, int]:
    """Render the code images of ``split`` for ``obj_ids`` (default: all objects with a coloured mesh).

    With ``symmetry_aware=True`` only symmetric objects are rendered (into ``<split>_GT_v2``).
    """
    dataset_dir, derived_dir = Path(dataset_dir), Path(derived_dir)
    with open(dataset_dir / "models" / "models_info.json") as f:
        models_info = {int(k): v for k, v in json.load(f).items()}
    colored = {int(p.stem[4:]) for p in (derived_dir / "models_GT_color").glob("obj_*.ply") if ".tmp" not in p.name}
    ids = sorted(colored if obj_ids is None else obj_ids)
    missing = [i for i in ids if i not in colored]
    if missing:
        raise FileNotFoundError(f"no coloured mesh for objects {missing} in {derived_dir / 'models_GT_color'}")
    if symmetry_aware:
        ids = [i for i in ids if has_symmetry(models_info.get(i, {}))]
    scenes = sorted(int(d.name) for d in (dataset_dir / split).iterdir()
                    if d.is_dir() and (d / "scene_gt.json").exists())
    jobs = [RenderJob(str(dataset_dir), str(derived_dir), split, s, o, symmetry_aware, overwrite, clip_planes_cm)
            for o in ids for s in scenes]
    totals = {"rendered": 0, "skipped": 0, "jobs": len(jobs)}
    desc = f"{split}_GT{'_v2' if symmetry_aware else ''}"
    with tqdm(total=len(jobs), disable=not progress, desc=desc) as bar:
        if workers <= 1:
            for job in jobs:
                rendered, skipped = render_scene(job)
                totals["rendered"] += rendered
                totals["skipped"] += skipped
                bar.update()
        else:
            # spawn: every worker creates its own EGL context
            import multiprocessing as mp

            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
                for future in as_completed([pool.submit(render_scene, job) for job in jobs]):
                    rendered, skipped = future.result()
                    totals["rendered"] += rendered
                    totals["skipped"] += skipped
                    bar.update()
    return totals
