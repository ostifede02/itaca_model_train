"""Surface encoding of the object meshes (``models_GT_color``), driving the C++ encoder.

Refactored from ``generate_mesh_with_GT_color_for_BOP.py`` of the original code. For each object:

1. the ``models/obj_XXXXXX.ply`` is up-sampled with mid-point subdivision until it has at
   least ``min_vertices`` vertices (the original asked to do this by hand in MeshLab, with
   the same target of 2^16 vertices for a 16-level code);
2. ``zebra_pose_encode_mesh`` writes ``Class_CorresPointXXXXXX.txt`` and the coloured
   ``obj_XXXXXX.ply`` into ``out_dir`` (``models_GT_color`` of the dataset cache).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

ENCODER_NAME = "zebra_pose_encode_mesh"


def encoder_executable() -> Path:
    """Locate the C++ encoder: ``$ITACA_ZEBRA_POSE_ENCODER``, the installed package, or ``PATH``."""
    env = os.environ.get("ITACA_ZEBRA_POSE_ENCODER")
    if env:
        return Path(env)
    try:  # installed next to this package (zebra_pose/bin; editable installs map it too)
        import itaca_model_train.models.zebra_pose.bin as bin_package

        for folder in bin_package.__path__:
            packaged = Path(folder) / ENCODER_NAME
            if packaged.exists():
                return packaged
    except ImportError:
        pass
    found = shutil.which(ENCODER_NAME)
    if found:
        return Path(found)
    raise FileNotFoundError(f"{ENCODER_NAME} not found: build the package (pip install -e .) "
                            "or set $ITACA_ZEBRA_POSE_ENCODER")


def upsample_mesh(ply_path: Path, obj_path: Path, min_vertices: int) -> int:
    """Mid-point subdivide a mesh until it has ``min_vertices`` vertices; write it as OBJ."""
    import trimesh

    mesh = trimesh.load(ply_path, force="mesh", process=False)
    while len(mesh.vertices) < min_vertices:
        vertices, faces = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(obj_path)
    return len(mesh.vertices)


def encode_object(models_dir: str | Path, out_dir: str | Path, obj_id: int, divisions_per_level: int = 2,
                  levels: int = 16, overwrite: bool = False) -> tuple[Path, Path]:
    """Encode one object. Returns ``(table_path, colored_mesh_path)``."""
    out_dir = Path(out_dir)
    table = out_dir / f"Class_CorresPoint{obj_id:06d}.txt"
    colored = out_dir / f"obj_{obj_id:06d}.ply"
    if table.exists() and colored.exists() and not overwrite:
        return table, colored
    out_dir.mkdir(parents=True, exist_ok=True)
    source_obj = out_dir / "upsampled" / f"obj_{obj_id:06d}.obj"
    if overwrite or not source_obj.exists():
        n = upsample_mesh(Path(models_dir) / f"obj_{obj_id:06d}.ply", source_obj, divisions_per_level**levels)
        log.info("object %d: up-sampled to %d vertices", obj_id, n)
    # write to temporary names, rename at the end (resume never sees half-written files)
    tmp_table, tmp_colored = table.with_suffix(".tmp.txt"), colored.with_suffix(".tmp.ply")
    cmd = [str(encoder_executable()), str(divisions_per_level), str(levels), str(source_obj), str(tmp_table),
           str(tmp_colored)]
    log.debug("running %s", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    os.replace(tmp_table, table)
    os.replace(tmp_colored, colored)
    return table, colored
