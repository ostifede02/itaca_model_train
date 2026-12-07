"""Reading and writing zebra_pose checkpoints.

The format of the original ``train.py`` is kept, so new and official checkpoints are
interchangeable: a dict with ``model_state_dict``, ``optimizer_state_dict``,
``best_score`` and ``iteration_step``. New checkpoints add ``config`` (the
:class:`~itaca_model_train.models.zebra_pose.config.PoseConfig` as a dict), ``obj_id`` and ``format_version``.

Loading uses ``torch.load(weights_only=True)``; NumPy scalars (``best_score`` in the
official files is a NumPy float) are allowlisted, nothing else.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from itaca_model_train.models.zebra_pose.config import NetworkConfig
from itaca_model_train.models.zebra_pose.models.zebra_pose_net import SurfaceCodeNet

FORMAT_VERSION = 1


def _numpy_safe_globals() -> list[Any]:
    names = [np.dtype]
    try:  # numpy >= 2
        from numpy._core.multiarray import scalar
    except ImportError:  # numpy 1.x
        from numpy.core.multiarray import scalar
    names.append(scalar)
    names.extend(getattr(np.dtypes, n) for n in ("Float64DType", "Float32DType", "Int64DType") if hasattr(np, "dtypes"))
    return names


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint dict safely (official files and files written by this package)."""
    with torch.serialization.safe_globals(_numpy_safe_globals()):
        return torch.load(Path(path), map_location=map_location, weights_only=True)


def save_checkpoint(path: str | Path, net: torch.nn.Module, optimizer: torch.optim.Optimizer | None,
                    iteration: int, best_score: float, config: dict[str, Any] | None = None,
                    obj_id: int | None = None, **extra: Any) -> Path:
    """Write a checkpoint atomically (``path.tmp`` then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "best_score": float(best_score),
        "iteration_step": int(iteration),
        "format_version": FORMAT_VERSION,
        "config": config,
        "obj_id": obj_id,
        **extra,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)
    return path


def build_network(network: NetworkConfig, pretrained_backbone: bool = False) -> SurfaceCodeNet:
    return SurfaceCodeNet(backbone=network.backbone, code_length=network.code_length,  # type: ignore[arg-type]
                        divisions_per_level=network.divisions_per_level,
                        output_kernel_size=network.output_kernel_size, pretrained_backbone=pretrained_backbone)


def load_network(path: str | Path, network: NetworkConfig | None = None,
                 map_location: str | torch.device = "cpu") -> SurfaceCodeNet:
    """Build the network and load weights strictly.

    ``network`` defaults to the config stored in the checkpoint (new checkpoints) or the
    paper settings (official checkpoints, which store no config).
    """
    checkpoint = load_checkpoint(path, map_location)
    if network is None:
        stored = (checkpoint.get("config") or {}).get("network")
        network = NetworkConfig(**stored) if stored else NetworkConfig()
    net = build_network(network, pretrained_backbone=False)
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return net.eval()
