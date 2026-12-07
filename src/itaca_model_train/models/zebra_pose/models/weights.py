"""Download and cache of the ImageNet backbone weights used by the zebra_pose network.

The exact files used by the original code are fetched (and checked against the
SHA-256 prefix in their names), so that training starts from the same weights.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from itaca_model_train.dataset import cache_root

#: file name -> download URLs (tried in order)
BACKBONE_WEIGHTS: dict[str, list[str]] = {
    "resnet34-333f7ec4.pth": [
        "https://download.pytorch.org/models/resnet34-333f7ec4.pth",
        "https://huggingface.co/datasets/dfki-av/ZebraPoseGT/resolve/main/zebrapose_data/pretrained_backbone/resnet/resnet34-333f7ec4.pth",
    ],
    "resnet50-19c8e357.pth": [
        "https://download.pytorch.org/models/resnet50-19c8e357.pth",
        "https://huggingface.co/datasets/dfki-av/ZebraPoseGT/resolve/main/zebrapose_data/pretrained_backbone/resnet/resnet50-19c8e357.pth",
    ],
    "efficientnet_b4_rwightman-7eb33cd5.pth": [
        "https://download.pytorch.org/models/efficientnet_b4_rwightman-7eb33cd5.pth",
    ],
}


def cache_dir() -> Path:
    """Directory for downloaded weights (in the package cache, see ``itaca_model_train.dataset.cache_root``)."""
    return cache_root() / "zebra_pose" / "weights"


def backbone_weights_path(file_name: str) -> Path:
    """Return the local path of a backbone weight file, downloading it if needed."""
    if file_name not in BACKBONE_WEIGHTS:
        raise KeyError(f"unknown backbone weights {file_name!r}")
    path = cache_dir() / "backbones" / file_name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in BACKBONE_WEIGHTS[file_name]:
        tmp = path.with_suffix(".part")
        try:
            # check_hash: the file name ends with the first hex digits of its SHA-256
            torch.hub.download_url_to_file(url, str(tmp), hash_prefix=_hash_prefix(file_name), progress=True)
            tmp.replace(path)
            return path
        except Exception as error:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {error}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {file_name}:\n" + "\n".join(errors))


def load_backbone_state_dict(file_name: str) -> dict:
    """Load an ImageNet state dict for a backbone.

    Some of the original files use PyTorch's legacy (tar) format, which the safe
    ``weights_only`` loader rejects. Those are loaded with the full unpickler only after
    their SHA-256 has been checked against the hash in the file name.
    """
    path = backbone_weights_path(file_name)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except RuntimeError as error:
        if "legacy" not in str(error):
            raise
    if not _sha256(path).startswith(_hash_prefix(file_name)):
        raise RuntimeError(f"{path} does not match its expected SHA-256; delete it to download it again")
    return torch.load(path, map_location="cpu", weights_only=False)


def _hash_prefix(file_name: str) -> str:
    return Path(file_name).stem.rsplit("-", 1)[-1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
