"""Bounding-box padding/jitter and region-of-interest cropping.

Refactored from ``bop_dataset_pytorch.py`` and ``common_ops.compute_original_mask``.
Boxes are ``[x, y, w, h]`` in pixels. All integer truncations of the original are kept,
because the network and the 2D-3D mapping depend on the exact crop.

Resize methods:

* ``crop_resize``: crop the (clipped) box and resize it to a square, which changes the
  aspect ratio (paper configs);
* ``crop_square_resize``: square box around the box centre, zero-padded outside the
  image (BOP configs);
* ``crop_resize_by_warp_affine``: square crop through an affine warp.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

ResizeMethod = Literal["crop_resize", "crop_square_resize", "crop_resize_by_warp_affine"]
RESIZE_METHODS: tuple[str, ...] = ("crop_resize", "crop_square_resize", "crop_resize_by_warp_affine")


def pad_bbox(bbox: np.ndarray, padding_ratio: float) -> np.ndarray:
    """Scale a box around its centre (test time)."""
    x1, y1 = bbox[0], bbox[1]
    x2, y2 = bbox[0] + bbox[2], bbox[1] + bbox[3]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    padded_w = int((x2 - x1) * padding_ratio)
    padded_h = int((y2 - y1) * padding_ratio)
    return np.array([int(cx - padded_w / 2), int(cy - padded_h / 2), int(padded_w), int(padded_h)])


def jitter_bbox(bbox: np.ndarray, padding_ratio: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Random scale (+-25%) and shift (+-25% of the size) plus padding (training).

    ``rng=None`` uses NumPy's global generator, as the original ``aug_Bbox`` did.
    """
    random_sample = np.random.random_sample if rng is None else rng.random
    x1, y1 = bbox[0], bbox[1]
    x2, y2 = bbox[0] + bbox[2], bbox[1] + bbox[3]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bh, bw = y2 - y1, x2 - x1
    scale_ratio = 1 + 0.25 * (2 * random_sample() - 1)
    shift_ratio = 0.25 * (2 * random_sample(2) - 1)
    center = np.array([cx + bw * shift_ratio[0], cy + bh * shift_ratio[1]])
    new_w = int(bw * scale_ratio * padding_ratio)
    new_h = int(bh * scale_ratio * padding_ratio)
    return np.array([int(center[0] - new_w / 2), int(center[1] - new_h / 2), new_w, new_h])


def crop_resize(image: np.ndarray, bbox: np.ndarray, crop_size: int, interpolation: int) -> np.ndarray:
    """Crop the box clipped to the image and resize it to ``crop_size`` x ``crop_size``."""
    x1 = max(0, bbox[0])
    x2 = min(image.shape[1], bbox[0] + bbox[2])
    y1 = max(0, bbox[1])
    y2 = min(image.shape[0], bbox[1] + bbox[3])
    return cv2.resize(image[y1:y2, x1:x2], (crop_size, crop_size), interpolation=interpolation)


def _square_corners(bbox: np.ndarray) -> tuple[int, int, int, int]:
    x1, bw = bbox[0], bbox[2]
    y1, bh = bbox[1], bbox[3]
    x2, y2 = x1 + bw, y1 + bh
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    if bh > bw:
        x1, x2 = cx - bh / 2, cx + bh / 2
    else:
        y1, y2 = cy - bw / 2, cy + bw / 2
    return int(x1), int(y1), int(x2), int(y2)


def crop_square_resize(image: np.ndarray, bbox: np.ndarray, crop_size: int, interpolation: int) -> np.ndarray:
    """Crop a square around the box centre (zero outside the image) and resize it."""
    bw, bh = bbox[2], bbox[3]
    x1, y1, x2, y2 = _square_corners(bbox)
    side = max(bh, bw)
    roi = np.zeros((side, side) + image.shape[2:], dtype=image.dtype)
    roi_x1 = max(0 - x1, 0)
    x1 = max(x1, 0)
    roi_x2 = roi_x1 + min(image.shape[1] - x1, x2 - x1)
    roi_y1 = max(0 - y1, 0)
    y1 = max(y1, 0)
    roi_y2 = roi_y1 + min(image.shape[0] - y1, y2 - y1)
    x2 = min(x2, image.shape[1])
    y2 = min(y2, image.shape[0])
    roi[roi_y1:roi_y2, roi_x1:roi_x2] = image[y1:y2, x1:x2]
    return cv2.resize(roi, (crop_size, crop_size), interpolation=interpolation)


def _affine_transform(center: np.ndarray, scale: float, output_size: int) -> np.ndarray:
    """``GDR_Net_Augmentation.get_affine_transform`` for rot=0, shift=0, square output."""
    src_w = scale
    dst_w = output_size
    src_dir = np.array([0.0, src_w * -0.5])  # float64, as get_dir() returned in the original
    dst_dir = np.array([0, dst_w * -0.5], np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + src_dir
    dst[0, :] = [dst_w * 0.5, dst_w * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_w * 0.5], np.float32) + dst_dir
    src[2, :] = _third_point(src[0, :], src[1, :])
    dst[2, :] = _third_point(dst[0, :], dst[1, :])
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def crop_resize_by_warp_affine(image: np.ndarray, bbox: np.ndarray, crop_size: int, interpolation: int) -> np.ndarray:
    """Square crop around the box centre through ``cv2.warpAffine``."""
    x1, bw = bbox[0], bbox[2]
    y1, bh = bbox[1], bbox[3]
    center = np.array([0.5 * (x1 + x1 + bw), 0.5 * (y1 + y1 + bh)])
    scale = min(max(bh, bw), max(image.shape[0], image.shape[1])) * 1.0
    trans = _affine_transform(center, scale, crop_size)
    return cv2.warpAffine(image, trans, (crop_size, crop_size), flags=interpolation)


def get_roi(image: np.ndarray, bbox: np.ndarray, crop_size: int, interpolation: int,
            resize_method: ResizeMethod) -> np.ndarray:
    """Crop ``bbox`` from ``image`` with the given method."""
    if resize_method == "crop_resize":
        return crop_resize(image, bbox, crop_size, interpolation)
    if resize_method == "crop_square_resize":
        return crop_square_resize(image, bbox, crop_size, interpolation)
    if resize_method == "crop_resize_by_warp_affine":
        return crop_resize_by_warp_affine(image, bbox, crop_size, interpolation)
    raise ValueError(f"unknown resize method {resize_method!r}, expected one of {RESIZE_METHODS}")


def final_bbox(bbox: np.ndarray, resize_method: ResizeMethod, image_width: int, image_height: int) -> np.ndarray:
    """The box actually covered by the crop, used to map crop pixels back to the image."""
    if resize_method in ("crop_square_resize", "crop_resize_by_warp_affine"):
        x1, y1, x2, y2 = _square_corners(bbox)
    elif resize_method == "crop_resize":
        x1 = int(max(bbox[0], 0))
        y1 = int(max(bbox[1], 0))
        x2 = int(min(bbox[0] + bbox[2], image_width))
        y2 = int(min(bbox[1] + bbox[3], image_height))
    else:
        raise ValueError(f"unknown resize method {resize_method!r}")
    return np.array([x1, y1, x2 - x1, y2 - y1])


def crop_to_image_coordinates(pixels_xy: np.ndarray, bbox: np.ndarray, crop_size: int) -> np.ndarray:
    """Map ``(N, 2)`` pixel positions in a crop back to the image (truncated to int)."""
    ratio_x = bbox[2] / crop_size
    ratio_y = bbox[3] / crop_size
    x = (ratio_x * pixels_xy[:, 0] + bbox[0]).astype(int)
    y = (ratio_y * pixels_xy[:, 1] + bbox[1]).astype(int)
    return np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1)), 1)


def paste_mask(bbox: np.ndarray, image_height: int, image_width: int, mask: np.ndarray) -> np.ndarray:
    """Paste a square crop mask back into a full-size image (``compute_original_mask``).

    Note: like the original, this assumes a square crop (``crop_square_resize``).
    """
    x_offset = -bbox[0] if bbox[0] < 0 else 0
    y_offset = -bbox[1] if bbox[1] < 0 else 0
    side = max(bbox[2], bbox[3])
    full = np.zeros((image_height, image_width), dtype=np.uint8)
    max_x = min(image_width, bbox[0] + side)
    max_y = min(image_height, bbox[1] + side)
    resize_x = min(image_width - bbox[0], side)
    resize_y = min(image_height - bbox[1], side)
    resized = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST)
    full[bbox[1] + y_offset:max_y, bbox[0] + x_offset:max_x] = resized[y_offset:resize_y, x_offset:resize_x]
    return full


def crop_mask_to_image(mask: np.ndarray, bbox: np.ndarray, resize_method: ResizeMethod, image_height: int,
                       image_width: int) -> np.ndarray:
    """Paste a predicted crop mask into a full-size uint8 image for any resize method.

    Square methods use :func:`paste_mask` (unchanged behaviour). For ``crop_resize`` the
    crop is not square, so the mask is resized to the box's width and height (the
    original always pasted a square, which misplaced the mask for non-square boxes).
    """
    if resize_method != "crop_resize":
        return paste_mask(bbox, image_height, image_width, mask)
    full = np.zeros((image_height, image_width), dtype=np.uint8)
    x, y, w, h = (int(v) for v in bbox)
    if w <= 0 or h <= 0:
        return full
    full[y:y + h, x:x + w] = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return full
