"""GDR-Net colour augmentation used by zebra_pose, on NumPy + OpenCV (replaces imgaug).

imgaug 0.4 does not run with NumPy 2, so ``build_augmentations`` of the original code is
reimplemented here with the same augmenters, probabilities, parameter distributions and
uint8 arithmetic (``tests/test_color_aug.py`` checks each step against imgaug when it is
installed). Random numbers come from NumPy's global generator, which the training data
loader seeds per worker; the streams differ from imgaug's, the distributions do not.

Steps, in order (each applied with its own probability):

==================================  ====  ===========================================
augmenter (imgaug)                  p     here
==================================  ====  ===========================================
SaltAndPepper(0.05)                 0.3   :func:`salt_and_pepper` (if enabled)
MotionBlur(k=5)                     0.2   :func:`motion_blur` (if enabled)
CoarseDropout(0.1, size_percent=.05) 0.4  :func:`coarse_dropout`
GaussianBlur(sigma)                 0.5   :func:`gaussian_blur`, sigma drawn when built
Add((-20, 20), per_channel=0.3)     0.5   :func:`add`
Invert(0.2, per_channel=True)       0.4   :func:`invert`
Multiply((0.7, 1.4), per_channel=.8) 0.5  :func:`multiply`
Multiply((0.7, 1.4))                0.5   :func:`multiply`
LinearContrast((0.5, 2), per_ch=.3) 0.5   :func:`linear_contrast`
==================================  ====  ===========================================
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

_LEVELS = np.arange(256, dtype=np.float32)


def _lut(image: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """Apply a (256,) table to all channels or a (256, C) table per channel."""
    if tables.ndim == 1:
        return cv2.LUT(image, tables)
    return np.stack([cv2.LUT(image[..., c], tables[:, c]) for c in range(image.shape[2])], axis=-1)


def _channel_values(sample: Callable[[int], np.ndarray], per_channel: bool, channels: int) -> np.ndarray:
    """One value for all channels, or one per channel (imgaug's ``per_channel``)."""
    return sample(channels) if per_channel else sample(1)[0]


# ---------------------------------------------------------------------------- deterministic operations
def add(image: np.ndarray, value: float | np.ndarray) -> np.ndarray:
    """``iaa.Add``: value rounded to an integer, result clipped to [0, 255]."""
    value = np.clip(np.round(value), -255, 255).astype(np.int16)
    tables = np.arange(256, dtype=np.int16)[:, None] + value if np.ndim(value) else np.arange(256) + int(value)
    return _lut(image, np.clip(tables, 0, 255).astype(np.uint8))


def multiply(image: np.ndarray, factor: float | np.ndarray) -> np.ndarray:
    """``iaa.Multiply``: float32 product, clipped and truncated to uint8."""
    factor = np.float32(factor) if not np.ndim(factor) else np.asarray(factor, np.float32)
    tables = _LEVELS[:, None] * factor if np.ndim(factor) else _LEVELS * factor
    return _lut(image, np.clip(tables, 0, 255).astype(np.uint8))


def linear_contrast(image: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """``iaa.LinearContrast``: ``127 + alpha * (v - 127)``, clipped and truncated to uint8."""
    alpha = np.float32(alpha) if not np.ndim(alpha) else np.asarray(alpha, np.float32)
    tables = 127 + (alpha * (_LEVELS[:, None] - 127) if np.ndim(alpha) else alpha * (_LEVELS - 127))
    return _lut(image, np.clip(tables, 0, 255).astype(np.uint8))


def invert(image: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """``iaa.Invert``: ``255 - v`` in the channels where ``channels`` is True."""
    out = image.copy()
    out[..., channels] = 255 - out[..., channels]
    return out


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """``iaa.GaussianBlur``: OpenCV kernel of size ``max(3.3 sigma, 5)`` (odd), reflect-101 border."""
    if sigma <= 1e-3:
        return image
    ksize = int(max(3.3 * sigma if sigma < 3 else (2.9 * sigma if sigma < 5 else 2.6 * sigma), 5))
    ksize += 1 - ksize % 2
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def motion_blur_kernel(k: int, angle: float, direction: float) -> np.ndarray:
    """``iaa.MotionBlur`` kernel: a vertical line weighted from ``direction`` to its opposite,
    rotated by ``angle`` degrees (bilinear, on the uint8-quantized kernel as imgaug does)."""
    k = k if k % 2 else k + 1
    d = (np.clip(direction, -1.0, 1.0) + 1.0) / 2.0
    kernel = np.zeros((k, k), np.float32)
    kernel[:, k // 2] = np.linspace(d, 1.0 - d, num=k)
    quantized = (kernel * 255).astype(np.uint8)
    center = ((k - 1) / 2, (k - 1) / 2)
    rotation = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated = cv2.warpAffine(quantized, rotation, (k, k), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    kernel = rotated.astype(np.float32) / 255.0
    return kernel / kernel.sum()


def motion_blur(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(image, -1, kernel)


def coarse_dropout(image: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``iaa.CoarseDropout``: zero the pixels of the cells where the low-resolution ``keep`` mask is 0."""
    h, w = image.shape[:2]
    mask = cv2.resize(keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return image * mask[..., None]


def salt_and_pepper(image: np.ndarray, mask: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``iaa.SaltAndPepper``: replace the pixels in ``mask`` (all channels) by ``values`` (one per pixel)."""
    out = image.copy()
    out[mask] = np.clip(np.round(values), 0, 255).astype(np.uint8)[:, None]
    return out


# ---------------------------------------------------------------------------- random augmentation
class ColorAugmentation:
    """The augmentation sequence of one training sample (``build_augmentations`` + ``augment_image``).

    Like the original, the Gaussian blur sigma is drawn once when the sequence is built
    (``np.random.rand()``), so build one per sample.
    """

    def __init__(self, pepper_salt: bool = True, motion_blur: bool = True) -> None:
        self.pepper_salt, self.motion_blur = pepper_salt, motion_blur
        self.blur_sigma = float(np.random.rand())

    def __call__(self, image: np.ndarray) -> np.ndarray:
        rng = np.random
        h, w, c = image.shape

        def uniform(low: float, high: float) -> Callable[[int], np.ndarray]:
            return lambda n: rng.uniform(low, high, n)

        if self.pepper_salt and rng.rand() < 0.3:
            mask = rng.rand(h, w) < 0.05
            image = salt_and_pepper(image, mask, rng.beta(0.5, 0.5, int(mask.sum())) * 255)
        if self.motion_blur and rng.rand() < 0.2:
            image = motion_blur(image, motion_blur_kernel(5, rng.uniform(0, 360), rng.uniform(-1, 1)))
        if rng.rand() < 0.4:
            keep = rng.rand(max(int(0.05 * h), 3), max(int(0.05 * w), 3)) < 0.9
            image = coarse_dropout(image, keep)
        if rng.rand() < 0.5:
            image = gaussian_blur(image, self.blur_sigma)
        if rng.rand() < 0.5:
            image = add(image, _channel_values(uniform(-20, 20), rng.rand() < 0.3, c))
        if rng.rand() < 0.4:
            image = invert(image, rng.rand(c) < 0.2)
        if rng.rand() < 0.5:
            image = multiply(image, _channel_values(uniform(0.7, 1.4), rng.rand() < 0.8, c))
        if rng.rand() < 0.5:
            image = multiply(image, uniform(0.7, 1.4)(1)[0])
        if rng.rand() < 0.5:
            image = linear_contrast(image, _channel_values(uniform(0.5, 2.0), rng.rand() < 0.3, c))
        return image
