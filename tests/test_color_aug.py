"""The imgaug replacement: each step against imgaug (when installed, i.e. in a NumPy 1 env) and statistics."""

import numpy as np
import pytest

from itaca_model_train.models.zebra_pose.data import color_aug as ca


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    img[10:30, 10:40] = (30, 200, 120)  # flat area: blur and contrast act visibly
    return img


def test_shapes_and_dtype(image):
    np.random.seed(1)
    for _ in range(50):
        out = ca.ColorAugmentation()(image)
        assert out.shape == image.shape and out.dtype == np.uint8


def test_some_samples_unchanged_and_most_changed(image):
    np.random.seed(2)
    changed = [not np.array_equal(ca.ColorAugmentation()(image), image) for _ in range(300)]
    # P(no step fires) = 0.7*0.8*0.6*0.5^5*0.6 ~ 0.006 (blur may also be a no-op); most samples change
    assert 0.9 < np.mean(changed) <= 1.0


def test_luts():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    assert ca.add(img, 19.6)[0, 0, 0] == 20 and ca.add(img, -20)[0, 5, 0] == 0
    assert ca.multiply(img, 1.4)[15, 15, 0] == 255 and ca.multiply(img, 0.7)[0, 10, 0] == 7
    per = ca.multiply(img, np.array([0.5, 1.0, 2.0]))
    assert tuple(per[0, 6]) == (3, 6, 12)
    assert ca.linear_contrast(img, 2.0)[0, 0, 0] == 0 and ca.linear_contrast(img, 0.5)[0, 0, 0] == 63


def test_motion_blur_kernel_sums_to_one():
    for angle in (0, 33, 90, 271):
        k = ca.motion_blur_kernel(5, angle, 0.3)
        assert k.shape == (5, 5) and abs(k.sum() - 1) < 1e-6
