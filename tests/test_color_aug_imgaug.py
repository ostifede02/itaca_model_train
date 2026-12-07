"""The imgaug replacement against imgaug itself. imgaug needs NumPy 1, so these run in a separate environment:

    conda create -n imgaug-check -c conda-forge python=3.12 "numpy<2" py-opencv=4.13 imgaug=0.4.0 pytest
    PYTHONPATH=src conda run -n imgaug-check pytest -p no:cacheprovider tests/test_color_aug_imgaug.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

iaa = pytest.importorskip("imgaug.augmenters", reason="imgaug (NumPy 1 only) not installed")

# load the module by path: the package itself needs NumPy 2 dependencies
_spec = importlib.util.spec_from_file_location(
    "color_aug", Path(__file__).parents[1] / "src/itaca_model_train/models/zebra_pose/data/color_aug.py")
ca = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ca)


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    img[10:30, 10:40] = (30, 200, 120)
    return img


def test_add_multiply_contrast_match_imgaug(image):
    from imgaug.augmenters.arithmetic import add_scalar, multiply_scalar
    from imgaug.augmenters.contrast import adjust_contrast_linear

    for v in (-20, -7.4, 0.5, 13.5, 20):
        assert np.array_equal(ca.add(image, v), add_scalar(image, v))
    v3 = np.array([-12.3, 4.5, 19.9])
    assert np.array_equal(ca.add(image, v3), add_scalar(image, v3))
    for m in (0.7, 0.93, 1.17, 1.4):
        assert np.array_equal(ca.multiply(image, m), multiply_scalar(image, m))
    m3 = np.array([0.71, 1.02, 1.39])
    assert np.array_equal(ca.multiply(image, m3), multiply_scalar(image, m3))
    for a in (0.5, 0.88, 1.6, 2.0):
        assert np.array_equal(ca.linear_contrast(image, a), adjust_contrast_linear(image, a))


def test_gaussian_blur_matches_imgaug(image):
    from imgaug.augmenters.blur import blur_gaussian_

    for sigma in (0.0005, 0.2, 0.5, 0.99):
        assert np.array_equal(ca.gaussian_blur(image, sigma), blur_gaussian_(image.copy(), sigma))


def test_motion_blur_kernel_matches_imgaug():
    import imgaug.parameters as iap
    from imgaug.augmenters.blur import _MotionBlurMatrixGenerator
    from imgaug.random import RNG

    for angle in (0.0, 17.0, 45.0, 90.0, 123.4, 200.0, 333.3):
        for direction in (-1.0, -0.2, 0.0, 0.6):
            gen = _MotionBlurMatrixGenerator(iap.Deterministic(5), iap.Deterministic(angle),
                                             iap.Deterministic(direction), 1)
            expected = gen(None, 1, RNG(0))[0]
            np.testing.assert_allclose(ca.motion_blur_kernel(5, angle, direction), expected, atol=2e-3)


def test_dropout_and_salt_pepper_match_imgaug(image):
    from imgaug.augmenters.arithmetic import multiply_elementwise, replace_elementwise_

    rng = np.random.default_rng(3)
    keep = rng.random((3, 4)) < 0.9
    import imgaug

    up = imgaug.imresize_many_images(keep.astype(np.uint16)[None, ..., None], image.shape[:2],
                                     interpolation="nearest")[0]
    assert np.array_equal(ca.coarse_dropout(image, keep), multiply_elementwise(image, up.astype(bool)))
    mask = rng.random(image.shape[:2]) < 0.05
    values = rng.beta(0.5, 0.5, int(mask.sum())) * 255
    expected = replace_elementwise_(image.copy(), mask.astype(np.float32), np.repeat(values, 3))
    assert np.array_equal(ca.salt_and_pepper(image, mask, values), expected)


def test_distribution_matches_imgaug_pipeline(image):
    """Whole sequence: per-pixel statistics over many samples agree with imgaug's ``build_augmentations``."""
    import imgaug

    def imgaug_seq():
        augs = [iaa.Sometimes(0.3, iaa.SaltAndPepper(0.05)), iaa.Sometimes(0.2, iaa.MotionBlur(k=5)),
                iaa.Sometimes(0.4, iaa.CoarseDropout(p=0.1, size_percent=0.05)),
                iaa.Sometimes(0.5, iaa.GaussianBlur(np.random.rand())),
                iaa.Sometimes(0.5, iaa.Add((-20, 20), per_channel=0.3)),
                iaa.Sometimes(0.4, iaa.Invert(0.20, per_channel=True)),
                iaa.Sometimes(0.5, iaa.Multiply((0.7, 1.4), per_channel=0.8)),
                iaa.Sometimes(0.5, iaa.Multiply((0.7, 1.4))),
                iaa.Sometimes(0.5, iaa.LinearContrast((0.5, 2.0), per_channel=0.3))]
        return iaa.Sequential(augs, random_order=False)

    n = 3000
    np.random.seed(5)
    imgaug.seed(5)
    ref = np.stack([imgaug_seq().augment_image(image) for _ in range(n)]).astype(np.float32)
    np.random.seed(6)
    ours = np.stack([ca.ColorAugmentation()(image) for _ in range(n)]).astype(np.float32)
    for stat in (lambda a: a.mean(axis=(1, 2, 3)), lambda a: a.std(axis=(1, 2, 3)),
                 lambda a: (a == 0).mean(axis=(1, 2, 3)), lambda a: (a == 255).mean(axis=(1, 2, 3))):
        r, o = stat(ref), stat(ours)
        # means of the per-image statistic agree within 4 standard errors
        se = np.sqrt(r.var() / n + o.var() / n)
        assert abs(r.mean() - o.mean()) < 4 * se + 1e-6, (r.mean(), o.mean(), se)
