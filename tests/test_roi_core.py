"""Core unit tests for roi_mask accuracy, post-conditions, and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from roi import RoiConfig, roi_mask
from roi.evaluate import compute_metrics


def _make_ellipse_in_noise(
    shape: tuple[int, int] = (256, 256),
    center: tuple[float, float] | None = None,
    radii: tuple[float, float] = (72.0, 56.0),
    noise_std: float = 0.05,
    dtype: np.dtype = np.uint8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic synthetic bright ellipse-in-noise image with ground-truth mask."""
    h, w = shape
    cy, cx = (h / 2.0, w / 2.0) if center is None else center
    ry, rx = radii
    yy, xx = np.ogrid[:h, :w]
    gt_mask = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    rng = np.random.default_rng(seed)
    clean = np.where(gt_mask, 0.80, 0.15)
    noisy = np.clip(clean + rng.normal(0.0, noise_std, size=(h, w)), 0.0, 1.0)

    if dtype == np.uint8:
        img = np.round(noisy * 255.0).astype(np.uint8)
    elif dtype == np.uint16:
        img = np.round(noisy * 65535.0).astype(np.uint16)
    else:
        img = noisy.astype(dtype)
    return img, gt_mask


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_synthetic_ellipse_dice_above_095(dtype: np.dtype) -> None:
    """Classical LoG pipeline achieves Dice > 0.95 on synthetic ellipse-in-noise."""
    img, gt_mask = _make_ellipse_in_noise(shape=(256, 256), dtype=dtype, noise_std=0.04)
    cfg = RoiConfig(organ="brain", log_sigma=2.5, denoise_sigma=1.0, margin_px=2, border_px=8)
    pred = roi_mask(img, cfg)
    metrics = compute_metrics(pred, gt_mask)
    assert metrics["dice"] > 0.95, f"Expected Dice > 0.95 for {dtype}, got {metrics}"
    assert metrics["leakage"] < 0.03


def test_skimage_contour_backend_ellipse_dice() -> None:
    """Verify skimage.measure.find_contours backend also achieves Dice > 0.95."""
    img, gt_mask = _make_ellipse_in_noise(shape=(256, 256), dtype=np.uint8, noise_std=0.03)
    cfg = RoiConfig(
        organ="brain",
        contour_backend="skimage",
        log_sigma=2.5,
        denoise_sigma=1.0,
        margin_px=2,
        border_px=8,
    )
    pred = roi_mask(img, cfg)
    metrics = compute_metrics(pred, gt_mask)
    assert metrics["dice"] > 0.95, f"Expected Dice > 0.95 for skimage backend, got {metrics}"


@pytest.mark.parametrize("shape", [(200, 260), (256, 256), (128, 96)])
@pytest.mark.parametrize("border_px", [0, 8, 14])
def test_postconditions_shape_dtype_immutability_and_border(
    shape: tuple[int, int],
    border_px: int,
) -> None:
    """Assert HxW shape, bool dtype, input immutability, and zeroed outer border_px frame."""
    h, w = shape
    img, _ = _make_ellipse_in_noise(
        shape=shape,
        radii=(h * 0.46, w * 0.46),  # Deliberately approach edges to test border clamping.
        dtype=np.uint8,
    )
    snapshot = img.copy()
    img.setflags(write=False)

    cfg = RoiConfig(organ="brain", border_px=border_px, margin_px=2)
    mask = roi_mask(img, cfg)

    assert mask.shape == shape
    assert mask.dtype == np.bool_
    assert np.array_equal(img, snapshot)

    if border_px > 0:
        bh = min(border_px, h)
        bw = min(border_px, w)
        assert not np.any(mask[:bh, :])
        assert not np.any(mask[h - bh :, :])
        assert not np.any(mask[:, :bw])
        assert not np.any(mask[:, w - bw :])


def test_non_contiguous_input_and_constant_image() -> None:
    """Non-contiguous array views and uniform blank images satisfy all post-conditions."""
    full_img, _ = _make_ellipse_in_noise(shape=(256, 256), dtype=np.uint16)
    strided = full_img[::2, ::2]
    snapshot = strided.copy()
    mask = roi_mask(strided, RoiConfig(organ="brain"))
    assert mask.shape == strided.shape
    assert mask.dtype == np.bool_
    assert np.array_equal(strided, snapshot)

    blank = np.full((128, 128), 42, dtype=np.uint8)
    blank_mask = roi_mask(blank, RoiConfig(organ="lungs"))
    assert blank_mask.shape == (128, 128)
    assert blank_mask.dtype == np.bool_
    assert not np.any(blank_mask)


def test_determinism() -> None:
    """Repeated invocations on identical input and config yield bit-identical masks."""
    img, _ = _make_ellipse_in_noise(shape=(256, 256), noise_std=0.06, seed=99)
    cfg = RoiConfig(organ="brain", log_sigma=2.5)
    m1 = roi_mask(img, cfg)
    m2 = roi_mask(img, cfg)
    assert np.array_equal(m1, m2)
