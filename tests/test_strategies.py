"""Tests for pluggable organ-selection strategies (chest X-ray lungs, head CT, brain MRI)."""

from __future__ import annotations

import numpy as np

from roi import RoiConfig, register_strategy, roi_mask
from roi.evaluate import compute_metrics


def _make_synthetic_cxr(
    shape: tuple[int, int] = (512, 512),
    weak_diaphragm: bool = False,
    with_collimation_bars: bool = True,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic synthetic frontal CXR phantom with shoulders, ribs, heart, and 2 lungs."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    yn = yy / float(h)
    xn = xx / float(w)

    # Outer torso silhouette (shoulders/neck/chest wall enclosing the lungs, dark outside shoulders).
    torso = ((xn - 0.50) / 0.42) ** 2 + ((yn - 0.56) / 0.44) ** 2 <= 1.0
    torso |= (np.abs(xn - 0.50) < 0.38) & (yn >= 0.40)
    torso |= (np.abs(xn - 0.50) < 0.14) & (yn >= 0.08)
    if with_collimation_bars:
        torso[:, : int(0.06 * w)] = False
        torso[:, int(0.94 * w) :] = False

    # Right lung (image left) and left lung (image right) enclosed inside ribcage/shoulders.
    right_lung = ((xn - 0.33) / 0.115) ** 2 + ((yn - 0.47) / 0.22) ** 2 <= 1.0
    left_lung = ((xn - 0.67) / 0.115) ** 2 + ((yn - 0.47) / 0.22) ** 2 <= 1.0
    heart = ((xn - 0.54) / 0.08) ** 2 + ((yn - 0.58) / 0.12) ** 2 <= 1.0
    lungs = (right_lung | left_lung) & (~heart) & torso

    img = np.where(torso, 0.72, 0.04)
    img = np.where(lungs, 0.22, img)

    # Add spine + mediastinum brightness and faint ribs across the lungs.
    spine = np.abs(xn - 0.50) < 0.04
    img = np.where(spine & torso, 0.85, img)
    rib_wave = 0.045 * np.sin(2.0 * np.pi * yn * 10.0) * torso
    img = img + rib_wave

    if weak_diaphragm:
        # Lower contrast below the lung bases to stress edge breaks.
        fade = np.clip((yn - 0.58) / 0.20, 0.0, 1.0)
        img = np.where(torso & (~lungs), img - 0.24 * fade, img)

    rng = np.random.default_rng(seed)
    img = np.clip(img + rng.normal(0.0, 0.025, size=(h, w)), 0.0, 1.0)
    return np.round(img * 255.0).astype(np.uint8), lungs


def _make_synthetic_head_ct(shape: tuple[int, int] = (256, 256), seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic axial head CT slice: air outside, bright skull ring, gray brain inside."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist_outer = ((yy - cy) / (0.38 * h)) ** 2 + ((xx - cx) / (0.34 * w)) ** 2
    dist_inner = ((yy - cy) / (0.31 * h)) ** 2 + ((xx - cx) / (0.27 * w)) ** 2

    head_outer = dist_outer <= 1.0
    brain_gt = dist_inner <= 1.0
    skull_ring = head_outer & (~brain_gt)

    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.03, dtype=np.float64)
    img[skull_ring] = 0.92
    img[brain_gt] = 0.40
    img = np.clip(img + rng.normal(0.0, 0.02, size=(h, w)), 0.0, 1.0)
    return np.round(img * 255.0).astype(np.uint8), brain_gt


def test_two_largest_dark_regions_cxr_both_lungs() -> None:
    """CXR strategy selects both lungs while excluding dark external shoulder air."""
    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=False)
    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(img, cfg)
    metrics = compute_metrics(pred, gt_lungs)

    assert metrics["dice"] > 0.90, f"Unexpectedly low CXR Dice: {metrics}"
    assert metrics["leakage"] < 0.08, f"Leakage too high: {metrics}"
    # Confirm dark outside corners were NOT selected.
    assert not np.any(pred[:40, :40])
    assert not np.any(pred[:40, -40:])


def test_two_largest_dark_regions_weak_diaphragm_fallback() -> None:
    """Fallback preserves recall when lower lung borders have weak edge contrast."""
    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=True, seed=21)
    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(img, cfg)
    metrics = compute_metrics(pred, gt_lungs)

    assert metrics["dice"] > 0.85, f"Unexpectedly low weak-diaphragm Dice: {metrics}"
    assert metrics["leakage"] < 0.12


def test_two_largest_dark_regions_white_frame_and_marker() -> None:
    """White outer film frame + L marker does not trap external corner air as lung ROI."""
    import cv2

    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), with_collimation_bars=False, seed=33)
    img_framed = img.copy()
    img_framed[:6, :] = 250
    img_framed[-6:, :] = 250
    img_framed[:, :6] = 250
    img_framed[:, -6:] = 250
    cv2.putText(img_framed, "L", (430, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 250, 3)

    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(img_framed, cfg)
    metrics = compute_metrics(pred, gt_lungs)

    assert metrics["dice"] > 0.90, f"White-framed CXR Dice too low: {metrics}"
    assert metrics["leakage"] < 0.08
    assert not np.any(pred[8:70, 8:70])
    assert not np.any(pred[8:70, -70:-8])


def test_two_largest_dark_regions_tight_crop_and_stamp() -> None:
    """Tightly cropped top/bottom lungs with bright 'PA ERECT' stamp are not discarded."""
    import cv2

    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=True, seed=55)
    # Crop vertically so lung apices touch top rows and bases approach bottom rows,
    # and stamp a bright 255 white 'PA ERECT' marker box at upper right.
    cropped_img = img[95:420, :].copy()
    cropped_gt = gt_lungs[95:420, :].copy()
    cropped_img = cv2.resize(cropped_img, (512, 512), interpolation=cv2.INTER_AREA)
    cropped_gt = cv2.resize(
        cropped_gt.astype(np.uint8) * 255, (512, 512), interpolation=cv2.INTER_NEAREST
    ) > 0
    cv2.rectangle(cropped_img, (410, 22), (485, 60), 255, thickness=-1)

    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(cropped_img, cfg)
    metrics = compute_metrics(pred, cropped_gt)

    assert metrics["dice"] > 0.80, f"Tightly cropped CXR Dice too low: {metrics}"
    assert metrics["leakage"] < 0.25


def test_inner_of_bone_ring_head_ct() -> None:
    """Head CT strategy extracts brain parenchyma inside the bright skull ring."""
    img, brain_gt = _make_synthetic_head_ct(shape=(256, 256))
    cfg = RoiConfig(organ="brain_ct", log_sigma=2.0, denoise_sigma=0.8, margin_px=1, border_px=8)
    pred = roi_mask(img, cfg)
    metrics = compute_metrics(pred, brain_gt)

    assert metrics["dice"] > 0.90, f"Unexpectedly low head CT Dice: {metrics}"
    # Skull pixels outside brain should mostly remain excluded.
    assert metrics["precision"] > 0.85


def test_custom_pluggable_strategy_registration() -> None:
    """Custom strategy functions can be plugged in via register_strategy."""

    def center_box_strategy(candidates, img_norm, log_resp, cfg):
        del candidates, log_resp, cfg
        h, w = img_norm.shape
        m = np.zeros((h, w), dtype=bool)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        return m

    register_strategy("test_center_box", center_box_strategy)
    img = np.zeros((100, 120), dtype=np.uint8)
    mask = roi_mask(img, RoiConfig(strategy="test_center_box", border_px=8, margin_px=0))
    assert mask.shape == (100, 120)
    assert np.count_nonzero(mask) > 0
    assert not np.any(mask[:8, :])


def test_two_largest_dark_regions_rib_split_retains_both_lobes() -> None:
    """Rib ridge splitting one lung into upper/lower lobes retains both lobes rather than dropping one."""
    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=False, seed=71)
    # Paint a bright 16 px horizontal bar across only the right-side (viewer-left=False, left lung) lobe.
    rib_split = img.copy()
    rib_split[220:236, 260:420] = 225

    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(rib_split, cfg)
    metrics = compute_metrics(pred, gt_lungs)
    assert metrics["dice"] > 0.75, f"Rib-split CXR Dice too low: {metrics}"
    assert metrics["leakage"] < 0.15, f"Rib-split lobe lost: {metrics}"


def test_two_largest_dark_regions_unilateral_opacity_symmetry() -> None:
    """Severe unilateral opacification recovers contralateral lung coverage via midline symmetry."""
    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=False, seed=83)
    h, w = img.shape
    opacified = img.copy()
    # Replace viewer-right lung (gt[:, w//2:]) with near-torso tissue intensity (~0.68 = 173).
    right_lung_gt = gt_lungs.copy()
    right_lung_gt[:, : w // 2] = False
    opacified[right_lung_gt] = 175

    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred = roi_mask(opacified, cfg)
    metrics = compute_metrics(pred, gt_lungs)
    assert np.count_nonzero(pred[:, w // 2 :]) > 0.05 * h * w
    assert metrics["leakage"] < 0.25, f"Unilateral opacity symmetry failed: {metrics}"


def test_two_largest_dark_regions_merged_bilateral_splits_at_spine() -> None:
    """Merged bilateral dark lungs spanning across midline split cleanly at the spine into 2 hulls."""
    from roi import roi_mask_with_polygons

    img, gt_lungs = _make_synthetic_cxr(shape=(512, 512), weak_diaphragm=True, seed=91)
    bridged = img.copy()
    # Bridge upper apices lightly across midline while spine center remains brighter than lung wings.
    bridged[175:195, 220:292] = 75

    cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, margin_px=2, border_px=8)
    pred, polys = roi_mask_with_polygons(bridged, cfg)
    metrics = compute_metrics(pred, gt_lungs)
    assert len(polys) == 2
    assert metrics["leakage"] < 0.15, f"Merged bilateral leakage too high: {metrics}"
