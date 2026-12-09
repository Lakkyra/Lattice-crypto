"""Organ-agnostic whole-body and CT lung ROI extraction policies.

Keeps the existing classical X-ray lung ROI extractor untouched while providing:
- ``extract_body_roi``: fails-closed whole-body ROI for X-ray (normalized) and CT (HU).
- ``extract_ct_lungs_roi``: classical chest-CT lung ROI inside the body mask.
- ``resolve_modality``: auto-detection of CT HU vs X-ray intensity images.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage import filters, measure, segmentation

from .config import RoiConfig
from .io import normalize_float01

logger = logging.getLogger(__name__)

VALID_ROI_POLICIES: tuple[str, ...] = ("organ", "body")
VALID_MODALITIES: tuple[str, ...] = ("auto", "xray", "ct")
VALID_BORDER_POLICIES: tuple[str, ...] = ("clear", "none")
VALID_HULL_POLICIES: tuple[str, ...] = ("auto", "always", "never")
SOLIDITY_HULL_THRESHOLD: float = 0.80


@dataclass(frozen=True)
class PolicyOutput:
    """Mask plus QA and geometric diagnostics returned by policy extractors."""

    mask: np.ndarray
    modality: str
    in_hu: bool
    roi_fraction: float
    solidity: float
    hull_inflation: float
    touches_border: bool
    border_pixel_frac: float
    qa_failed: bool
    qa_reason: str | None = None
    body_filled_mask: np.ndarray | None = None


def prepare_2d_array(img: np.ndarray, cfg: RoiConfig) -> np.ndarray:
    """Return a clean read-only 2D view/slice of ``img`` without mutating the caller's array."""
    arr = np.asarray(img)
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        axis = int(cfg.slice_axis)
        if not (0 <= axis < 3):
            raise ValueError(f"slice_axis must be in {{0, 1, 2}}, got {axis}")
        idx = arr.shape[axis] // 2 if cfg.slice_index is None else int(cfg.slice_index)
        idx = max(0, min(arr.shape[axis] - 1, idx))
        arr = np.take(arr, idx, axis=axis)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (or sliceable 3D) grayscale image, got shape {img.shape}")
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Image dimensions must be >= 2x2, got {arr.shape}")
    return arr


def resolve_modality(
    arr2d: np.ndarray,
    cfg: RoiConfig,
    dicom_modality: str | None = None,
) -> tuple[str, bool]:
    """Determine effective modality (``'ct'`` or ``'xray'``) and whether pixels are in HU."""
    finite = arr2d[np.isfinite(arr2d)] if np.issubdtype(arr2d.dtype, np.floating) else arr2d
    is_signed_or_float = np.issubdtype(arr2d.dtype, np.signedinteger) or np.issubdtype(
        arr2d.dtype, np.floating
    )
    min_val = float(np.min(finite)) if finite.size > 0 else 0.0
    max_val = float(np.max(finite)) if finite.size > 0 else 0.0

    # HU images have negative air values (typically <= -500 HU, well below -100 HU)
    # stored in signed integers or floating point.
    looks_like_hu = bool(is_signed_or_float and min_val <= -100.0 and (max_val - min_val) > 50.0)

    if cfg.modality == "xray":
        return "xray", False
    if cfg.modality == "ct":
        in_hu = bool(is_signed_or_float and min_val <= -50.0)
        return "ct", in_hu

    # cfg.modality == "auto"
    if dicom_modality is not None and dicom_modality.upper() == "CT":
        in_hu = bool(is_signed_or_float and min_val <= -50.0)
        return "ct", in_hu
    if looks_like_hu:
        return "ct", True
    return "xray", False


def _elliptical_kernel(radius: int) -> np.ndarray:
    """Create an odd-sized elliptical structuring element."""
    r = max(1, int(radius))
    k = 2 * r + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _border_metrics(mask: np.ndarray, border_px: int) -> tuple[bool, float]:
    """Compute whether ``mask`` touches the outer 1-px edge and fraction in ``border_px``."""
    h, w = mask.shape
    touches_edge = bool(
        np.any(mask[0, :]) or np.any(mask[-1, :]) or np.any(mask[:, 0]) or np.any(mask[:, -1])
    )
    n_mask = int(np.count_nonzero(mask))
    if n_mask == 0 or border_px <= 0:
        return touches_edge, 0.0
    bh = min(border_px, h)
    bw = min(border_px, w)
    frame = np.zeros((h, w), dtype=bool)
    frame[:bh, :] = True
    frame[h - bh :, :] = True
    frame[:, :bw] = True
    frame[:, w - bw :] = True
    n_in_frame = int(np.count_nonzero(mask & frame))
    return touches_edge, float(n_in_frame / n_mask)


def _clear_outer_frame(mask: np.ndarray, border_px: int) -> np.ndarray:
    """Zero out an outer frame of width ``border_px``."""
    if border_px <= 0:
        return mask
    h, w = mask.shape
    out = mask.copy()
    bh = min(border_px, h)
    bw = min(border_px, w)
    out[:bh, :] = False
    out[h - bh :, :] = False
    out[:, :bw] = False
    out[:, w - bw :] = False
    return out


def _apply_margin_dilation(mask: np.ndarray, margin_px: int) -> np.ndarray:
    """Dilate boolean mask with an elliptical kernel of radius ``margin_px``."""
    if margin_px <= 0 or not np.any(mask):
        return mask
    kernel = _elliptical_kernel(margin_px)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _remove_ct_couch_components(
    props: list[measure._regionprops.RegionProperties],
    h: int,
    w: int,
) -> list[measure._regionprops.RegionProperties]:
    """Filter elongated CT table/couch strips near the bottom border, preserving body and limbs."""
    if len(props) <= 1:
        return props
    main_prop = max(props, key=lambda p: p.area)
    main_cy = float(main_prop.centroid[0])
    filtered: list[measure._regionprops.RegionProperties] = []
    for prop in props:
        if prop.label == main_prop.label:
            filtered.append(prop)
            continue
        minr, minc, maxr, maxc = prop.bbox
        bh = max(1, maxr - minr)
        bw = max(1, maxc - minc)
        cy = float(prop.centroid[0])
        aspect = float(bw / bh)
        ecc = float(prop.eccentricity)
        is_bottom_strip = (
            cy > max(0.65 * h, main_cy)
            and minr > main_cy
            and bw >= 0.30 * w
            and (aspect >= 3.0 or ecc >= 0.90)
        )
        if is_bottom_strip:
            logger.debug(
                "Removed CT couch candidate label=%d bbox=%s aspect=%.2f ecc=%.3f",
                prop.label,
                prop.bbox,
                aspect,
                ecc,
            )
            continue
        filtered.append(prop)
    return filtered if filtered else props


def _apply_selective_hull(
    mask: np.ndarray,
    hull_policy: str,
    solidity_threshold: float = SOLIDITY_HULL_THRESHOLD,
) -> tuple[np.ndarray, float, float]:
    """Apply per-component convex hull when solidity meets threshold; return mask, solidity, inflation."""
    if not np.any(mask):
        return mask.copy(), 1.0, 1.0

    labels = measure.label(mask, connectivity=2)
    props = measure.regionprops(labels)
    if not props:
        return mask.copy(), 1.0, 1.0

    out = np.zeros_like(mask, dtype=bool)
    total_region_area = 0
    total_raw_hull_area = 0
    total_applied_area = 0

    for prop in props:
        region_area = int(prop.area)
        convex_img = prop.image_convex
        hull_area = max(region_area, int(np.count_nonzero(convex_img)))
        solidity = float(region_area / hull_area) if hull_area > 0 else 1.0
        inflation = float(hull_area / region_area) if region_area > 0 else 1.0

        use_hull = (hull_policy == "always") or (
            hull_policy == "auto" and solidity >= solidity_threshold
        )
        logger.debug(
            "ROI hull check: label=%d area=%d hull_area=%d hull_area/region_area=%.4f "
            "solidity=%.4f applied=%s",
            prop.label,
            region_area,
            hull_area,
            inflation,
            solidity,
            use_hull,
        )

        r0, c0, r1, c1 = prop.bbox
        patch = convex_img if use_hull else prop.image
        out[r0:r1, c0:c1] |= patch

        total_region_area += region_area
        total_raw_hull_area += hull_area
        total_applied_area += hull_area if use_hull else region_area

    overall_solidity = (
        float(total_region_area / total_raw_hull_area) if total_raw_hull_area > 0 else 1.0
    )
    overall_inflation = (
        float(np.count_nonzero(out) / total_region_area) if total_region_area > 0 else 1.0
    )
    return out, overall_solidity, max(1.0, overall_inflation)


def _find_active_exposure_bounds(smooth: np.ndarray) -> tuple[int, int, int, int]:
    """Detect contiguous flat white collimation shutter strips bordering dark interior air."""
    h, w = smooth.shape
    row_p25 = np.percentile(smooth, 25, axis=1)
    col_p25 = np.percentile(smooth, 25, axis=0)

    top = 0
    while top < h // 3 and row_p25[top] >= 0.90:
        top += 1
    bot = h
    while bot > (2 * h) // 3 and row_p25[bot - 1] >= 0.90:
        bot -= 1
    left = 0
    while left < w // 3 and col_p25[left] >= 0.90:
        left += 1
    right = w
    while right > (2 * w) // 3 and col_p25[right - 1] >= 0.90:
        right -= 1

    if (top > 0 or bot < h or left > 0 or right < w) and bot > top and right > left:
        if float(np.percentile(smooth[top:bot, left:right], 10)) < 0.15:
            return top, bot, left, right
    return 0, h, 0, w


def _auto_polarity_threshold_xray(
    arr2d: np.ndarray,
    cfg: RoiConfig,
) -> tuple[np.ndarray, np.ndarray, bool, str | None]:
    """Percentile-normalize, smooth, auto-invert bright backgrounds, and multi-Otsu/Otsu threshold."""
    arr_f = np.nan_to_num(arr2d.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.ptp(arr_f)) < 1e-12:
        return np.zeros_like(arr2d, dtype=bool), arr_f, True, "blank_or_constant_input"

    lo, hi = np.percentile(arr_f, [1.0, 99.5])
    if hi - lo < 1e-12:
        return np.zeros_like(arr2d, dtype=bool), arr_f, True, "constant_after_percentile_clip"

    norm = normalize_float01(arr_f, clip_percentiles=(1.0, 99.5))
    sigma = max(0.0, float(cfg.denoise_sigma))
    smooth = ndimage.gaussian_filter(norm, sigma=sigma) if sigma > 0 else norm

    h, w = smooth.shape
    top, bot, left, right = _find_active_exposure_bounds(smooth)
    sub = smooth[top:bot, left:right]
    ah, aw = sub.shape

    c = max(2, min(ah, aw) // 16)
    corners = np.concatenate(
        [
            sub[:c, :c].ravel(),
            sub[:c, -c:].ravel(),
            sub[-c:, :c].ravel(),
            sub[-c:, -c:].ravel(),
        ]
    )
    cy0, cy1 = ah // 4, max(ah // 4 + 1, (3 * ah) // 4)
    cx0, cx1 = aw // 4, max(aw // 4 + 1, (3 * aw) // 4)
    corner_med = float(np.median(corners))
    center_med = float(np.median(sub[cy0:cy1, cx0:cx1]))
    invert = corner_med > max(0.55, center_med + 0.05)
    work = (1.0 - sub) if invert else sub

    if float(np.ptp(work)) < 1e-9:
        return np.zeros_like(arr2d, dtype=bool), smooth, True, "constant_after_smoothing"

    lo_qa, hi_qa = cfg.body_qa_range
    t_otsu = float(filters.threshold_otsu(work))
    fg_sub: np.ndarray | None = None
    try:
        multi = filters.threshold_multiotsu(work, classes=3)
        cand = work > float(multi[0])
        cand_frac = float(np.mean(cand))
        if lo_qa <= cand_frac <= hi_qa:
            fg_sub = cand
    except ValueError:
        pass

    if fg_sub is None:
        fg_sub = work > t_otsu

    if (top, bot, left, right) == (0, h, 0, w):
        fg = fg_sub
    else:
        fg = np.zeros((h, w), dtype=bool)
        fg[top:bot, left:right] = fg_sub
    return fg, smooth, False, None


def _threshold_ct_hu(
    arr2d: np.ndarray,
    cfg: RoiConfig,
) -> tuple[np.ndarray, np.ndarray, bool, str | None]:
    """Smooth CT HU image (preserving HU values) and threshold body tissue > ``ct_body_hu``."""
    arr_f = arr2d.astype(np.float64, copy=False)
    finite_mask = np.isfinite(arr_f)
    if not np.any(finite_mask):
        return np.zeros_like(arr2d, dtype=bool), arr_f, True, "non_finite_input"
    fill_val = float(np.nanmin(arr_f[finite_mask]))
    clean = np.where(finite_mask, arr_f, fill_val)
    if float(np.ptp(clean)) < 1e-6:
        return np.zeros_like(arr2d, dtype=bool), clean, True, "blank_or_constant_input"

    sigma = max(0.0, float(cfg.denoise_sigma))
    smooth = ndimage.gaussian_filter(clean, sigma=sigma) if sigma > 0 else clean
    fg = smooth > float(cfg.ct_body_hu)
    return fg, smooth, False, None


def extract_body_roi(
    img: np.ndarray,
    cfg: RoiConfig | None = None,
    dicom_modality: str | None = None,
) -> PolicyOutput:
    """Extract an organ-agnostic, fail-closed whole-body ROI mask for X-ray or CT slices."""
    c = cfg or RoiConfig(roi_policy="body")
    arr2d = prepare_2d_array(img, c)
    h, w = arr2d.shape
    modality, in_hu = resolve_modality(arr2d, c, dicom_modality=dicom_modality)

    if in_hu:
        fg, _smooth, pre_fail, fail_reason = _threshold_ct_hu(arr2d, c)
    else:
        fg, _smooth, pre_fail, fail_reason = _auto_polarity_threshold_xray(arr2d, c)

    if pre_fail:
        full_mask = np.ones((h, w), dtype=bool)
        touches, bfrac = _border_metrics(full_mask, c.border_px)
        return PolicyOutput(
            mask=full_mask,
            modality=modality,
            in_hu=in_hu,
            roi_fraction=1.0,
            solidity=1.0,
            hull_inflation=1.0,
            touches_border=touches,
            border_pixel_frac=bfrac,
            qa_failed=True,
            qa_reason=fail_reason,
            body_filled_mask=np.zeros((h, w), dtype=bool),
        )

    radius = max(1, int(round(0.01 * min(h, w))))
    kernel = _elliptical_kernel(radius)
    opened = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0

    labels = measure.label(opened, connectivity=2)
    props = measure.regionprops(labels)
    min_area = max(1, int(round(c.min_component_area_frac * h * w)))
    kept_props = [p for p in props if p.area >= min_area]

    if c.remove_couch and modality == "ct" and kept_props:
        kept_props = _remove_ct_couch_components(kept_props, h, w)

    if not kept_props:
        full_mask = np.ones((h, w), dtype=bool)
        touches, bfrac = _border_metrics(full_mask, c.border_px)
        return PolicyOutput(
            mask=full_mask,
            modality=modality,
            in_hu=in_hu,
            roi_fraction=1.0,
            solidity=1.0,
            hull_inflation=1.0,
            touches_border=touches,
            border_pixel_frac=bfrac,
            qa_failed=True,
            qa_reason="no_surviving_components",
            body_filled_mask=np.zeros((h, w), dtype=bool),
        )

    kept_labels = np.fromiter((p.label for p in kept_props), dtype=labels.dtype)
    kept_mask = np.isin(labels, kept_labels)

    closed = cv2.morphologyEx(kept_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    filled = ndimage.binary_fill_holes(closed)

    hull_policy = c.resolved_hull_policy()
    hulled, solidity, hull_inflation = _apply_selective_hull(
        filled,
        hull_policy=hull_policy,
        solidity_threshold=c.solidity_hull_threshold,
    )
    dilated = _apply_margin_dilation(hulled, c.margin_px)

    touches_border, border_pixel_frac = _border_metrics(dilated, c.border_px)
    border_policy = c.resolved_border_policy()
    final_mask = (
        _clear_outer_frame(dilated, c.border_px)
        if (border_policy == "clear" and c.border_px > 0)
        else dilated
    )

    roi_frac = float(np.mean(final_mask))
    lo_qa, hi_qa = c.body_qa_range
    if roi_frac < lo_qa or roi_frac > hi_qa:
        full_mask = np.ones((h, w), dtype=bool)
        touches_full, bfrac_full = _border_metrics(full_mask, c.border_px)
        return PolicyOutput(
            mask=full_mask,
            modality=modality,
            in_hu=in_hu,
            roi_fraction=1.0,
            solidity=solidity,
            hull_inflation=hull_inflation,
            touches_border=touches_full,
            border_pixel_frac=bfrac_full,
            qa_failed=True,
            qa_reason=f"roi_fraction_{roi_frac:.4f}_outside_[{lo_qa:.2f},{hi_qa:.2f}]",
            body_filled_mask=filled,
        )

    return PolicyOutput(
        mask=final_mask,
        modality=modality,
        in_hu=in_hu,
        roi_fraction=roi_frac,
        solidity=solidity,
        hull_inflation=hull_inflation,
        touches_border=touches_border,
        border_pixel_frac=border_pixel_frac,
        qa_failed=False,
        qa_reason=None,
        body_filled_mask=filled,
    )


def extract_ct_lungs_roi(
    img: np.ndarray,
    cfg: RoiConfig | None = None,
    body_output: PolicyOutput | None = None,
    dicom_modality: str | None = None,
) -> PolicyOutput:
    """Classical CT lung segmentation inside the body mask using HU < ``ct_lung_hu``."""
    c = cfg or RoiConfig(roi_policy="organ", modality="ct")
    arr2d = prepare_2d_array(img, c)
    h, w = arr2d.shape
    modality, in_hu = resolve_modality(arr2d, c, dicom_modality=dicom_modality)

    if body_output is None:
        body_cfg = RoiConfig(
            organ=c.organ,
            roi_policy="body",
            modality=c.modality,
            ct_body_hu=c.ct_body_hu,
            ct_lung_hu=c.ct_lung_hu,
            denoise_sigma=c.denoise_sigma,
            margin_px=c.margin_px,
            border_px=c.border_px,
            border_policy="none",
            hull_policy=c.hull_policy,
            min_component_area_frac=c.min_component_area_frac,
            remove_couch=c.remove_couch,
        )
        body_output = extract_body_roi(arr2d, body_cfg, dicom_modality=dicom_modality)

    if not in_hu:
        raise ValueError("extract_ct_lungs_roi requires CT imagery in Hounsfield Units (HU)")

    if body_output.qa_failed or body_output.body_filled_mask is None or not np.any(
        body_output.body_filled_mask
    ):
        empty = np.zeros((h, w), dtype=bool)
        return PolicyOutput(
            mask=empty,
            modality=modality,
            in_hu=in_hu,
            roi_fraction=0.0,
            solidity=1.0,
            hull_inflation=1.0,
            touches_border=False,
            border_pixel_frac=0.0,
            qa_failed=True,
            qa_reason=body_output.qa_reason or "body_qa_failed",
        )

    arr_f = arr2d.astype(np.float64, copy=False)
    finite_mask = np.isfinite(arr_f)
    clean = np.where(finite_mask, arr_f, float(c.ct_body_hu))
    sigma = max(0.0, float(c.denoise_sigma))
    smooth = ndimage.gaussian_filter(clean, sigma=sigma) if sigma > 0 else clean

    # Use un-dilated filled body mask so margin pixels outside skin (-1000 HU) are excluded.
    cand = body_output.body_filled_mask & (smooth < float(c.ct_lung_hu))
    cand = segmentation.clear_border(cand)

    labels = measure.label(cand, connectivity=2)
    props = sorted(measure.regionprops(labels), key=lambda p: p.area, reverse=True)
    # Keep at most two largest components (left and right lung fields), ignoring tiny specks.
    props = [p for p in props if p.area >= 4][:2]
    if not props:
        empty = np.zeros((h, w), dtype=bool)
        return PolicyOutput(
            mask=empty,
            modality=modality,
            in_hu=in_hu,
            roi_fraction=0.0,
            solidity=1.0,
            hull_inflation=1.0,
            touches_border=False,
            border_pixel_frac=0.0,
            qa_failed=True,
            qa_reason="no_ct_lung_components",
        )

    kept_labels = np.fromiter((p.label for p in props), dtype=labels.dtype)
    lung_mask = np.isin(labels, kept_labels)

    close_r = max(1, int(round(c.morph_close_px))) if c.morph_close_px > 0 else max(1, int(round(0.01 * min(h, w))))
    kernel = _elliptical_kernel(close_r)
    closed = cv2.morphologyEx(lung_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    filled = ndimage.binary_fill_holes(closed)

    hull_policy = c.resolved_hull_policy()
    hulled, solidity, hull_inflation = _apply_selective_hull(
        filled,
        hull_policy=hull_policy,
        solidity_threshold=c.solidity_hull_threshold,
    )
    dilated = _apply_margin_dilation(hulled, c.margin_px)

    touches_border, border_pixel_frac = _border_metrics(dilated, c.border_px)
    border_policy = c.resolved_border_policy()
    final_mask = (
        _clear_outer_frame(dilated, c.border_px)
        if (border_policy == "clear" and c.border_px > 0)
        else dilated
    )

    return PolicyOutput(
        mask=final_mask,
        modality=modality,
        in_hu=in_hu,
        roi_fraction=float(np.mean(final_mask)),
        solidity=solidity,
        hull_inflation=hull_inflation,
        touches_border=touches_border,
        border_pixel_frac=border_pixel_frac,
        qa_failed=False,
        qa_reason=None,
    )
