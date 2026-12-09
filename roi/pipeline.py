"""Core classical LoG ROI extraction pipeline (Pipeline A)."""

from __future__ import annotations

import hashlib
import struct
import warnings
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import label as sk_label

from .config import RoiConfig
from .contours import ContourCandidate, extract_contours_with_hierarchy
from .io import normalize_float01
from .log_edges import compute_log, marr_hildreth_zero_crossings
from .strategies import get_strategy


@dataclass(frozen=True)
class ExtractionResult:
    """Detailed outputs from ``extract_roi_details`` for evaluation and debugging.

    Attributes:
        mask: Final boolean ROI mask ``(H, W)`` after clean-up, convex hull, safety dilation,
            and ``border_px`` frame zeroing.
        hull_polygons: Tuple of ``int32`` ``(N, 2)`` polygon vertex arrays in ``(x, y)``
            coordinates representing each convex hull prior to safety dilation / border clipping.
            Empty when ``cfg.hull == "none"`` or no foreground region passes ``min_area``.
        hull_clipped: ``True`` when zeroing the outer ``border_px`` frame clipped any pixel
            from the (dilated) mask.
        clipped_border_pixels: Count of ROI pixels removed by zeroing the ``border_px`` frame.
    """

    mask: np.ndarray
    img_norm: np.ndarray
    denoised: np.ndarray
    log_response: np.ndarray
    edges: np.ndarray
    candidates: list[ContourCandidate]
    strategy_used: str
    hull_polygons: tuple[np.ndarray, ...] = ()
    hull_clipped: bool = False
    clipped_border_pixels: int = 0


def _keep_largest_components(mask: np.ndarray, max_components: int) -> np.ndarray:
    """Retain up to ``max_components`` largest 8-connected foreground components."""
    if not np.any(mask):
        return mask
    structure = np.ones((3, 3), dtype=int)
    labeled, num = ndimage.label(mask, structure=structure)
    if num <= max_components:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    top_labels = sorted(
        range(1, num + 1),
        key=lambda lbl: (-int(counts[lbl]), lbl),
    )[:max_components]
    return np.isin(labeled, top_labels)


def _hull_for_binary(binary_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute convex hull polygon ``int32 (N, 2)`` and filled boolean mask for one component."""
    h, w = binary_mask.shape
    comp_u8 = binary_mask.astype(np.uint8)
    cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        pts = np.vstack(cnts).reshape(-1, 2).astype(np.int32)
    else:
        pts = np.column_stack(np.nonzero(binary_mask))[:, ::-1].astype(np.int32)

    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((h, w), dtype=bool)

    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.int32)
    canvas = np.zeros((h, w), dtype=np.uint8)
    if hull.shape[0] >= 3:
        cv2.fillConvexPoly(canvas, hull, 1)
    else:
        cv2.polylines(canvas, [hull], isClosed=True, color=1, thickness=1)
    return hull, canvas > 0


def _apply_convex_hull(
    mask: np.ndarray,
    cfg: RoiConfig,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Drop tiny components below ``min_area`` and apply configured convex hull mode."""
    if not np.any(mask):
        return mask, ()

    h, w = mask.shape
    min_area = max(16, int(round(cfg.min_region_area_frac * h * w)))
    labeled = sk_label(mask, connectivity=2)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0

    kept_labels = sorted(
        (lbl for lbl in range(1, int(labeled.max()) + 1) if int(counts[lbl]) >= min_area),
        key=lambda lbl: (-int(counts[lbl]), lbl),
    )
    if not kept_labels:
        return np.zeros((h, w), dtype=bool), ()

    if cfg.hull == "none":
        filtered = np.isin(labeled, kept_labels)
        return filtered, ()

    if cfg.hull == "global":
        merged = np.isin(labeled, kept_labels)
        hull_pts, hull_mask = _hull_for_binary(merged)
        return hull_mask, (hull_pts,)

    # cfg.hull == "per_component"
    out_mask = np.zeros((h, w), dtype=bool)
    polygons: list[np.ndarray] = []
    for lbl in kept_labels:
        hull_pts, comp_hull = _hull_for_binary(labeled == lbl)
        if hull_pts.shape[0] > 0:
            polygons.append(hull_pts)
        out_mask |= comp_hull
    return out_mask, tuple(polygons)


def _apply_margin_and_border(
    mask: np.ndarray,
    margin_px: int,
    border_px: int,
) -> tuple[np.ndarray, int]:
    """Apply safety dilation and zero the outer ``border_px`` frame, returning clipped pixel count."""
    h, w = mask.shape
    out = np.asarray(mask, dtype=bool).copy()
    if np.any(out) and margin_px > 0:
        k_dil = 2 * margin_px + 1
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        out = cv2.dilate(out.astype(np.uint8), dil_kernel) > 0

    clipped_pixels = 0
    if border_px > 0:
        bh = min(border_px, h)
        bw = min(border_px, w)
        border_band = np.zeros((h, w), dtype=bool)
        border_band[:bh, :] = True
        border_band[h - bh :, :] = True
        border_band[:, :bw] = True
        border_band[:, w - bw :] = True
        clipped_pixels = int(np.count_nonzero(out & border_band))
        if clipped_pixels > 0:
            out[border_band] = False

    return np.asarray(out, dtype=np.bool_), clipped_pixels


def _cleanup_mask(
    raw_mask: np.ndarray,
    cfg: RoiConfig,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], int]:
    """Run clean-up, convex hull step, safety dilation, and border frame clipping."""
    h, w = raw_mask.shape
    mask = np.asarray(raw_mask, dtype=bool).copy()
    hull_polygons: tuple[np.ndarray, ...] = ()

    if np.any(mask):
        if cfg.morph_close_px > 0:
            k = 2 * cfg.morph_close_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

        mask = _keep_largest_components(mask, cfg.resolved_keep_components())
        mask = np.asarray(ndimage.binary_fill_holes(mask), dtype=bool)
        mask, hull_polygons = _apply_convex_hull(mask, cfg)

    final_mask, clipped_pixels = _apply_margin_and_border(
        mask,
        margin_px=cfg.margin_px,
        border_px=cfg.border_px,
    )
    if clipped_pixels > 0 and cfg.hull != "none":
        warnings.warn(
            f"Convex hull ROI ({cfg.hull}) was clipped by {clipped_pixels} pixels "
            f"at the border_px={cfg.border_px} steganography frame.",
            UserWarning,
            stacklevel=3,
        )

    return final_mask, hull_polygons, clipped_pixels


def polygons_to_mask(
    polygons: list[np.ndarray] | tuple[np.ndarray, ...],
    shape_hw: tuple[int, int],
    margin_px: int = 0,
    border_px: int = 0,
) -> np.ndarray:
    """Reconstruct a binary mask from ``int32 (N, 2)`` hull polygons for decryption recovery."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    canvas = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        arr = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
        if arr.shape[0] >= 3:
            cv2.fillConvexPoly(canvas, arr, 1)
        elif arr.shape[0] > 0:
            cv2.polylines(canvas, [arr], isClosed=True, color=1, thickness=1)
    mask, _ = _apply_margin_and_border(canvas > 0, margin_px=margin_px, border_px=border_px)
    return mask


def extract_mask_polygons(mask: np.ndarray) -> list[np.ndarray]:
    """Extract external contour polygons ``int32 (N, 2)`` for an arbitrary binary mask."""
    if not np.any(mask):
        return []
    cnts, _ = cv2.findContours(
        np.asarray(mask, dtype=bool).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    polys = [c.reshape(-1, 2).astype(np.int32) for c in cnts if len(c) > 0]
    polys.sort(key=lambda p: (-cv2.contourArea(p), int(p[:, 0].min()), int(p[:, 1].min())))
    return polys


def serialize_polygons(polygons: list[np.ndarray] | tuple[np.ndarray, ...]) -> bytes:
    """Encode a list of ``int32 (N, 2)`` polygons into a compact binary payload."""
    parts = [struct.pack("<H", len(polygons))]
    for poly in polygons:
        arr = np.ascontiguousarray(poly, dtype=np.int32).reshape(-1, 2)
        parts.append(struct.pack("<H", arr.shape[0]))
        parts.append(arr.tobytes())
    return b"".join(parts)


def compress_mask_zlib(mask: np.ndarray, level: int = 9) -> bytes:
    """Pack a 2D boolean mask into 1-bit-per-pixel bytes and compress with zlib."""
    packed = np.packbits(np.asarray(mask, dtype=bool).astype(np.uint8))
    return zlib.compress(packed.tobytes(), level=level)


def _input_digest(arr: np.ndarray) -> bytes:
    """Compute a fast deterministic hash of an array's raw contents without modifying it."""
    contig = np.ascontiguousarray(arr)
    return hashlib.blake2b(memoryview(contig), digest_size=16).digest()


def _assert_postconditions(
    mask: np.ndarray,
    hull_polygons: tuple[np.ndarray, ...],
    img: np.ndarray,
    before_digest: bytes,
    cfg: RoiConfig,
) -> None:
    """Assert required invariants: shape, dtype, polygon types, immutability, and zeroed border."""
    h, w = img.shape
    assert mask.shape == (h, w), f"Expected mask shape {(h, w)}, got {mask.shape}"
    assert mask.dtype == np.bool_, f"Expected bool mask dtype, got {mask.dtype}"
    for poly in hull_polygons:
        assert poly.dtype == np.int32, f"Expected int32 polygon vertices, got {poly.dtype}"
        assert poly.ndim == 2 and poly.shape[1] == 2, f"Expected (N, 2) polygon, got {poly.shape}"
    assert _input_digest(img) == before_digest, "Input image array was mutated during roi_mask()"
    if cfg.border_px > 0 and cfg.resolved_border_policy() == "clear":
        bh = min(cfg.border_px, h)
        bw = min(cfg.border_px, w)
        assert not np.any(mask[:bh, :]), "Top border frame contains True pixels"
        assert not np.any(mask[h - bh :, :]), "Bottom border frame contains True pixels"
        assert not np.any(mask[:, :bw]), "Left border frame contains True pixels"
        assert not np.any(mask[:, w - bw :]), "Right border frame contains True pixels"


def _mask_solidity_and_inflation(mask: np.ndarray) -> tuple[float, float]:
    """Compute area-weighted solidity and hull inflation over foreground components."""
    if not np.any(mask):
        return 1.0, 1.0
    from skimage import measure

    props = measure.regionprops(measure.label(mask, connectivity=2))
    if not props:
        return 1.0, 1.0
    total_area = sum(int(p.area) for p in props)
    total_hull = sum(max(int(p.area), int(np.count_nonzero(p.image_convex))) for p in props)
    solidity = float(total_area / total_hull) if total_hull > 0 else 1.0
    inflation = float(total_hull / total_area) if total_area > 0 else 1.0
    return solidity, inflation


def _extract_policy_result(
    img: np.ndarray,
    cfg: RoiConfig,
    dicom_modality: str | None = None,
) -> tuple[ExtractionResult, dict[str, object]]:
    """Run ``body`` or CT ``organ`` policy and adapt to ``ExtractionResult``."""
    from .policies import (
        extract_body_roi,
        extract_ct_lungs_roi,
        prepare_2d_array,
        resolve_modality,
    )

    arr2d = prepare_2d_array(img, cfg)
    h, w = arr2d.shape
    before_digest = _input_digest(img)
    modality, in_hu = resolve_modality(arr2d, cfg, dicom_modality=dicom_modality)

    if cfg.roi_policy == "body":
        res = extract_body_roi(arr2d, cfg, dicom_modality=dicom_modality)
        strategy_used = f"body_{modality}"
    elif modality == "ct" and in_hu and cfg.organ == "lungs" and cfg.strategy is None:
        res = extract_ct_lungs_roi(arr2d, cfg, dicom_modality=dicom_modality)
        strategy_used = "ct_lungs"
    else:
        raise RuntimeError("_extract_policy_result called for classical LoG organ path")

    mask = res.mask
    hull_polygons = extract_mask_polygons(mask) if (np.any(mask) and not res.qa_failed) else ()

    # Allow full-image fail-closed mask even if border_policy=='clear', else enforce postconditions.
    assert mask.shape == (h, w)
    assert mask.dtype == np.bool_
    assert _input_digest(img) == before_digest, "Input image array was mutated during roi_mask()"
    if not res.qa_failed and cfg.border_px > 0 and cfg.resolved_border_policy() == "clear":
        bh = min(cfg.border_px, h)
        bw = min(cfg.border_px, w)
        assert not np.any(mask[:bh, :])
        assert not np.any(mask[h - bh :, :])
        assert not np.any(mask[:, :bw])
        assert not np.any(mask[:, w - bw :])

    empty_float = np.zeros((h, w), dtype=np.float64)
    empty_bool = np.zeros((h, w), dtype=bool)
    clipped_px = 0
    if res.in_hu:
        arr_clip = np.clip(np.nan_to_num(arr2d.astype(np.float64), nan=-1000.0), -1000.0, 400.0)
        display_norm = (arr_clip + 1000.0) / 1400.0
    else:
        display_norm = normalize_float01(arr2d, clip_percentiles=(1.0, 99.5))
    ext = ExtractionResult(
        mask=mask,
        img_norm=display_norm,
        denoised=empty_float,
        log_response=empty_float,
        edges=empty_bool,
        candidates=[],
        strategy_used=strategy_used,
        hull_polygons=hull_polygons,
        hull_clipped=False,
        clipped_border_pixels=clipped_px,
    )
    qa = {
        "modality": res.modality,
        "in_hu": res.in_hu,
        "roi_fraction": res.roi_fraction,
        "solidity": res.solidity,
        "hull_inflation": res.hull_inflation,
        "touches_border": res.touches_border,
        "border_pixel_frac": res.border_pixel_frac,
        "qa_failed": res.qa_failed,
        "qa_reason": res.qa_reason,
    }
    return ext, qa


def extract_roi_details(img: np.ndarray, cfg: RoiConfig | None = None) -> ExtractionResult:
    """Run ROI extraction and return the final mask, hull polygons, and intermediates."""
    if cfg is None:
        cfg = RoiConfig()
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray input, got {type(img).__name__}")

    from .policies import prepare_2d_array, resolve_modality

    if cfg.roi_policy == "body":
        ext, _qa = _extract_policy_result(img, cfg)
        return ext

    if img.ndim == 2 or np.squeeze(img).ndim == 2 or img.ndim == 3:
        try:
            arr2d = prepare_2d_array(img, cfg)
            modality, in_hu = resolve_modality(arr2d, cfg)
        except ValueError:
            arr2d = img
            modality, in_hu = "xray", False
        if modality == "ct" and in_hu and cfg.organ == "lungs" and cfg.strategy is None:
            ext, _qa = _extract_policy_result(arr2d, cfg)
            return ext

    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array (HxW), got shape {img.shape}")

    before_digest = _input_digest(img)

    img_norm = normalize_float01(img, clip_percentiles=cfg.clip_percentiles)
    denoised, log_resp = compute_log(
        img_norm,
        denoise_sigma=cfg.denoise_sigma,
        log_sigma=cfg.log_sigma,
    )
    edges, _ = marr_hildreth_zero_crossings(
        log_resp,
        strength_thresh=cfg.zero_crossing_threshold,
        rel_thresh=cfg.zero_crossing_rel_threshold,
        hysteresis_low_ratio=cfg.hysteresis_low_ratio,
    )
    candidates = extract_contours_with_hierarchy(
        edges=edges,
        log_resp=log_resp,
        img_norm=img_norm,
        cfg=cfg,
    )

    strategy_name = cfg.resolved_strategy()
    strategy_fn = get_strategy(strategy_name)
    raw_mask = strategy_fn(candidates, img_norm, log_resp, cfg)
    final_mask, hull_polygons, clipped_px = _cleanup_mask(raw_mask, cfg)

    _assert_postconditions(final_mask, hull_polygons, img, before_digest, cfg)

    return ExtractionResult(
        mask=final_mask,
        img_norm=img_norm,
        denoised=denoised,
        log_response=log_resp,
        edges=edges,
        candidates=candidates,
        strategy_used=strategy_name,
        hull_polygons=hull_polygons,
        hull_clipped=clipped_px > 0,
        clipped_border_pixels=clipped_px,
    )


def roi_mask(img: np.ndarray, cfg: RoiConfig | None = None) -> np.ndarray:
    """Extract a binary organ ROI mask (``True`` = organ, ``False`` = background).

    Args:
        img: 2D grayscale medical scan ``(H, W)``. Never modified in place.
        cfg: Optional ``RoiConfig`` parameters.

    Returns:
        2D boolean numpy array of shape ``(H, W)`` with an outer ``border_px`` frame set to ``False``.
    """
    return extract_roi_details(img, cfg).mask


def roi_mask_with_polygons(
    img: np.ndarray,
    cfg: RoiConfig | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract binary ROI mask together with convex hull polygon vertices (``int32`` ``(N, 2)``).

    The returned vertices are in ``(x, y)`` pixel coordinates suitable for compact storage
    in the border LSB payload and exact reconstruction via :func:`polygons_to_mask`.
    """
    res = extract_roi_details(img, cfg)
    return res.mask, [p.copy() for p in res.hull_polygons]


def roi_masks(
    img: np.ndarray,
    cfg: RoiConfig | None = None,
    dicom_modality: str | None = None,
) -> dict[str, object]:
    """Run both ``organ`` and ``body`` ROI policies on ``img`` for side-by-side comparison.

    Returns a dictionary ``{"organ": bool HxW, "body": bool HxW, "qa": dict}``.
    """
    from dataclasses import replace
    import time
    from .policies import extract_body_roi, extract_ct_lungs_roi, prepare_2d_array, resolve_modality

    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray input, got {type(img).__name__}")
    base_cfg = cfg or RoiConfig()
    arr2d = prepare_2d_array(img, base_cfg)
    modality, in_hu = resolve_modality(arr2d, base_cfg, dicom_modality=dicom_modality)

    body_cfg = replace(base_cfg, roi_policy="body")
    organ_cfg = replace(base_cfg, roi_policy="organ")

    t0 = time.perf_counter()
    body_out = extract_body_roi(arr2d, body_cfg, dicom_modality=dicom_modality)
    runtime_ms_body = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if modality == "ct" and in_hu and organ_cfg.organ == "lungs" and organ_cfg.strategy is None:
        organ_out = extract_ct_lungs_roi(arr2d, organ_cfg, dicom_modality=dicom_modality)
        organ_mask = organ_out.mask
        organ_solidity = organ_out.solidity
        organ_hull_inflation = organ_out.hull_inflation
        organ_qa_failed = organ_out.qa_failed
    else:
        ext = extract_roi_details(arr2d, organ_cfg)
        organ_mask = ext.mask
        organ_solidity, organ_hull_inflation = _mask_solidity_and_inflation(organ_mask)
        organ_qa_failed = not np.any(organ_mask)
    runtime_ms_organ = (time.perf_counter() - t1) * 1000.0

    n_organ = int(np.count_nonzero(organ_mask))
    organ_in_body = (
        float(np.count_nonzero(organ_mask & body_out.mask) / n_organ)
        if n_organ > 0
        else float("nan")
    )

    qa: dict[str, object] = {
        "modality": modality,
        "in_hu": in_hu,
        "roi_fraction_organ": float(np.mean(organ_mask)),
        "roi_fraction_body": body_out.roi_fraction,
        "organ_in_body": organ_in_body,
        "body_touches_border": body_out.touches_border,
        "border_pixel_frac": body_out.border_pixel_frac,
        "qa_failed": body_out.qa_failed,
        "qa_failed_body": body_out.qa_failed,
        "qa_failed_organ": organ_qa_failed,
        "qa_reason": body_out.qa_reason,
        "solidity": body_out.solidity,
        "hull_inflation": body_out.hull_inflation,
        "solidity_body": body_out.solidity,
        "hull_inflation_body": body_out.hull_inflation,
        "solidity_organ": organ_solidity,
        "hull_inflation_organ": organ_hull_inflation,
        "runtime_ms_organ": runtime_ms_organ,
        "runtime_ms_body": runtime_ms_body,
    }
    return {
        "organ": organ_mask,
        "body": body_out.mask,
        "qa": qa,
    }
