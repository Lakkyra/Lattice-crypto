"""Core classical LoG ROI extraction pipeline (Pipeline A)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .config import RoiConfig
from .contours import ContourCandidate, extract_contours_with_hierarchy
from .io import normalize_float01
from .log_edges import compute_log, marr_hildreth_zero_crossings
from .strategies import get_strategy


@dataclass(frozen=True)
class ExtractionResult:
    """Detailed outputs from ``extract_roi_details`` for evaluation and debugging."""

    mask: np.ndarray
    img_norm: np.ndarray
    denoised: np.ndarray
    log_response: np.ndarray
    edges: np.ndarray
    candidates: list[ContourCandidate]
    strategy_used: str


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


def _cleanup_mask(raw_mask: np.ndarray, cfg: RoiConfig) -> np.ndarray:
    """Apply morphological closing, component filtering, hole filling, safety dilation, and border mask."""
    h, w = raw_mask.shape
    mask = np.asarray(raw_mask, dtype=bool).copy()

    if np.any(mask):
        if cfg.morph_close_px > 0:
            k = 2 * cfg.morph_close_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

        mask = _keep_largest_components(mask, cfg.resolved_keep_components())
        mask = np.asarray(ndimage.binary_fill_holes(mask), dtype=bool)

        if cfg.margin_px > 0:
            k_dil = 2 * cfg.margin_px + 1
            dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
            mask = cv2.dilate(mask.astype(np.uint8), dil_kernel) > 0

    if cfg.border_px > 0:
        bh = min(cfg.border_px, h)
        bw = min(cfg.border_px, w)
        mask[:bh, :] = False
        mask[h - bh :, :] = False
        mask[:, :bw] = False
        mask[:, w - bw :] = False

    return np.asarray(mask, dtype=np.bool_)


def _input_digest(arr: np.ndarray) -> bytes:
    """Compute a fast deterministic hash of an array's raw contents without modifying it."""
    contig = np.ascontiguousarray(arr)
    return hashlib.blake2b(memoryview(contig), digest_size=16).digest()


def _assert_postconditions(
    mask: np.ndarray,
    img: np.ndarray,
    before_digest: bytes,
    cfg: RoiConfig,
) -> None:
    """Assert required invariants: shape, dtype, input immutability, and zeroed border frame."""
    h, w = img.shape
    assert mask.shape == (h, w), f"Expected mask shape {(h, w)}, got {mask.shape}"
    assert mask.dtype == np.bool_, f"Expected bool mask dtype, got {mask.dtype}"
    assert _input_digest(img) == before_digest, "Input image array was mutated during roi_mask()"
    if cfg.border_px > 0:
        bh = min(cfg.border_px, h)
        bw = min(cfg.border_px, w)
        assert not np.any(mask[:bh, :]), "Top border frame contains True pixels"
        assert not np.any(mask[h - bh :, :]), "Bottom border frame contains True pixels"
        assert not np.any(mask[:, :bw]), "Left border frame contains True pixels"
        assert not np.any(mask[:, w - bw :]), "Right border frame contains True pixels"


def extract_roi_details(img: np.ndarray, cfg: RoiConfig | None = None) -> ExtractionResult:
    """Run classical LoG ROI extraction and return the final mask plus intermediate maps."""
    if cfg is None:
        cfg = RoiConfig()
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray input, got {type(img).__name__}")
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
    final_mask = _cleanup_mask(raw_mask, cfg)

    _assert_postconditions(final_mask, img, before_digest, cfg)

    return ExtractionResult(
        mask=final_mask,
        img_norm=img_norm,
        denoised=denoised,
        log_response=log_resp,
        edges=edges,
        candidates=candidates,
        strategy_used=strategy_name,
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
