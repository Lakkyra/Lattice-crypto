"""Pluggable organ-selection strategies operating on hierarchical LoG contours."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from scipy import ndimage

from .config import VALID_STRATEGIES, RoiConfig
from .contours import ContourCandidate, extract_contours_from_binary
from .io import normalize_float01

OrganStrategy = Callable[
    [list[ContourCandidate], np.ndarray, np.ndarray, RoiConfig],
    np.ndarray,
]

STRATEGIES: dict[str, OrganStrategy] = {}


def register_strategy(name: str, fn: OrganStrategy) -> None:
    """Register a custom organ-selection strategy under ``name``."""
    STRATEGIES[name] = fn
    VALID_STRATEGIES.add(name)


def get_strategy(name: str) -> OrganStrategy:
    """Retrieve a registered organ-selection strategy by name."""
    if name not in STRATEGIES:
        raise KeyError(
            f"Unknown strategy {name!r}. Registered strategies: {sorted(STRATEGIES)}"
        )
    return STRATEGIES[name]


def _deduplicate_nested(
    candidates: list[ContourCandidate],
    overlap_thresh: float = 0.5,
) -> list[ContourCandidate]:
    """Keep largest non-overlapping contours deterministically (dropping enclosed sub-contours)."""
    ordered = sorted(candidates, key=lambda c: (-c.area, c.bbox, c.index))
    kept: list[ContourCandidate] = []
    for cand in ordered:
        is_nested = False
        for prev in kept:
            inter = int(np.count_nonzero(cand.mask & prev.mask))
            if inter > overlap_thresh * min(cand.area, prev.area):
                is_nested = True
                break
        if not is_nested:
            kept.append(cand)
    return kept


def _directional_surround_count(
    cand: ContourCandidate,
    img_norm: np.ndarray,
    margin_frac: float = 0.02,
    contrast_delta: float = 0.008,
) -> int:
    """Count how many of the 4 cardinal sides surrounding ``cand`` are brighter than its interior."""
    h, w = img_norm.shape
    r = max(5, int(round(margin_frac * min(h, w))))
    y0, x0, y1, x1 = cand.bbox
    sy0, sy1 = max(0, y0 - r - 1), min(h, y1 + r + 1)
    sx0, sx1 = max(0, x0 - r - 1), min(w, x1 + r + 1)

    sub_mask = cand.mask[sy0:sy1, sx0:sx1]
    sub_img = img_norm[sy0:sy1, sx0:sx1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dilated = cv2.dilate(sub_mask.astype(np.uint8), kernel) > 0
    ring = dilated & (~sub_mask)
    if not np.any(ring):
        return 0

    ys, xs = np.where(sub_mask)
    cy = float(np.mean(ys))
    cx = float(np.mean(xs))
    yy, xx = np.ogrid[: sub_mask.shape[0], : sub_mask.shape[1]]

    quadrants = [
        ring & (yy < cy),
        ring & (yy > cy),
        ring & (xx < cx),
        ring & (xx > cx),
    ]
    brighter_sides = 0
    thresh = cand.mean_intensity + contrast_delta
    for q in quadrants:
        if np.any(q) and float(np.mean(sub_img[q])) > thresh:
            brighter_sides += 1
    return brighter_sides


def _is_outer_corner_pocket(
    cand: ContourCandidate,
    shape: tuple[int, int],
    corner_frac: float = 0.04,
) -> bool:
    """Detect external air pockets trapped inside thin scanned film borders near image corners."""
    h, w = shape
    margin = max(8, int(round(corner_frac * min(h, w))))
    y0, x0, y1, x1 = cand.bbox
    near_top = y0 <= margin
    near_left = x0 <= margin
    near_right = x1 >= w - margin
    if near_top and (near_left or near_right):
        return True
    # Small corner air pockets near the bottom outside the lower torso (not full-height lungs).
    near_bottom = y1 >= h - margin
    if near_bottom and y0 > int(0.45 * h) and (near_left or near_right):
        return True
    return False


def _touches_lung_disqualifying_border(
    cand: ContourCandidate,
    shape: tuple[int, int],
    border_margin: int = 2,
) -> bool:
    """Reject contours touching side edges or spanning wide top/bottom collimation strips."""
    h, w = shape
    y0, x0, y1, x1 = cand.bbox
    if x0 <= border_margin or x1 >= w - border_margin:
        return True
    if (y0 <= border_margin or y1 >= h - border_margin) and (x1 - x0) > int(0.6 * w):
        return True
    return False


def _filter_dark_lung_candidates(
    candidates: list[ContourCandidate],
    img_norm: np.ndarray,
    max_lung_frac: float = 0.42,
    min_contrast: float = 0.015,
) -> list[ContourCandidate]:
    """Filter contour candidates for enclosed dark lung-like thoracic cavities."""
    h, w = img_norm.shape
    total_px = h * w
    max_lung_area = int(round(max_lung_frac * total_px))
    body_90 = float(np.percentile(img_norm, 90))
    border_margin = max(1, int(round(0.004 * min(h, w))))

    valid: list[ContourCandidate] = []
    for c in candidates:
        if _touches_lung_disqualifying_border(c, (h, w), border_margin=border_margin):
            continue
        if c.area > max_lung_area:
            continue
        if _is_outer_corner_pocket(c, (h, w)):
            continue
        if (c.ring_mean_intensity - c.mean_intensity) < min_contrast:
            continue
        if c.mean_intensity > body_90:
            continue
        if _directional_surround_count(c, img_norm) < 2:
            continue
        valid.append(c)

    return _deduplicate_nested(valid)


def _pick_two_lungs(
    dark_cands: list[ContourCandidate],
    shape: tuple[int, int],
) -> np.ndarray:
    """Combine the two largest non-overlapping dark lung regions with left/right balance."""
    h, w = shape
    if not dark_cands:
        return np.zeros((h, w), dtype=bool)
    ordered = sorted(dark_cands, key=lambda c: (-c.area, c.bbox, c.index))
    if len(ordered) == 1:
        return ordered[0].mask.copy()

    # Check if distinct large dark candidates exist in both left and right hemithorax halves.
    left: list[ContourCandidate] = []
    right: list[ContourCandidate] = []
    for c in ordered:
        _, xs = np.where(c.mask)
        cx = float(np.mean(xs))
        if cx < 0.5 * w:
            left.append(c)
        else:
            right.append(c)

    if left and right:
        best_l = left[0]
        best_r = right[0]
        largest_area = ordered[0].area
        if best_l.area >= 0.20 * largest_area and best_r.area >= 0.20 * largest_area:
            return best_l.mask | best_r.mask

    return ordered[0].mask | ordered[1].mask


def _thoracic_dark_fallback_candidates(
    img_norm: np.ndarray,
    log_resp: np.ndarray,
    cfg: RoiConfig,
) -> tuple[list[ContourCandidate], np.ndarray]:
    """Extract enclosed lung-scale LoG positive cavities when fine-scale edge loops break."""
    del log_resp
    h, w = img_norm.shape
    total_px = h * w
    min_area = max(16, int(round(cfg.min_region_area_frac * total_px)))
    max_area = max(min_area + 1, int(round(0.42 * total_px)))

    # Robustly normalize so high-intensity stamp markers ("PA ERECT", "L") do not skew LoG.
    clip_p = cfg.clip_percentiles if cfg.clip_percentiles is not None else (0.5, 98.5)
    norm_robust = normalize_float01(img_norm, clip_percentiles=clip_p)

    # Lung-scale LoG smooths across ribs while preserving pleural, mediastinal, and diaphragmatic walls.
    lung_sigma = max(float(cfg.log_sigma), 0.011 * min(h, w))
    lr_lung = ndimage.gaussian_laplace(norm_robust, sigma=lung_sigma)
    pos = lr_lung > 0.0
    if not np.any(pos):
        return [], norm_robust

    margin = max(2, int(round(0.010 * min(h, w))))
    labeled, num = ndimage.label(pos)
    if num == 0:
        return [], norm_robust

    # Remove air pockets connected to side borders, outer top corners, or wide collimation strips,
    # while preserving tightly cropped lung apices/bases that touch central top/bottom rows.
    b_lbls: set[int] = set()
    b_lbls.update(np.unique(labeled[:, :margin]).tolist())
    b_lbls.update(np.unique(labeled[:, w - margin :]).tolist())
    b_lbls.update(np.unique(labeled[:margin, : int(0.12 * w)]).tolist())
    b_lbls.update(np.unique(labeled[:margin, int(0.88 * w) :]).tolist())
    for edge_slice in (labeled[: max(2, margin // 2), :], labeled[h - max(2, margin // 2) :, :]):
        edge_lbls = set(np.unique(edge_slice).tolist()) - {0}
        for el in edge_lbls:
            m_el = labeled == el
            _, xs = np.where(m_el)
            if xs.size == 0:
                continue
            if (int(xs.max()) - int(xs.min())) > int(0.6 * w) or float(np.mean(norm_robust[m_el])) < 0.08:
                b_lbls.add(el)
    b_lbls.discard(0)

    internal_dark = pos.copy()
    if b_lbls:
        internal_dark[np.isin(labeled, list(b_lbls))] = False
    if not np.any(internal_dark):
        return [], norm_robust

    close_r = max(2, int(round(0.008 * min(h, w))))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    closed = cv2.morphologyEx(internal_dark.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
    closed = np.asarray(ndimage.binary_fill_holes(closed), dtype=bool)

    cands = extract_contours_from_binary(
        binary_map=closed.astype(np.uint8),
        img_norm=norm_robust,
        min_area=min_area,
        max_area=max_area,
        border_margin=1,
    )
    return cands, norm_robust


def two_largest_dark_regions(
    candidates: list[ContourCandidate],
    img_norm: np.ndarray,
    log_resp: np.ndarray,
    cfg: RoiConfig,
) -> np.ndarray:
    """Select the two largest enclosed dark regions (e.g. left and right lungs in chest X-rays).

    First inspects hierarchical LoG contours (``RETR_TREE``). If pure Marr-Hildreth zero-crossing
    loops fail to enclose two plausible dark lung fields (e.g. due to weak diaphragmatic edges),
    augments candidates with enclosed thoracic dark cavities gated away from image borders.
    """
    h, w = img_norm.shape
    tier1 = _filter_dark_lung_candidates(candidates, img_norm)
    min_plausible = max(16, int(round(0.04 * h * w)))
    plausible_tier1 = [c for c in tier1 if c.area >= min_plausible]

    if len(plausible_tier1) >= 2 and (plausible_tier1[0].area + plausible_tier1[1].area) >= int(0.09 * h * w):
        return _pick_two_lungs(plausible_tier1, (h, w))

    if not cfg.enable_dark_fallback:
        return _pick_two_lungs(tier1, (h, w))

    tier2_raw, norm_robust = _thoracic_dark_fallback_candidates(img_norm, log_resp, cfg)
    tier2 = _filter_dark_lung_candidates(tier2_raw, norm_robust)
    combined = _deduplicate_nested(plausible_tier1 + tier2)
    if not combined:
        combined = _deduplicate_nested(tier1 + tier2)
    return _pick_two_lungs(combined, (h, w))


def inner_of_bone_ring(
    candidates: list[ContourCandidate],
    img_norm: np.ndarray,
    log_resp: np.ndarray,
    cfg: RoiConfig,
) -> np.ndarray:
    """Select the region inside a bright outer ring (e.g. brain parenchyma inside head CT skull)."""
    del log_resp, cfg
    h, w = img_norm.shape
    by_idx = {c.index: c for c in candidates}

    best: ContourCandidate | None = None
    best_score = -1.0

    for c in candidates:
        if c.touches_border:
            continue
        if c.parent >= 0 and c.parent in by_idx:
            parent = by_idx[c.parent]
            area_ratio = c.area / max(1, parent.area)
            if not (0.15 <= area_ratio <= 0.94):
                continue
            ring_mask = parent.mask & (~c.mask)
            if not np.any(ring_mask):
                continue
            ring_mean = float(np.mean(img_norm[ring_mask]))
            contrast = ring_mean - c.mean_intensity
            if contrast > 0.03:
                score = float(c.area) * (1.0 + contrast)
                if score > best_score:
                    best_score = score
                    best = c

    if best is None:
        # Fallback if outer skull contour was broken while inner skull cavity closed cleanly.
        for c in candidates:
            if c.touches_border:
                continue
            contrast = c.ring_mean_intensity - c.mean_intensity
            if contrast > 0.03 and float(c.area) > best_score:
                best_score = float(c.area)
                best = c

    if best is None:
        return np.zeros((h, w), dtype=bool)
    return best.mask.copy()


def largest_outer(
    candidates: list[ContourCandidate],
    img_norm: np.ndarray,
    log_resp: np.ndarray,
    cfg: RoiConfig,
) -> np.ndarray:
    """Select the largest foreground outer contour (e.g. brain MRI slice or isolated object)."""
    del log_resp, cfg
    h, w = img_norm.shape
    if not candidates:
        return np.zeros((h, w), dtype=bool)

    non_border = [c for c in candidates if not c.touches_border]
    pool = non_border if non_border else candidates

    # Prefer top-level (depth 0) foreground contours brighter than their surrounding ring.
    top_bright = [
        c for c in pool if c.depth == 0 and (c.mean_intensity - c.ring_mean_intensity) > 0.01
    ]
    if top_bright:
        chosen = max(top_bright, key=lambda c: (c.area, -c.index))
        return chosen.mask.copy()

    # Otherwise pick largest region showing intensity contrast against its immediate surround.
    contrasted = [
        c for c in pool if abs(c.mean_intensity - c.ring_mean_intensity) > 0.01
    ]
    chosen_pool = contrasted if contrasted else pool
    chosen = max(chosen_pool, key=lambda c: (c.area, -c.depth, -c.index))
    return chosen.mask.copy()


register_strategy("two_largest_dark_regions", two_largest_dark_regions)
register_strategy("inner_of_bone_ring", inner_of_bone_ring)
register_strategy("largest_outer", largest_outer)
