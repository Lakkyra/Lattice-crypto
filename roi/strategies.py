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
    """Detect external air pockets whose pixels occupy image corners (not diagonal lung bboxes)."""
    h, w = shape
    margin = max(8, int(round(corner_frac * min(h, w))))
    m = cand.mask
    # Check actual mask occupancy in the 4 corner squares rather than bounding-box extrema.
    if (
        np.any(m[:margin, :margin])
        or np.any(m[:margin, w - margin :])
        or (cand.bbox[0] > int(0.45 * h) and (np.any(m[h - margin :, :margin]) or np.any(m[h - margin :, w - margin :])))
    ):
        return True
    return False


def _touches_lung_disqualifying_border(
    cand: ContourCandidate,
    shape: tuple[int, int],
    border_margin: int = 2,
) -> bool:
    """Reject contours touching side edges or thin top/bottom collimation strips."""
    h, w = shape
    y0, x0, y1, x1 = cand.bbox
    bw = x1 - x0
    bh = y1 - y0
    if (x0 <= border_margin or x1 >= w - border_margin) and (
        cand.area < int(round(0.08 * h * w)) or bw < int(round(0.35 * w)) or cand.mean_intensity < 0.08
    ):
        return True
    if (y0 <= border_margin or y1 >= h - border_margin) and bw > int(0.6 * w):
        if bh <= int(round(0.28 * h)) or cand.mean_intensity < 0.08:
            return True
    return False


def _filter_dark_lung_candidates(
    candidates: list[ContourCandidate],
    img_norm: np.ndarray,
    max_lung_frac: float = 0.45,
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
        contrast = c.ring_mean_intensity - c.mean_intensity
        if contrast < min_contrast:
            continue
        if c.mean_intensity > body_90:
            continue

        ys, xs = np.where(c.mask)
        cy_frac = float(np.mean(ys)) / float(h)
        cx_frac = float(np.mean(xs)) / float(w)
        y0, _, y1, _ = c.bbox
        # Reject isolated upper neck/trachea pockets and deep subdiaphragmatic/pelvic gas pockets.
        if cy_frac < 0.14 and y1 < int(round(0.26 * h)):
            continue
        if cy_frac > 0.72 and y0 > int(round(0.55 * h)):
            continue
        # Reject low-contrast lateral axillary skinfold grooves outside the ribcage.
        if (cx_frac < 0.14 or cx_frac > 0.86) and c.area < int(round(0.06 * total_px)) and contrast < 0.06:
            continue

        if _directional_surround_count(c, img_norm) < 2:
            continue
        valid.append(c)

    return _deduplicate_nested(valid)


def _score_lung_candidate(
    cand: ContourCandidate,
    shape: tuple[int, int],
    ref_dark_mean: float,
) -> float:
    """Rank lung candidates by thoracic coverage, contrast, and darkness rather than raw area alone."""
    h, w = shape
    y_top, y_bot = int(round(0.08 * h)), int(round(0.80 * h))
    x_left, x_right = int(round(0.08 * w)), int(round(0.92 * w))
    chest_area = int(np.count_nonzero(cand.mask[y_top:y_bot, x_left:x_right]))
    if chest_area == 0:
        chest_area = cand.area // 4

    contrast = max(0.02, cand.ring_mean_intensity - cand.mean_intensity)
    contrast_weight = 0.5 + min(contrast, 0.25) / 0.25

    ys, _ = np.where(cand.mask)
    cy_frac = float(np.mean(ys)) / float(h)
    bright_abdomen_penalty = 1.0
    if cand.mean_intensity > ref_dark_mean + 0.14 and cy_frac > 0.54:
        bright_abdomen_penalty = 0.35

    return float(chest_area) * contrast_weight * bright_abdomen_penalty


def _bridge_vertical_lobes(mask_a: np.ndarray, mask_b: np.ndarray, max_gap_px: int) -> np.ndarray:
    """Connect two aligned lobes on the same hemithorax across a narrow rib/vessel ridge."""
    merged = mask_a | mask_b
    _, n_comp = ndimage.label(merged, structure=np.ones((3, 3), dtype=int))
    if n_comp <= 1:
        return merged

    ya, xa = np.where(mask_a)
    yb, xb = np.where(mask_b)
    if ya.size == 0 or yb.size == 0:
        return merged

    upper_y, upper_x = (ya, xa) if ya.mean() < yb.mean() else (yb, xb)
    lower_y, lower_x = (yb, xb) if ya.mean() < yb.mean() else (ya, xa)
    gap = int(lower_y.min()) - int(upper_y.max())
    if gap > max_gap_px:
        return merged

    # Bridge across the closest boundary pair between the upper and lower lobes.
    mid_x_hint = 0.5 * (float(upper_x.mean()) + float(lower_x.mean()))
    u_anchor_idx = int(np.argmax(upper_y.astype(np.float64) - 0.15 * np.abs(upper_x - mid_x_hint)))
    uy, ux = int(upper_y[u_anchor_idx]), int(upper_x[u_anchor_idx])
    d2 = (lower_y.astype(np.int64) - uy) ** 2 + (lower_x.astype(np.int64) - ux) ** 2
    l_idx = int(np.argmin(d2))
    ly, lx = int(lower_y[l_idx]), int(lower_x[l_idx])
    if (ly - uy) ** 2 + (lx - ux) ** 2 > (max_gap_px * 2) ** 2:
        return merged

    canvas = merged.astype(np.uint8)
    cv2.line(canvas, (ux, uy), (lx, ly), color=1, thickness=5)
    return canvas > 0


def _select_side_lung(
    side_cands: list[ContourCandidate],
    shape: tuple[int, int],
    ref_dark_mean: float,
) -> np.ndarray:
    """Pick the strongest lung field on one hemithorax and retain aligned dark rib-split lobes."""
    h, w = shape
    total_px = h * w
    best = side_cands[0]
    side_mask = best.mask.copy()
    best_ys, _ = np.where(best.mask)
    best_cy = float(np.mean(best_ys)) / float(h) if best_ys.size else 0.5

    # If the primary candidate covers < 16% of the image (may be split by a rib ridge),
    # retain a clear secondary dark lobe in the chest on the same side.
    if best.area < int(round(0.16 * total_px)):
        min_sec_area = max(int(round(0.018 * total_px)), int(round(0.20 * best.area)))
        max_gap = max(12, int(round(0.10 * h)))
        y_thorax_cut = int(round(0.76 * h))
        for cand in side_cands[1:]:
            if cand.area < min_sec_area:
                continue
            ys, xs = np.where(cand.mask)
            cy_frac = float(np.mean(ys)) / float(h)
            cx_frac = float(np.mean(xs)) / float(w)
            if not (0.15 <= cy_frac <= 0.72 and 0.12 <= cx_frac <= 0.88):
                continue
            cand_mask = cand.mask
            if cand.mean_intensity > best.mean_intensity + 0.08 and cand.mean_intensity > ref_dark_mean + 0.14:
                # If an upper lung lobe sits cleanly above a bright lower-lung/abdominal spillover,
                # recover only its thoracic portion above the diaphragm line.
                if best_cy < 0.44 and best.area < int(round(0.08 * total_px)) and int(ys.min()) < y_thorax_cut:
                    cand_mask = cand.mask.copy()
                    cand_mask[y_thorax_cut:, :] = False
                    if int(np.count_nonzero(cand_mask)) < int(round(0.02 * total_px)):
                        continue
                else:
                    continue
            side_mask = _bridge_vertical_lobes(side_mask, cand_mask, max_gap_px=max_gap)
            break

    return side_mask


def _apply_symmetry_recovery(mask: np.ndarray, img_norm: np.ndarray) -> np.ndarray:
    """Mirror a healthy unilateral lung across the thoracic midline when the opposite lung fails."""
    h, w = mask.shape
    total_px = h * w
    half = w // 2
    left_px = int(np.count_nonzero(mask[:, :half]))
    right_px = int(np.count_nonzero(mask[:, half:]))

    if left_px >= int(round(0.045 * total_px)) and right_px < max(
        int(round(0.03 * total_px)), int(round(0.32 * left_px))
    ):
        src_half = mask.copy()
        src_half[:, half + max(4, int(round(0.03 * w))) :] = False
    elif right_px >= int(round(0.045 * total_px)) and left_px < max(
        int(round(0.03 * total_px)), int(round(0.32 * right_px))
    ):
        src_half = mask.copy()
        src_half[:, : max(0, half - max(4, int(round(0.03 * w))))] = False
    else:
        return mask

    # Estimate thoracic midline from bright chest silhouette (clamped tightly near image center).
    mid_x = (w - 1) / 2.0
    torso = img_norm > 0.15
    if np.any(torso[:, int(0.2 * w) : int(0.8 * w)]):
        _, t_xs = np.where(torso)
        torso_mid = 0.5 * (float(t_xs.min()) + float(t_xs.max()))
        if abs(torso_mid - mid_x) <= 0.08 * w:
            mid_x = torso_mid

    ys, xs = np.where(src_half)
    if ys.size == 0:
        return mask
    mir_xs = np.rint(2.0 * mid_x - xs).astype(np.int32)
    valid = (mir_xs >= 0) & (mir_xs < w)
    out = mask.copy()
    out[ys[valid], mir_xs[valid]] = True
    return out


def _split_merged_bilateral_at_spine(
    mask: np.ndarray,
    img_norm: np.ndarray | None,
    morph_close_px: int = 3,
) -> np.ndarray:
    """Split a merged bilateral lung mask at the pinched/bright mediastinal spine column."""
    h, w = mask.shape
    total_px = h * w
    wing_l = int(np.count_nonzero(mask[:, : int(round(0.42 * w))]))
    wing_r = int(np.count_nonzero(mask[:, int(round(0.58 * w)) :]))
    if wing_l < int(round(0.04 * total_px)) or wing_r < int(round(0.04 * total_px)):
        return mask

    c_lo = int(round(0.43 * w))
    c_hi = int(round(0.57 * w))
    if c_hi <= c_lo + 2:
        return mask

    col_occ = mask[:, c_lo:c_hi].sum(axis=0).astype(np.float64)
    if img_norm is not None:
        col_int = img_norm[int(round(0.15 * h)) : int(round(0.75 * h)), c_lo:c_hi].mean(axis=0)
        # Prefer thin mediastinal pinches that also sit on bright spinal/sternal bone.
        score = col_occ / max(1.0, float(h)) - 0.35 * col_int
    else:
        score = col_occ
    sep_x = c_lo + int(np.argmin(score))
    half_gap = max(3, morph_close_px + 2)
    out = mask.copy()
    out[:, max(0, sep_x - half_gap) : min(w, sep_x + half_gap + 1)] = False
    return out


def _pick_two_lungs(
    dark_cands: list[ContourCandidate],
    shape: tuple[int, int],
    img_norm: np.ndarray | None = None,
    morph_close_px: int = 3,
) -> np.ndarray:
    """Combine the best left and right lung fields with darkness weighting and symmetry fallback."""
    h, w = shape
    if not dark_cands:
        return np.zeros((h, w), dtype=bool)

    ref_dark_mean = min(c.mean_intensity for c in dark_cands)
    ordered = sorted(
        dark_cands,
        key=lambda c: (-_score_lung_candidate(c, (h, w), ref_dark_mean), -c.area, c.bbox, c.index),
    )

    if len(ordered) == 1:
        single = ordered[0].mask.copy()
        if img_norm is not None:
            single = _apply_symmetry_recovery(single, img_norm)
        return single

    # If the top candidate already spans both lungs across midline, split it cleanly along the
    # mediastinal spine column so left and right convex hulls stay separated.
    top = ordered[0]
    top_x0, top_x1 = top.bbox[1], top.bbox[3]
    if top.area >= int(round(0.14 * h * w)) and top_x0 < int(round(0.35 * w)) and top_x1 > int(round(0.65 * w)):
        return _split_merged_bilateral_at_spine(top.mask, img_norm, morph_close_px=morph_close_px)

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
        largest_area = max(c.area for c in ordered)
        # Accept contralateral match if reasonably sized, even when brightest/largest was split.
        if best_l.area >= 0.12 * largest_area and best_r.area >= 0.12 * largest_area:
            left_mask = _select_side_lung(left, (h, w), ref_dark_mean)
            right_mask = _select_side_lung(right, (h, w), ref_dark_mean)
            combined = left_mask | right_mask
            if img_norm is not None:
                combined = _apply_symmetry_recovery(combined, img_norm)
            return combined

    result = _select_side_lung(ordered, (h, w), ref_dark_mean)
    if img_norm is not None:
        result = _apply_symmetry_recovery(result, img_norm)
    return result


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

    # Recover lungs when a narrow outer border channel bridged internal cavities into b_lbls.
    if b_lbls:
        counts = np.bincount(labeled.ravel())
        cy0, cy1 = int(round(0.20 * h)), int(round(0.75 * h))
        cx0, cx1 = int(round(0.20 * w)), int(round(0.80 * w))
        bridged_mask = np.zeros((h, w), dtype=bool)
        for bl in b_lbls:
            if int(counts[bl]) < int(round(0.07 * total_px)):
                continue
            comp = labeled == bl
            if float(np.mean(norm_robust[comp])) >= 0.12 and np.any(comp[cy0:cy1, cx0:cx1]):
                bridged_mask |= comp

        if np.any(bridged_mask):
            open_r = max(2, int(round(0.006 * min(h, w))))
            open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
            opened = cv2.morphologyEx(bridged_mask.astype(np.uint8), cv2.MORPH_OPEN, open_k) > 0
            o_lbl, o_num = ndimage.label(opened)
            if o_num > 0:
                ob: set[int] = set()
                ob.update(np.unique(o_lbl[:, :margin]).tolist())
                ob.update(np.unique(o_lbl[:, w - margin :]).tolist())
                ob.update(np.unique(o_lbl[:margin, : int(0.12 * w)]).tolist())
                ob.update(np.unique(o_lbl[:margin, int(0.88 * w) :]).tolist())
                ob.discard(0)
                rescued = opened & (~np.isin(o_lbl, list(ob)))
                if np.any(rescued):
                    internal_dark |= rescued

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
        return _pick_two_lungs(tier1, (h, w), img_norm=img_norm, morph_close_px=cfg.morph_close_px)

    if not cfg.enable_dark_fallback:
        return _pick_two_lungs(tier1, (h, w), img_norm=img_norm, morph_close_px=cfg.morph_close_px)

    tier2_raw, norm_robust = _thoracic_dark_fallback_candidates(img_norm, log_resp, cfg)
    tier2 = _filter_dark_lung_candidates(tier2_raw, norm_robust)
    combined = _deduplicate_nested(plausible_tier1 + tier2)
    if not combined:
        combined = _deduplicate_nested(tier1 + tier2)
    return _pick_two_lungs(combined, (h, w), img_norm=norm_robust, morph_close_px=cfg.morph_close_px)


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
