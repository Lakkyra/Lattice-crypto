"""Boundary tracking with contour hierarchy preservation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage import measure
from skimage.draw import polygon

from .config import RoiConfig


@dataclass(frozen=True)
class ContourCandidate:
    """A tracked closed contour together with its hierarchy and region statistics."""

    index: int
    contour: np.ndarray
    parent: int
    children: tuple[int, ...]
    depth: int
    mask: np.ndarray
    area: int
    bbox: tuple[int, int, int, int]
    touches_border: bool
    mean_intensity: float
    median_intensity: float
    ring_mean_intensity: float


def _ring_stats(
    mask: np.ndarray,
    img_norm: np.ndarray,
    bbox: tuple[int, int, int, int],
    ring_radius: int | None = None,
) -> tuple[float, float, float]:
    """Compute interior mean/median intensity and surrounding ring mean intensity."""
    h, w = mask.shape
    if ring_radius is None:
        ring_radius = max(5, int(round(0.014 * min(h, w))))
    y0, x0, y1, x1 = bbox
    sub_mask_tight = mask[y0:y1, x0:x1]
    vals = img_norm[y0:y1, x0:x1][sub_mask_tight]
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))

    pad = ring_radius + 1
    ry0 = max(0, y0 - pad)
    ry1 = min(h, y1 + pad)
    rx0 = max(0, x0 - pad)
    rx1 = min(w, x1 + pad)

    sub_mask = mask[ry0:ry1, rx0:rx1].astype(np.uint8)
    k = 2 * ring_radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(sub_mask, kernel) > 0
    ring = dilated & (~(sub_mask > 0))
    if np.any(ring):
        ring_mean = float(np.mean(img_norm[ry0:ry1, rx0:rx1][ring]))
    else:
        ring_mean = mean_val
    return mean_val, median_val, ring_mean


def _compute_depths(parents: list[int]) -> list[int]:
    """Compute nesting depth for each contour in a hierarchy."""
    depths = [-1] * len(parents)
    for i in range(len(parents)):
        d = 0
        cur = parents[i]
        seen = {i}
        while cur >= 0 and cur not in seen:
            seen.add(cur)
            d += 1
            cur = parents[cur]
        depths[i] = d
    return depths


def _build_candidate(
    idx: int,
    contour: np.ndarray,
    parent: int,
    children: tuple[int, ...],
    depth: int,
    mask: np.ndarray,
    img_norm: np.ndarray,
    border_margin: int,
    bbox: tuple[int, int, int, int] | None = None,
    area: int | None = None,
) -> ContourCandidate:
    """Construct a ``ContourCandidate`` from a filled boolean mask."""
    h, w = mask.shape
    if bbox is None or area is None:
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bbox = (y0, x0, y1, x1)
        area = int(ys.size)
    else:
        y0, x0, y1, x1 = bbox
    touches = (
        y0 <= border_margin
        or x0 <= border_margin
        or y1 >= h - border_margin
        or x1 >= w - border_margin
    )
    mean_v, med_v, ring_v = _ring_stats(mask, img_norm, bbox=bbox)
    return ContourCandidate(
        index=idx,
        contour=contour,
        parent=parent,
        children=children,
        depth=depth,
        mask=mask,
        area=area,
        bbox=(y0, x0, y1, x1),
        touches_border=touches,
        mean_intensity=mean_v,
        median_intensity=med_v,
        ring_mean_intensity=ring_v,
    )


def _extract_cv2_candidates(
    binary_map: np.ndarray,
    img_norm: np.ndarray,
    min_area: int,
    max_area: int,
    border_margin: int,
) -> list[ContourCandidate]:
    """Track contours with ``cv2.findContours(..., RETR_TREE)`` keeping parent/child links."""
    h, w = binary_map.shape
    contours, hierarchy = cv2.findContours(
        binary_map.astype(np.uint8),
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if hierarchy is None or len(contours) == 0:
        return []

    hier = hierarchy[0]
    n = len(contours)
    parents = [int(hier[i][3]) for i in range(n)]
    children_map: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p >= 0:
            children_map[p].append(i)
    depths = _compute_depths(parents)

    # First pass: compute filled masks inside contour bounding boxes to avoid full-image overhead.
    filled_masks: dict[int, tuple[np.ndarray, tuple[int, int, int, int], int]] = {}
    for i, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < min_area:
            continue
        sub = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(sub, [cnt - [bx, by]], 0, 255, thickness=cv2.FILLED)
        area = int(cv2.countNonZero(sub))
        if min_area <= area <= max_area:
            mask = np.zeros((h, w), dtype=bool)
            mask[by : by + bh, bx : bx + bw] = sub > 0
            filled_masks[i] = (mask, (by, bx, by + bh, bx + bw), area)

    # Remap parent/children indices among retained candidates (walking up skipped ancestors).
    old_to_new: dict[int, int] = {}
    kept_old_indices = sorted(filled_masks.keys())
    for new_i, old_i in enumerate(kept_old_indices):
        old_to_new[old_i] = new_i

    remapped_parents: list[int] = []
    remapped_children: list[list[int]] = [[] for _ in kept_old_indices]
    for new_i, old_i in enumerate(kept_old_indices):
        p = parents[old_i]
        while p >= 0 and p not in old_to_new:
            p = parents[p]
        new_p = old_to_new[p] if p >= 0 else -1
        remapped_parents.append(new_p)
        if new_p >= 0:
            remapped_children[new_p].append(new_i)

    remapped_depths = _compute_depths(remapped_parents)

    candidates: list[ContourCandidate] = []
    for new_i, old_i in enumerate(kept_old_indices):
        mask, bbox, area = filled_masks[old_i]
        candidates.append(
            _build_candidate(
                idx=new_i,
                contour=contours[old_i],
                parent=remapped_parents[new_i],
                children=tuple(remapped_children[new_i]),
                depth=remapped_depths[new_i],
                mask=mask,
                img_norm=img_norm,
                border_margin=border_margin,
                bbox=bbox,
                area=area,
            )
        )
    return candidates


def _extract_skimage_candidates(
    log_resp: np.ndarray,
    img_norm: np.ndarray,
    min_area: int,
    max_area: int,
    border_margin: int,
) -> list[ContourCandidate]:
    """Track zero-level contours via ``skimage.measure.find_contours`` and infer nesting."""
    h, w = log_resp.shape
    raw_contours = measure.find_contours(log_resp, level=0.0)
    raw_items: list[tuple[np.ndarray, np.ndarray, int]] = []
    for rc in raw_contours:
        if rc.shape[0] < 6:
            continue
        rr, cc = polygon(rc[:, 0], rc[:, 1], shape=(h, w))
        if rr.size < min_area or rr.size > max_area:
            continue
        mask = np.zeros((h, w), dtype=bool)
        mask[rr, cc] = True
        area = int(np.count_nonzero(mask))
        if min_area <= area <= max_area:
            # Store as (N, 1, 2) int32 (x, y) coordinates compatible with cv2.drawContours.
            cnt_xy = np.round(rc[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
            raw_items.append((cnt_xy, mask, area))

    # Sort descending by area so outer contours precede inner children deterministically.
    raw_items.sort(key=lambda item: (-item[2], int(np.argmax(item[1]))))
    n = len(raw_items)
    parents = [-1] * n
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        mask_i = raw_items[i][1]
        area_i = raw_items[i][2]
        # Smallest enclosing larger contour is the immediate parent.
        for j in range(i - 1, -1, -1):
            if raw_items[j][2] <= area_i:
                continue
            overlap = np.count_nonzero(mask_i & raw_items[j][1])
            if overlap >= 0.85 * area_i:
                parents[i] = j
                children[j].append(i)
                break
    depths = _compute_depths(parents)

    return [
        _build_candidate(
            idx=i,
            contour=raw_items[i][0],
            parent=parents[i],
            children=tuple(children[i]),
            depth=depths[i],
            mask=raw_items[i][1],
            img_norm=img_norm,
            border_margin=border_margin,
        )
        for i in range(n)
    ]


def extract_contours_from_binary(
    binary_map: np.ndarray,
    img_norm: np.ndarray,
    min_area: int,
    max_area: int,
    border_margin: int = 1,
) -> list[ContourCandidate]:
    """Extract hierarchical ``ContourCandidate`` regions from any binary edge/region map."""
    return _extract_cv2_candidates(
        binary_map=binary_map,
        img_norm=img_norm,
        min_area=min_area,
        max_area=max_area,
        border_margin=border_margin,
    )


def extract_contours_with_hierarchy(
    edges: np.ndarray,
    log_resp: np.ndarray,
    img_norm: np.ndarray,
    cfg: RoiConfig,
) -> list[ContourCandidate]:
    """Track closed contours and preserve nesting hierarchy using ``cv2`` or ``skimage``."""
    h, w = img_norm.shape
    total_px = h * w
    min_area = max(16, int(round(cfg.min_region_area_frac * total_px)))
    max_area = max(min_area + 1, int(round(cfg.max_region_area_frac * total_px)))
    border_margin = max(1, min(cfg.border_px // 2, 2)) if cfg.border_px > 0 else 0

    if cfg.contour_backend == "skimage":
        return _extract_skimage_candidates(
            log_resp=log_resp,
            img_norm=img_norm,
            min_area=min_area,
            max_area=max_area,
            border_margin=border_margin,
        )

    edge_map = edges.astype(np.uint8)
    if cfg.edge_close_px > 0:
        k = 2 * cfg.edge_close_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        edge_map = cv2.morphologyEx(edge_map, cv2.MORPH_CLOSE, kernel)

    return _extract_cv2_candidates(
        binary_map=edge_map,
        img_norm=img_norm,
        min_area=min_area,
        max_area=max_area,
        border_margin=border_margin,
    )
