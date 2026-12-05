"""Laplacian of Gaussian (LoG) filtering and Marr-Hildreth zero-crossing edge detection."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def compute_log(
    img_norm: np.ndarray,
    denoise_sigma: float = 1.0,
    log_sigma: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply optional light Gaussian denoising and ``scipy.ndimage.gaussian_laplace``.

    Args:
        img_norm: 2D float image normalized to ``[0, 1]``.
        denoise_sigma: Pre-smoothing Gaussian sigma; ``0`` skips pre-smoothing.
        log_sigma: LoG filter scale sigma.

    Returns:
        Tuple of ``(denoised_image, log_response)``.
    """
    if denoise_sigma > 0:
        denoised = ndimage.gaussian_filter(img_norm, sigma=denoise_sigma)
    else:
        denoised = img_norm.copy()
    log_resp = ndimage.gaussian_laplace(denoised, sigma=log_sigma)
    return denoised, log_resp


def _accumulate_crossing(
    crossings: np.ndarray,
    strength: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    sl_a: tuple[slice, slice],
    sl_b: tuple[slice, slice],
) -> None:
    """Update zero-crossing and transition strength arrays for one directional neighbor pair."""
    opposite = (a > 0) ^ (b > 0)
    opposite &= (a != 0) & (b != 0)
    if not np.any(opposite):
        return
    rows, cols = np.nonzero(opposite)
    va = a[rows, cols]
    vb = b[rows, cols]
    diff = np.abs(va - vb)
    pick_a = np.abs(va) <= np.abs(vb)

    ra, ca = rows[pick_a], cols[pick_a]
    if ra.size:
        ca_view = crossings[sl_a]
        sa_view = strength[sl_a]
        ca_view[ra, ca] = True
        sa_view[ra, ca] = np.maximum(sa_view[ra, ca], diff[pick_a])

    rb, cb = rows[~pick_a], cols[~pick_a]
    if rb.size:
        cb_view = crossings[sl_b]
        sb_view = strength[sl_b]
        cb_view[rb, cb] = True
        sb_view[rb, cb] = np.maximum(sb_view[rb, cb], diff[~pick_a])


def marr_hildreth_zero_crossings(
    log_resp: np.ndarray,
    strength_thresh: float | None = None,
    rel_thresh: float = 0.03,
    hysteresis_low_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect Marr-Hildreth zero-crossings with a crossing-strength threshold.

    Checks adjacent horizontal, vertical, and both diagonal pairs (selecting the pixel closer
    to zero on each crossing) as well as exact zeros flanked by opposite-sign neighbors.

    Args:
        log_resp: 2D LoG filter response.
        strength_thresh: Absolute zero-crossing magnitude difference threshold. When ``None``,
            defaults to ``rel_thresh * max(|log_resp|)``.
        rel_thresh: Relative threshold fraction when ``strength_thresh`` is ``None``.
        hysteresis_low_ratio: Low-threshold fraction of high threshold for connected hysteresis
            propagation. Set to ``1.0`` for single-threshold behavior.

    Returns:
        Tuple of ``(binary_edges_bool, crossing_strength_map)``.
    """
    h, w = log_resp.shape
    crossings = np.zeros((h, w), dtype=bool)
    strength = np.zeros((h, w), dtype=np.float32)

    if h < 3 or w < 3:
        return crossings, strength

    # Adjacent 4-direction pairs: horizontal, vertical, and both diagonals.
    _accumulate_crossing(
        crossings,
        strength,
        log_resp[:, :-1],
        log_resp[:, 1:],
        (slice(None), slice(0, -1)),
        (slice(None), slice(1, None)),
    )
    _accumulate_crossing(
        crossings,
        strength,
        log_resp[:-1, :],
        log_resp[1:, :],
        (slice(0, -1), slice(None)),
        (slice(1, None), slice(None)),
    )
    _accumulate_crossing(
        crossings,
        strength,
        log_resp[:-1, :-1],
        log_resp[1:, 1:],
        (slice(0, -1), slice(0, -1)),
        (slice(1, None), slice(1, None)),
    )
    _accumulate_crossing(
        crossings,
        strength,
        log_resp[:-1, 1:],
        log_resp[1:, :-1],
        (slice(0, -1), slice(1, None)),
        (slice(1, None), slice(0, -1)),
    )

    # Exact zeros situated between opposite-sign neighbors across 4 axes.
    center_zero = log_resp[1:-1, 1:-1] == 0.0
    if np.any(center_zero):
        axes = [
            (log_resp[1:-1, :-2], log_resp[1:-1, 2:]),
            (log_resp[:-2, 1:-1], log_resp[2:, 1:-1]),
            (log_resp[:-2, :-2], log_resp[2:, 2:]),
            (log_resp[:-2, 2:], log_resp[2:, :-2]),
        ]
        exact_cross = np.zeros_like(center_zero)
        exact_strength = np.zeros_like(center_zero, dtype=np.float64)
        for p_neg, p_pos in axes:
            cond = center_zero & ((p_neg * p_pos) < 0.0)
            exact_cross |= cond
            exact_strength = np.maximum(exact_strength, np.where(cond, np.abs(p_neg - p_pos), 0.0))
        crossings[1:-1, 1:-1] |= exact_cross
        strength[1:-1, 1:-1] = np.maximum(strength[1:-1, 1:-1], exact_strength)

    abs_resp = np.abs(log_resp)
    peak = float(np.max(abs_resp))
    if peak <= 1e-12:
        return np.zeros((h, w), dtype=bool), strength

    # Clamp outlier spike influence (e.g., bright scanner text stamps) via 98.5th percentile.
    p985 = float(np.percentile(abs_resp, 98.5))
    scale_ref = min(peak, 3.0 * p985) if p985 > 1e-12 else peak
    high_thresh = float(strength_thresh) if strength_thresh is not None else rel_thresh * scale_ref
    strong = crossings & (strength >= high_thresh)
    if hysteresis_low_ratio >= 1.0 or not np.any(strong):
        return strong, strength

    low_thresh = high_thresh * hysteresis_low_ratio
    weak = crossings & (strength >= low_thresh)
    structure = np.ones((3, 3), dtype=bool)
    edges = ndimage.binary_propagation(strong, mask=weak, structure=structure)
    return np.asarray(edges, dtype=bool), strength
