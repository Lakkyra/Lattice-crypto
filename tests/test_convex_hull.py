"""Unit and integration tests for the convex hull post-processing step and polygon serialization."""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.measure import label as sk_label

from roi import (
    RoiConfig,
    VALID_HULL_MODES,
    compress_mask_zlib,
    polygons_to_mask,
    roi_mask,
    roi_mask_with_polygons,
    serialize_polygons,
)
from roi.evaluate import main as evaluate_main
from roi.pipeline import (
    _apply_convex_hull,
    _cleanup_mask,
    extract_mask_polygons,
    extract_roi_details,
)


def _make_two_c_lungs_image(shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Create a synthetic CXR phantom with two concave C-shaped dark lungs inside a torso."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    img = np.full((h, w), 12.0, dtype=np.float32)

    # Outer bright thorax ellipse well inside the 8 px border.
    torso = ((yy - h * 0.5) / (h * 0.40)) ** 2 + ((xx - w * 0.5) / (w * 0.36)) ** 2 <= 1.0
    img[torso] = 195.0

    # Left concave lung (circle with medial notch removed to form a clear concavity).
    left_disk = ((yy - h * 0.50) / 56.0) ** 2 + ((xx - w * 0.32) / 34.0) ** 2 <= 1.0
    left_notch = ((yy - h * 0.50) / 22.0) ** 2 + ((xx - (w * 0.32 + 22.0)) / 24.0) ** 2 <= 1.0
    left_lung = left_disk & ~left_notch

    # Right concave lung (circle with medial notch removed).
    right_disk = ((yy - h * 0.50) / 56.0) ** 2 + ((xx - w * 0.68) / 34.0) ** 2 <= 1.0
    right_notch = ((yy - h * 0.50) / 22.0) ** 2 + ((xx - (w * 0.68 - 22.0)) / 24.0) ** 2 <= 1.0
    right_lung = right_disk & ~right_notch

    img[left_lung | right_lung] = 28.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_concave_two_component_mask(shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Create a clean binary mask with two separated concave C-shaped components."""
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    # Left C-shape
    mask[60:196, 36:84] = True
    mask[85:171, 60:84] = False
    # Right C-shape (separated across columns 84..172)
    mask[60:196, 172:220] = True
    mask[85:171, 172:196] = False
    return mask


def test_hull_config_validation() -> None:
    """RoiConfig defaults to per_component and validates allowed hull modes."""
    assert VALID_HULL_MODES == frozenset({"none", "per_component", "global"})
    assert RoiConfig().hull == "per_component"

    for mode in ("none", "per_component", "global"):
        assert RoiConfig(hull=mode).hull == mode

    with pytest.raises(ValueError, match="hull"):
        RoiConfig(hull="invalid_mode")


def test_hull_modes_on_concave_two_component_mask() -> None:
    """per_component fills each component concavity separately; global merges across the gap."""
    raw = _make_concave_two_component_mask((256, 256))

    m_none, p_none, _ = _cleanup_mask(
        raw, RoiConfig(hull="none", morph_close_px=0, margin_px=0, border_px=8)
    )
    m_comp, p_comp, _ = _cleanup_mask(
        raw, RoiConfig(hull="per_component", morph_close_px=0, margin_px=0, border_px=8)
    )
    m_glob, p_glob, _ = _cleanup_mask(
        raw, RoiConfig(hull="global", morph_close_px=0, margin_px=0, border_px=8)
    )

    assert len(p_none) == 0
    assert len(p_comp) == 2
    assert len(p_glob) == 1

    for poly in p_comp + p_glob:
        assert poly.dtype == np.int32
        assert poly.ndim == 2 and poly.shape[1] == 2 and poly.shape[0] >= 3

    # Component connectivity: per_component preserves the gap; global fuses both halves.
    assert sk_label(m_none, connectivity=2).max() == 2
    assert sk_label(m_comp, connectivity=2).max() == 2
    assert sk_label(m_glob, connectivity=2).max() == 1

    # Concavities filled in per_component (midpoint of left notch col=70, row=128 is True),
    # while center gap (col=128, row=128) stays False in per_component and True in global.
    assert not m_none[128, 70]
    assert m_comp[128, 70]
    assert not m_comp[128, 128]
    assert m_glob[128, 128]

    assert np.count_nonzero(m_none) < np.count_nonzero(m_comp) < np.count_nonzero(m_glob)


def test_end_to_end_hull_modes_and_polygon_roundtrip() -> None:
    """Pipeline hull modes produce exact polygon round-trips and compact payloads."""
    img = _make_two_c_lungs_image((256, 256))

    cfg_none = RoiConfig(organ="lungs", log_sigma=2.5, hull="none", margin_px=2, border_px=8)
    cfg_comp = RoiConfig(organ="lungs", log_sigma=2.5, hull="per_component", margin_px=2, border_px=8)
    cfg_glob = RoiConfig(organ="lungs", log_sigma=2.5, hull="global", margin_px=2, border_px=8)

    res_none = extract_roi_details(img, cfg_none)
    res_comp = extract_roi_details(img, cfg_comp)
    res_glob = extract_roi_details(img, cfg_glob)

    assert len(res_none.hull_polygons) == 0
    assert len(res_comp.hull_polygons) == 2
    assert len(res_glob.hull_polygons) == 1

    assert np.count_nonzero(res_none.mask) < np.count_nonzero(res_comp.mask) < np.count_nonzero(res_glob.mask)

    mask_api, polys_api = roi_mask_with_polygons(img, cfg_comp)
    assert np.array_equal(mask_api, res_comp.mask)
    assert np.array_equal(roi_mask(img, cfg_comp), mask_api)

    reconstructed = polygons_to_mask(
        polys_api,
        img.shape,
        margin_px=cfg_comp.margin_px,
        border_px=cfg_comp.border_px,
    )
    assert np.array_equal(reconstructed, mask_api)

    reconstructed_glob = polygons_to_mask(
        res_glob.hull_polygons,
        img.shape,
        margin_px=cfg_glob.margin_px,
        border_px=cfg_glob.border_px,
    )
    assert np.array_equal(reconstructed_glob, res_glob.mask)

    raw_poly_bytes = serialize_polygons(polys_api)
    bmp_zlib_bytes = compress_mask_zlib(mask_api)
    assert len(raw_poly_bytes) > 0
    assert len(bmp_zlib_bytes) > 0
    assert len(extract_mask_polygons(mask_api)) == 2


def test_min_area_drops_small_components_before_hull() -> None:
    """Components smaller than min_area are discarded prior to computing convex hulls."""
    mask = np.zeros((256, 256), dtype=bool)
    mask[50:150, 50:150] = True  # 10,000 px (well above min_area)
    mask[200:205, 200:205] = True  # 25 px (well below 1% of 256x256 = 655 px)

    cfg = RoiConfig(hull="per_component", min_region_area_frac=0.01)
    out_mask, polys = _apply_convex_hull(mask, cfg)

    assert len(polys) == 1
    assert polys[0].dtype == np.int32
    assert sk_label(out_mask, connectivity=2).max() == 1
    assert not out_mask[202, 202]
    assert out_mask[100, 100]


def test_border_clipping_emits_warning_and_no_warning_when_interior() -> None:
    """Warning fires iff a non-none hull mask is clipped by the border_px steganography frame."""
    # Case 1: component touches the border_px=12 band -> clipped + warning.
    edge_mask = np.zeros((128, 128), dtype=bool)
    edge_mask[4:80, 4:80] = True
    cfg_clip = RoiConfig(hull="per_component", morph_close_px=0, margin_px=2, border_px=12)

    with pytest.warns(UserWarning, match="clipped"):
        m_clip, _, clipped_px = _cleanup_mask(edge_mask, cfg_clip)

    assert clipped_px > 0
    assert not np.any(m_clip[:12, :])
    assert not np.any(m_clip[:, :12])

    # Verify warning and metadata also surface through extract_roi_details on a wide border phantom.
    phantom = _make_two_c_lungs_image((256, 256))
    cfg_wide_border = RoiConfig(organ="lungs", log_sigma=2.5, hull="per_component", border_px=56)
    with pytest.warns(UserWarning, match="clipped"):
        res_clip = extract_roi_details(phantom, cfg_wide_border)
    assert res_clip.hull_clipped is True
    assert res_clip.clipped_border_pixels > 0

    # Case 2: strictly interior -> zero clipping warnings.
    interior_mask = np.zeros((128, 128), dtype=bool)
    interior_mask[32:96, 32:96] = True
    cfg_ok = RoiConfig(hull="per_component", morph_close_px=0, margin_px=2, border_px=8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_ok, polys_ok, clipped_ok = _cleanup_mask(interior_mask, cfg_ok)

    assert clipped_ok == 0
    assert len(polys_ok) == 1
    assert not any("clipped" in str(w.message).lower() for w in caught)
    assert np.any(m_ok)


def test_evaluate_compare_hulls_cli_writes_comparison_csv(tmp_path: Path) -> None:
    """--compare-hulls evaluates none, per_component, global and writes hull_comparison.csv."""
    imgs_dir = tmp_path / "imgs"
    masks_dir = tmp_path / "masks"
    out_dir = tmp_path / "eval_out"
    imgs_dir.mkdir()
    masks_dir.mkdir()

    phantom = _make_two_c_lungs_image((128, 128))
    # Restrict GT inside torso band so background is excluded cleanly.
    yy, xx = np.ogrid[:128, :128]
    torso = ((yy - 64.0) / 51.2) ** 2 + ((xx - 64.0) / 46.0) ** 2 <= 1.0
    gt_mask = np.where(torso & (phantom < 50), 255, 0).astype(np.uint8)

    for idx in range(2):
        name = f"case_{idx}.png"
        cv2.imwrite(str(imgs_dir / name), phantom)
        cv2.imwrite(str(masks_dir / name), gt_mask)

    rc = evaluate_main(
        [
            "--images-dir",
            str(imgs_dir),
            "--masks-dir",
            str(masks_dir),
            "--out",
            str(out_dir),
            "--organ",
            "lungs",
            "--sigma",
            "2.0",
            "--compare-hulls",
        ]
    )
    assert rc == 0

    comp_csv = out_dir / "hull_comparison.csv"
    assert comp_csv.is_file()
    with comp_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert [r["hull_mode"] for r in rows] == ["none", "per_component", "global"]
    expected_cols = {
        "hull_mode",
        "mean_dice",
        "mean_precision",
        "mean_recall",
        "mean_leakage",
        "mean_roi_area_frac",
        "mean_runtime_ms",
        "mean_zlib_bitmap_bytes",
        "mean_polygon_raw_bytes",
        "mean_polygon_zlib_bytes",
    }
    assert expected_cols.issubset(rows[0].keys())

    for mode in ("none", "per_component", "global"):
        metrics_csv = out_dir / f"hull_{mode}" / "metrics.csv"
        assert metrics_csv.is_file()
        assert (out_dir / f"hull_{mode}" / "overlays" / "case_0.png").is_file()

    comp_overlay = out_dir / "comparison_overlays" / "case_0.png"
    assert comp_overlay.is_file()
    stitched = cv2.imread(str(comp_overlay))
    single = cv2.imread(str(out_dir / "hull_none" / "overlays" / "case_0.png"))
    assert stitched is not None and single is not None
    assert stitched.shape[1] == single.shape[1] * 3 + 8
    assert stitched.shape[0] > single.shape[0]
