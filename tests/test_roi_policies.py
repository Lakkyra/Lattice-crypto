"""Unit and integration tests for whole-body, CT lung, and policy comparison APIs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import pytest

from roi import RoiConfig, roi_mask, roi_masks
from roi.compare import main as compare_main
from roi.evaluate import compute_metrics


def _make_synthetic_xray_with_specks(
    shape: tuple[int, int] = (256, 256),
    invert_polarity: bool = False,
    touch_bottom: bool = False,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic X-ray with body ellipse, interior lung attenuation, and small text-like specks."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    cy = (h - 32.0) if touch_bottom else (h / 2.0)
    cx = w / 2.0
    ry, rx = (96.0 if not touch_bottom else 70.0), 76.0
    body_gt = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    # Darker left/right lung interiors inside the brighter torso ellipse.
    lung_l = (((yy - (cy - 10.0)) / 42.0) ** 2 + ((xx - (cx - 28.0)) / 18.0) ** 2) <= 1.0
    lung_r = (((yy - (cy - 10.0)) / 42.0) ** 2 + ((xx - (cx + 28.0)) / 18.0) ** 2) <= 1.0

    rng = np.random.default_rng(seed)
    clean = np.full((h, w), 0.10, dtype=np.float64)
    clean[body_gt] = 0.78
    clean[lung_l | lung_r] = 0.36
    if invert_polarity:
        clean = 1.0 - clean

    # Add small bright text-like marker specks in the upper corners (outside body_gt).
    speck_val = 0.02 if invert_polarity else 0.96
    clean[12:15, 16:22] = speck_val
    clean[14:17, w - 24 : w - 18] = speck_val

    noisy = np.clip(clean + rng.normal(0.0, 0.02, size=(h, w)), 0.0, 1.0)
    img = np.round(noisy * 255.0).astype(np.uint8)
    return img, body_gt


def _make_synthetic_ct_hu(
    shape: tuple[int, int] = (512, 512),
    touch_edge: bool = False,
    seed: int = 23,
) -> dict[str, np.ndarray]:
    """Synthetic axial chest CT slice in HU: air=-1000, body=+40, lungs=-800, arms, couch."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]

    cy = (h - 0.21 * h) if touch_edge else (h * 0.44)
    cx = w / 2.0
    torso = (((yy - cy) / (0.22 * h)) ** 2 + ((xx - cx) / (0.28 * w)) ** 2) <= 1.0

    # Two separate arm blobs left and right of torso (separated by air gap).
    arm_l = (((yy - (cy + 0.015 * h)) / (0.095 * h)) ** 2 + ((xx - (cx - 0.375 * w)) / (0.06 * w)) ** 2) <= 1.0
    arm_r = (((yy - (cy + 0.015 * h)) / (0.095 * h)) ** 2 + ((xx - (cx + 0.375 * w)) / (0.06 * w)) ** 2) <= 1.0

    # Two well-separated lungs inside the torso at -800 HU.
    lung_l = (((yy - (cy - 0.015 * h)) / (0.12 * h)) ** 2 + ((xx - (cx - 0.11 * w)) / (0.07 * w)) ** 2) <= 1.0
    lung_r = (((yy - (cy - 0.015 * h)) / (0.12 * h)) ** 2 + ((xx - (cx + 0.11 * w)) / (0.07 * w)) ** 2) <= 1.0

    # Elongated CT scanner couch strip below the torso (or touching bottom edge).
    couch = np.zeros((h, w), dtype=bool)
    x0 = int(round(cx - 0.30 * w))
    x1 = int(round(cx + 0.30 * w))
    if touch_edge:
        couch[h - int(round(0.055 * h)) : h, x0:x1] = True
    else:
        y0 = int(round(cy + 0.29 * h))
        y1 = int(round(cy + 0.35 * h))
        couch[y0:y1, x0:x1] = True

    rng = np.random.default_rng(seed)
    hu = np.full((h, w), -1000.0, dtype=np.float64)
    hu[torso | arm_l | arm_r | couch] = 40.0
    hu[lung_l | lung_r] = -800.0
    hu = hu + rng.normal(0.0, 12.0, size=(h, w))

    return {
        "hu": hu,
        "body_with_couch": torso | arm_l | arm_r | couch,
        "body_without_couch": torso | arm_l | arm_r,
        "arms": arm_l | arm_r,
        "couch": couch,
        "lungs": lung_l | lung_r,
    }


def _write_ct_dicom(path: Path, hu_arr: np.ndarray) -> None:
    """Write a synthetic uint16 DICOM CT slice with RescaleSlope=1, RescaleIntercept=-1024."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "CT"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = hu_arr.shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1024.0
    raw = np.clip(np.round(hu_arr + 1024.0), 0, 65535).astype(np.uint16)
    ds.PixelData = raw.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_body_policy_synthetic_xray_and_auto_polarity() -> None:
    """Body policy achieves Dice > 0.95 on normal & bright-border X-rays while dropping specks."""
    img_dark, body_gt = _make_synthetic_xray_with_specks(invert_polarity=False)
    cfg = RoiConfig(roi_policy="body")
    pred_dark = roi_mask(img_dark, cfg)

    assert pred_dark.dtype == np.bool_ and pred_dark.shape == img_dark.shape
    metrics_dark = compute_metrics(pred_dark, body_gt)
    assert metrics_dark["dice"] > 0.95, f"Expected X-ray body Dice > 0.95, got {metrics_dark}"
    # Corner text-like specks must be removed by opening.
    assert not np.any(pred_dark[:25, :30])
    assert not np.any(pred_dark[:25, -30:])

    img_bright, body_gt_b = _make_synthetic_xray_with_specks(invert_polarity=True)
    pred_bright = roi_mask(img_bright, cfg)
    metrics_bright = compute_metrics(pred_bright, body_gt_b)
    assert metrics_bright["dice"] > 0.95, f"Expected inverted X-ray body Dice > 0.95, got {metrics_bright}"


def test_body_and_organ_policies_synthetic_ct_hu() -> None:
    """CT body keeps arms+couch (Dice > 0.95), optional remove_couch drops couch, lungs subset of body."""
    ct = _make_synthetic_ct_hu(shape=(512, 512), touch_edge=False)
    hu = ct["hu"]

    res_keep = roi_masks(hu, RoiConfig(modality="auto", remove_couch=False))
    body_keep = res_keep["body"]
    organ_ct = res_keep["organ"]
    qa = res_keep["qa"]

    assert qa["modality"] == "ct"
    assert qa["in_hu"] is True
    assert qa["qa_failed"] is False

    m_keep = compute_metrics(body_keep, ct["body_with_couch"])
    assert m_keep["dice"] > 0.95, f"Expected CT body+couch Dice > 0.95, got {m_keep}"
    # Both separate arm blobs must remain encrypted in the body mask.
    assert np.count_nonzero(body_keep & ct["arms"]) / np.count_nonzero(ct["arms"]) > 0.95
    # Lungs (organ policy) must be accurately extracted and strictly inside body mask.
    m_lungs = compute_metrics(organ_ct, ct["lungs"])
    assert m_lungs["dice"] > 0.90, f"Expected CT lungs Dice > 0.90, got {m_lungs}"
    assert float(qa["organ_in_body"]) == pytest.approx(1.0, abs=1e-6)

    # Optional remove_couch=True strips the couch while preserving torso + separate arms.
    body_nocouch = roi_mask(hu, RoiConfig(roi_policy="body", modality="ct", remove_couch=True))
    m_nocouch = compute_metrics(body_nocouch, ct["body_without_couch"])
    assert m_nocouch["dice"] > 0.95, f"Expected CT body without couch Dice > 0.95, got {m_nocouch}"
    assert np.count_nonzero(body_nocouch & ct["arms"]) / np.count_nonzero(ct["arms"]) > 0.95
    assert np.count_nonzero(body_nocouch & ct["couch"]) == 0


def test_border_touching_body_flagged_and_preserved_by_default() -> None:
    """Border-touching body is kept when border_policy='none' (default) and flagged in QA."""
    ct = _make_synthetic_ct_hu(shape=(512, 512), touch_edge=True)
    res = roi_masks(ct["hu"], RoiConfig())
    qa = res["qa"]
    body = res["body"]

    assert qa["body_touches_border"] is True
    assert float(qa["border_pixel_frac"]) > 0.0
    assert np.any(body[-1, :])

    body_cleared = roi_mask(
        ct["hu"],
        RoiConfig(roi_policy="body", border_policy="clear", border_px=8),
    )
    assert not np.any(body_cleared[-8:, :])


def test_solidity_gated_convex_hull_auto_vs_always() -> None:
    """Concave U-shaped component (solidity < 0.85) skips hull under hull_policy='auto'."""
    h, w = 256, 256
    conc = np.zeros((h, w), dtype=np.uint8)
    # Build a thick U-shape whose solidity is well below 0.85.
    conc[60:200, 60:92] = 210
    conc[60:200, 164:196] = 210
    conc[168:200, 60:196] = 210
    conc_gt = conc > 0

    auto_res = roi_masks(conc, RoiConfig(hull_policy="auto"))
    always_res = roi_masks(conc, RoiConfig(hull_policy="always"))
    assert float(auto_res["qa"]["solidity"]) < 0.85
    assert float(auto_res["qa"]["hull_inflation"]) == pytest.approx(1.0, abs=0.01)
    assert compute_metrics(auto_res["body"], conc_gt)["dice"] > 0.90
    assert float(always_res["qa"]["hull_inflation"]) > 1.25


def test_blank_image_fails_closed_for_body_policy() -> None:
    """Blank or uniform images trigger qa_failed=True and return full-image True mask."""
    blank_u8 = np.full((128, 128), 32, dtype=np.uint8)
    blank_hu = np.full((128, 128), -1000.0, dtype=np.float64)

    for arr in (blank_u8, blank_hu):
        res = roi_masks(arr, RoiConfig())
        assert res["qa"]["qa_failed"] is True
        assert res["body"].shape == arr.shape
        assert res["body"].dtype == np.bool_
        assert np.all(res["body"])
        assert np.array_equal(roi_mask(arr, RoiConfig(roi_policy="body")), res["body"])


def test_determinism_and_input_immutability() -> None:
    """Repeated calls yield bit-identical body and CT organ masks without mutating input."""
    ct = _make_synthetic_ct_hu(shape=(256, 256))
    hu = ct["hu"].copy()
    snapshot = hu.copy()
    hu.setflags(write=False)

    cfg = RoiConfig(modality="auto", remove_couch=False)
    r1 = roi_masks(hu, cfg)
    r2 = roi_masks(hu, cfg)
    assert np.array_equal(r1["body"], r2["body"])
    assert np.array_equal(r1["organ"], r2["organ"])
    assert np.array_equal(hu, snapshot)


def test_compare_cli_end_to_end_xray_and_dicom_ct(tmp_path: Path) -> None:
    """Comparison CLI processes X-ray PNG + CT DICOM into 4-panel PNGs, metrics.csv, summary.csv."""
    import cv2

    xray_dir = tmp_path / "scans_xray"
    ct_dir = tmp_path / "scans_ct"
    out_dir = tmp_path / "out_compare"
    xray_dir.mkdir()
    ct_dir.mkdir()

    img_x, _ = _make_synthetic_xray_with_specks()
    cv2.imwrite(str(xray_dir / "syn_xray_0.png"), img_x)

    ct = _make_synthetic_ct_hu(shape=(256, 256))
    _write_ct_dicom(ct_dir / "syn_ct_0.dcm", ct["hu"])

    rc = compare_main(["--data", str(xray_dir), str(ct_dir), "--n", "4", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "summary.csv").exists()
    assert len(list((out_dir / "panels").glob("*_comparison.png"))) == 2

    metrics_text = (out_dir / "metrics.csv").read_text(encoding="utf-8")
    summary_text = (out_dir / "summary.csv").read_text(encoding="utf-8")
    assert "xray" in metrics_text and "ct" in metrics_text
    assert "±" in summary_text
    assert "speedup_body" in summary_text


def test_body_auto_hull_skips_splayed_limbs_and_keeps_moderate_concavity() -> None:
    """Default body policy (auto @ solidity >= 0.80) skips splayed limbs/deep bays, hulls moderate ones."""
    h, w = 256, 256
    yy, xx = np.ogrid[:h, :w]

    # 1. Deeply concave C-bay (solidity < 0.80): default auto skips hull; explicit always bridges it.
    outer = (((yy - 128.0) / 80.0) ** 2 + ((xx - 128.0) / 80.0) ** 2) <= 1.0
    inner_core = (((yy - 128.0) / 48.0) ** 2 + ((xx - 128.0) / 48.0) ** 2) <= 1.0
    notch = (np.abs(yy - 128.0) <= 22.0) & (xx >= 128.0)

    ring_c = np.zeros((h, w), dtype=np.uint8)
    ring_c[outer & (~inner_core) & (~notch)] = 210

    cfg_default = RoiConfig(roi_policy="body")
    assert cfg_default.resolved_hull_policy() == "auto"
    assert cfg_default.solidity_hull_threshold == pytest.approx(0.80)

    res_auto = roi_masks(ring_c, RoiConfig())
    assert float(res_auto["qa"]["solidity_body"]) < 0.80
    assert float(res_auto["qa"]["hull_inflation_body"]) == pytest.approx(1.0, abs=0.01)

    res_always = roi_masks(ring_c, RoiConfig(hull_policy="always"))
    assert float(res_always["qa"]["hull_inflation_body"]) > 1.25
    assert np.mean(res_always["body"][inner_core]) > 0.99

    # 2. Splayed hand-like shape: web space between splayed thumb and index finger stays unmasked.
    hand = np.zeros((h, w), dtype=np.uint8)
    # Palm + index finger up + splayed thumb angled left
    hand[130:220, 105:175] = 200
    hand[45:135, 115:145] = 200
    hand[45:135, 150:175] = 200
    for row in range(85, 175):
        offset = int(round((175 - row) * 0.75))
        c0 = max(25, 105 - offset)
        hand[row, c0 : c0 + 26] = 200
    web_air_probe = (yy >= 75) & (yy <= 115) & (xx >= 85) & (xx <= 105)
    hand_res = roi_masks(hand, RoiConfig())
    assert float(hand_res["qa"]["solidity_body"]) < 0.80
    assert float(hand_res["qa"]["hull_inflation_body"]) == pytest.approx(1.0, abs=0.01)
    assert np.mean(hand_res["body"][web_air_probe]) < 0.05

    # 3. Moderate torso-like bay (0.80 <= solidity < 0.85): still hulled cleanly under default auto.
    torso = np.zeros((h, w), dtype=np.uint8)
    body_oval = (((yy - 128.0) / 86.0) ** 2 + ((xx - 128.0) / 76.0) ** 2) <= 1.0
    torso[body_oval] = 200
    bay = (yy >= 92) & (yy <= 164) & (xx <= 106)
    torso[bay] = 0
    torso_res = roi_masks(torso, RoiConfig())
    assert 0.80 <= float(torso_res["qa"]["solidity_body"]) < 0.85
    assert float(torso_res["qa"]["hull_inflation_body"]) > 1.15


def test_white_collimation_shutter_and_cropped_chest_polarity() -> None:
    """Saturated white shutter bars do not invert central limb X-ray or mask shutters as body."""
    h, w = 256, 256
    img = np.zeros((h, w), dtype=np.uint8)
    # Left & right flat white collimator shutters + central bright limb in dark air.
    img[:, :40] = 255
    img[:, w - 40 :] = 255
    img[20 : h - 20, 96:160] = 155
    img[20 : h - 20, 114:142] = 220

    limb_gt = np.zeros((h, w), dtype=bool)
    limb_gt[20 : h - 20, 96:160] = True

    body_limb = roi_mask(img, RoiConfig(roi_policy="body"))
    assert compute_metrics(body_limb, limb_gt)["dice"] > 0.90
    assert not np.any(body_limb[:, :20])
    assert not np.any(body_limb[:, -20:])


def test_extract_cli_policy_and_url_support(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """roi.extract supports --roi-policy body, --meta-out JSON, and HTTP/HTTPS image URLs."""
    import cv2
    import json
    import urllib.request
    from roi.extract import main as extract_main

    # 1. Synthetic CT DICOM with --roi-policy body + --overlay + --meta-out
    ct = _make_synthetic_ct_hu(shape=(256, 256))
    ct_dcm = tmp_path / "ct_in.dcm"
    _write_ct_dicom(ct_dcm, ct["hu"])
    mask_out = tmp_path / "ct_mask.png"
    overlay_out = tmp_path / "ct_overlay.png"
    meta_out = tmp_path / "ct_meta.json"

    rc = extract_main(
        [
            "--in",
            str(ct_dcm),
            "--out",
            str(mask_out),
            "--roi-policy",
            "body",
            "--overlay",
            str(overlay_out),
            "--meta-out",
            str(meta_out),
        ]
    )
    assert rc == 0
    assert mask_out.exists() and overlay_out.exists() and meta_out.exists()
    meta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert meta["modality"] == "ct"
    assert meta["in_hu"] is True
    assert meta["qa_failed"] is False
    assert meta["polygon_bytes_zlib"] > 0

    # 2. Mocked HTTP URL input loading PNG bytes cleanly without live network calls
    img_x, body_gt = _make_synthetic_xray_with_specks()
    ok, enc = cv2.imencode(".png", img_x)
    assert ok
    png_bytes = enc.tobytes()

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.headers = {"Content-Type": "image/png"}

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: _FakeResp(png_bytes))

    url_mask = tmp_path / "url_mask.png"
    rc_url = extract_main(
        [
            "--in",
            "https://example.org/sample_scan.png",
            "--out",
            str(url_mask),
            "--roi-policy",
            "body",
        ]
    )
    assert rc_url == 0
    assert url_mask.exists()
    loaded_mask = cv2.imread(str(url_mask), cv2.IMREAD_GRAYSCALE) > 0
    assert compute_metrics(loaded_mask, body_gt)["dice"] > 0.95
