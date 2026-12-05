"""Integration tests for I/O (PNG/TIFF/DICOM/NIfTI), CXR dataset prep, CLI, and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

from roi import RoiConfig, roi_mask
from roi.datasets import prepare_cxr_dataset
from roi.evaluate import main as evaluate_main
from roi.extract import main as extract_main
from roi.io import load_grayscale, save_gray_png, save_mask


def _make_cxr_pair(shape: tuple[int, int] = (256, 256), seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic frontal CXR image and merged binary lung ground-truth mask."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    yn = yy / float(h)
    xn = xx / float(w)
    torso = ((xn - 0.50) / 0.42) ** 2 + ((yn - 0.56) / 0.44) ** 2 <= 1.0
    torso |= (np.abs(xn - 0.50) < 0.38) & (yn >= 0.40)
    torso |= (np.abs(xn - 0.50) < 0.14) & (yn >= 0.08)
    torso[:, : int(0.06 * w)] = False
    torso[:, int(0.94 * w) :] = False

    right_lung = ((xn - 0.33) / 0.115) ** 2 + ((yn - 0.47) / 0.22) ** 2 <= 1.0
    left_lung = ((xn - 0.67) / 0.115) ** 2 + ((yn - 0.47) / 0.22) ** 2 <= 1.0
    heart = ((xn - 0.54) / 0.08) ** 2 + ((yn - 0.58) / 0.12) ** 2 <= 1.0
    lungs = (right_lung | left_lung) & (~heart) & torso

    img = np.where(torso, 0.72, 0.04)
    img = np.where(lungs, 0.22, img)
    spine = np.abs(xn - 0.50) < 0.04
    img = np.where(spine & torso, 0.85, img)
    rng = np.random.default_rng(seed)
    img = np.clip(img + rng.normal(0.0, 0.02, size=(h, w)), 0.0, 1.0)
    return np.round(img * 255.0).astype(np.uint8), lungs


def _write_minimal_dicom(path: Path, arr_u16: np.ndarray, monochrome1: bool = False) -> None:
    """Create a minimal valid uncompressed 16-bit DICOM file for I/O testing."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr_u16.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    ds.PixelData = arr_u16.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_io_tiff_nifti_and_dicom_roundtrip(tmp_path: Path) -> None:
    """Load 16-bit TIFF, 3D NIfTI slice, and MONOCHROME1 DICOM and run roi_mask."""
    img_u8, _ = _make_cxr_pair(shape=(256, 256))
    img_u16 = (img_u8.astype(np.uint16)) * 257

    tiff_path = tmp_path / "scan.tiff"
    ok, buf = cv2.imencode(".tiff", img_u16)
    assert ok
    tiff_path.write_bytes(buf.tobytes())
    loaded_tiff = load_grayscale(tiff_path)
    assert loaded_tiff.dtype == np.uint16
    assert np.array_equal(loaded_tiff, img_u16)

    # 3D NIfTI volume -> extract middle axial slice
    vol = np.stack([img_u8.astype(np.float32)] * 5, axis=2)
    nii_path = tmp_path / "vol.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nii_path))
    loaded_nii = load_grayscale(nii_path, slice_axis=2, slice_index=2)
    assert loaded_nii.shape == (256, 256)
    mask_nii = roi_mask(loaded_nii, RoiConfig(organ="lungs"))
    assert mask_nii.shape == (256, 256)

    # MONOCHROME1 DICOM gets inverted so lungs remain darker than bright tissue.
    dcm_path = tmp_path / "cxr.dcm"
    inv_u16 = 65535 - img_u16
    _write_minimal_dicom(dcm_path, inv_u16, monochrome1=True)
    loaded_dcm = load_grayscale(dcm_path)
    assert loaded_dcm.shape == (256, 256)
    mask_dcm = roi_mask(loaded_dcm, RoiConfig(organ="lungs"))
    assert np.count_nonzero(mask_dcm) > 1000


def test_prepare_montgomery_and_shenzhen_and_evaluate_cli(tmp_path: Path) -> None:
    """Verify Montgomery left/right merging, 512x512 resizing, 5 timing files, and evaluate CLI."""
    raw_root = tmp_path / "raw_cxr"

    # Build 4 mock Montgomery scans at 768x640 with separate leftMask & rightMask.
    mcu_img_dir = raw_root / "MontgomerySet" / "CXR_png"
    mcu_left_dir = raw_root / "MontgomerySet" / "ManualMask" / "leftMask"
    mcu_right_dir = raw_root / "MontgomerySet" / "ManualMask" / "rightMask"
    for i in range(4):
        img, gt = _make_cxr_pair(shape=(768, 640), seed=100 + i)
        name = f"MCUCXR_{i:04d}_0.png"
        save_gray_png(img, mcu_img_dir / name)
        left_part = np.zeros_like(gt)
        right_part = np.zeros_like(gt)
        left_part[:, :320] = gt[:, :320]
        right_part[:, 320:] = gt[:, 320:]
        save_mask(left_part, mcu_left_dir / name)
        save_mask(right_part, mcu_right_dir / name)

    # Build 3 mock Shenzhen scans at 640x640 with *_mask.png.
    chn_img_dir = raw_root / "Shenzhen" / "CXR_png"
    chn_mask_dir = raw_root / "Shenzhen" / "mask"
    for i in range(3):
        img, gt = _make_cxr_pair(shape=(640, 640), seed=200 + i)
        stem = f"CHNCXR_{i:04d}_0"
        save_gray_png(img, chn_img_dir / f"{stem}.png")
        save_mask(gt, chn_mask_dir / f"{stem}_mask.png")

    prepared_dir = tmp_path / "prepared_512"
    manifest = prepare_cxr_dataset(
        dataset_root=raw_root,
        out_dir=prepared_dir,
        target_hw=(512, 512),
        num_timing_fullsize=5,
    )
    assert manifest.exists()

    resized_imgs = sorted((prepared_dir / "images").glob("*.png"))
    resized_masks = sorted((prepared_dir / "masks").glob("*.png"))
    timing_imgs = sorted((prepared_dir / "timing_fullsize" / "images").glob("*.png"))
    timing_masks = sorted((prepared_dir / "timing_fullsize" / "masks").glob("*.png"))
    assert len(resized_imgs) == 7
    assert len(resized_masks) == 7
    assert len(timing_imgs) == 5
    assert len(timing_masks) == 5

    # Resized images/masks are 512x512; timing images remain >512.
    sample_r_img = load_grayscale(resized_imgs[0])
    sample_r_mask = load_grayscale(resized_masks[0])
    assert sample_r_img.shape == (512, 512)
    assert sample_r_mask.shape == (512, 512)
    # Confirm Montgomery merged both left and right halves into one mask.
    assert np.any(sample_r_mask[:, :256] > 0) and np.any(sample_r_mask[:, 256:] > 0)

    sample_t_img = load_grayscale(timing_imgs[0])
    assert sample_t_img.shape[0] > 512

    # Run evaluation CLI with overlays, CSV, worst failures, and timing dir.
    eval_out = tmp_path / "eval_out"
    rc = evaluate_main(
        [
            "--images-dir",
            str(prepared_dir / "images"),
            "--masks-dir",
            str(prepared_dir / "masks"),
            "--timing-dir",
            str(prepared_dir / "timing_fullsize" / "images"),
            "--out",
            str(eval_out),
            "--organ",
            "lungs",
            "--sigma",
            "3.0",
            "--worst-k",
            "3",
        ]
    )
    assert rc == 0
    assert (eval_out / "metrics.csv").exists()
    assert (eval_out / "summary.csv").exists()
    assert (eval_out / "worst_failures.csv").exists()
    assert (eval_out / "worst_failures.txt").exists()
    assert (eval_out / "timing_fullsize.csv").exists()
    assert len(list((eval_out / "overlays").glob("*.png"))) == 7

    with (eval_out / "metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    for r in rows:
        dice = float(r["dice"])
        recall = float(r["recall"])
        leakage = float(r["leakage"])
        assert dice > 0.85
        assert abs(leakage - (1.0 - recall)) < 1e-9
        assert 0.05 < float(r["roi_area_frac"]) < 0.65
        assert float(r["runtime_ms"]) > 0.0


def test_extract_cli(tmp_path: Path) -> None:
    """Verify python -m roi.extract CLI writes a binary mask PNG with zeroed border_px."""
    img, _ = _make_cxr_pair(shape=(512, 512))
    in_path = tmp_path / "in.png"
    out_path = tmp_path / "mask.png"
    overlay_path = tmp_path / "overlay.png"
    save_gray_png(img, in_path)

    rc = extract_main(
        [
            "--in",
            str(in_path),
            "--out",
            str(out_path),
            "--organ",
            "lungs",
            "--border-px",
            "8",
            "--overlay",
            str(overlay_path),
        ]
    )
    assert rc == 0
    assert out_path.exists()
    assert overlay_path.exists()
    out_mask = load_grayscale(out_path)
    assert out_mask.shape == (512, 512)
    assert set(np.unique(out_mask).tolist()).issubset({0, 255})
    assert not np.any(out_mask[:8, :])
    assert not np.any(out_mask[-8:, :])
    assert not np.any(out_mask[:, :8])
    assert not np.any(out_mask[:, -8:])
