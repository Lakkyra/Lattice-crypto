"""Optional pretrained reference wrappers (Pipeline B) for benchmarking Pipeline A.

All Pipeline B dependencies are optional and imported lazily. No model training is performed.
3D volumetric tools (HD-BET, TotalSegmentator, lungmask) accept NIfTI volumes only.
"""

from __future__ import annotations

import functools
import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import nibabel as nib
import numpy as np

from .config import RoiConfig
from .io import _extract_2d_slice, normalize_float01


def _require_module(module_name: str, install_hint: str) -> object:
    """Import an optional dependency or raise a clear installation error."""
    if importlib.util.find_spec(module_name) is None:
        raise ImportError(
            f"Optional Pipeline B dependency {module_name!r} is not installed. "
            f"Install with: {install_hint}"
        )
    return __import__(module_name)


def _enforce_reference_postconditions(
    mask: np.ndarray,
    expected_hw: tuple[int, int],
    border_px: int,
) -> np.ndarray:
    """Ensure reference masks match Pipeline A boolean and border-frame contracts."""
    h, w = expected_hw
    out = np.asarray(mask, dtype=bool).copy()
    if out.shape != (h, w):
        raise ValueError(f"Reference mask shape {out.shape} does not match expected {(h, w)}")
    if border_px > 0:
        bh = min(border_px, h)
        bw = min(border_px, w)
        out[:bh, :] = False
        out[h - bh :, :] = False
        out[:, :bw] = False
        out[:, w - bw :] = False
    assert out.dtype == np.bool_
    return out


def _validate_nifti_path(nifti_path: str | Path) -> Path:
    """Validate that ``nifti_path`` exists and is a NIfTI (.nii / .nii.gz) volume."""
    p = Path(nifti_path)
    if not p.exists():
        raise FileNotFoundError(f"NIfTI file not found: {p}")
    name = p.name.lower()
    if not (name.endswith(".nii") or name.endswith(".nii.gz")):
        raise ValueError(
            f"3D volumetric reference backends require NIfTI (.nii / .nii.gz) inputs, got: {p.name}"
        )
    return p


def list_available_reference_backends() -> dict[str, bool]:
    """Report which optional Pipeline B backends appear available in the current environment."""
    return {
        "torchxrayvision": (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("torchxrayvision") is not None
        ),
        "lungmask": importlib.util.find_spec("lungmask") is not None,
        "hd-bet": (
            importlib.util.find_spec("HD_BET") is not None
            or shutil.which("hd-bet") is not None
        ),
        "totalsegmentator": (
            importlib.util.find_spec("totalsegmentator") is not None
            or shutil.which("TotalSegmentator") is not None
        ),
    }


@functools.lru_cache(maxsize=1)
def _load_xrv_pspnet() -> tuple[object, object]:
    """Lazily import torch/torchxrayvision and cache the pretrained PSPNet model."""
    torch = _require_module("torch", "pip install torch torchxrayvision")
    xrv = _require_module("torchxrayvision", "pip install torch torchxrayvision")
    model = xrv.baseline_models.chestx_det.PSPNet()
    model.eval()
    return torch, model


def predict_torchxrayvision_lungs(img: np.ndarray, cfg: RoiConfig | None = None) -> np.ndarray:
    """Run pretrained TorchXRayVision ChestX-Det PSPNet to benchmark 2D CXR lung extraction."""
    if cfg is None:
        cfg = RoiConfig(organ="lungs")
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale CXR image, got shape {img.shape}")

    torch, model = _load_xrv_pspnet()

    h, w = img.shape
    img_norm = normalize_float01(img)
    # TorchXRayVision PSPNet expects [-1024, 1024] intensities at 512x512.
    resized = cv2.resize(img_norm, (512, 512), interpolation=cv2.INTER_AREA)
    scaled = (resized * 2048.0 - 1024.0).astype(np.float32)
    tensor = torch.from_numpy(scaled)[None, None, :, :]

    with torch.no_grad():
        pred = model(tensor)
    probs = torch.sigmoid(pred[0]).cpu().numpy()

    targets = getattr(model, "targets", [])
    lung_indices = [
        idx
        for idx, name in enumerate(targets)
        if str(name).lower() in {"left lung", "right lung"}
    ]
    if not lung_indices:
        raise RuntimeError(f"Could not find lung channels in TorchXRayVision targets: {targets}")

    merged_512 = np.any(probs[lung_indices] > 0.5, axis=0)
    if (h, w) == (512, 512):
        mask = merged_512
    else:
        mask = (
            cv2.resize(
                merged_512.astype(np.uint8) * 255,
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    return _enforce_reference_postconditions(mask, (h, w), cfg.border_px)


def predict_lungmask_nifti(
    nifti_path: str | Path,
    slice_axis: int = 2,
    slice_index: int | None = None,
    border_px: int = 8,
    model_name: str = "R231",
) -> np.ndarray:
    """Thin wrapper around ``lungmask`` for 3D chest CT NIfTI volumes (returns 2D slice mask)."""
    src = _validate_nifti_path(nifti_path)
    _require_module("lungmask", "pip install lungmask SimpleITK")
    sitk = _require_module("SimpleITK", "pip install SimpleITK")
    from lungmask import LMInferer

    vol_sitk = sitk.ReadImage(str(src))
    inferer = LMInferer(modelname=model_name)
    seg_3d = np.asarray(inferer.apply(vol_sitk)) > 0
    # SimpleITK yields (Z, Y, X); align with canonical nibabel axis when extracting 2D slice.
    seg_xyz = np.transpose(seg_3d, (2, 1, 0))
    slice_2d = _extract_2d_slice(seg_xyz, slice_axis=slice_axis, slice_index=slice_index)
    return _enforce_reference_postconditions(slice_2d > 0, slice_2d.shape, border_px)


def predict_hdbet_nifti(
    nifti_path: str | Path,
    slice_axis: int = 2,
    slice_index: int | None = None,
    border_px: int = 8,
    device: str = "cpu",
) -> np.ndarray:
    """Thin wrapper around ``HD-BET`` for 3D brain MRI NIfTI skull stripping."""
    src = _validate_nifti_path(nifti_path)
    cli_bin = shutil.which("hd-bet")
    if cli_bin is None and importlib.util.find_spec("HD_BET") is None:
        raise ImportError(
            "Optional Pipeline B dependency 'HD-BET' is not installed. "
            "Install from https://github.com/MIC-DKFZ/HD-BET."
        )

    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "hdbet_out.nii.gz"
        cmd = [
            cli_bin or "hd-bet",
            "-i",
            str(src),
            "-o",
            str(out_file),
            "-device",
            device,
            "--save_bet_mask",
        ]
        subprocess.run(cmd, check=True)
        candidates = [
            Path(tmp) / "hdbet_out_mask.nii.gz",
            Path(tmp) / "hdbet_out_bet.nii.gz",
            out_file,
        ]
        mask_path = next((c for c in candidates if c.exists()), out_file)
        nii = nib.as_closest_canonical(nib.load(str(mask_path)))
        slice_2d = _extract_2d_slice(
            np.asarray(nii.get_fdata()) > 0,
            slice_axis=slice_axis,
            slice_index=slice_index,
        )
    return _enforce_reference_postconditions(slice_2d, slice_2d.shape, border_px)


def predict_totalsegmentator_nifti(
    nifti_path: str | Path,
    task: str = "total",
    roi_subset: list[str] | None = None,
    slice_axis: int = 2,
    slice_index: int | None = None,
    border_px: int = 8,
    fast: bool = True,
) -> np.ndarray:
    """Thin wrapper around ``TotalSegmentator`` for 3D CT/MRI NIfTI multi-organ masks."""
    src = _validate_nifti_path(nifti_path)
    _require_module("totalsegmentator", "pip install TotalSegmentator")
    from totalsegmentator.python_api import totalsegmentator

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "ts_seg.nii.gz"
        totalsegmentator(
            input=str(src),
            output=str(out_path),
            task=task,
            roi_subset=roi_subset,
            fast=fast,
            quiet=True,
        )
        nii = nib.as_closest_canonical(nib.load(str(out_path)))
        slice_2d = _extract_2d_slice(
            np.asarray(nii.get_fdata()) > 0,
            slice_axis=slice_axis,
            slice_index=slice_index,
        )
    return _enforce_reference_postconditions(slice_2d, slice_2d.shape, border_px)


def predict_nifti_slice(
    nifti_path: str | Path,
    backend: str,
    cfg: RoiConfig | None = None,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Dispatch a 3D NIfTI reference backend (hd-bet, totalsegmentator, lungmask) and slice to 2D."""
    if cfg is None:
        cfg = RoiConfig()
    key = backend.strip().lower()
    if key == "hd-bet":
        mask = predict_hdbet_nifti(
            nifti_path,
            slice_axis=cfg.slice_axis,
            slice_index=cfg.slice_index,
            border_px=0,
        )
    elif key == "totalsegmentator":
        roi_subset = ["brain"] if "brain" in cfg.organ.lower() else None
        mask = predict_totalsegmentator_nifti(
            nifti_path,
            roi_subset=roi_subset,
            slice_axis=cfg.slice_axis,
            slice_index=cfg.slice_index,
            border_px=0,
        )
    elif key == "lungmask":
        mask = predict_lungmask_nifti(
            nifti_path,
            slice_axis=cfg.slice_axis,
            slice_index=cfg.slice_index,
            border_px=0,
        )
    else:
        raise ValueError(f"Unsupported 3D NIfTI reference backend: {backend!r}")

    if target_hw is not None and mask.shape != target_hw:
        th, tw = int(target_hw[0]), int(target_hw[1])
        mask = (
            cv2.resize(
                mask.astype(np.uint8) * 255,
                (tw, th),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    return _enforce_reference_postconditions(mask, mask.shape, cfg.border_px)


def get_reference_predictor(backend: str) -> Callable[[np.ndarray, RoiConfig], np.ndarray]:
    """Return a 2D ``(img, cfg) -> mask`` predictor for ``roi.evaluate`` benchmarking."""
    key = backend.strip().lower()
    if key == "torchxrayvision":
        return predict_torchxrayvision_lungs
    if key in {"hd-bet", "totalsegmentator", "lungmask"}:
        raise ValueError(
            f"Backend {backend!r} requires 3D NIfTI volumes; call the NIfTI wrappers in "
            "roi.reference (predict_hdbet_nifti / predict_totalsegmentator_nifti / "
            "predict_lungmask_nifti) directly."
        )
    raise ValueError(f"Unknown reference backend: {backend!r}")
