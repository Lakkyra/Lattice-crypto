"""Image and mask I/O helpers supporting PNG/TIFF, DICOM, and NIfTI slices."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _to_grayscale_2d(arr: np.ndarray) -> np.ndarray:
    """Convert a 2D or HxWxC array to 2D grayscale without mutating the input."""
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            return arr[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        return arr.mean(axis=2)
    raise ValueError(f"Expected 2D or HxWxC image array, got shape {arr.shape}")


def _extract_2d_slice(
    vol: np.ndarray,
    slice_axis: int = 2,
    slice_index: int | None = None,
) -> np.ndarray:
    """Extract a 2D slice from a 2D/3D/4D medical volume."""
    if vol.ndim == 2:
        return vol
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Unsupported volume dimensionality {vol.ndim} for shape {vol.shape}")
    if not 0 <= slice_axis < 3:
        raise ValueError(f"slice_axis must be 0, 1, or 2; got {slice_axis}")
    idx = vol.shape[slice_axis] // 2 if slice_index is None else slice_index
    if not 0 <= idx < vol.shape[slice_axis]:
        raise IndexError(
            f"slice_index {idx} out of bounds for axis {slice_axis} with size {vol.shape[slice_axis]}"
        )
    return np.take(vol, idx, axis=slice_axis)


def load_grayscale(
    path: str | Path,
    slice_axis: int = 2,
    slice_index: int | None = None,
) -> np.ndarray:
    """Load an 8/16-bit PNG/TIFF, DICOM, or 2D NIfTI slice as a 2D numpy array."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Input image not found: {src}")

    name_lower = src.name.lower()
    if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
        import nibabel as nib

        nii = nib.as_closest_canonical(nib.load(str(src)))
        data = np.asarray(nii.get_fdata())
        return np.asarray(_extract_2d_slice(data, slice_axis=slice_axis, slice_index=slice_index))

    if name_lower.endswith(".dcm") or name_lower.endswith(".dicom"):
        import pydicom

        ds = pydicom.dcmread(str(src))
        arr = ds.pixel_array.astype(np.float64)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = _to_grayscale_2d(arr.astype(np.float32))
        elif arr.ndim >= 3:
            arr = _extract_2d_slice(arr, slice_axis=0, slice_index=slice_index)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        return np.asarray(arr)

    raw_bytes = np.fromfile(str(src), dtype=np.uint8)
    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Failed to decode image file: {src}")
    return _to_grayscale_2d(decoded)


def normalize_float01(
    img: np.ndarray,
    clip_percentiles: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return a float32 copy of ``img`` normalized into ``[0.0, 1.0]`` without mutating input."""
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}")

    arr = np.array(img, dtype=np.float32, copy=True)
    if not np.all(np.isfinite(arr)):
        finite_mask = np.isfinite(arr)
        fill_val = float(np.min(arr[finite_mask])) if np.any(finite_mask) else 0.0
        arr = np.nan_to_num(arr, nan=fill_val, posinf=fill_val, neginf=fill_val)

    if clip_percentiles is not None:
        lo_p, hi_p = clip_percentiles
        lo, hi = np.percentile(arr, [lo_p, hi_p])
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))

    span = float(hi - lo)
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)

    arr -= np.float32(lo)
    arr /= np.float32(span)
    return np.clip(arr, 0.0, 1.0)


def load_mask(
    path: str | Path,
    slice_axis: int = 2,
    slice_index: int | None = None,
) -> np.ndarray:
    """Load a binary ground-truth mask from PNG/TIFF/NIfTI as a 2D boolean array."""
    arr = load_grayscale(path, slice_axis=slice_axis, slice_index=slice_index)
    return arr > 0


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """Save a 2D boolean mask as an 8-bit 0/255 lossless PNG."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = (np.asarray(mask, dtype=bool).astype(np.uint8)) * 255
    ext = dst.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, mask_u8)
    if not ok:
        raise IOError(f"Failed to encode mask to {dst}")
    dst.write_bytes(buf.tobytes())


def save_gray_png(img: np.ndarray, path: str | Path) -> None:
    """Save a 2D uint8 or uint16 grayscale image losslessly using Unicode-safe I/O."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Failed to encode image to {dst}")
    dst.write_bytes(buf.tobytes())


def resize_image_and_mask(
    img: np.ndarray,
    mask: np.ndarray,
    target_hw: tuple[int, int] = (512, 512),
) -> tuple[np.ndarray, np.ndarray]:
    """Resize image with ``INTER_AREA`` and binary mask with ``INTER_NEAREST``."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target size {target_hw}")

    img_in = np.asarray(img)
    if img_in.shape[:2] == (target_h, target_w):
        img_out = img_in.copy()
    else:
        img_out = cv2.resize(img_in, (target_w, target_h), interpolation=cv2.INTER_AREA)

    mask_u8 = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    if mask_u8.shape[:2] == (target_h, target_w):
        mask_out = mask_u8 > 0
    else:
        mask_resized = cv2.resize(mask_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        mask_out = mask_resized > 0
    return img_out, mask_out
