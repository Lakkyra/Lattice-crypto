"""CLI entrypoint for ``python -m roi.extract``."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
import zlib

import cv2
import numpy as np

from .config import RoiConfig
from .io import load_grayscale, save_mask
from .pipeline import (
    compress_mask_zlib,
    extract_roi_details,
    serialize_polygons,
)
from .policies import extract_body_roi, extract_ct_lungs_roi, prepare_2d_array, resolve_modality


def _save_overlay(img_norm: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    """Render and save a visual PNG overlay of the extracted ROI contour on the grayscale image."""
    gray_u8 = np.clip(img_norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(bgr, contours, -1, (0, 255, 0), thickness=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError(f"Failed to encode overlay image to {out_path}")
    out_path.write_bytes(buf.tobytes())


def _infer_suffix_from_url_or_bytes(url: str, content_type: str, payload: bytes) -> str:
    """Infer file suffix from DICOM magic bytes, URL path, or Content-Type header."""
    if len(payload) > 132 and payload[128:132] == b"DICM":
        return ".dcm"
    parsed_path = urllib.parse.unquote(urllib.parse.urlparse(url).path).lower()
    for sfx in (".nii.gz", ".nii", ".dcm", ".dicom", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
        if parsed_path.endswith(sfx):
            return sfx
    ct = content_type.lower()
    if "dicom" in ct:
        return ".dcm"
    if "tiff" in ct:
        return ".tiff"
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    return ".png"


def _load_image_from_source(
    src: str,
    slice_axis: int,
    slice_index: int | None,
) -> tuple[np.ndarray, str | None]:
    """Load grayscale image from a local file path or HTTP/HTTPS image URL."""
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(
            src,
            headers={"User-Agent": "LatticeCryptoFYP/1.0 (+https://github.com/Lakkyra/Lattice-crypto)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read()
            content_type = resp.headers.get("Content-Type", "")
        sfx = _infer_suffix_from_url_or_bytes(src, content_type, payload)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"input{sfx}"
            tmp_path.write_bytes(payload)
            return _load_local_scan(tmp_path, slice_axis=slice_axis, slice_index=slice_index)
    return _load_local_scan(Path(src), slice_axis=slice_axis, slice_index=slice_index)


def _load_local_scan(
    path: Path,
    slice_axis: int,
    slice_index: int | None,
) -> tuple[np.ndarray, str | None]:
    """Load a local scan and read optional DICOM Modality tag."""
    dicom_mod: str | None = None
    name_l = path.name.lower()
    if name_l.endswith((".dcm", ".dicom")):
        try:
            import pydicom

            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            mod = getattr(ds, "Modality", None)
            if mod:
                dicom_mod = str(mod).strip()
        except Exception:
            dicom_mod = None
    arr = load_grayscale(path, slice_axis=slice_axis, slice_index=slice_index)
    return arr, dicom_mod


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m roi.extract``."""
    parser = argparse.ArgumentParser(
        description="Extract binary ROI mask (organ-specific or whole-body) from a local scan or URL.",
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Input grayscale image path or http(s):// image URL (PNG/TIFF/JPG/DICOM/NIfTI).",
    )
    parser.add_argument("--out", dest="out_path", required=True, help="Output binary mask PNG path.")
    parser.add_argument(
        "--roi-policy",
        choices=["organ", "body"],
        default="organ",
        help="ROI policy: 'body' (organ-agnostic whole-body, zero interior leak) or 'organ'. Default: organ.",
    )
    parser.add_argument(
        "--modality",
        choices=["auto", "xray", "ct"],
        default="auto",
        help="Imaging modality ('auto' detects HU CT vs normalized X-ray/MRI). Default: auto.",
    )
    parser.add_argument(
        "--organ",
        default="lungs",
        help="Target organ when --roi-policy organ (e.g. lungs, brain, brain_ct). Default: lungs.",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help="Optional explicit organ strategy override (two_largest_dark_regions, inner_of_bone_ring, largest_outer).",
    )
    parser.add_argument("--sigma", type=float, default=2.5, help="LoG sigma (default: 2.5).")
    parser.add_argument(
        "--denoise-sigma",
        type=float,
        default=1.0,
        help="Pre-smoothing Gaussian sigma (default: 1.0).",
    )
    parser.add_argument(
        "--border-px",
        type=int,
        default=8,
        help="Outer border frame width for steganography / border checks (default: 8).",
    )
    parser.add_argument(
        "--margin-px",
        type=int,
        default=2,
        help="Recall-biased safety dilation margin in pixels (default: 2).",
    )
    parser.add_argument(
        "--hull",
        choices=["none", "per_component", "global"],
        default="per_component",
        help="Convex hull mode for X-ray organ extraction (default: per_component).",
    )
    parser.add_argument(
        "--hull-policy",
        choices=["auto", "always", "never"],
        default=None,
        help="Hull policy override for body / CT organ ('auto' at solidity >= 0.80 by default).",
    )
    parser.add_argument(
        "--border-policy",
        choices=["clear", "none"],
        default=None,
        help="Border policy override ('none' default for body, 'clear' default for organ).",
    )
    parser.add_argument(
        "--remove-couch",
        action="store_true",
        help="Strip elongated CT scanner couch below torso under body policy.",
    )
    parser.add_argument(
        "--contour-backend",
        choices=["cv2", "skimage"],
        default="cv2",
        help="Boundary tracking backend for classical organ path (default: cv2).",
    )
    parser.add_argument("--slice-index", type=int, default=None, help="2D slice index for 3D volumes.")
    parser.add_argument("--overlay", default=None, help="Optional path to save contour overlay PNG.")
    parser.add_argument("--meta-out", default=None, help="Optional JSON path for ROI metrics and payload sizes.")

    args = parser.parse_args(argv)
    cfg = RoiConfig(
        organ=args.organ,
        strategy=args.strategy,
        log_sigma=args.sigma,
        denoise_sigma=args.denoise_sigma,
        border_px=args.border_px,
        margin_px=args.margin_px,
        hull=args.hull,
        contour_backend=args.contour_backend,
        slice_index=args.slice_index,
        roi_policy=args.roi_policy,
        modality=args.modality,
        border_policy=args.border_policy,
        hull_policy=args.hull_policy,
        remove_couch=args.remove_couch,
    )
    img, dicom_mod = _load_image_from_source(
        args.in_path,
        slice_axis=cfg.slice_axis,
        slice_index=cfg.slice_index,
    )
    if dicom_mod and cfg.modality == "auto" and dicom_mod.upper() == "CT":
        cfg = replace(cfg, modality="ct")

    res = extract_roi_details(img, cfg)
    save_mask(res.mask, args.out_path)
    if args.overlay:
        _save_overlay(res.img_norm, res.mask, Path(args.overlay))

    arr2d = prepare_2d_array(img, cfg)
    modality, in_hu = resolve_modality(arr2d, cfg, dicom_modality=dicom_mod)
    extra_qa: dict[str, object] = {}
    if cfg.roi_policy == "body":
        p_out = extract_body_roi(arr2d, cfg, dicom_modality=dicom_mod)
        extra_qa = {
            "solidity": p_out.solidity,
            "hull_inflation": p_out.hull_inflation,
            "body_touches_border": p_out.touches_border,
            "border_pixel_frac": p_out.border_pixel_frac,
            "qa_failed": p_out.qa_failed,
            "qa_reason": p_out.qa_reason,
        }
    elif modality == "ct" and in_hu and cfg.organ == "lungs" and cfg.strategy is None:
        p_out = extract_ct_lungs_roi(arr2d, cfg, dicom_modality=dicom_mod)
        extra_qa = {
            "solidity": p_out.solidity,
            "hull_inflation": p_out.hull_inflation,
            "touches_border": p_out.touches_border,
            "border_pixel_frac": p_out.border_pixel_frac,
            "qa_failed": p_out.qa_failed,
            "qa_reason": p_out.qa_reason,
        }

    area_frac = float(np.mean(res.mask))
    vert_counts = [int(p.shape[0]) for p in res.hull_polygons]
    poly_raw = serialize_polygons(res.hull_polygons)
    poly_zlib = zlib.compress(poly_raw, level=9)
    bmp_zlib = compress_mask_zlib(res.mask)

    meta = {
        "input": args.in_path,
        "mask_path": str(args.out_path),
        "overlay_path": str(args.overlay) if args.overlay else None,
        "shape": list(res.mask.shape),
        "roi_policy": cfg.roi_policy,
        "modality": modality,
        "in_hu": in_hu,
        "strategy": res.strategy_used,
        "roi_fraction": area_frac,
        "roi_pixels": int(np.count_nonzero(res.mask)),
        "total_pixels": int(res.mask.size),
        "hull_polygon_count": len(res.hull_polygons),
        "hull_vertex_counts": vert_counts,
        "polygon_bytes_raw": len(poly_raw),
        "polygon_bytes_zlib": len(poly_zlib),
        "bitmap_bytes_zlib": len(bmp_zlib),
        **extra_qa,
    }
    if args.meta_out:
        meta_path = Path(args.meta_out)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Saved ROI mask to {args.out_path} "
        f"(policy={cfg.roi_policy}, modality={modality}, shape={res.mask.shape}, "
        f"strategy={res.strategy_used}, hull={cfg.hull}, hull_verts={vert_counts}, "
        f"poly_zlib_bytes={len(poly_zlib)}, bmp_zlib_bytes={len(bmp_zlib)}, roi_frac={area_frac:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
