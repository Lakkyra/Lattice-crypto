"""CLI entrypoint for ``python -m roi.extract``."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import RoiConfig
from .io import load_grayscale, save_mask
from .pipeline import extract_roi_details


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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m roi.extract``."""
    parser = argparse.ArgumentParser(
        description="Extract binary whole-organ ROI mask using classical LoG + contour tracking.",
    )
    parser.add_argument("--in", dest="in_path", required=True, help="Input grayscale image path.")
    parser.add_argument("--out", dest="out_path", required=True, help="Output binary mask PNG path.")
    parser.add_argument(
        "--organ",
        default="lungs",
        help="Target organ/modality (e.g. lungs, brain, brain_ct). Default: lungs.",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help="Optional explicit strategy override (two_largest_dark_regions, inner_of_bone_ring, largest_outer).",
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
        help="Outer border frame forced False for steganography (default: 8).",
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
        help="Convex hull mode after clean-up and before safety dilation (default: per_component).",
    )
    parser.add_argument(
        "--contour-backend",
        choices=["cv2", "skimage"],
        default="cv2",
        help="Boundary tracking backend (default: cv2).",
    )
    parser.add_argument("--slice-index", type=int, default=None, help="2D slice index for 3D volumes.")
    parser.add_argument("--overlay", default=None, help="Optional path to save contour overlay PNG.")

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
    )
    img = load_grayscale(args.in_path, slice_axis=cfg.slice_axis, slice_index=cfg.slice_index)
    res = extract_roi_details(img, cfg)
    save_mask(res.mask, args.out_path)
    if args.overlay:
        _save_overlay(res.img_norm, res.mask, Path(args.overlay))

    area_frac = float(np.mean(res.mask))
    vert_counts = [int(p.shape[0]) for p in res.hull_polygons]
    print(
        f"Saved ROI mask to {args.out_path} "
        f"(shape={res.mask.shape}, strategy={res.strategy_used}, hull={cfg.hull}, "
        f"hull_verts={vert_counts}, roi_frac={area_frac:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
