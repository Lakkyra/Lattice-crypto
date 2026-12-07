"""Whole-organ ROI evaluation metrics, overlay visualization, and benchmark CLI."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import RoiConfig
from .datasets import discover_cxr_cases, load_case_pair
from .io import load_grayscale, load_mask, normalize_float01, resize_image_and_mask
from .pipeline import (
    compress_mask_zlib,
    extract_mask_polygons,
    extract_roi_details,
    roi_mask,
    serialize_polygons,
)


def _write_text_retry(path: Path, text: str, retries: int = 8, delay_s: float = 0.2) -> None:
    """Write UTF-8 text with brief retries to tolerate transient Windows/OneDrive file locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            path.write_text(text, encoding="utf-8")
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_s)


def _write_csv_dicts(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Serialize dict rows as CSV and write safely via ``_write_text_retry``."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _write_text_retry(path, buf.getvalue())


@dataclass(frozen=True)
class CaseMetrics:
    """Per-sample segmentation, runtime, and compressed mask size metrics."""

    case_id: str
    height: int
    width: int
    hull_mode: str
    hull_clipped: int
    dice: float
    iou: float
    precision: float
    recall: float
    leakage: float
    roi_area_frac: float
    gt_area_frac: float
    zlib_bitmap_bytes: int
    polygon_raw_bytes: int
    polygon_zlib_bytes: int
    runtime_ms: float
    image_path: str
    mask_path: str


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute Dice, IoU, precision, recall, leakage (1 - recall), and area fractions."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch between prediction {p.shape} and ground truth {g.shape}")

    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & (~g)))
    fn = int(np.count_nonzero((~p) & g))
    pred_area = tp + fp
    gt_area = tp + fn
    total_px = max(1, int(p.size))

    dice = 1.0 if (pred_area + gt_area) == 0 else (2.0 * tp) / float(pred_area + gt_area)
    union = tp + fp + fn
    iou = 1.0 if union == 0 else float(tp) / float(union)
    precision = (1.0 if gt_area == 0 else 0.0) if pred_area == 0 else float(tp) / float(pred_area)
    recall = 1.0 if gt_area == 0 else float(tp) / float(gt_area)
    leakage = 1.0 - recall

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "leakage": leakage,
        "roi_area_frac": float(pred_area) / float(total_px),
        "gt_area_frac": float(gt_area) / float(total_px),
    }


def render_evaluation_overlay(
    img: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray | None,
    out_path: Path,
    title_text: str,
    max_preview_dim: int = 1024,
) -> None:
    """Save a visual overlay PNG with predicted contour (green), GT contour (cyan), and leakage tint."""
    img_norm = normalize_float01(img)
    gray_u8 = np.clip(img_norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    p = np.asarray(pred, dtype=bool)
    if gt is not None:
        g = np.asarray(gt, dtype=bool)
        missed = g & (~p)
        if np.any(missed):
            overlay = bgr.copy()
            overlay[missed] = (40, 40, 220)  # Highlight leaked GT tissue in red.
            bgr = cv2.addWeighted(overlay, 0.35, bgr, 0.65, 0.0)

        gt_cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(bgr, gt_cnts, -1, (255, 220, 0), thickness=2)

    pred_cnts, _ = cv2.findContours(p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(bgr, pred_cnts, -1, (0, 255, 0), thickness=2)

    h, w = bgr.shape[:2]
    if max(h, w) > max_preview_dim:
        scale = max_preview_dim / float(max(h, w))
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    banner_h = 28
    canvas = np.zeros((bgr.shape[0] + banner_h, bgr.shape[1], 3), dtype=np.uint8)
    canvas[banner_h:, :] = bgr
    font_scale = 0.42 if bgr.shape[1] <= 560 else 0.5
    cv2.putText(
        canvas,
        title_text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise IOError(f"Failed to encode overlay PNG to {out_path}")
    out_path.write_bytes(buf.tobytes())


def _write_hull_comparison_overlays(
    out_root: Path,
    case_ids: list[str],
    modes: list[str],
) -> Path:
    """Stitch per-mode overlays side-by-side into ``comparison_overlays/<case_id>.png``."""
    comp_dir = out_root / "comparison_overlays"
    comp_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = " | ".join(modes)

    for case_id in case_ids:
        panels: list[np.ndarray] = []
        for mode in modes:
            panel_path = out_root / f"hull_{mode}" / "overlays" / f"{case_id}.png"
            data = np.frombuffer(panel_path.read_bytes(), dtype=np.uint8)
            panel = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if panel is None:
                raise IOError(f"Failed to decode overlay PNG {panel_path}")
            panels.append(panel)

        h0, w0 = panels[0].shape[:2]
        sep = np.full((h0, 4, 3), 80, dtype=np.uint8)
        stitched_parts: list[np.ndarray] = []
        for idx, panel in enumerate(panels):
            if panel.shape[:2] != (h0, w0):
                panel = cv2.resize(panel, (w0, h0), interpolation=cv2.INTER_AREA)
            if idx > 0:
                stitched_parts.append(sep)
            stitched_parts.append(panel)
        body = cv2.hconcat(stitched_parts)

        header_h = 28
        canvas = np.zeros((body.shape[0] + header_h, body.shape[1], 3), dtype=np.uint8)
        canvas[header_h:, :] = body
        legend = f"{case_id} | Panels: {mode_tag} | Green: Pred ROI | Cyan: GT | Red: Missed/Leaked"
        cv2.putText(
            canvas,
            legend,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".png", canvas)
        if not ok:
            raise IOError(f"Failed to encode comparison overlay for {case_id}")
        (comp_dir / f"{case_id}.png").write_bytes(buf.tobytes())

    return comp_dir


def _resolve_eval_items(
    dataset_dir: Path | None,
    images_dir: Path | None,
    masks_dir: Path | None,
    brats_nonzero: bool = False,
) -> list[tuple[str, Path, tuple[Path, ...]]]:
    """Resolve image and ground-truth mask pairs for evaluation."""
    if dataset_dir is not None:
        cases = discover_cxr_cases(dataset_dir)
        if cases:
            return [(c.case_id, c.image_path, c.mask_paths) for c in cases]
        if brats_nonzero:
            nii_files = sorted(
                p
                for p in dataset_dir.rglob("*")
                if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
            )
            return [(p.stem, p, (p,)) for p in nii_files]
        raise ValueError(f"No matching image/mask pairs found in {dataset_dir}")

    if images_dir is None or masks_dir is None:
        raise ValueError("Provide either --dataset or both --images-dir and --masks-dir")

    img_files = sorted(p for p in images_dir.iterdir() if p.is_file())
    mask_lookup = {p.stem: p for p in masks_dir.iterdir() if p.is_file()}
    items: list[tuple[str, Path, tuple[Path, ...]]] = []
    for img_path in img_files:
        stem = img_path.stem
        m = (
            mask_lookup.get(stem)
            or mask_lookup.get(f"{stem}_mask")
            or mask_lookup.get(f"{stem}-mask")
        )
        if m is not None:
            items.append((stem, img_path, (m,)))
    if not items:
        raise ValueError(f"No matched pairs between {images_dir} and {masks_dir}")
    return items


def evaluate_pairs(
    pairs: list[tuple[str, np.ndarray, np.ndarray, str, str]],
    out_dir: str | Path,
    cfg: RoiConfig | None = None,
    predictor: Callable[[np.ndarray, RoiConfig], np.ndarray] | None = None,
    file_predictor: Callable[[Path, tuple[int, int], RoiConfig], np.ndarray] | None = None,
    worst_k: int = 10,
    save_overlays: bool = True,
) -> dict[str, object]:
    """Evaluate a predictor against ground-truth masks and write CSV, overlays, and worst failures."""
    if cfg is None:
        cfg = RoiConfig()
    if predictor is None and file_predictor is None:
        predictor = roi_mask

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_root / "overlays"

    rows: list[CaseMetrics] = []
    use_details = file_predictor is None and predictor is roi_mask
    for case_id, img, gt_mask, img_src, mask_src in pairs:
        hull_clipped = False
        hull_polys: tuple[np.ndarray, ...] = ()
        t0 = time.perf_counter()
        if file_predictor is not None:
            pred_mask = file_predictor(Path(img_src), img.shape[:2], cfg)
        elif use_details:
            res = extract_roi_details(img, cfg)
            pred_mask = res.mask
            hull_clipped = res.hull_clipped
            hull_polys = res.hull_polygons
        else:
            assert predictor is not None
            pred_mask = predictor(img, cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        polys_for_size = (
            list(hull_polys) if (use_details and cfg.hull != "none") else extract_mask_polygons(pred_mask)
        )
        zlib_bmp_len = len(compress_mask_zlib(pred_mask))
        raw_poly_bytes = serialize_polygons(polys_for_size)
        zlib_poly_len = len(zlib.compress(raw_poly_bytes, level=9))

        m = compute_metrics(pred_mask, gt_mask)
        rows.append(
            CaseMetrics(
                case_id=case_id,
                height=img.shape[0],
                width=img.shape[1],
                hull_mode=cfg.hull,
                hull_clipped=int(hull_clipped),
                dice=m["dice"],
                iou=m["iou"],
                precision=m["precision"],
                recall=m["recall"],
                leakage=m["leakage"],
                roi_area_frac=m["roi_area_frac"],
                gt_area_frac=m["gt_area_frac"],
                zlib_bitmap_bytes=zlib_bmp_len,
                polygon_raw_bytes=len(raw_poly_bytes),
                polygon_zlib_bytes=zlib_poly_len,
                runtime_ms=elapsed_ms,
                image_path=img_src,
                mask_path=mask_src,
            )
        )

        if save_overlays:
            title = (
                f"{case_id} [{cfg.hull}] | Dice={m['dice']:.3f} | Leak={m['leakage']:.3f} | "
                f"ROI={m['roi_area_frac']:.2f}"
            )
            render_evaluation_overlay(
                img=img,
                pred=pred_mask,
                gt=gt_mask,
                out_path=overlays_dir / f"{case_id}.png",
                title_text=title,
            )

    if not rows:
        raise ValueError("Cannot evaluate empty pair list")

    metrics_csv = out_root / "metrics.csv"
    fieldnames = [
        "case_id",
        "height",
        "width",
        "hull_mode",
        "hull_clipped",
        "dice",
        "iou",
        "precision",
        "recall",
        "leakage",
        "roi_area_frac",
        "gt_area_frac",
        "zlib_bitmap_bytes",
        "polygon_raw_bytes",
        "polygon_zlib_bytes",
        "runtime_ms",
        "image_path",
        "mask_path",
    ]
    _write_csv_dicts(metrics_csv, fieldnames, [r.__dict__ for r in rows])

    worst = sorted(rows, key=lambda r: (-r.leakage, r.dice, r.case_id))[: max(1, worst_k)]
    worst_csv = out_root / "worst_failures.csv"
    _write_csv_dicts(worst_csv, fieldnames, [r.__dict__ for r in worst])

    worst_txt = out_root / "worst_failures.txt"
    worst_lines = [
        f"{r.case_id}: leakage={r.leakage:.4f}, dice={r.dice:.4f}, iou={r.iou:.4f}, "
        f"recall={r.recall:.4f}, roi_frac={r.roi_area_frac:.4f}, "
        f"bmp_B={r.zlib_bitmap_bytes}, poly_B={r.polygon_raw_bytes}({r.polygon_zlib_bytes}z), "
        f"time={r.runtime_ms:.1f}ms"
        for r in worst
    ]
    _write_text_retry(worst_txt, "\n".join(worst_lines) + "\n")

    summary = {
        "num_cases": len(rows),
        "hull_mode": cfg.hull,
        "hull_clipped_count": int(sum(r.hull_clipped for r in rows)),
        "mean_dice": float(np.mean([r.dice for r in rows])),
        "median_dice": float(np.median([r.dice for r in rows])),
        "mean_iou": float(np.mean([r.iou for r in rows])),
        "mean_precision": float(np.mean([r.precision for r in rows])),
        "mean_recall": float(np.mean([r.recall for r in rows])),
        "mean_leakage": float(np.mean([r.leakage for r in rows])),
        "p95_leakage": float(np.percentile([r.leakage for r in rows], 95)),
        "max_leakage": float(np.max([r.leakage for r in rows])),
        "mean_roi_area_frac": float(np.mean([r.roi_area_frac for r in rows])),
        "mean_zlib_bitmap_bytes": float(np.mean([r.zlib_bitmap_bytes for r in rows])),
        "mean_polygon_raw_bytes": float(np.mean([r.polygon_raw_bytes for r in rows])),
        "mean_polygon_zlib_bytes": float(np.mean([r.polygon_zlib_bytes for r in rows])),
        "mean_runtime_ms": float(np.mean([r.runtime_ms for r in rows])),
        "median_runtime_ms": float(np.median([r.runtime_ms for r in rows])),
        "metrics_csv": str(metrics_csv),
        "worst_failures_csv": str(worst_csv),
        "worst_failures": worst,
    }

    summary_csv = out_root / "summary.csv"
    s_buf = io.StringIO()
    s_writer = csv.writer(s_buf, lineterminator="\n")
    s_writer.writerow(["metric", "value"])
    for k, v in summary.items():
        if k != "worst_failures":
            s_writer.writerow([k, v])
    _write_text_retry(summary_csv, s_buf.getvalue())

    return summary


def run_timing_benchmark(
    timing_dir: str | Path,
    out_dir: str | Path,
    cfg: RoiConfig,
) -> list[dict[str, object]]:
    """Measure full-resolution extraction runtime across images in ``timing_dir``."""
    src_dir = Path(timing_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Timing directory not found: {src_dir}")

    image_paths = sorted(p for p in src_dir.iterdir() if p.is_file())
    if not image_paths:
        raise ValueError(f"No images found in timing directory: {src_dir}")

    results: list[dict[str, object]] = []
    for p in image_paths:
        img = load_grayscale(p, slice_axis=cfg.slice_axis, slice_index=cfg.slice_index)
        t0 = time.perf_counter()
        mask = roi_mask(img, cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results.append(
            {
                "case_id": p.stem,
                "height": img.shape[0],
                "width": img.shape[1],
                "runtime_ms": elapsed_ms,
                "roi_area_frac": float(np.mean(mask)),
            }
        )

    out_path = Path(out_dir) / "timing_fullsize.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "height", "width", "runtime_ms", "roi_area_frac"],
        )
        writer.writeheader()
        writer.writerows(results)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m roi.evaluate``."""
    parser = argparse.ArgumentParser(
        description="Evaluate ROI extraction against ground-truth whole-organ masks.",
    )
    parser.add_argument("--dataset", default=None, help="Root directory (Montgomery/Shenzhen/Mendeley).")
    parser.add_argument("--images-dir", default=None, help="Directory of input images.")
    parser.add_argument("--masks-dir", default=None, help="Directory of ground-truth masks.")
    parser.add_argument("--out", default="eval_results", help="Output directory for CSV & overlays.")
    parser.add_argument("--organ", default="lungs", help="Target organ (default: lungs).")
    parser.add_argument("--strategy", default=None, help="Explicit strategy override.")
    parser.add_argument("--sigma", type=float, default=2.5, help="LoG sigma (default: 2.5).")
    parser.add_argument("--denoise-sigma", type=float, default=1.0, help="Gaussian denoise sigma.")
    parser.add_argument("--border-px", type=int, default=8, help="Steganography border pixels (default: 8).")
    parser.add_argument("--margin-px", type=int, default=2, help="Safety dilation margin (default: 2).")
    parser.add_argument(
        "--hull",
        choices=["none", "per_component", "global"],
        default="per_component",
        help="Convex hull mode (default: per_component).",
    )
    parser.add_argument(
        "--compare-hulls",
        action="store_true",
        help="Run evaluation across hull=none, per_component, and global and write hull_comparison.csv.",
    )
    parser.add_argument("--resize", type=int, default=None, help="Optional square resize (e.g. 512).")
    parser.add_argument("--slice-index", type=int, default=None, help="2D slice index for NIfTI volumes.")
    parser.add_argument("--timing-dir", default=None, help="Optional directory of full-size timing images.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit.")
    parser.add_argument("--worst-k", type=int, default=10, help="Number of worst failures to list.")
    parser.add_argument("--no-overlays", action="store_true", help="Skip saving overlay PNGs.")
    parser.add_argument(
        "--brats-nonzero",
        action="store_true",
        help="Treat nonzero voxels in NIfTI volumes as brain mask (for skull-stripped BraTS).",
    )
    parser.add_argument(
        "--backend",
        choices=["classical", "torchxrayvision", "hd-bet", "totalsegmentator", "lungmask"],
        default="classical",
        help="Segmentation backend to evaluate (default: classical Pipeline A).",
    )

    args = parser.parse_args(argv)
    cfg = RoiConfig(
        organ=args.organ,
        strategy=args.strategy,
        log_sigma=args.sigma,
        denoise_sigma=args.denoise_sigma,
        border_px=args.border_px,
        margin_px=args.margin_px,
        hull=args.hull,
        slice_index=args.slice_index,
    )

    items = _resolve_eval_items(
        dataset_dir=Path(args.dataset) if args.dataset else None,
        images_dir=Path(args.images_dir) if args.images_dir else None,
        masks_dir=Path(args.masks_dir) if args.masks_dir else None,
        brats_nonzero=args.brats_nonzero,
    )
    if args.max_samples is not None:
        items = items[: args.max_samples]

    loaded_pairs: list[tuple[str, np.ndarray, np.ndarray, str, str]] = []
    for case_id, img_path, mask_paths in items:
        if len(mask_paths) == 2:
            from .datasets import CxrCase

            img, gt_mask = load_case_pair(
                CxrCase(
                    case_id=case_id,
                    image_path=img_path,
                    mask_paths=mask_paths,
                    source_kind="montgomery_split",
                )
            )
        else:
            img = load_grayscale(img_path, slice_axis=cfg.slice_axis, slice_index=cfg.slice_index)
            if args.brats_nonzero and mask_paths[0] == img_path:
                gt_mask = img > 0
            else:
                gt_mask = load_mask(
                    mask_paths[0],
                    slice_axis=cfg.slice_axis,
                    slice_index=cfg.slice_index,
                )

        if args.resize is not None:
            img, gt_mask = resize_image_and_mask(img, gt_mask, (args.resize, args.resize))
        loaded_pairs.append((case_id, img, gt_mask, str(img_path), ";".join(str(p) for p in mask_paths)))

    predictor = None
    file_predictor = None
    if args.backend == "classical":
        predictor = roi_mask
    elif args.backend == "torchxrayvision":
        from .reference import get_reference_predictor

        predictor = get_reference_predictor(args.backend)
    else:
        from .reference import predict_nifti_slice

        def _nifti_file_predictor(
            src_path: Path,
            target_hw: tuple[int, int],
            cur_cfg: RoiConfig,
        ) -> np.ndarray:
            return predict_nifti_slice(
                nifti_path=src_path,
                backend=args.backend,
                cfg=cur_cfg,
                target_hw=target_hw,
            )

        file_predictor = _nifti_file_predictor

    if args.compare_hulls:
        modes = ["none", "per_component", "global"]
        comp_rows: list[dict[str, object]] = []
        for mode in modes:
            mode_cfg = dataclasses.replace(cfg, hull=mode)
            mode_out = Path(args.out) / f"hull_{mode}"
            summary = evaluate_pairs(
                pairs=loaded_pairs,
                out_dir=mode_out,
                cfg=mode_cfg,
                predictor=predictor,
                file_predictor=file_predictor,
                worst_k=args.worst_k,
                save_overlays=not args.no_overlays,
            )
            comp_rows.append(
                {
                    "hull_mode": mode,
                    "num_cases": summary["num_cases"],
                    "mean_dice": summary["mean_dice"],
                    "median_dice": summary["median_dice"],
                    "mean_iou": summary["mean_iou"],
                    "mean_precision": summary["mean_precision"],
                    "mean_recall": summary["mean_recall"],
                    "mean_leakage": summary["mean_leakage"],
                    "p95_leakage": summary["p95_leakage"],
                    "mean_roi_area_frac": summary["mean_roi_area_frac"],
                    "mean_zlib_bitmap_bytes": summary["mean_zlib_bitmap_bytes"],
                    "mean_polygon_raw_bytes": summary["mean_polygon_raw_bytes"],
                    "mean_polygon_zlib_bytes": summary["mean_polygon_zlib_bytes"],
                    "hull_clipped_count": summary["hull_clipped_count"],
                    "mean_runtime_ms": summary["mean_runtime_ms"],
                }
            )
            print(
                f"hull={mode:13s} | Dice={summary['mean_dice']:.4f} | "
                f"Prec={summary['mean_precision']:.4f} | Rec={summary['mean_recall']:.4f} | "
                f"Leak={summary['mean_leakage']:.4f} | ROI={summary['mean_roi_area_frac']:.4f} | "
                f"ZlibBmp={summary['mean_zlib_bitmap_bytes']:.1f}B | "
                f"Poly={summary['mean_polygon_raw_bytes']:.1f}B({summary['mean_polygon_zlib_bytes']:.1f}Bz) | "
                f"Time={summary['mean_runtime_ms']:.2f}ms"
            )

        cmp_csv = Path(args.out) / "hull_comparison.csv"
        _write_csv_dicts(cmp_csv, list(comp_rows[0].keys()), comp_rows)

        if not args.no_overlays:
            comp_dir = _write_hull_comparison_overlays(
                Path(args.out),
                [c[0] for c in loaded_pairs],
                modes,
            )
            print(f"Saved side-by-side comparison overlays to {comp_dir}")
        return 0

    summary = evaluate_pairs(
        pairs=loaded_pairs,
        out_dir=args.out,
        cfg=cfg,
        predictor=predictor,
        file_predictor=file_predictor,
        worst_k=args.worst_k,
        save_overlays=not args.no_overlays,
    )

    print(
        f"Evaluated {summary['num_cases']} cases (hull={cfg.hull}) | "
        f"Dice={summary['mean_dice']:.4f} | IoU={summary['mean_iou']:.4f} | "
        f"Precision={summary['mean_precision']:.4f} | Recall={summary['mean_recall']:.4f} | "
        f"Leakage={summary['mean_leakage']:.4f} (p95={summary['p95_leakage']:.4f}) | "
        f"ROI_frac={summary['mean_roi_area_frac']:.4f} | "
        f"ZlibBmp={summary['mean_zlib_bitmap_bytes']:.1f}B | "
        f"Poly={summary['mean_polygon_raw_bytes']:.1f}B({summary['mean_polygon_zlib_bytes']:.1f}Bz) | "
        f"Time={summary['mean_runtime_ms']:.2f}ms"
    )
    print("Worst failures (highest leakage):")
    for r in summary["worst_failures"]:
        print(f"  {r.case_id}: leakage={r.leakage:.4f}, dice={r.dice:.4f}, iou={r.iou:.4f}")

    if args.timing_dir:
        t_rows = run_timing_benchmark(args.timing_dir, args.out, cfg)
        mean_t = float(np.mean([r["runtime_ms"] for r in t_rows]))
        print(f"Full-size timing ({len(t_rows)} images): mean={mean_t:.2f}ms")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
