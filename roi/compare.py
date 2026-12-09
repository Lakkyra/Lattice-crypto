"""Side-by-side ROI policy comparison CLI (``python -m roi.compare``).

Generates 4-panel overlays (``original | organ | body | body - organ``) and CSV
summaries comparing the ``organ`` and ``body`` ROI policies across X-ray and CT inputs,
plus optional ``demo_encrypt`` runtime speed-ups when available.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import RoiConfig
from .io import load_grayscale, normalize_float01
from .pipeline import roi_masks

IMAGE_SUFFIXES: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".dcm",
    ".dicom",
    ".nii",
    ".nii.gz",
)
SKIP_DIR_NAMES: set[str] = {"masks", "mask", "overlays", "overlay", ".git", "__pycache__"}


def _has_supported_suffix(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(sfx) for sfx in IMAGE_SUFFIXES)


def discover_scan_files(data_paths: Sequence[Path], limit: int) -> list[Path]:
    """Discover up to ``limit`` evenly spaced image files across ``data_paths``."""
    per_source: list[list[Path]] = []
    for raw in data_paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Data path does not exist: {p}")
        if p.is_file():
            if _has_supported_suffix(p):
                per_source.append([p])
            continue
        found: list[Path] = []
        for candidate in sorted(p.rglob("*")):
            if not candidate.is_file():
                continue
            rel_parts = {part.lower() for part in candidate.relative_to(p).parts[:-1]}
            if rel_parts & SKIP_DIR_NAMES:
                continue
            if _has_supported_suffix(candidate):
                found.append(candidate)
        if found:
            per_source.append(found)

    all_files = [item for group in per_source for item in group]
    if not all_files:
        return []
    if limit <= 0 or len(all_files) <= limit:
        return all_files

    # Evenly sample across sources so every --data folder gets representation.
    selected: list[Path] = []
    base_quota, rem = divmod(limit, len(per_source))
    leftovers: list[Path] = []
    for idx, group in enumerate(per_source):
        want = base_quota + (1 if idx < rem else 0)
        if len(group) <= want:
            selected.extend(group)
        else:
            picks = np.linspace(0, len(group) - 1, num=want, dtype=int)
            pick_set = set(picks.tolist())
            selected.extend(group[i] for i in picks)
            leftovers.extend(item for j, item in enumerate(group) if j not in pick_set)

    while len(selected) < limit and leftovers:
        selected.append(leftovers.pop(0))
    return selected[:limit]


def _load_image_and_dicom_modality(path: Path) -> tuple[np.ndarray, str | None]:
    """Load scan via ``roi.io.load_grayscale`` and sniff DICOM ``Modality`` when present."""
    dicom_mod: str | None = None
    name_l = path.name.lower()
    if name_l.endswith(".dcm") or name_l.endswith(".dicom"):
        try:
            import pydicom

            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            mod = getattr(ds, "Modality", None)
            if mod:
                dicom_mod = str(mod).strip()
        except Exception:
            dicom_mod = None
    arr = load_grayscale(path)
    return arr, dicom_mod


def _get_encrypt_fn():
    """Return ``tests.chaos_tests.demo_encrypt`` if present in the repo, else ``None``."""
    try:
        from tests.chaos_tests import demo_encrypt

        return demo_encrypt
    except Exception:
        return None


def _time_encrypt_policies(
    arr2d: np.ndarray,
    organ_mask: np.ndarray,
    body_mask: np.ndarray,
    encrypt_fn,
) -> dict[str, float]:
    """Benchmark ``encrypt_fn`` runtime on full image vs ``organ`` vs ``body`` ROI masks."""
    if encrypt_fn is None:
        return {}
    if arr2d.dtype == np.uint8:
        img_u8 = arr2d
    else:
        img_u8 = np.round(normalize_float01(arr2d, clip_percentiles=(1.0, 99.5)) * 255.0).astype(
            np.uint8
        )

    t0 = time.perf_counter()
    _ = encrypt_fn(img_u8, roi=None)
    full_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = encrypt_fn(img_u8, roi=organ_mask) if np.any(organ_mask) else img_u8
    organ_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    _ = encrypt_fn(img_u8, roi=body_mask) if np.any(body_mask) else img_u8
    body_ms = (time.perf_counter() - t2) * 1000.0

    return {
        "encrypt_ms_full": full_ms,
        "encrypt_ms_organ": organ_ms,
        "encrypt_ms_body": body_ms,
        "speedup_organ": (full_ms / organ_ms) if organ_ms > 0 else float("nan"),
        "speedup_body": (full_ms / body_ms) if body_ms > 0 else float("nan"),
    }


def _display_u8(arr2d: np.ndarray, in_hu: bool) -> np.ndarray:
    """Prepare display-ready ``[0, 1]`` float array for Matplotlib visualization."""
    if in_hu:
        # Wide soft-tissue / lung window [-1000, +400] HU for clear anatomy visibility.
        clipped = np.clip(arr2d.astype(np.float64), -1000.0, 400.0)
        return (clipped + 1000.0) / 1400.0
    return normalize_float01(arr2d, clip_percentiles=(1.0, 99.5))


def _save_comparison_panel(
    arr2d: np.ndarray,
    organ_mask: np.ndarray,
    body_mask: np.ndarray,
    qa: dict[str, object],
    enc_stats: dict[str, float],
    title: str,
    out_path: Path,
) -> None:
    """Render and save a 4-panel comparison figure: original | organ | body | body - organ."""
    base = _display_u8(arr2d, in_hu=bool(qa.get("in_hu", False)))
    base_rgb = np.stack([base, base, base], axis=-1)

    organ_rgb = base_rgb.copy()
    organ_tint = np.array([0.15, 0.85, 0.35])
    organ_rgb[organ_mask] = 0.60 * organ_rgb[organ_mask] + 0.40 * organ_tint

    body_rgb = base_rgb.copy()
    body_tint = np.array([0.15, 0.60, 0.95])
    body_rgb[body_mask] = 0.60 * body_rgb[body_mask] + 0.40 * body_tint

    diff_mask = body_mask & (~organ_mask)
    organ_outside = organ_mask & (~body_mask)
    diff_rgb = base_rgb.copy()
    diff_tint = np.array([0.95, 0.55, 0.10])
    diff_rgb[diff_mask] = 0.55 * diff_rgb[diff_mask] + 0.45 * diff_tint
    if np.any(organ_outside):
        diff_rgb[organ_outside] = 0.50 * diff_rgb[organ_outside] + 0.50 * np.array([0.95, 0.15, 0.15])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), dpi=140)
    panels = [
        (base, "gray", f"Original ({qa['modality']})"),
        (
            organ_rgb,
            None,
            f"Organ ROI ({100.0 * float(qa['roi_fraction_organ']):.1f}%, "
            f"{float(qa['runtime_ms_organ']):.1f} ms)",
        ),
        (
            body_rgb,
            None,
            f"Body ROI ({100.0 * float(qa['roi_fraction_body']):.1f}%, "
            f"{float(qa['runtime_ms_body']):.1f} ms)",
        ),
        (
            diff_rgb,
            None,
            f"Body - Organ ({100.0 * float(np.mean(diff_mask)):.1f}% extra, "
            f"in_body={float(qa['organ_in_body']):.3f})",
        ),
    ]
    for ax, (img_panel, cmap, subtitle) in zip(axes, panels):
        if cmap:
            ax.imshow(img_panel, cmap=cmap, vmin=0.0, vmax=1.0)
        else:
            ax.imshow(np.clip(img_panel, 0.0, 1.0))
        ax.set_title(subtitle, fontsize=9)
        ax.axis("off")

    footer = (
        f"{title} | touches_border={qa['body_touches_border']} | "
        f"qa_failed={qa['qa_failed']} | solidity={float(qa['solidity']):.3f} | "
        f"hull_inflation={float(qa['hull_inflation']):.3f}"
    )
    if enc_stats:
        footer += (
            f" | encrypt speedup: organ={enc_stats['speedup_organ']:.2f}x, "
            f"body={enc_stats['speedup_body']:.2f}x"
        )
    fig.suptitle(footer, fontsize=10, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_num(val: object) -> str:
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, float)):
        if math.isnan(float(val)):
            return "nan"
        return f"{float(val):.6f}"
    return str(val)


def run_comparison(
    data_paths: Sequence[Path],
    out_dir: Path,
    n: int = 12,
    cfg: RoiConfig | None = None,
    benchmark_encrypt: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Compare ``organ`` vs ``body`` ROI policies on discovered scans and write PNG + CSV outputs."""
    base_cfg = cfg or RoiConfig()
    files = discover_scan_files(data_paths, limit=n)
    if not files:
        raise FileNotFoundError(f"No supported scan files found under {[str(p) for p in data_paths]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    encrypt_fn = _get_encrypt_fn() if benchmark_encrypt else None
    rows: list[dict[str, object]] = []

    for idx, path in enumerate(files):
        img, dicom_mod = _load_image_and_dicom_modality(path)
        res = roi_masks(img, base_cfg, dicom_modality=dicom_mod)
        organ_mask = res["organ"]
        body_mask = res["body"]
        qa = dict(res["qa"])

        enc_stats = _time_encrypt_policies(img, organ_mask, body_mask, encrypt_fn)
        stem = f"{idx:02d}_{path.stem}"
        panel_path = panels_dir / f"{stem}_comparison.png"
        _save_comparison_panel(
            arr2d=img,
            organ_mask=organ_mask,
            body_mask=body_mask,
            qa=qa,
            enc_stats=enc_stats,
            title=path.name,
            out_path=panel_path,
        )

        row: dict[str, object] = {
            "image": path.name,
            "path": str(path),
            "modality": qa["modality"],
            "roi_fraction_organ": qa["roi_fraction_organ"],
            "roi_fraction_body": qa["roi_fraction_body"],
            "organ_in_body": qa["organ_in_body"],
            "body_touches_border": qa["body_touches_border"],
            "border_pixel_frac": qa["border_pixel_frac"],
            "qa_failed": qa["qa_failed"],
            "qa_failed_organ": qa["qa_failed_organ"],
            "solidity_organ": qa["solidity_organ"],
            "solidity_body": qa["solidity_body"],
            "hull_inflation_organ": qa["hull_inflation_organ"],
            "hull_inflation_body": qa["hull_inflation_body"],
            "runtime_ms_organ": qa["runtime_ms_organ"],
            "runtime_ms_body": qa["runtime_ms_body"],
        }
        if enc_stats:
            row.update(enc_stats)
        rows.append(row)

    fieldnames = list(rows[0].keys())
    metrics_csv = out_dir / "metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_num(row[k]) for k in fieldnames})

    numeric_cols = [
        c
        for c in (
            "roi_fraction_organ",
            "roi_fraction_body",
            "organ_in_body",
            "border_pixel_frac",
            "solidity_organ",
            "solidity_body",
            "hull_inflation_organ",
            "hull_inflation_body",
            "runtime_ms_organ",
            "runtime_ms_body",
            "encrypt_ms_full",
            "encrypt_ms_organ",
            "encrypt_ms_body",
            "speedup_organ",
            "speedup_body",
        )
        if c in rows[0]
    ]

    summary_rows: list[dict[str, object]] = []
    modalities = sorted({str(r["modality"]) for r in rows})
    for mod in modalities:
        mod_rows = [r for r in rows if r["modality"] == mod]
        for col in numeric_cols:
            vals = np.array([float(r[col]) for r in mod_rows], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            mean_val = float(np.mean(finite)) if finite.size else float("nan")
            std_val = float(np.std(finite, ddof=0)) if finite.size else float("nan")
            summary_rows.append(
                {
                    "modality": mod,
                    "n": len(mod_rows),
                    "metric": col,
                    "mean": f"{mean_val:.6f}" if np.isfinite(mean_val) else "nan",
                    "sd": f"{std_val:.6f}" if np.isfinite(std_val) else "nan",
                    "mean_pm_sd": (
                        f"{mean_val:.4f} ± {std_val:.4f}" if np.isfinite(mean_val) else "nan"
                    ),
                }
            )

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["modality", "n", "metric", "mean", "sd", "mean_pm_sd"])
        writer.writeheader()
        writer.writerows(summary_rows)

    return rows, summary_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m roi.compare",
        description="Compare organ vs whole-body ROI policies across X-ray and CT scans.",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        type=Path,
        required=True,
        help="One or more directories or scan files to compare.",
    )
    parser.add_argument("--n", type=int, default=12, help="Number of scans to sample (default: 12).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/roi_policy_comparison"),
        help="Output directory for panels and CSV reports.",
    )
    parser.add_argument(
        "--modality",
        choices=["auto", "xray", "ct"],
        default="auto",
        help="Force modality or auto-detect from array/DICOM header.",
    )
    parser.add_argument(
        "--remove-couch",
        action="store_true",
        help="Enable optional CT scanner couch removal heuristic.",
    )
    parser.add_argument(
        "--no-encrypt-bench",
        action="store_true",
        help="Skip demo_encrypt timing benchmark.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = RoiConfig(modality=args.modality, remove_couch=args.remove_couch)
    rows, summary_rows = run_comparison(
        data_paths=args.data,
        out_dir=args.out,
        n=args.n,
        cfg=cfg,
        benchmark_encrypt=not args.no_encrypt_bench,
    )
    print(f"Compared {len(rows)} scans -> {args.out}")
    for srow in summary_rows:
        print(f"  [{srow['modality']} n={srow['n']}] {srow['metric']}: {srow['mean_pm_sd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
