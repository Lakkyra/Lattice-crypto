"""Dataset discovery and preprocessing helpers for Montgomery, Shenzhen, and Mendeley CXR sets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .io import load_grayscale, load_mask, resize_image_and_mask, save_gray_png, save_mask

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"})


@dataclass(frozen=True)
class CxrCase:
    """A discovered image and its ground-truth mask source(s)."""

    case_id: str
    image_path: Path
    mask_paths: tuple[Path, ...]
    source_kind: str  # "montgomery_split" | "single_mask"


def _find_matching_file(directory: Path, candidates: list[str]) -> Path | None:
    """Find the first matching file in ``directory`` by stem/name with supported extensions."""
    if not directory.is_dir():
        return None
    for name in candidates:
        for ext in sorted(IMAGE_EXTS):
            p = directory / f"{name}{ext}"
            if p.is_file():
                return p
            p_upper = directory / f"{name}{ext.upper()}"
            if p_upper.is_file():
                return p_upper
    return None


def _discover_in_image_dir(img_dir: Path) -> list[CxrCase]:
    """Discover image/mask pairs relative to a single image directory."""
    parent = img_dir.parent
    left_dirs = [
        parent / "ManualMask" / "leftMask",
        parent / "leftMask",
        img_dir.parent / "masks" / "leftMask",
    ]
    right_dirs = [
        parent / "ManualMask" / "rightMask",
        parent / "rightMask",
        img_dir.parent / "masks" / "rightMask",
    ]
    single_mask_dirs = [
        parent / "mask",
        parent / "masks",
        parent / "ManualMask",
        parent / "gt",
        parent / "label",
        parent / "labels",
        img_dir,
    ]

    cases: list[CxrCase] = []
    img_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for img_path in img_files:
        stem = img_path.stem
        if stem.endswith("_mask") or stem.endswith("-mask"):
            continue

        # 1) Check Montgomery split leftMask + rightMask first.
        left_path = next(
            (p for d in left_dirs if (p := _find_matching_file(d, [stem])) is not None),
            None,
        )
        right_path = next(
            (p for d in right_dirs if (p := _find_matching_file(d, [stem])) is not None),
            None,
        )
        if left_path is not None and right_path is not None:
            cases.append(
                CxrCase(
                    case_id=stem,
                    image_path=img_path,
                    mask_paths=(left_path, right_path),
                    source_kind="montgomery_split",
                )
            )
            continue

        # 2) Check Shenzhen / combined Mendeley single merged masks.
        candidate_names = [f"{stem}_mask", f"{stem}-mask", stem]
        found_mask: Path | None = None
        for m_dir in single_mask_dirs:
            search_names = candidate_names[:2] if m_dir == img_dir else candidate_names
            found_mask = _find_matching_file(m_dir, search_names)
            if found_mask is not None and found_mask.resolve() != img_path.resolve():
                break
            found_mask = None

        if found_mask is not None:
            cases.append(
                CxrCase(
                    case_id=stem,
                    image_path=img_path,
                    mask_paths=(found_mask,),
                    source_kind="single_mask",
                )
            )
    return cases


def discover_cxr_cases(dataset_root: str | Path) -> list[CxrCase]:
    """Discover Montgomery, Shenzhen, or combined CXR image-mask pairs under ``dataset_root``."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    candidate_img_dirs: list[Path] = []
    preferred_names = {"cxr_png", "images", "image", "img", "imgs"}
    for sub in sorted([root, *[p for p in root.rglob("*") if p.is_dir()]]):
        if sub.name.lower() in preferred_names:
            candidate_img_dirs.append(sub)

    if not candidate_img_dirs:
        candidate_img_dirs = [root]

    seen_images: set[Path] = set()
    all_cases: list[CxrCase] = []
    for img_dir in candidate_img_dirs:
        for case in _discover_in_image_dir(img_dir):
            resolved = case.image_path.resolve()
            if resolved not in seen_images:
                seen_images.add(resolved)
                all_cases.append(case)

    all_cases.sort(key=lambda c: (c.case_id, str(c.image_path)))
    return all_cases


def load_case_pair(case: CxrCase) -> tuple[np.ndarray, np.ndarray]:
    """Load grayscale image and merged binary ground-truth mask for ``case``."""
    img = load_grayscale(case.image_path)
    merged_mask = np.zeros(img.shape[:2], dtype=bool)
    for m_path in case.mask_paths:
        part = load_mask(m_path)
        if part.shape != merged_mask.shape:
            part_u8 = (part.astype(np.uint8)) * 255
            part = (
                cv2.resize(
                    part_u8,
                    (merged_mask.shape[1], merged_mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        merged_mask |= part
    return img, merged_mask


def _select_timing_indices(cases: list[CxrCase], num_timing: int) -> set[int]:
    """Deterministically pick ``num_timing`` indices, preferring high-resolution scans."""
    if num_timing <= 0 or not cases:
        return set()
    # Prefer Montgomery or larger files when mixing datasets so timing reflects full-res scans.
    ranked = sorted(
        range(len(cases)),
        key=lambda i: (
            0 if cases[i].source_kind == "montgomery_split" else 1,
            -cases[i].image_path.stat().st_size,
            cases[i].case_id,
        ),
    )
    return set(ranked[: min(num_timing, len(cases))])


def prepare_cxr_dataset(
    dataset_root: str | Path,
    out_dir: str | Path,
    target_hw: tuple[int, int] = (512, 512),
    num_timing_fullsize: int = 5,
) -> Path:
    """Merge Montgomery left/right masks, resize pairs to 512x512, and keep full-size timing scans.

    Images are resized with ``cv2.INTER_AREA`` and masks with ``cv2.INTER_NEAREST``.
    Full-size copies of ``num_timing_fullsize`` scans (plus merged binary masks) are written to
    ``<out_dir>/timing_fullsize/{images,masks}``.
    """
    cases = discover_cxr_cases(dataset_root)
    if not cases:
        raise ValueError(f"No matching image/mask pairs found under {dataset_root}")

    out_root = Path(out_dir)
    img_out_dir = out_root / "images"
    mask_out_dir = out_root / "masks"
    timing_img_dir = out_root / "timing_fullsize" / "images"
    timing_mask_dir = out_root / "timing_fullsize" / "masks"

    for d in (img_out_dir, mask_out_dir, timing_img_dir, timing_mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    timing_indices = _select_timing_indices(cases, num_timing_fullsize)
    manifest_path = out_root / "manifest.csv"

    used_ids: dict[str, int] = {}
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "source_kind",
                "orig_height",
                "orig_width",
                "resized_image",
                "resized_mask",
                "is_timing_sample",
                "timing_image",
                "timing_mask",
            ],
        )
        writer.writeheader()

        for idx, case in enumerate(cases):
            img, merged_mask = load_case_pair(case)
            orig_h, orig_w = img.shape[:2]

            count = used_ids.get(case.case_id, 0)
            used_ids[case.case_id] = count + 1
            unique_id = case.case_id if count == 0 else f"{case.case_id}_{count}"

            resized_img, resized_mask = resize_image_and_mask(img, merged_mask, target_hw=target_hw)
            res_img_path = img_out_dir / f"{unique_id}.png"
            res_mask_path = mask_out_dir / f"{unique_id}.png"
            save_gray_png(resized_img, res_img_path)
            save_mask(resized_mask, res_mask_path)

            is_timing = idx in timing_indices
            t_img_str = ""
            t_mask_str = ""
            if is_timing:
                t_img_path = timing_img_dir / f"{unique_id}.png"
                t_mask_path = timing_mask_dir / f"{unique_id}.png"
                save_gray_png(img, t_img_path)
                save_mask(merged_mask, t_mask_path)
                t_img_str = str(t_img_path)
                t_mask_str = str(t_mask_path)

            writer.writerow(
                {
                    "case_id": unique_id,
                    "source_kind": case.source_kind,
                    "orig_height": orig_h,
                    "orig_width": orig_w,
                    "resized_image": str(res_img_path),
                    "resized_mask": str(res_mask_path),
                    "is_timing_sample": int(is_timing),
                    "timing_image": t_img_str,
                    "timing_mask": t_mask_str,
                }
            )

    return manifest_path
