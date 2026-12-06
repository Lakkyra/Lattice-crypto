"""Cross-platform dataset bootstrapper for Montgomery and Shenzhen CXR datasets.

Downloads public whole-lung segmentation datasets into ``data/raw/`` (gitignored) with
resumable HTTP transfers and prepares the resized ``512x512`` evaluation split plus
5 full-size scans for timing benchmarks.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roi.datasets import prepare_cxr_dataset  # noqa: E402


@dataclass(frozen=True)
class DatasetSpec:
    """Remote archive specification for a CXR dataset."""

    key: str
    archive_name: str
    extract_subdir: str
    urls: tuple[str, ...]
    license_note: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "montgomery": DatasetSpec(
        key="montgomery",
        archive_name="MontgomerySet.zip",
        extract_subdir=".",
        urls=(
            "https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/resolve/main/MontgomerySet.zip",
            "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
        ),
        license_note="U.S. NLM / NIH research dataset (Jaeger et al., IEEE TMI 2014)",
    ),
    "shenzhen": DatasetSpec(
        key="shenzhen",
        archive_name="Mendeley_Shenzhen.zip",
        extract_subdir="Mendeley_Shenzhen",
        urls=(
            "https://data.mendeley.com/public-files/datasets/8gf9vpkhgy/files/75fb6dcb-4bcf-4e72-916c-00251a184eec/file_downloaded",
        ),
        license_note="Mendeley Data 10.17632/8gf9vpkhgy (CC BY 4.0, Danilov et al.)",
    ),
}


def _is_valid_zip(path: Path) -> bool:
    """Verify that ``path`` exists and has a readable ZIP central directory."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def download_with_resume(
    urls: tuple[str, ...],
    dst: Path,
    timeout: int = 60,
    max_retries: int = 3,
) -> Path:
    """Download ``urls`` to ``dst`` with HTTP Range resume and fallback mirrors."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_zip(dst):
        print(f"[skip] Verified existing archive: {dst}")
        return dst

    part_path = dst.with_name(dst.name + ".part")
    last_err: Exception | None = None

    for url in urls:
        for attempt in range(1, max_retries + 1):
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": "lattice-crypto-roi/0.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    append = existing > 0 and status == 206
                    mode = "ab" if append else "wb"
                    got = existing if append else 0
                    content_len = resp.headers.get("Content-Length")
                    total = (got + int(content_len)) if content_len and append else (
                        int(content_len) if content_len else 0
                    )
                    next_log = got + 50 * 1024 * 1024

                    print(f"[download] {dst.name} from {url} (attempt {attempt}/{max_retries})")
                    with part_path.open(mode) as out_f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            got += len(chunk)
                            if got >= next_log or (total and got >= total):
                                total_str = f"/{total / 1e6:.1f} MB" if total else " MB"
                                print(f"  {dst.name}: {got / 1e6:.1f}{total_str}", flush=True)
                                next_log += 50 * 1024 * 1024

                if _is_valid_zip(part_path):
                    part_path.replace(dst)
                    return dst
                raise zipfile.BadZipFile(f"Downloaded file failed ZIP check: {part_path}")
            except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile) as exc:
                last_err = exc
                print(f"  [warn] Attempt {attempt} failed for {url}: {exc}")

    raise RuntimeError(f"Failed to download {dst.name} from {urls}") from last_err


def _already_extracted(spec: DatasetSpec, raw_dir: Path) -> bool:
    """Return True if expected PNG files are already extracted for ``spec``."""
    if spec.key == "montgomery":
        return any((raw_dir / "MontgomerySet" / "CXR_png").glob("*.png"))
    if spec.key == "shenzhen":
        return any((raw_dir / "Mendeley_Shenzhen").rglob("*.png"))
    return False


def ensure_dataset_ready(
    datasets: list[str],
    raw_dir: Path,
    out_dir: Path,
    size: int = 512,
    timing_count: int = 5,
    skip_download: bool = False,
) -> Path:
    """Download/extract requested datasets and generate resized + timing outputs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for key in datasets:
        spec = DATASET_SPECS[key]
        print(f"==> {spec.key}: {spec.license_note}")
        if _already_extracted(spec, raw_dir):
            print(f"[skip] Already extracted in {raw_dir}")
            continue

        archive_path = raw_dir / spec.archive_name
        if not skip_download:
            download_with_resume(spec.urls, archive_path)
        elif not _is_valid_zip(archive_path):
            raise FileNotFoundError(
                f"--skip-download set but valid archive missing: {archive_path}"
            )

        extract_target = raw_dir / spec.extract_subdir
        extract_target.mkdir(parents=True, exist_ok=True)
        print(f"[extract] {archive_path.name} -> {extract_target}")
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_target)

    scan_root = raw_dir
    if len(datasets) == 1:
        only_key = datasets[0]
        if only_key == "montgomery" and (raw_dir / "MontgomerySet").is_dir():
            scan_root = raw_dir / "MontgomerySet"
        elif only_key == "shenzhen" and (raw_dir / "Mendeley_Shenzhen").is_dir():
            scan_root = raw_dir / "Mendeley_Shenzhen"

    return prepare_cxr_dataset(
        dataset_root=scan_root,
        out_dir=out_dir,
        target_hw=(size, size),
        num_timing_fullsize=timing_count,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python scripts/setup_data.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Download and prepare Montgomery and/or Shenzhen CXR datasets into 512x512 "
            "(INTER_AREA images, INTER_NEAREST masks) plus 5 full-size timing scans."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["both", "montgomery", "shenzhen"],
        default="both",
        help="Which dataset(s) to download and prepare (default: both).",
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Raw archive/extract directory.")
    parser.add_argument(
        "--out",
        default="data/combined_512",
        help="Output prepared dataset directory (default: data/combined_512).",
    )
    parser.add_argument("--size", type=int, default=512, help="Target square resolution (default: 512).")
    parser.add_argument(
        "--timing-count",
        type=int,
        default=5,
        help="Number of full-size scans to keep for timing tests (default: 5).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing archives in --raw-dir without downloading.",
    )

    args = parser.parse_args(argv)
    selected = ["montgomery", "shenzhen"] if args.dataset == "both" else [args.dataset]
    manifest = ensure_dataset_ready(
        datasets=selected,
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out),
        size=args.size,
        timing_count=args.timing_count,
        skip_download=args.skip_download,
    )
    print(f"Dataset ready! Manifest: {manifest}")
    print(
        "Run evaluation with:\n"
        f"  python -m roi.evaluate --images-dir {args.out}/images "
        f"--masks-dir {args.out}/masks --timing-dir {args.out}/timing_fullsize/images "
        "--out eval_results/combined_a --organ lungs --sigma 3.0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
