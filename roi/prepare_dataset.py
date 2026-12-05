"""CLI to prepare Montgomery/Shenzhen/Mendeley CXR sets (merge masks, resize 512x512, keep 5 full-size)."""

from __future__ import annotations

import argparse

from .datasets import prepare_cxr_dataset


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m roi.prepare_dataset``."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Montgomery/Shenzhen CXR datasets: merge left/right masks, resize to 512x512 "
            "(INTER_AREA images, INTER_NEAREST masks), and keep full-size timing scans."
        ),
    )
    parser.add_argument("--in", dest="in_dir", required=True, help="Raw dataset root directory.")
    parser.add_argument("--out", dest="out_dir", required=True, help="Output prepared dataset directory.")
    parser.add_argument("--size", type=int, default=512, help="Square target resolution (default: 512).")
    parser.add_argument(
        "--timing-count",
        type=int,
        default=5,
        help="Number of full-size scans to keep for timing tests (default: 5).",
    )

    args = parser.parse_args(argv)
    manifest = prepare_cxr_dataset(
        dataset_root=args.in_dir,
        out_dir=args.out_dir,
        target_hw=(args.size, args.size),
        num_timing_fullsize=args.timing_count,
    )
    print(f"Prepared dataset manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
