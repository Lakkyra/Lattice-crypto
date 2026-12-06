"""Offline unit tests for scripts/setup_data.py (ZIP resume, extraction, and dataset prep)."""

from __future__ import annotations

import http.server
import socketserver
import threading
import zipfile
from pathlib import Path

import numpy as np

from roi.io import load_grayscale, save_gray_png, save_mask
from scripts.setup_data import DatasetSpec, download_with_resume, ensure_dataset_ready


def _build_mock_montgomery_zip(zip_path: Path, work_dir: Path) -> None:
    """Create a valid mock MontgomerySet.zip on disk for offline setup testing."""
    tmp_src = work_dir / "src_mcu"
    for i in range(6):
        img = np.full((640, 640), 180, dtype=np.uint8)
        img[160:420, 140:260] = 50
        img[160:420, 380:500] = 50
        left = np.zeros((640, 640), dtype=bool)
        right = np.zeros((640, 640), dtype=bool)
        left[160:420, 140:260] = True
        right[160:420, 380:500] = True
        name = f"MCUCXR_{i:04d}_0.png"
        save_gray_png(img, tmp_src / "MontgomerySet" / "CXR_png" / name)
        save_mask(left, tmp_src / "MontgomerySet" / "ManualMask" / "leftMask" / name)
        save_mask(right, tmp_src / "MontgomerySet" / "ManualMask" / "rightMask" / name)

    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in sorted(tmp_src.rglob("*.png")):
            zf.write(file_path, arcname=file_path.relative_to(tmp_src))


def test_download_with_resume_and_skip_download(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Verify HTTP Range resume and end-to-end offline ensure_dataset_ready flow."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "prepared"
    zip_src = tmp_path / "server" / "MontgomerySet.zip"
    zip_src.parent.mkdir(parents=True, exist_ok=True)
    _build_mock_montgomery_zip(zip_src, tmp_path)
    zip_bytes = zip_src.read_bytes()

    # Pre-seed a truncated .part file to exercise HTTP 206 resume path.
    split = len(zip_bytes) // 3
    dst_zip = raw_dir / "MontgomerySet.zip"
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    dst_zip.with_name("MontgomerySet.zip.part").write_bytes(zip_bytes[:split])

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                body = zip_bytes[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {start}-{len(zip_bytes)-1}/{len(zip_bytes)}")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.end_headers()
                self.wfile.write(zip_bytes)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            del format, args

    with socketserver.TCPServer(("127.0.0.1", 0), RangeHandler) as srv:
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            resumed = download_with_resume((f"http://127.0.0.1:{port}/MontgomerySet.zip",), dst_zip)
            assert resumed == dst_zip
            assert dst_zip.read_bytes() == zip_bytes
        finally:
            srv.shutdown()

    monkeypatch.setitem(
        __import__("scripts.setup_data", fromlist=["DATASET_SPECS"]).DATASET_SPECS,
        "montgomery",
        DatasetSpec(
            key="montgomery",
            archive_name="MontgomerySet.zip",
            extract_subdir=".",
            urls=(),
            license_note="mock",
        ),
    )
    manifest = ensure_dataset_ready(
        datasets=["montgomery"],
        raw_dir=raw_dir,
        out_dir=out_dir,
        size=512,
        timing_count=5,
        skip_download=True,
    )
    assert manifest.exists()
    assert len(list((out_dir / "images").glob("*.png"))) == 6
    assert len(list((out_dir / "timing_fullsize" / "images").glob("*.png"))) == 5
    sample = load_grayscale(next((out_dir / "images").glob("*.png")))
    assert sample.shape == (512, 512)
