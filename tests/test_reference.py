"""Tests for Pipeline B optional reference wrappers (mocked, no heavy weights required)."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest

from roi.config import RoiConfig
from roi.reference import (
    get_reference_predictor,
    list_available_reference_backends,
    predict_hdbet_nifti,
    predict_lungmask_nifti,
    predict_torchxrayvision_lungs,
    predict_totalsegmentator_nifti,
)


def test_list_available_reference_backends_returns_bools() -> None:
    """Backend probe returns expected keys with boolean availability flags."""
    avail = list_available_reference_backends()
    assert set(avail.keys()) == {"torchxrayvision", "lungmask", "hd-bet", "totalsegmentator"}
    assert all(isinstance(v, bool) for v in avail.values())


def test_3d_backends_reject_2d_array_predictor_and_non_nifti(tmp_path: Path) -> None:
    """3D-only NIfTI backends clearly reject 2D evaluation mode and non-NIfTI paths."""
    for name in ("hd-bet", "totalsegmentator", "lungmask"):
        with pytest.raises(ValueError, match="3D NIfTI"):
            get_reference_predictor(name)

    png_path = tmp_path / "slice.png"
    png_path.write_bytes(b"fake")
    for fn in (predict_lungmask_nifti, predict_hdbet_nifti, predict_totalsegmentator_nifti):
        with pytest.raises(ValueError, match="NIfTI"):
            fn(png_path)


def test_torchxrayvision_wrapper_with_mocked_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TorchXRayVision lung channel merging, resizing, bool dtype, and border_px mask."""

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def __getitem__(self, item):
            return FakeTensor(self.arr[item])

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    class FakePSPNet:
        targets = ["Left Clavicle", "Left Lung", "Right Lung", "Heart"]

        def eval(self) -> None:
            return None

        def __call__(self, tensor: FakeTensor) -> FakeTensor:
            # Build 4 channels of logits at 512x512; make Left Lung + Right Lung active,
            # including into the outer border to verify border_px zeroing.
            logits = np.full((1, 4, 512, 512), -10.0, dtype=np.float32)
            logits[0, 1, 0:200, 100:220] = 10.0  # Left Lung touching top border
            logits[0, 2, 100:350, 280:400] = 10.0  # Right Lung
            return FakeTensor(logits)

    fake_torch = types.SimpleNamespace(
        from_numpy=lambda arr: FakeTensor(arr),
        no_grad=lambda: FakeNoGrad(),
        sigmoid=lambda t: FakeTensor(1.0 / (1.0 + np.exp(-t.arr))),
    )
    fake_xrv = types.SimpleNamespace(
        baseline_models=types.SimpleNamespace(
            chestx_det=types.SimpleNamespace(PSPNet=FakePSPNet)
        )
    )

    def fake_require(name: str, hint: str):
        del hint
        if name == "torch":
            return fake_torch
        if name == "torchxrayvision":
            return fake_xrv
        raise ImportError(name)

    monkeypatch.setattr("roi.reference._require_module", fake_require)

    img = np.zeros((256, 300), dtype=np.uint8)
    pred = get_reference_predictor("torchxrayvision")(img, RoiConfig(organ="lungs", border_px=8))

    assert pred.shape == (256, 300)
    assert pred.dtype == np.bool_
    assert np.count_nonzero(pred) > 1000
    assert not np.any(pred[:8, :])
    assert not np.any(pred[-8:, :])
    assert not np.any(pred[:, :8])
    assert not np.any(pred[:, -8:])


def test_missing_optional_dependency_raises_helpful_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Missing optional Pipeline B package emits clear ImportError install hint."""
    monkeypatch.setattr("roi.reference.importlib.util.find_spec", lambda name: None)
    with pytest.raises(ImportError, match="pip install torch torchxrayvision"):
        predict_torchxrayvision_lungs(np.zeros((128, 128), dtype=np.uint8))

    nii_file = tmp_path / "scan.nii.gz"
    nii_file.write_bytes(b"")
    with pytest.raises(ImportError, match="lungmask"):
        predict_lungmask_nifti(nii_file)
