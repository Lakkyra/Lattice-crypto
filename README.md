# Selective ROI Extraction Module (`roi`)

ROI-extraction package for the final-year project **"Selective Medical Image Cryptography Using Chaos and Reversible Cellular Automata"**.

A downstream encryption module encrypts **only** the extracted Region of Interest (ROI) and embeds the compressed mask + SHA-256 hash into the least significant bits (LSBs) of an outer border frame. Therefore, this module extracts **whole-organ** masks (e.g., **both lungs as one binary mask** on frontal chest X-rays, or entire brain parenchyma on cranial scans — **not** lesions/tumours) and guarantees a `False` outer frame of `border_px` pixels (default `8`).

---

## Package Structure

- `roi/config.py`: `RoiConfig` dataclass and organ-to-strategy resolution.
- `roi/io.py`: 8/16-bit PNG/TIFF, optional DICOM (`pydicom`, handles `RescaleSlope`/`Intercept` and `MONOCHROME1` inversion), and 2D NIfTI slice (`nibabel`) I/O, `[0, 1]` normalization, and `INTER_AREA` / `INTER_NEAREST` resizing.
- `roi/log_edges.py`: `scipy.ndimage.gaussian_laplace` + Marr-Hildreth zero-crossing edge detector with crossing-strength thresholding and connected hysteresis.
- `roi/contours.py`: Contour tracking via `cv2.findContours(..., cv2.RETR_TREE)` (preserving parent/child hole hierarchy) or `skimage.measure.find_contours`.
- `roi/strategies.py`: Pluggable organ-selection strategies:
  - `two_largest_dark_regions` *(primary — frontal chest X-ray lungs)*
  - `inner_of_bone_ring` *(head CT brain inside bright skull ring)*
  - `largest_outer` *(isolated foreground / brain MRI slice / synthetic ellipse)*
- `roi/pipeline.py`: Core `roi_mask(img, cfg)` and `extract_roi_details(img, cfg)` Pipeline A execution with asserted post-conditions.
- `roi/extract.py`: `python -m roi.extract` CLI entrypoint.
- `roi/datasets.py` & `roi/prepare_dataset.py`: Montgomery (`leftMask` + `rightMask` merge), Shenzhen (`_mask`), and Mendeley CXR discovery + `512x512` preparation (`INTER_AREA` images, `INTER_NEAREST` masks) keeping 5 full-size images for timing benchmarks.
- `roi/evaluate.py`: Whole-organ evaluation CLI (`python -m roi.evaluate`) reporting Dice, IoU, precision, recall, **`leakage = 1 - recall`**, ROI area fraction, runtime, overlay PNGs, CSV logs, and worst-failure ranking.
- `roi/reference.py`: Optional Pipeline B pretrained reference wrappers (`torchxrayvision`, `HD-BET`, `TotalSegmentator`, `lungmask`) for benchmarking Pipeline A only.

---

## Installation

Inside `Lattice-crypto/`:

```bash
python -m uv venv .venv
.venv\Scripts\activate
python -m uv pip install -e ".[dev]"
```

Optional Pipeline B reference packages (not required for Pipeline A):

```bash
# 2D chest X-ray reference (TorchXRayVision)
pip install -e ".[reference-cxr]"

# 3D NIfTI volumetric references (HD-BET / TotalSegmentator / lungmask)
pip install -e ".[reference-3d]"
```

---

## Usage

### 1. Python API

```python
import numpy as np
from roi import RoiConfig, roi_mask
from roi.io import load_grayscale

img = load_grayscale("chest_xray.png")
cfg = RoiConfig(organ="lungs", log_sigma=3.0, denoise_sigma=1.2, border_px=8, margin_px=2)
mask = roi_mask(img, cfg)  # np.ndarray[bool], same HxW, outer 8px frame is False
```

**Enforced Post-Conditions (`assert` inside `roi_mask`):**
- `mask.shape == img.shape` (`HxW`)
- `mask.dtype == np.bool_`
- Input `img` is never modified in place (verified via pre/post digest)
- Deterministic execution (bit-identical across repeated calls)
- Outer `border_px` frame (top, bottom, left, right) is strictly `False`

### 2. CLI Extraction

```bash
python -m roi.extract --in x.png --out mask.png --organ lungs --overlay overlay.png
python -m roi.extract --in brain.png --out mask.png --organ brain --border-px 8
```

### 3. Prepare Montgomery / Shenzhen / Mendeley CXR Dataset

Merges Montgomery `ManualMask/leftMask` and `ManualMask/rightMask` into one binary mask, resizes images (`cv2.INTER_AREA`) and masks (`cv2.INTER_NEAREST`) to `512x512`, and preserves 5 full-size images + merged masks under `timing_fullsize/`:

```bash
python -m roi.prepare_dataset --in path/to/cxr_datasets --out data/cxr_512 --size 512 --timing-count 5
```

### 4. Whole-Organ Evaluation (`python -m roi.evaluate`)

Evaluate Pipeline A on prepared `512x512` pairs plus the 5 full-size timing scans:

```bash
python -m roi.evaluate ^
  --images-dir data/cxr_512/images ^
  --masks-dir data/cxr_512/masks ^
  --timing-dir data/cxr_512/timing_fullsize/images ^
  --out eval_results ^
  --organ lungs ^
  --sigma 3.0
```

Or evaluate directly against a raw Montgomery/Shenzhen directory:

```bash
python -m roi.evaluate --dataset path/to/MontgomerySet --resize 512 --out eval_results --organ lungs
```

To benchmark Pipeline A against Pipeline B (`torchxrayvision` on 2D CXRs, or `hd-bet` / `totalsegmentator` / `lungmask` on 3D NIfTI volumes):

```bash
python -m roi.evaluate --images-dir data/cxr_512/images --masks-dir data/cxr_512/masks --out eval_xrv --backend torchxrayvision
python -m roi.evaluate --dataset data/brats_nifti --brats-nonzero --organ brain --backend hd-bet --out eval_hdbet
```

Evaluation outputs:
- `metrics.csv`: Per-image `dice`, `iou`, `precision`, `recall`, `leakage` (`1 - recall`), `roi_area_frac`, `gt_area_frac`, `runtime_ms`.
- `summary.csv`: Aggregate statistics (mean/median Dice, IoU, precision, recall, mean/p95/max leakage, runtime).
- `worst_failures.csv` & `worst_failures.txt`: Cases sorted by highest `leakage` (lowest recall).
- `overlays/*.png`: Predicted contour (green), ground-truth contour (cyan), and leaked/missed organ tissue (red tint).
- `timing_fullsize.csv`: Full-resolution runtime benchmark when `--timing-dir` is provided.

### Public Benchmark Datasets (Check Licenses Before Use)

- **Chest X-Ray (Lungs):** Montgomery County CXR Set (left/right masks), Shenzhen Hospital CXR Set, JSRT.
- **Brain MRI (Whole Brain):** NFBS, CC-359 skull-stripping masks, or BraTS volumes (`--brats-nonzero`, since BraTS is already skull-stripped so nonzero voxels equal the brain mask).

---

## Tests

```bash
.venv\Scripts\python.exe -m pytest -v
```

Includes:
- Synthetic ellipse-in-noise tests across `uint8`, `uint16`, `float32`, and both `cv2` / `skimage` contour backends (`Dice > 0.95`).
- Post-condition checks (`HxW` shape, `bool` dtype, read-only & non-contiguous input immutability, zeroed `border_px` frame, blank-image handling).
- Determinism verification.
- Organ strategy tests (`two_largest_dark_regions` including weak-diaphragm and white-border + `L`-marker cases, `inner_of_bone_ring`, `largest_outer`, custom registration).
- 16-bit TIFF, `MONOCHROME1` DICOM, 3D NIfTI slice I/O, dataset prep (Montgomery merge + `512x512` resize + 5 timing files), `extract` CLI, `evaluate` CLI, and mocked Pipeline B wrapper contracts.

---

## Assumptions

1. **Grayscale 2D input:** `roi_mask` takes a 2D grayscale array `(H, W)` representing a single diagnostic slice or frontal radiograph (3D NIfTI volumes must be sliced first via `load_grayscale`).
2. **Whole-organ anatomical contrast:**
   - In frontal CXRs (`two_largest_dark_regions`), the left and right lungs appear as two darker air-filled thoracic cavities surrounded by brighter chest wall, ribs, mediastinum, and diaphragm.
   - In head CT (`inner_of_bone_ring`), the skull appears as a continuous bright bone ring enclosing darker brain parenchyma.
3. **Reserved LSB steganography frame:** The outermost `border_px` pixels (default `8`) are non-diagnostic background and may safely be forced `False` after safety dilation (`margin_px`, default `2`).
4. **Evaluation ground truth:** Evaluation assumes whole-organ binary ground-truth masks rather than tumour/lesion sub-masks; `leakage = 1 - recall` measures unencrypted diagnostic organ pixels.

---

## Known Failure Modes

1. **Severe pulmonary consolidation / pleural effusion (TB / pneumonia):** Dense bright opacities covering an entire lobe or hemithorax reduce dark-vs-wall contrast, causing LoG edges to bisect the lung or miss the opacified base (increasing `leakage`).
2. **Weak diaphragmatic / cardiac boundaries:** Low contrast between the lower lung base and subdiaphragmatic soft tissue can break a pure Marr-Hildreth zero-crossing loop. The `two_largest_dark_regions` fallback (`enable_dark_fallback=True`) mitigates this using central thoracic Otsu cavities gated away from borders, but severe abdominal gas (gastric bubble) adjacent to a thin diaphragm can occasionally merge or compete as a dark pocket.
3. **Prominent ribs, clavicles, or medical hardware:** High-contrast pacemakers, sternotomy wires, ECG leads, or overlapping posterior ribs introduce internal LoG edges that can split a lung field if `log_sigma` is too small. Using `log_sigma >= 2.5` (at `512x512`) and left/right hemithorax balancing reduces split-lung failures.
4. **Scanned film borders & collimation strips:** White outer film borders can enclose dark external air above the shoulders, tricking pure contrast filters. `_is_outer_corner_pocket` rejects dark regions hugging outer image corners (`<= 3.5%` margin), though unusually thick (`> 5%`) white borders or asymmetric framing can still trap external air pockets.
5. **Tightly cropped scans touching the `border_px` frame:** If a lung apex, costophrenic angle, or skull extends into the outer `border_px` pixels, clamping the frame to `False` creates unavoidable edge leakage by design of the steganography frame.
6. **Scale sensitivity (`log_sigma` & `margin_px` across resolutions):** Default `log_sigma` (`2.5`–`3.0`) and `margin_px` (`2`) are tuned for `512x512` inputs. Running unchanged pixel-space defaults on full-resolution `4000x4800` scans reduces the relative smoothing scale and safety buffer (~8x smaller relative to organ width); resize to `512x512` for consistent segmentation behavior or scale `log_sigma`/`margin_px` proportionally when running at native resolution.
