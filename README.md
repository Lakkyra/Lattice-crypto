# Selective ROI Extraction Module (`roi`)

ROI-extraction package for the final-year project **"Selective Medical Image Cryptography Using Chaos and Reversible Cellular Automata"**.

A downstream encryption module encrypts **only** the extracted Region of Interest (ROI) and embeds the compressed mask + SHA-256 hash into the least significant bits (LSBs) of an outer border frame. Therefore, this module extracts **whole-organ** masks (e.g., **both lungs as one binary mask** on frontal chest X-rays, or entire brain parenchyma on cranial scans — **not** lesions/tumours) and guarantees a `False` outer frame of `border_px` pixels (default `8`).

> **Quick-start single-command guide (local files or image URLs):** see [EXECUTION_STEPS.md](EXECUTION_STEPS.md).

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
- `roi/pipeline.py`: Core `roi_mask(img, cfg)`, `roi_masks(img, cfg)`, `roi_mask_with_polygons(img, cfg)`, `polygons_to_mask(...)`, `serialize_polygons(...)`, `compress_mask_zlib(...)`, and `extract_roi_details(img, cfg)` Pipeline A execution with post-cleanup convex hull wrapping (`hull="per_component"` default) and asserted post-conditions.
- `roi/policies.py`: Organ-agnostic whole-body (`roi_policy="body"`) and classical CT lung (`modality="ct"`, `roi_policy="organ"`) extractors, modality auto-detection, solidity-gated hulling, border-frame telemetry, and fail-closed QA gating.
- `roi/extract.py`: `python -m roi.extract` CLI entrypoint (`--hull none|per_component|global`).
- `roi/compare.py`: `python -m roi.compare --data <dirs> --n 12` policy comparison CLI exporting 4-panel overlays (`original | organ | body | body - organ`), per-image/summary CSVs, and `demo_encrypt` speed-ups into `results/roi_policy_comparison/`.
- `roi/datasets.py` & `roi/prepare_dataset.py`: Montgomery (`leftMask` + `rightMask` merge), Shenzhen (`_mask`), and Mendeley CXR discovery + `512x512` preparation (`INTER_AREA` images, `INTER_NEAREST` masks) keeping 5 full-size images for timing benchmarks.
- `roi/evaluate.py`: Whole-organ evaluation CLI (`python -m roi.evaluate`) supporting `--hull` and `--compare-hulls`, reporting Dice, IoU, precision, recall, **`leakage = 1 - recall`**, ROI area fraction, compressed mask bytes (`zlib` bitmap vs `int32` polygon), runtime, overlay PNGs, CSV logs, and worst-failure ranking.
- `roi/reference.py`: Optional Pipeline B pretrained reference wrappers (`torchxrayvision`, `HD-BET`, `TotalSegmentator`, `lungmask`) for benchmarking Pipeline A only.
- `pqc/`: Post-quantum **ML-KEM (FIPS 203)** key-exchange module (`kem.py`, `kdf.py`, `header.py`, `keyfile.py`, `csqm_key.py`, `session.py`, `cli.py`) establishing shared secrets, HKDF-SHA256 subkeys, HMAC-authenticated headers, and validated CSQM chaotic parameters (see [docs/pqc_key_exchange.md](docs/pqc_key_exchange.md)).
- `scripts/setup_data.py`: Cross-platform dataset bootstrapper downloading Montgomery + Shenzhen into `data/raw/` and preparing `data/combined_512/`.

---

## Teammate Onboarding & Installation

Pinned Python (`3.12` in `.python-version`) and locked dependencies (`uv.lock`) ensure every contributor runs identical package versions.

### 1. Clone & Install Locked Environment

```bash
git clone https://github.com/Lakkyra/Lattice-crypto.git
cd Lattice-crypto

# Recommended (installs exact versions from uv.lock)
python -m uv sync --extra dev --locked
```

Activate the virtual environment and run tests immediately (no dataset needed for `pytest`):

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  pytest -v
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pytest -v
  ```

*(Fallback without `uv`: `python -m venv .venv`, activate, then `pip install -e ".[dev]"`.)*

### 2. Optional: Download & Prepare Real CXR Data (`data/` Is Gitignored)

`data/` and `eval_results/` are gitignored so the repository stays lightweight. To reproduce the `704`-image `512x512` dataset (`138` Montgomery + `566` Shenzhen) and `5` full-size timing scans locally:

```bash
python scripts/setup_data.py
```

*(Alternatively, pass `--dataset montgomery` for Montgomery-only or copy a teammate's zipped `data/combined_512/` directly into `Lattice-crypto/data/combined_512/`.)*

### 3. Optional Pipeline B Reference Packages (Not Required for Pipeline A)

```bash
# 2D chest X-ray reference (CPU PyTorch + TorchXRayVision; avoids ~2.5 GB CUDA download)
python -m uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m uv pip install torchxrayvision

# 3D NIfTI volumetric references (HD-BET / TotalSegmentator / lungmask)
pip install -e ".[reference-3d]"
```

---

## Usage

### 1. Python API

```python
import numpy as np
from roi import RoiConfig, polygons_to_mask, roi_mask, roi_mask_with_polygons, serialize_polygons
from roi.io import load_grayscale

img = load_grayscale("chest_xray.png")
cfg = RoiConfig(
    organ="lungs",
    log_sigma=3.0,
    denoise_sigma=1.2,
    hull="per_component",  # "none" | "per_component" (default) | "global"
    border_px=8,
    margin_px=2,
)
mask = roi_mask(img, cfg)  # np.ndarray[bool], same HxW, outer 8px frame is False

# Or extract hull polygons (int32, Nx2 in (x, y) order) for compact encryption storage:
mask, polygons = roi_mask_with_polygons(img, cfg)
payload = serialize_polygons(polygons)
reconstructed = polygons_to_mask(
    polygons, img.shape, margin_px=cfg.margin_px, border_px=cfg.border_px
)  # bit-identical to `mask`
```

**Enforced Post-Conditions (`assert` inside `roi_mask` / `roi_mask_with_polygons`):**
- `mask.shape == img.shape` (`HxW`)
- `mask.dtype == np.bool_`
- Every polygon in `hull_polygons` is `np.int32` with shape `(N, 2)`
- Input `img` is never modified in place (verified via pre/post digest)
- Deterministic execution (bit-identical across repeated calls)
- Outer `border_px` frame (top, bottom, left, right) is strictly `False` (emits `UserWarning` if the convex hull + margin was clipped at `border_px`)

### 2. CLI Extraction

```bash
python -m roi.extract --in x.png --out mask.png --organ lungs --hull per_component --overlay overlay.png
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

Compare `hull = none / per_component / global` side by side (including `zlib` bitmap vs polygon payload sizes):

```bash
python -m roi.evaluate ^
  --images-dir data/combined_512/images ^
  --masks-dir data/combined_512/masks ^
  --out eval_results/combined_hulls ^
  --organ lungs ^
  --sigma 3.0 ^
  --compare-hulls ^
  --no-overlays
```

To benchmark Pipeline A against Pipeline B (`torchxrayvision` on 2D CXRs, or `hd-bet` / `totalsegmentator` / `lungmask` on 3D NIfTI volumes):

```bash
python -m roi.evaluate --images-dir data/cxr_512/images --masks-dir data/cxr_512/masks --out eval_xrv --backend torchxrayvision
python -m roi.evaluate --dataset data/brats_nifti --brats-nonzero --organ brain --backend hd-bet --out eval_hdbet
```

Evaluation outputs:
- `metrics.csv`: Per-image `dice`, `iou`, `precision`, `recall`, `leakage` (`1 - recall`), `roi_area_frac`, `gt_area_frac`, `hull_mode`, `hull_clipped`, `zlib_bitmap_bytes`, `polygon_raw_bytes`, `polygon_zlib_bytes`, `runtime_ms`.
- `summary.csv`: Aggregate statistics (mean/median Dice, IoU, precision, recall, mean/p95/max leakage, compressed mask byte sizes, runtime).
- `hull_comparison.csv`: Side-by-side summary across `none`, `per_component`, and `global` when `--compare-hulls` is passed.
- `comparison_overlays/*.png`: Side-by-side 3-panel visual comparison (`none | per_component | global`) generated by `--compare-hulls` unless `--no-overlays` is set.
- `worst_failures.csv` & `worst_failures.txt`: Cases sorted by highest `leakage` (lowest recall).
- `overlays/*.png`: Predicted contour (green), ground-truth contour (cyan), and leaked/missed organ tissue (red tint).
- `timing_fullsize.csv`: Full-resolution runtime benchmark when `--timing-dir` is provided.

### Public Benchmark Datasets & Licenses

- **Montgomery County CXR Set (`138` PA scans, `4020x4892` / `4892x4020`, split `leftMask`/`rightMask`):** Released publicly for research by the U.S. National Library of Medicine (NLM) / NIH (*Jaeger et al., IEEE TMI 2014*).
- **Shenzhen Hospital CXR Set (`566` PA scans + binary lung masks from Mendeley `10.17632/8gf9vpkhgy`):** Released under **CC BY 4.0** (*Danilov et al.*).
- **Other whole-organ references (check per-dataset licenses):** JSRT (chest X-ray), NFBS / CC-359 (skull-stripped brain MRI), BraTS (`--brats-nonzero`).

---

## Observed Benchmark Results (`512x512`, `border_px=8`, `margin_px=2`)

| Pipeline / Backend | Dataset (`n`) | Mean Dice | Median Dice | Mean IoU | Precision | Recall | **Mean Leakage (`1 - Recall`)** | ROI Area Frac | Mean Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A (Classical LoG)** | Montgomery (`138`) | 0.8357 | 0.8642 | 0.7324 | 0.8447 | 0.8396 | **0.1604** | 0.2487 | **78.31 ms** |
| **Pipeline B (`torchxrayvision` PSPNet, CPU)** | Montgomery (`138`) | 0.8716 | 0.8740 | 0.7732 | 0.7928 | 0.9692 | **0.0308** | 0.3120 | 3797.79 ms |
| **Pipeline A (Classical LoG)** | Shenzhen (`566`) | 0.7592 | 0.7899 | 0.6263 | 0.7561 | 0.7830 | **0.2170** | 0.2575 | **163.66 ms** |
| **Pipeline B (`torchxrayvision` PSPNet, CPU)** | Shenzhen (`100`) | 0.8590 | 0.8609 | 0.7553 | 0.7743 | 0.9707 | **0.0293** | 0.2948 | 3283.39 ms |
| **Pipeline A (Classical LoG)** | Combined (`704`) | 0.7742 | 0.8066 | 0.6471 | 0.7735 | 0.7941 | **0.2059** | 0.2558 | **160.92 ms** |

- **Full-size timing (`5` Montgomery `4020x4892` scans, Pipeline A):** mean **`20.99 s`** (`20988.14 ms`, range `17.79 s`–`28.30 s` in `combined_a`; `27.76 s` in `montgomery_a`), vs `78–161 ms` at `512x512` (~130x–350x faster after resizing).
- **Cryptographic workload reduction:** Without hulling, Pipeline A isolates **~24.9%–25.8%** of pixels; default `hull="per_component"` covers **~32.2%–35.6%** while cutting diagnostic leakage nearly in half.

### Convex Hull Mode Comparison (`512x512`, Pipeline A, `border_px=8`, `margin_px=2`)

| Dataset (`n`) | Hull Mode | Mean Dice | Precision | Recall | **Mean Leakage (`1 - Recall`)** | **`p95` Leakage** | ROI Area Frac | Mean Runtime | `zlib` Bitmap (B) | Polygon Raw / `zlib` (B) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Montgomery (`138`) | `none` | 0.8576 | 0.8500 | 0.8702 | **0.1298** | 0.2712 | 0.2606 | 82.05 ms | 1990.4 | 10191.0 / 3350.7 |
| Montgomery (`138`) | **`per_component` (default)** | 0.8106 | 0.7146 | 0.9441 | **0.0559** | **0.1557** | 0.3379 | 81.76 ms | 985.3 | **487.7 / 255.4** |
| Montgomery (`138`) | `global` | 0.7215 | 0.5801 | 0.9598 | 0.0402 | 0.1076 | 0.4223 | 79.29 ms | 666.7 | 280.8 / 159.6 |
| Combined (`704`) | `none` | 0.8000 | 0.7759 | 0.8358 | **0.1642** | 0.3242 | 0.2728 | 85.27 ms | 2512.9 | 13092.3 / 4261.3 |
| Combined (`704`) | **`per_component` (default)** | 0.7403 | 0.6240 | 0.9302 | **0.0698** | **0.2029** | 0.3835 | 85.82 ms | 1002.4 | **469.0 / 247.4** |
| Combined (`704`) | `global` | 0.6756 | 0.5287 | 0.9516 | 0.0484 | 0.1452 | 0.4572 | 86.90 ms | 736.0 | 282.6 / 160.9 |

- **Why `per_component` + polygon storage + Tier-2 fixes:**
  - Without hulling, irregular contours inflate `zlib` bitmaps to `1990–2513 B` (exceeding the `2,016 B` 1-LSB budget of an `8 px` border frame at `512x512`).
  - Default `hull="per_component"` plus classical failure-mode hardening (corner-pixel gating, spine-column splitting of merged bilateral lungs, darkness-scored aligned lobe bridging, border-bridge breaking, and unilateral midline symmetry recovery) achieves **`94.4%` recall (`0.0559` mean leakage, `0.1557` p95)** on Montgomery and **`93.0%` recall (`0.0698` mean leakage, `0.2029` p95)** on Combined in **`82–86 ms`**, while storing `int32 (N, 2)` hull polygons in **`469–488 B` raw (`247–255 B` zlib)** without `global` hull's `42.2%–45.7%` spine over-encryption.

---

## ROI Policies

The package supports both organ-selective and organ-agnostic whole-body masking via `RoiConfig(roi_policy=..., modality=...)` and `roi_masks(img, cfg) -> {"organ", "body", "qa"}`:

| Policy | Modality | Threshold / Segmentation | Clean-up & Hull | Default `border_policy` | QA Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`organ` (default)** | X-ray (non-HU) | Existing classical LoG + zero-crossing contour tracking (untouched) | Per-component cleanup + `hull="per_component"`, `margin_px=2` | `"clear"` (`border_px=8` = `False`) | Returns empty mask if no organ found |
| **`organ`** | CT (HU) | Inside un-dilated body mask: `HU < -320` (`ct_lung_hu`), `clear_border`, keep 2 largest | Morphological close + fill holes, per-component hull if `solidity >= 0.80` (`hull_policy="auto"`), `margin_px=2` | `"clear"` (`border_px=8` = `False`) | `qa_failed_organ=True` if empty or body QA fails |
| **`body`** | CT (HU) | Smooth (`sigma=1.0`, keep HU), `HU > -500` (`ct_body_hu`) | Elliptical open (`r ~ 1% min(H, W)`), drop `< 0.5%` components (keep limbs + optional `remove_couch`), close + fill holes, per-component hull when `solidity >= 0.80` (`hull_policy="auto"`), `margin_px=2` | `"none"` (preserves border-touching body; logs `body_touches_border` & `border_pixel_frac`) | Fail-closed: returns full-image `True` mask + `qa_failed=True` if blank, empty, or area outside `[5%, 98%]` |
| **`body`** | X-ray / MRI (non-HU) | `[1st, 99.5th]` percentile scale, smooth (`sigma=1.0`), active exposure crop (excludes flat white shutters), corner-based polarity check, 3-class `threshold_multiotsu[0]` (Otsu fallback if outside `[5%, 98%]`) | Same morphological clean-up, solidity-gated hull (`solidity >= 0.80` skips splayed extremities like hands while closing torso cavities), and `margin_px=2` dilation | `"none"` | Fail-closed: returns full-image `True` mask + `qa_failed=True` if outside `[5%, 98%]` |

Run side-by-side comparison (`original | organ | body | body - organ` + CSV + `tests/chaos_tests.py::demo_encrypt` speedup):

```bash
python -m roi.compare --data data/combined_512/images --n 12
python -m roi.compare --data data/other_organs --n 12 --out results/other_organs_comparison --no-encrypt-bench
```

### Observed Comparison Metrics (`n = 12` CXRs in `results/roi_policy_comparison/` + `n = 12` Multi-Organ in `results/other_organs_comparison/`)

| Cohort (`n`) | Modality (`n`) | Policy | ROI Area Frac | Organ in Body | Solidity | Hull Inflation | Seg Runtime (ms) | `demo_encrypt` (ms) / Speed-up |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined CXR** | `xray` (`12`) | `organ` | `0.3732 ± 0.0608` | — | `0.9890 ± 0.0125` | `1.0113 ± 0.0133` | `108.64 ± 9.43` | `199.77 ± 33.69` (**`2.79x ± 0.43x`**) |
| **Combined CXR** | `xray` (`12`) | `body` | `0.8773 ± 0.0536` | **`1.0000 ± 0.0000`** | `0.9307 ± 0.0581` | `1.0581 ± 0.0551` | `44.05 ± 13.17` | `485.18 ± 78.23` (**`1.14x ± 0.16x`**) |
| **Multi-Organ** *(Thorax/Head/Pancreas/Spine CT)* | `ct` (`6`) | `organ` | `0.0623 ± 0.1059` | — | `0.5129 ± 0.2996` | `1.0328 ± 0.0412` | `53.50 ± 22.34` | — |
| **Multi-Organ** *(Thorax/Head/Pancreas/Spine CT)* | `ct` (`6`) | `body` | `0.5296 ± 0.1985` | **`1.0000 ± 0.0000`** | `0.9650 ± 0.0354` | `1.0377 ± 0.0398` | `47.66 ± 43.97` | — |
| **Multi-Organ** *(Abdomen/Shoulder MRI, Hand/Spine/Extremity/Chest XR)* | `xray`/MR (`6`) | `organ` | `0.1685 ± 0.1775` | — | `0.9965 ± 0.0057` | `1.0036 ± 0.0058` | `1380.60 ± 1070.04` | — |
| **Multi-Organ** *(Abdomen/Shoulder MRI, Hand/Spine/Extremity/Chest XR)* | `xray`/MR (`6`) | `body` | `0.5271 ± 0.2177` | `0.9695 ± 0.0529` | `0.7795 ± 0.1350` | `1.0524 ± 0.0671` | `361.45 ± 222.87` | — |

*(Full-image `demo_encrypt` baseline on the 12 `512x512` CXRs: `544.56 ± 48.71 ms`. Multi-organ sample set `data/other_organs/` combines `pydicom` clinical CT/MRI/CR DICOMs — Head CT, Pancreas/Abdomen CT, Thoracic/Spine CT, Abdomen MRI, Shoulder MRI, Extremity CR, Chest CR — plus public-domain thorax CT DICOM slices and Wikimedia Commons Hand/Lumbar Spine X-rays.)*

### Policy Notes & Edge Cases

1. **Why `body` uses 3-class multi-Otsu + `hull_policy="auto"` (`solidity >= 0.80`):** Two-class Otsu previously cut out dark lungs and muscle on CXRs/MRI (`organ_in_body = 0.7174 ± 0.2630`). Switching to 3-class `threshold_multiotsu[0]` preserves internal tissues so torso solidity rises above `0.80` (`0.931 ± 0.058` on CXRs, `0.965 ± 0.035` on CTs, keeping `organ_in_body = 1.0000`), while `solidity_hull_threshold = 0.80` prevents splayed extremities like hands (`solidity = 0.676`, `39.0%` area) from filling empty inter-finger air spaces (`--hull-policy always` overrides for cropped partial scans such as `mr_scan_1024`).
2. **Tightly framed scans & fail-closed QA:** Tightly cropped radiographs filling `> 98%` of the frame after hulling + dilation (e.g., `xr_chest_monochrome1.dcm` at `1955x1841`) intentionally trigger `qa_failed=True` under `body_qa_range=(0.05, 0.98)` and return the full-image mask.
3. **Body border overlap with steganography frame:** Default `border_policy="none"` keeps border-touching limbs/torsos encrypted (`border_pixel_frac` ~ `3.7%` on CXRs, `3.6%` on CTs), so future outer-border LSB steganography must avoid body edges or use an out-of-band sidecar.
4. **Non-lung scans under `roi_policy="organ"`:** The default `organ="lungs"` extractor targets lung cavities (`< -320 HU` on CT, bilateral dark thorax cavities on X-ray). On non-lung scans (head/pancreas CT sinuses/bowel gas, hand/shoulder MRI), `organ` selects unrelated air pockets or returns empty (`0%`), illustrating why non-lung modalities require `roi_policy="body"`.
5. **Implicit HU detection rule:** Under `modality="auto"`, inputs are classified as CT HU only when stored in signed/floating dtypes with negative values (`<= -100`); windowed 8/16-bit CT PNGs/JPGs take the percentile-normalized X-ray intensity branch.

---

## Post-Quantum Key Exchange (`pqc`)

Establish ML-KEM-512 / **768** *(default)* / 1024 session keys, HKDF-SHA256 domain-separated subkeys, HMAC-authenticated border headers (`1,145 B` embedded or `89 B` out-of-band), and Lyapunov-validated CSQM parameters:

```python
from pqc import establish_session, recover_session

session = establish_session(recipient_pub_key, param="ML-KEM-768", embed_ct=True)
recovered = recover_session(recipient_priv_key, session.header_bytes)
assert recovered.keys == session.keys and recovered.csqm == session.csqm
```

CLI:
```bash
python -m pqc keygen --param ML-KEM-768 --out-dir keys/
python -m pqc encapsulate --pub keys/recipient.pqpub --out header.bin
python -m pqc decapsulate --priv keys/recipient.pqkey --header header.bin
python -m pqc info --header header.bin --budget
python -m pqc bench --iters 20
```

See [docs/pqc_key_exchange.md](docs/pqc_key_exchange.md) for the full design, FIPS 203 parameter table, border capacity budget, CSQM Lyapunov validation, and threat model (including `kyber-py` non-constant-time and floating-point determinism caveats).

---

## Tests

```bash
.venv\Scripts\python.exe -m pytest -v
```

Includes:
- Whole-body & CT policy tests (`tests/test_roi_policies.py`): synthetic X-ray with corners specks + inverted polarity (`Dice > 0.95`), synthetic HU CT slice (torso + arms + couch + lungs, `remove_couch` off/on, `organ_in_body == 1.0`), border-touching telemetry + `border_policy`, solidity-gated hulling (`< 0.85`), blank-image fail-closed QA, determinism, and `roi.compare` multi-modality CLI.
- Post-quantum ML-KEM key exchange tests (`tests/test_pqc_*.py`): NIST ACVP FIPS 203 Known-Answer Vectors (`ML-KEM-512/768/1024`), input validation & implicit-rejection + MAC failure handling, HKDF transcript binding & redacted `__repr__`, header fuzzing & border budget checks, passphrase-protected keyfiles, 220-session CSQM Lyapunov validation (`@pytest.mark.slow`), keystream repeatability, CLI end-to-end tests, and optional `liboqs` interop.
- Synthetic ellipse-in-noise tests across `uint8`, `uint16`, `float32`, and both `cv2` / `skimage` contour backends (`Dice > 0.95`).
- Post-condition checks (`HxW` shape, `bool` dtype, `int32 (N, 2)` polygons, read-only & non-contiguous input immutability, zeroed `border_px` frame, blank-image handling).
- Convex hull & polygon checks (`none` / `per_component` / `global` concavity and connectivity behavior, `min_area` component filtering, border-clipping `UserWarning` emission, `polygons_to_mask` exact round-trip, `serialize_polygons` / `compress_mask_zlib`, and `--compare-hulls` CSV + comparison overlay export).
- Determinism verification.
- Organ strategy tests (`two_largest_dark_regions` including weak-diaphragm, white-border + `L`-marker, rib-split lobe bridging, unilateral opacity symmetry recovery, and merged-bilateral spine splitting; `inner_of_bone_ring`; `largest_outer`; custom registration).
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

1. **Severe pulmonary consolidation / pleural effusion (TB / pneumonia):** Dense bright opacities covering an entire lobe or hemithorax (e.g., `MCUCXR_0126_1`, `MCUCXR_0275_1`) reduce dark-vs-wall contrast, causing LoG edges to bisect the lung or miss the opacified base (increasing `leakage`).
2. **Weak diaphragmatic / cardiac boundaries & mediastinal bridges:** Low contrast between the lower lung base and subdiaphragmatic soft tissue can break fine-scale Marr-Hildreth zero-crossings; lung-scale LoG (`sigma >= 0.011 * min(H, W)`) bridges ribs cleanly, though narrow upper-mediastinal spaces (`MCUCXR_0282_1`) or adjacent gastric air bubbles (`MCUCXR_0001_0`) can occasionally merge or compete.
3. **Prominent ribs, clavicles, or pediatric / AP axillary skinfolds:** High-contrast pacemakers, sternotomy wires, or bright scapulae on supine/AP pediatric films (e.g., `CHNCXR_0075_0`) can create dark subcutaneous lateral skinfold grooves outside the ribcage that mimic bilateral dark regions.
4. **Scanned film borders & collimation strips:** White outer film borders or `"PA ERECT"` / `"L"` markers can skew naive global intensity peaks or enclose external air above the shoulders. Robust `[0.5, 98.5]` normalization and `_is_outer_corner_pocket` mitigate these, though unusually thick (`> 5%`) white borders or asymmetric framing can still trap external air pockets.
5. **Tightly cropped scans touching the `border_px` frame:** If a lung apex, costophrenic angle (`MCUCXR_0022_0`, `MCUCXR_0023_0`, `MCUCXR_0354_1`), or skull extends into the outer `border_px` pixels, clamping the frame to `False` creates unavoidable edge leakage by design of the steganography frame.
6. **Scale sensitivity (`log_sigma` & `margin_px` across resolutions):** Default `log_sigma` (`2.5`–`3.0`) and `margin_px` (`2`) are tuned for `512x512` inputs. While the lung-scale fallback scales with `min(H, W)`, running pixel-space fine-edge parameters unchanged on full-resolution `4020x4892` scans takes ~21–28s vs ~78–161ms at `512x512`.
