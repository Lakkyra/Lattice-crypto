# Execution Steps: Single-Command ROI Extraction & Data Guide

Step-by-step setup and single-command workflow for extracting selective (**organ**) or fail-closed (**whole-body**) ROI masks, contours, polygons, and telemetry from any local medical image or direct HTTP/HTTPS image URL.

---

## Does It Still Have Leakage?

- **`--roi-policy body` (Whole-Body Fail-Closed Policy):** **0% interior chest/CT leakage** on tested cohorts (`organ_in_body = 1.0000 ± 0.0000` across 12 chest X-rays and 6 clinical CTs). 3-class multi-Otsu (`threshold_multiotsu[0]`) + `binary_fill_holes` + solidity-gated convex hulling (`hull_policy="auto"` @ `solidity >= 0.80`) keeps dark lungs and abdominal viscera sealed inside the torso while keeping splayed extremities tight (`xr_hand.jpg` drops to `39.0%` without marking inter-finger air). Use `--hull-policy always` on cropped partial-anatomy scans where holes touch the FOV edge, or `--hull-policy never` to strictly disable hulling everywhere.
- **`--roi-policy organ` (Organ-Only Selective Policy):** Carves only the target organ (e.g., both lungs). Because lung boundaries exclude surrounding heart/mediastinum/soft tissue and tightly track consolidated or border-clipped bases, mean lung contour leakage remains `0.0559` on Montgomery (`94.4%` recall) and `0.0698` on Combined (`93.0%` recall).

> **Rule of thumb:** Use `--roi-policy body` when working across arbitrary organs/modalities or when **nothing inside the body may remain unmasked**. Use `--roi-policy organ` when extracting lung-only ROIs on chest X-rays/CTs for maximum selective-encryption speed-up.

---

## 1. One-Time Environment Setup

Run from inside the `Lattice-crypto` repository directory:

```powershell
git clone https://github.com/Lakkyra/Lattice-crypto.git
cd Lattice-crypto
python -m uv sync --extra dev --locked
```

Verify the installation:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

*(On macOS/Linux replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.)*

---

## 2. Single-Command ROI Extraction from Any Image Link (URL or File)

`python -m roi.extract` accepts **either** a local file path (`.png`, `.jpg`, `.tif`, `.dcm`, `.nii.gz`) **or** a direct `http(s)://` image link via `--in`.

### A. From an Image URL — Whole-Body Policy (Works on Any Organ / Modality)

```powershell
.\.venv\Scripts\python.exe -m roi.extract --in "https://commons.wikimedia.org/wiki/Special:FilePath/X-ray_of_the_hand_of_an_8_year_old_male_-_case_1_-_dorsoplantar.jpg" --roi-policy body --out results\single_run\hand_mask.png --overlay results\single_run\hand_overlay.png --meta-out results\single_run\hand_meta.json
```

### B. From a Clinical Chest CT DICOM URL — Organ vs Body Policy

```powershell
# Whole-body ROI (torso + lungs, zero interior leakage):
.\.venv\Scripts\python.exe -m roi.extract --in "https://raw.githubusercontent.com/ipriyaaanshu/lung-cancer-detection/master/Sample%20CT%20Scan%20Data/034673134cbef5ea15ff9e0c8090500a.dcm" --roi-policy body --out results\single_run\ct_body_mask.png --overlay results\single_run\ct_body_overlay.png --meta-out results\single_run\ct_body_meta.json

# Lung-only CT ROI (inside body mask, HU < -320):
.\.venv\Scripts\python.exe -m roi.extract --in "https://raw.githubusercontent.com/ipriyaaanshu/lung-cancer-detection/master/Sample%20CT%20Scan%20Data/034673134cbef5ea15ff9e0c8090500a.dcm" --roi-policy organ --out results\single_run\ct_lung_mask.png --overlay results\single_run\ct_lung_overlay.png --meta-out results\single_run\ct_lung_meta.json
```

*(Add `--remove-couch` on CT scans to filter elongated scanner tables below the torso.)*

### C. From a Local Scan & Side-by-Side Comparison

```powershell
# Single local scan:
.\.venv\Scripts\python.exe -m roi.extract --in data\combined_512\images\MCUCXR_0015_0.png --roi-policy body --out results\single_run\cxr_body_mask.png --overlay results\single_run\cxr_body_overlay.png --meta-out results\single_run\cxr_body_meta.json

# Batch 4-panel comparison (Original | Organ | Body | Body - Organ) + CSV + demo_encrypt speed-up:
.\.venv\Scripts\python.exe -m roi.compare --data data\combined_512\images --n 12
```

---

## 3. Required ROI Data You Get Back

Each `--meta-out` JSON and stdout summary reports all downstream inputs needed by encryption & border steganography:

| Output / Field | Description |
| :--- | :--- |
| **`--out` (`mask.png`)** | Binary `HxW` mask (`0` = background, `255` = encrypted ROI region). |
| **`--overlay` (`overlay.png`)** | Grayscale scan with green ROI contours overlaid (auto-windowed `[-1000, +400]` HU for CT). |
| **`roi_fraction` / `roi_pixels`** | Exact masked fraction and pixel count to feed selective cipher workload estimates. |
| **`hull_polygon_count` & `hull_vertex_counts`** | Number of convex-hull components and vertex counts. |
| **`polygon_bytes_raw` / `polygon_bytes_zlib`** | Compact `int32 (N, 2)` polygon size in bytes (vs `bitmap_bytes_zlib`) for border LSB embedding (budget: `2,016 B` at `512x512`, `border_px=8`, 1 LSB/px). |
| **`solidity` & `hull_inflation`** | Pre-hull solidity (`area / hull_area`) and area expansion factor. |
| **`body_touches_border` & `border_pixel_frac`** | Whether the body mask touches the outer image boundary and fraction inside the `border_px` frame. |
| **`qa_failed` & `qa_reason`** | Fail-closed indicator (`True` -> returns full-image mask if blank, empty, or outside `[5%, 98%]`). |

In Python (for integration with `pqc` + encryption modules):

```python
import zlib
from roi import RoiConfig, roi_mask_with_polygons, roi_masks, serialize_polygons
from roi.io import load_grayscale

img = load_grayscale("scan.dcm")
cfg = RoiConfig(roi_policy="body", modality="auto")

mask, polygons = roi_mask_with_polygons(img, cfg)
payload_bytes = zlib.compress(serialize_polygons(polygons), level=9)
comparison = roi_masks(img)  # {"organ": mask_organ, "body": mask_body, "qa": {...}}
```

---

## 4. Where to Get Scans & Datasets

### 1. Official Chest X-Ray Benchmark Dataset (`704` scans + Ground-Truth Lung Masks)

Automatically downloads and prepares `512x512` Montgomery (`138` PA scans) and Shenzhen (`566` scans, CC BY 4.0) into `data/`:

```powershell
.\.venv\Scripts\python.exe scripts\setup_data.py
```

### 2. Built-in Clinical Multi-Organ DICOMs via `pydicom` (Offline / Local Testing)

`pydicom` bundles real anonymized clinical DICOMs across **Head CT, Abdomen/Pancreas CT, Spine/Thoracic CT, Abdomen MRI, Shoulder MRI, Chest CR, and Extremity CR** (`data/other_organs/`):

```powershell
.\.venv\Scripts\python.exe -c "import shutil, pydicom.data as pd; from pathlib import Path; dst = Path('data/other_organs'); dst.mkdir(parents=True, exist_ok=True); [shutil.copy2(pd.get_testdata_file(s), dst / d) for d, s in {'ct_head_512.dcm':'J2K_pixelrep_mismatch.dcm','ct_pancreas_512.dcm':'explicit_VR-UN.dcm','ct_small_128.dcm':'CT_small.dcm','mr_abdomen_484.dcm':'MR-SIEMENS-DICOM-WithOverlays.dcm','mr_scan_1024.dcm':'MR2_UNCI.dcm','xr_chest_monochrome1.dcm':'RG1_UNCI.dcm','xr_extremity_monochrome1.dcm':'RG3_UNCI.dcm'}.items() if pd.get_testdata_file(s)]"
```

### 3. Open Public Medical Image Archives (for Additional Organs & Modalities)

- **Wikimedia Commons Medical Categories** (`https://commons.wikimedia.org/wiki/Category:Medical_X-Ray_images` and `Category:Computed_tomography_images`): Direct image links using `https://commons.wikimedia.org/wiki/Special:FilePath/<FileName>` (e.g., Hand X-ray `X-ray_of_the_hand_of_an_8_year_old_male_-_case_1_-_dorsoplantar.jpg`, Lumbar Spine `AP_lumbar_xray.jpg`).
- **NCI Imaging Data Commons / Saga IT Public DICOM Catalog** (`https://saga-it.com/`): CC-BY licensed single `.dcm` slices and volumetric studies across CT, MRI, and X-Ray.
- **The Cancer Imaging Archive (TCIA)** (`https://www.tcia.at/`): Large clinical multi-organ CT/MRI DICOM cohorts (thorax, brain, liver, abdomen, pelvis).
- **NLM Open-i** (`https://openi.nlm.nih.gov/`): De-identified biomedical radiographs, CT, and MRI figures.
