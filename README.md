# RectifyOCR — Perspective-Corrected Document Scanner & Photometric OCR Enhancer

An end-to-end **Computer Vision** pipeline that transforms skewed, unevenly lit smartphone document photographs into flat, high-contrast scans and quantitatively benchmarks how classical enhancement methods reduce **Tesseract OCR Character Error Rate (CER)**.

---

## Key Benchmark Results

- **96.7% Corner Detection Accuracy** (`< 2%` diagonal error) and **0.955 Mean IoU** on the **ICDAR 2015 SmartDoc** benchmark (60 sampled frames).
- **50.7% Lower Corner Error on Cluttered Real-World Photos:** Multi-cue `robust` quadrilateral scoring improves Mean IoU from `0.518` to `0.712` and cuts mean corner error from `187.6 px` to `92.5 px` across 17 real-world captures.
- **Up to 96.6%–98.3% Relative CER Reduction:** Morphological background division (`shadow` / `shadow_otsu`) normalizes cast hand/object shadows, reducing CER from `0.1097` to `0.0037` on shadowed pages.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Phone Photo] --> B[Stage 1: Preprocessing<br/>Grayscale + Gaussian Blur]
    B --> C[Stage 2: Dual Boundary Detection<br/>Canny Edges + Otsu Region Mask]
    C --> D[Multi-Cue Quad Scoring<br/>TL, TR, BR, BL Ordering]
    D --> E[Stage 3: Homography Warping<br/>Bicubic Perspective Transform]
    E --> F[Stage 4: Illumination Enhancement<br/>Original / Global / Adaptive / CLAHE / Shadow]
    F --> G[Stage 5: Tesseract OCR & CER<br/>Levenshtein Edit Distance]
```

### Technical Highlights
1. **Dual-Strategy Boundary Detection (`src/detect.py`):**
   - `largest`: Classic Canny edge + morphological closing + largest 4-point contour baseline.
   - `robust`: Multi-cue scoring combining Canny edges and Otsu region masks across perimeter support, rectangularity, area fraction, border penalty, and inside/outside contrast.
2. **Planar Homography Rectification (`src/warp.py`):** Deterministic corner ordering (`TL`, `TR`, `BR`, `BL`), canonical aspect calculation, and `cv2.warpPerspective` with bicubic interpolation (`INTER_CUBIC`).
3. **Photometric Enhancement Suite (`src/enhance.py`):**
   - `original`: Rectified grayscale baseline
   - `global`: Otsu single-threshold binarization
   - `adaptive`: Gaussian-weighted adaptive thresholding (`31×31`, `C = 15`)
   - `clahe`: Contrast Limited Adaptive Histogram Equalization (`clipLimit = 2.0`, `8×8` grid)
   - `shadow`: Lambertian morphological closing background estimation + normalized division
   - `shadow_otsu`: Morphological shadow removal followed by global Otsu thresholding
4. **Quantitative OCR Evaluation (`src/ocr_eval.py`):** Runs Tesseract (`--psm 6`) across all enhancement modalities and computes Levenshtein Character Error Rate ($\text{CER} = (S + D + I) / N_{\text{ref}}$) against ground-truth text.
5. **Reproducibility:** All random operations and morphological kernels use a fixed seed (`42`).

---

## Experimental Benchmarks

### Corner Detection (SmartDoc 2015 vs. Real-World Captures)
| Dataset | Strategy | % Correct (`< 2%` diag) | Mean IoU | Mean Error (px) | Median Error (px) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SmartDoc 2015 (60 frames) | `largest` | 96.7% | 0.955 | 28.9 | 3.3 |
| SmartDoc 2015 (60 frames) | `robust` | **96.7%** | **0.955** | **28.9** | **3.3** |
| Real-World Photos (17 docs) | `largest` | 5.9% | 0.518 | 187.6 | 128.0 |
| Real-World Photos (17 docs) | `robust` | **11.8%** | **0.712** | **92.5** | **62.7** |

### Illumination & OCR CER Study (`page_01.txt`)
| Lighting Condition | Raw Photo CER | Warped Original CER | Best Method | Best Enhanced CER | Relative Error Reduction |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Tile (Cast Shadow) | 0.1097 | 0.0836 | `shadow` | **0.0037** | **-96.6%** |
| Window (Side Sunlight) | 0.0353 | 0.2714 | `shadow_otsu` | **0.0112** | **-68.3%** |
| Room (Ceiling Fluorescent) | 0.2491 | 0.2918 | `adaptive` | **0.0112** | **-95.5%** |
| Roof (Direct Sun) | 0.2491 | 0.5520 | `clahe` | **0.2398** | **-3.7%** |

---

## Tech Stack

- **Computer Vision & Image Processing:** Python 3.11, OpenCV (`opencv-python`), NumPy, scikit-image, Pillow
- **OCR & Evaluation:** Tesseract OCR (`pytesseract`), `python-Levenshtein`, Pandas, Matplotlib, tqdm
- **Interfaces:** CLI (`app/cli.py`), Interactive Web Dashboard (`app/streamlit_app.py`)

---

## Setup & Installation

### 1. Clone & Install Python Dependencies
```bash
git clone https://github.com/<your-username>/rectify-ocr.git
cd rectify-ocr
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Install Tesseract OCR
- **Windows:** Install from the [UB Mannheim Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki) and add it to `PATH`.
- **Ubuntu / Debian:** `sudo apt install tesseract-ocr`
- **Verify:** `tesseract --version`

---

## Usage

Run all commands from the project root with `.venv` active.

### Command-Line Interface (`app/cli.py`)
```bash
python -m app.cli data/raw/photo.jpg                 # Output -> results/scans/photo_scan.png
python -m app.cli data/raw --out results/scans        # Batch process a directory
python -m app.cli photo.jpg -m shadow_otsu            # Specify enhancement method
python -m app.cli photo.jpg --all --debug             # Save all 6 methods, comparison grid & boundary overlay
python -m app.cli photo.jpg --ocr                     # Print extracted Tesseract text
```
Available methods: `original`, `global`, `adaptive`, `clahe`, `shadow`, `shadow_otsu`.

### Interactive Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

### Run Benchmarks & Individual Stages
```bash
# OCR CER benchmark (uses data/ground_truth/mapping.csv -> writes to results/ocr/)
python -m src.ocr_eval

# SmartDoc & custom corner benchmarks
python -m src.eval_smartdoc
python -m src.eval_own_corners

# Run standalone pipeline stages
python -m src.detect photo.jpg
python -m src.warp photo.jpg
python -m src.enhance flat.png
```

---

## Repository Structure

```text
├── app/
│   ├── cli.py                     # Command-line scanning & batch processing tool
│   └── streamlit_app.py           # Interactive 3-stage Streamlit web dashboard
├── src/
│   ├── detect.py                  # Canny + Otsu multi-cue quadrilateral detection
│   ├── warp.py                    # Corner ordering & homography perspective warping
│   ├── enhance.py                 # 6-method enhancement & morphological shadow removal
│   ├── ocr_eval.py                # Tesseract OCR & Levenshtein CER benchmarking
│   ├── eval_smartdoc.py           # ICDAR 2015 SmartDoc corner evaluation
│   ├── eval_own_corners.py        # Self-captured dataset corner evaluation
│   └── pipeline.py                # End-to-end orchestration
├── scripts/
│   └── generate_results_report.py # Automated benchmark chart & report generation
├── data/
│   ├── ground_truth/              # Verified ground-truth .txt files & mapping.csv
│   └── samples/                   # Sample document images
├── docs/
│   └── DATA_CHECKLIST.md
├── results/                       # Generated metrics, charts, failure cases & summaries
└── requirements.txt
```

---

## Data Sources

- **ICDAR 2015 SmartDoc Benchmark** (Challenge 1 — Smartphone Document Capture, L3i Laboratory, University of La Rochelle)
- **Self-Captured Multi-Illumination Document Dataset** (see `docs/DATA_CHECKLIST.md`)
