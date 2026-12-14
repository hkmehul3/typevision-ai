# TypeVision-AI — Typography Computer Vision, OCR Deskew & PyTorch Ablation Prototype

A first-principles **AI & Computer Vision research prototype** exploring **typeface style classification**, **unseen-typeface zero-shot generalization**, **optical degradation robustness** (blur, tilt, uneven illumination, sensor noise), and **OpenCV OCR preprocessing** (projection-profile skew recovery + glyph segmentation).

---

## Research Motivation & Experimental Design

Standard font classifiers split crops of the *same* font families across train and test, rewarding template memorization rather than true typographic geometry understanding. `TypeVision-AI` tests three hypotheses over real system typefaces:

- **In-Distribution Typefaces (Train / Val / Test):**
  - `Serif`: Times New Roman, Georgia, Baskerville
  - `Sans_Serif`: Helvetica, Helvetica Neue, Avenir
  - `Monospace`: Courier New, Menlo
  - `Display_Handwritten`: Marker Felt, Copperplate
- **Zero-Shot Unseen Holdout Typefaces (Never Seen in Training):**
  - `Serif`: Palatino, Didot
  - `Sans_Serif`: Futura, Avenir Next
  - `Monospace`: Courier, American Typewriter *(slab-serif fixed-pitch hybrid)*
  - `Display_Handwritten`: Noteworthy, Impact
- **3 Optical Degradation Regimes:** `Clean` (studio render), `Mild Scan` (`±3°` tilt, mild Gaussian blur & noise), and `Heavy Camera` (`±7°` tilt, defocus blur, uneven lighting gradient, high sensor noise).

---

## Verified Empirical Results (`reports/ablation_benchmark.json`)

### 1. Three-Model Ablation Study (`1,600` train / `400` val / `480` in-dist test / `480` unseen-typeface test)

| Model | Params / Dim | In-Dist Acc | In-Dist Macro-F1 | Heavy Camera Acc | Unseen-Typeface Acc | CPU Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TypeResNet-Mini (2-ch: Pixels + Sobel Edge)** | `240,276` | **97.71%** *(99.25% val)* | **0.9769** | **96.88%** | 47.71% *(97.5% Serif)* | **1.25 ms** |
| **TypeResNet-Mini (1-ch: Raw Pixels)** | `240,060` | 97.50% | 0.9748 | **96.88%** | 49.38% *(98.3% Serif)* | **1.22 ms** |
| **Classical CV (36-D OpenCV + RBF-SVM)** | `36-D` | 96.04% | 0.9601 | 93.13% | **60.00%** *(+12.3 pp OOD)* | — |

### 2. Key First-Principles Research Findings
1. **Optical Blur Robustness (`+3.75 pp`):** Under heavy camera degradation (`±7°` tilt, defocus blur, lighting gradient, sensor noise), PyTorch `TypeResNet-Mini` holds **`96.88%`** accuracy vs. `93.13%` for Classical CV, running in **`1.25 ms/crop`** on CPU.
2. **Domain-Shift Overfitting vs. Geometric Priors (`+12.3 pp` OOD):** While CNNs generalize cleanly to unseen Serifs (`Palatino`, `Didot`: **`97.5%` recall**), training on only 2–3 families per class causes CNNs to overfit to family-specific textures (`Futura` geometric capitals misclassified as `Display`; `AmericanTypewriter` slab-serif monospace confused with proportional fonts). Meanwhile, **explicit 36-D geometric CV descriptors** (12-bin Sobel orientation histogram, Euclidean distance-transform stroke width, serif-zone edge ratio, connected-component pitch CV) beat both CNNs by **`+10.6 to +12.3 pp`** on unseen typefaces (`60.0%` vs. `47.7%`) — directly motivating **hybrid CNN + geometric feature fusion** and wider foundry diversity for real-world font-recognition systems.

### 3. OpenCV OCR Document Deskew & Line-Segmentation Benchmark (`reports/ocr_deskew_benchmark.json`)

| Metric (`36` noisy documents rotated across `[-13.5°, +13.5°]`) | Measured Result |
| --- | ---: |
| **Mean Absolute Angular Error (MAE)** | **`0.024°`** |
| **Median Absolute Angular Error** | **`0.029°`** |
| **Max Absolute Angular Error** | **`0.057°`** |
| **Exact 4-Line Segmentation Rate** | **`100.0%` (`36/36`)** |

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full 3-model PyTorch + OpenCV ablation study & deskew benchmark
PYTHONPATH=. python src/train_ablation.py

# 2. Run automated pytest verification suite (5/5 passing)
PYTHONPATH=. pytest -v

# 3. Launch real-time FastAPI typography vision prototype
PYTHONPATH=. uvicorn src.api:app --reload --port 8000
```

See [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md) for architecture rationale, failure-mode analysis, and next-step experiments (ArcFace metric learning for 10K+ font retrieval & DINOv2 pretraining).
