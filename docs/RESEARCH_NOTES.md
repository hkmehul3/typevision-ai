# First-Principles Research Notes — TypeVision-AI (Monotype AI & Vision)

## 1. Research Question & Hypothesis
Most toy font classifiers split random crops of the *same* fonts into train and test, which rewards **memorizing typeface templates** rather than learning **typographic geometry**.

`TypeVision-AI` evaluates three hypotheses from first principles:
1. **Unseen-Typeface Generalization:** If a model trains on `{Times New Roman, Georgia, Baskerville}` (Serif), `{Helvetica, HelveticaNeue, Avenir}` (Sans-Serif), `{Courier New, Menlo}` (Monospace), and `{MarkerFelt, Copperplate}` (Display/Handwritten), does it generalize *zero-shot* to completely held-out typefaces (`Palatino`, `Didot`, `Futura`, `Avenir Next`, `Courier`, `AmericanTypewriter`, `Noteworthy`, `Impact`)?
2. **Explicit Edge-Prior Ablation:** Does concatenating a normalized **Sobel gradient magnitude channel** alongside raw inverted ink pixels improve convergence and optical-blur robustness over raw pixels alone?
3. **Classical CV vs. End-to-End Representation Learning:** How far do 36 handcrafted OpenCV geometric descriptors (12-bin Sobel orientation histogram, Euclidean distance-transform stroke-width proxy, top/bottom serif-zone edge ratio, connected-component pitch CV) get compared to a compact ~115K-param Residual+SE CNN?

---

## 2. Architecture Decisions (`src/models.py`)
- **Why `TypeResNet-Mini` (~115K params) instead of a 25M-param ResNet-50?**
  - Fine-grained typographic cues (serif brackets, terminal angles, stroke contrast, fixed-pitch spacing) live at **high spatial frequencies** inside compact `64×192` word crops.
  - A 3×3 stride-1 stem preserves crisp glyph stroke edges before gradual downsampling (`stride=2` stages), unlike ImageNet stems (`7×7 stride-2 + MaxPool`) that destroy 1–2px serifs in layer 1.
- **Squeeze-and-Excitation (SE) Blocks:** Adaptively reweight spatial ink channels vs. high-frequency edge-magnitude channels depending on optical degradation (e.g., relying more on coarse stroke envelope under heavy defocus blur).
- **Dual Global Avg + Max Pooling:** Average pooling captures global rhythm/pitch and ink density across the word; max pooling preserves sharp localized cues (e.g., a single crisp serif foot or calligraphic flourish).

---

## 3. Classical CV Document Preprocessing & OCR Readiness (`src/ocr_pipeline.py`)
- **Coarse-to-Fine Projection-Profile Deskew:**
  - When text lines are horizontally aligned, summing ink pixels across rows produces sharp peaks (text lines) and deep valleys (inter-line whitespace), **maximizing horizontal projection variance**.
  - Rotating the binarized mask across `[-15°, +15°]` in `1°` steps followed by `0.1°` refinement recovers document skew accurately without requiring neural keypoint detectors.
- **Line & Glyph Segmentation:** Horizontal projection thresholding isolates text baselines, and 8-connected components extract character bounding boxes and **inter-character pitch CV** (directly separating fixed-pitch monospace from proportional designs).

---

## 4. Failure Modes & Next Research Directions
- **Slab-Serifs & Hybrid Typefaces (e.g., `AmericanTypewriter`):** Shares both fixed-pitch spacing (*Monospace*) and bracketed serifs (*Serif*), making it a natural stress case for unseen-typeface generalization.
- **Next Experiments to Discuss in Interviews:**
  - Metric learning (**ArcFace / Triplet Loss**) for fine-grained font retrieval across 10,000+ Monotype library typefaces (nearest-neighbor font search from a phone photo).
  - Self-supervised visual pretraining (**DINOv2 / MAE**) on unlabeled specimen crops for few-shot newly designed foundry typefaces.
  - Multi-task joint **OCR + Font Style + Weight/Italic/Optical-Size** prediction head.
