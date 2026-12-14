"""FastAPI research prototype API for Typography Vision & OCR Preprocessing."""

from __future__ import annotations

import base64
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.fonts_dataset import CLASSES, image_to_dual_channels
from src.models import TypeResNetMini
from src.ocr_pipeline import deskew_image, segment_text_lines_and_glyphs
from src.train_ablation import MODELS_DIR

app = FastAPI(
    title="TypeVision-AI Research API",
    description="PyTorch TypeResNet-Mini typeface classification + OpenCV skew recovery & glyph segmentation.",
    version="1.0.0",
)

MODEL_FILE = MODELS_DIR / "typevision_resnet.pt"


class AnalyzeImageRequest(BaseModel):
    image_base64: str
    run_deskew: bool = True


class AnalyzeImageResponse(BaseModel):
    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    estimated_skew_deg: float
    detected_lines: int
    detected_glyphs: int
    pitch_cv: float
    inference_ms: float


@lru_cache(maxsize=1)
def load_vision_model(model_path: str = str(MODEL_FILE)) -> tuple[TypeResNetMini, list[str]]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint missing at {path}. Run `python src/train_ablation.py` first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TypeResNetMini(in_channels=int(ckpt["in_channels"]), num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, list(ckpt["classes"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_ready": str(MODEL_FILE.exists()).lower()}


@app.post("/v1/vision/analyze-typography", response_model=AnalyzeImageResponse)
def analyze_typography(req: AnalyzeImageRequest) -> AnalyzeImageResponse:
    try:
        model, classes = load_vision_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        raw_bytes = base64.b64decode(req.image_base64)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Unable to decode image payload")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64: {exc}") from exc

    t0 = time.perf_counter()
    if req.run_deskew:
        processed, angle = deskew_image(gray, max_angle=15.0)
    else:
        processed, angle = gray, 0.0

    seg = segment_text_lines_and_glyphs(processed)
    resized = cv2.resize(processed, (192, 64), interpolation=cv2.INTER_AREA)
    dual = image_to_dual_channels(resized)
    tensor = torch.from_numpy(dual).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()

    best_idx = int(np.argmax(probs))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return AnalyzeImageResponse(
        predicted_class=classes[best_idx],
        confidence=round(float(probs[best_idx]), 4),
        class_probabilities={c: round(float(p), 4) for c, p in zip(classes, probs)},
        estimated_skew_deg=float(angle),
        detected_lines=int(seg["line_count"]),
        detected_glyphs=int(seg["glyph_count"]),
        pitch_cv=float(seg["pitch_cv"]),
        inference_ms=elapsed_ms,
    )
