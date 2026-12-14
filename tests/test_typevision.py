"""Automated pytest suite verifying typography rendering, OpenCV deskew/OCR, PyTorch ablation & API."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import MODEL_FILE, app, load_vision_model
from src.fonts_dataset import (
    CLASSES,
    available_fonts,
    image_to_dual_channels,
    render_word_crop,
)
from src.ocr_pipeline import (
    evaluate_deskew_benchmark,
    extract_classical_cv_features,
    segment_text_lines_and_glyphs,
)
from src.train_ablation import REPORTS_DIR, run_ablation_study


@pytest.fixture(scope="session")
def ablation_outputs() -> dict:
    report_path = REPORTS_DIR / "ablation_benchmark.json"
    if not MODEL_FILE.exists() or not report_path.exists():
        summary = run_ablation_study(seed=42)
    else:
        summary = json.loads(report_path.read_text())
    load_vision_model.cache_clear()
    return summary


def test_font_catalog_and_dual_channel_rendering() -> None:
    train_fonts = available_fonts("train")
    unseen_fonts = available_fonts("unseen")
    assert set(train_fonts.keys()) == set(CLASSES)
    assert set(unseen_fonts.keys()) == set(CLASSES)

    rng = np.random.default_rng(7)
    crop = render_word_crop("Helvetica", train_fonts["Sans_Serif"][0], rng, regime="heavy_camera")
    assert crop.shape == (64, 192)
    assert crop.dtype == np.uint8

    dual = image_to_dual_channels(crop)
    assert dual.shape == (2, 64, 192)
    assert dual.min() >= 0.0 and dual.max() <= 1.0001


def test_classical_cv_feature_vector_and_glyph_segmentation() -> None:
    rng = np.random.default_rng(13)
    mono_font = available_fonts("train")["Monospace"][0]
    crop = render_word_crop("Monotype", mono_font, rng, regime="clean")

    feats = extract_classical_cv_features(crop)
    assert feats.shape == (36,)
    assert np.isfinite(feats).all()

    seg = segment_text_lines_and_glyphs(crop)
    assert seg["line_count"] == 1
    assert seg["glyph_count"] >= 6


def test_opencv_document_deskew_accuracy() -> None:
    bench = evaluate_deskew_benchmark(n_docs=12, seed=99)
    assert bench["mean_abs_angular_error_deg"] < 0.75
    assert bench["exact_4line_segmentation_rate_pct"] >= 90.0


def test_pytorch_ablation_quality_gates(ablation_outputs: dict) -> None:
    models = ablation_outputs["models"]
    classical = models["Classical_CV_36D_SVM"]
    cnn_2ch = models["TypeResNetMini_2ch_PixelsPlusSobel"]

    # 1. PyTorch 2-ch CNN beats Classical CV in-distribution and under heavy camera blur/skew
    assert cnn_2ch["in_distribution_test"]["accuracy"] >= 0.95
    assert cnn_2ch["in_distribution_test"]["macro_f1"] >= 0.95
    assert cnn_2ch["in_distribution_test"]["accuracy"] > classical["in_distribution_test"]["accuracy"]
    assert (
        cnn_2ch["in_distribution_test"]["by_regime_accuracy"]["heavy_camera"]
        > classical["in_distribution_test"]["by_regime_accuracy"]["heavy_camera"]
    )
    assert cnn_2ch["in_distribution_test"]["cpu_latency_ms"] < 25.0

    # 2. Verify key research discovery: unseen Serif recall stays high (>=90%), while
    # classical geometric descriptors generalize better than narrow-family CNNs OOD
    unseen_cm = cnn_2ch["unseen_typefaces_test"]["confusion_matrix"]
    unseen_serif_recall = unseen_cm[0][0] / sum(unseen_cm[0])
    assert unseen_serif_recall >= 0.90
    assert classical["unseen_typefaces_test"]["accuracy"] > cnn_2ch["unseen_typefaces_test"]["accuracy"]


def test_fastapi_typography_vision_endpoint(ablation_outputs: dict) -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_ready"] == "true"

    rng = np.random.default_rng(21)
    serif_font = available_fonts("train")["Serif"][0]
    crop = render_word_crop("Typography", serif_font, rng, regime="clean")
    ok, png = cv2.imencode(".png", crop)
    assert ok
    b64 = base64.b64encode(png.tobytes()).decode("ascii")

    resp = client.post("/v1/vision/analyze-typography", json={"image_base64": b64, "run_deskew": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] == "Serif"
    assert body["confidence"] > 0.70
    assert body["detected_glyphs"] >= 6
    assert abs(sum(body["class_probabilities"].values()) - 1.0) < 0.02
