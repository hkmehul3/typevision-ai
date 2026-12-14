#!/usr/bin/env python3
"""Run TypeVision-AI research ablation study:
1) Classical CV Baseline (36-D OpenCV/Sobel/Distance-Transform/Pitch descriptors + RBF-SVM)
2) PyTorch TypeResNet-Mini [1-ch Raw Pixels]
3) PyTorch TypeResNet-Mini [2-ch Raw Pixels + Sobel Edge Channel]

Evaluates:
- In-Distribution Test Accuracy & Macro-F1
- Zero-Shot Unseen-Typeface Generalization (Palatino, Didot, Futura, Avenir Next, AmericanTypewriter, Noteworthy, Impact)
- 3-Regime Optical Degradation Robustness (Clean -> Mild Scan -> Heavy Camera)
- Single-Image Inference Latency (ms) & OpenCV Document Deskew Recovery MAE (degrees)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.fonts_dataset import (
    CLASSES,
    TypographySample,
    generate_typography_split,
    image_to_dual_channels,
)
from src.models import TypeResNetMini
from src.ocr_pipeline import evaluate_deskew_benchmark, extract_classical_cv_features

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def select_device() -> torch.device:
    # Deterministic multi-threaded CPU avoids macOS sandbox Metal stalls while keeping latency reproducible
    return torch.device("cpu")


def samples_to_tensors(samples: list[TypographySample], channels: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    arr = np.stack([image_to_dual_channels(s.image)[:channels] for s in samples], axis=0)
    labels = np.array([s.label for s in samples], dtype=np.int64)
    return torch.from_numpy(arr), torch.from_numpy(labels)


def train_torch_model(
    train_samples: list[TypographySample],
    val_samples: list[TypographySample],
    in_channels: int,
    epochs: int = 16,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[TypeResNetMini, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device()

    X_tr, y_tr = samples_to_tensors(train_samples, channels=in_channels)
    X_va, y_va = samples_to_tensors(val_samples, channels=in_channels)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    model = TypeResNetMini(in_channels=in_channels, num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = 0.0
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            val_acc = float(accuracy_score(y_va.numpy(), preds))
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_secs = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(torch.device("cpu"))
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    return model, {"device": str(device), "train_seconds": train_secs, "params": int(params), "best_val_acc": round(best_val_acc, 4)}


def eval_torch_model(model: TypeResNetMini, samples: list[TypographySample], in_channels: int) -> dict:
    X, y = samples_to_tensors(samples, channels=in_channels)
    model.eval()
    with torch.no_grad():
        logits = model(X)
        preds = logits.argmax(dim=1).numpy()

    y_np = y.numpy()
    regime_acc: dict[str, float] = {}
    for regime in ("clean", "mild_scan", "heavy_camera"):
        idxs = [i for i, s in enumerate(samples) if s.regime == regime]
        if idxs:
            regime_acc[regime] = round(float(accuracy_score(y_np[idxs], preds[idxs])), 4)

    # Measure CPU single-image inference latency over 100 crops
    sample_x = X[:1]
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = model(sample_x)
    latency_ms = round((time.perf_counter() - t0) / 100.0 * 1000.0, 3)

    return {
        "accuracy": round(float(accuracy_score(y_np, preds)), 4),
        "macro_f1": round(float(f1_score(y_np, preds, average="macro")), 4),
        "by_regime_accuracy": regime_acc,
        "confusion_matrix": confusion_matrix(y_np, preds).tolist(),
        "cpu_latency_ms": latency_ms,
    }


def eval_classical_svm(
    train_samples: list[TypographySample],
    id_test: list[TypographySample],
    unseen_test: list[TypographySample],
) -> dict:
    t0 = time.perf_counter()
    X_tr = np.stack([extract_classical_cv_features(s.image) for s in train_samples], axis=0)
    y_tr = np.array([s.label for s in train_samples])

    clf = Pipeline([("scaler", StandardScaler()), ("svm", SVC(C=4.0, kernel="rbf", gamma="scale"))])
    clf.fit(X_tr, y_tr)
    train_secs = round(time.perf_counter() - t0, 2)

    def eval_split(split_samples: list[TypographySample]) -> dict:
        X = np.stack([extract_classical_cv_features(s.image) for s in split_samples], axis=0)
        y = np.array([s.label for s in split_samples])
        preds = clf.predict(X)
        regime_acc: dict[str, float] = {}
        for regime in ("clean", "mild_scan", "heavy_camera"):
            idxs = [i for i, s in enumerate(split_samples) if s.regime == regime]
            if idxs:
                regime_acc[regime] = round(float(accuracy_score(y[idxs], preds[idxs])), 4)
        return {
            "accuracy": round(float(accuracy_score(y, preds)), 4),
            "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
            "by_regime_accuracy": regime_acc,
            "confusion_matrix": confusion_matrix(y, preds).tolist(),
        }

    return {
        "train_seconds": train_secs,
        "feature_dim": int(X_tr.shape[1]),
        "in_distribution_test": eval_split(id_test),
        "unseen_typefaces_test": eval_split(unseen_test),
    }


def run_ablation_study(seed: int = 42) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating typography splits (in-distribution + unseen holdout typefaces)...", flush=True)
    train_samples = generate_typography_split(n_per_class=400, split="train", seed=seed)
    val_samples = generate_typography_split(n_per_class=100, split="train", seed=seed + 1)
    id_test = generate_typography_split(n_per_class=120, split="train", seed=seed + 2)
    unseen_test = generate_typography_split(n_per_class=120, split="unseen", seed=seed + 3)

    # 1. Classical CV Baseline
    print("[2/5] Training & evaluating Classical 36-D OpenCV + RBF-SVM baseline...", flush=True)
    classical_res = eval_classical_svm(train_samples, id_test, unseen_test)

    # 2. PyTorch Ablation A: 1-channel Raw Pixels
    print("[3/5] Training PyTorch TypeResNet-Mini [1-ch Raw Pixels]...", flush=True)
    cnn_1ch, meta_1ch = train_torch_model(train_samples, val_samples, in_channels=1, epochs=12, seed=seed)
    res_1ch = {
        **meta_1ch,
        "in_distribution_test": eval_torch_model(cnn_1ch, id_test, in_channels=1),
        "unseen_typefaces_test": eval_torch_model(cnn_1ch, unseen_test, in_channels=1),
    }

    # 3. PyTorch Full Model: 2-channel Pixels + Sobel Edge Magnitude
    print("[4/5] Training PyTorch TypeResNet-Mini [2-ch Pixels + Sobel Edge]...", flush=True)
    cnn_2ch, meta_2ch = train_torch_model(train_samples, val_samples, in_channels=2, epochs=12, seed=seed)
    res_2ch = {
        **meta_2ch,
        "in_distribution_test": eval_torch_model(cnn_2ch, id_test, in_channels=2),
        "unseen_typefaces_test": eval_torch_model(cnn_2ch, unseen_test, in_channels=2),
    }

    # Save best PyTorch checkpoint (2-channel dual-stream model)
    torch.save(
        {
            "model_state_dict": cnn_2ch.state_dict(),
            "in_channels": 2,
            "classes": CLASSES,
            "params": meta_2ch["params"],
        },
        MODELS_DIR / "typevision_resnet.pt",
    )

    # 4. OpenCV Document Deskew & Line-Segmentation Benchmark
    print("[5/5] Running OpenCV document deskew & line-segmentation benchmark...", flush=True)
    deskew_report = evaluate_deskew_benchmark(n_docs=36, seed=seed)

    ablation_summary = {
        "dataset": {
            "classes": CLASSES,
            "train_crops": len(train_samples),
            "val_crops": len(val_samples),
            "in_distribution_test_crops": len(id_test),
            "unseen_typeface_test_crops": len(unseen_test),
            "image_shape": [64, 192],
        },
        "models": {
            "Classical_CV_36D_SVM": classical_res,
            "TypeResNetMini_1ch_RawPixels": res_1ch,
            "TypeResNetMini_2ch_PixelsPlusSobel": res_2ch,
        },
        "ocr_deskew_benchmark": deskew_report,
    }

    (REPORTS_DIR / "ablation_benchmark.json").write_text(json.dumps(ablation_summary, indent=2))
    (REPORTS_DIR / "ocr_deskew_benchmark.json").write_text(json.dumps(deskew_report, indent=2))
    return ablation_summary


if __name__ == "__main__":
    summary = run_ablation_study()
    print(json.dumps(summary, indent=2))
