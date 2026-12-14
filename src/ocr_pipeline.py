"""Classical Computer Vision OCR preprocessing, document deskewing & typographic feature descriptors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def otsu_binarize(gray: np.ndarray) -> np.ndarray:
    """Return binary foreground mask (255 = ink, 0 = background) via Gaussian denoise + Otsu."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh


def _rotate_binary(binary: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = binary.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Coarse-to-fine horizontal projection-profile variance maximization for document deskewing."""
    binary = otsu_binarize(gray)

    def score_angle(angle: float) -> float:
        rot = _rotate_binary(binary, angle)
        proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(proj))

    # Coarse sweep every 1.0 degree
    coarse_angles = np.linspace(-max_angle, max_angle, int(2 * max_angle) + 1)
    best_coarse = float(max(coarse_angles, key=score_angle))

    # Fine sweep every 0.1 degree around coarse peak
    fine_angles = np.linspace(best_coarse - 1.2, best_coarse + 1.2, 25)
    best_fine = float(max(fine_angles, key=score_angle))
    return round(best_fine, 2)


def deskew_image(gray: np.ndarray, max_angle: float = 15.0) -> tuple[np.ndarray, float]:
    """Estimate document skew and return (deskewed_gray, correction_angle_deg)."""
    angle = estimate_skew_angle(gray, max_angle=max_angle)
    h, w = gray.shape
    bg = float(np.percentile(gray, 95))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    corrected = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=bg)
    return corrected.astype(np.uint8), angle


def segment_text_lines_and_glyphs(gray: np.ndarray) -> dict[str, Any]:
    """Segment horizontal text lines and connected-component glyph bounding boxes."""
    binary = otsu_binarize(gray)
    h, w = binary.shape

    row_ink = (binary > 0).sum(axis=1)
    in_line = row_ink >= max(2, int(0.015 * w))
    lines: list[tuple[int, int]] = []
    start: int | None = None
    for y, active in enumerate(in_line):
        if active and start is None:
            start = y
        elif not active and start is not None:
            if y - start >= 6:
                lines.append((start, y))
            start = None
    if start is not None and h - start >= 6:
        lines.append((start, h))

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    glyph_boxes: list[tuple[int, int, int, int]] = []
    centers_x: list[float] = []
    for idx in range(1, num_labels):
        x, y, gw, gh, area = stats[idx]
        if area >= 10 and gh >= 5 and gw >= 2:
            glyph_boxes.append((int(x), int(y), int(gw), int(gh)))
            centers_x.append(float(centroids[idx][0]))

    # Sort glyph x-centers to measure pitch regularity (low CV -> Monospace)
    centers_x.sort()
    pitches = np.diff(centers_x) if len(centers_x) >= 3 else np.array([0.0])
    pitches = pitches[pitches > 2.0] if len(pitches) > 0 else np.array([0.0])
    pitch_cv = float(np.std(pitches) / (np.mean(pitches) + 1e-5)) if len(pitches) >= 2 else 0.0

    return {
        "line_count": len(lines),
        "lines": lines,
        "glyph_count": len(glyph_boxes),
        "glyph_boxes": glyph_boxes,
        "pitch_cv": round(pitch_cv, 4),
    }


def extract_classical_cv_features(gray: np.ndarray) -> np.ndarray:
    """Extract 36-D first-principles OpenCV typographic descriptors for classical CV baseline."""
    inv = 1.0 - (gray.astype(np.float32) / 255.0)
    binary = otsu_binarize(gray)
    h, w = gray.shape

    # 1. Sobel gradient orientation histogram (12 bins over [0, pi)) + edge stats
    gx = cv2.Sobel(inv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned orientation [0, pi)
    hist, _ = np.histogram(ang, bins=12, range=(0.0, np.pi), weights=mag)
    hist = hist / (hist.sum() + 1e-6)

    # 2. Stroke-width proxy via Euclidean distance transform on foreground ink
    dist = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 3)
    ink_dists = dist[binary > 0]
    if len(ink_dists) > 0:
        sw_mean = float(ink_dists.mean())
        sw_std = float(ink_dists.std())
        sw_p90 = float(np.percentile(ink_dists, 90))
        sw_cv = sw_std / (sw_mean + 1e-5)
    else:
        sw_mean = sw_std = sw_p90 = sw_cv = 0.0

    # 3. Horizontal/vertical edge energy & serif-zone (top/bottom 25% of text band) edge density
    horiz_energy = float(np.abs(gy).mean())
    vert_energy = float(np.abs(gx).mean())
    hv_ratio = horiz_energy / (vert_energy + 1e-5)

    row_ink = (binary > 0).sum(axis=1)
    active_rows = np.where(row_ink > 0)[0]
    if len(active_rows) >= 8:
        r0, r1 = int(active_rows[0]), int(active_rows[-1]) + 1
        band = mag[r0:r1, :]
        bh = band.shape[0]
        q = max(1, bh // 4)
        top_edge = float(band[:q, :].mean())
        mid_edge = float(band[q : bh - q, :].mean()) if bh > 2 * q else float(band.mean())
        bot_edge = float(band[bh - q :, :].mean())
        serif_zone_ratio = (top_edge + bot_edge) / (2.0 * mid_edge + 1e-5)
    else:
        top_edge = mid_edge = bot_edge = serif_zone_ratio = 0.0

    # 4. Connected-component geometry & pitch regularity (key signal for Monospace vs Proportional)
    seg = segment_text_lines_and_glyphs(gray)
    boxes = seg["glyph_boxes"]
    if boxes:
        widths = np.array([b[2] for b in boxes], dtype=np.float32)
        heights = np.array([b[3] for b in boxes], dtype=np.float32)
        aspects = widths / np.maximum(heights, 1.0)
        w_mean, w_cv = float(widths.mean()), float(widths.std() / (widths.mean() + 1e-5))
        h_mean, h_cv = float(heights.mean()), float(heights.std() / (heights.mean() + 1e-5))
        a_mean, a_std = float(aspects.mean()), float(aspects.std())
        glyph_density = float(len(boxes) / max(w / 20.0, 1.0))
    else:
        w_mean = w_cv = h_mean = h_cv = a_mean = a_std = glyph_density = 0.0

    # 5. Ink coverage & Laplacian sharpness + projection profile statistics
    ink_ratio = float((binary > 0).mean())
    lap_var = float(cv2.Laplacian(inv, cv2.CV_32F).var())
    v_proj = (binary > 0).mean(axis=0)
    h_proj = (binary > 0).mean(axis=1)
    v_zero_frac = float((v_proj == 0).mean())
    h_std = float(h_proj.std())
    v_std = float(v_proj.std())
    # Hu invariant moments (first 3 log-scaled)
    hu = cv2.HuMoments(cv2.moments(binary)).flatten()[:3]
    hu_log = [-np.sign(val) * np.log10(abs(val) + 1e-12) for val in hu]

    feats = np.concatenate(
        [
            hist.astype(np.float32),  # 12
            np.array(
                [
                    sw_mean, sw_std, sw_p90, sw_cv,
                    horiz_energy, vert_energy, hv_ratio,
                    top_edge, mid_edge, bot_edge, serif_zone_ratio,
                    w_mean, w_cv, h_mean, h_cv, a_mean, a_std,
                    glyph_density, seg["pitch_cv"],
                    ink_ratio, lap_var, v_zero_frac, h_std, v_std,
                ],
                dtype=np.float32,
            ),  # 24 -> total 36
        ]
    )
    # Append compact Hu moments? Keep exact 36-D clean descriptor vector
    _ = hu_log
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate_deskew_benchmark(n_docs: int = 36, seed: int = 42) -> dict[str, Any]:
    """Benchmark projection-profile skew angle recovery across rotated multi-line documents."""
    rng = np.random.default_rng(seed)
    font_path = Path("/System/Library/Fonts/Helvetica.ttc")
    font = ImageFont.truetype(str(font_path), size=20)
    true_angles = np.linspace(-13.5, 13.5, n_docs)
    abs_errors: list[float] = []
    line_recalls: list[int] = []

    sample_lines = [
        "Monotype Global Research Prototype",
        "Optical Skew Recovery & Line Segmentation",
        "Evaluating Classical Vision Geometry 2026",
        "Helvetica Futura Times New Roman Specimen",
    ]

    for true_angle in true_angles:
        w, h = 440, 220
        canvas = Image.new("L", (w, h), color=248)
        draw = ImageDraw.Draw(canvas)
        for idx, line in enumerate(sample_lines):
            draw.text((28, 36 + idx * 38), line, fill=18, font=font)

        arr = np.array(canvas, dtype=np.float32)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(true_angle), 1.0)
        tilted = cv2.warpAffine(arr, M, (w, h), borderValue=248.0)
        tilted += rng.normal(0.0, 5.0, tilted.shape).astype(np.float32)
        tilted_u8 = np.clip(tilted, 0, 255).astype(np.uint8)

        deskewed, correction = deskew_image(tilted_u8, max_angle=15.0)
        # Rotating by true_angle then correcting by -true_angle restores horizontal alignment
        err = abs(correction + float(true_angle))
        abs_errors.append(err)
        seg = segment_text_lines_and_glyphs(deskewed)
        line_recalls.append(1 if seg["line_count"] == len(sample_lines) else 0)

    return {
        "n_documents": n_docs,
        "angle_range_deg": [-13.5, 13.5],
        "mean_abs_angular_error_deg": round(float(np.mean(abs_errors)), 3),
        "median_abs_angular_error_deg": round(float(np.median(abs_errors)), 3),
        "max_abs_angular_error_deg": round(float(np.max(abs_errors)), 3),
        "exact_4line_segmentation_rate_pct": round(float(np.mean(line_recalls) * 100.0), 2),
    }
