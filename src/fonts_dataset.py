"""Synthetic multi-font typography specimen renderer with realistic optical degradations.

Uses authentic system typefaces (Helvetica, Futura, Times New Roman, Georgia, Baskerville,
Palatino, Didot, Courier New, Menlo, AmericanTypewriter, MarkerFelt, Noteworthy, etc.)
split strictly into IN-DISTRIBUTION (train/val/test) and UNSEEN HOLDOUT TYPEFACES
to measure genuine typographic geometry learning vs. font memorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASSES = ["Serif", "Sans_Serif", "Monospace", "Display_Handwritten"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

FONT_CATALOG: dict[str, dict[str, list[str]]] = {
    "Serif": {
        "train": [
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Supplemental/Baskerville.ttc",
        ],
        "unseen": [
            "/System/Library/Fonts/Palatino.ttc",
            "/System/Library/Fonts/Supplemental/Didot.ttc",
        ],
    },
    "Sans_Serif": {
        "train": [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Avenir.ttc",
        ],
        "unseen": [
            "/System/Library/Fonts/Supplemental/Futura.ttc",
            "/System/Library/Fonts/Avenir Next.ttc",
        ],
    },
    "Monospace": {
        "train": [
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
        "unseen": [
            "/System/Library/Fonts/Courier.ttc",
            "/System/Library/Fonts/Supplemental/AmericanTypewriter.ttc",
        ],
    },
    "Display_Handwritten": {
        "train": [
            "/System/Library/Fonts/MarkerFelt.ttc",
            "/System/Library/Fonts/Supplemental/Copperplate.ttc",
        ],
        "unseen": [
            "/System/Library/Fonts/Noteworthy.ttc",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
        ],
    },
}

WORD_CORPUS = [
    "Typography", "Helvetica", "Monotype", "Baseline", "Kerning", "Ligature",
    "Ascender", "Descender", "Optical", "Geometry", "VisionAI", "Contrast",
    "Editorial", "Specimen", "Readability", "SerifFlow", "Rasterize", "Vector2D",
    "BrandType", "Headline", "Foundry", "GlyphSet", "Alignment", "StrokeLab",
    "Adaptive", "Precision", "Document", "Scanning", "Hamburge", "QuickFox",
    "DesignOps", "Crafted", "Typeface", "PrintLab", "NeuralCV", "PatternIQ",
]

Regime = Literal["clean", "mild_scan", "heavy_camera"]


@dataclass
class TypographySample:
    image: np.ndarray  # uint8 (H, W) grayscale, dark ink on light paper
    label: int
    class_name: str
    font_name: str
    regime: str


def available_fonts(split: Literal["train", "unseen"]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for cls in CLASSES:
        paths = [Path(p) for p in FONT_CATALOG[cls][split] if Path(p).exists()]
        if not paths:
            raise FileNotFoundError(f"No system fonts found for class={cls}, split={split}")
        found[cls] = paths
    return found


def render_word_crop(
    text: str,
    font_path: Path,
    rng: np.random.Generator,
    regime: Regime = "mild_scan",
    width: int = 192,
    height: int = 64,
) -> np.ndarray:
    """Render a word specimen with realistic print/camera optical degradations."""
    bg_val = int(rng.integers(236, 255))
    ink_val = int(rng.integers(8, 42))
    canvas = Image.new("L", (width, height), color=bg_val)
    draw = ImageDraw.Draw(canvas)

    font_size = int(rng.integers(24, 35))
    font = ImageFont.truetype(str(font_path), size=font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Fit inside crop cleanly if wide
    while tw > width - 16 and font_size > 16:
        font_size -= 2
        font = ImageFont.truetype(str(font_path), size=font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    max_dx = max(1, (width - tw) // 2)
    max_dy = max(1, (height - th) // 2)
    x = max(4, (width - tw) // 2 + int(rng.integers(-min(8, max_dx), min(8, max_dx) + 1)))
    y = max(2, (height - th) // 2 - bbox[1] + int(rng.integers(-min(4, max_dy), min(4, max_dy) + 1)))
    draw.text((x, y), text, fill=ink_val, font=font)

    img = np.array(canvas, dtype=np.float32)

    if regime == "mild_scan":
        angle = float(rng.uniform(-3.0, 3.0))
        M = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        img = cv2.warpAffine(img, M, (width, height), borderValue=float(bg_val))
        sigma = float(rng.uniform(0.35, 0.85))
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)
        img += rng.normal(0.0, 4.5, img.shape).astype(np.float32)
    elif regime == "heavy_camera":
        angle = float(rng.uniform(-7.0, 7.0))
        M = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, float(rng.uniform(0.94, 1.04)))
        img = cv2.warpAffine(img, M, (width, height), borderValue=float(bg_val))
        sigma = float(rng.uniform(0.95, 1.65))
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=sigma)
        # Illumination gradient across camera shot
        grad = np.linspace(float(rng.uniform(-18, 0)), float(rng.uniform(0, 18)), width, dtype=np.float32)
        img += grad[None, :]
        img += rng.normal(0.0, 10.5, img.shape).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def image_to_dual_channels(gray: np.ndarray) -> np.ndarray:
    """Convert uint8 (H, W) grayscale crop into float32 (2, H, W): [inverted_ink, sobel_edge]."""
    inv = 1.0 - (gray.astype(np.float32) / 255.0)
    gx = cv2.Sobel(inv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    max_mag = float(mag.max())
    if max_mag > 1e-6:
        mag = mag / max_mag
    return np.stack([inv, mag], axis=0).astype(np.float32)


def generate_typography_split(
    n_per_class: int,
    split: Literal["train", "unseen"],
    regimes: tuple[Regime, ...] = ("clean", "mild_scan", "heavy_camera"),
    seed: int = 42,
) -> list[TypographySample]:
    """Generate a balanced split of rendered typography crops across classes and optical regimes."""
    rng = np.random.default_rng(seed)
    fonts = available_fonts(split)
    samples: list[TypographySample] = []

    for cls in CLASSES:
        cls_fonts = fonts[cls]
        label = CLASS_TO_IDX[cls]
        for i in range(n_per_class):
            fpath = cls_fonts[i % len(cls_fonts)]
            word = WORD_CORPUS[int(rng.integers(0, len(WORD_CORPUS)))]
            if rng.random() < 0.35:
                word = word.lower()
            elif rng.random() < 0.25:
                word = word.upper()
            regime = regimes[i % len(regimes)]
            img = render_word_crop(word, fpath, rng, regime=regime)
            samples.append(
                TypographySample(
                    image=img,
                    label=label,
                    class_name=cls,
                    font_name=fpath.stem,
                    regime=regime,
                )
            )
    rng.shuffle(samples)
    return samples
