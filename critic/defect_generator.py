"""Controlled defect synthesizer & amateur-matplotlib baseline generator for Critic training.

Creates realistic negative examples paired with verified CC-BY top-journal positive figures
across 6 concrete publication defect axes, so neural and VLM Critics learn true discriminative
ranking and actionable defect diagnosis (never trained on positives alone).
"""
from __future__ import annotations

import io
import random
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DEFECT_AXES = [
    "canvas_tinted_or_dark",
    "color_oversaturated_neon",
    "resolution_blurry_jpeg",
    "margin_clipped_border",
    "aspect_stretched_distortion",
    "contrast_washed_out",
]


def apply_controlled_defect(
    img: Image.Image,
    defect_type: str,
    rng: random.Random,
) -> Tuple[Image.Image, Dict[str, float], str]:
    """Return (corrupted_image, target_axis_scores_0_100, critique_rationale)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scores = {
        "canvas_cleanliness": 95.0,
        "color_restraint": 95.0,
        "resolution_crispness": 95.0,
        "margin_integrity": 95.0,
        "layout_geometry": 95.0,
        "overall_quality": 95.0,
    }

    if defect_type == "canvas_tinted_or_dark":
        arr = np.asarray(rgb, dtype=np.float32)
        mode = rng.choice(["gray_wash", "beige_wash", "dark_ui"])
        if mode == "dark_ui":
            # Invert near-white background to dark slate UI wash
            out = 255.0 - arr * 0.85
            rationale = "Dark-mode canvas violates pure #FFFFFF journal print standards. Set figure and axes facecolor to pure white (#FFFFFF) with dark charcoal text (#232B33)."
            scores["canvas_cleanliness"] = 25.0
        elif mode == "gray_wash":
            out = arr * np.array([0.86, 0.87, 0.89])
            rationale = "Gray tinted canvas background (like default seaborn darkgrid) reduces print contrast. Switch to pure flat #FFFFFF canvas with whisper-light horizontal gridlines."
            scores["canvas_cleanliness"] = 45.0
        else:
            out = arr * np.array([0.96, 0.92, 0.82])
            rationale = "Tinted beige/pastel canvas wash introduces visual clutter. Replace tinted background with pure flat white (#FFFFFF)."
            scores["canvas_cleanliness"] = 50.0
        corrupted = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        scores["overall_quality"] = 52.0
        return corrupted, scores, rationale

    if defect_type == "color_oversaturated_neon":
        factor = rng.uniform(2.6, 4.0)
        corrupted = ImageEnhance.Color(rgb).enhance(factor)
        # Optionally tint non-white slightly toward loud magenta/cyan/green
        arr = np.asarray(corrupted, dtype=np.float32)
        white = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
        shift = np.array(rng.choice([[1.15, 0.85, 1.25], [0.85, 1.25, 1.10], [1.25, 1.15, 0.75]]))
        arr[~white] = arr[~white] * shift
        corrupted = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        scores["color_restraint"] = 30.0
        scores["overall_quality"] = 55.0
        rationale = "Over-saturated neon/primary colors clash with publication standards (empirical top-journal saturation is 0.11–0.17). Replace with muted Nature-family or colorblind-safe Okabe–Ito palette."
        return corrupted, scores, rationale

    if defect_type == "resolution_blurry_jpeg":
        down_scale = rng.uniform(0.22, 0.34)
        small = rgb.resize((max(180, int(w * down_scale)), max(120, int(h * down_scale))), Image.Resampling.BILINEAR)
        small = small.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.7, 1.3)))
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=rng.randint(18, 32))
        corrupted = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        scores["resolution_crispness"] = 28.0
        scores["overall_quality"] = 48.0
        rationale = "Blurry low-resolution rendering with JPEG ringing artifacts obscures tick labels and fine markers. Re-render locally via vector Matplotlib/Seaborn at >= 300 DPI PNG + vector PDF."
        return corrupted, scores, rationale

    if defect_type == "margin_clipped_border":
        # Crop 8-14% off two margins so axes/titles/panel letters get cut right at the border
        cx0 = int(w * rng.uniform(0.06, 0.13))
        cy0 = int(h * rng.uniform(0.06, 0.13))
        cx1 = w - int(w * rng.uniform(0.04, 0.11))
        cy1 = h - int(h * rng.uniform(0.04, 0.11))
        corrupted = rgb.crop((cx0, cy0, max(cx0 + 100, cx1), max(cy0 + 100, cy1)))
        scores["margin_integrity"] = 30.0
        scores["overall_quality"] = 54.0
        rationale = "Outer axis labels, ticks, or panel annotations are clipped against the image boundary. Export with fig.savefig(..., bbox_inches='tight', pad_inches=0.08) and constrained_layout=True."
        return corrupted, scores, rationale

    if defect_type == "aspect_stretched_distortion":
        # Non-uniform stretch simulating missing ax.set_aspect('equal') / squashed layout
        if rng.random() < 0.5:
            nw, nh = int(w * rng.uniform(1.55, 2.0)), int(h * rng.uniform(0.55, 0.72))
        else:
            nw, nh = int(w * rng.uniform(0.55, 0.72)), int(h * rng.uniform(1.55, 2.0))
        corrupted = rgb.resize((max(300, min(1800, nw)), max(280, min(1800, nh))), Image.Resampling.BILINEAR)
        scores["layout_geometry"] = 32.0
        scores["overall_quality"] = 56.0
        rationale = "Severe aspect-ratio distortion stretches text, markers, and rounded box corners into ovals. Match figsize to the discipline aspect ratio and enforce ax.set_aspect('equal') on diagrams."
        return corrupted, scores, rationale

    if defect_type == "contrast_washed_out":
        corrupted = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.28, 0.45))
        corrupted = ImageEnhance.Brightness(corrupted).enhance(rng.uniform(1.12, 1.25))
        scores["resolution_crispness"] = 42.0
        scores["canvas_cleanliness"] = 68.0
        scores["overall_quality"] = 58.0
        rationale = "Washed-out low contrast makes axis spines, data markers, and labels illegible in print. Enforce crisp dark charcoal (#232B33) axes/typography and stronger figure-ground contrast."
        return corrupted, scores, rationale

    raise ValueError(f"Unknown defect_type: {defect_type}")
