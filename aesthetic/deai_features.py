"""12-dim interpretable De-AI / anti-default visual feature extractor (pure CPU).

Single source of truth shared between:
- ``aesthetic/`` CLI and optional L2 v2 ranker (`aesthetic_ranker_v2.npz`)
- ``studio/`` interactive Figure Studio live meters
- ``colab/05_train_aesthetic_ranker_v2.ipynb``
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

TAB10_RGB = np.array(
    [
        [31, 119, 180],
        [255, 127, 14],
        [44, 160, 44],
        [214, 39, 40],
        [148, 103, 189],
        [140, 86, 75],
        [227, 119, 194],
        [127, 127, 127],
        [188, 189, 34],
        [23, 190, 207],
    ],
    dtype=np.float32,
)

DEAI_FEATURE_NAMES: List[str] = [
    "white_ratio",
    "gray_wash",
    "long_lines",
    "quad_diff",
    "edge_density",
    "peak_speckle",
    "accent_ratio",
    "med_sat",
    "luma_std",
    "tab10_hit",
    "dom_hues_norm",
    "aspect_ratio_scaled",
]


def _load_rgb_array(image_path: str | Path) -> np.ndarray:
    p = Path(image_path)
    raw = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if bgr is not None:
        if bgr.ndim == 2:
            return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        if bgr.shape[2] == 4:
            alpha = bgr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = bgr[:, :, 2::-1].astype(np.float32)
            return np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return np.asarray(bg.convert("RGB"), dtype=np.uint8)


def extract_deai_vector(rgb: np.ndarray) -> np.ndarray:
    """Return the exact 12-dim float32 De-AI feature vector used by ranker v2."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected RGB array with shape (H, W, 3)")
    if rgb.shape[2] > 3:
        rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    h, w = rgb.shape[:2]
    ar = float(w) / max(1.0, float(h))
    if max(h, w) > 960:
        sc = 960.0 / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    white_mask = (gray >= 0.96) & (sat <= 0.06)
    ink_mask = ~white_mask
    white_ratio = float(np.mean(white_mask))

    gray_wash = float(np.mean((gray > 0.80) & (gray < 0.96) & (sat < 0.08)))

    dark = (gray < 0.72).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, w // 10), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, h // 10)))
    long_lines = float(
        np.mean(
            cv2.bitwise_or(
                cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk),
                cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk),
            )
            > 0
        )
    )

    my, mx = max(1, h // 2), max(1, w // 2)
    qs = [
        float(np.mean(ink_mask[:my, :mx])),
        float(np.mean(ink_mask[:my, mx:])),
        float(np.mean(ink_mask[my:, :mx])),
        float(np.mean(ink_mask[my:, mx:])),
    ]
    quad_diff = max(
        abs((qs[0] + qs[2]) - (qs[1] + qs[3])) / 2.0,
        abs((qs[0] + qs[1]) - (qs[2] + qs[3])) / 2.0,
    )

    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 180)
    edge_density = float(np.mean(edges > 0))
    bin_ink = (gray < 0.85).astype(np.uint8)
    ncc, _, stats, cents = cv2.connectedComponentsWithStats(bin_ink, connectivity=8)
    smap = np.zeros((h, w), dtype=np.float32)
    for i in range(1, ncc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 2 <= area <= 110 and bw <= 28 and bh <= 22:
            cx, cy = int(round(cents[i, 0])), int(round(cents[i, 1]))
            if 0 <= cx < w and 0 <= cy < h:
                smap[cy, cx] = 1.0
    win = max(24, min(h, w) // 8)
    peak_speckle = float(np.max(cv2.boxFilter(smap, -1, (win, win), normalize=False))) / 200.0

    chroma = (sat >= 0.12) & (val >= 0.12) & ink_mask
    accent_ratio = float(np.mean((sat >= 0.45) & (val >= 0.25) & ink_mask))
    if np.sum(chroma) >= 40:
        med_sat = float(np.median(sat[chroma]))
        luma_std = float(np.std(gray[chroma]))
        pts = rgb[chroma].astype(np.float32)
        if len(pts) > 3000:
            pts = pts[:: max(1, len(pts) // 3000)]
        dists = np.min(np.linalg.norm(pts[:, None, :] - TAB10_RGB[None, :, :], axis=2), axis=1)
        tab10_hit = float(np.mean(dists < 18.0))
        hh, _ = np.histogram(hsv[:, :, 0][chroma], bins=12, range=(0.0, 180.0))
        dom_hues = float(np.sum((hh / max(1.0, float(hh.sum()))) >= 0.06)) / 12.0
    else:
        med_sat = luma_std = tab10_hit = dom_hues = 0.0

    return np.array(
        [
            white_ratio,
            gray_wash,
            long_lines,
            quad_diff,
            edge_density,
            peak_speckle,
            accent_ratio,
            med_sat,
            luma_std,
            tab10_hit,
            dom_hues,
            float(np.clip(ar / 2.5, 0.0, 1.5)),
        ],
        dtype=np.float32,
    )


TAB10_CHROMATIC_RGB = TAB10_RGB[[0, 1, 2, 3, 4, 5, 6, 8, 9]]  # exclude neutral gray #7f7f7f


def compute_tab10_tint_hit(rgb: np.ndarray, perp_tol: float = 12.0) -> float:
    """Detect both solid AND alpha-blended (on white) chromatic Matplotlib default tab10 fills.

    Computes perpendicular RGB distance from chromatic pixels to each segment
    from pure white (255, 255, 255) to the 9 chromatic TAB10 swatches (t in [0.18, 1.0]);
    neutral gray (#7f7f7f) is excluded so intentional focus-grey palettes are not flagged.
    Kept separate from `extract_deai_vector()` so `aesthetic_ranker_v2.npz`
    feature distributions remain 100% unchanged.
    """
    h, w = rgb.shape[:2]
    if max(h, w) > 960:
        sc = 960.0 / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    # Require meaningful chroma so muted neutral greys never trigger tab10 tint alarms
    mask = (sat >= 0.14) & (val >= 0.12) & ~((gray >= 0.96) & (sat <= 0.06))
    if np.sum(mask) < 40:
        return 0.0
    pts = rgb[mask].astype(np.float32)
    if len(pts) > 3000:
        pts = pts[:: max(1, len(pts) // 3000)]

    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    v = pts - white[None, :]  # (N, 3)
    d = TAB10_CHROMATIC_RGB - white[None, :]  # (9, 3)
    d_norm2 = np.sum(d * d, axis=1) + 1e-6  # (9,)
    t = np.clip((v @ d.T) / d_norm2[None, :], 0.18, 1.0)  # (N, 9)
    proj = t[:, :, None] * d[None, :, :]  # (N, 9, 3)
    dist = np.linalg.norm(v[:, None, :] - proj, axis=2)  # (N, 9)
    return float(np.mean(np.min(dist, axis=1) < perp_tol))


def extract_deai_dict(image_or_path: str | Path | np.ndarray, include_diagnostics: bool = False) -> Dict[str, float]:
    rgb = _load_rgb_array(image_or_path) if isinstance(image_or_path, (str, Path)) else image_or_path
    vec = extract_deai_vector(rgb)
    out = {name: round(float(val), 4) for name, val in zip(DEAI_FEATURE_NAMES, vec)}
    if include_diagnostics:
        out["tab10_tint_hit"] = round(compute_tab10_tint_hit(rgb), 4)
    return out
