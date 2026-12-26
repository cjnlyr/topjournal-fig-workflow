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


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert uint16, float, or integer image arrays safely to uint8."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return np.clip(np.round(arr.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if clean.size > 0 and float(np.max(clean)) <= 1.0 + 1e-6 and float(np.min(clean)) >= -1e-6:
            clean = clean * 255.0
        return np.clip(np.round(clean), 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _decode_bgr_to_rgb_uint8(bgr: np.ndarray) -> np.ndarray:
    """Convert decoded OpenCV image (2D/BGR/BGRA, uint8/uint16) to uint8 RGB."""
    if bgr.ndim == 2:
        return cv2.cvtColor(_normalize_to_uint8(bgr), cv2.COLOR_GRAY2RGB)
    if bgr.ndim == 3 and bgr.shape[2] == 1:
        return cv2.cvtColor(_normalize_to_uint8(bgr[:, :, 0]), cv2.COLOR_GRAY2RGB)
    if bgr.ndim == 3 and bgr.shape[2] == 2:
        g_norm = _normalize_to_uint8(bgr[:, :, 0:1]).astype(np.float32)
        a_denom = 65535.0 if bgr.dtype == np.uint16 else 255.0
        a_norm = np.clip(bgr[:, :, 1:2].astype(np.float32) / a_denom, 0.0, 1.0)
        comp = np.clip(np.round(g_norm * a_norm + 255.0 * (1.0 - a_norm)), 0, 255).astype(np.uint8)
        return np.repeat(comp, 3, axis=2)
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        alpha_denom = 65535.0 if bgr.dtype == np.uint16 else (1.0 if np.issubdtype(bgr.dtype, np.floating) and float(np.nanmax(bgr[:, :, 3])) <= 1.0 + 1e-6 else 255.0)
        alpha = np.clip(np.nan_to_num(bgr[:, :, 3:4].astype(np.float32), nan=1.0) / alpha_denom, 0.0, 1.0)
        rgb = _normalize_to_uint8(bgr[:, :, 2::-1]).astype(np.float32)
        return np.clip(np.round(rgb * alpha + 255.0 * (1.0 - alpha)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(_normalize_to_uint8(bgr[:, :, :3]), cv2.COLOR_BGR2RGB)


def _safe_quad_diff(ink_mask: np.ndarray) -> float:
    """Compute max left/right or top/bottom ink imbalance without empty-slice NaNs."""
    h, w = ink_mask.shape[:2]
    lr_diff = 0.0
    tb_diff = 0.0
    if h >= 2 and w >= 2:
        my, mx = h // 2, w // 2
        q0 = float(np.mean(ink_mask[:my, :mx]))
        q1 = float(np.mean(ink_mask[:my, mx:]))
        q2 = float(np.mean(ink_mask[my:, :mx]))
        q3 = float(np.mean(ink_mask[my:, mx:]))
        lr_diff = abs((q0 + q2) - (q1 + q3)) / 2.0
        tb_diff = abs((q0 + q1) - (q2 + q3)) / 2.0
    elif w >= 2:
        mx = w // 2
        lr_diff = abs(float(np.mean(ink_mask[:, :mx])) - float(np.mean(ink_mask[:, mx:])))
    elif h >= 2:
        my = h // 2
        tb_diff = abs(float(np.mean(ink_mask[:my, :])) - float(np.mean(ink_mask[my:, :])))
    return max(lr_diff, tb_diff)


def _load_rgb_array(image_path: str | Path) -> np.ndarray:
    p = Path(image_path)
    raw = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if bgr is not None:
        return _decode_bgr_to_rgb_uint8(bgr)
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return np.asarray(bg.convert("RGB"), dtype=np.uint8)


def extract_deai_vector(rgb: np.ndarray) -> np.ndarray:
    """Return the exact 12-dim float32 De-AI feature vector used by ranker v2."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("Expected non-empty RGB array with shape (H, W, 3)")
    if rgb.shape[2] > 3:
        rgb = rgb[:, :, :3]
    rgb = _normalize_to_uint8(rgb)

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

    quad_diff = _safe_quad_diff(ink_mask)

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
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        return 0.0
    rgb = _normalize_to_uint8(rgb[:, :, :3])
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


def compute_box_soup_metrics(rgb: np.ndarray) -> Dict[str, float]:
    """Diagnostic detector for uniform 'equal-box soup' schematics vs. shape-for-box layouts.

    Measures large dark-outlined rectangular boxes via contour approximation. Kept separate from
    `extract_deai_vector()` so `aesthetic_ranker_v2.npz` feature distributions remain unchanged.
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] < 32 or rgb.shape[1] < 32:
        return {"rect_box_count": 0.0, "rect_area_cv": 0.0, "non_rect_shape_ratio": 0.0, "box_soup_risk": 0.0}
    rgb = _normalize_to_uint8(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    if max(h, w) > 960:
        sc = 960.0 / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    canvas_area = float(h * w)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Detect crisp dark-stroked shapes (typical architecture outlines)
    edges = cv2.Canny(gray, 60, 160)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rect_areas: List[float] = []
    non_rect = 0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        frac = area / canvas_area
        if frac < 0.012 or frac > 0.45:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 24 or bh < 18:
            continue
        extent = area / max(1.0, float(bw * bh))
        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) in (4, 5, 6, 7, 8) and extent >= 0.84:
            # Exclude wide thin horizontal bars (e.g. full-width legend containers) only if extreme aspect
            if max(bw, bh) / max(1.0, min(bw, bh)) <= 6.5:
                rect_areas.append(frac)
        else:
            non_rect += 1

    total = len(rect_areas) + non_rect
    n_rect = len(rect_areas)
    area_cv = float(np.std(rect_areas) / max(1e-6, float(np.mean(rect_areas)))) if n_rect >= 2 else 0.0
    non_rect_ratio = float(non_rect) / max(1.0, float(total)) if total > 0 else 0.0
    # High risk when >= 4 nearly equal-sized framed rectangles dominate without shape diversity
    if n_rect >= 5 and area_cv < 0.16 and non_rect_ratio < 0.35:
        risk = 1.0
    elif n_rect >= 4 and area_cv < 0.22 and non_rect_ratio < 0.45:
        risk = round(float(np.clip(0.55 + (0.22 - area_cv) * 1.8, 0.5, 0.95)), 4)
    else:
        risk = round(float(np.clip((n_rect - 3) * 0.10 * (1.0 - non_rect_ratio), 0.0, 0.45)), 4)
    return {
        "rect_box_count": float(n_rect),
        "rect_area_cv": round(area_cv, 4),
        "non_rect_shape_ratio": round(non_rect_ratio, 4),
        "box_soup_risk": round(risk, 4),
    }


def extract_deai_dict(image_or_path: str | Path | np.ndarray, include_diagnostics: bool = False) -> Dict[str, float]:
    rgb = _load_rgb_array(image_or_path) if isinstance(image_or_path, (str, Path)) else image_or_path
    vec = extract_deai_vector(rgb)
    out = {name: round(float(val), 4) for name, val in zip(DEAI_FEATURE_NAMES, vec)}
    if include_diagnostics:
        out["tab10_tint_hit"] = round(compute_tab10_tint_hit(rgb), 4)
        out.update(compute_box_soup_metrics(rgb))
    return out
