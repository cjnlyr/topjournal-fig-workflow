"""Explainable 5-axis pure-CPU Aesthetic & Composition Scorer (0-10 scale).

Architectural isolation contract:
- Evaluates *visual craft and composition* on images that have already passed
  (or are evaluated separately from) the ``critic/`` compliance gate.
- Never imports from ``critic/`` and never emits PASS/FAIL compliance verdicts.
- Design axes synthesize published visualization principles:
  Claus Wilke (Fundamentals of Data Visualization),
  Nicolas P. Rougier (Scientific Visualization: Python & Matplotlib),
  Bang Wong (Nature Methods Points of View), and Our World in Data direct-labeling style.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

DEFAULT_WEIGHTS: Dict[str, float] = {
    "visual_balance": 0.22,
    "data_ink_restraint": 0.22,
    "type_hierarchy": 0.22,
    "palette_harmony": 0.18,
    "narrative_richness": 0.16,
}

SCHEMA_VERSION = "aesthetic_l1_v1"


def _clamp10(value: float) -> float:
    return float(np.clip(value, 0.0, 10.0))


def _load_rgb(path: Path) -> np.ndarray:
    """Load an image as uint8 RGB safely on Windows Unicode paths."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if bgr is not None:
        if bgr.ndim == 2:
            return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        if bgr.shape[2] == 4:
            # Composite alpha on pure white so transparent charts measure cleanly
            alpha = bgr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = bgr[:, :, 2::-1].astype(np.float32)
            composited = rgb * alpha + 255.0 * (1.0 - alpha)
            return np.clip(composited, 0, 255).astype(np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Pillow fallback (e.g. WebP variants)
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return np.asarray(bg.convert("RGB"), dtype=np.uint8)


def _resize_for_analysis(rgb: np.ndarray, max_dim: int = 960) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb
    scale = max_dim / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _score_band(score: float) -> str:
    if score >= 8.0:
        return "exemplary"
    if score >= 6.8:
        return "polished"
    if score >= 5.2:
        return "standard"
    return "needs_polish"


def _compute_axes(rgb_full: np.ndarray) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float], List[str]]:
    orig_h, orig_w = rgb_full.shape[:2]
    ar = float(orig_w) / max(1.0, float(orig_h))

    rgb = _resize_for_analysis(rgb_full, max_dim=960)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    hue = hsv[:, :, 0]  # 0..179

    # White background & active ink masks
    white_mask = (gray >= 0.96) & (sat <= 0.06)
    white_ratio = float(np.mean(white_mask))
    ink_mask = ~white_mask
    ink_ratio = float(np.mean(ink_mask))

    # 1. visual_balance: whitespace sweet spot + clean margins + quadrant balance
    # Note: clean filled stacked-area / choropleth figures can have ~42% white canvas
    # while remaining airy and readable.
    if 0.45 <= white_ratio <= 0.90:
        ws_score = 10.0
    elif white_ratio < 0.45:
        ws_score = max(1.5, 10.0 - (0.45 - white_ratio) * 20.0)
    else:
        ws_score = max(3.5, 10.0 - (white_ratio - 0.90) * 55.0)

    border = max(2, int(round(min(h, w) * 0.02)))
    frame_mask = np.zeros((h, w), dtype=bool)
    frame_mask[:border, :] = True
    frame_mask[-border:, :] = True
    frame_mask[:, :border] = True
    frame_mask[:, -border:] = True
    frame_ink = float(np.mean(ink_mask[frame_mask]))
    margin_penalty = max(0.0, (frame_ink - 0.04) * 14.0)

    mid_y, mid_x = max(1, h // 2), max(1, w // 2)
    q_densities = [
        float(np.mean(ink_mask[:mid_y, :mid_x])),
        float(np.mean(ink_mask[:mid_y, mid_x:])),
        float(np.mean(ink_mask[mid_y:, :mid_x])),
        float(np.mean(ink_mask[mid_y:, mid_x:])),
    ]
    lr_diff = abs((q_densities[0] + q_densities[2]) - (q_densities[1] + q_densities[3])) / 2.0
    tb_diff = abs((q_densities[0] + q_densities[1]) - (q_densities[2] + q_densities[3])) / 2.0
    imbalance = max(lr_diff, tb_diff)
    balance_penalty = max(0.0, (imbalance - 0.14) * 14.0)
    visual_balance = _clamp10(ws_score - min(3.5, margin_penalty) - min(2.5, balance_penalty))

    vb_note = (
        f"Whitespace={white_ratio*100:.1f}%, frame_ink={frame_ink*100:.1f}%, "
        f"quadrant_diff={imbalance:.2f}"
    )

    # 2. data_ink_restraint: crisp white canvas, low grid/frame clutter, clear ink contrast
    bg_luma = float(np.percentile(gray, 90))
    bg_score = 10.0 if bg_luma >= 0.97 else max(2.0, 10.0 - (0.97 - bg_luma) * 35.0)

    # Detect axis-aligned long DARK lines (excessive heavy grid/box ink)
    dark_mask = (gray < 0.72).astype(np.uint8)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, w // 10), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, h // 10)))
    long_lines = cv2.bitwise_or(
        cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, h_kernel),
        cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, v_kernel),
    )
    line_ratio = float(np.mean(long_lines > 0))
    grid_penalty = max(0.0, (line_ratio - 0.030) * 32.0)

    # Uncolored/neutral light-gray wash (exclude saturated pastel data fills!)
    tinted_bg = float(np.mean((gray > 0.80) & (gray < 0.96) & (sat < 0.08)))
    wash_penalty = max(0.0, (tinted_bg - 0.20) * 10.0)

    ink_p05 = float(np.percentile(gray, 5)) if np.any(ink_mask) else 1.0
    contrast_penalty = max(0.0, (ink_p05 - 0.35) * 8.0)
    data_ink_restraint = _clamp10(
        bg_score - min(3.5, grid_penalty) - min(2.5, wash_penalty) - min(2.0, contrast_penalty)
    )
    di_note = (
        f"bg_p90={bg_luma:.2f}, long_line_ratio={line_ratio*100:.2f}%, "
        f"gray_wash={tinted_bg*100:.1f}%, ink_p05={ink_p05:.2f}"
    )

    # 3. type_hierarchy: readability + local micro-crowding & speckle label clusters
    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 180)
    edge_density = float(np.mean(edges > 0))

    # Measure micro-crowding on an 8x8 grid using edge density hotspots
    gh, gw = 8, 8
    cell_edges: List[float] = []
    for r in range(gh):
        r0, r1 = int(r * h / gh), max(int(r * h / gh) + 1, int((r + 1) * h / gh))
        for c in range(gw):
            c0, c1 = int(c * w / gw), max(int(c * w / gw) + 1, int((c + 1) * w / gw))
            cell_edges.append(float(np.mean(edges[r0:r1, c0:c1] > 0)))
    cell_edges_arr = np.asarray(cell_edges, dtype=np.float32)
    crowded_cells = float(np.mean(cell_edges_arr > 0.14))
    peak_crowd = float(np.percentile(cell_edges_arr, 95))

    # Connected-component speckle density catches clustered overlapping scatter labels
    # (e.g. crowded small-text country labels on clean white backgrounds).
    bin_ink = (gray < 0.85).astype(np.uint8)
    num_cc, _, stats, centroids = cv2.connectedComponentsWithStats(bin_ink, connectivity=8)
    small_mask = np.zeros((h, w), dtype=np.uint8)
    small_count = 0
    for i in range(1, num_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 2 <= area <= 110 and bw <= 28 and bh <= 22:
            cx, cy = int(round(centroids[i, 0])), int(round(centroids[i, 1]))
            if 0 <= cx < w and 0 <= cy < h:
                small_mask[cy, cx] = 1
                small_count += 1
    win = max(24, min(h, w) // 8)
    local_speckles = cv2.boxFilter(small_mask.astype(np.float32), -1, (win, win), normalize=False)
    peak_speckle_cluster = float(np.max(local_speckles)) if small_count > 0 else 0.0
    speckle_penalty = max(0.0, (peak_speckle_cluster - 55.0) * 0.045)

    # Calibrated edge density sweet spot covering both minimalist line charts and rich multi-panels
    if 0.015 <= edge_density <= 0.115:
        edge_score = 10.0
    elif edge_density > 0.115:
        edge_score = max(2.0, 10.0 - (edge_density - 0.115) * 70.0)
    else:
        edge_score = max(4.5, 10.0 - (0.015 - edge_density) * 240.0)

    crowd_penalty = max(0.0, (crowded_cells - 0.16) * 14.0) + max(0.0, (peak_crowd - 0.22) * 12.0)
    type_hierarchy = _clamp10(edge_score - min(4.0, crowd_penalty) - min(3.5, speckle_penalty))
    th_note = (
        f"edge_density={edge_density*100:.2f}%, crowded_cells={crowded_cells*100:.1f}%, "
        f"peak_speckle={peak_speckle_cluster:.0f}"
    )

    # 4. palette_harmony: restrained hue families + non-neon saturation + luminance spread
    chroma_mask = (sat >= 0.12) & (val >= 0.12) & (~white_mask)
    chroma_ratio = float(np.mean(chroma_mask))
    if np.sum(chroma_mask) >= 40:
        chroma_sats = sat[chroma_mask]
        chroma_hues = hue[chroma_mask]
        chroma_luma = gray[chroma_mask]

        med_sat = float(np.median(chroma_sats))
        p90_sat = float(np.percentile(chroma_sats, 90))

        # Hue bins (12 sectors of 30 deg)
        hist, _ = np.histogram(chroma_hues, bins=12, range=(0.0, 180.0))
        hist_frac = hist / max(1.0, float(hist.sum()))
        dominant_hues = int(np.sum(hist_frac >= 0.06))

        # Saturation score: favors calm editorial & clean sequential palettes (only penalizes harsh neon)
        if 0.18 <= med_sat <= 0.72:
            sat_score = 9.5
        elif med_sat < 0.18:
            sat_score = max(7.0, 9.5 - (0.18 - med_sat) * 10.0)
        else:
            sat_score = max(2.5, 9.5 - (med_sat - 0.72) * 18.0)
        neon_penalty = max(0.0, (p90_sat - 0.92) * 20.0)

        # Hue restraint score: 1-5 dominant hue families ideal
        hue_penalty = max(0.0, (dominant_hues - 5) * 1.1)

        # Luminance separation score (helps grayscale printing / colorblind safety)
        luma_std = float(np.std(chroma_luma))
        luma_bonus = 0.5 if luma_std >= 0.14 else 0.0
        luma_penalty = 0.8 if (dominant_hues >= 3 and luma_std < 0.09) else 0.0

        palette_harmony = _clamp10(sat_score + luma_bonus - neon_penalty - hue_penalty - luma_penalty)
        ph_note = (
            f"dominant_hues={dominant_hues}, med_sat={med_sat:.2f}, "
            f"p90_sat={p90_sat:.2f}, luma_std={luma_std:.2f}"
        )
    else:
        # Clean monochrome / grayscale scientific plot
        palette_harmony = 8.2
        med_sat = 0.0
        p90_sat = 0.0
        dominant_hues = 0
        ph_note = "Monochrome/grayscale restrained palette"

    # 5. narrative_richness: balanced panel/data density + publication aspect ratio
    active_cells = 0
    for r in range(gh):
        r0, r1 = int(r * h / gh), max(int(r * h / gh) + 1, int((r + 1) * h / gh))
        for c in range(gw):
            c0, c1 = int(c * w / gw), max(int(c * w / gw) + 1, int((c + 1) * w / gw))
            if float(np.mean(ink_mask[r0:r1, c0:c1])) >= 0.03:
                active_cells += 1
    grid_fill = active_cells / float(gh * gw)

    if 0.35 <= grid_fill <= 0.86:
        fill_score = 9.5
    elif grid_fill < 0.35:
        fill_score = max(3.5, 9.5 - (0.35 - grid_fill) * 18.0)
    else:
        fill_score = max(4.5, 9.5 - (grid_fill - 0.86) * 28.0)

    if 0.72 <= ar <= 2.15:
        ar_penalty = 0.0
    else:
        ar_penalty = min(3.0, abs(ar - (2.15 if ar > 2.15 else 0.72)) * 2.5)

    # Mild bonus for clear ink structure without overwhelming the canvas
    structure_bonus = 0.5 if 0.06 <= ink_ratio <= 0.36 else 0.0
    narrative_richness = _clamp10(fill_score + structure_bonus - ar_penalty)
    nr_note = f"grid_fill={grid_fill*100:.1f}%, ink_ratio={ink_ratio*100:.1f}%, aspect_ratio={ar:.2f}"

    axes = {
        "visual_balance": {"score": round(visual_balance, 2), "detail": vb_note},
        "data_ink_restraint": {"score": round(data_ink_restraint, 2), "detail": di_note},
        "type_hierarchy": {"score": round(type_hierarchy, 2), "detail": th_note},
        "palette_harmony": {"score": round(palette_harmony, 2), "detail": ph_note},
        "narrative_richness": {"score": round(narrative_richness, 2), "detail": nr_note},
    }

    metrics = {
        "width": float(orig_w),
        "height": float(orig_h),
        "aspect_ratio": round(ar, 4),
        "white_ratio": round(white_ratio, 4),
        "ink_ratio": round(ink_ratio, 4),
        "frame_ink_ratio": round(frame_ink, 4),
        "quadrant_imbalance": round(imbalance, 4),
        "bg_p90_luma": round(bg_luma, 4),
        "long_line_ratio": round(line_ratio, 4),
        "tinted_bg_ratio": round(tinted_bg, 4),
        "ink_p05_luma": round(ink_p05, 4),
        "edge_density": round(edge_density, 4),
        "crowded_cells_ratio": round(crowded_cells, 4),
        "peak_cell_edge": round(peak_crowd, 4),
        "chroma_ratio": round(chroma_ratio, 4),
        "med_sat": round(med_sat, 4),
        "p90_sat": round(p90_sat, 4),
        "dominant_hues": float(dominant_hues),
        "grid_fill": round(grid_fill, 4),
    }

    recommendations: List[str] = []
    if visual_balance < 7.0:
        if white_ratio < 0.56:
            recommendations.append("Increase breathing room/margins between panels (target 56%-91% clean canvas).")
        if frame_ink > 0.06:
            recommendations.append("Pad outer margins so ink/borders do not sit flush against canvas edges.")
        if imbalance > 0.18:
            recommendations.append("Rebalance visual weight across quadrants (legends, colorbars, or subplots).")
    if data_ink_restraint < 7.0:
        if line_ratio > 0.04:
            recommendations.append("Reduce heavy gridlines or box frames; prefer subtle top/right despined axes.")
        if tinted_bg > 0.25 or bg_luma < 0.96:
            recommendations.append("Use a clean pure-white canvas instead of tinted/gray plot backgrounds.")
    if type_hierarchy < 7.0:
        recommendations.append("Reduce local micro-crowding: simplify dense labels, stagger callouts, or split subplots.")
    if palette_harmony < 7.0:
        if dominant_hues > 5:
            recommendations.append("Trim palette to <= 5 semantic hues and reserve accent color for key series.")
        if p90_sat > 0.88 or med_sat > 0.62:
            recommendations.append("Soften peak saturation toward muted editorial tones (e.g. Okabe-Ito).")
    if narrative_richness < 7.0:
        if grid_fill < 0.35:
            recommendations.append("Tighten excess dead space or enrich with complementary context (annotations/marginals).")
        elif ar < 0.72 or ar > 2.15:
            recommendations.append("Adjust aspect ratio closer to standard publication proportions (0.72-2.15).")

    return axes, metrics, recommendations


def score_aesthetic_array(rgb: np.ndarray, weights: Dict[str, float] | None = None) -> Dict[str, Any]:
    """Compute independent 0-10 aesthetic composition score from an RGB uint8 array."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected RGB image array with shape (H, W, 3)")
    if rgb.shape[2] > 3:
        rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    total_w = sum(w.values())
    if total_w <= 0:
        raise ValueError("Axis weights must sum to a positive value")

    axes, metrics, recommendations = _compute_axes(rgb)
    weighted = sum(axes[k]["score"] * (w[k] / total_w) for k in w if k in axes)
    score_0_10 = round(_clamp10(weighted), 2)

    return {
        "schema_version": SCHEMA_VERSION,
        "isolated_from_critic": True,
        "score_0_10": score_0_10,
        "band": _score_band(score_0_10),
        "axes": axes,
        "metrics": metrics,
        "recommendations": recommendations,
    }


def score_aesthetic_image(image_path: str | Path, weights: Dict[str, float] | None = None) -> Dict[str, Any]:
    """Load an image file safely and compute its independent 0-10 aesthetic score."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    rgb = _load_rgb(p)
    result = score_aesthetic_array(rgb, weights=weights)
    result["image"] = str(p)
    return result
