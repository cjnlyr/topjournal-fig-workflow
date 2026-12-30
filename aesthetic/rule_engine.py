"""Deterministic Aesthetic & De-AI Rule Engine (`aesthetic/rule_engine.py`).

Encodes verifiable rules distilled from publication guides (Nature, Science,
Science Advances, Cell Press), Machado (2009) CVD math, and the user's curated
De-AI figure checklist into structured pass/warn/fail/manual checks.

Strict Isolation Contract:
- Lives exclusively inside ``aesthetic/``; NEVER imports from ``critic/``.
- NEVER modifies ``critic/`` weights, thresholds, or compliance exit codes.
- NEVER modifies ``extract_deai_vector()`` so ``aesthetic_ranker_v2.npz`` stays
  100% distribution-compatible.
- Rules requiring human or narrative judgment (e.g., stranger test, one-question
  story chain, per-category title truth, AI disclosure) are surfaced honestly
  as ``status="manual"`` rather than fabricated as pixel scores.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .composition_scorer import _load_rgb
from .deai_features import (
    TAB10_CHROMATIC_RGB,
    _normalize_to_uint8,
    _safe_quad_diff,
    compute_box_soup_metrics,
    compute_tab10_tint_hit,
    extract_deai_vector,
)
from .palette_audit import audit_palette, wcag_contrast_ratio

ENGINE_VERSION = "aesthetic_rules_v7.0"

ENGINE_FEATURE_NAMES: List[str] = [
    "squint_hierarchy_ratio",
    "four_side_frame_score",
    "tab10_tint_hit",
    "min_cvd_de_scaled",
    "min_gray_dl_scaled",
    "accent_overuse_penalty",
]

# Official column-width / height / typography / panel-label presets (mm & pt)
JOURNAL_SPECS: Dict[str, Dict[str, Any]] = {
    "generic": {
        "widths_mm": (89.0, 120.0, 183.0),
        "width_tol_mm": 18.0,
        "max_height_mm": 220.0,
        "min_font_pt": 6.0,
        "panel_case": "any",
        "font_pref": ("Arial", "Helvetica", "Microsoft YaHei"),
    },
    "nature": {
        "widths_mm": (89.0, 183.0),
        "width_tol_mm": 6.0,
        "max_height_mm": 170.0,
        "min_font_pt": 5.0,
        "panel_case": "lower",
        "font_pref": ("Arial", "Helvetica"),
    },
    "science": {
        "widths_mm": (55.0, 120.0, 183.0),
        "width_tol_mm": 6.0,
        "max_height_mm": 230.0,
        "min_font_pt": 5.0,
        "panel_case": "upper",
        "font_pref": ("Helvetica", "Arial"),
    },
    "sciadv": {
        "widths_mm": (90.0, 184.0),
        "width_tol_mm": 6.0,
        "max_height_mm": 230.0,
        "min_font_pt": 6.0,
        "panel_case": "upper",
        "font_pref": ("Myriad", "Arial", "Helvetica"),
    },
    "cell": {
        "widths_mm": (85.0, 114.0, 174.0),
        "width_tol_mm": 6.0,
        "max_height_mm": 225.0,
        "min_font_pt": 6.0,
        "panel_case": "upper",
        "font_pref": ("Arial",),
    },
}

VALID_ROLES = (
    "auto",
    "data_chart",
    "heatmap",
    "multipanel",
    "overview_schematic",
    "detail_schematic",
    "nn_architecture",
    "graphical_abstract",
)

# Regex patterns for static PDF / script checks
_RAW_LATEX_RE = re.compile(
    r"\\(?:frac|sqrt|alpha|beta|gamma|delta|Delta|theta|lambda|mu|sigma|Sigma|sum|prod|int|times|cdot|leq|geq|neq|approx|infty|mathbf|mathrm|mathcal|text)\b"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$[^$\n]+\$")
_BARE_ARIAL_MISSING_RE = re.compile(r"[⊕⊙⁻∝◇]")
_BAD_STYLE_RE = re.compile(r"\b(?:ggplot|fivethirtyeight|bmh|Solarize_Light2|dark_background)\b")
_DEPRECATED_PROPLOT_RE = re.compile(r"^\s*(?:import|from)\s+proplot\b", re.MULTILINE)


def _resize_960(rgb: np.ndarray) -> np.ndarray:
    rgb = _normalize_to_uint8(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= 960:
        return rgb
    sc = 960.0 / float(longest)
    return cv2.resize(
        rgb,
        (max(1, int(w * sc)), max(1, int(h * sc))),
        interpolation=cv2.INTER_AREA,
    )


def _extract_dominant_hex_colors(rgb: np.ndarray, max_colors: int = 6) -> List[str]:
    """Extract dominant chromatic colors using true pixel means (never bin centers, no V<=0.99 cap)."""
    small = _resize_960(rgb)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    chroma = (sat >= 0.16) & (val >= 0.14) & ~((gray >= 0.96) & (sat <= 0.06))
    n_chroma = int(np.sum(chroma))
    if n_chroma < 120:
        return []
    pts = small[chroma].astype(np.float32)
    if len(pts) > 8000:
        pts = pts[:: max(1, len(pts) // 8000)]

    # Quantize to 24-unit RGB buckets for clustering, then average REAL RGB pixels per bucket
    q = (pts // 24.0).astype(np.int32)
    keys = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    selected: List[np.ndarray] = []
    min_share = max(18, int(len(pts) * 0.025))
    for idx in order:
        if counts[idx] < min_share:
            break
        mean_rgb = pts[keys == uniq[idx]].mean(axis=0)
        # Merge near-duplicate buckets (< 26 Euclidean RGB)
        if any(float(np.linalg.norm(mean_rgb - s)) < 26.0 for s in selected):
            continue
        selected.append(mean_rgb)
        if len(selected) >= max_colors:
            break
    out: List[str] = []
    for c in selected:
        r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in c]
        out.append(f"#{r:02X}{g:02X}{b:02X}")
    return out


def _compute_squint_metrics(rgb: np.ndarray) -> Dict[str, float]:
    """Simulate the '3-second squint test' at ~1/3 blur scale.

    Strong hierarchy preserves distinct dark/accent focal regions (high p99-to-p75
    darkness contrast and balanced anchor placement). Uniform pastel/box clutter
    collapses into flat mid-tone wash.
    """
    small = _resize_960(rgb)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    ink = (1.0 - gray) * (0.65 + 0.35 * sat)  # weighted darkness + chroma saliency
    h, w = ink.shape[:2]
    k = max(5, (min(h, w) // 24) | 1)
    blur = cv2.GaussianBlur(ink, (k, k), sigmaX=k / 2.8)
    p99 = float(np.percentile(blur, 99))
    p90 = float(np.percentile(blur, 90))
    p75 = float(np.percentile(blur, 75))
    mean_b = float(np.mean(blur))
    # Ratio of focal peak saliency above background mass, mapped cleanly to [0, 1]
    spread = max(0.0, p99 - p75)
    ratio = float(np.clip(spread / 0.35, 0.0, 1.0)) if p99 > 0.05 else 0.0
    # Center-of-mass eccentricity check
    total = float(np.sum(blur))
    if total > 1e-6:
        yy, xx = np.indices((h, w), dtype=np.float32)
        cy = float(np.sum(yy * blur) / total) / max(1.0, float(h - 1))
        cx = float(np.sum(xx * blur) / total) / max(1.0, float(w - 1))
        ecc = float(np.hypot(cx - 0.5, cy - 0.5))
    else:
        ecc = 0.0
    return {
        "squint_hierarchy_ratio": round(ratio, 4),
        "squint_peak_p99": round(p99, 4),
        "squint_p90": round(p90, 4),
        "squint_mean": round(mean_b, 4),
        "squint_com_eccentricity": round(ecc, 4),
    }


def _count_distinct_tab10_tint_swatches(
    rgb: np.ndarray,
    perp_tol: float = 12.0,
    min_swatch_share: float = 0.04,
) -> int:
    """Count how many distinct chromatic TAB10 hue lines each hold >= min_swatch_share of chromatic pixels.

    Used ONLY in rule evaluation (never alters `extract_engine_rule_vector()`), preventing
    deliberate single-hue blue / RdBu-8 publication palettes from being flagged as default tab10.
    """
    small = _resize_960(rgb)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    mask = (sat >= 0.14) & (val >= 0.12) & ~((gray >= 0.96) & (sat <= 0.06))
    if int(np.sum(mask)) < 40:
        return 0
    pts = small[mask].astype(np.float32)
    if len(pts) > 3000:
        pts = pts[:: max(1, len(pts) // 3000)]
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    v = pts - white[None, :]
    d = TAB10_CHROMATIC_RGB - white[None, :]
    d_norm2 = np.sum(d * d, axis=1) + 1e-6
    t = np.clip((v @ d.T) / d_norm2[None, :], 0.18, 1.0)
    proj = t[:, :, None] * d[None, :, :]
    dist = np.linalg.norm(v[:, None, :] - proj, axis=2)  # (N, 9)
    best_idx = np.argmin(dist, axis=1)
    best_dist = dist[np.arange(len(pts)), best_idx]
    hit_swatches = 0
    n_pts = float(len(pts))
    for k in range(TAB10_CHROMATIC_RGB.shape[0]):
        share = float(np.sum((best_idx == k) & (best_dist < perp_tol))) / n_pts
        if share >= min_swatch_share:
            hit_swatches += 1
    return hit_swatches


def _collapse_hue_families(dom_hex: Sequence[str], hue_bin_deg: float = 30.0) -> List[str]:
    """Keep one representative color per hue family so continuous lightness ramps of the same hue
    (e.g., RdBu-8 blue_light -> blue_deep) do not trigger false discrete-category CVD collisions.

    Used ONLY in rule evaluation (never alters `extract_engine_rule_vector()`).
    """
    seen_bins: List[float] = []
    out: List[str] = []
    for hx in dom_hex:
        s = hx.lstrip("#")
        if len(s) != 6:
            continue
        rgb_px = np.uint8([[[int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]]])
        hsv_px = cv2.cvtColor(rgb_px, cv2.COLOR_RGB2HSV)[0, 0]
        hue_deg = float(hsv_px[0]) * 2.0  # OpenCV H is [0, 179] -> [0, 358] deg
        if any(min(abs(hue_deg - b), 360.0 - abs(hue_deg - b)) < hue_bin_deg for b in seen_bins):
            continue
        seen_bins.append(hue_deg)
        out.append(hx)
    return out


def _is_solid_matrix_interior(rgb: np.ndarray) -> bool:
    """Detect solid chromatic matrix/heatmap interiors inside a 4-sided frame.

    Heatmaps naturally carry closed borders; gray-background XY charts (`ggplot`/`darkgrid`)
    have low saturation (`sat < 0.08`) inside the frame and are NOT exempted.
    """
    small = _resize_960(rgb)
    h, w = small.shape[:2]
    if h < 40 or w < 40:
        return False
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    dark = (gray < 0.65).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 4), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, h // 4)))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk)
    ys = np.where(np.any(h_lines > 0, axis=1))[0]
    xs = np.where(np.any(v_lines > 0, axis=0))[0]
    if len(ys) < 2 or len(xs) < 2:
        return False
    y0, y1 = int(ys[0]), int(ys[-1])
    x0, x1 = int(xs[0]), int(xs[-1])
    if (y1 - y0) < h * 0.20 or (x1 - x0) < w * 0.20:
        return False
    interior_sat = sat[y0 + 2 : max(y0 + 3, y1 - 2), x0 + 2 : max(x0 + 3, x1 - 2)]
    if interior_sat.size < 100:
        return False
    return float(np.mean(interior_sat >= 0.10)) >= 0.45


def _compute_four_side_frame_score(rgb: np.ndarray) -> float:
    """Detect closed 4-sided outer plot spines/frames (top + right spines left visible).

    Returns a continuous score in [0, 1]: 0.0 = despined / open axes,
    0.5 = 1 extra top or right long line, 1.0 = full top+right+left+bottom frame.
    """
    small = _resize_960(rgb)
    h, w = small.shape[:2]
    if h < 40 or w < 40:
        return 0.0
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dark = (gray < 0.65).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 4), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, h // 4)))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk)
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, vk)

    # Top/bottom bands & left/right bands (look for outer enclosing spines)
    y_top, y_bot = int(h * 0.35), int(h * 0.65)
    x_left, x_right = int(w * 0.30), int(w * 0.70)
    has_top = bool(np.any(h_lines[:y_top, :] > 0))
    has_bot = bool(np.any(h_lines[y_bot:, :] > 0))
    has_left = bool(np.any(v_lines[:, :x_left] > 0))
    has_right = bool(np.any(v_lines[:, x_right:] > 0))

    # Only penalize when both standard axes (bottom/left) AND top/right closures exist
    if has_bot and has_left and has_top and has_right:
        return 1.0
    extra = (1 if has_top else 0) + (1 if has_right else 0)
    if (has_bot or has_left) and extra == 1:
        return 0.5
    return 0.0


def extract_engine_rule_vector(rgb: np.ndarray) -> np.ndarray:
    """Return 6-dim float32 deterministic rule vector (companion to 12-d DeAI + 4-d BoxSoup).

    Kept strictly separate from `extract_deai_vector()` so v2 weights are untouched.
    Order matches `ENGINE_FEATURE_NAMES`:
      [squint_hierarchy_ratio, four_side_frame_score, tab10_tint_hit,
       min_cvd_de_scaled, min_gray_dl_scaled, accent_overuse_penalty]
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("Expected non-empty RGB array with shape (H, W, 3)")
    small = _resize_960(rgb)
    d12 = extract_deai_vector(small)
    accent_ratio = float(d12[6])
    squint = _compute_squint_metrics(small)
    frame_score = _compute_four_side_frame_score(small)
    tint_hit = compute_tab10_tint_hit(small)

    dom_hex = _extract_dominant_hex_colors(small, max_colors=6)
    if len(dom_hex) >= 2:
        pa = audit_palette(dom_hex)
        min_cvd = min(min(float(p["de_deut"]), float(p["de_prot"])) for p in pa["pairs"])
        min_dl = min(float(p["abs_dL"]) for p in pa["pairs"])
        min_cvd_s = float(np.clip(min_cvd / 50.0, 0.0, 1.0))
        min_dl_s = float(np.clip(min_dl / 30.0, 0.0, 1.0))
    else:
        min_cvd_s = 1.0
        min_dl_s = 1.0

    accent_pen = float(np.clip((accent_ratio - 0.12) / 0.30, 0.0, 1.0))
    return np.array(
        [
            float(squint["squint_hierarchy_ratio"]),
            float(frame_score),
            float(tint_hit),
            min_cvd_s,
            min_dl_s,
            accent_pen,
        ],
        dtype=np.float32,
    )


def _rule_entry(
    rule_id: str,
    source_ref: str,
    category: str,
    status: str,
    severity: str,
    measured: Any,
    threshold: str,
    message: str,
    fix: str = "",
) -> Dict[str, Any]:
    return {
        "rule_id": rule_id,
        "source_ref": source_ref,
        "category": category,
        "status": status,
        "severity": severity,
        "measured": measured,
        "threshold": threshold,
        "message": message,
        "fix": fix,
    }


def _audit_pdf_rules(pdf_path: Path, journal: str) -> List[Dict[str, Any]]:
    """Run vector PDF checks (font table, min pt, raw LaTeX, colored body text, panel case)."""
    rules: List[Dict[str, Any]] = []
    spec = JOURNAL_SPECS.get(journal, JOURNAL_SPECS["generic"])
    try:
        import pymupdf  # preferred over deprecated fitz alias
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[no-redef]
        except ImportError:
            rules.append(
                _rule_entry(
                    "PDF_AUDIT_SKIPPED",
                    "N14/V6.7",
                    "typography_pdf",
                    "skip",
                    "info",
                    None,
                    "pymupdf installed",
                    "PyMuPDF unavailable; skipped vector PDF rule checks.",
                )
            )
            return rules

    doc = pymupdf.open(str(pdf_path))
    try:
        if len(doc) == 0:
            return rules
        page = doc[0]
        w_mm = float(page.rect.width) * 25.4 / 72.0
        h_mm = float(page.rect.height) * 25.4 / 72.0

        # 1. Journal physical column width & height budget (Rules #14, #27, #28, #29, #39)
        target_ws = spec["widths_mm"]
        tol = float(spec["width_tol_mm"])
        w_diff = min(abs(w_mm - tw) for tw in target_ws)
        h_max = float(spec["max_height_mm"])
        w_ok = w_diff <= tol
        h_ok = h_mm <= h_max + 2.0
        rules.append(
            _rule_entry(
                "JOURNAL_PHYSICAL_SIZE",
                "N14/N27/N28/N29/N39",
                "journal_spec",
                "pass" if (w_ok and h_ok) else "warn",
                "medium" if not (w_ok and h_ok) else "info",
                {"width_mm": round(w_mm, 1), "height_mm": round(h_mm, 1)},
                f"w in {target_ws}±{tol:.0f} mm, h <= {h_max:.0f} mm ({journal})",
                (
                    f"PDF physical size {w_mm:.1f}×{h_mm:.1f} mm matches {journal} preset."
                    if (w_ok and h_ok)
                    else f"PDF size {w_mm:.1f}×{h_mm:.1f} mm drifts from {journal} column/height spec."
                ),
                "" if (w_ok and h_ok) else f"Render at exact {journal} column width (mm) instead of rescaling.",
            )
        )

        # 2. Embedded font audit (block DejaVuSans leakage; report font list)
        fonts = sorted({f[3] for p in doc for f in p.get_fonts() if len(f) > 3})
        has_dejavu = any("dejavu" in fn.lower() for fn in fonts)
        rules.append(
            _rule_entry(
                "PDF_NO_DEJAVU_FALLBACK",
                "V6.7/V7.0",
                "typography_pdf",
                "fail" if has_dejavu else "pass",
                "high" if has_dejavu else "info",
                {"fonts": fonts},
                "0 DejaVu fonts",
                (
                    f"Silent DejaVu fallback detected: {fonts}."
                    if has_dejavu
                    else f"Clean embedded PDF fonts: {fonts}."
                ),
                "Set Arial/Microsoft YaHei + mathtext.fontset='stix' (avoid raw fallback)." if has_dejavu else "",
            )
        )

        # 3. Span checks: min font size, raw LaTeX leakage, colored low-contrast text, panel tag case
        min_pt_limit = float(spec["min_font_pt"])
        min_pt = 999.0
        raw_latex_hits: List[str] = []
        low_cr_text: List[Dict[str, Any]] = []
        colored_spans = 0
        total_text_spans = 0
        panel_tags_found: List[str] = []

        tdict = page.get_text("dict")
        for blk in tdict.get("blocks", []):
            for line in blk.get("lines", []):
                for sp in line.get("spans", []):
                    txt = str(sp.get("text", "")).strip()
                    if not txt:
                        continue
                    total_text_spans += 1
                    sz = float(sp.get("size", 0.0))
                    if sz > 0:
                        min_pt = min(min_pt, sz)
                    m_tex = _RAW_LATEX_RE.search(txt)
                    if m_tex and len(raw_latex_hits) < 5:
                        raw_latex_hits.append(txt[:48])
                    col_int = int(sp.get("color", 0))
                    hx = f"#{(col_int >> 16) & 255:02X}{(col_int >> 8) & 255:02X}{col_int & 255:02X}"
                    r, g, b = (col_int >> 16) & 255, (col_int >> 8) & 255, col_int & 255
                    if max(r, g, b) - min(r, g, b) > 35:
                        colored_spans += 1
                    # Skip white-on-dark badge text heuristic (only flag dark/mid-gray/color < 4.5 on white when normal size)
                    cr = wcag_contrast_ratio(hx, "#FFFFFF")
                    if cr < 4.5 and (r + g + b) < 690 and len(low_cr_text) < 5:
                        low_cr_text.append({"text": txt[:24], "hex": hx, "cr": cr})
                    is_bold = bool(int(sp.get("flags", 0)) & 16) or ("bold" in str(sp.get("font", "")).lower())
                    if sz >= min_pt_limit and (re.fullmatch(r"\([a-fA-F]\)", txt) or (is_bold and re.fullmatch(r"[a-fA-F]", txt))):
                        panel_tags_found.append(txt.strip("()"))

        min_pt_val = round(min_pt, 2) if min_pt < 999.0 else None
        rules.append(
            _rule_entry(
                "PDF_MIN_FONT_PT",
                "N14/N27/N28/N29",
                "typography_pdf",
                "pass" if (min_pt_val is None or min_pt_val >= min_pt_limit - 0.05) else "warn",
                "medium" if (min_pt_val is not None and min_pt_val < min_pt_limit - 0.05) else "info",
                min_pt_val,
                f">= {min_pt_limit:.1f} pt ({journal})",
                (
                    f"Minimum PDF text size is {min_pt_val} pt."
                    if min_pt_val is not None
                    else "No text spans found in PDF."
                ),
                f"Raise tiny labels/subscripts to >= {min_pt_limit:.1f} pt (mathtext subscripts scale ~0.7x)."
                if (min_pt_val is not None and min_pt_val < min_pt_limit - 0.05)
                else "",
            )
        )
        rules.append(
            _rule_entry(
                "NO_RAW_LATEX_EXPOSED",
                "SQ4",
                "typography_pdf",
                "fail" if raw_latex_hits else "pass",
                "high" if raw_latex_hits else "info",
                raw_latex_hits,
                "0 raw LaTeX command strings",
                (
                    f"Raw LaTeX code leaked into rendered labels: {raw_latex_hits}."
                    if raw_latex_hits
                    else "Zero raw LaTeX strings exposed in rendered PDF."
                ),
                "Render math via mathtext/STIX or Unicode symbols instead of literal backslash commands."
                if raw_latex_hits
                else "",
            )
        )
        col_share = round(colored_spans / max(1, total_text_spans), 3)
        rules.append(
            _rule_entry(
                "TEXT_COLOR_AND_WCAG_AA",
                "N27",
                "typography_pdf",
                "warn" if (col_share > 0.30 or low_cr_text) else "pass",
                "medium" if (col_share > 0.30 or low_cr_text) else "info",
                {"colored_span_share": col_share, "low_contrast_samples": low_cr_text},
                "colored_share <= 0.30, CR >= 4.5 (AA on #FFFFFF)",
                (
                    f"Found colored/low-contrast text spans (share={col_share:.2f}, samples={low_cr_text[:2]})."
                    if (col_share > 0.30 or low_cr_text)
                    else "Text spans maintain crisp dark contrast against white."
                ),
                "Reserve dark charcoal (#11161C/#232B33) for body text; deepen light colored labels above CR 4.5."
                if (col_share > 0.30 or low_cr_text)
                else "",
            )
        )
        if spec["panel_case"] in ("lower", "upper") and panel_tags_found:
            wrong_case = [
                t for t in panel_tags_found
                if (spec["panel_case"] == "lower" and t.isupper()) or (spec["panel_case"] == "upper" and t.islower())
            ]
            rules.append(
                _rule_entry(
                    "JOURNAL_PANEL_TAG_CASE",
                    "N14/N28",
                    "journal_spec",
                    "warn" if wrong_case else "pass",
                    "info",
                    {"detected": panel_tags_found[:10], "mismatch": wrong_case},
                    f"{spec['panel_case']} case ({journal})",
                    (
                        f"Panel tags {wrong_case} do not match {journal} {spec['panel_case']}-case convention."
                        if wrong_case
                        else f"Panel tags align with {journal} {spec['panel_case']}-case convention."
                    ),
                )
            )
    finally:
        doc.close()
    return rules


def _audit_script_rules(script_path: Path) -> List[Dict[str, Any]]:
    """Run static hygiene checks on a Python plotting script (Rules #16, #36, #37, #40, #41, V6.7–V7.0)."""
    rules: List[Dict[str, Any]] = []
    src = script_path.read_text(encoding="utf-8", errors="replace")

    # 1. Deprecated proplot import (Rule #40)
    has_proplot = bool(_DEPRECATED_PROPLOT_RE.search(src))
    rules.append(
        _rule_entry(
            "NO_DEPRECATED_PROPLOT",
            "N40",
            "script_hygiene",
            "fail" if has_proplot else "pass",
            "high" if has_proplot else "info",
            has_proplot,
            "No proplot imports",
            "Deprecated `proplot` import detected." if has_proplot else "No deprecated `proplot` imports.",
            "Migrate to pure Matplotlib or UltraPlot." if has_proplot else "",
        )
    )

    # 2. Default-face style presets (Rules #36, #37, #41)
    bad_styles = sorted(set(_BAD_STYLE_RE.findall(src)))
    has_darkgrid = bool(re.search(r"""style\s*=\s*['"]darkgrid['"]|set_theme\s*\(\s*\)""", src))
    if has_darkgrid:
        bad_styles.append("seaborn_default_darkgrid")
    rules.append(
        _rule_entry(
            "NO_DEFAULT_TEMPLATE_STYLE",
            "N36/N37/N41",
            "script_hygiene",
            "warn" if bad_styles else "pass",
            "medium" if bad_styles else "info",
            bad_styles,
            "No ggplot/bmh/fivethirtyeight/darkgrid defaults",
            (
                f"Blog/default plotting style found: {bad_styles}."
                if bad_styles
                else "No default blog/darkgrid style presets detected."
            ),
            "Switch to ticks/white/paper + despine + explicit rcParams." if bad_styles else "",
        )
    )

    # 3. CJK + inline $...$ mathtext tofu trap (V6.7 Engineering Rule 19)
    cjk_math_hits: List[str] = []
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if _CJK_RE.search(s) and _INLINE_MATH_RE.search(s) and len(cjk_math_hits) < 5:
                    cjk_math_hits.append(s[:48])
    except SyntaxError:
        pass
    rules.append(
        _rule_entry(
            "NO_CJK_INLINE_MATHTEXT",
            "V6.7",
            "script_hygiene",
            "fail" if cjk_math_hits else "pass",
            "high" if cjk_math_hits else "info",
            cjk_math_hits,
            "0 strings mixing CJK + $...$",
            (
                f"CJK + inline $...$ mathtext strings risk tofu (¤¤¤¤): {cjk_math_hits}."
                if cjk_math_hits
                else "No CJK + inline $...$ strings detected."
            ),
            "Replace $...$ with native Unicode math glyphs or promote CJK font to index 0." if cjk_math_hits else "",
        )
    )

    # 4. Bare Arial missing-glyph check (⊕/⊙/⁻/∝/◇, V7.0)
    missing_glyphs = sorted(set(_BARE_ARIAL_MISSING_RE.findall(src)))
    has_stix = bool(re.search(r"mathtext\.fontset.*stix", src))
    rules.append(
        _rule_entry(
            "ARIAL_MISSING_GLYPHS_GUARD",
            "V7.0",
            "script_hygiene",
            "warn" if (missing_glyphs and not has_stix) else "pass",
            "medium" if (missing_glyphs and not has_stix) else "info",
            {"glyphs": missing_glyphs, "has_stix": has_stix},
            "Vector badges or STIX mathtext for ⊕⊙⁻∝◇",
            (
                f"Characters {missing_glyphs} missing in bare Arial without STIX mathtext."
                if (missing_glyphs and not has_stix)
                else "No unguarded Arial-missing glyphs detected."
            ),
            "Draw ⊕/⊙ as vector patches; set mathtext.fontset='stix' for ⁻/∝/◇." if (missing_glyphs and not has_stix) else "",
        )
    )

    # 5. Alpha < 1 pre-mix reminder (Rule #16)
    alpha_vals = [float(x) for x in re.findall(r"\balpha\s*=\s*(0?\.\d+)", src) if float(x) < 0.99]
    rules.append(
        _rule_entry(
            "ALPHA_PREMIX_REMINDER",
            "N16",
            "script_hygiene",
            "warn" if alpha_vals else "pass",
            "info",
            {"count": len(alpha_vals), "min_alpha": min(alpha_vals) if alpha_vals else 1.0},
            "Opaque RGB pre-mix for PPT/PDF safety",
            (
                f"Found {len(alpha_vals)} alpha < 1 fills (min={min(alpha_vals):.2f}); pre-mix on white for PPT/CMYK export."
                if alpha_vals
                else "No translucent alpha < 1 fills detected."
            ),
        )
    )

    # 6. Zero-inflated gaussian_kde warning (V6.9 / v12)
    uses_kde = bool(re.search(r"\b(?:gaussian_kde|kdeplot)\b", src))
    mentions_count = bool(re.search(r"\b(?:count|counts|zero|Bg@|FP|error_count)\b", src, re.IGNORECASE))
    if uses_kde:
        rules.append(
            _rule_entry(
                "KDE_ON_COUNT_GUARD",
                "V6.9",
                "script_hygiene",
                "warn" if mentions_count else "pass",
                "medium" if mentions_count else "info",
                {"uses_kde": True, "mentions_count": mentions_count},
                "Discrete bars/histograms for zero-inflated counts",
                (
                    "KDE detected alongside count/FP terms; verify data is continuous and not zero-inflated."
                    if mentions_count
                    else "KDE used (ensure underlying distribution is continuous and unbounded)."
                ),
            )
        )

    # 7. Legend framealpha check (Rule #16 / #41)
    if re.search(r"legend\(", src) and not re.search(r"frameon\s*=\s*False|framealpha\s*=\s*1(?:\.0)?\b", src):
        rules.append(
            _rule_entry(
                "LEGEND_DEFAULT_FRAME",
                "N16/N41",
                "script_hygiene",
                "warn",
                "info",
                "legend() without frameon=False or framealpha=1.0",
                "frameon=False or framealpha=1.0 (or direct labeling)",
                "Default semi-transparent legend frame detected; consider direct labels or frameon=False.",
            )
        )

    return rules


def evaluate_aesthetic_rules(
    image_or_path: str | Path | np.ndarray,
    *,
    role: str = "auto",
    journal: str = "generic",
    pdf_path: Optional[str | Path] = None,
    script_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate all deterministic Notion-distilled aesthetic & De-AI rules.

    Returns a structured report containing:
      - ``engine_score_0_100`` (strictly separate from ``critic/`` and ML rankers)
      - ``summary`` counts (pass / warn / fail / skip / manual)
      - ``rules`` list with provenance (``source_ref``) and exact measurements
      - ``engine_features_6d`` (for v3 ML training parity)
    """
    if role not in VALID_ROLES:
        role = "auto"
    if journal not in JOURNAL_SPECS:
        journal = "generic"

    rgb = _load_rgb(Path(image_or_path)) if isinstance(image_or_path, (str, Path)) else _normalize_to_uint8(image_or_path[:, :, :3])
    small = _resize_960(rgb)
    d12 = extract_deai_vector(small)
    white_ratio, gray_wash, long_lines, quad_diff, edge_density = [float(d12[i]) for i in range(5)]
    accent_ratio, med_sat, _, tab10_hit, dom_hues_norm = float(d12[6]), float(d12[7]), float(d12[8]), float(d12[9]), float(d12[10])
    dom_hues = int(round(dom_hues_norm * 12.0))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    bg_p90 = float(np.percentile(gray, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    chroma_mask = (sat >= 0.12) & (val >= 0.12) & ~((gray >= 0.96) & (sat <= 0.06))
    p90_sat = float(np.percentile(sat[chroma_mask], 90)) if int(np.sum(chroma_mask)) >= 40 else 0.0

    tint_hit = compute_tab10_tint_hit(small)
    box_m = compute_box_soup_metrics(small)
    squint = _compute_squint_metrics(small)
    frame_score = _compute_four_side_frame_score(small)
    dom_hex = _extract_dominant_hex_colors(small, max_colors=6)
    pa = audit_palette(dom_hex) if len(dom_hex) >= 2 else None

    min_cvd_de = (
        round(min(min(float(p["de_deut"]), float(p["de_prot"])) for p in pa["pairs"]), 1)
        if pa
        else None
    )
    min_gray_dl = round(min(float(p["abs_dL"]) for p in pa["pairs"]), 1) if pa else None

    rules: List[Dict[str, Any]] = []

    # 1. Pure white canvas & anti-darkgrid (Rules #17, #24, #36, #37, #41)
    cw_status = "pass" if (bg_p90 >= 0.96 and gray_wash <= 0.22) else ("fail" if bg_p90 < 0.88 else "warn")
    rules.append(
        _rule_entry(
            "CANVAS_PURE_WHITE",
            "N17/N24/N36/N41",
            "deai_default_face",
            cw_status,
            "high" if cw_status == "fail" else ("medium" if cw_status == "warn" else "info"),
            {"bg_p90_luma": round(bg_p90, 3), "gray_wash": round(gray_wash, 3), "white_ratio": round(white_ratio, 3)},
            "bg_p90 >= 0.96, gray_wash <= 0.22",
            (
                "Clean pure-white canvas with restrained gray wash."
                if cw_status == "pass"
                else f"Tinted/gray canvas wash detected (bg_p90={bg_p90:.2f}, gray_wash={gray_wash:.2f})."
            ),
            "Set figure/axes facecolor='#FFFFFF' and avoid seaborn darkgrid/ggplot backgrounds."
            if cw_status != "pass"
            else "",
        )
    )

    # 2. Solid Matplotlib default tab10 detection (Rule #41)
    t_status = "pass" if tab10_hit <= 0.15 else ("fail" if tab10_hit >= 0.45 else "warn")
    rules.append(
        _rule_entry(
            "NO_DEFAULT_TAB10_SOLID",
            "N41",
            "deai_default_face",
            t_status,
            "high" if t_status == "fail" else ("medium" if t_status == "warn" else "info"),
            round(tab10_hit, 4),
            "tab10_hit <= 0.15",
            (
                f"Low default tab10 swatch hit ({tab10_hit*100:.1f}%)."
                if t_status == "pass"
                else f"High Matplotlib default tab10 pixel hit ({tab10_hit*100:.1f}%)."
            ),
            "Replace default tab10 cycle with a deliberate semantic palette (RdBu-8, Okabe-Ito, Morandi)."
            if t_status != "pass"
            else "",
        )
    )

    # 3. Alpha-diluted tab10 tint hit (Rule #41 / V6.2.1)
    # Use a tight 6-RGB perpendicular tolerance + >=2 distinct tab10 swatches (or solid tab10_hit > 0.15)
    # so ColorBrewer RdBu-8 blue/coral ramps (solid <= 0.04, tint6 <= 0.32) are not misflagged as default tab10.
    tint_tight = compute_tab10_tint_hit(small, perp_tol=6.0)
    distinct_tab10_swatches = _count_distinct_tab10_tint_swatches(small, perp_tol=6.0)
    tt_warn = (tint_tight > 0.40 and distinct_tab10_swatches >= 2) or (tab10_hit > 0.15)
    tt_status = "warn" if tt_warn else "pass"
    rules.append(
        _rule_entry(
            "NO_DEFAULT_TAB10_TINT",
            "N41/V6.2.1",
            "deai_default_face",
            tt_status,
            "medium" if tt_warn else "info",
            {
                "tab10_tint_hit_tol12": round(tint_hit, 4),
                "tab10_tint_hit_tol6": round(tint_tight, 4),
                "distinct_tab10_swatches": distinct_tab10_swatches,
            },
            "tab10_tint_hit(tol=6) <= 0.40 or <= 1 swatch (non-tab10 semantic ramp)",
            (
                f"No multi-swatch default tab10 tint detected (tol6={tint_tight*100:.1f}%, swatches={distinct_tab10_swatches})."
                if tt_status == "pass"
                else f"Multi-swatch alpha-diluted tab10 tint detected (tol6={tint_tight*100:.1f}%, swatches={distinct_tab10_swatches})."
            ),
            "Verify hues are intentional semantic slots rather than faded default tab10 fills."
            if tt_status != "pass"
            else "",
        )
    )

    # 4. Four-sided frame / top+right spine closure (Rules #17, #37, #41)
    # Note: matrices/heatmaps/diagrams legitimately carry closed borders -> exempt schematics & solid matrix interiors
    frame_exempt = role in ("heatmap", "overview_schematic", "detail_schematic", "nn_architecture", "graphical_abstract")
    is_matrix_interior = (not frame_exempt) and (frame_score >= 1.0) and _is_solid_matrix_interior(small)
    if frame_exempt:
        f_status, f_msg = "skip", f"Closed frames allowed on role={role}."
    elif is_matrix_interior:
        f_status, f_msg = "skip", "Closed 4-sided border expected on solid-fill heatmap/matrix interior."
    elif frame_score >= 1.0:
        f_status, f_msg = "warn", "Closed 4-sided frame detected (check if top/right spines can be removed)."
    elif frame_score >= 0.5:
        f_status, f_msg = "pass", "Mostly open axis layout."
    else:
        f_status, f_msg = "pass", "Open despined axis layout."
    rules.append(
        _rule_entry(
            "OPEN_AXES_DESPINED",
            "N17/N37/N41",
            "deai_default_face",
            f_status,
            "medium" if f_status == "warn" else "info",
            frame_score,
            "frame_score < 1.0 (exempt for schematics/heatmaps)",
            f_msg,
            "Remove top and right spines on XY/bar charts (heatmaps/bordered diagrams exempt)."
            if f_status == "warn"
            else "",
        )
    )

    # 5. Accent area budget & saturation restraint (Rules #2, #11, #24, #29)
    acc_status = "pass" if accent_ratio <= 0.14 else "warn"
    rules.append(
        _rule_entry(
            "ACCENT_AREA_BUDGET",
            "N2/N24",
            "color_cvd",
            acc_status,
            "medium" if accent_ratio > 0.14 else "info",
            round(accent_ratio, 4),
            "accent_ratio <= 0.14 (1-2 focal elements)",
            (
                f"Restrained high-chroma accent area ({accent_ratio*100:.1f}%)."
                if acc_status == "pass"
                else f"High-chroma accent covers {accent_ratio*100:.1f}% of canvas (may dilute focal hierarchy)."
            ),
            "Reserve saturated accent color for 1-2 focal series; pull supporting series to slate/neutral gray."
            if acc_status != "pass"
            else "",
        )
    )

    hue_ok = dom_hues <= 5
    sat_ok = p90_sat <= 0.88 and med_sat <= 0.65
    rules.append(
        _rule_entry(
            "PALETTE_RESTRAINT_HUES_SAT",
            "N11/N12/N24/N29",
            "color_cvd",
            "pass" if (hue_ok and sat_ok) else "warn",
            "medium" if not (hue_ok and sat_ok) else "info",
            {"dominant_hues": dom_hues, "med_sat": round(med_sat, 3), "p90_sat": round(p90_sat, 3)},
            "dominant_hues <= 5, p90_sat <= 0.88, med_sat <= 0.65",
            (
                f"Restrained palette ({dom_hues} hue families, med_sat={med_sat:.2f}, p90_sat={p90_sat:.2f})."
                if (hue_ok and sat_ok)
                else f"Palette exceeds restraint budget (hues={dom_hues}, med_sat={med_sat:.2f}, p90_sat={p90_sat:.2f})."
            ),
            "Cap semantic hue families at <= 5 (incl. neutral gray) and soften neon saturation."
            if not (hue_ok and sat_ok)
            else "",
        )
    )

    # 6. Machado (2009) CVD & grayscale separation across distinct hue families (Rules #11, #35)
    # Collapse lightness steps within the same 30-deg hue family so continuous ramps (e.g. RdBu-8
    # blue_light -> blue_deep) are not falsely flagged as colliding discrete categories.
    distinct_hue_hex = _collapse_hue_families(dom_hex, hue_bin_deg=30.0)
    pa_hue = audit_palette(distinct_hue_hex) if len(distinct_hue_hex) >= 2 else None
    if pa_hue is None:
        rules.append(
            _rule_entry(
                "COLOR_CVD_AND_GRAYSCALE",
                "N11/N35",
                "color_cvd",
                "pass",
                "info",
                {"dominant_hex": dom_hex, "distinct_hue_hex": distinct_hue_hex},
                "min CVD dE >= 12.0, |dL*| >= 6.0 across distinct hue families",
                "Monochrome or single-hue-family figure (naturally CVD-safe).",
            )
        )
    else:
        hue_min_cvd = round(min(min(float(p["de_deut"]), float(p["de_prot"])) for p in pa_hue["pairs"]), 1)
        hue_min_dl = round(min(float(p["abs_dL"]) for p in pa_hue["pairs"]), 1)
        cvd_ok = hue_min_cvd >= 12.0
        # Diverging blue-coral ramps (e.g. ColorBrewer RdBu) have strong CVD separation (>=25 dE)
        # while intentionally balancing lightness across +/- endpoints; only warn when CVD itself
        # is weak (<12 dE) or moderate (<25 dE) without grayscale luminance separation.
        dl_ok = hue_min_dl >= 6.0 or hue_min_cvd >= 25.0
        st = "pass" if (cvd_ok and dl_ok) else "warn"
        rules.append(
            _rule_entry(
                "COLOR_CVD_AND_GRAYSCALE",
                "N11/N35",
                "color_cvd",
                st,
                "medium" if st == "warn" else "info",
                {
                    "dominant_hex": dom_hex,
                    "distinct_hue_hex": distinct_hue_hex,
                    "min_cvd_dE": hue_min_cvd,
                    "min_gray_dL": hue_min_dl,
                },
                "min(deut, prot) dE >= 12.0, min |dL*| >= 6.0 across distinct hue families",
                (
                    f"Distinct hue families pass CVD (min dE={hue_min_cvd}) and grayscale (min |dL*|={hue_min_dl})."
                    if st == "pass"
                    else f"Close hue families under CVD/grayscale (min dE={hue_min_cvd}, min |dL*|={hue_min_dl})."
                ),
                "Pair close hues with distinct luminance, marker shapes, linestyles, or direct labels."
                if st == "warn"
                else "",
            )
        )

    # 7. Squint 3-second hierarchy check (SQ / Rule #4 / #20)
    sq_ratio = float(squint["squint_hierarchy_ratio"])
    sq_ecc = float(squint["squint_com_eccentricity"])
    sq_ok = sq_ratio >= 0.42 and sq_ecc <= 0.24
    rules.append(
        _rule_entry(
            "SQUINT_3S_HIERARCHY",
            "SQ/N4/N20",
            "hierarchy_squint",
            "pass" if sq_ok else "warn",
            "medium" if not sq_ok else "info",
            squint,
            "hierarchy_ratio >= 0.42, com_eccentricity <= 0.24",
            (
                f"Focal path survives 1/3 blur squint check (ratio={sq_ratio:.2f}, ecc={sq_ecc:.2f})."
                if sq_ok
                else f"Weak/off-center hierarchy under 1/3 squint blur (ratio={sq_ratio:.2f}, ecc={sq_ecc:.2f})."
            ),
            "Increase main-path contrast vs. supporting elements and rebalance quadrant weight."
            if not sq_ok
            else "",
        )
    )

    # 8. Role-gated Box-Soup check (Rules #1, #5, #18, #31 + V6.3 + V7.0 NN exemption!)
    bs_risk = float(box_m["box_soup_risk"])
    if role in ("heatmap", "nn_architecture", "data_chart", "multipanel"):
        rules.append(
            _rule_entry(
                "SHAPE_FOR_BOX_NO_SOUP",
                "N1/N5/N18/V7.0",
                "role_budget",
                "skip",
                "info",
                {**box_m, "role": role},
                "exempt on nn_architecture (YAML ribbon) & data_chart (bars)",
                f"Exempt from box-soup penalty on role={role} (raw box_soup_risk={bs_risk:.2f}).",
            )
        )
    else:
        bs_status = "pass" if bs_risk < 0.45 else ("warn" if bs_risk < 0.80 else "fail")
        rules.append(
            _rule_entry(
                "SHAPE_FOR_BOX_NO_SOUP",
                "N1/N5/N18/N31/V6.3",
                "role_budget",
                bs_status,
                "high" if bs_status == "fail" else ("medium" if bs_status == "warn" else "info"),
                {**box_m, "role": role},
                "box_soup_risk < 0.45 (strict on overview_schematic; advisory on auto)",
                (
                    f"Non-uniform visual shapes (box_soup_risk={bs_risk:.2f}, max_eq={int(box_m['max_equal_cluster'])})."
                    if bs_status == "pass"
                    else f"Equal-box soup pattern detected (box_soup_risk={bs_risk:.2f}, max_eq={int(box_m['max_equal_cluster'])}, area_cv={box_m['rect_area_cv']:.2f})."
                ),
                "Replace uniform rectangles with semantic shapes/diagrams, 2x core focus zone, and grouping cues."
                if bs_status != "pass"
                else "",
            )
        )

    # 9. Role-specific budget reminder (Rules #1, #6, #29)
    if role == "overview_schematic":
        rules.append(
            _rule_entry(
                "OVERVIEW_NODE_BUDGET",
                "N1/N18",
                "role_budget",
                "manual",
                "info",
                {"edge_density": round(edge_density, 4)},
                "<= 9 nodes, 4-6 primary modules, <= 12 connectors",
                "Verify manually that overview diagram stays <= 9 nodes (split details into a companion figure).",
            )
        )
    elif role == "graphical_abstract":
        rules.append(
            _rule_entry(
                "GRAPHICAL_ABSTRACT_SINGLE_PROCESS",
                "N29",
                "role_budget",
                "manual",
                "info",
                {"role": role},
                "1 panel, 1 core process, 0 data charts/blots",
                "Confirm graphical abstract depicts one core process with zero quantitative data plots (Cell Press GA).",
            )
        )

    # Optional vector PDF rules
    if pdf_path is not None and Path(pdf_path).is_file():
        rules.extend(_audit_pdf_rules(Path(pdf_path), journal=journal))

    # Optional script static rules
    if script_path is not None and Path(script_path).is_file():
        rules.extend(_audit_script_rules(Path(script_path)))

    # Honest manual checks that pixel engines must NEVER fabricate
    rules.extend(
        [
            _rule_entry(
                "STRANGER_TEST_ONE_CLAIM",
                "N10/N32/ST29",
                "narrative_manual",
                "manual",
                "info",
                None,
                "1 figure = 1 question/claim readable without caption wall",
                "Manual/VLM check: can an outside reader state the main takeaway without a long caption?",
            ),
            _rule_entry(
                "AI_DISCLOSURE_AND_PROVENANCE",
                "N30",
                "narrative_manual",
                "manual",
                "info",
                None,
                "Check target journal GenAI figure policy & editable vector source",
                "Manual check: disclose any AI assistance per journal policy and archive reproducible code/source.",
            ),
        ]
    )

    counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0, "manual": 0}
    for r in rules:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    # Compute deterministic engine compliance score (0-100) from automated checks only
    auto_rules = [r for r in rules if r["status"] in ("pass", "warn", "fail")]
    penalty = 0.0
    for r in auto_rules:
        if r["status"] == "fail":
            penalty += 18.0
        elif r["status"] == "warn":
            penalty += 6.0 if r["severity"] == "medium" else 2.5
    engine_score = round(float(np.clip(100.0 - penalty, 0.0, 100.0)), 1)

    feat6 = np.array(
        [
            float(squint["squint_hierarchy_ratio"]),
            float(frame_score),
            float(tint_hit),
            float(np.clip(min_cvd_de / 50.0, 0.0, 1.0)) if min_cvd_de is not None else 1.0,
            float(np.clip(min_gray_dl / 30.0, 0.0, 1.0)) if min_gray_dl is not None else 1.0,
            float(np.clip((accent_ratio - 0.12) / 0.30, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )

    return {
        "engine_version": ENGINE_VERSION,
        "isolated_from_critic": True,
        "role": role,
        "journal": journal,
        "engine_score_0_100": engine_score,
        "summary": counts,
        "engine_features_6d": {k: round(float(v), 4) for k, v in zip(ENGINE_FEATURE_NAMES, feat6)},
        "dominant_hex": dom_hex,
        "rules": rules,
    }
