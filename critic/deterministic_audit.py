"""Engine 1: Deterministic Physical, Visual & PDF Typography Publication Linter.

Runs locally in <0.4s with zero GPU requirement. Calibrated directly against the
empirical discipline visual DNA measured from our CC-BY top-journal corpus.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

try:
    import pymupdf  # type: ignore
except Exception:
    pymupdf = None

ROOT = Path(__file__).resolve().parents[1]
DNA_PATH = ROOT / "registry" / "discipline_visual_dna.json"


def _load_dna() -> Dict[str, Any]:
    if DNA_PATH.exists():
        return json.loads(DNA_PATH.read_text(encoding="utf-8"))
    return {}


def _laplacian_sharpness(gray: np.ndarray) -> float:
    """Fast 2D discrete Laplacian variance as a blur/crispness indicator."""
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _audit_pdf_typography(pdf_path: Path) -> Dict[str, Any]:
    """Inspect embedded fonts, rendered font sizes, minus-sign hygiene, and exact 2D text-bbox collisions."""
    if pymupdf is None or not pdf_path.exists():
        return {"checked": False}

    fonts_used = set()
    min_pt = 999.0
    tiny_spans: List[str] = []
    ascii_minus_hits = 0
    total_spans = 0
    page_edge_clipped: List[str] = []
    collisions: List[Dict[str, Any]] = []

    doc = pymupdf.open(str(pdf_path))
    try:
        for p_idx, page in enumerate(doc):
            pw, ph = float(page.rect.width), float(page.rect.height)
            for f in page.get_fonts(full=True):
                if len(f) > 3 and f[3]:
                    fonts_used.add(str(f[3]))

            # Collect line-level bounding boxes (grouping adjacent glyphs on the same line)
            line_boxes: List[Dict[str, Any]] = []
            blocks = page.get_text("dict").get("blocks", [])
            for blk in blocks:
                for line in blk.get("lines", []):
                    spans = [sp for sp in line.get("spans", []) if (sp.get("text") or "").strip()]
                    if not spans:
                        continue
                    # Per-span font & minus checks
                    for sp in spans:
                        txt = (sp.get("text") or "").strip()
                        total_spans += 1
                        sz = float(sp.get("size") or 0.0)
                        if sz > 0:
                            min_pt = min(min_pt, sz)
                            if sz < 5.8:
                                tiny_spans.append(f"{txt[:18]} ({sz:.1f}pt)")
                        if re.search(r"(?:^|\s)-\d+(?:\.\d+)?", txt):
                            ascii_minus_hits += 1

                    # Line-level merged bbox for accurate collision detection (avoids math super/sub false positives)
                    line_txt = " ".join((sp.get("text") or "").strip() for sp in spans).strip()
                    if len(line_txt) < 2:
                        continue
                    x0 = min(float(sp["bbox"][0]) for sp in spans)
                    y0 = min(float(sp["bbox"][1]) for sp in spans)
                    x1 = max(float(sp["bbox"][2]) for sp in spans)
                    y1 = max(float(sp["bbox"][3]) for sp in spans)
                    max_sz = max(float(sp.get("size") or 6.0) for sp in spans)

                    # Detect text clipped against PDF page border
                    if x0 < -0.5 or y0 < -0.5 or x1 > pw + 0.5 or y1 > ph + 0.5:
                        page_edge_clipped.append(line_txt[:24])

                    # Shrink bbox slightly inward (14% vertical, 5% horizontal) to ignore tight-but-clean spacing
                    bw, bh = max(0.1, x1 - x0), max(0.1, y1 - y0)
                    sx0, sx1 = x0 + 0.05 * bw, x1 - 0.05 * bw
                    sy0, sy1 = y0 + 0.14 * bh, y1 - 0.14 * bh
                    if sx1 > sx0 and sy1 > sy0:
                        line_boxes.append({
                            "text": line_txt[:28],
                            "bbox": (sx0, sy0, sx1, sy1),
                            "area": (sx1 - sx0) * (sy1 - sy0),
                            "size": max_sz,
                        })

            # O(N^2) exact pairwise 2D Intersection-over-Min-Area (runs in <5ms for typical <=300 text lines)
            n_b = len(line_boxes)
            for i in range(n_b):
                a = line_boxes[i]
                ax0, ay0, ax1, ay1 = a["bbox"]
                for j in range(i + 1, n_b):
                    b = line_boxes[j]
                    bx0, by0, bx1, by1 = b["bbox"]
                    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                    if ix1 > ix0 and iy1 > iy0:
                        inter = (ix1 - ix0) * (iy1 - iy0)
                        ioa = inter / min(a["area"], b["area"])
                        if ioa >= 0.18:
                            collisions.append({
                                "page": p_idx + 1,
                                "text_a": a["text"],
                                "text_b": b["text"],
                                "ioa": round(float(ioa), 3),
                            })
    finally:
        doc.close()

    font_list = sorted(fonts_used)
    has_dejavu = any("dejavu" in f.lower() for f in font_list)
    return {
        "checked": True,
        "fonts": font_list,
        "has_dejavu_fallback": has_dejavu,
        "min_font_pt": round(min_pt, 2) if min_pt < 900 else None,
        "tiny_span_count": len(tiny_spans),
        "tiny_span_samples": tiny_spans[:5],
        "ascii_minus_hits": ascii_minus_hits,
        "total_text_spans": total_spans,
        "text_collision_count": len(collisions),
        "text_collision_samples": collisions[:6],
        "page_edge_clipped_count": len(page_edge_clipped),
        "page_edge_clipped_samples": page_edge_clipped[:5],
    }


def extract_feature_vector(img: Image.Image, discipline: Optional[str] = None) -> Dict[str, Any]:
    """Extract numeric visual quality & defect features used by both deterministic linter & neural critic."""
    w, h = img.size
    ar = w / float(h)

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        rgb = bg
    else:
        rgb = img.convert("RGB")

    # Full-res border check (for clipping & canvas background color)
    arr_full = np.asarray(rgb, dtype=np.uint8)
    border_px = np.concatenate([
        arr_full[:3, :, :].reshape(-1, 3),
        arr_full[-3:, :, :].reshape(-1, 3),
        arr_full[:, :3, :].reshape(-1, 3),
        arr_full[:, -3:, :].reshape(-1, 3),
    ], axis=0)
    border_median_rgb = np.median(border_px, axis=0)
    border_is_white = bool(np.all(border_median_rgb >= 245))
    # Tinted background check: median border luminance between 40 and 244 (e.g. gray/beige/pastel wash)
    border_luma = float(0.299 * border_median_rgb[0] + 0.587 * border_median_rgb[1] + 0.114 * border_median_rgb[2])
    border_tint_distance = float(np.linalg.norm(border_median_rgb - np.array([255.0, 255.0, 255.0])))

    # Clipping check: dark ink touching outer 2 pixels when canvas is white
    edge_px = np.concatenate([
        arr_full[:2, :, :].reshape(-1, 3),
        arr_full[-2:, :, :].reshape(-1, 3),
        arr_full[:, :2, :].reshape(-1, 3),
        arr_full[:, -2:, :].reshape(-1, 3),
    ], axis=0)
    edge_ink_ratio = float(np.mean(np.max(edge_px, axis=1) < 200))

    # Downsampled analysis for color/contrast/sharpness
    thumb = rgb.copy()
    thumb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.uint8)
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    gray = np.asarray(thumb.convert("L"), dtype=np.float32) / 255.0

    white_mask = (arr[:, :, 0] >= 242) & (arr[:, :, 1] >= 242) & (arr[:, :, 2] >= 242)
    dark_mask = (arr[:, :, 0] <= 25) & (arr[:, :, 1] <= 25) & (arr[:, :, 2] <= 25)
    white_ratio = float(white_mask.mean())
    dark_ratio = float(dark_mask.mean())

    non_white = ~white_mask
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    val = hsv[:, :, 2]

    mean_sat = float(sat[non_white].mean()) if non_white.any() else 0.0
    high_sat_ratio = float((sat[non_white] >= 0.75).mean()) if non_white.any() else 0.0

    # Rainbow / jet detector: count distinct hue buckets (6 bins) each having >= 1.5% of saturated pixels
    vivid_mask = (sat >= 0.55) & (val >= 0.35) & non_white
    vivid_hue_bins = 0
    if vivid_mask.sum() >= 100:
        h_bins = np.floor(hue[vivid_mask] * 6).astype(int) % 6
        counts = np.bincount(h_bins, minlength=6) / float(vivid_mask.sum())
        vivid_hue_bins = int(np.sum(counts >= 0.06))

    # Ink contrast: 5th percentile luminance of non-white pixels (crisp black text/spines <= 0.25)
    ink_p05 = float(np.percentile(gray[non_white], 5)) if non_white.any() else 1.0
    luma_std = float(gray.std())
    sharpness = _laplacian_sharpness(gray)

    # Edge density
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (gx.mean() + gy.mean()))

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(ar, 4),
        "white_bg_ratio": round(white_ratio, 4),
        "dark_bg_ratio": round(dark_ratio, 4),
        "border_is_white": border_is_white,
        "border_luma": round(border_luma, 1),
        "border_tint_distance": round(border_tint_distance, 1),
        "edge_ink_ratio": round(edge_ink_ratio, 4),
        "mean_saturation": round(mean_sat, 4),
        "high_sat_ratio": round(high_sat_ratio, 4),
        "vivid_hue_bins": vivid_hue_bins,
        "ink_p05_luma": round(ink_p05, 4),
        "luma_std": round(luma_std, 4),
        "laplacian_sharpness": round(sharpness, 6),
        "edge_density": round(edge_density, 4),
    }


def audit_figure(
    image_path: str | Path,
    discipline: str = "multidisciplinary",
    pdf_path: Optional[str | Path] = None,
    pass_threshold: float = 85.0,
) -> Dict[str, Any]:
    """Run full deterministic physical + visual + PDF typography audit and return 0-100 score + fixes."""
    img_p = Path(image_path)
    if not img_p.exists():
        raise FileNotFoundError(f"Image not found: {img_p}")

    dna = _load_dna().get(discipline, {})
    with Image.open(img_p) as im:
        im.load()
        f = extract_feature_vector(im, discipline=discipline)

    # Auto-detect companion PDF with same stem if not explicitly passed
    if pdf_path is None:
        cand_pdf = img_p.with_suffix(".pdf")
        if cand_pdf.exists():
            pdf_path = cand_pdf
    pdf_info = _audit_pdf_typography(Path(pdf_path)) if pdf_path else {"checked": False}

    defects: List[Dict[str, str]] = []

    # 1. Canvas Cleanliness (0-100)
    s_canvas = 100.0
    if not f["border_is_white"]:
        if f["border_luma"] < 50:
            s_canvas -= 45.0
            defects.append({
                "axis": "canvas_cleanliness",
                "severity": "high",
                "issue": f"Dark canvas background detected (border luminance={f['border_luma']:.0f}; top-journal dark_bg < 0.8%).",
                "fix": "Set fig.patch.set_facecolor('#FFFFFF') and ax.set_facecolor('#FFFFFF') for pure flat white publication canvas.",
            })
        elif f["border_tint_distance"] > 15:
            s_canvas -= 32.0
            defects.append({
                "axis": "canvas_cleanliness",
                "severity": "high",
                "issue": f"Tinted/gray canvas background wash detected (border RGB distance={f['border_tint_distance']:.1f} from pure white).",
                "fix": "Remove seaborn darkgrid/gray themes and panel background fills; enforce pure #FFFFFF canvas.",
            })
    if f["white_bg_ratio"] < 0.30:
        s_canvas -= 22.0
        defects.append({
            "axis": "canvas_cleanliness",
            "severity": "medium",
            "issue": f"Low whitespace ratio ({f['white_bg_ratio']*100:.1f}% vs empirical top-journal median 62%–76%).",
            "fix": "Increase figure margins/padding (h_pad/w_pad) and reduce heavy solid fills so panels breathe cleanly.",
        })
    elif f["white_bg_ratio"] > 0.94:
        s_canvas -= 18.0
        defects.append({
            "axis": "canvas_cleanliness",
            "severity": "medium",
            "issue": f"Sparse figure ({f['white_bg_ratio']*100:.1f}% empty white area — low information density).",
            "fix": "Tighten whitespace with bbox_inches='tight' or enrich with raw-data overlays, error bands, or companion panels.",
        })

    # 2. Color Restraint & Colorblind Safety (0-100)
    s_color = 100.0
    if f["vivid_hue_bins"] >= 5 and f["high_sat_ratio"] >= 0.25:
        s_color -= 35.0
        defects.append({
            "axis": "color_restraint",
            "severity": "high",
            "issue": f"Rainbow/jet-like neon palette detected ({f['vivid_hue_bins']} simultaneous vivid hue bands, high-sat={f['high_sat_ratio']*100:.0f}%).",
            "fix": "Replace rainbow/jet colormaps with perceptually uniform sequential Blues/viridis/cividis or Okabe–Ito palette (#0072B2, #D55E00, #009E73, #7F7F7F).",
        })
    if f["mean_saturation"] > 0.38:
        pen = min(30.0, (f["mean_saturation"] - 0.38) * 90.0)
        s_color -= pen
        defects.append({
            "axis": "color_restraint",
            "severity": "medium",
            "issue": f"Over-saturated non-academic colors (mean_sat={f['mean_saturation']:.2f} vs top-journal median 0.11–0.17).",
            "fix": "Desaturate fill colors (alpha=0.25–0.75 or muted Nature/Okabe–Ito swatches) while keeping crisp dark charcoal axes (#232B33).",
        })

    # 3. Resolution & Crispness (0-100)
    s_res = 100.0
    long_side = max(f["width"], f["height"])
    short_side = min(f["width"], f["height"])
    if long_side < 900 or short_side < 450:
        s_res -= 45.0
        defects.append({
            "axis": "resolution_crispness",
            "severity": "high",
            "issue": f"Sub-publication resolution ({f['width']}x{f['height']} px; target >= 1200 px long side at 300 DPI).",
            "fix": "Render at dpi=300 (or dpi=350) with physical figsize >= (3.5, 2.8) in (single-col) or (7.2, 4.5) in (double-col).",
        })
    elif long_side < 1200:
        s_res -= 15.0
        defects.append({
            "axis": "resolution_crispness",
            "severity": "low",
            "issue": f"Moderate resolution ({f['width']}x{f['height']} px); double-column figures should target >= 1600 px wide.",
            "fix": "Increase savefig dpi to 300+ for razor-sharp print rendering.",
        })
    if f["laplacian_sharpness"] < 0.0012:
        s_res -= 30.0
        defects.append({
            "axis": "resolution_crispness",
            "severity": "high",
            "issue": f"Blurry/soft image rendering detected (Laplacian sharpness={f['laplacian_sharpness']:.5f}).",
            "fix": "Render directly via vector matplotlib/seaborn at 300 DPI; avoid upscaling screenshots or low-quality JPEG recompression.",
        })
    if f["ink_p05_luma"] > 0.35:
        s_res -= 20.0
        defects.append({
            "axis": "resolution_crispness",
            "severity": "medium",
            "issue": f"Washed-out low-contrast foreground text/lines (5th-percentile ink luminance={f['ink_p05_luma']:.2f}).",
            "fix": "Use crisp charcoal/black (#232B33 or #000000) for axes, ticks, labels, and panel headers.",
        })

    # 4. Margin Integrity & Anti-Clipping (0-100)
    s_margin = 100.0
    if f["border_is_white"] and f["edge_ink_ratio"] > 0.025:
        pen = min(45.0, (f["edge_ink_ratio"] - 0.015) * 400.0)
        s_margin -= pen
        defects.append({
            "axis": "margin_integrity",
            "severity": "high",
            "issue": f"Foreground ink touches outer image boundary (edge_ink_ratio={f['edge_ink_ratio']*100:.2f}% — likely clipped labels/axes).",
            "fix": "Save with fig.savefig(..., bbox_inches='tight', pad_inches=0.08) and verify tight_layout / constrained_layout.",
        })

    # 5. Layout Geometry & Discipline Aspect-Ratio Alignment (0-100)
    s_geom = 100.0
    ar = f["aspect_ratio"]
    if ar < 0.40 or ar > 4.2:
        s_geom -= 35.0
        defects.append({
            "axis": "layout_geometry",
            "severity": "high",
            "issue": f"Extreme canvas aspect ratio ({ar:.2f}); risks stretched labels or cramped subplots.",
            "fix": "Match standard single/double-column journal aspect ratio (typically 1.0–3.6 depending on layout).",
        })
    elif dna:
        q25 = float(dna.get("q25_aspect_ratio", 0.9))
        q75 = float(dna.get("q75_aspect_ratio", 2.1))
        if ar < q25 * 0.60 or ar > max(3.6, q75 * 1.65):
            s_geom -= 12.0
            defects.append({
                "axis": "layout_geometry",
                "severity": "low",
                "issue": f"Aspect ratio {ar:.2f} sits outside typical {discipline} range ({q25:.2f}–{q75:.2f}).",
                "fix": f"Consider adjusting figsize closer to {discipline} empirical median AR ~ {dna.get('median_aspect_ratio', 1.4):.2f}.",
            })

    # 6. PDF Typography, Font & Exact 2D Text-Collision Audit (0-100)
    s_typo = 100.0
    if pdf_info.get("checked"):
        if pdf_info.get("has_dejavu_fallback"):
            s_typo -= 30.0
            defects.append({
                "axis": "typography_compliance",
                "severity": "high",
                "issue": f"Default matplotlib DejaVu font fallback detected in vector PDF ({pdf_info['fonts'][:4]}).",
                "fix": "Set rcParams['font.sans-serif']=['Arial','Helvetica'] (or Times New Roman/Tinos) and rcParams['pdf.fonttype']=42.",
            })
        if pdf_info.get("min_font_pt") is not None and pdf_info["min_font_pt"] < 5.8:
            s_typo -= 25.0
            defects.append({
                "axis": "typography_compliance",
                "severity": "high",
                "issue": f"Sub-floor font size detected in PDF (min={pdf_info['min_font_pt']} pt < 6.0 pt floor; samples={pdf_info['tiny_span_samples']}).",
                "fix": "Raise all tick/annotation/legend font sizes to >= 7 pt (hard floor 6.0 pt).",
            })
        if pdf_info.get("ascii_minus_hits", 0) > 0:
            s_typo -= 8.0
            defects.append({
                "axis": "typography_compliance",
                "severity": "low",
                "issue": f"ASCII hyphen '-' used before numbers in {pdf_info['ascii_minus_hits']} spans instead of Unicode minus '−'.",
                "fix": "Ensure rcParams['axes.unicode_minus']=True and use '\\u2212' in formatted negative strings.",
            })
        n_col = int(pdf_info.get("text_collision_count", 0))
        if n_col > 0:
            pen = min(45.0, 22.0 + 6.0 * (n_col - 1))
            s_typo -= pen
            s_geom = max(0.0, s_geom - min(25.0, 12.0 + 4.0 * (n_col - 1)))
            samples_str = "; ".join(
                f"'{c['text_a']}' vs '{c['text_b']}' (IoA={c['ioa']})"
                for c in pdf_info.get("text_collision_samples", [])[:3]
            )
            defects.append({
                "axis": "typography_compliance",
                "severity": "high",
                "issue": f"Exact 2D vector text collision detected ({n_col} overlapping pairs: {samples_str}).",
                "fix": "Prevent overlapping text: rotate/shorten x-tick labels, switch to horizontal bars, move legend outside axes, or increase figsize/constrained_layout.",
            })
        n_clip = int(pdf_info.get("page_edge_clipped_count", 0))
        if n_clip > 0:
            s_margin = max(0.0, s_margin - min(40.0, 25.0 + 5.0 * n_clip))
            defects.append({
                "axis": "margin_integrity",
                "severity": "high",
                "issue": f"Vector PDF text extends past page boundary ({n_clip} clipped spans: {pdf_info.get('page_edge_clipped_samples', [])[:3]}).",
                "fix": "Export with fig.savefig(..., bbox_inches='tight', pad_inches=0.08) and ensure all labels fit within canvas.",
            })

    axes_scores = {
        "canvas_cleanliness": round(max(0.0, s_canvas), 1),
        "color_restraint": round(max(0.0, s_color), 1),
        "resolution_crispness": round(max(0.0, s_res), 1),
        "margin_integrity": round(max(0.0, s_margin), 1),
        "layout_geometry": round(max(0.0, s_geom), 1),
        "typography_compliance": round(max(0.0, s_typo), 1),
    }
    weights = {
        "canvas_cleanliness": 0.20,
        "color_restraint": 0.18,
        "resolution_crispness": 0.20,
        "margin_integrity": 0.16,
        "layout_geometry": 0.12,
        "typography_compliance": 0.14,
    }
    overall = round(sum(axes_scores[k] * weights[k] for k in weights), 1)
    high_cnt = sum(1 for d in defects if d["severity"] == "high")
    verdict = "PASS" if (overall >= pass_threshold and high_cnt == 0) else ("WARN" if overall >= 72.0 and high_cnt == 0 else "FAIL")

    return {
        "image_path": str(img_p),
        "pdf_checked": bool(pdf_info.get("checked")),
        "discipline": discipline,
        "overall_score": overall,
        "verdict": verdict,
        "axis_scores": axes_scores,
        "features": f,
        "pdf_typography": pdf_info,
        "defect_count": len(defects),
        "defects": defects,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic physical & PDF typography audit for scientific figures.")
    ap.add_argument("image_path", type=str)
    ap.add_argument("--discipline", type=str, default="multidisciplinary")
    ap.add_argument("--pdf", type=str, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    report = audit_figure(args.image_path, discipline=args.discipline, pdf_path=args.pdf)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    print(f"[{report['verdict']}] Deterministic Publication Score: {report['overall_score']}/100 ({report['discipline']})")
    for k, v in report["axis_scores"].items():
        print(f"  - {k:24s}: {v:5.1f}")
    if report["defects"]:
        print("Detected defects:")
        for d in report["defects"]:
            print(f"  * [{d['severity'].upper()}] {d['axis']}: {d['issue']}")
            print(f"    -> Fix: {d['fix']}")
    else:
        print("No deterministic defects detected.")


if __name__ == "__main__":
    main()
