"""Engine 1: Deterministic Physical, Visual & PDF Typography Publication Linter.

Runs locally in <0.4s with zero GPU requirement. Calibrated directly against the
empirical discipline visual DNA measured from our CC-BY top-journal corpus.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
from matplotlib import font_manager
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


@lru_cache(maxsize=64)
def _get_ttf_cmap(pdf_font_name: str) -> Optional[set]:
    """Resolve embedded PDF BaseFont name back to local/Matplotlib TTF cmap to detect missing/tofu glyphs."""
    clean_name = re.sub(r"^[A-Z]{6}\+", "", pdf_font_name)
    raw_base = clean_name.split("-")[0]
    family_guess = re.sub(r"(MT|PS)$", "", raw_base)

    # Check Matplotlib's bundled mpl-data/fonts/ttf first (covers STIXNonUnicode, DejaVu, cm*, etc.)
    mpl_ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if mpl_ttf_dir.exists():
        for cand_stem in (clean_name.replace("-", ""), raw_base, family_guess):
            for p in mpl_ttf_dir.glob("*.ttf"):
                if p.stem.lower() == cand_stem.lower():
                    try:
                        return set(font_manager.get_font(str(p)).get_charmap().keys())
                    except Exception:
                        pass

    best_path = None
    # Exact normalized family match first, then substring fallback
    for fe in font_manager.fontManager.ttflist:
        fn_no_space = fe.name.replace(" ", "")
        if fn_no_space.lower() == family_guess.lower():
            best_path = fe.fname
            break
    if best_path is None:
        for fe in font_manager.fontManager.ttflist:
            fn_no_space = fe.name.replace(" ", "")
            if family_guess.lower() and family_guess.lower() in fn_no_space.lower():
                best_path = fe.fname
                break
    if best_path and Path(best_path).exists():
        try:
            return set(font_manager.get_font(best_path).get_charmap().keys())
        except Exception:
            return None
    return None


def _poly_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _convex_quad_inter_area(
    subject: Sequence[Tuple[float, float]],
    clip: Sequence[Tuple[float, float]],
) -> float:
    """Exact 2D Sutherland–Hodgman convex polygon intersection area for Oriented Bounding Boxes (OBBs)."""
    # Ensure consistent signed orientation of clip polygon
    cx0, cy0 = clip[0]
    cx1, cy1 = clip[1]
    cx2, cy2 = clip[2]
    orient = (cx1 - cx0) * (cy2 - cy0) - (cy1 - cy0) * (cx2 - cx0)
    sign = 1.0 if orient >= 0 else -1.0

    def _inside(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= -1e-7

    def _intersect(
        p1: Tuple[float, float], p2: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
    ) -> Tuple[float, float]:
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return (p1[0] + t * dx1, p1[1] + t * dy1)

    output = list(subject)
    m = len(clip)
    for k in range(m):
        a = clip[k]
        b = clip[(k + 1) % m]
        inp = output
        output = []
        if not inp:
            return 0.0
        s_pt = inp[-1]
        for e_pt in inp:
            if _inside(e_pt, a, b):
                if not _inside(s_pt, a, b):
                    output.append(_intersect(s_pt, e_pt, a, b))
                output.append(e_pt)
            elif _inside(s_pt, a, b):
                output.append(_intersect(s_pt, e_pt, a, b))
            s_pt = e_pt
    return _poly_area(output)


def _audit_pdf_typography(pdf_path: Path) -> Dict[str, Any]:
    """Inspect embedded fonts, missing/tofu glyphs, font sizes, minus-sign hygiene, and exact 2D text-bbox collisions."""
    if pymupdf is None or not pdf_path.exists():
        return {"checked": False}

    fonts_used = set()
    min_pt = 999.0
    tiny_spans: List[str] = []
    ascii_minus_hits = 0
    total_spans = 0
    page_edge_clipped: List[str] = []
    collisions: List[Dict[str, Any]] = []
    box_overflows: List[Dict[str, Any]] = []
    missing_glyphs: List[str] = []

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        return {"checked": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        inf_rect = pymupdf.INFINITE_RECT()
        for p_idx, page in enumerate(doc):
            pw, ph = float(page.rect.width), float(page.rect.height)
            for f in page.get_fonts(full=True):
                if len(f) > 3 and f[3]:
                    fonts_used.add(str(f[3]))

            # Collect closed filled+stroked node boxes from vector drawings (<2ms) to detect text overflowing box borders
            node_rects: List[Tuple[float, float, float, float, bool]] = []
            try:
                for dr in page.get_drawings():
                    fill_c = dr.get("fill")
                    stroke_c = dr.get("color")
                    if fill_c is None or stroke_c is None:
                        continue
                    # Ignore white-stroked heatmap cells (min(stroke) > 0.88)
                    if min(stroke_c) > 0.88:
                        continue
                    rc = dr.get("rect")
                    if rc is None:
                        continue
                    rx0, ry0, rx1, ry1 = float(rc.x0), float(rc.y0), float(rc.x1), float(rc.y1)
                    rw, rh = rx1 - rx0, ry1 - ry0
                    items = dr.get("items") or ()
                    has_curves = any(it[0] == "c" for it in items)
                    # Exclude tiny glyphs/axes frames while including both rounded node boxes and tall narrow pastel bars
                    if rw < 24.0 or rh < 15.0 or rw > 0.84 * pw:
                        continue
                    if has_curves and rh > 0.55 * ph:
                        continue
                    if (not has_curves) and (rh > 0.86 * ph or rw > 0.48 * pw):
                        continue
                    is_pastel_box = (min(fill_c) <= 0.975) and (rw <= 0.72 * pw)
                    if has_curves or is_pastel_box:
                        node_rects.append((rx0, ry0, rx1, ry1, has_curves))
            except Exception:
                node_rects = []

            # Use INFINITE_RECT so spans shifted completely outside page MediaBox are STILL captured!
            line_boxes: List[Dict[str, Any]] = []
            raw_horiz_lines: List[Tuple[str, float, float, float, float]] = []
            blocks = page.get_text("dict", clip=inf_rect).get("blocks", [])
            for blk in blocks:
                for line in blk.get("lines", []):
                    spans = [sp for sp in line.get("spans", []) if (sp.get("text") or "").strip()]
                    if not spans:
                        continue
                    # Per-span font, missing-glyph tofu, & minus checks
                    for sp in spans:
                        raw_txt = sp.get("text") or ""
                        txt = raw_txt.strip()
                        total_spans += 1
                        f_name = str(sp.get("font") or "")
                        f_low = f_name.lower()
                        is_math_pua_font = ("nonunicode" in f_low) or ("cmsy" in f_low) or ("cmmi" in f_low) or ("cmex" in f_low)
                        cmap = _get_ttf_cmap(f_name) if f_name else None
                        for ch in txt:
                            if ch.isspace():
                                continue
                            cp = ord(ch)
                            if is_math_pua_font and 0xE000 <= cp <= 0xF8FF:
                                continue
                            if cp == 0xFFFD or (cmap is not None and cp > 127 and cp not in cmap):
                                missing_glyphs.append(f"'{ch}' (U+{cp:04X}) in {f_name}")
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

                    # Detect text clipped against or completely outside PDF page border
                    if x0 < -0.5 or y0 < -0.5 or x1 > pw + 0.5 or y1 > ph + 0.5:
                        page_edge_clipped.append(line_txt[:24])

                    # Build exact 2D Oriented Bounding Box (OBB) along line["dir"] so rotated multi-line labels
                    # do not false-collide via inflated axis-aligned boxes while real collisions are caught!
                    raw_dir = line.get("dir", (1.0, 0.0))
                    dux, duy = float(raw_dir[0]), float(raw_dir[1])
                    dn = math.hypot(dux, duy) or 1.0
                    ux, uy = dux / dn, duy / dn

                    if abs(uy) < 1e-3 and ux > 0:
                        raw_horiz_lines.append((line_txt[:32], x0, y0, x1, y1))
                        # Fast exact horizontal AABB (shrunk 4% horizontal, 8% vertical)
                        bw, bh = max(0.1, x1 - x0), max(0.1, y1 - y0)
                        sx0, sx1 = x0 + 0.04 * bw, x1 - 0.04 * bw
                        sy0, sy1 = y0 + 0.08 * bh, y1 - 0.08 * bh
                        if sx1 > sx0 and sy1 > sy0:
                            poly = [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)]
                            line_boxes.append({
                                "text": line_txt[:28],
                                "bbox": (sx0, sy0, sx1, sy1),
                                "poly": poly,
                                "is_rot": False,
                                "span_w": sx1 - sx0,
                                "area": (sx1 - sx0) * (sy1 - sy0),
                                "size": max_sz,
                            })
                    else:
                        # Oriented coordinates: u = baseline direction, v = (-uy, ux) downward perpendicular
                        vx, vy = -uy, ux
                        t_vals_0, t_vals_1, n_vals_0, n_vals_1 = [], [], [], []
                        for sp in spans:
                            bx0, by0, bx1, by1 = (float(c) for c in sp["bbox"])
                            orig = sp.get("origin")
                            sz_s = max(1.0, float(sp.get("size") or max_sz))
                            asc = float(sp.get("ascender") or 0.80)
                            desc = float(sp.get("descender") or -0.20)
                            if asc <= desc:
                                asc, desc = 0.80, -0.20
                            h_sp = (asc - desc) * sz_s
                            denom_u = max(0.25, abs(ux) + abs(uy))
                            l_sp = max(
                                0.45 * sz_s,
                                ((max(0.0, (bx1 - bx0) - h_sp * abs(uy))) + (max(0.0, (by1 - by0) - h_sp * abs(ux)))) / denom_u,
                            )
                            if orig is not None and len(orig) == 2:
                                ox, oy = float(orig[0]), float(orig[1])
                                t_start = ox * ux + oy * uy
                                n_base = ox * vx + oy * vy
                                t_vals_0.append(t_start)
                                t_vals_1.append(t_start + l_sp)
                                n_vals_0.append(n_base - asc * sz_s)
                                n_vals_1.append(n_base - desc * sz_s)
                            else:
                                cx_s, cy_s = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                                tc = cx_s * ux + cy_s * uy
                                nc = cx_s * vx + cy_s * vy
                                t_vals_0.append(tc - 0.5 * l_sp)
                                t_vals_1.append(tc + 0.5 * l_sp)
                                n_vals_0.append(nc - 0.5 * h_sp)
                                n_vals_1.append(nc + 0.5 * h_sp)

                        t0, t1 = min(t_vals_0), max(t_vals_1)
                        n0, n1 = min(n_vals_0), max(n_vals_1)
                        lt, hn = max(0.2, t1 - t0), max(0.2, n1 - n0)
                        st0, st1 = t0 + 0.03 * lt, t1 - 0.03 * lt
                        sn0, sn1 = n0 + 0.04 * hn, n1 - 0.04 * hn
                        if st1 > st0 and sn1 > sn0:
                            poly = [
                                (st0 * ux + sn0 * vx, st0 * uy + sn0 * vy),
                                (st1 * ux + sn0 * vx, st1 * uy + sn0 * vy),
                                (st1 * ux + sn1 * vx, st1 * uy + sn1 * vy),
                                (st0 * ux + sn1 * vx, st0 * uy + sn1 * vy),
                            ]
                            pxs = [p[0] for p in poly]
                            pys = [p[1] for p in poly]
                            line_boxes.append({
                                "text": line_txt[:28],
                                "bbox": (min(pxs), min(pys), max(pxs), max(pys)),
                                "poly": poly,
                                "is_rot": True,
                                "span_w": st1 - st0,
                                "area": (st1 - st0) * (sn1 - sn0),
                                "size": max_sz,
                            })

            # O(N^2) exact pairwise 2D OBB Intersection-over-Min-Area (AABB pre-filtered, <5ms)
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
                        if not a["is_rot"] and not b["is_rot"]:
                            inter = (ix1 - ix0) * (iy1 - iy0)
                            long_overlap = (ix1 - ix0) >= 12.0
                        else:
                            inter = _convex_quad_inter_area(a["poly"], b["poly"])
                            long_overlap = inter >= 1.5 * min(a["size"], b["size"])
                        if inter <= 0.0:
                            continue
                        ioa = inter / min(a["area"], b["area"])
                        if ioa >= 0.14 or (long_overlap and ioa >= 0.06):
                            collisions.append({
                                "page": p_idx + 1,
                                "text_a": a["text"],
                                "text_b": b["text"],
                                "ioa": round(float(ioa), 3),
                            })

            # Check horizontal text lines centered inside closed filled+stroked node boxes for border overflow (<1ms)
            if node_rects and raw_horiz_lines:
                for ltxt, lx0, ly0, lx1, ly1 in raw_horiz_lines:
                    lcx, lcy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
                    lw_pt, lh_pt = lx1 - lx0, ly1 - ly0
                    for rx0, ry0, rx1, ry1, has_curves in node_rects:
                        rw, rh = rx1 - rx0, ry1 - ry0
                        # Skip outer container bars (e.g. wide multi-item legend strips) much wider than a single node
                        if has_curves and rw > 0.65 * pw and rh < 45.0:
                            continue
                        mx = 0.12 * rw if has_curves else 0.24 * rw
                        my = 0.14 * rh if has_curves else 0.24 * rh
                        if (rx0 + mx) <= lcx <= (rx1 - mx) and (ry0 + my) <= lcy <= (ry1 - my):
                            ov_l = max(0.0, rx0 - lx0)
                            ov_r = max(0.0, lx1 - rx1)
                            ov_t = max(0.0, ry0 - ly0)
                            ov_b = max(0.0, ly1 - ry1)
                            max_ov = max(ov_l, ov_r, ov_t, ov_b)
                            # Require > 2.0 pt genuine protrusion past the closed box stroke
                            if max_ov > 2.0 and (lw_pt > rw + 1.5 or lh_pt > rh + 1.5 or (has_curves and max_ov > 2.5)):
                                box_overflows.append({
                                    "page": p_idx + 1,
                                    "text": ltxt,
                                    "overflow_pt": round(float(ov_l + ov_r + ov_t + ov_b), 1),
                                    "max_side_pt": round(float(max_ov), 1),
                                })
                                break
    finally:
        doc.close()

    font_list = sorted(fonts_used)
    has_dejavu = any("dejavu" in f.lower() for f in font_list)
    dedup_missing = list(dict.fromkeys(missing_glyphs))
    return {
        "checked": True,
        "fonts": font_list,
        "has_dejavu_fallback": has_dejavu,
        "missing_glyph_count": len(dedup_missing),
        "missing_glyph_samples": dedup_missing[:6],
        "min_font_pt": round(min_pt, 2) if min_pt < 900 else None,
        "tiny_span_count": len(tiny_spans),
        "tiny_span_samples": tiny_spans[:5],
        "ascii_minus_hits": ascii_minus_hits,
        "total_text_spans": total_spans,
        "text_collision_count": len(collisions),
        "text_collision_samples": collisions[:6],
        "box_text_overflow_count": len(box_overflows),
        "box_text_overflow_samples": box_overflows[:6],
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
    elif img.mode.startswith("I;16") or img.mode == "I":
        arr_i = np.asarray(img, dtype=np.float32)
        mx = float(arr_i.max()) if arr_i.size else 1.0
        scale_i = 65535.0 if mx > 255.0 else 255.0
        u8 = np.clip(arr_i * (255.0 / max(scale_i, 1.0)), 0, 255).astype(np.uint8)
        rgb = Image.fromarray(u8, mode="L").convert("RGB")
    elif img.mode == "F":
        arr_f = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0)
        lo_f, hi_f = float(arr_f.min()), float(arr_f.max())
        u8 = np.clip((arr_f - lo_f) / max(1e-6, hi_f - lo_f) * 255.0, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(u8, mode="L").convert("RGB")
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

    # Ink contrast: combine 512px thumbnail with full-resolution non-white luma quantiles so razor-sharp 0.85-1.0pt
    # dark strokes over large 300 DPI pastel fills are never blurred into false 'washed-out' gray by bilinear downsampling
    ink_p01_thumb = float(np.percentile(gray[non_white], 1)) if non_white.any() else 1.0
    ink_p05_thumb = float(np.percentile(gray[non_white], 5)) if non_white.any() else 1.0
    nw_full = (arr_full[:, :, 0] < 242) | (arr_full[:, :, 1] < 242) | (arr_full[:, :, 2] < 242)
    if nw_full.any():
        luma_u8 = (
            (77 * arr_full[:, :, 0].astype(np.uint16)
             + 150 * arr_full[:, :, 1].astype(np.uint16)
             + 29 * arr_full[:, :, 2].astype(np.uint16)) >> 8
        )[nw_full]
        hist_l = np.bincount(luma_u8, minlength=256)
        cdf_l = np.cumsum(hist_l)
        tot_nw = int(cdf_l[-1])
        p01_idx = int(np.searchsorted(cdf_l, max(1, int(0.01 * tot_nw))))
        p05_idx = int(np.searchsorted(cdf_l, max(1, int(0.05 * tot_nw))))
        ink_p01 = min(ink_p01_thumb, p01_idx / 255.0)
        ink_p05 = min(ink_p05_thumb, p05_idx / 255.0)
    else:
        ink_p01, ink_p05 = ink_p01_thumb, ink_p05_thumb
    luma_std = float(gray.std())
    sharpness = _laplacian_sharpness(gray)

    # Edge density (safe on 1x1 or degenerate 1-row/1-col images)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    mx = float(gx.mean()) if gx.size else 0.0
    my = float(gy.mean()) if gy.size else 0.0
    edge_density = float(0.5 * (mx + my))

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
        "ink_p01_luma": round(ink_p01, 4),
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
    elif f["white_bg_ratio"] > 0.945:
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
    if f["ink_p01_luma"] > 0.38:
        s_res -= 20.0
        defects.append({
            "axis": "resolution_crispness",
            "severity": "medium",
            "issue": f"Washed-out low-contrast foreground text/lines (1st-percentile ink luminance={f['ink_p01_luma']:.2f}).",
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
                "fix": "Set rcParams['font.sans-serif']=['Arial','Helvetica','Liberation Sans'] (+ CJK fallback) and rcParams['pdf.fonttype']=42.",
            })
        n_missing = int(pdf_info.get("missing_glyph_count", 0))
        if n_missing > 0:
            s_typo -= min(40.0, 22.0 + 2.0 * n_missing)
            defects.append({
                "axis": "typography_compliance",
                "severity": "high",
                "issue": f"Unmapped/tofu glyphs detected in embedded PDF font ({n_missing} missing characters: {pdf_info.get('missing_glyph_samples', [])[:3]}).",
                "fix": "Include a CJK/Unicode fallback font (e.g. Microsoft YaHei, SimHei, Noto Sans CJK SC) in rcParams['font.sans-serif'] or use stixsans mathtext.",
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
        n_box_ov = int(pdf_info.get("box_text_overflow_count", 0))
        if n_box_ov > 0:
            s_typo -= min(40.0, 22.0 + 6.0 * (n_box_ov - 1))
            s_geom = max(0.0, s_geom - min(22.0, 10.0 + 4.0 * (n_box_ov - 1)))
            ov_str = "; ".join(
                f"'{o['text']}' (+{o['overflow_pt']}pt)"
                for o in pdf_info.get("box_text_overflow_samples", [])[:3]
            )
            defects.append({
                "axis": "typography_compliance",
                "severity": "high",
                "issue": f"Text overflows closed vector node/bar box borders ({n_box_ov} overflowing labels: {ov_str}).",
                "fix": "Wrap box subtitle/label onto 2 centered lines, widen box column width, or reduce font size (>=6.5 pt) so text stays inside box borders.",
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
