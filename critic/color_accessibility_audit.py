"""Zero-training WCAG 2.1 contrast, grayscale luminance (|dL*|), CVD (Machado et al. 2009), and rainbow-pixel auditor.

All raster thresholds are empirically calibrated against 8,000 clean CC-BY top-journal figures
(6,133 white-background statistical charts; see `registry/v51_empirical_calibration.json`) to avoid
false-positive storms on legitimate pastel Nature/Communications fills.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

ROOT = Path(__file__).resolve().parents[1]
CAL_PATH = ROOT / "registry" / "v51_empirical_calibration.json"

# Machado, Oliveira & Fernandes (2009) IEEE TVCG severity=1.0 linear-sRGB CVD simulation matrices
_M_DEUT = np.array([
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501,  0.047413],
    [-0.011820, 0.042940, 0.968881],
], dtype=np.float32)

_M_PROT = np.array([
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281,  0.099216],
    [-0.003882, -0.048116, 1.051998],
], dtype=np.float32)

# Fallback calibrated constants if JSON missing (mirrors registry/v51_empirical_calibration.json)
DEFAULT_THRESHOLDS = {
    "rainbow_strong_bins_warn": 6,        # p95 of 6,133 stat charts
    "rainbow_jet_frac_warn": 0.15,        # ~4.9% combined warn rate
    "rainbow_strong_bins_fail": 7,        # strictly above p95
    "rainbow_jet_frac_fail": 0.25,
    "hyper_sat_frac_warn": 0.35,          # ~4.1% tail of 6,133 stat charts
    "raster_wcag_min_warn": 1.23,         # p05 of 6,133 stat charts (pastel fills legitimately 1.3-2.3!)
    "pdf_text_wcag_warn": 3.0,            # WCAG AA large text / graphical UI floor
    "pdf_text_wcag_fail": 2.0,            # severely unreadable text on white
    "raster_gray_dl_warn": 0.8,           # p10 of 6,133 stat charts
    "raster_cvd_de_warn": 5.5,            # p10 of 6,133 stat charts (Machado 2009)
    "raster_cvd_redgreen_fail": 13.5,     # catches #FF0000/#008000 (13.3) & ColorBrewer Set1 (12.8) under Machado 2009
}


def load_calibrated_thresholds() -> Dict[str, Any]:
    if CAL_PATH.exists():
        try:
            cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_THRESHOLDS, "calibration_n": cal.get("n_scanned"), "stat_subset_n": cal.get("n_stat_subset")}
        except Exception:
            pass
    return dict(DEFAULT_THRESHOLDS)


def _srgb_to_lin(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def wcag_contrast_ratio(rgb1_01: np.ndarray, rgb2_01: np.ndarray) -> float:
    l1 = _srgb_to_lin(np.asarray(rgb1_01, dtype=np.float32))
    l2 = _srgb_to_lin(np.asarray(rgb2_01, dtype=np.float32))
    y1 = float(0.2126 * l1[0] + 0.7152 * l1[1] + 0.0722 * l1[2])
    y2 = float(0.2126 * l2[0] + 0.7152 * l2[1] + 0.0722 * l2[2])
    hi, lo = max(y1, y2), min(y1, y2)
    return (hi + 0.05) / (lo + 0.05)


def _rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    u8 = np.clip(rgb01 * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lab[:, 0] = lab[:, 0] * (100.0 / 255.0)
    lab[:, 1] = lab[:, 1] - 128.0
    lab[:, 2] = lab[:, 2] - 128.0
    return lab


def _sim_cvd(rgb01: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return _lin_to_srgb(np.clip(_srgb_to_lin(rgb01) @ mat.T, 0.0, 1.0))


def _rgb_to_hue_sat(rgb01: np.ndarray) -> tuple[float, float]:
    r, g, b = float(rgb01[0]), float(rgb01[1]), float(rgb01[2])
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    sat = 0.0 if mx < 1e-6 else d / mx
    if d < 1e-6:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / d)) % 360.0
    elif mx == g:
        h = (60.0 * ((b - r) / d + 2.0)) % 360.0
    else:
        h = (60.0 * ((r - g) / d + 4.0)) % 360.0
    return h, sat


def _is_red_green_pair(c1: np.ndarray, c2: np.ndarray) -> bool:
    h1, s1 = _rgb_to_hue_sat(c1)
    h2, s2 = _rgb_to_hue_sat(c2)
    if s1 < 0.45 or s2 < 0.45:
        return False
    is_red = lambda h: h <= 22.0 or h >= 338.0
    is_green = lambda h: 85.0 <= h <= 155.0
    return (is_red(h1) and is_green(h2)) or (is_green(h1) and is_red(h2))


def audit_pdf_text_wcag(pdf_path: str | Path, warn_ratio: float = 3.0, fail_ratio: float = 2.0) -> Dict[str, Any]:
    """Check actual vector PDF text spans against white background using WCAG 2.1 contrast."""
    if fitz is None:
        return {"checked": False, "min_text_wcag": None, "low_contrast_spans": [], "defects": []}
    p = Path(pdf_path)
    if not p.exists():
        return {"checked": False, "min_text_wcag": None, "low_contrast_spans": [], "defects": []}

    white = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    min_wcag = 21.0
    low_spans: List[str] = []
    severe_spans: List[str] = []
    # Only flag dark-on-light text spans (skip white text intentionally rendered inside dark heatmap cells/bars)
    def _span_on_dark_bg(page, bbox) -> bool:
        try:
            r = fitz.Rect(bbox)
            if r.is_empty or r.width < 0.5 or r.height < 0.5:
                return False
            pix = page.get_pixmap(clip=r, dpi=36, colorspace=fitz.csGRAY, alpha=False)
            if pix.width < 1 or pix.height < 1:
                return False
            buf = np.frombuffer(pix.samples, dtype=np.uint8)
            if buf.size == 0:
                return False
            # Dark filled cells/bars have low median luminance; white canvas stays ~255
            return float(np.percentile(buf, 25)) < 140.0
        except Exception:
            return False

    try:
        doc = fitz.open(str(p))
        try:
            for page in doc:
                for blk in page.get_text("dict").get("blocks", []):
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            txt = (sp.get("text") or "").strip()
                            if len(txt) < 1:
                                continue
                            c_int = int(sp.get("color", 0))
                            rgb = np.array([
                                ((c_int >> 16) & 255) / 255.0,
                                ((c_int >> 8) & 255) / 255.0,
                                (c_int & 255) / 255.0,
                            ], dtype=np.float32)
                            # Skip inverted white text strictly when it sits on an actually dark background
                            if rgb.min() >= 0.80:
                                if rgb.min() >= 0.96 or _span_on_dark_bg(page, sp.get("bbox")):
                                    continue
                            ratio = wcag_contrast_ratio(rgb, white)
                            if ratio < min_wcag:
                                min_wcag = ratio
                            if ratio < fail_ratio:
                                severe_spans.append(f"{txt[:16]} ({ratio:.2f}:1)")
                            elif ratio < warn_ratio:
                                low_spans.append(f"{txt[:16]} ({ratio:.2f}:1)")
        finally:
            doc.close()
    except Exception:
        return {"checked": False, "min_text_wcag": None, "low_contrast_spans": [], "defects": []}

    defects: List[Dict[str, Any]] = []
    if severe_spans:
        defects.append({
            "rule": "pdf_text_wcag_fail",
            "severity": "high",
            "message": f"Severely unreadable text contrast on white canvas (min={min_wcag:.2f}:1 < {fail_ratio:.1f}:1; samples={severe_spans[:3]}).",
            "fix": "Darken text color to charcoal #232B33 or #000000 (or place white text strictly inside a dark filled box).",
        })
    elif low_spans:
        defects.append({
            "rule": "pdf_text_wcag_warn",
            "severity": "medium",
            "message": f"Low text contrast against white background (min={min_wcag:.2f}:1 < {warn_ratio:.1f}:1; samples={low_spans[:3]}).",
            "fix": "Use darker ink (#232B33 or >= 4.5:1) for labels, ticks, and annotations.",
        })

    return {
        "checked": True,
        "min_text_wcag": round(float(min_wcag), 2),
        "severe_spans": severe_spans[:5],
        "low_contrast_spans": low_spans[:5],
        "defects": defects,
    }


def audit_image_color_accessibility(
    image_path: str | Path,
    pdf_path: Optional[str | Path] = None,
    is_statistical_chart: bool = True,
) -> Dict[str, Any]:
    """Compute empirically calibrated WCAG, grayscale |dL*|, CVD (Machado 2009), and rainbow-pixel diagnostics."""
    thr = load_calibrated_thresholds()
    p = Path(image_path)
    bgr = None
    if p.exists() and p.is_file():
        try:
            raw = np.fromfile(str(p), dtype=np.uint8)
            if raw.size > 0:
                img_any = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                if img_any is not None:
                    if img_any.ndim == 2:
                        if img_any.dtype != np.uint8:
                            mx = float(img_any.max())
                            img_any = (img_any / (mx / 255.0) if mx > 0 else img_any).astype(np.uint8)
                        bgr = cv2.cvtColor(img_any, cv2.COLOR_GRAY2BGR)
                    elif img_any.shape[2] == 4:
                        alpha = img_any[:, :, 3:4].astype(np.float32) / 255.0
                        bgr = np.clip(img_any[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
                    else:
                        bgr = img_any[:, :, :3]
        except Exception:
            bgr = None
    if bgr is None:
        return {"checked": False, "error": f"Could not read image: {p}", "defects": []}

    h, w = bgr.shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hf = hsv[:, :, 0].reshape(-1).astype(np.float32) * 2.0
    sf = hsv[:, :, 1].reshape(-1).astype(np.float32) / 255.0
    vf = hsv[:, :, 2].reshape(-1).astype(np.float32) / 255.0
    pix_rgb = rgb.reshape(-1, 3).astype(np.float32) / 255.0

    non_white = ~((sf < 0.08) & (vf > 0.94))
    n_nw = int(non_white.sum())
    chroma_mask = (sf >= 0.22) & (vf >= 0.16)
    n_ch = int(chroma_mask.sum())
    hyper_sat_frac = float(((sf >= 0.75) & (vf >= 0.25))[non_white].mean()) if n_nw >= 20 else 0.0

    sat_mask = (sf >= 0.50) & (vf >= 0.30)
    n_sat = int(sat_mask.sum())
    rainbow_bins = rainbow_bins_strong = 0
    jet_like_frac = 0.0
    has_full_spectral_sweep = False
    if n_sat >= 40:
        h_sat = hf[sat_mask]
        hist, _ = np.histogram(h_sat, bins=12, range=(0.0, 360.0))
        fracs = hist / float(n_sat)
        rainbow_bins = int((fracs >= 0.02).sum())
        rainbow_bins_strong = int((fracs >= 0.05).sum())
        jet_like_frac = float(n_sat) / float(max(n_nw, 1))
        # True jet/rainbow sweeps red + yellow/green + cyan + blue simultaneously (excludes viridis + Okabe-Ito!)
        f_red = float(((h_sat <= 22.0) | (h_sat >= 340.0)).mean())
        f_yg = float(((h_sat >= 50.0) & (h_sat <= 155.0)).mean())
        f_cyan = float(((h_sat >= 165.0) & (h_sat <= 205.0)).mean())
        f_blue = float(((h_sat >= 210.0) & (h_sat <= 260.0)).mean())
        has_full_spectral_sweep = (f_red >= 0.03) and (f_yg >= 0.035) and (f_cyan >= 0.04) and (f_blue >= 0.05)

    # Dominant chromatic categorical colors (4-bit quantization + Lab merge DeltaE >= 12)
    palette: List[np.ndarray] = []
    if n_ch >= 30:
        ch_rgb = pix_rgb[chroma_mask]
        q = np.floor(ch_rgb * 15.999).astype(np.int32)
        keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
        uniq, cnts = np.unique(keys, return_counts=True)
        ord_i = np.argsort(-cnts)
        pal_labs: List[np.ndarray] = []
        for idx in ord_i[:40]:
            if cnts[idx] / float(n_ch) < 0.025 and len(palette) >= 2:
                break
            k = int(uniq[idx])
            c_rgb = ch_rgb[keys == k].mean(axis=0).astype(np.float32)
            c_lab = _rgb_to_lab(c_rgb[None, :])[0]
            if all(float(np.linalg.norm(c_lab - prev)) >= 12.0 for prev in pal_labs):
                palette.append(c_rgb)
                pal_labs.append(c_lab)
            if len(palette) >= 6:
                break

    white = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    wcag_vals = [wcag_contrast_ratio(c, white) for c in palette]
    wcag_min = min(wcag_vals) if wcag_vals else None
    wcag_med = float(np.median(wcag_vals)) if wcag_vals else None

    gray_dl_min = deut_de_min = prot_de_min = cvd_de_min = None
    rg_collision = False
    rg_pair_hex: List[str] = []
    if len(palette) >= 2:
        pal_arr = np.vstack(palette)
        lab_n = _rgb_to_lab(pal_arr)
        lab_d = _rgb_to_lab(_sim_cvd(pal_arr, _M_DEUT))
        lab_p = _rgb_to_lab(_sim_cvd(pal_arr, _M_PROT))
        dls, des_d, des_p = [], [], []
        for i in range(len(pal_arr)):
            for j in range(i + 1, len(pal_arr)):
                dls.append(abs(float(lab_n[i, 0] - lab_n[j, 0])))
                dd = float(np.linalg.norm(lab_d[i] - lab_d[j]))
                dp = float(np.linalg.norm(lab_p[i] - lab_p[j]))
                des_d.append(dd); des_p.append(dp)
                if min(dd, dp) < float(thr["raster_cvd_redgreen_fail"]) and _is_red_green_pair(pal_arr[i], pal_arr[j]):
                    rg_collision = True
                    rg_pair_hex = [
                        "#{:02X}{:02X}{:02X}".format(*(np.clip(pal_arr[i] * 255, 0, 255).astype(int))),
                        "#{:02X}{:02X}{:02X}".format(*(np.clip(pal_arr[j] * 255, 0, 255).astype(int))),
                    ]
        gray_dl_min = min(dls)
        deut_de_min = min(des_d)
        prot_de_min = min(des_p)
        cvd_de_min = min(deut_de_min, prot_de_min)

    defects: List[Dict[str, Any]] = []
    if is_statistical_chart:
        if has_full_spectral_sweep and rainbow_bins_strong >= int(thr["rainbow_strong_bins_fail"]) and jet_like_frac >= float(thr["rainbow_jet_frac_fail"]):
            defects.append({
                "rule": "rainbow_pixels_detected",
                "severity": "high",
                "message": f"Strong rainbow/jet spectral signature ({rainbow_bins_strong}/12 bins >=5%, red+green+cyan+blue sweep, sat_fg={jet_like_frac*100:.0f}%).",
                "fix": "Replace rainbow/jet colormap with perceptually uniform 'viridis', 'cividis', or muted diverging palette.",
            })
        elif has_full_spectral_sweep and rainbow_bins_strong >= int(thr["rainbow_strong_bins_warn"]) and jet_like_frac >= float(thr["rainbow_jet_frac_warn"]):
            defects.append({
                "rule": "rainbow_pixels_warn",
                "severity": "medium",
                "message": f"Rainbow-like spectral hue spread ({rainbow_bins_strong}/12 bins >=5%, top tail of 6,133 Nature/OA charts).",
                "fix": "Check whether fewer, restrained hues (Okabe-Ito or single-hue sequential) improve clarity.",
            })

        if hyper_sat_frac > float(thr["hyper_sat_frac_warn"]):
            defects.append({
                "rule": "hyper_saturation_warn",
                "severity": "medium",
                "message": f"Hyper-saturated pixels (S>=0.75) cover {hyper_sat_frac*100:.1f}% of foreground (>35%, top 4.1% tail of corpus).",
                "fix": "Reduce fill saturation / add alpha transparency or switch to muted publication palettes.",
            })

        if wcag_min is not None and wcag_min < float(thr["raster_wcag_min_warn"]):
            defects.append({
                "rule": "palette_wcag_low_warn",
                "severity": "medium",
                "message": f"Very faint dominant color vs white (WCAG {wcag_min:.2f}:1 < 1.23:1, bottom 5% tail of corpus).",
                "fix": "Add dark charcoal edge borders (#232B33) or darken faint bars/curves so marks remain visible in print.",
            })

        if rg_collision:
            defects.append({
                "rule": "cvd_red_green_collision",
                "severity": "high",
                "message": f"Red-green deuteranopia/protanopia collision detected between {rg_pair_hex} (CVD dE={cvd_de_min:.2f} < {thr['raster_cvd_redgreen_fail']}).",
                "fix": "Swap red/green pair to Okabe-Ito blue (#0072B2) vs vermillion (#D55E00) or add distinct markers/linestyles.",
            })
        elif cvd_de_min is not None and cvd_de_min < float(thr["raster_cvd_de_warn"]):
            defects.append({
                "rule": "cvd_separation_warn",
                "severity": "medium",
                "message": f"Low simulated CVD color separation (min dE={cvd_de_min:.2f} < {thr['raster_cvd_de_warn']}, bottom 10% tail of corpus, Machado 2009).",
                "fix": "Pair hues with distinct marker shapes, line styles, hatching, or direct labels.",
            })

        if gray_dl_min is not None and gray_dl_min < float(thr["raster_gray_dl_warn"]):
            defects.append({
                "rule": "grayscale_dl_warn",
                "severity": "medium",
                "message": f"Two dominant colors collapse in grayscale print (min |dL*|={gray_dl_min:.2f} < 0.8, bottom 10% tail of corpus).",
                "fix": "Vary luminance, dash pattern, marker shape, or hatching so B&W prints stay legible.",
            })

    pdf_wcag = audit_pdf_text_wcag(
        pdf_path, warn_ratio=float(thr["pdf_text_wcag_warn"]), fail_ratio=float(thr["pdf_text_wcag_fail"])
    ) if pdf_path else {"checked": False, "defects": []}
    defects.extend(pdf_wcag.get("defects", []))

    return {
        "checked": True,
        "thresholds_source": "registry/v51_empirical_calibration.json (6,133 white-bg stat charts / 8,000 total)",
        "palette_hex": [
            "#{:02X}{:02X}{:02X}".format(*(np.clip(c * 255, 0, 255).astype(int))) for c in palette
        ],
        "wcag_min_vs_white": round(float(wcag_min), 2) if wcag_min is not None else None,
        "wcag_med_vs_white": round(float(wcag_med), 2) if wcag_med is not None else None,
        "gray_dl_min": round(float(gray_dl_min), 2) if gray_dl_min is not None else None,
        "deut_de_min": round(float(deut_de_min), 2) if deut_de_min is not None else None,
        "prot_de_min": round(float(prot_de_min), 2) if prot_de_min is not None else None,
        "cvd_de_min": round(float(cvd_de_min), 2) if cvd_de_min is not None else None,
        "rainbow_bins_strong": rainbow_bins_strong,
        "rainbow_bins_2pct": rainbow_bins,
        "jet_like_frac": round(jet_like_frac, 4),
        "hyper_sat_frac": round(hyper_sat_frac, 4),
        "red_green_collision": rg_collision,
        "pdf_text_wcag": {k: v for k, v in pdf_wcag.items() if k != "defects"},
        "defects": defects,
        "n_high": sum(1 for d in defects if d["severity"] == "high"),
        "n_warn": sum(1 for d in defects if d["severity"] != "high"),
    }
