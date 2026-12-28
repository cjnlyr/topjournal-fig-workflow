"""Machado (2009) colorblind, grayscale |ΔL*|, and WCAG 2.1 contrast auditor.

Completely isolated from `critic/` (never changes Critic weights, thresholds, or exit codes).
Checks:
  1. Pairwise CIE76 ΔE under simulated Deuteranopia, Protanopia, and Tritanopia (severity=1.0)
     using the published Machado, Oliveira & Fernandes (2009) linear-sRGB 3×3 matrices.
  2. Grayscale perceptual lightness separation |ΔL*| (CIE L*, D65).
  3. WCAG 2.1 contrast ratio (CR >= 4.5:1 AA normal text) against a canvas background (default #FFFFFF).

CLI example:
  python -m aesthetic.palette_audit "#2166AC,#D6604D,#64748B" --bg "#FFFFFF"
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Machado, Oliveira & Fernandes (2009) severity = 1.0 linear-light sRGB CVD matrices
_MACHADO_2009: Dict[str, np.ndarray] = {
    "deut": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280005, 0.672501, 0.047494],
            [-0.011820, 0.042940, 0.968880],
        ],
        dtype=np.float64,
    ),
    "prot": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float64,
    ),
    "trit": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=np.float64,
    ),
}

_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def hex_to_srgb01(hex_color: str) -> np.ndarray:
    s = str(hex_color).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float64) / 255.0


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def simulate_cvd_hex(hex_color: str, cvd_type: str) -> np.ndarray:
    """Return simulated sRGB [0,1] triplet under Machado 2009 severity=1.0."""
    if cvd_type not in _MACHADO_2009:
        raise ValueError(f"Unknown CVD type: {cvd_type!r}")
    lin = _srgb_to_linear(hex_to_srgb01(hex_color))
    sim_lin = np.clip(_MACHADO_2009[cvd_type] @ lin, 0.0, 1.0)
    return _linear_to_srgb(sim_lin)


def srgb01_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0,1] to CIE L*a*b* (D65)."""
    xyz = _SRGB_TO_XYZ @ _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    t = xyz / _D65_WHITE
    delta = 6.0 / 29.0
    f = np.where(t > delta**3, np.cbrt(t), t / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return np.array([L, a, b], dtype=np.float64)


def relative_luminance(hex_color: str) -> float:
    lin = _srgb_to_linear(hex_to_srgb01(hex_color))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def wcag_contrast_ratio(fg_hex: str, bg_hex: str = "#FFFFFF") -> float:
    y1, y2 = relative_luminance(fg_hex), relative_luminance(bg_hex)
    hi, lo = max(y1, y2), min(y1, y2)
    return round(float((hi + 0.05) / (lo + 0.05)), 2)


def audit_palette(
    colors: Sequence[str],
    names: Optional[Sequence[str]] = None,
    bg_hex: str = "#FFFFFF",
    cvd_de_threshold: float = 12.0,
    lightness_threshold: float = 6.0,
    wcag_min_cr: float = 4.5,
) -> Dict[str, object]:
    """Audit pairwise CVD ΔE, grayscale |ΔL*|, and optional WCAG text contrast against `bg_hex`."""
    cols = [c.strip().upper() if str(c).startswith("#") else f"#{str(c).strip().upper()}" for c in colors]
    lbls = list(names) if names and len(names) == len(cols) else list(cols)
    labs = [srgb01_to_lab(hex_to_srgb01(c)) for c in cols]
    sim_labs = {k: [srgb01_to_lab(simulate_cvd_hex(c, k)) for c in cols] for k in ("deut", "prot", "trit")}

    pairs: List[Dict[str, object]] = []
    cvd_warnings: List[Dict[str, object]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            de_orig = float(np.linalg.norm(labs[i] - labs[j]))
            de_d = float(np.linalg.norm(sim_labs["deut"][i] - sim_labs["deut"][j]))
            de_p = float(np.linalg.norm(sim_labs["prot"][i] - sim_labs["prot"][j]))
            de_t = float(np.linalg.norm(sim_labs["trit"][i] - sim_labs["trit"][j]))
            dl = abs(float(labs[i][0] - labs[j][0]))
            rec = {
                "a": lbls[i],
                "b": lbls[j],
                "hex_a": cols[i],
                "hex_b": cols[j],
                "de_orig": round(de_orig, 1),
                "de_deut": round(de_d, 1),
                "de_prot": round(de_p, 1),
                "de_trit": round(de_t, 1),
                "abs_dL": round(dl, 1),
                "cvd_pass": bool(de_d >= cvd_de_threshold and de_p >= cvd_de_threshold),
                "grayscale_pass": bool(dl >= lightness_threshold),
            }
            pairs.append(rec)
            if not rec["cvd_pass"] or not rec["grayscale_pass"]:
                cvd_warnings.append(rec)

    text_contrast: List[Dict[str, object]] = []
    for lbl, col in zip(lbls, cols):
        cr = wcag_contrast_ratio(col, bg_hex)
        text_contrast.append({"label": lbl, "hex": col, "cr_vs_bg": cr, "aa_pass": cr >= wcag_min_cr})

    return {
        "bg": bg_hex.upper(),
        "thresholds": {"cvd_de_min": cvd_de_threshold, "abs_dL_min": lightness_threshold, "wcag_cr_min": wcag_min_cr},
        "n_colors": len(cols),
        "n_pairs": len(pairs),
        "n_cvd_or_gray_warnings": len(cvd_warnings),
        "all_cvd_pass": all(bool(p["cvd_pass"]) for p in pairs),
        "all_grayscale_pass": all(bool(p["grayscale_pass"]) for p in pairs),
        "pairs": pairs,
        "warnings": cvd_warnings,
        "text_contrast": text_contrast,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit palette for CVD ΔE (Machado 2009), grayscale |ΔL*|, and WCAG CR.")
    ap.add_argument("colors", help="Comma-separated hex colors, e.g. '#2166AC,#D6604D,#64748B'")
    ap.add_argument("--names", default="", help="Optional comma-separated semantic names")
    ap.add_argument("--bg", default="#FFFFFF", help="Background hex for WCAG CR (default #FFFFFF)")
    ap.add_argument("--de-min", type=float, default=12.0)
    ap.add_argument("--dl-min", type=float, default=6.0)
    args = ap.parse_args(argv)
    cols = [c.strip() for c in args.colors.split(",") if c.strip()]
    names = [n.strip() for n in args.names.split(",") if n.strip()] or None
    rep = audit_palette(cols, names=names, bg_hex=args.bg, cvd_de_threshold=args.de_min, lightness_threshold=args.dl_min)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["all_cvd_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
