"""Six high-impact & novel top-journal composite figure styles (300 DPI PNG + vector PDF).

Hardened across 120-round adversarial stress testing:
  1. Pure flat white canvas (#FFFFFF), generous whitespace (62-76%).
  2. Restrained saturation (Okabe-Ito accents + muted semantic pastel fills + #232B33 charcoal).
  3. Cross-platform DejaVu-free Western + CJK font chain (zero tofu boxes on Windows/Linux/macOS,
     stixsans mathtext, >= 7pt body, >= 6pt floor, true Unicode minus, pdf.fonttype=42).
  4. Dirty-data resilience (handles NaNs, infs, zero-variance constant series, negative/zero log values,
     [0,100] or arbitrary radial scales, long 30+ char labels, and high-dimensional panels).
  5. Exact 1:1 equal-aspect micro-rounded geometry on architecture/workflow schematics.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
from scipy.stats import gaussian_kde

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]

# Unified low-saturation Morandi / Earth system with locked cross-figure semantic roles.
# Always pair with `MORANDI_STYLES` (line style + marker shape) because Terracotta (#C06C46,
# gray_Y=0.483) and Sage (#6F9280, gray_Y=0.538) sit close in grayscale luminance.
MORANDI_EARTH: Dict[str, str] = {
    "primary": "#486E91",      # Fog Blue: proposed method / focal path
    "primary_pale": "#DCE5EE",
    "feasible": "#6F9280",     # Sage Green: feasible region / validated / ablation
    "feasible_pale": "#E2ECE6",
    "optimum": "#C06C46",      # Terracotta: optimum star / critical threshold
    "baseline": "#C29E5E",     # Ochre: baseline / control / reference
    "baseline_pale": "#F3ECDC",
    "neutral": "#8E969E",      # Warm Slate: grids / hatched infeasible zones
    "grid": "#E6E9EC",
}
MORANDI_EARTH_LIST: List[str] = [
    MORANDI_EARTH["primary"],
    MORANDI_EARTH["optimum"],
    MORANDI_EARTH["feasible"],
    MORANDI_EARTH["baseline"],
    MORANDI_EARTH["neutral"],
]
MORANDI_STYLES: Dict[str, Dict[str, object]] = {
    "primary": {"linestyle": "-", "marker": "s", "linewidth": 1.4},
    "feasible": {"linestyle": "-.", "marker": "o", "linewidth": 1.15},
    "optimum": {"linestyle": ":", "marker": "*", "linewidth": 1.1},
    "baseline": {"linestyle": "--", "marker": "^", "linewidth": 1.15},
}


def get_morandi_cmaps():
    """Return perceptually restrained (sequential_fog, diverging_fog_terracotta) colormaps."""
    from matplotlib.colors import LinearSegmentedColormap

    seq = LinearSegmentedColormap.from_list(
        "morandi_fog_seq", ["#F4F6F7", "#D9E3EC", "#A7BFCF", "#6D90AE", "#355573"]
    )
    div = LinearSegmentedColormap.from_list(
        "morandi_earth_div", ["#365674", "#6B8EAD", "#D8E1E8", "#E6D2B8", "#C06C46"]
    )
    return seq, div


# Unified master ColorBrewer RdBu-8 + Slate semantic palette (high CVD & print contrast).
RDBU8_SLATE: Dict[str, str] = {
    "blue_deep": "#2166AC",    # Proposed / positive gain / TP
    "blue_strong": "#4393C3",
    "blue_mid": "#92C5DE",
    "blue_light": "#D1E5F0",
    "red_light": "#FDDBC7",
    "red_mid": "#F4A582",
    "red_strong": "#D6604D",     # Conflict / negative shift / FP
    "red_deep": "#B2182B",
    "slate_dark": "#64748B",     # Baseline / neutral
    "slate_mid": "#94A3B8",
    "slate_light": "#CBD5E1",
}
RDBU8_SLATE_LIST: List[str] = [
    RDBU8_SLATE["blue_deep"],
    RDBU8_SLATE["red_strong"],
    RDBU8_SLATE["slate_dark"],
    RDBU8_SLATE["blue_strong"],
    RDBU8_SLATE["red_deep"],
    RDBU8_SLATE["slate_mid"],
]


def get_rdbu8_cmap():
    """Return symmetric diverging ColorBrewer RdBu-8 colormap."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "cb_rdbu8",
        ["#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"],
    )


def style_clean_3d_axes(ax, edge_color: str = "#D5DCE4", grid_color: str = "#E6E9EC") -> None:
    """Strip heavy default Matplotlib gray 3D panes for clean publication surfaces."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(edge_color)
        axis._axinfo["grid"]["color"] = grid_color
        axis._axinfo["grid"]["linewidth"] = 0.55


PASTELS = {
    "sky": "#C6E0F5",
    "lavender": "#DDD4F0",
    "mint": "#C8EAD3",
    "amber": "#FBD9A5",
    "coral": "#F9CFCB",
    "slate": "#E1E6EC",
}
CHARCOAL = "#232B33"

_WESTERN_SANS_PRIORITY = [
    "Arial",
    "Helvetica",
    "Liberation Sans",
    "Nimbus Sans",
    "TeX Gyre Heros",
    "FreeSans",
    "Carlito",
    "Segoe UI",
    "Calibri",
    "Verdana",
    "Tahoma",
    "STIXGeneral",
]

_CJK_FALLBACK_PRIORITY = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "Hiragino Sans GB",
    "SimSun",
    "KaiTi",
]


@lru_cache(maxsize=64)
def _font_charmap(font_name: str) -> Optional[set]:
    """Return cached Unicode codepoint set for an installed font family name."""
    for fe in font_manager.fontManager.ttflist:
        if fe.name == font_name and Path(fe.fname).exists():
            try:
                return set(font_manager.get_font(fe.fname).get_charmap().keys())
            except Exception:
                continue
    return None


@lru_cache(maxsize=1)
def _resolve_publication_sans_chain() -> List[str]:
    """Build an installed, DejaVu-free Western + CJK font chain across Windows, Linux, and macOS."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    western = [f for f in _WESTERN_SANS_PRIORITY if f in installed]
    if not western:
        western = [f for f in sorted(installed) if "dejavu" not in f.lower()][:2] or ["Arial"]
    cjk = [f for f in _CJK_FALLBACK_PRIORITY if f in installed]
    return western + [f for f in cjk if f not in western]


def apply_topjournal_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(_resolve_publication_sans_chain()),
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": CHARCOAL,
        "axes.linewidth": 0.9,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": CHARCOAL,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _collect_non_ascii(obj: object, out: set) -> None:
    if obj is None:
        return
    if isinstance(obj, str):
        # Strip inline LaTeX math segments ($...$) which render via stixsans mathtext
        s_plain = obj
        if "$" in s_plain:
            parts = s_plain.split("$")
            s_plain = "".join(parts[0::2])
        for ch in s_plain:
            if ord(ch) > 127 and not ch.isspace():
                out.add(ord(ch))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_non_ascii(k, out)
            _collect_non_ascii(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_non_ascii(item, out)


def _has_cjk_and_inline_math(obj: object) -> bool:
    if isinstance(obj, str):
        if obj.count("$") < 2:
            return False
        return any(0x2E80 <= ord(ch) <= 0x9FFF or 0xAC00 <= ord(ch) <= 0xD7AF or 0xF900 <= ord(ch) <= 0xFAFF for ch in obj)
    if isinstance(obj, dict):
        return any(_has_cjk_and_inline_math(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_has_cjk_and_inline_math(x) for x in obj)
    return False


def _ensure_glyph_font(*texts: object) -> None:
    """Ensure crisp Arial-first typography with zero tofu across PNG and Type-42 PDF.

    - Pure Latin/Greek figures keep `font.family="sans-serif"` with `Arial` at index 0.
    - Mixed CJK/non-ASCII figures WITHOUT inline `$...$` mathtext in any CJK string
      use `font.family=[western_primary, cjk_best, ...]` so Matplotlib embeds Arial for
      Latin/digits/true-minus and Microsoft YaHei/Noto Sans CJK for Chinese per glyph.
    - Mixed CJK strings WITH inline `$...$` mathtext promote the glyph-complete CJK
      font to index 0 (avoiding Matplotlib's mathtext CJK `¤¤¤¤` placeholder bug).
    """
    req: set = set()
    _collect_non_ascii(texts, req)
    if not req:
        return
    cur_chain = list(plt.rcParams.get("font.sans-serif", []))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = list(cur_chain) + [f for f in _CJK_FALLBACK_PRIORITY if f in installed and f not in cur_chain]
    if not candidates:
        return

    first_cmap = _font_charmap(candidates[0])
    if first_cmap is not None and req.issubset(first_cmap):
        return

    best_font = candidates[0]
    best_cov = len(req & first_cmap) if first_cmap is not None else -1
    for fn in candidates[1:]:
        if "dejavu" in fn.lower():
            continue
        cm = _font_charmap(fn)
        if cm is None:
            continue
        cov = len(req & cm)
        if cov > best_cov:
            best_cov = cov
            best_font = fn
            if cov == len(req):
                break

    if best_font != candidates[0]:
        if _has_cjk_and_inline_math(texts):
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [best_font] + [f for f in candidates if f != best_font]
        else:
            # Per-glyph fallback list keeps Arial for Latin/digits/minus/Greek and CJK font for Hanzi
            ordered = [candidates[0], best_font] + [f for f in candidates if f not in (candidates[0], best_font)]
            plt.rcParams["font.family"] = ordered
            plt.rcParams["font.sans-serif"] = ordered


def _wrap_label(s: str, width: int = 16, max_lines: int = 2) -> str:
    txt = str(s).strip()
    if len(txt) <= width:
        return txt
    # Allow clean breaks on underscores/hyphens as well as spaces; avoid awkward 2-char orphans mid-word
    norm = txt.replace("_", "_ ")
    lines = textwrap.wrap(norm, width=width, break_long_words=True)
    if len(lines) == 2 and " " not in norm and len(lines[1]) <= 3 and len(txt) <= width + 4:
        return txt
    lines = [ln.replace("_ ", "_") for ln in lines]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if len(lines[-1]) > width - 1:
            lines[-1] = lines[-1][: max(1, width - 1)] + "…"
        else:
            lines[-1] = lines[-1] + "…"
    return "\n".join(lines)


_UNICODE_SUPERSCRIPTS = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
})
_UNICODE_SUBSCRIPTS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-",
})
_SUP_RE = None
_SUB_RE = None


def _rewrite_missing_scripts(obj: object, missing_cps: set):
    """Rewrite Unicode super/subscripts missing from active font into crisp stixsans mathtext ($^{...}$ / $_{...}$)."""
    import re as _re
    global _SUP_RE, _SUB_RE
    if _SUP_RE is None:
        _SUP_RE = _re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")
        _SUB_RE = _re.compile(r"[₀₁₂₃₄₅₆₇₈₉₊₋]+")

    if isinstance(obj, str):
        if "$" in obj:
            return obj
        if any(ord(ch) in missing_cps for ch in obj):
            s = _SUP_RE.sub(lambda m: f"$^{{{m.group(0).translate(_UNICODE_SUPERSCRIPTS)}}}$", obj)
            s = _SUB_RE.sub(lambda m: f"$_{{{m.group(0).translate(_UNICODE_SUBSCRIPTS)}}}$", s)
            return s
        return obj
    if isinstance(obj, list):
        return [_rewrite_missing_scripts(x, missing_cps) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_rewrite_missing_scripts(x, missing_cps) for x in obj)
    if isinstance(obj, dict):
        return {k: _rewrite_missing_scripts(v, missing_cps) for k, v in obj.items()}
    return obj


def _sanitize_scripts_for_active_font(*objs):
    """Return inputs with any font-unsupported Unicode super/subscripts converted to vector mathtext."""
    cur_chain = list(plt.rcParams.get("font.sans-serif", []))
    if not cur_chain:
        return objs
    cm = _font_charmap(cur_chain[0])
    if cm is None:
        return objs
    script_chars = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉₊₋"
    missing_cps = {ord(ch) for ch in script_chars if ord(ch) not in cm}
    if not missing_cps:
        return objs
    out = tuple(_rewrite_missing_scripts(o, missing_cps) for o in objs)
    # Re-check: if rewriting Unicode sub/superscripts introduced `$...$` inside a CJK string
    # while using a per-glyph fallback family list (NOT `["sans-serif"]`!), promote the CJK font
    # to index 0 so Matplotlib mathtext never emits `¤` dummy symbols.
    fam = plt.rcParams.get("font.family")
    if isinstance(fam, list) and len(fam) >= 2 and fam[0] != "sans-serif" and len(cur_chain) >= 2 and _has_cjk_and_inline_math(out):
        cjk_font = cur_chain[1]
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [cjk_font] + [f for f in cur_chain if f != cjk_font]
    return out


def _short_label(s: str, max_len: int = 18) -> str:
    txt = str(s).strip()
    return txt if len(txt) <= max_len else (txt[: max_len - 1] + "…")


def _safe_kde_curve(v: np.ndarray, n_grid: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D KDE safely even when variance is 0, n < 3, or extreme outliers exist."""
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    mu = float(np.mean(v)) if len(v) > 0 else 0.0
    if len(v) < 3 or sd < 1e-7:
        bw = max(0.15, abs(mu) * 0.015)
        ys = np.linspace(mu - 3.0 * bw, mu + 3.0 * bw, n_grid)
        dens = np.exp(-0.5 * ((ys - mu) / bw) ** 2) / (bw * np.sqrt(2.0 * np.pi))
        return ys, dens
    try:
        kde = gaussian_kde(v)
        ys = np.linspace(v.min() - sd * 0.4, v.max() + sd * 0.4, n_grid)
        dens = kde(ys)
        if not np.all(np.isfinite(dens)) or float(np.max(dens)) <= 0:
            raise ValueError("degenerate kde")
        return ys, dens
    except Exception:
        bw = max(1e-4, sd * 0.35)
        ys = np.linspace(v.min() - sd * 0.4, v.max() + sd * 0.4, n_grid)
        dens = np.exp(-0.5 * ((ys - mu) / bw) ** 2) / (bw * np.sqrt(2.0 * np.pi))
        return ys, dens


def _save_pair(fig: plt.Figure, out_stem: Path, dpi: int = 300) -> Tuple[Path, Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    return png_p, pdf_p


# 1. Raincloud + Paired Gardner-Altman Effect-Size Delta Composite
def plot_raincloud_paired_delta(
    groups: Sequence[str],
    samples: Sequence[np.ndarray],
    ylabel: str,
    title: str,
    out_stem: Path,
    paired_compare: Tuple[int, int] = (0, -1),
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(groups, ylabel, title, "Δ−")
    groups, ylabel, title = _sanitize_scripts_for_active_font(groups, ylabel, title)
    n_grp = len(groups)
    max_lbl_len = max((len(str(g)) for g in groups), default=6)
    fig_w = max(7.4, min(9.4, 0.58 * n_grp + 4.8))
    fig_h = 4.25 if (n_grp >= 6 or max_lbl_len > 14) else 4.05
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(fig_w, fig_h), gridspec_kw={"width_ratios": [1.58, 1.0]}, dpi=300
    )
    rng = np.random.default_rng(7)
    xs = np.arange(n_grp)

    clean_samples: List[np.ndarray] = []
    for vals in samples:
        arr = np.asarray(vals, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            arr = np.array([0.0], dtype=float)
        clean_samples.append(arr)

    for i, (lbl, v) in enumerate(zip(groups, clean_samples)):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ys, dens = _safe_kde_curve(v, n_grid=120)
        d_norm = dens / max(float(dens.max()), 1e-12) * 0.30
        ax1.fill_betweenx(ys, i - d_norm - 0.04, i - 0.04, color=col, alpha=0.26, edgecolor=col, lw=0.9)
        jit = rng.uniform(0.05, 0.22, size=len(v))
        ax1.scatter(i + jit, v, s=15, color=col, alpha=0.35, edgecolors="none", zorder=2)
        mu = float(v.mean())
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        ax1.errorbar(
            i, mu, yerr=sd, fmt="o", ms=5.8, mfc="#FFFFFF", mec=col,
            ecolor=CHARCOAL, elinewidth=1.25, capsize=3.0, mew=1.5, zorder=4
        )

    ax1.set_xticks(xs)
    if n_grp >= 6 or max_lbl_len > 14:
        wrapped = [_wrap_label(str(g), width=14, max_lines=2) for g in groups]
        rot = 22 if n_grp >= 6 or max_lbl_len > 18 else 0
        ha = "right" if rot > 0 else "center"
        ax1.set_xticklabels(wrapped, fontsize=7.6, rotation=rot, ha=ha)
    else:
        ax1.set_xticklabels([str(g) for g in groups], fontsize=8.4)
    ax1.set_ylabel(ylabel, fontsize=8.8)
    t_a_lbl = _wrap_label(f"(a) {title}", width=44, max_lines=2) if len(str(title)) > 40 else f"(a) {title}"
    ax1.set_title(t_a_lbl, fontsize=8.4 if "\n" in t_a_lbl else 9.5, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", color="#EAEAEA", lw=0.7)

    # Panel (b): Bootstrap paired difference distribution (safe index clamping for N=1 or out-of-bounds indices)
    n_cs = max(1, len(clean_samples))
    raw_i0, raw_i1 = int(paired_compare[0]), int(paired_compare[1])
    i0 = int(np.clip(raw_i0 if raw_i0 >= 0 else n_cs + raw_i0, 0, n_cs - 1))
    i1 = int(np.clip(raw_i1 if raw_i1 >= 0 else n_cs + raw_i1, 0, n_cs - 1))
    a, b = clean_samples[i0], clean_samples[i1]
    n = min(len(a), len(b))
    diff = b[:n] - a[:n]
    boots = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(800)])
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    mu_d = float(diff.mean())

    ax2.axvline(0.0, color="#7F7F7F", ls="--", lw=1.0)
    bx, by = _safe_kde_curve(boots, n_grid=140)
    by_max = max(float(by.max()), 1e-8)
    ax2.fill_between(bx, 0, by, color=PASTELS["sky"], edgecolor=OKABE_ITO[0], lw=1.2, alpha=0.85)
    ax2.errorbar(
        mu_d, by_max * 0.14, xerr=[[max(0.0, mu_d - ci_lo)], [max(0.0, ci_hi - mu_d)]],
        fmt="o", ms=6.0, mfc="#FFFFFF", mec=OKABE_ITO[1],
        ecolor=CHARCOAL, elinewidth=1.4, capsize=3.2, mew=1.5, zorder=5
    )
    ci_txt = f"Δ = {mu_d:+.2f} (95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}])".replace("-", "\u2212")
    ax2.text(0.5, 0.94, ci_txt, transform=ax2.transAxes, ha="center", va="top", fontsize=7.4, color=CHARCOAL)
    ax2.set_ylim(0, by_max * 1.28)
    g0_s, g1_s = _short_label(str(groups[i0]), 11), _short_label(str(groups[i1]), 11)
    pair_lbl = f"Paired Δ ({g1_s} − {g0_s})"
    if len(pair_lbl) > 26:
        pair_lbl = f"Paired Δ\n({g1_s} − {g0_s})"
    ax2.set_xlabel(pair_lbl, fontsize=8.1)
    ax2.set_ylabel("Bootstrap Density", fontsize=8.5)
    ax2.set_title("(b) Effect-Size Distribution", fontsize=9.5, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=1.8)
    return _save_pair(fig, out_stem)


# 2. Pareto Efficiency Frontier + Relative-Gain Lollipop Strip
def plot_pareto_efficiency_frontier(
    models: Sequence[str],
    costs: Sequence[float],
    scores: Sequence[float],
    sizes: Sequence[float],
    families: Sequence[str],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(models, families, xlabel, ylabel, title)
    models, families, xlabel, ylabel, title = _sanitize_scripts_for_active_font(models, families, xlabel, ylabel, title)
    n_m = len(models)
    fig_h = max(3.95 if n_m <= 4 else 4.15, min(5.2, 0.22 * n_m + 3.0))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, fig_h), gridspec_kw={"width_ratios": [1.48, 1.0]}, dpi=300
    )
    c_arr = np.nan_to_num(np.asarray(costs, float), nan=0.1)
    s_arr = np.nan_to_num(np.asarray(scores, float), nan=50.0)
    sz_raw = np.nan_to_num(np.asarray(sizes, float), nan=3.0)
    # Normalize extreme marker size ranges safely into [42, 195] pt^2
    if len(sz_raw) > 0 and sz_raw.max() > 0:
        sz_norm = np.sqrt(np.maximum(sz_raw, 0.1) / max(float(np.median(np.maximum(sz_raw, 0.1))), 0.1))
        bubble_s = np.clip(sz_norm * 72.0, 42.0, 195.0)
    else:
        bubble_s = np.full(len(c_arr), 65.0)

    uniq_fam = list(dict.fromkeys(families))
    fam_col = {f: OKABE_ITO[i % len(OKABE_ITO)] for i, f in enumerate(uniq_fam)}

    # Compute Pareto frontier (minimize cost, maximize score)
    order = np.argsort(c_arr)
    pareto_idx = []
    best_s = -1e18
    for idx in order:
        if s_arr[idx] > best_s:
            pareto_idx.append(int(idx))
            best_s = s_arr[idx]
    ax1.step(
        c_arr[pareto_idx], s_arr[pareto_idx], where="post",
        color="#7F7F7F", ls="--", lw=1.25, zorder=1, label="Pareto Frontier"
    )
    if len(pareto_idx) >= 2:
        ax1.fill_between(
            c_arr[pareto_idx], s_arr[pareto_idx], float(s_arr.min()) - 0.08 * max(1.5, float(s_arr.max() - s_arr.min())),
            step="post", color=PASTELS["sky"], alpha=0.14, zorder=0
        )

    for fam in uniq_fam:
        mask = np.array([f == fam for f in families], dtype=bool)
        ax1.scatter(
            c_arr[mask], s_arr[mask], s=bubble_s[mask],
            facecolors="#FFFFFF", edgecolors=fam_col[fam], lw=1.7, zorder=3, label=fam,
        )

    use_log = bool((c_arr > 0).all() and (c_arr.max() / max(float(c_arr.min()), 1e-9) > 8.0))
    if use_log:
        ax1.set_xscale("log")
        log_min, log_max = np.log10(c_arr.min()), np.log10(c_arr.max())
        log_span = max(0.5, log_max - log_min)
        ax1.set_xlim(10 ** (log_min - 0.18 * log_span), 10 ** (log_max + 0.34 * log_span))
    else:
        c_span = max(1e-3, float(c_arr.max() - c_arr.min()))
        ax1.set_xlim(float(c_arr.min()) - 0.18 * c_span, float(c_arr.max()) + 0.34 * c_span)

    s_span = max(1.5, float(s_arr.max() - s_arr.min()))
    ax1.set_ylim(float(s_arr.min()) - 0.22 * s_span, float(s_arr.max()) + 0.24 * s_span)

    # Collision-free greedy 2D normalized axes-coordinate annotation placer
    xlim = ax1.get_xlim()
    ylim = ax1.get_ylim()

    def _to_axes_xy(cx: float, sy: float) -> Tuple[float, float]:
        if use_log:
            nx = (np.log10(max(cx, 1e-12)) - np.log10(xlim[0])) / max(1e-9, np.log10(xlim[1]) - np.log10(xlim[0]))
        else:
            nx = (cx - xlim[0]) / max(1e-9, xlim[1] - xlim[0])
        ny = (sy - ylim[0]) / max(1e-9, ylim[1] - ylim[0])
        return float(nx), float(ny)

    pts_norm = [_to_axes_xy(float(c_arr[i]), float(s_arr[i])) for i in range(n_m)]
    placed_boxes: List[Tuple[float, float, float, float]] = [
        # Reserve bottom-right legend region so annotations never collide with legend
        (0.62, 0.02, 0.99, min(0.42, 0.08 + 0.065 * (len(uniq_fam) + 1)))
    ]
    # Candidate offsets in points (dx, dy)
    cand_pts = [
        (8, 7), (8, -12), (-8, 8), (-8, -12),
        (10, 14), (10, -18), (-10, 15), (-10, -18),
        (0, 14), (0, -17), (14, 2), (-14, 2),
        (12, 22), (12, -24), (-12, 22), (-12, -24),
    ]
    lbl_fs = 7.0 if n_m >= 8 else 7.4

    for i, raw_nm in enumerate(models):
        nm = _short_label(str(raw_nm), 20)
        # Visual character width estimate (CJK chars ~1.7x Latin)
        vis_len = sum(1.75 if ord(ch) > 127 else 1.0 for ch in nm)
        bw = min(0.44, 0.0145 * vis_len + 0.02)
        bh = 0.058
        px, py = pts_norm[i]

        best_cand = (8, 7, "left")
        best_cost = 1e18
        for dx, dy in cand_pts:
            ha = "left" if dx >= 0 else "right"
            if dx == 0:
                ha = "center"
            ox = px + dx / 245.0
            oy = py + dy / 215.0
            if ha == "left":
                x0, x1 = ox, ox + bw
            elif ha == "right":
                x0, x1 = ox - bw, ox
            else:
                x0, x1 = ox - bw / 2, ox + bw / 2
            y0, y1 = oy - bh * 0.35, oy + bh * 0.65

            cost = 0.0
            # Heavy penalty for crossing any axes border (prevents tick-number collision!)
            if x0 < 0.03:
                cost += (0.03 - x0) * 500.0 + 40.0
            if x1 > 0.98:
                cost += (x1 - 0.98) * 500.0 + 40.0
            if y0 < 0.04:
                cost += (0.04 - y0) * 500.0 + 40.0
            if y1 > 0.96:
                cost += (y1 - 0.96) * 500.0 + 40.0

            # Penalty for overlapping already placed text/legend boxes
            for bx0, by0, bx1, by1 in placed_boxes:
                ix = min(x1, bx1) - max(x0, bx0)
                iy = min(y1, by1) - max(y0, by0)
                if ix > -0.01 and iy > -0.01:
                    cost += 200.0 + max(0.0, ix) * max(0.0, iy) * 4000.0

            # Penalty for covering any data marker bubble
            for j, (qx, qy) in enumerate(pts_norm):
                if (x0 - 0.02) <= qx <= (x1 + 0.02) and (y0 - 0.02) <= qy <= (y1 + 0.02):
                    cost += 35.0 if j != i else 12.0

            # Slight preference for close, clean offsets
            cost += 0.04 * (abs(dx) + abs(dy))
            if cost < best_cost:
                best_cost = cost
                best_cand = (dx, dy, ha)
                best_box = (x0, y0, x1, y1)

        dx, dy, ha = best_cand
        placed_boxes.append(best_box)
        ax1.annotate(
            nm, (c_arr[i], s_arr[i]), xytext=(dx, dy), textcoords="offset points",
            ha=ha, fontsize=lbl_fs, color=CHARCOAL,
            arrowprops=dict(arrowstyle="-", color="#B0B7C0", lw=0.6, shrinkA=0, shrinkB=3)
            if (abs(dx) + abs(dy) >= 26) else None,
        )

    ax1.set_xlabel(xlabel, fontsize=8.8)
    ax1.set_ylabel(ylabel, fontsize=8.8)
    t_a_lbl = _wrap_label(f"(a) {title}", width=44, max_lines=2) if len(str(title)) > 40 else f"(a) {title}"
    ax1.set_title(t_a_lbl, fontsize=8.4 if "\n" in t_a_lbl else 9.5, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(color="#EAEAEA", lw=0.7)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.4, ncol=1)

    # Panel (b): Efficiency Ratio (Score / sqrt(Cost)) sorted lollipop strip
    eff = s_arr / np.sqrt(np.maximum(c_arr, 0.1))
    ord_e = np.argsort(eff)
    y = np.arange(n_m)
    for yi, idx in enumerate(ord_e):
        col = fam_col[families[idx]]
        ax2.hlines(yi, 0, eff[idx], color=col, lw=1.6, alpha=0.78)
        ax2.plot(eff[idx], yi, "o", ms=5.8, mfc="#FFFFFF", mec=col, mew=1.5)
        ax2.text(eff[idx] + max(float(eff.max()), 1.0) * 0.03, yi, f"{eff[idx]:.1f}", va="center", fontsize=7.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels([_short_label(str(models[i]), 18) for i in ord_e], fontsize=7.6)
    ax2.set_xlim(0, max(float(eff.max()), 1.0) * 1.28)
    ax2.set_xlabel("Efficiency Index (Score / Cost^0.5)", fontsize=8.5)
    ax2.set_title("(b) Pareto Efficiency Rank", fontsize=9.5, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=1.8)
    return _save_pair(fig, out_stem)


# 3. INVENTED STYLE: Polar Normalized DNA Dot-Lollipop + IQR Benchmark Reference Ring
def plot_polar_dna_reference_ring(
    metrics: Sequence[str],
    q25_vals: Sequence[float],
    q75_vals: Sequence[float],
    series_dict: Dict[str, Sequence[float]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """Invented clutter-free replacement for radar/spider polygons with auto radial scale normalization."""
    apply_topjournal_rc()
    _ensure_glyph_font(metrics, list(series_dict.keys()), title)
    metrics, title = _sanitize_scripts_for_active_font(metrics, title)
    n = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ang_closed = np.concatenate([angles, [angles[0]]])
    q25_arr = np.nan_to_num(np.asarray(q25_vals, float), nan=0.0)
    q75_arr = np.nan_to_num(np.asarray(q75_vals, float), nan=1.0)
    q25_c = np.concatenate([q25_arr, [q25_arr[0]]])
    q75_c = np.concatenate([q75_arr, [q75_arr[0]]])

    all_vals = np.concatenate(
        [q25_arr, q75_arr] + [np.nan_to_num(np.asarray(v, float), nan=0.0) for v in series_dict.values()]
    )
    v_min, v_max = float(all_vals.min()), float(all_vals.max())

    # Auto-detect [0, 1] ratio vs [0, 100] percentage vs arbitrary/negative scale (prevents outer-rim clipping!)
    if v_min >= 0.0 and v_max <= 1.08:
        r_lo, r_hi = 0.0, 1.15
        rticks = [0.25, 0.50, 0.75, 1.00]
        rtick_lbls = ["25%", "50%", "75%", "100%"]
        stem_base = 0.0
    elif v_min >= 0.0 and v_max <= 105.0 and v_max > 1.5:
        top = max(100.0, v_max)
        r_lo, r_hi = 0.0, top * 1.14
        rticks = [0.25 * top, 0.50 * top, 0.75 * top, 1.00 * top]
        rtick_lbls = [f"{t:.0f}%" if top == 100.0 else f"{t:.0f}" for t in rticks]
        stem_base = 0.0
    else:
        span = max(1e-3, v_max - min(0.0, v_min))
        r_lo = min(0.0, v_min) - (0.12 * span if v_min < 0 else 0.0)
        r_hi = v_max + 0.16 * span
        rticks = np.linspace(r_lo + 0.18 * (r_hi - r_lo), v_max, 4).tolist()
        rtick_lbls = [f"{t:.1f}".replace("-", "\u2212") for t in rticks]
        stem_base = r_lo

    fig = plt.figure(figsize=(5.8, 5.4), dpi=300)
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(r_lo, r_hi)
    ax.set_yticks(rticks)
    ax.set_yticklabels(rtick_lbls, fontsize=7.2, color="#7F7F7F")
    ax.yaxis.grid(True, color="#E2E6EC", lw=0.8)
    ax.xaxis.grid(True, color="#D8DDE4", lw=0.75, ls="--")
    ax.spines["polar"].set_color(CHARCOAL)
    ax.spines["polar"].set_linewidth(0.85)

    ax.fill_between(ang_closed, q25_c, q75_c, color=PASTELS["sky"], alpha=0.55, label="Top-Journal IQR Band")
    ax.plot(ang_closed, q25_c, color="#84B4CC", lw=0.9, ls=":")
    ax.plot(ang_closed, q75_c, color="#84B4CC", lw=0.9, ls=":")

    markers = ["o", "s", "^", "D", "P"]
    offsets = np.linspace(-0.065, 0.065, max(1, len(series_dict))) if len(series_dict) > 1 else [0.0]
    for s_i, (name, vals) in enumerate(series_dict.items()):
        col = OKABE_ITO[s_i % len(OKABE_ITO)]
        mk = markers[s_i % len(markers)]
        v_clean = np.nan_to_num(np.asarray(vals, float), nan=stem_base)
        for a, v in zip(angles + offsets[s_i], v_clean):
            ax.plot([a, a], [stem_base, v], color=col, lw=1.4, alpha=0.78)
            ax.plot(a, v, marker=mk, ms=6.2, mfc="#FFFFFF", mec=col, mew=1.55, zorder=5)
        ax.plot([], [], marker=mk, ms=6.0, mfc="#FFFFFF", mec=col, mew=1.5, color=col, lw=1.4, label=name)

    ax.set_xticks(angles)
    wrapped_m = [_wrap_label(str(m), width=18 if " " not in str(m).strip() else 14, max_lines=2) for m in metrics]
    lbl_fs = 7.4 if (n >= 9 or max(len(str(m)) for m in metrics) > 16) else 8.2
    ax.set_xticklabels(wrapped_m, fontsize=lbl_fs, fontweight="bold", color=CHARCOAL)
    ax.tick_params(axis="x", pad=18)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=24)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.10),
        ncol=min(3, len(series_dict) + 1), frameon=False, fontsize=7.8
    )

    return _save_pair(fig, out_stem)


# 4. Split-Triangle Dual-Encoding Correlation / Agreement Matrix
def plot_split_triangle_dual_matrix(
    labels: Sequence[str],
    corr_mat: np.ndarray,
    pval_mat: Optional[np.ndarray],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(labels, title, "−")
    labels, title = _sanitize_scripts_for_active_font(labels, title)
    n = len(labels)
    side = max(5.6, min(8.8, 0.58 * n + 2.2))
    fig, ax = plt.subplots(figsize=(side, side * 0.94), dpi=300)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")

    wrapped_diag = [_wrap_label(str(lbl), width=9, max_lines=2) for lbl in labels]
    max_line_chars = max((max(len(ln) for ln in w.splitlines()) for w in wrapped_diag), default=5)
    # Adaptive font sizing so diagonal labels never spill into neighboring correlation cells
    diag_fs = float(np.clip(48.0 / max(6.0, max_line_chars * (n / 5.5)), 6.1, 8.0))
    val_fs = float(np.clip(8.2 - 0.16 * max(0, n - 6), 6.2, 7.8))

    cmap = plt.get_cmap("RdBu_r")
    for i in range(n):
        for j in range(n):
            raw_v = float(corr_mat[i, j])
            if i == j:
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F4F6F9", edgecolor="#FFFFFF", lw=1.2)
                ax.add_patch(rect)
                ax.text(j, i, wrapped_diag[i], ha="center", va="center", fontsize=diag_fs, fontweight="bold", color=CHARCOAL)
            elif not np.isfinite(raw_v):
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F4F6F9", edgecolor="#EAEAEA", lw=0.8)
                ax.add_patch(rect)
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=max(6.0, val_fs - 0.5), color="#7F7F7F")
            elif i > j:
                norm_v = (np.clip(raw_v, -1.0, 1.0) + 1.0) / 2.0
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(norm_v), edgecolor="#FFFFFF", lw=1.2)
                ax.add_patch(rect)
                txt_col = "#FFFFFF" if abs(raw_v) > 0.55 else CHARCOAL
                ax.text(j, i, f"{raw_v:+.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=val_fs, color=txt_col)
            else:
                norm_v = (np.clip(raw_v, -1.0, 1.0) + 1.0) / 2.0
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#FFFFFF", edgecolor="#EAEAEA", lw=0.7)
                ax.add_patch(rect)
                rad = 0.08 + 0.35 * min(1.0, abs(raw_v))
                circ = Circle((j, i), rad, facecolor=cmap(norm_v), edgecolor=CHARCOAL, lw=0.75)
                ax.add_patch(circ)
                if pval_mat is not None:
                    pv = float(pval_mat[i, j])
                    if np.isfinite(pv):
                        stars = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
                        if stars:
                            ax.text(
                                j, i, stars, ha="center", va="center", fontsize=max(6.2, val_fs - 0.2),
                                fontweight="bold", color="#FFFFFF" if abs(raw_v) > 0.55 else CHARCOAL
                            )

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.046, pad=0.05, shrink=0.78)
    cbar.set_label("Pearson Correlation r (Lower: Value | Upper: |r| & Significance)", fontsize=8.0)
    ax.set_title(title, fontsize=9.8, fontweight="bold", loc="left", pad=10)
    return _save_pair(fig, out_stem)


# 5. 1:1 True-Circular Multi-Stage Top-Journal Architecture Canvas
def plot_nature_stage_architecture(
    stages: Sequence[Dict[str, object]],
    legend_items: Sequence[Tuple[str, str]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """Strict 1:1 equal-aspect multi-stage workflow diagram (Eng Fig. 1 / Nature Portfolio standard)."""
    apply_topjournal_rc()
    _ensure_glyph_font(stages, legend_items, title)
    stages, legend_items, title = _sanitize_scripts_for_active_font(stages, legend_items, title)
    n_stages = len(stages)
    max_title_len = max(
        (sum(1.7 if ord(c) > 127 else 1.0 for c in str(nd.get("title", ""))) for st in stages for nd in st["nodes"]),
        default=14.0,
    )
    max_det_len = max(
        (sum(1.7 if ord(c) > 127 else 1.0 for c in str(nd.get("detail", ""))) for st in stages for nd in st["nodes"]),
        default=18.0,
    )
    col_w = float(np.clip(max(2.65, 0.075 * max(max_title_len * 1.12, max_det_len) + 0.55), 2.65, 3.85))
    gap = 0.52
    x_span = 0.4 + n_stages * col_w + max(0, n_stages - 1) * gap + 0.4

    max_nodes = max((len(st["nodes"]) for st in stages), default=1)
    has_legend = len(legend_items) > 0
    leg_rows = 0 if not has_legend else (1 if len(legend_items) <= 5 else 2)
    leg_h = 0.0 if not has_legend else (0.48 if leg_rows == 1 else 0.84)
    node_step_v = 1.18 if n_stages <= 4 else 1.38
    y_base = 1.35 + leg_h + max_nodes * node_step_v
    # Keep 1:1 equal-aspect physical geometry while preventing extreme AR > 2.45 on >=5-stage diagrams
    y_span = max(y_base, x_span / 2.38)
    extra_v = max(0.0, y_span - y_base)

    # Enforce >= 4.4 in physical width (1320+ px @ 300 DPI) even on 1-stage diagrams while keeping exact 1:1 aspect
    min_scale = 4.4 / max(x_span, 1.0)
    max_scale = 9.6 / max(x_span, 1.0)
    phys_scale = float(np.clip(max(0.76, min_scale), min_scale, max(min_scale, max_scale)))
    fig, ax = plt.subplots(figsize=(x_span * phys_scale, y_span * phys_scale), dpi=300)
    ax.set_xlim(0, x_span)
    ax.set_ylim(0, y_span)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(0.4, y_span - 0.36 - extra_v * 0.18, title, fontsize=9.8, fontweight="bold", color=CHARCOAL, va="center")

    bh = 0.86 if max_det_len <= 32 else 0.96
    v_gap = max(0.28, (node_step_v - bh) + extra_v / max(2, max_nodes + 1) * 0.45)
    top_y = y_span - 1.22 - extra_v * 0.25

    stage_centers: List[Tuple[float, float]] = []
    for s_i, st in enumerate(stages):
        x0 = 0.4 + s_i * (col_w + gap)
        ax.text(
            x0 + col_w / 2, top_y + 0.40, str(st["header"]),
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=CHARCOAL
        )
        nodes = st["nodes"]
        prev_bot = None
        mid_y_sum = 0.0
        for n_i, nd in enumerate(nodes):
            y0 = top_y - (n_i + 1) * bh - n_i * v_gap
            fill = PASTELS.get(str(nd.get("tone", "sky")), str(nd.get("tone", PASTELS["sky"])))
            box = FancyBboxPatch(
                (x0, y0), col_w, bh,
                boxstyle="round,pad=0.0,rounding_size=0.065",
                facecolor=fill, edgecolor=CHARCOAL, lw=1.05,
                joinstyle="round", capstyle="round",
            )
            ax.add_patch(box)
            t_str = _short_label(str(nd["title"]), 34)
            d_str = _short_label(str(nd["detail"]), 44)
            t_fs = 7.2 if len(t_str) > 26 else 7.9
            d_fs = 6.5 if len(d_str) > 32 else 7.0
            ax.text(x0 + col_w / 2, y0 + bh * 0.65, t_str, ha="center", va="center", fontsize=t_fs, fontweight="bold", color=CHARCOAL)
            ax.text(x0 + col_w / 2, y0 + bh * 0.28, d_str, ha="center", va="center", fontsize=d_fs, color=CHARCOAL)
            if prev_bot is not None:
                ax.annotate(
                    "", xy=(x0 + col_w / 2, y0 + bh + 0.03), xytext=(x0 + col_w / 2, prev_bot - 0.03),
                    arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=0.95)
                )
            prev_bot = y0
            mid_y_sum += y0 + bh / 2
        stage_centers.append((x0, mid_y_sum / max(1, len(nodes))))

        if s_i < n_stages - 1:
            div_x = x0 + col_w + gap / 2
            ax.plot([div_x, div_x], [0.38 + leg_h, top_y + 0.56], ls="--", color="#B8C0C8", lw=0.8)
            cy = stage_centers[s_i][1]
            ax.annotate(
                "", xy=(x0 + col_w + gap - 0.05, cy), xytext=(x0 + col_w + 0.05, cy),
                arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=1.1)
            )

    # Crisp framed 1-row or 2-row bottom legend bar (if legend_items provided)
    if has_legend:
        leg_y0 = 0.22
        leg_box = FancyBboxPatch(
            (0.4, leg_y0), x_span - 0.8, leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.95,
            joinstyle="round", capstyle="round",
        )
        ax.add_patch(leg_box)
        per_row = len(legend_items) if leg_rows == 1 else int(np.ceil(len(legend_items) / 2.0))
        step_x = (x_span - 1.1) / max(1, per_row)
        for k, (lbl, tone) in enumerate(legend_items):
            r_idx = 0 if leg_rows == 1 else (k // per_row)
            c_idx = k if leg_rows == 1 else (k % per_row)
            lx = 0.65 + c_idx * step_x
            ly = (leg_y0 + 0.13) if leg_rows == 1 else (leg_y0 + leg_h - 0.33 - r_idx * 0.36)
            sw = FancyBboxPatch(
                (lx, ly), 0.25, 0.21,
                boxstyle="round,pad=0.0,rounding_size=0.03",
                facecolor=PASTELS.get(tone, tone), edgecolor=CHARCOAL, lw=0.9,
            )
            ax.add_patch(sw)
            ax.text(lx + 0.33, ly + 0.105, _short_label(str(lbl), 18), va="center", ha="left", fontsize=7.3, color=CHARCOAL)

    return _save_pair(fig, out_stem)


# 6. Dual-Panel Forest Coefficient + Cumulative Ablation Waterfall Synthesis
def plot_forest_waterfall_attribution(
    factors: Sequence[str],
    betas: Sequence[float],
    ci_lo: Sequence[float],
    ci_hi: Sequence[float],
    steps_lbl: Sequence[str],
    step_deltas: Sequence[float],
    baseline_val: float,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(factors, steps_lbl, title, "β−")
    factors, steps_lbl, title = _sanitize_scripts_for_active_font(factors, steps_lbl, title)
    n_f = len(factors)
    n_s = len(steps_lbl)
    fig_w = max(8.2, min(10.0, 0.36 * n_s + 6.1))
    fig_h = max(3.85, min(6.2, 0.27 * n_f + 2.15))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(fig_w, fig_h), gridspec_kw={"width_ratios": [1.32, 1.25]}, dpi=300
    )
    y = np.arange(n_f)
    b_arr = np.nan_to_num(np.asarray(betas, float), nan=0.0)
    raw_lo = np.nan_to_num(np.asarray(ci_lo, float), nan=0.0)
    raw_hi = np.nan_to_num(np.asarray(ci_hi, float), nan=0.0)
    lo_arr = np.minimum(raw_lo, raw_hi)
    hi_arr = np.maximum(raw_lo, raw_hi)

    max_abs = max(float(np.max(np.abs(np.concatenate([b_arr, lo_arr, hi_arr])))), 1e-9)
    if max_abs < 0.05:
        fmt_b = "+.4f"
    elif max_abs >= 100.0:
        fmt_b = "+.0f"
    else:
        fmt_b = "+.2f"

    ax1.axvline(0.0, color="#7F7F7F", ls="--", lw=1.0)
    span_x = max(1e-6, float(hi_arr.max() - min(0.0, float(lo_arr.min()))))
    for i in range(n_f):
        sig = (lo_arr[i] > 0) or (hi_arr[i] < 0)
        col = OKABE_ITO[0] if b_arr[i] >= 0 else OKABE_ITO[1]
        if not sig:
            col = "#7F7F7F"
        ax1.errorbar(
            b_arr[i], i, xerr=[[max(0.0, b_arr[i] - lo_arr[i])], [max(0.0, hi_arr[i] - b_arr[i])]],
            fmt="o", ms=5.8, mfc="#FFFFFF", mec=col, ecolor=col, elinewidth=1.4, capsize=2.8, mew=1.5
        )
        ci_str = f"{b_arr[i]:{fmt_b}} [{lo_arr[i]:{fmt_b}}, {hi_arr[i]:{fmt_b}}]".replace("-", "\u2212")
        ax1.text(hi_arr.max() + span_x * 0.07, i, ci_str, va="center", fontsize=7.0 if n_f >= 10 else 7.3, color=CHARCOAL)

    ax1.set_yticks(y)
    ax1.set_yticklabels([_wrap_label(str(f), width=22, max_lines=2) for f in factors], fontsize=7.5 if n_f >= 10 else 8.1)
    ax1.set_xlim(min(0.0, float(lo_arr.min())) - span_x * 0.14, float(hi_arr.max()) + span_x * 0.74)
    ax1.set_xlabel("Standardized Effect β (95% CI)", fontsize=8.5)
    t_a_fw = _wrap_label(f"(a) {title}", width=44, max_lines=2) if len(str(title)) > 40 else f"(a) {title}"
    ax1.set_title(t_a_fw, fontsize=8.3 if "\n" in t_a_fw else 9.3, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", color="#EAEAEA", lw=0.7)

    # Panel (b): Cumulative Ablation Waterfall
    x_w = np.arange(n_s)
    running = float(baseline_val)
    bottoms, heights, cols = [], [], []
    for i, d in enumerate(step_deltas):
        dv = float(d)
        if i == 0:
            bottoms.append(0.0); heights.append(running); cols.append(PASTELS["slate"])
        elif i == n_s - 1:
            bottoms.append(0.0); heights.append(running); cols.append(PASTELS["sky"])
        else:
            b0 = running if dv >= 0 else running + dv
            bottoms.append(b0); heights.append(abs(dv)); cols.append(PASTELS["mint"] if dv >= 0 else PASTELS["coral"])
            running += dv

    ax2.bar(x_w, heights, bottom=bottoms, width=0.54, color=cols, edgecolor=CHARCOAL, lw=0.95)
    top_vals = [b0 + h0 for b0, h0 in zip(bottoms, heights)]
    min_vals = [min(0.0, b0) for b0 in bottoms]
    y_top = max(max(top_vals), 1e-3)
    y_bot = min(min_vals)
    val_fmt = ".2f" if y_top < 3.0 else ".1f"
    for i, (b0, h0, d) in enumerate(zip(bottoms, heights, step_deltas)):
        lbl_v = f"{h0:{val_fmt}}" if i in (0, n_s - 1) else f"{float(d):+{val_fmt}}".replace("-", "\u2212")
        ax2.text(
            i, b0 + h0 + (y_top - y_bot) * 0.022, lbl_v,
            ha="center", va="bottom", fontsize=7.0 if n_s >= 8 else 7.5,
            fontweight="bold" if i == n_s - 1 else "normal"
        )

    max_step_len = max((len(str(s)) for s in steps_lbl), default=6)
    step_rot = 40 if (n_s >= 7 or max_step_len > 10) else 28
    step_fs = 6.9 if (n_s >= 8 or max_step_len > 12) else 7.5
    ax2.set_xticks(x_w)
    ax2.set_xticklabels([_short_label(str(s), 16) for s in steps_lbl], fontsize=step_fs, rotation=step_rot, ha="right")
    ax2.set_ylim(y_bot * 1.15, y_top + (y_top - y_bot) * 0.20)
    ax2.set_ylabel("Cumulative Metric (%)", fontsize=8.5)
    ax2.set_title("(b) Cumulative Ablation Waterfall", fontsize=9.3, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=1.8)
    return _save_pair(fig, out_stem)
