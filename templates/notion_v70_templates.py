"""Three additional publication figure paradigms (V7.0 · Arial-first · RdBu-8 + Slate).

General-purpose, domain-agnostic plotting functions with zero non-standard glyph dependencies:
  1. `plot_radial_chord_microforms`   — Borderless source-colored radial chord diagram (left)
     paired with 3-seed stability stems, shrinkage bars, and stacked artifact cards (right).
  2. `plot_zero_inflated_comparison`  — Side-by-side demonstration of why naive smooth KDE
     misleads on zero-inflated discrete counts vs. discrete grouped bars & paired bootstrap.
  3. `plot_3d_tensor_architecture`    — Dashed-swimlane multi-scale neural architecture with
     3D isometric tensor pyramid (P1-P5), 1D scalar-level gate zoom inset, pure vector
     add/gate badges (no Unicode tofu risk in Arial), and numbered stage ribbon strip.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path as MplPath
import numpy as np
from scipy.stats import gaussian_kde

from templates.topjournal_styles import CHARCOAL, RDBU8_SLATE, _ensure_glyph_font, apply_topjournal_rc


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", colors=CHARCOAL, labelsize=7.0, width=0.8)


def _save_outputs(
    fig: plt.Figure,
    png_path: str | Path,
    pdf_path: Optional[str | Path],
    svg_path: Optional[str | Path],
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    png_p = Path(png_path)
    png_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_p, dpi=300, facecolor="#FFFFFF")
    out["png"] = str(png_p)
    if pdf_path:
        pdf_p = Path(pdf_path)
        pdf_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_p, facecolor="#FFFFFF")
        out["pdf"] = str(pdf_p)
    if svg_path:
        svg_p = Path(svg_path)
        svg_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(svg_p, facecolor="#FFFFFF")
        out["svg"] = str(svg_p)
    plt.close(fig)
    return out


def _draw_iso_slab(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    d: float,
    fc: str,
    ec: str = CHARCOAL,
    lw: float = 0.80,
    z: int = 3,
) -> None:
    dx, dy = d * 0.72, d * 0.56
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))
    top_pts = [(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    ax.add_patch(Polygon(top_pts, facecolor="#FFFFFF", edgecolor=ec, lw=lw * 0.85, zorder=z))
    ax.add_patch(Polygon(top_pts, facecolor=fc, alpha=0.68, edgecolor="none", zorder=z))
    side_pts = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    ax.add_patch(Polygon(side_pts, facecolor=fc, edgecolor=ec, lw=lw * 0.85, zorder=z))
    ax.add_patch(Polygon(side_pts, facecolor=CHARCOAL, alpha=0.14, edgecolor="none", zorder=z))


def plot_radial_chord_microforms(
    source_labels: Sequence[str] = ("Factor A only", "Factor B only", "A + B synergy", "Conflict mode"),
    target_labels: Sequence[str] = ("Small recall", "Peak F1", "Tail precision", "Loc. error", "Bg. FP", "Latency"),
    flows: Sequence[Tuple[int, int, float]] = (
        (0, 0, 0.42), (0, 1, 0.30), (1, 1, 0.25), (1, 3, 0.35),
        (2, 0, 0.50), (2, 1, 0.38), (2, 2, 0.34),
        (3, 3, 0.32), (3, 4, 0.45), (3, 5, 0.28),
    ),
    seed_gains: Sequence[Tuple[str, float]] = (("Seed 0", 1.82), ("Seed 1", 2.04), ("Seed 2", 1.93)),
    shrinkage_pair: Sequence[Tuple[str, float]] = (("Head A", -1.52), ("Head B", -0.05)),
    artifact_cards: Sequence[Tuple[str, str]] = (("ONNX", "INT8/FP16"), ("RUNS", "3 seeds"), ("HASH", "SHA-256")),
    title: str = "Factorial interaction flows and compact verification microforms (synthetic demo)",
    subtitle: str = "Borderless source-colored ribbons paired with 3-seed stability, shrinkage bars, and artifact cards",
    png_path: str | Path = "radial_chord_microforms.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Render borderless source-colored radial chord diagram + 3 compact data microforms."""
    apply_topjournal_rc()
    _ensure_glyph_font(title, subtitle, list(source_labels), list(target_labels), [x[0] for x in seed_gains])

    src_colors = [RDBU8_SLATE["blue_strong"], RDBU8_SLATE["slate_dark"], RDBU8_SLATE["blue_deep"], RDBU8_SLATE["red_strong"]]
    tgt_colors = [
        RDBU8_SLATE["blue_deep"], RDBU8_SLATE["blue_strong"], RDBU8_SLATE["blue_mid"],
        RDBU8_SLATE["slate_dark"], RDBU8_SLATE["red_strong"], RDBU8_SLATE["red_deep"],
    ]
    n_s, n_t = len(source_labels), len(target_labels)
    s_spans = np.linspace(112, 246, n_s + 1)
    half_t = max(1, n_t // 2)
    t_top = np.linspace(84, 12, half_t + 1)
    t_bot = np.linspace(-6, -78, (n_t - half_t) + 1)
    t_arcs: List[Tuple[float, float]] = (
        [(float(t_top[i + 1]), float(t_top[i])) for i in range(half_t)]
        + [(float(t_bot[i + 1]), float(t_bot[i])) for i in range(n_t - half_t)]
    )

    fig = plt.figure(figsize=(7.60, 4.15), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.02, 0.04, 0.62, 0.84])
    ax.set_aspect("equal")
    ax.set_xlim(-1.48, 1.48)
    ax.set_ylim(-1.26, 1.26)
    ax.axis("off")

    fig.text(0.03, 0.95, title, fontsize=9.3, fontweight="bold", color="#11161C", va="top")
    fig.text(0.03, 0.90, subtitle, fontsize=6.6, color="#52606D", va="top")

    r_in, r_out = 0.50, 0.57
    ax.add_patch(Wedge((0, 0), 0.72, 102, 256, width=0.31, facecolor="#F1F4F7", edgecolor="none", zorder=0))
    ax.text(-1.24, 0.0, "Factorial sources", rotation=90, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#52606D")

    s_arcs: List[Tuple[float, float, str]] = []
    for i, sname in enumerate(source_labels):
        a0, a1 = float(s_spans[i]) + 2.0, float(s_spans[i + 1]) - 2.0
        col = src_colors[i % len(src_colors)]
        s_arcs.append((a0, a1, col))
        ax.add_patch(Wedge((0, 0), r_out, a0, a1, width=r_out - r_in, facecolor=col, edgecolor="none", zorder=3))
        am = math.radians(0.5 * (a0 + a1))
        ang = math.degrees(am)
        rot = ang - 180 if 90 < ang < 270 else ang
        ax.text(0.61 * math.cos(am), 0.61 * math.sin(am), sname, ha="right", va="center",
                rotation=rot, rotation_mode="anchor", fontsize=6.2, fontweight="bold", color=CHARCOAL)

    for j, tname in enumerate(target_labels):
        a0, a1 = t_arcs[j]
        a0, a1 = a0 + 2.0, a1 - 2.0
        t_arcs[j] = (a0, a1)
        col = tgt_colors[j % len(tgt_colors)]
        ax.add_patch(Wedge((0, 0), r_out, a0, a1, width=r_out - r_in, facecolor=col, edgecolor="none", zorder=3))
        am = math.radians(0.5 * (a0 + a1))
        ax.text(0.625 * math.cos(am), 0.625 * math.sin(am), tname, ha="left", va="center",
                rotation=0.5 * (a0 + a1), rotation_mode="anchor", fontsize=6.3, color=CHARCOAL)

    r_br = 1.07
    for g_label, a0, a1, gcol, is_bottom in (
        ("Gain (+Δδ)", 10, 86, RDBU8_SLATE["blue_deep"], False),
        ("Trade-off", -80, -4, RDBU8_SLATE["red_strong"], True),
    ):
        ts = np.linspace(math.radians(a0), math.radians(a1), 80)
        ax.plot(r_br * np.cos(ts), r_br * np.sin(ts), color=gcol, lw=1.05, solid_capstyle="round", zorder=4)
        ax.scatter([r_br * math.cos(math.radians(a0)), r_br * math.cos(math.radians(a1))],
                   [r_br * math.sin(math.radians(a0)), r_br * math.sin(math.radians(a1))], s=10, color=gcol, zorder=5)
        am = math.radians(0.5 * (a0 + a1))
        rot = 0.5 * (a0 + a1) - 90.0 + (180.0 if is_bottom else 0.0)
        ax.text((r_br + 0.09) * math.cos(am), (r_br + 0.09) * math.sin(am), g_label,
                ha="center", va="center", rotation=rot, fontsize=6.5, fontweight="bold", color=gcol)

    for si, ti, frac in flows:
        sa0, sa1, scol = s_arcs[si]
        ta0, ta1 = t_arcs[ti]
        sa = math.radians(sa0 + (sa1 - sa0) * (0.28 + 0.44 * frac))
        sw = math.radians(max(3.0, (sa1 - sa0) * 0.24 * frac))
        ta = math.radians(ta0 + (ta1 - ta0) * (0.30 + 0.40 * frac))
        tw = math.radians(max(2.5, (ta1 - ta0) * 0.22 * frac))
        p0 = (r_in * math.cos(sa - sw), r_in * math.sin(sa - sw))
        p1 = (r_in * math.cos(sa + sw), r_in * math.sin(sa + sw))
        q0 = (r_in * math.cos(ta + tw), r_in * math.sin(ta + tw))
        q1 = (r_in * math.cos(ta - tw), r_in * math.sin(ta - tw))
        verts = [p0, p1, (0.0, 0.0), q0, q1, (0.0, 0.0), p0]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=scol, edgecolor="none", alpha=0.56, zorder=2))

    ax.text(-1.32, 1.12, "a", fontsize=9.2, fontweight="bold", color="#11161C")

    # Right microforms: (b) 3-seed stems, (c) shrinkage bars, (d) stacked artifact cards
    ax_s = fig.add_axes([0.69, 0.61, 0.27, 0.20])
    vals_s = [v for _, v in seed_gains]
    vmax_s = max(vals_s) if vals_s else 1.0
    for i, (slbl, v) in enumerate(seed_gains):
        ax_s.plot([0, v], [i, i], color=RDBU8_SLATE["blue_strong"], lw=1.6, zorder=2)
        ax_s.scatter([v], [i], s=28, color=RDBU8_SLATE["blue_deep"], edgecolor="#11161C", lw=0.7, zorder=4)
        ax_s.text(v + vmax_s * 0.04, i, f"+{v:.2f} pp", va="center", fontsize=6.4, color=CHARCOAL)
    ax_s.set_yticks(range(len(seed_gains))); ax_s.set_yticklabels([k for k, _ in seed_gains], fontsize=6.6)
    ax_s.set_xlim(0, vmax_s * 1.42); ax_s.set_ylim(-0.6, len(seed_gains) - 0.4)
    ax_s.set_title("3-seed Δ gain", fontsize=7.2, fontweight="bold", loc="left", color=CHARCOAL, pad=3)
    ax_s.text(-0.26, 1.07, "b", transform=ax_s.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    _clean_spines(ax_s)

    ax_sh = fig.add_axes([0.69, 0.34, 0.27, 0.17])
    sh_vals = [v for _, v in shrinkage_pair]
    sh_cols = [RDBU8_SLATE["red_strong"] if v < -0.5 else RDBU8_SLATE["blue_deep"] for v in sh_vals]
    ys_sh = list(reversed(range(len(shrinkage_pair))))
    ax_sh.barh(ys_sh, sh_vals, height=0.52, color=sh_cols, edgecolor=CHARCOAL, lw=0.7)
    ax_sh.axvline(0.0, color=CHARCOAL, lw=0.8)
    min_sh = min(sh_vals + [-1.0])
    for y_pos, (_, dv) in zip(ys_sh, shrinkage_pair):
        txt = f"−{abs(dv):.2f} pp" if dv < 0 else f"+{dv:.2f} pp"
        if dv < -0.5:
            ax_sh.text(dv - 0.06, y_pos, txt, ha="right", va="center", fontsize=6.3, color=RDBU8_SLATE["red_deep"], fontweight="bold")
        else:
            ax_sh.text(max(dv, 0.0) + 0.06, y_pos, txt, ha="left", va="center", fontsize=6.3, color=RDBU8_SLATE["blue_deep"], fontweight="bold")
    ax_sh.set_yticks(ys_sh); ax_sh.set_yticklabels([k for k, _ in shrinkage_pair], fontsize=6.6)
    ax_sh.set_xlim(min_sh * 1.58, 0.95); ax_sh.set_ylim(-0.55, len(shrinkage_pair) - 0.45)
    ax_sh.set_title("Conflict shrinkage", fontsize=7.2, fontweight="bold", loc="left", color=CHARCOAL, pad=3)
    ax_sh.text(-0.26, 1.08, "c", transform=ax_sh.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    _clean_spines(ax_sh)

    ax_k = fig.add_axes([0.67, 0.06, 0.30, 0.19])
    ax_k.set_xlim(0, 3.0); ax_k.set_ylim(0, 1.0); ax_k.axis("off")
    ax_k.text(-0.18, 0.96, "d", fontsize=9.0, fontweight="bold", color="#11161C", va="top")
    card_fills = [RDBU8_SLATE["blue_light"], "#EEF2F6", RDBU8_SLATE["red_light"]]
    for ci, (hdr, sub) in enumerate(artifact_cards[:3]):
        x0 = 0.08 + ci * 0.98
        ax_k.add_patch(FancyBboxPatch((x0 + 0.05, 0.18), 0.78, 0.56, boxstyle="round,pad=0.0,rounding_size=0.06",
                                      facecolor="#FFFFFF", edgecolor=RDBU8_SLATE["slate_mid"], lw=0.7, zorder=1))
        ax_k.add_patch(FancyBboxPatch((x0, 0.11), 0.78, 0.56, boxstyle="round,pad=0.0,rounding_size=0.06",
                                      facecolor=card_fills[ci % 3], edgecolor=CHARCOAL, lw=0.95, zorder=2))
        ax_k.text(x0 + 0.39, 0.46, hdr, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#11161C", zorder=3)
        ax_k.text(x0 + 0.39, 0.25, sub, ha="center", va="center", fontsize=6.0, color=CHARCOAL, zorder=3)

    return _save_outputs(fig, png_path, pdf_path, svg_path)


def plot_zero_inflated_comparison(
    baseline_counts: Sequence[float],
    proposed_counts: Sequence[float],
    title: str = "Zero-inflated counts: why default smooth KDE misleads (synthetic demo)",
    subtitle: str = "Discrete grouped bars preserve exact-zero spikes and non-negativity alongside paired bootstrap excess δ",
    n_boot: int = 2000,
    seed: int = 7,
    png_path: str | Path = "zero_inflated_comparison.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Compare naive smooth KDE (pitfall) vs. discrete bars vs. paired bootstrap mean excess."""
    apply_topjournal_rc()
    base = np.asarray(baseline_counts, dtype=np.float64)
    prop = np.asarray(proposed_counts, dtype=np.float64)
    if base.shape != prop.shape or len(base) < 10:
        raise ValueError("baseline_counts and proposed_counts must have identical shape with >= 10 entries.")
    _ensure_glyph_font(title, subtitle)

    rng = np.random.default_rng(seed)
    excess = base - prop
    n = len(base)
    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.95), dpi=300, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.20, wspace=0.31)
    fig.text(0.075, 0.94, title, fontsize=9.3, fontweight="bold", color="#11161C", va="top")
    fig.text(0.075, 0.875, subtitle, fontsize=6.5, color="#52606D", va="top")

    ax = axes[0]
    hi_x = max(7.0, float(np.percentile(np.concatenate([base, prop]), 99)) + 1.5)
    xg = np.linspace(-2.1, hi_x, 220)
    ax.plot(xg, gaussian_kde(base)(xg), color=RDBU8_SLATE["red_strong"], lw=1.4, ls="--", label="Baseline")
    ax.plot(xg, gaussian_kde(prop)(xg), color=RDBU8_SLATE["blue_deep"], lw=1.4, label="Proposed")
    ax.axvspan(-2.1, 0.0, color="#FDECEC", zorder=0, lw=0)
    ax.axvline(0.0, color=CHARCOAL, lw=0.75, ls=":")
    ax.text(-1.18, 0.36, "Impossible\ncount < 0", ha="center", va="top", fontsize=6.0, color=RDBU8_SLATE["red_deep"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FDECEC", edgecolor="none", alpha=0.88))
    ax.set_xlim(-2.1, hi_x); ax.set_ylim(0, max(0.48, float(gaussian_kde(prop)(0.0)[0]) * 1.15))
    ax.set_xlabel("Error count per sample", fontsize=7.3)
    ax.set_ylabel("KDE density (misleading)", fontsize=7.3)
    ax.set_title("Avoid: default KDE", fontsize=7.4, fontweight="bold", color=RDBU8_SLATE["red_deep"], pad=5)
    ax.text(-0.22, 1.09, "a", transform=ax.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    _clean_spines(ax)

    ax = axes[1]
    bins = np.arange(0, 7)
    b_pct = np.array([np.mean(base == k) * 100 if k < 6 else np.mean(base >= 6) * 100 for k in bins])
    p_pct = np.array([np.mean(prop == k) * 100 if k < 6 else np.mean(prop >= 6) * 100 for k in bins])
    w, off = 0.33, 0.195
    ax.bar(bins - off, b_pct, width=w, color=RDBU8_SLATE["red_light"], edgecolor=RDBU8_SLATE["red_strong"], lw=0.85, label="Baseline")
    ax.bar(bins + off, p_pct, width=w, color=RDBU8_SLATE["blue_deep"], edgecolor=CHARCOAL, lw=0.75, label="Proposed")
    ax.text(0 - off - 0.04, b_pct[0] + 2.4, f"{b_pct[0]:.0f}%", ha="right", va="bottom", fontsize=6.0, color=RDBU8_SLATE["red_deep"])
    ax.text(0 + off + 0.04, p_pct[0] + 2.4, f"{p_pct[0]:.0f}%", ha="left", va="bottom", fontsize=6.0, color=RDBU8_SLATE["blue_deep"], fontweight="bold")
    ax.set_xticks(bins); ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "6+"])
    ax.set_xlim(-1.08, 6.65)
    ax.set_ylim(0, max(82.0, float(max(b_pct[0], p_pct[0])) * 1.24))
    ax.set_xlabel("Exact error count", fontsize=7.3)
    ax.set_ylabel("Samples (%)", fontsize=7.3)
    ax.set_title("Use: discrete bars", fontsize=7.4, fontweight="bold", color=RDBU8_SLATE["blue_deep"], pad=5)
    ax.text(-0.22, 1.09, "b", transform=ax.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    ax.yaxis.grid(True, color="#E6E9EC", lw=0.55); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    _clean_spines(ax)

    ax = axes[2]
    boots = np.array([rng.choice(excess, size=n, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mu = float(excess.mean())
    ax.hist(boots, bins=26, color=RDBU8_SLATE["blue_light"], edgecolor=RDBU8_SLATE["blue_strong"], lw=0.5, density=True)
    ax.axvline(0.0, color=RDBU8_SLATE["slate_dark"], lw=0.9, ls="--")
    ax.axvline(mu, color=RDBU8_SLATE["blue_deep"], lw=1.4)
    ax.axvspan(lo, hi, color=RDBU8_SLATE["blue_mid"], alpha=0.22, zorder=0, lw=0)
    ymax = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, ymax)
    sign_s = f"+{mu:.2f}" if mu >= 0 else f"−{abs(mu):.2f}"
    ax.text(mu, ymax * 0.96, f"μ = {sign_s}\n95% CI [{lo:.2f}, {hi:.2f}]", ha="center", va="top",
            fontsize=6.0, color=RDBU8_SLATE["blue_deep"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))
    ax.set_xlabel("Paired excess δ (Base − Prop)", fontsize=7.3)
    ax.set_ylabel("Bootstrap density", fontsize=7.3)
    ax.set_title(f"Bootstrap B = {n_boot:,}", fontsize=7.4, fontweight="bold", color=CHARCOAL, pad=5)
    ax.text(-0.22, 1.09, "c", transform=ax.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    _clean_spines(ax)

    return _save_outputs(fig, png_path, pdf_path, svg_path)


def plot_3d_tensor_architecture(
    stage_chips: Sequence[Tuple[str, str]] = (
        ("0–1", "Stem"), ("2–4", "PConv"), ("5–6", "C3k2"), ("7–8", "DCAFE"),
        ("9", "SPPF"), ("10–14", "Neck"), ("15–20", "Gate"), ("21", "Head"),
    ),
    title: str = "Multi-scale detection architecture with 3D tensor pyramid and layer ribbon (schematic demo)",
    subtitle: str = "CVD-safe RdBu-8 + Slate accents; dashed swimlanes separate backbone, gated fusion, and decoupled heads",
    png_path: str | Path = "tensor_architecture_3d.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Render 3D isometric tensor-pyramid architecture using pure vector Add/Gate badges."""
    apply_topjournal_rc()
    _ensure_glyph_font(title, subtitle, [c[1] for c in stage_chips])

    fig = plt.figure(figsize=(7.60, 4.48), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.87])
    ax.set_xlim(0.0, 10.0); ax.set_ylim(0.0, 5.40)
    ax.set_aspect("equal"); ax.axis("off")

    fig.text(0.03, 0.960, title, fontsize=9.2, fontweight="bold", color="#11161C", va="top")
    fig.text(0.03, 0.912, subtitle, fontsize=6.5, color="#52606D", va="top")

    lanes = [
        (0.20, 1.32, 2.75, 2.95, "#F5F8FB", RDBU8_SLATE["blue_strong"], "Backbone (P1–P5)"),
        (3.15, 1.32, 3.65, 2.95, "#F7F8FA", RDBU8_SLATE["slate_dark"], "Gated fusion"),
        (7.00, 1.32, 2.80, 2.95, "#FDF7F5", RDBU8_SLATE["red_strong"], "Decoupled head"),
    ]
    for lx, ly, lw, lh, fc, ec, ltitle in lanes:
        ax.add_patch(FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0.0,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, lw=0.85, ls=(0, (4, 3)), zorder=0))
        ax.text(lx + 0.14, ly + lh - 0.22, ltitle, fontsize=6.6, fontweight="bold", color=ec, va="center")

    # Zoom inset shifted right & given generous vertical clearance above 'Gated fusion' dashed border
    ax.add_patch(FancyBboxPatch((4.55, 4.56), 3.15, 0.66, boxstyle="round,pad=0.0,rounding_size=0.08",
                                facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.75, ls=(0, (3, 2)), zorder=1))
    ax.text(4.72, 5.04, "SCALAR-LEVEL GATE  (1D weights)", fontsize=6.0, fontweight="bold", color=CHARCOAL, va="center")
    seg_w = [0.25, 0.17, 0.32, 0.21, 0.37, 0.19, 0.29, 0.23, 0.34, 0.21]
    seg_c = [
        RDBU8_SLATE["blue_deep"], RDBU8_SLATE["slate_light"], RDBU8_SLATE["blue_strong"], RDBU8_SLATE["red_strong"],
        RDBU8_SLATE["blue_deep"], RDBU8_SLATE["slate_light"], RDBU8_SLATE["blue_mid"], RDBU8_SLATE["red_light"],
        RDBU8_SLATE["blue_strong"], RDBU8_SLATE["slate_mid"],
    ]
    sx = 4.835
    for sw, sc in zip(seg_w, seg_c):
        ax.add_patch(Rectangle((sx, 4.67), sw, 0.22, facecolor=sc, edgecolor="#FFFFFF", lw=0.6, zorder=2))
        sx += sw
    ax.plot([4.92, 4.80], [2.90, 4.56], color="#64748B", lw=0.65, ls="--", zorder=1)
    ax.plot([5.05, 6.72], [2.90, 4.56], color="#64748B", lw=0.65, ls="--", zorder=1)

    slabs = [
        (0.45, 1.85, 0.18, 1.65, 0.30, RDBU8_SLATE["slate_light"], "P1"),
        (0.95, 2.00, 0.22, 1.32, 0.28, RDBU8_SLATE["blue_light"], "P2"),
        (1.48, 2.15, 0.26, 1.02, 0.26, RDBU8_SLATE["blue_mid"], "P3"),
        (2.02, 2.30, 0.30, 0.74, 0.24, RDBU8_SLATE["blue_strong"], "P4"),
        (2.50, 2.42, 0.28, 0.50, 0.20, RDBU8_SLATE["blue_deep"], "P5"),
    ]
    for x, y, w, h, d, fc, lbl in slabs:
        _draw_iso_slab(ax, x, y, w, h, d, fc, lw=0.75, z=3)
        ax.text(x + w / 2, y - 0.18, lbl, ha="center", va="top", fontsize=6.1, fontweight="bold", color=CHARCOAL)
    for x0, x1 in ((0.68, 0.92), (1.22, 1.45), (1.79, 1.99), (2.36, 2.47)):
        ax.annotate("", xy=(x1, 2.66), xytext=(x0, 2.66), arrowprops=dict(arrowstyle="-|>", lw=0.85, color=CHARCOAL, mutation_scale=7))

    ax.add_patch(FancyBboxPatch((3.42, 2.35), 0.95, 0.64, boxstyle="round,pad=0.0,rounding_size=0.06",
                                facecolor="#FFFFFF", edgecolor=RDBU8_SLATE["blue_deep"], lw=1.05, zorder=3))
    ax.text(3.895, 2.75, "PartialConv", ha="center", va="center", fontsize=6.4, fontweight="bold", color=RDBU8_SLATE["blue_deep"], zorder=4)
    ax.text(3.895, 2.52, "1/4 spatial ch.", ha="center", va="center", fontsize=6.0, color="#52606D", zorder=4)

    # Pure vector gate badge (circle + filled center dot)
    ax.add_patch(Circle((4.95, 2.67), 0.20, facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=1.0, zorder=4))
    ax.add_patch(Circle((4.95, 2.67), 0.055, facecolor=RDBU8_SLATE["blue_deep"], edgecolor="none", zorder=5))
    ax.text(4.95, 2.30, "Gate", ha="center", va="top", fontsize=6.1, color=CHARCOAL)

    ax.add_patch(FancyBboxPatch((5.55, 2.35), 0.98, 0.64, boxstyle="round,pad=0.0,rounding_size=0.06",
                                facecolor=RDBU8_SLATE["blue_light"], edgecolor=CHARCOAL, lw=0.95, zorder=3))
    ax.text(6.04, 2.75, "CA-Fusion", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#11161C", zorder=4)
    ax.text(6.04, 2.52, "multi-scale", ha="center", va="center", fontsize=6.0, color=CHARCOAL, zorder=4)

    # Residual skip + pure vector add badge (circle + crisp cross)
    ax.annotate("", xy=(6.04, 2.32), xytext=(3.895, 2.32),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.45", lw=0.85, color=RDBU8_SLATE["slate_dark"], ls="--", mutation_scale=7))
    ax.add_patch(Circle((4.97, 1.72), 0.16, facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.85, zorder=4))
    ax.plot([4.88, 5.06], [1.72, 1.72], color=CHARCOAL, lw=1.0, zorder=5)
    ax.plot([4.97, 4.97], [1.63, 1.81], color=CHARCOAL, lw=1.0, zorder=5)

    for x0, x1 in ((2.88, 3.40), (4.39, 4.74), (5.16, 5.53), (6.55, 7.20)):
        ax.annotate("", xy=(x1, 2.67), xytext=(x0, 2.67), arrowprops=dict(arrowstyle="-|>", lw=0.95, color=CHARCOAL, mutation_scale=8))

    for by, lbl, sub, fc, ec in (
        (3.05, "Cls branch", "focal / BCE", RDBU8_SLATE["red_light"], RDBU8_SLATE["red_strong"]),
        (1.98, "Box branch", "CIoU + DFL", RDBU8_SLATE["blue_light"], RDBU8_SLATE["blue_deep"]),
    ):
        ax.add_patch(FancyBboxPatch((7.22, by), 1.15, 0.62, boxstyle="round,pad=0.0,rounding_size=0.06", facecolor=fc, edgecolor=ec, lw=0.95, zorder=3))
        ax.text(7.795, by + 0.39, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#11161C", zorder=4)
        ax.text(7.795, by + 0.17, sub, ha="center", va="center", fontsize=6.0, color=CHARCOAL, zorder=4)
        ax.annotate("", xy=(8.68, 2.82), xytext=(8.39, by + 0.31), arrowprops=dict(arrowstyle="-|>", lw=0.85, color=ec, mutation_scale=7))

    ax.add_patch(FancyBboxPatch((8.70, 2.22), 0.90, 1.18, boxstyle="round,pad=0.0,rounding_size=0.06", facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.95, zorder=3))
    ax.add_patch(Rectangle((8.82, 2.52), 0.36, 0.44, facecolor="none", edgecolor=RDBU8_SLATE["blue_deep"], lw=1.1, zorder=4))
    ax.add_patch(Rectangle((9.12, 2.72), 0.34, 0.50, facecolor="none", edgecolor=RDBU8_SLATE["red_strong"], lw=1.1, zorder=4))
    ax.text(9.15, 2.36, "Preds+Conf", ha="center", va="center", fontsize=6.0, color=CHARCOAL, fontweight="bold", zorder=4)

    ax.text(0.20, 0.98, "Layer ribbon (numbered YAML stage map):", fontsize=6.2, fontweight="bold", color="#52606D", va="center")
    chip_fills = [
        RDBU8_SLATE["slate_light"], RDBU8_SLATE["blue_light"], RDBU8_SLATE["blue_mid"], RDBU8_SLATE["blue_strong"],
        RDBU8_SLATE["blue_deep"], RDBU8_SLATE["slate_light"], RDBU8_SLATE["blue_light"], RDBU8_SLATE["red_light"],
    ]
    n_ch = max(1, len(stage_chips))
    cw = 9.60 / n_ch
    for ci, (idx_s, name_s) in enumerate(stage_chips):
        cx = 0.20 + ci * cw
        cfc = chip_fills[ci % len(chip_fills)]
        txt_col = "#FFFFFF" if cfc == RDBU8_SLATE["blue_deep"] else "#11161C"
        ax.add_patch(FancyBboxPatch((cx, 0.54), cw - 0.06, 0.31, boxstyle="round,pad=0.0,rounding_size=0.04",
                                    facecolor=cfc, edgecolor=CHARCOAL, lw=0.65, zorder=2))
        ax.text(cx + (cw - 0.06) / 2, 0.695, f"{idx_s}: {name_s}", ha="center", va="center", fontsize=6.0, color=txt_col, fontweight="bold", zorder=3)

    # Single-line borderless legend with pure vector Add/Gate glyphs
    ax.add_patch(Circle((0.28, 0.23), 0.085, facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.8))
    ax.plot([0.23, 0.33], [0.23, 0.23], color=CHARCOAL, lw=0.85)
    ax.plot([0.28, 0.28], [0.18, 0.28], color=CHARCOAL, lw=0.85)
    ax.text(0.41, 0.23, "Add", va="center", fontsize=6.1, fontweight="bold", color=CHARCOAL)
    ax.add_patch(Circle((0.88, 0.23), 0.085, facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.8))
    ax.add_patch(Circle((0.88, 0.23), 0.028, facecolor=RDBU8_SLATE["blue_deep"], edgecolor="none"))
    ax.text(1.01, 0.23, "Gate", va="center", fontsize=6.1, fontweight="bold", color=CHARCOAL)
    lx = 1.66
    for ltxt, lcol in (
        ("Tensor pyramid (P1–P5)", RDBU8_SLATE["blue_mid"]),
        ("Attention / fusion gate", RDBU8_SLATE["blue_deep"]),
        ("Classification / conflict", RDBU8_SLATE["red_strong"]),
        ("Baseline / stem", RDBU8_SLATE["slate_mid"]),
    ):
        ax.add_patch(Rectangle((lx, 0.17), 0.20, 0.12, facecolor=lcol, edgecolor=CHARCOAL, lw=0.55))
        ax.text(lx + 0.26, 0.23, ltxt, va="center", fontsize=6.1, color=CHARCOAL)
        lx += 2.02

    return _save_outputs(fig, png_path, pdf_path, svg_path)
