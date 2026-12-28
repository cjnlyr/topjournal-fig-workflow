"""Three high-density publication figure paradigms (7.20 in double-column, Arial-first).

General-purpose, domain-agnostic implementations distilled from verified top-journal layouts:
  1. `plot_2d_cross_error_envelope`  — Single Pchip envelope + 2 clean companion panels +
     seamless anchor bands + 2D uncertainty crosshairs (CI vertical × seed-drift horizontal).
  2. `plot_top_bar_dual_heatmap`     — Marginal column-mean bars + symmetric RdBu-8 delta
     heatmap + area-scaled open circles for absolute magnitude + right-side dual legend.
  3. `plot_paired_bump_heatmaps`     — Dual independently sorted heatmaps with top-bar
     marginals + LineCollection RGB-gradient cubic S-curves highlighting large rank flips.

All outputs default to 7.20 in width, 300 DPI PNG + Type-42 PDF (+ optional SVG), lowercase
bold panel tags (`a`, `b`, `c`), ColorBrewer RdBu-8 + Slate palette, and zero DejaVu fallbacks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
from scipy.interpolate import PchipInterpolator

from templates.topjournal_styles import (
    CHARCOAL,
    RDBU8_SLATE,
    _ensure_glyph_font,
    apply_topjournal_rc,
    get_rdbu8_cmap,
)


def _save_triplet(fig: plt.Figure, png_path: str | Path, pdf_path: Optional[str | Path], svg_path: Optional[str | Path]) -> Dict[str, str]:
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


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", colors=CHARCOAL, labelsize=7.0, width=0.8)


def plot_2d_cross_error_envelope(
    thresholds: Sequence[float],
    series_data: Dict[str, Dict[str, Sequence[float]]],
    panel_labels: Tuple[str, str, str] = ("Primary score (F1)", "Recall (%)", "Precision (%)"),
    anchor_bands: Optional[Sequence[Tuple[float, float, str]]] = None,
    hero_keys: Optional[Sequence[str]] = None,
    title: str = "",
    png_path: str | Path = "cross_error_envelope.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Render Vaknin-style 3-panel 2D uncertainty crosshairs with a single Pchip envelope.

    Each entry in `series_data[name]` expects:
      - `y`: sequence for each of the 3 panels (keys `'p0'`, `'p1'`, `'p2'`)
      - `ci_lo`, `ci_hi`: optional vertical 95% CI bounds per panel
      - `x_lo`, `x_hi`: optional horizontal drift bounds across seeds (shared across panels)
    """
    apply_topjournal_rc()
    xs = np.asarray(thresholds, dtype=np.float64)
    if xs.ndim != 1 or len(xs) < 2:
        raise ValueError("thresholds must be a 1D sequence with >= 2 points.")
    _ensure_glyph_font(title, panel_labels, list(series_data.keys()), [b[2] for b in (anchor_bands or [])])

    keys = list(series_data.keys())
    heroes = set(hero_keys) if hero_keys else set(keys[:2])
    palette = [RDBU8_SLATE["blue_strong"], RDBU8_SLATE["red_strong"], RDBU8_SLATE["slate_mid"], RDBU8_SLATE["blue_light"]]
    color_map = {k: palette[i % len(palette)] for i, k in enumerate(keys)}
    markers = ["o", "s", "^", "D"]
    marker_map = {k: markers[i % len(markers)] for i, k in enumerate(keys)}

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 3.05), dpi=300, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77 if title else 0.86, bottom=0.22, wspace=0.30)

    if title:
        fig.text(0.075, 0.94, title, fontsize=9.5, fontweight="bold", color="#11161C", va="top")

    # Compute Pchip 10-90% neutral envelope for panel 0 ONLY
    p0_stack = np.vstack([np.asarray(series_data[k]["p0"], dtype=np.float64) for k in keys])
    order = np.argsort(xs)
    xs_s = xs[order]
    p0_lo = np.percentile(p0_stack[:, order], 10, axis=0)
    p0_hi = np.percentile(p0_stack[:, order], 90, axis=0)
    p0_med = np.median(p0_stack[:, order], axis=0)
    x_grid = np.linspace(xs_s[0], xs_s[-1], 140)
    lo_c = PchipInterpolator(xs_s, p0_lo)(x_grid)
    hi_c = PchipInterpolator(xs_s, p0_hi)(x_grid)
    med_c = PchipInterpolator(xs_s, p0_med)(x_grid)

    if anchor_bands is None:
        span = xs_s[-1] - xs_s[0]
        anchor_bands = [
            (xs_s[0] + 0.16 * span, xs_s[0] + 0.30 * span, "Low-thr"),
            (xs_s[0] + 0.44 * span, xs_s[0] + 0.58 * span, "Peak"),
            (xs_s[0] + 0.74 * span, xs_s[0] + 0.88 * span, "Strict"),
        ]

    for pi, ax in enumerate(axes):
        pk = f"p{pi}"
        ax.set_facecolor("#FFFFFF")
        for b0, b1, blbl in anchor_bands:
            ax.axvspan(b0, b1, color="#EEF1F4", zorder=0, lw=0)
            if pi == 0:
                ax.text(0.5 * (b0 + b1), 1.02, blbl, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.1, color="#52606D")

        if pi == 0:
            ax.fill_between(x_grid, lo_c, hi_c, color="#E2E8F0", alpha=0.72, zorder=1, lw=0)
            ax.plot(x_grid, lo_c, color="#94A3B8", lw=0.7, ls="--", zorder=1)
            ax.plot(x_grid, hi_c, color="#94A3B8", lw=0.7, ls="--", zorder=1)
            ax.plot(x_grid, med_c, color="#64748B", lw=0.85, zorder=2)

        for k in keys:
            sd = series_data[k]
            ys = np.asarray(sd[pk], dtype=np.float64)
            is_hero = k in heroes
            col = color_map[k] if is_hero else RDBU8_SLATE["slate_mid"]
            mk = marker_map[k]
            ci_lo = np.asarray(sd.get(f"{pk}_ci_lo", ys), dtype=np.float64)
            ci_hi = np.asarray(sd.get(f"{pk}_ci_hi", ys), dtype=np.float64)
            x_lo = np.asarray(sd.get("x_lo", xs), dtype=np.float64)
            x_hi = np.asarray(sd.get("x_hi", xs), dtype=np.float64)
            yerr = np.vstack([np.maximum(0.0, ys - ci_lo), np.maximum(0.0, ci_hi - ys)])
            xerr = np.vstack([np.maximum(0.0, xs - x_lo), np.maximum(0.0, x_hi - xs)])
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                xerr=xerr,
                fmt=mk,
                markersize=4.4 if is_hero else 3.4,
                markerfacecolor=col if is_hero else "#FFFFFF",
                markeredgecolor="#11161C" if is_hero else RDBU8_SLATE["slate_mid"],
                markeredgewidth=0.9 if is_hero else 0.75,
                ecolor=col if is_hero else RDBU8_SLATE["slate_light"],
                elinewidth=0.95 if is_hero else 0.7,
                capsize=0,
                linestyle="none",
                zorder=5 if is_hero else 3,
                label=k,
            )

        ax.set_xlabel("Confidence threshold", fontsize=7.6, color=CHARCOAL)
        ax.set_ylabel(panel_labels[pi], fontsize=7.6, color=CHARCOAL)
        ax.text(-0.20, 1.07, ("a", "b", "c")[pi], transform=ax.transAxes, fontsize=9.0, fontweight="bold", color="#11161C", va="bottom")
        ax.yaxis.grid(True, color="#E6E9EC", linewidth=0.55)
        ax.set_axisbelow(True)
        _clean_spines(ax)

    handles = [
        Line2D([0], [0], marker=marker_map[k], linestyle="none",
               markerfacecolor=(color_map[k] if k in heroes else "#FFFFFF"),
               markeredgecolor=("#11161C" if k in heroes else RDBU8_SLATE["slate_mid"]),
               markersize=5.0, label=k)
        for k in keys
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(keys), 4), frameon=False, fontsize=7.0, bbox_to_anchor=(0.52, 0.015), handletextpad=0.35, columnspacing=1.2)
    return _save_triplet(fig, png_path, pdf_path, svg_path)


def plot_top_bar_dual_heatmap(
    delta_matrix: np.ndarray,
    abs_matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str = "",
    delta_label: str = "Change vs. baseline (Δ)",
    abs_label: str = "Absolute value (%)",
    png_path: str | Path = "top_bar_dual_heatmap.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Render marginal column-mean bars + symmetric RdBu-8 delta heatmap + open-circle absolute overlay."""
    apply_topjournal_rc()
    dm = np.asarray(delta_matrix, dtype=np.float64)
    am = np.asarray(abs_matrix, dtype=np.float64)
    if dm.shape != am.shape or dm.ndim != 2:
        raise ValueError("delta_matrix and abs_matrix must be 2D arrays with identical shapes.")
    nr, nc = dm.shape
    _ensure_glyph_font(title, row_labels, col_labels, delta_label, abs_label)

    vmax = float(np.nanmax(np.abs(dm))) if np.isfinite(dm).any() else 1.0
    vmax = max(vmax, 1e-6)
    amax = float(np.nanmax(am)) if np.isfinite(am).any() else 100.0
    amax = max(amax, 1e-6)

    fig = plt.figure(figsize=(7.20, 4.10), dpi=300, facecolor="#FFFFFF")
    gs = GridSpec(2, 2, width_ratios=[1.0, 0.055], height_ratios=[0.27, 1.0], wspace=0.04, hspace=0.08,
                  left=0.19, right=0.83, top=0.86 if title else 0.92, bottom=0.16)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_hm = fig.add_subplot(gs[1, 0], sharex=ax_bar)
    ax_cb = fig.add_subplot(gs[1, 1])

    if title:
        fig.text(0.19, 0.955, title, fontsize=9.5, fontweight="bold", color="#11161C", va="top")

    col_means = np.nanmean(am, axis=0)
    xs = np.arange(nc)
    bars = ax_bar.bar(xs, col_means, width=0.64, color=RDBU8_SLATE["slate_light"], edgecolor=CHARCOAL, linewidth=0.65)
    # Highlight lowest bottleneck column gently
    min_i = int(np.nanargmin(col_means))
    bars[min_i].set_facecolor(RDBU8_SLATE["red_light"])
    bars[min_i].set_edgecolor(RDBU8_SLATE["red_strong"])
    y_hi = float(np.nanmax(col_means)) * 1.24 if np.isfinite(col_means).any() else 1.0
    ax_bar.set_ylim(0.0, max(y_hi, 1.0))
    for i, mv in enumerate(col_means):
        if np.isfinite(mv):
            ax_bar.text(i, mv + y_hi * 0.03, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.2, color=CHARCOAL)
    ax_bar.set_ylabel("Col. mean", fontsize=7.2, color=CHARCOAL)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_bar.text(-0.18, 1.02, "a", transform=ax_bar.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")
    _clean_spines(ax_bar)

    cmap = get_rdbu8_cmap()
    norm = Normalize(vmin=-vmax, vmax=vmax)
    im = ax_hm.imshow(dm, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    # Open black circles encode absolute magnitude (no text-inside-circle clutter!)
    yy, xx = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    sizes = 22.0 + 175.0 * np.clip(am / amax, 0.0, 1.0)
    ax_hm.scatter(xx.ravel(), yy.ravel(), s=sizes.ravel(), facecolors="none", edgecolors="#11161C", linewidths=0.85, zorder=3)

    ax_hm.set_xticks(np.arange(nc))
    ax_hm.set_xticklabels(col_labels, rotation=24, ha="right", fontsize=7.0, color=CHARCOAL)
    ax_hm.set_yticks(np.arange(nr))
    ax_hm.set_yticklabels(row_labels, fontsize=7.1, color=CHARCOAL)
    ax_hm.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linewidth=1.0)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_hm.spines.values():
        sp.set_visible(True)
        sp.set_color(CHARCOAL)
        sp.set_linewidth(0.8)
    ax_hm.text(-0.18, 1.02, "b", transform=ax_hm.transAxes, fontsize=9.0, fontweight="bold", color="#11161C")

    cb = fig.colorbar(im, cax=ax_cb)
    cb.outline.set_edgecolor(CHARCOAL)
    cb.outline.set_linewidth(0.75)
    cb.ax.tick_params(labelsize=6.6, color=CHARCOAL)
    cb.set_label(delta_label, fontsize=7.1, color=CHARCOAL)

    # Size legend on right side (clear of colorbar!)
    ref_vals = [amax * 0.25, amax * 0.60, amax * 0.95]
    leg_h = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor="#11161C",
               markeredgewidth=0.85, markersize=float(np.sqrt(22.0 + 175.0 * (rv / amax))), label=f"{rv:.0f}")
        for rv in ref_vals
    ]
    fig.legend(handles=leg_h, title=abs_label, title_fontsize=6.5, fontsize=6.4, frameon=False,
               loc="upper left", bbox_to_anchor=(0.845, 0.87), handletextpad=0.6, labelspacing=1.1, borderpad=0.4)
    return _save_triplet(fig, png_path, pdf_path, svg_path)


def plot_paired_bump_heatmaps(
    left_matrix: np.ndarray,
    right_matrix: np.ndarray,
    entity_labels: Sequence[str],
    cond_labels: Sequence[str],
    left_title: str = "Baseline A",
    right_title: str = "Proposed B",
    flip_threshold: float = 0.0,
    title: str = "",
    cbar_label: str = "Normalized change (Δ)",
    png_path: str | Path = "paired_bump_heatmaps.png",
    pdf_path: Optional[str | Path] = None,
    svg_path: Optional[str | Path] = None,
) -> Dict[str, str]:
    """Render two independently sorted heatmaps linked by RGB-gradient cubic S-curve rank connectors."""
    apply_topjournal_rc()
    lm = np.asarray(left_matrix, dtype=np.float64)
    rm = np.asarray(right_matrix, dtype=np.float64)
    if lm.shape != rm.shape or lm.ndim != 2:
        raise ValueError("left_matrix and right_matrix must be 2D arrays with identical shapes.")
    n_ent, n_cond = lm.shape
    _ensure_glyph_font(title, left_title, right_title, entity_labels, cond_labels, cbar_label)

    l_means = np.nanmean(lm, axis=1)
    r_means = np.nanmean(rm, axis=1)
    l_order = np.argsort(-l_means)  # descending
    r_order = np.argsort(-r_means)
    l_rank = {int(idx): pos for pos, idx in enumerate(l_order)}
    r_rank = {int(idx): pos for pos, idx in enumerate(r_order)}

    vmax = float(np.nanmax(np.abs(np.hstack([lm, rm]))))
    vmax = max(vmax, 1e-6)
    cmap = get_rdbu8_cmap()
    norm = Normalize(vmin=-vmax, vmax=vmax)

    fig = plt.figure(figsize=(7.20, 4.45), dpi=300, facecolor="#FFFFFF")
    gs = GridSpec(2, 3, width_ratios=[1.0, 0.72, 1.0], height_ratios=[0.22, 1.0],
                  wspace=0.06, hspace=0.07, left=0.14, right=0.86, top=0.84 if title else 0.90, bottom=0.215)
    ax_lb = fig.add_subplot(gs[0, 0])
    ax_rb = fig.add_subplot(gs[0, 2], sharey=ax_lb)
    ax_lh = fig.add_subplot(gs[1, 0])
    ax_mid = fig.add_subplot(gs[1, 1])
    ax_rh = fig.add_subplot(gs[1, 2])
    cax = fig.add_axes([0.31, 0.095, 0.38, 0.028])

    if title:
        fig.text(0.50, 0.955, title, fontsize=9.5, fontweight="bold", color="#11161C", ha="center", va="top")

    # Top marginal bars (column means)
    for ax_b, mat, lbl, ptag in ((ax_lb, lm, left_title, "a"), (ax_rb, rm, right_title, "b")):
        cm = np.nanmean(mat, axis=0)
        cols = [RDBU8_SLATE["blue_strong"] if v >= 0 else RDBU8_SLATE["red_strong"] for v in cm]
        ax_b.bar(np.arange(n_cond), cm, color=cols, edgecolor=CHARCOAL, linewidth=0.55, width=0.62)
        ax_b.axhline(0.0, color=CHARCOAL, lw=0.65)
        ax_b.set_title(lbl, fontsize=8.0, fontweight="bold", color=CHARCOAL, pad=4)
        ax_b.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_b.tick_params(axis="y", labelsize=6.2, colors=CHARCOAL)
        ax_b.text(-0.20 if ptag == "a" else -0.10, 1.06, ptag, transform=ax_b.transAxes, fontsize=8.8, fontweight="bold", color="#11161C")
        _clean_spines(ax_b)

    im_l = ax_lh.imshow(lm[l_order], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax_rh.imshow(rm[r_order], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for ax_h, ord_idx, side in ((ax_lh, l_order, "left"), (ax_rh, r_order, "right")):
        ax_h.set_xticks(np.arange(n_cond))
        ax_h.set_xticklabels(cond_labels, rotation=24, ha="right", fontsize=6.6, color=CHARCOAL)
        ax_h.set_yticks(np.arange(n_ent))
        ax_h.set_yticklabels([entity_labels[i] for i in ord_idx], fontsize=6.5, color=CHARCOAL)
        if side == "right":
            ax_h.yaxis.tick_right()
        for sp in ax_h.spines.values():
            sp.set_visible(True)
            sp.set_color(CHARCOAL)
            sp.set_linewidth(0.75)

    # Center RGB-gradient cubic S-curve rank connectors (small horizontal margin keeps endpoint circles full)
    ax_mid.set_xlim(-0.06, 1.06)
    ax_mid.set_ylim(n_ent - 0.5, -0.5)
    ax_mid.axis("off")
    diffs = r_means - l_means
    auto_thr = flip_threshold if flip_threshold > 0 else float(np.percentile(np.abs(diffs), 75))
    t = np.linspace(0.0, 1.0, 40)
    # Cubic smoothstep S-curve from (0, y0) to (1, y1)
    s_curve = 3.0 * t**2 - 2.0 * t**3
    for idx in range(n_ent):
        y0, y1 = float(l_rank[idx]), float(r_rank[idx])
        ys = y0 + (y1 - y0) * s_curve
        c0 = np.array(cmap(norm(l_means[idx])))
        c1 = np.array(cmap(norm(r_means[idx])))
        seg_colors = c0[None, :] * (1.0 - t[:-1, None]) + c1[None, :] * t[:-1, None]
        pts = np.column_stack([t, ys]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        is_flip = abs(float(diffs[idx])) >= auto_thr
        lw = 1.9 if is_flip else 0.75
        alpha = 0.95 if is_flip else 0.38
        lc = LineCollection(segs, colors=seg_colors, linewidths=lw, alpha=alpha, zorder=4 if is_flip else 2)
        ax_mid.add_collection(lc)
        if is_flip:
            ax_mid.scatter([0.0, 1.0], [y0, y1], s=14, color=[c0, c1], edgecolors="#11161C", linewidths=0.45, zorder=5)

    cb = fig.colorbar(im_l, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(CHARCOAL)
    cb.outline.set_linewidth(0.75)
    cb.ax.tick_params(labelsize=6.6, color=CHARCOAL)
    cb.set_label(cbar_label, fontsize=7.0, color=CHARCOAL, labelpad=2)
    return _save_triplet(fig, png_path, pdf_path, svg_path)
