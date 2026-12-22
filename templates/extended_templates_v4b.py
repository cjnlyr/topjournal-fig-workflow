"""Twelve additional top-journal composite figure templates (V4.1, #19-#30 -> 30 built-in total).

Zero extra dependencies beyond Matplotlib, NumPy, and SciPy:
  19. plot_confusion_matrix_annotated   Normalized + raw-count matrix w/ marginal P/R bars
  20. plot_radar_spider_comparison      Multi-metric restrained radar comparison
  21. plot_stacked_area_composition     Share trajectory w/ direct right-edge labels
  22. plot_bubble_ashby_quadrant        Ashby/quadrant trade-off bubble w/ iso-guides
  23. plot_upset_intersection           Pure-Matplotlib UpSet set-intersection synthesis
  24. plot_bland_altman_agreement       Clinical bias + +/-1.96 SD LoA + trend OLS
  25. plot_waterfall_shap_bridge        Standalone SHAP / variance attribution waterfall
  26. plot_ecdf_qq_diagnostics          2-panel ECDF (KS badge) + Normal Q-Q plot
  27. plot_violin_beeswarm_compact      Compact violin + median + beeswarm + bracket p
  28. plot_dual_axis_lag_ccf            Cross-correlation lag stem + CI band
  29. plot_phylogenetic_cladogram       Rooted lineage tree + aligned trait heatmap strip
  30. plot_taylor_diagram_skill         Climate/model Taylor polar skill diagram
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.stats import gaussian_kde, ks_2samp, linregress, norm, probplot

from .topjournal_styles import (
    CHARCOAL,
    OKABE_ITO,
    PASTELS,
    _ensure_glyph_font,
    _sanitize_scripts_for_active_font,
    _save_pair,
    _short_label,
    _wrap_label,
    apply_topjournal_rc,
)

_PASTEL_LIST = list(PASTELS.values())
_SOFT_BLUE_CMAP = LinearSegmentedColormap.from_list(
    "tj_soft_blue", ["#F8FAFC", "#D9E8F5", "#9EC3E3", "#4F8BC0", "#1E5B94"]
)
_SOFT_DIV_CMAP = LinearSegmentedColormap.from_list(
    "tj_soft_div", ["#3B73A8", "#B6D2EA", "#F7F9FB", "#F2C6B0", "#C05030"]
)


def _fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def _clean_title(title: str, width: int = 48) -> str:
    s = str(title)
    return _wrap_label(s, width, 2) if len(s) > width - 2 else s


# 19. Normalized + Raw-Count Confusion Matrix with Per-Class Precision & Recall Marginals
def plot_confusion_matrix_annotated(
    cm: Sequence[Sequence[float]],
    labels: Sequence[str],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    lbls = [_short_label(str(x), 12) for x in labels]
    _ensure_glyph_font(lbls, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    mat = np.maximum(0.0, np.nan_to_num(np.asarray(cm, float), nan=0.0))
    n = mat.shape[0]
    row_sums = np.where(mat.sum(axis=1, keepdims=True) > 0, mat.sum(axis=1, keepdims=True), 1.0)
    col_sums = np.where(mat.sum(axis=0) > 0, mat.sum(axis=0), 1.0)
    norm_m = mat / row_sums
    recall = np.diag(mat) / row_sums.squeeze(-1) * 100.0
    precision = np.diag(mat) / col_sums * 100.0

    fig = plt.figure(figsize=(6.9, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[4.2, 1.15], height_ratios=[1.0, 4.2], wspace=0.08, hspace=0.08)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    ax_corner = fig.add_subplot(gs[0, 1])

    ax_main.imshow(norm_m, cmap=_SOFT_BLUE_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(n):
        for j in range(n):
            pct = norm_m[i, j] * 100.0
            tc = "#FFFFFF" if norm_m[i, j] >= 0.56 else CHARCOAL
            ax_main.text(j, i, f"{pct:.1f}%\n({int(round(mat[i, j]))})", ha="center", va="center", fontsize=6.9, color=tc, fontweight="bold" if i == j else "normal")
    ax_main.set_xticks(range(n)); ax_main.set_xticklabels(lbls, fontsize=7.6, rotation=24, ha="right")
    ax_main.set_yticks(range(n)); ax_main.set_yticklabels(lbls, fontsize=7.6)
    ax_main.set_xlabel("Predicted Class", fontsize=8.4)
    ax_main.set_ylabel("True Class", fontsize=8.4)
    for sp in ax_main.spines.values():
        sp.set_color(CHARCOAL); sp.set_linewidth(0.85)

    x_idx = np.arange(n)
    ax_top.bar(x_idx, precision, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.8, width=0.62)
    ax_top.set_xlim(-0.5, n - 0.5); ax_top.set_ylim(0, 118)
    ax_top.set_xticks([]); ax_top.set_ylabel("Prec. %", fontsize=7.2)
    ax_top.spines[["top", "right"]].set_visible(False); ax_top.tick_params(axis="y", labelsize=6.5)
    for j, pv in enumerate(precision):
        ax_top.text(j, pv + 4, f"{pv:.0f}", ha="center", va="bottom", fontsize=6.4, color=CHARCOAL)

    y_idx = np.arange(n)
    ax_right.barh(y_idx, recall, color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.8, height=0.62)
    ax_right.set_xlim(0, 122); ax_right.tick_params(axis="y", labelleft=False)
    ax_right.set_xlabel("Rec. %", fontsize=7.2)
    ax_right.spines[["top", "right"]].set_visible(False); ax_right.tick_params(axis="x", labelsize=6.5)
    for i, rv in enumerate(recall):
        ax_right.text(rv + 3, i, f"{rv:.0f}", ha="left", va="center", fontsize=6.4, color=CHARCOAL)

    acc = float(np.trace(mat) / max(mat.sum(), 1.0) * 100.0)
    ax_corner.axis("off")
    ax_corner.text(0.5, 0.5, f"Overall\nAcc.\n{acc:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold",
                   color=CHARCOAL, bbox=dict(boxstyle="round,pad=0.35", facecolor=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.85))
    fig.suptitle(_clean_title(title, 46), fontsize=9.8, fontweight="bold", color=CHARCOAL, y=0.97)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 20. Multi-Metric Restrained Radar / Spider Comparison
def plot_radar_spider_comparison(
    metrics: Sequence[str],
    series_dict: Dict[str, Sequence[float]],
    title: str,
    out_stem: Path,
    value_range: Tuple[float, float] = (0.0, 100.0),
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    m_lbls = [_short_label(str(x), 14) for x in metrics]
    _ensure_glyph_font(m_lbls, list(series_dict.keys()), title)
    title = _sanitize_scripts_for_active_font(title)[0]

    n_m = max(3, len(m_lbls))
    angles = np.linspace(0, 2 * np.pi, n_m, endpoint=False).tolist()
    angles_c = angles + angles[:1]
    vmin, vmax = float(value_range[0]), float(value_range[1])
    span = max(1e-6, vmax - vmin)

    fig, ax = plt.subplots(figsize=(6.1, 5.4), dpi=300, subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(m_lbls, fontsize=8.0, color=CHARCOAL)
    ax.set_ylim(0, 1.08)
    ticks = [0.25, 0.50, 0.75, 1.0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{vmin + t * span:.0f}" for t in ticks], fontsize=6.6, color="#66707C")
    ax.set_rlabel_position(22)
    ax.grid(color="#D8DFE7", lw=0.75)
    ax.spines["polar"].set_color(CHARCOAL); ax.spines["polar"].set_linewidth(0.85)

    for i, (nm, vals) in enumerate(series_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        arr = np.clip((np.nan_to_num(np.asarray(vals, float), nan=vmin) - vmin) / span, 0.0, 1.0)
        if len(arr) < n_m:
            arr = np.pad(arr, (0, n_m - len(arr)), constant_values=0.0)
        arr_c = np.concatenate([arr[:n_m], arr[:1]])
        ax.plot(angles_c, arr_c, color=col, lw=1.9, marker="o", ms=3.8, mfc="#FFFFFF", mew=1.1, label=_short_label(str(nm), 16))
        ax.fill(angles_c, arr_c, color=col, alpha=0.11)

    ax.set_title(_clean_title(title, 44), fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=min(3, len(series_dict)), frameon=False, fontsize=7.8)
    fig.subplots_adjust(left=0.12, right=0.88, top=0.84, bottom=0.16)
    return _save_pair(fig, out_stem)


# 21. Stacked Area Composition Trajectory with Direct End Labels
def plot_stacked_area_composition(
    x: Sequence[float],
    shares_dict: Dict[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
    normalize_100: bool = True,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(shares_dict.keys()), xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    xa = np.asarray(x, float)
    names = list(shares_dict.keys())
    mats = np.vstack([np.maximum(0.0, np.nan_to_num(np.asarray(shares_dict[k], float), nan=0.0)) for k in names])
    if normalize_100:
        col_s = np.where(mats.sum(axis=0) > 0, mats.sum(axis=0), 1.0)
        mats = mats / col_s * 100.0

    fig, ax = plt.subplots(figsize=(7.2, 4.35), dpi=300)
    cols = [_PASTEL_LIST[i % len(_PASTEL_LIST)] for i in range(len(names))]
    ax.stackplot(xa, mats, labels=names, colors=cols, edgecolor=CHARCOAL, linewidth=0.65, alpha=0.92)

    # Direct right-edge end labels aligned to band midpoints (greedy spacing)
    ends = np.cumsum(mats[:, -1])
    starts = np.concatenate([[0.0], ends[:-1]])
    mids = 0.5 * (starts + ends)
    y_top = float(ends[-1]) if len(ends) else 100.0
    min_gap = 0.075 * y_top
    placed_y: List[float] = []
    for i, nm in enumerate(names):
        yy = float(mids[i])
        if placed_y and yy - placed_y[-1] < min_gap:
            yy = placed_y[-1] + min_gap
        placed_y.append(yy)
        end_v = float(mats[i, -1])
        unit = "%" if normalize_100 else ""
        ax.text(float(xa[-1]) + (float(xa[-1]) - float(xa[0])) * 0.02, yy, f"{_short_label(nm, 14)} ({end_v:.1f}{unit})",
                ha="left", va="center", fontsize=7.0, color=CHARCOAL, fontweight="semibold")

    ax.set_xlim(float(xa.min()), float(xa.max()) + (float(xa.max()) - float(xa.min())) * 0.25)
    ax.set_ylim(0, max(y_top * 1.02, (placed_y[-1] + min_gap * 0.6) if placed_y else 100.0))
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_clean_title(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.6, alpha=0.65)
    fig.subplots_adjust(left=0.10, right=0.95, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 22. Materials / Engineering Ashby Quadrant Bubble Chart with Iso-Guides
def plot_bubble_ashby_quadrant(
    x: Sequence[float],
    y: Sequence[float],
    sizes: Sequence[float],
    labels: Sequence[str],
    groups: Sequence[str],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font([str(l) for l in labels], [str(g) for g in groups], xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    xa = np.asarray(x, float); ya = np.asarray(y, float)
    sa = np.maximum(1e-3, np.nan_to_num(np.asarray(sizes, float), nan=1.0))
    sa_norm = 40.0 + 260.0 * (sa - sa.min()) / max(float(sa.max() - sa.min()), 1e-6)
    uniq_g = sorted(set(str(g) for g in groups))
    cmap_g = {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(uniq_g)}

    fig, ax = plt.subplots(figsize=(6.8, 4.9), dpi=300)
    mx, my = float(np.median(xa)), float(np.median(ya))
    ax.axvspan(mx, float(xa.max()) * 1.12, ymin=0.5, ymax=1.0, color=PASTELS["mint"], alpha=0.22, zorder=0)
    ax.axvline(mx, color="#8D99A6", ls="--", lw=0.85, zorder=1)
    ax.axhline(my, color="#8D99A6", ls="--", lw=0.85, zorder=1)

    for g in uniq_g:
        msk = np.array([str(gg) == g for gg in groups])
        ax.scatter(xa[msk], ya[msk], s=sa_norm[msk], facecolors=cmap_g[g], edgecolors=CHARCOAL, alpha=0.58, lw=0.85, label=g, zorder=3)

    x_span = max(1e-3, float(xa.max() - xa.min()))
    y_span = max(1e-3, float(ya.max() - ya.min()))
    ax.set_xlim(float(xa.min()) - 0.14 * x_span, float(xa.max()) + 0.16 * x_span)
    ax.set_ylim(float(ya.min()) - 0.14 * y_span, float(ya.max()) + 0.16 * y_span)

    # Label top 7 points by normalized (x+y) using strict 2D bbox overlap check
    sc = (xa - xa.min()) / x_span + (ya - ya.min()) / y_span
    top_i = np.argsort(-sc)[: min(7, len(xa))]
    placed_boxes: List[Tuple[float, float, float, float]] = []
    cands = [(0.04, 0.05), (-0.04, 0.05), (0.07, 0.09), (-0.07, 0.09), (0.08, -0.07), (-0.08, -0.07), (0.0, 0.12), (0.11, 0.01), (-0.11, 0.01)]
    for k in top_i:
        lbl = _short_label(str(labels[k]), 12)
        nx = (float(xa[k]) - float(xa.min()) + 0.14 * x_span) / (1.30 * x_span)
        ny = (float(ya[k]) - float(ya.min()) + 0.14 * y_span) / (1.30 * y_span)
        tw, th = 0.020 * len(lbl) + 0.04, 0.068
        best_o, best_b, best_c = (0.04, 0.05), (nx, ny, nx + tw, ny + th), 1e9
        for ox, oy in cands:
            cx0 = nx + ox - (0.0 if ox >= 0 else tw); cx1 = cx0 + tw
            cy0 = ny + oy - th / 2; cy1 = cy0 + th
            cost = 0.0
            if cx0 < 0.02 or cx1 > 0.98 or cy0 < 0.04 or cy1 > 0.96:
                cost += 200.0
            for b0, b1, b2, b3 in placed_boxes:
                ix = min(cx1, b2) - max(cx0, b0); iy = min(cy1, b3) - max(cy0, b1)
                if ix > 0 and iy > 0:
                    cost += 120.0 + ix * iy * 2500.0
            cost += 0.5 * (abs(ox) + abs(oy))
            if cost < best_c:
                best_c, best_o, best_b = cost, (ox, oy), (cx0, cy0, cx1, cy1)
        placed_boxes.append(best_b)
        tx = float(xa[k]) + best_o[0] * 1.30 * x_span
        ty = float(ya[k]) + best_o[1] * 1.30 * y_span
        ha = "left" if best_o[0] >= 0 else "right"
        ax.annotate(lbl, (float(xa[k]), float(ya[k])), xytext=(tx, ty), ha=ha, va="center",
                    fontsize=6.9, color=CHARCOAL, arrowprops=dict(arrowstyle="-", color="#9AA4AF", lw=0.6))

    ax.text(0.99, 1.03, "Optimal quadrant (top-right)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.0, fontweight="bold", color="#205C3B",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.7))
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_clean_title(title, 44), fontsize=9.7, fontweight="bold", loc="left", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#EAEAEA", lw=0.65)
    ax.legend(loc="lower right", frameon=False, fontsize=7.4, markerscale=0.6)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 23. Pure-Matplotlib UpSet Set-Intersection Synthesis
def plot_upset_intersection(
    set_names: Sequence[str],
    intersections: Sequence[Tuple[Sequence[int], int]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """`intersections` rows: (list_of_active_set_indices, count)."""
    apply_topjournal_rc()
    sn = [_short_label(str(s), 13) for s in set_names]
    _ensure_glyph_font(sn, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    ordered = sorted(intersections, key=lambda t: -int(t[1]))[:12]
    n_sets = len(sn)
    n_cols = len(ordered)
    set_totals = np.zeros(n_sets, dtype=float)
    for idxs, cnt in ordered:
        for ii in idxs:
            if 0 <= ii < n_sets:
                set_totals[ii] += float(cnt)

    fig = plt.figure(figsize=(7.6, 4.7), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 4.0], height_ratios=[2.3, 1.8], wspace=0.06, hspace=0.08)
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    ax_set = fig.add_subplot(gs[1, 0])
    ax_sp = fig.add_subplot(gs[0, 0]); ax_sp.axis("off")

    counts = [int(c) for _, c in ordered]
    xs = np.arange(n_cols)
    ax_bar.bar(xs, counts, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.85, width=0.58)
    y_max = max(counts) if counts else 1
    for j, c in enumerate(counts):
        ax_bar.text(j, c + y_max * 0.03, str(c), ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=CHARCOAL)
    ax_bar.set_ylim(0, y_max * 1.24)
    ax_bar.set_ylabel("Intersection Size", fontsize=8.0)
    ax_bar.tick_params(axis="x", labelbottom=False)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.grid(axis="y", color="#EAEAEA", lw=0.65)

    for r in range(n_sets):
        if r % 2 == 0:
            ax_mat.axhspan(r - 0.42, r + 0.42, color="#F3F5F8", zorder=0)
        ax_mat.scatter(xs, np.full(n_cols, r), s=42, color="#D8DEE6", edgecolor="#BCC4CE", lw=0.6, zorder=2)
    for j, (idxs, _) in enumerate(ordered):
        act = sorted(set(ii for ii in idxs if 0 <= ii < n_sets))
        if len(act) >= 2:
            ax_mat.plot([j, j], [act[0], act[-1]], color=CHARCOAL, lw=1.7, zorder=3)
        if act:
            ax_mat.scatter([j] * len(act), act, s=56, color=OKABE_ITO[0], edgecolor=CHARCOAL, lw=0.8, zorder=4)
    ax_mat.set_ylim(-0.6, n_sets - 0.4)
    ax_mat.invert_yaxis()
    ax_mat.tick_params(axis="y", left=False, labelleft=False)
    ax_mat.set_xticks(xs); ax_mat.set_xticklabels([f"I{j+1}" for j in range(n_cols)], fontsize=7.2)
    ax_mat.set_xlabel("Intersection Rank", fontsize=7.8)
    ax_mat.spines[["top", "right", "left"]].set_visible(False)

    ys = np.arange(n_sets)
    ax_set.barh(ys, set_totals, color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.8, height=0.58)
    ax_set.set_xlim(max(float(set_totals.max()), 1.0) * 1.15, 0.0)
    ax_set.set_ylim(-0.6, n_sets - 0.4)
    ax_set.invert_yaxis()
    ax_set.set_yticks(ys); ax_set.set_yticklabels(sn, fontsize=7.6)
    ax_set.set_xlabel("Set Size", fontsize=7.8)
    ax_set.spines[["top", "left"]].set_visible(False)
    ax_set.yaxis.tick_left()
    ax_set.tick_params(axis="y", labelsize=7.5, pad=4, length=0)
    ax_set.grid(axis="x", color="#EAEAEA", lw=0.65)

    fig.suptitle(_clean_title(title, 50), fontsize=9.8, fontweight="bold", color=CHARCOAL, y=0.96)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.89, bottom=0.12)
    return _save_pair(fig, out_stem)


# 24. Clinical Method-Agreement Bland-Altman Plot
def plot_bland_altman_agreement(
    method_a: Sequence[float],
    method_b: Sequence[float],
    unit: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(unit, title)
    unit, title = _sanitize_scripts_for_active_font(unit, title)

    a = np.asarray(method_a, float); b = np.asarray(method_b, float)
    msk = np.isfinite(a) & np.isfinite(b)
    a, b = a[msk], b[msk]
    mean_v = 0.5 * (a + b)
    diff_v = a - b
    bias = float(np.mean(diff_v))
    sd = float(np.std(diff_v, ddof=1)) if len(diff_v) > 1 else 0.0
    loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=300)
    ax.axhspan(loa_lo, loa_hi, color=PASTELS["sky"], alpha=0.22, zorder=0)
    ax.axhline(0.0, color="#9AA4AF", ls=":", lw=0.9)
    ax.axhline(bias, color=OKABE_ITO[0], lw=1.6, label=f"Mean bias = {_fmt_minus(f'{bias:.2f}')}")
    ax.axhline(loa_hi, color=OKABE_ITO[1], ls="--", lw=1.25, label=f"+1.96 SD = {_fmt_minus(f'{loa_hi:.2f}')}")
    ax.axhline(loa_lo, color=OKABE_ITO[1], ls="--", lw=1.25, label=f"\u22121.96 SD = {_fmt_minus(f'{loa_lo:.2f}')}")
    ax.scatter(mean_v, diff_v, s=26, facecolors="#FFFFFF", edgecolors=CHARCOAL, lw=0.85, alpha=0.85, zorder=3)

    if len(mean_v) >= 5 and float(np.std(mean_v)) > 1e-9:
        res = linregress(mean_v, diff_v)
        xg = np.linspace(float(mean_v.min()), float(mean_v.max()), 50)
        ax.plot(xg, res.intercept + res.slope * xg, color=OKABE_ITO[2], ls="-.", lw=1.15, label=f"Trend (p={res.pvalue:.3f})")

    span_x = max(1e-3, float(mean_v.max() - mean_v.min()))
    ax.set_xlim(float(mean_v.min()) - 0.06 * span_x, float(mean_v.max()) + 0.06 * span_x)
    y_pad = max(1e-3, (max(float(diff_v.max()), loa_hi) - min(float(diff_v.min()), loa_lo)) * 0.22)
    ax.set_ylim(min(float(diff_v.min()), loa_lo) - y_pad, max(float(diff_v.max()), loa_hi) + y_pad)
    ax.set_xlabel(f"Mean of Methods ({unit})", fontsize=8.6)
    ax.set_ylabel(f"Difference: A \u2212 B ({unit})", fontsize=8.6)
    ax.set_title(_clean_title(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.23)
    return _save_pair(fig, out_stem)


# 25. Standalone SHAP / Variance-Decomposition Waterfall Bridge
def plot_waterfall_shap_bridge(
    steps: Sequence[str],
    deltas: Sequence[float],
    baseline: float,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    st_lbls = [_short_label(str(s), 13) for s in steps]
    _ensure_glyph_font(st_lbls, ylabel, title)
    ylabel, title = _sanitize_scripts_for_active_font(ylabel, title)

    dv = [float(x) for x in deltas]
    labels = ["Base"] + st_lbls + ["Final"]
    n_all = len(labels)
    bottoms = [0.0]
    heights = [float(baseline)]
    colors = [PASTELS["slate"]]
    running = float(baseline)
    for d in dv:
        if d >= 0:
            bottoms.append(running); heights.append(d); colors.append(PASTELS["mint"])
        else:
            bottoms.append(running + d); heights.append(abs(d)); colors.append(PASTELS["coral"])
        running += d
    bottoms.append(0.0); heights.append(running); colors.append(PASTELS["sky"])

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=300)
    xs = np.arange(n_all)
    ax.bar(xs, heights, bottom=bottoms, width=0.60, color=colors, edgecolor=CHARCOAL, lw=0.85, zorder=3)
    run_line = [float(baseline)]
    cur = float(baseline)
    for d in dv:
        cur += d; run_line.append(cur)
    for i in range(n_all - 1):
        ax.plot([i + 0.30, i + 0.70], [run_line[i], run_line[i]], color="#7D8894", ls="--", lw=0.85, zorder=2)

    all_tops = [b + h for b, h in zip(bottoms, heights)]
    all_bots = list(bottoms)
    span = max(1e-3, max(all_tops) - min(all_bots))
    for i in range(n_all):
        if i == 0:
            txt, yy, va = f"{baseline:.1f}", all_tops[i] + 0.025 * span, "bottom"
        elif i == n_all - 1:
            txt, yy, va = f"{running:.1f}", all_tops[i] + 0.025 * span, "bottom"
        else:
            d = dv[i - 1]
            txt = f"+{d:.1f}" if d >= 0 else _fmt_minus(f"{d:.1f}")
            yy = (all_tops[i] + 0.025 * span) if d >= 0 else (all_bots[i] - 0.025 * span)
            va = "bottom" if d >= 0 else "top"
        ax.text(i, yy, txt, ha="center", va=va, fontsize=7.2, fontweight="bold", color=CHARCOAL)

    ax.set_ylim(min(0.0, min(all_bots) - 0.14 * span), max(all_tops) + 0.16 * span)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.7, rotation=16, ha="right")
    ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_clean_title(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.89, bottom=0.17)
    return _save_pair(fig, out_stem)


# 26. Two-Panel ECDF (with KS-Test) + Normal Q-Q Residual Diagnostics
def plot_ecdf_qq_diagnostics(
    group_a: Sequence[float],
    group_b: Sequence[float],
    label_a: str,
    label_b: str,
    xlabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(label_a, label_b, xlabel, title)
    label_a, label_b, xlabel, title = _sanitize_scripts_for_active_font(label_a, label_b, xlabel, title)

    a = np.asarray(group_a, float); a = a[np.isfinite(a)]
    b = np.asarray(group_b, float); b = b[np.isfinite(b)]
    ks_stat, ks_p = ks_2samp(a, b) if (len(a) >= 2 and len(b) >= 2) else (0.0, 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=300)
    for arr, nm, col, ls in [(a, label_a, OKABE_ITO[0], "-"), (b, label_b, OKABE_ITO[1], "--")]:
        sx = np.sort(arr)
        sy = np.arange(1, len(sx) + 1) / max(len(sx), 1)
        ax1.step(sx, sy, where="post", color=col, lw=1.8, ls=ls, label=nm)
    ax1.text(0.05, 0.90, f"KS D = {ks_stat:.3f}\np = {ks_p:.3g}", transform=ax1.transAxes, fontsize=7.2,
             va="top", bbox=dict(boxstyle="round,pad=0.25", facecolor=PASTELS["slate"], edgecolor=CHARCOAL, lw=0.75))
    ax1.set_xlabel(xlabel, fontsize=8.4); ax1.set_ylabel("Cumulative Probability", fontsize=8.4)
    ax1.set_title("(a) Empirical CDF", fontsize=9.0, fontweight="bold", loc="left")
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5)
    ax1.spines[["top", "right"]].set_visible(False); ax1.grid(color="#EAEAEA", lw=0.65)

    (osm, osr), (slope, intercept, _) = probplot(a - b[: len(a)] if len(a) == len(b) else a, dist="norm")
    ax2.scatter(osm, osr, s=18, facecolors=PASTELS["sky"], edgecolors=CHARCOAL, lw=0.7, alpha=0.85)
    xg = np.array([float(np.min(osm)), float(np.max(osm))])
    ax2.plot(xg, intercept + slope * xg, color=OKABE_ITO[1], ls="--", lw=1.4, label="Normal ref.")
    ax2.set_xlabel("Theoretical Quantiles", fontsize=8.4); ax2.set_ylabel("Sample Quantiles", fontsize=8.4)
    ax2.set_title("(b) Normal Q\u2013Q Plot", fontsize=9.0, fontweight="bold", loc="left")
    ax2.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax2.spines[["top", "right"]].set_visible(False); ax2.grid(color="#EAEAEA", lw=0.65)

    fig.suptitle(_clean_title(title, 54), fontsize=9.7, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.16, wspace=0.28)
    return _save_pair(fig, out_stem)


# 27. Multi-Group Compact Violin + Median Bar + Beeswarm + Pairwise Bracket
def plot_violin_beeswarm_compact(
    groups_dict: Dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    out_stem: Path,
    p_annot: Optional[Tuple[int, int, str]] = None,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    names = [_short_label(str(k), 12) for k in groups_dict.keys()]
    _ensure_glyph_font(names, ylabel, title)
    ylabel, title = _sanitize_scripts_for_active_font(ylabel, title)

    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(6.9, 4.4), dpi=300)
    all_v = []
    for i, (k, raw) in enumerate(groups_dict.items()):
        v = np.asarray(raw, float); v = v[np.isfinite(v)]
        if len(v) == 0:
            v = np.array([0.0])
        all_v.extend(v.tolist())
        vp = ax.violinplot([v], positions=[i], widths=0.62, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor(_PASTEL_LIST[i % len(_PASTEL_LIST)])
            body.set_edgecolor(CHARCOAL); body.set_linewidth(0.85); body.set_alpha(0.75)
        jit = rng.uniform(-0.14, 0.14, size=len(v))
        ax.scatter(np.full(len(v), i) + jit, v, s=14, facecolors="#FFFFFF", edgecolors=OKABE_ITO[i % len(OKABE_ITO)], lw=0.75, alpha=0.85, zorder=3)
        q25, med, q75 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color=CHARCOAL, lw=2.3, zorder=4)
        ax.scatter([i], [med], s=26, color="#FFFFFF", edgecolor=CHARCOAL, lw=1.2, zorder=5)

    y_lo, y_hi = min(all_v), max(all_v)
    span = max(1e-3, y_hi - y_lo)
    top_pad = 0.22 * span if p_annot is not None else 0.10 * span
    if p_annot is not None:
        i0, i1, ptxt = p_annot
        yb = y_hi + 0.08 * span
        ax.plot([i0, i0, i1, i1], [yb - 0.025 * span, yb, yb, yb - 0.025 * span], color=CHARCOAL, lw=0.9)
        ax.text(0.5 * (i0 + i1), yb + 0.015 * span, ptxt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=CHARCOAL)

    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8.1)
    ax.set_ylim(y_lo - 0.08 * span, y_hi + top_pad)
    ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_clean_title(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.13)
    return _save_pair(fig, out_stem)


# 28. Cross-Correlation Lag Stem Plot with 95% White-Noise CI Band
def plot_dual_axis_lag_ccf(
    lags: Sequence[int],
    ccf_vals: Sequence[float],
    ci_bound: float,
    xlabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(xlabel, title)
    xlabel, title = _sanitize_scripts_for_active_font(xlabel, title)

    la = np.asarray(lags, float)
    cv = np.clip(np.nan_to_num(np.asarray(ccf_vals, float), nan=0.0), -1.0, 1.0)
    cb = abs(float(ci_bound))

    fig, ax = plt.subplots(figsize=(7.0, 4.05), dpi=300)
    ax.axhspan(-cb, cb, color=PASTELS["slate"], alpha=0.55, zorder=0, label=f"95% noise band (\u00b1{cb:.2f})")
    ax.axhline(0.0, color=CHARCOAL, lw=0.85, zorder=1)
    for l_i, c_i in zip(la, cv):
        sig = abs(c_i) > cb
        col = OKABE_ITO[0] if (sig and c_i >= 0) else (OKABE_ITO[1] if sig else "#8D99A6")
        ax.plot([l_i, l_i], [0.0, c_i], color=col, lw=1.6, zorder=2)
        ax.scatter([l_i], [c_i], s=26 if sig else 16, facecolors=col if sig else "#FFFFFF", edgecolors=col, lw=1.0, zorder=3)

    best_k = int(np.argmax(np.abs(cv)))
    ax.annotate(f"Peak lag={int(la[best_k])}\nr={_fmt_minus(f'{cv[best_k]:.2f}')}",
                (float(la[best_k]), float(cv[best_k])),
                xytext=(float(la[best_k]) + max(1.0, (la.max() - la.min()) * 0.08), float(cv[best_k]) * 0.92),
                fontsize=7.3, fontweight="bold", color=CHARCOAL,
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.8))
    ax.set_ylim(-1.02, 1.05)
    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_ylabel("Cross-Correlation (r)", fontsize=8.6)
    ax.set_title(_clean_title(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.88, bottom=0.15)
    return _save_pair(fig, out_stem)


# 29. Rooted Phylogenetic Cladogram + Aligned Trait Heatmap Strip
def plot_phylogenetic_cladogram(
    taxa: Sequence[str],
    trait_matrix: Sequence[Sequence[float]],
    trait_names: Sequence[str],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist

    apply_topjournal_rc()
    tx = [_short_label(str(t), 16) for t in taxa]
    tn = [_short_label(str(t), 10) for t in trait_names]
    _ensure_glyph_font(tx, tn, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    mat = np.nan_to_num(np.asarray(trait_matrix, float), nan=0.0)
    Z = linkage(pdist(mat, metric="euclidean"), method="average") if len(tx) >= 3 else None

    fig, (ax_tr, ax_hm) = plt.subplots(1, 2, figsize=(7.6, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.75, 1.55], "wspace": 0.34})
    if Z is not None:
        from scipy.cluster.hierarchy import dendrogram
        d_res = dendrogram(Z, orientation="left", labels=tx, ax=ax_tr, color_threshold=0, above_threshold_color=CHARCOAL)
        order = d_res["leaves"]
    else:
        order = list(range(len(tx)))
        ax_tr.set_yticks(np.arange(len(tx))); ax_tr.set_yticklabels(tx, fontsize=7.5)
    ax_tr.spines[["top", "right", "left"]].set_visible(False)
    ax_tr.yaxis.tick_right()
    ax_tr.tick_params(axis="x", labelsize=7.0)
    ax_tr.tick_params(axis="y", labelsize=7.5, pad=4, length=0)
    ax_tr.set_xlabel("Branch Distance", fontsize=8.0)

    mat_ord = mat[order, :]
    z_mat = (mat_ord - mat_ord.mean(axis=0, keepdims=True)) / np.where(mat_ord.std(axis=0, keepdims=True) > 1e-8, mat_ord.std(axis=0, keepdims=True), 1.0)
    im = ax_hm.imshow(z_mat, cmap=_SOFT_DIV_CMAP, vmin=-2.0, vmax=2.0, aspect="auto", origin="lower")
    ax_hm.set_xticks(range(len(tn))); ax_hm.set_xticklabels(tn, fontsize=7.5, rotation=24, ha="right")
    ax_hm.set_yticks([]); ax_hm.set_title("Trait Z-Score", fontsize=8.4, fontweight="bold", pad=6)
    for sp in ax_hm.spines.values():
        sp.set_color(CHARCOAL); sp.set_linewidth(0.8)
    cb = fig.colorbar(im, ax=ax_hm, fraction=0.055, pad=0.04)
    cb.ax.tick_params(labelsize=6.8)

    fig.suptitle(_clean_title(title, 50), fontsize=9.8, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.87, bottom=0.16)
    return _save_pair(fig, out_stem)


# 30. Climate / Numerical Model Taylor Polar Skill Diagram
def plot_taylor_diagram_skill(
    models: Dict[str, Tuple[float, float]],
    ref_std: float,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """`models` maps name -> (std_dev, pearson_r in [0, 1])."""
    apply_topjournal_rc()
    _ensure_glyph_font(list(models.keys()), title)
    title = _sanitize_scripts_for_active_font(title)[0]

    r_max = max(float(ref_std) * 1.45, max((float(v[0]) for v in models.values()), default=1.0) * 1.22)
    fig, ax = plt.subplots(figsize=(5.9, 5.2), dpi=300, subplot_kw={"polar": True})
    ax.set_thetamin(0); ax.set_thetamax(90)
    ax.set_ylim(0, r_max)

    corr_ticks = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    ax.set_xticks(np.arccos(corr_ticks))
    ax.set_xticklabels([f"{c:.2f}" if c not in (0.0, 1.0) else f"{c:.0f}" for c in corr_ticks], fontsize=7.2)
    ax.set_ylabel("Standard Deviation", fontsize=8.4, labelpad=24)
    ax.grid(color="#DCE2E8", lw=0.7)
    ax.spines["polar"].set_color(CHARCOAL); ax.spines["polar"].set_linewidth(0.85)

    # Centered RMSE contours around reference point
    th_grid = np.linspace(0, np.pi / 2, 160)
    for rmse_frac in [0.25, 0.50, 0.75, 1.0]:
        rad = rmse_frac * ref_std
        tx = ref_std + rad * np.cos(np.linspace(0, 2 * np.pi, 240))
        ty = rad * np.sin(np.linspace(0, 2 * np.pi, 240))
        rr = np.sqrt(tx**2 + ty**2)
        aa = np.arctan2(ty, tx)
        msk = (aa >= 0) & (aa <= np.pi / 2) & (rr <= r_max)
        if msk.any():
            ax.plot(aa[msk], rr[msk], color="#A3B1BD", ls="--", lw=0.75, zorder=1)
    ax.plot(th_grid, np.full_like(th_grid, ref_std), color=CHARCOAL, ls=":", lw=1.0, zorder=1)
    ax.scatter([0.0], [ref_std], marker="*", s=160, color=OKABE_ITO[1], edgecolor=CHARCOAL, lw=0.75, zorder=5, label="Reference")

    markers = ["o", "s", "^", "D", "v", "P"]
    for i, (nm, (sd, rr)) in enumerate(models.items()):
        r_clip = float(np.clip(rr, 0.0, 1.0))
        theta = float(np.arccos(r_clip))
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ax.scatter([theta], [float(sd)], marker=markers[i % len(markers)], s=64, facecolors=col, edgecolors=CHARCOAL, lw=0.85, zorder=4, label=_short_label(str(nm), 14))

    ax.text(np.pi / 4, r_max * 1.13, "Pearson Correlation (r)", ha="center", va="center", rotation=-45, fontsize=8.0, color=CHARCOAL)
    ax.set_title(_clean_title(title, 40), fontsize=9.8, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 0.98), frameon=False, fontsize=7.4)
    fig.subplots_adjust(left=0.10, right=0.80, top=0.86, bottom=0.12)
    return _save_pair(fig, out_stem)
