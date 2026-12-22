"""Twenty orthogonal publication-grade top-journal templates (V5.0, #31-#50 -> 50 built-in total).

Zero extra dependencies beyond Matplotlib, NumPy, and SciPy:
  Bio/Omics:
    31. plot_enrichment_dotplot           GO/KEGG pathway bubble enrichment
    32. plot_manhattan_gwas               GWAS Manhattan plot across chromosomes
    33. plot_dose_response_4pl            4PL IC50/EC50 dose-response curve + fit
    34. plot_cumulative_incidence         Competing-risks cumulative incidence
    35. plot_scrna_dotplot_matrix         Single-cell gene x cluster dot plot
  Econ/Social:
    36. plot_spec_curve_coefplot          Specification curve / multi-model coefplot
    37. plot_rdd_discontinuity            Regression discontinuity design (RDD)
    38. plot_lorenz_gini                  Lorenz inequality curve + Gini badge
    39. plot_marginal_effects_hist        Interaction marginal effect + density hist
  AI/CS:
    40. plot_scaling_law_loglog           Power-law scaling curve (log-log)
    41. plot_attention_token_map          Token attention matrix + sink strip
    42. plot_loss_landscape_contour       2D loss landscape contours + trajectory
    43. plot_hyperparam_sensitivity_grid  2D hyperparameter sensitivity grid + marginals
  Earth/Chem/Phys/Eng:
    44. plot_wind_rose_polar              Polar wind-rose stacked frequency histogram
    45. plot_stacked_spectra_waterfall    Offset stacked XRD/Raman/FTIR spectra
    46. plot_streamplot_vector_field      2D potential contour + streamline flow
    47. plot_ternary_contour_filled       Interpolated filled ternary phase contour
    48. plot_research_timeline_gantt      Research phase Gantt + milestone diamonds
    49. plot_dual_dist_box_ecdf           Paired Box+Jitter + ECDF distribution summary
    50. plot_subgroup_forest_interaction  Subgroup forest w/ N, 95% CI & p-interaction
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress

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
_BLUE_CMAP = LinearSegmentedColormap.from_list("tj5_blue", ["#F8FAFC", "#CCE0F2", "#7AB0DC", "#2A72B0", "#13426B"])
_SEQ_TEAL = LinearSegmentedColormap.from_list("tj5_teal", ["#F5F9FA", "#CBE6E4", "#6FB8B3", "#1E7F79", "#104A46"])
_DIV_SOFT = LinearSegmentedColormap.from_list("tj5_div", ["#3B73A8", "#BFD6EB", "#F8FAFB", "#F3CBB6", "#C25232"])


def _fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def _ct(title: str, w: int = 48) -> str:
    s = str(title)
    return _wrap_label(s, w, 2) if len(s) > w - 2 else s


# 31. GO/KEGG Pathway Enrichment Bubble DotPlot
def plot_enrichment_dotplot(
    pathways: Sequence[str],
    gene_ratio: Sequence[float],
    counts: Sequence[float],
    neg_log_fdr: Sequence[float],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    pl = [_short_label(str(p), 28) for p in pathways]
    _ensure_glyph_font(pl, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    gr = np.asarray(gene_ratio, float)
    cnt = np.maximum(1.0, np.asarray(counts, float))
    fdr = np.asarray(neg_log_fdr, float)
    order = np.argsort(gr)
    pl = [pl[i] for i in order]; gr, cnt, fdr = gr[order], cnt[order], fdr[order]
    sizes = 42.0 + 230.0 * (cnt - cnt.min()) / max(float(cnt.max() - cnt.min()), 1.0)

    fig, ax = plt.subplots(figsize=(7.0, 4.45), dpi=300)
    ys = np.arange(len(pl))
    sc = ax.scatter(gr, ys, s=sizes, c=fdr, cmap=_BLUE_CMAP, edgecolors=CHARCOAL, lw=0.85, zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels(pl, fontsize=7.6)
    ax.set_xlabel("Gene Ratio", fontsize=8.6)
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", color="#EAEAEA", lw=0.65, zorder=0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.03)
    cb.set_label("\u2212log$_{10}$(FDR)", fontsize=7.6); cb.ax.tick_params(labelsize=6.9)
    # Compact size legend using 3 representative counts
    for q in [cnt.min(), 0.5 * (cnt.min() + cnt.max()), cnt.max()]:
        sz = 42.0 + 230.0 * (q - cnt.min()) / max(float(cnt.max() - cnt.min()), 1.0)
        ax.scatter([], [], s=sz, facecolors="#FFFFFF", edgecolors=CHARCOAL, lw=0.8, label=f"n={int(round(q))}")
    ax.legend(title="Genes", title_fontsize=7.0, fontsize=6.8, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CFD7DF")
    fig.subplots_adjust(left=0.31, right=0.89, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 32. GWAS Manhattan Plot
def plot_manhattan_gwas(
    chroms: Sequence[int],
    positions: Sequence[float],
    pvals: Sequence[float],
    title: str,
    out_stem: Path,
    gw_thresh: float = 7.3,
    sug_thresh: float = 5.0,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(title)
    title = _sanitize_scripts_for_active_font(title)[0]

    ch = np.asarray(chroms, int)
    pos = np.asarray(positions, float)
    pv = np.clip(np.asarray(pvals, float), 1e-30, 1.0)
    nlp = -np.log10(pv)
    uniq_c = sorted(np.unique(ch).tolist())

    x_plot = np.zeros_like(pos)
    ticks, tlbls = [], []
    offset = 0.0
    for c_id in uniq_c:
        msk = ch == c_id
        pc = pos[msk]
        span = max(1.0, float(pc.max() - pc.min()))
        x_plot[msk] = (pc - pc.min()) + offset
        ticks.append(offset + 0.5 * span); tlbls.append(str(c_id))
        offset += span * 1.18

    fig, ax = plt.subplots(figsize=(7.1, 4.35), dpi=300)
    pal2 = [OKABE_ITO[0], "#6B86A3"]
    for idx, c_id in enumerate(uniq_c):
        msk = ch == c_id
        ax.scatter(x_plot[msk], nlp[msk], s=8, color=pal2[idx % 2], alpha=0.72, lw=0, rasterized=True)
    hits = nlp >= gw_thresh
    if hits.any():
        ax.scatter(x_plot[hits], nlp[hits], s=20, facecolors=OKABE_ITO[1], edgecolors=CHARCOAL, lw=0.6, zorder=4)
        top_k = np.argsort(-nlp)[:3]
        for ti in top_k:
            if nlp[ti] >= gw_thresh:
                ax.annotate(f"chr{ch[ti]}", (x_plot[ti], nlp[ti]), xytext=(0, 6), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=CHARCOAL)
    ax.axhline(gw_thresh, color=OKABE_ITO[1], ls="--", lw=0.95, label=f"GW sig. ({gw_thresh:.1f})")
    ax.axhline(sug_thresh, color="#7F8C9A", ls=":", lw=0.9, label=f"Suggestive ({sug_thresh:.1f})")
    ax.set_xticks(ticks); ax.set_xticklabels(tlbls, fontsize=7.0)
    ax.set_ylim(0, max(gw_thresh * 1.35, float(nlp.max()) * 1.18))
    ax.set_xlabel("Chromosome", fontsize=8.5); ax.set_ylabel("\u2212log$_{10}$(p-value)", fontsize=8.5)
    ax.set_title(_ct(title, 54), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)
    ax.legend(loc="upper right", frameon=False, fontsize=7.3, ncol=2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.16)
    return _save_pair(fig, out_stem)


# 33. 4-Parameter Logistic IC50 / EC50 Dose-Response Curve
def _four_pl(logx, bot, top, log_ic50, hill):
    return bot + (top - bot) / (1.0 + 10.0 ** ((log_ic50 - logx) * hill))


def plot_dose_response_4pl(
    log_doses: Sequence[float],
    responses_dict: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(responses_dict.keys()), xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    lx = np.asarray(log_doses, float)
    xg = np.linspace(float(lx.min()) - 0.3, float(lx.max()) + 0.3, 120)
    fig, ax = plt.subplots(figsize=(6.8, 4.35), dpi=300)
    for i, (nm, (ym, ysd)) in enumerate(responses_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ya = np.asarray(ym, float); se = np.maximum(0.0, np.asarray(ysd, float))
        ax.errorbar(lx, ya, yerr=se, fmt="o", ms=4.8, mfc="#FFFFFF", mew=1.2, color=col, capsize=2.6, lw=0.9, zorder=3)
        try:
            popt, _ = curve_fit(_four_pl, lx, ya, p0=[float(ya.min()), float(ya.max()), float(np.median(lx)), -1.0], maxfev=8000)
            ax.plot(xg, _four_pl(xg, *popt), color=col, lw=1.8, label=f"{_short_label(nm, 14)} (pIC$_{{50}}$={_fmt_minus(f'{-popt[2]:.2f}')})")
            ic_y = 0.5 * (popt[0] + popt[1])
            ax.plot([popt[2], popt[2]], [ax.get_ylim()[0] if i > 0 else float(ya.min()) - 5, ic_y], color=col, ls=":", lw=0.9, alpha=0.8)
        except Exception:
            ax.plot(lx, ya, color=col, lw=1.8, label=_short_label(nm, 14))
    ax.axhline(50.0, color="#9AA4AF", ls="--", lw=0.85)
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_ylim(-5, 118)
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 34. Competing-Risks Cumulative Incidence Curves
def plot_cumulative_incidence(
    times: Sequence[float],
    causes_dict: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    xlabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(causes_dict.keys()), xlabel, title)
    xlabel, title = _sanitize_scripts_for_active_font(xlabel, title)

    ta = np.asarray(times, float)
    fig, ax = plt.subplots(figsize=(6.9, 4.3), dpi=300)
    lss = ["-", "--", "-.", ":"]
    for i, (nm, (cif, ci_half)) in enumerate(causes_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ya = np.clip(np.asarray(cif, float), 0.0, 1.0)
        ch = np.maximum(0.0, np.asarray(ci_half, float))
        ax.step(ta, ya * 100.0, where="post", color=col, lw=1.9, ls=lss[i % 4], label=f"{_short_label(nm, 16)} ({ya[-1]*100:.1f}%)")
        ax.fill_between(ta, np.clip(ya - ch, 0, 1) * 100.0, np.clip(ya + ch, 0, 1) * 100.0, step="post", color=col, alpha=0.14)
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel("Cumulative Incidence (%)", fontsize=8.6)
    ax.set_ylim(0, min(102.0, max(float(np.max(v[0])) for v in causes_dict.values()) * 135.0 + 5.0))
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 35. Single-Cell Marker Gene x Cluster DotPlot Matrix
def plot_scrna_dotplot_matrix(
    clusters: Sequence[str],
    genes: Sequence[str],
    pct_expr: Sequence[Sequence[float]],
    mean_expr: Sequence[Sequence[float]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    cl = [_short_label(str(c), 12) for c in clusters]
    gn = [_short_label(str(g), 10) for g in genes]
    _ensure_glyph_font(cl, gn, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    pm = np.clip(np.asarray(pct_expr, float), 0.0, 100.0)
    mm = np.asarray(mean_expr, float)
    nr, nc = pm.shape
    rr, cc = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    sc = ax.scatter(cc.ravel(), rr.ravel(), s=12.0 + 2.1 * pm.ravel(), c=mm.ravel(), cmap=_DIV_SOFT,
                    edgecolors=CHARCOAL, lw=0.65, vmin=-2.0, vmax=2.0, zorder=3)
    ax.set_xticks(range(nc)); ax.set_xticklabels(gn, fontsize=7.6, rotation=32, ha="right")
    ax.set_yticks(range(nr)); ax.set_yticklabels(cl, fontsize=7.8)
    ax.set_xlim(-0.6, nc - 0.4); ax.set_ylim(-0.6, nr - 0.4); ax.invert_yaxis()
    ax.set_title(_ct(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#EFF2F5", lw=0.6, zorder=0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Mean Z-score", fontsize=7.5); cb.ax.tick_params(labelsize=6.8)
    for pv in [20, 60, 100]:
        ax.scatter([], [], s=12.0 + 2.1 * pv, facecolors="#E1E6EC", edgecolors=CHARCOAL, lw=0.65, label=f"{pv}%")
    ax.legend(title="% Expr.", title_fontsize=7.0, fontsize=6.8, bbox_to_anchor=(1.18, 0.02), loc="lower left", frameon=False)
    fig.subplots_adjust(left=0.16, right=0.80, top=0.88, bottom=0.19)
    return _save_pair(fig, out_stem)


# 36. Specification Curve / Multi-Model Coefficient Plot
def plot_spec_curve_coefplot(
    estimates: Sequence[float],
    ci_half: Sequence[float],
    spec_matrix: Sequence[Sequence[bool]],
    spec_names: Sequence[str],
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    sn = [_short_label(str(s), 16) for s in spec_names]
    _ensure_glyph_font(sn, ylabel, title)
    ylabel, title = _sanitize_scripts_for_active_font(ylabel, title)

    est = np.asarray(estimates, float); ci = np.abs(np.asarray(ci_half, float))
    smat = np.asarray(spec_matrix, bool)
    order = np.argsort(est)
    est, ci, smat = est[order], ci[order], smat[:, order]
    n_m, n_s = len(est), len(sn)
    xs = np.arange(n_m)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.7), dpi=300, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3], "hspace": 0.12})
    ax1.axhline(0.0, color="#7F8C9A", ls="--", lw=0.9)
    ax1.errorbar(xs, est, yerr=ci, fmt="o", ms=3.5, color=OKABE_ITO[0], ecolor="#8BAAC7", elinewidth=1.0, capsize=0)
    ax1.set_ylabel(ylabel, fontsize=8.4)
    ax1.set_title(_ct(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax1.spines[["top", "right"]].set_visible(False); ax1.grid(axis="y", color="#EAEAEA", lw=0.6)

    for r in range(n_s):
        if r % 2 == 0:
            ax2.axhspan(r - 0.42, r + 0.42, color="#F3F5F8", zorder=0)
        act = np.nonzero(smat[r])[0]
        if len(act):
            ax2.scatter(act, np.full(len(act), r), s=18, color=CHARCOAL, marker="s", zorder=2)
    ax2.set_yticks(range(n_s)); ax2.set_yticklabels(sn, fontsize=7.4)
    ax2.set_ylim(-0.6, n_s - 0.4); ax2.invert_yaxis()
    ax2.set_xlabel("Model Specification (sorted by estimate)", fontsize=8.3)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.89, bottom=0.12)
    return _save_pair(fig, out_stem)


# 37. Regression Discontinuity Design (RDD)
def plot_rdd_discontinuity(
    x: Sequence[float],
    y: Sequence[float],
    cutoff: float,
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    xa = np.asarray(x, float); ya = np.asarray(y, float)
    left = xa < cutoff; right = xa >= cutoff
    fig, ax = plt.subplots(figsize=(6.9, 4.3), dpi=300)
    # Binned scatter means
    for msk, col, lbl in [(left, "#6C7D8E", "Pre-cutoff"), (right, OKABE_ITO[0], "Post-cutoff")]:
        bx, by = [], []
        if msk.sum() >= 6:
            edges = np.linspace(float(xa[msk].min()), float(xa[msk].max()), 11)
            for e0, e1 in zip(edges[:-1], edges[1:]):
                bm = msk & (xa >= e0) & (xa <= e1)
                if bm.sum() >= 1:
                    bx.append(float(xa[bm].mean())); by.append(float(ya[bm].mean()))
        ax.scatter(bx, by, s=26, facecolors="#FFFFFF", edgecolors=col, lw=1.2, zorder=3, label=lbl)
        if msk.sum() >= 4:
            res = linregress(xa[msk], ya[msk])
            xg = np.linspace(float(xa[msk].min()), float(xa[msk].max()), 60)
            ax.plot(xg, res.intercept + res.slope * xg, color=col, lw=1.9, zorder=4)
    ax.axvline(cutoff, color=OKABE_ITO[1], ls="--", lw=1.15)
    y_l = linregress(xa[left], ya[left]).intercept + linregress(xa[left], ya[left]).slope * cutoff if left.sum() >= 4 else 0.0
    y_r = linregress(xa[right], ya[right]).intercept + linregress(xa[right], ya[right]).slope * cutoff if right.sum() >= 4 else 0.0
    jump = y_r - y_l
    ax.text(0.04, 0.93, f"RD jump \u03c4 = {_fmt_minus(f'{jump:+.2f}')}", transform=ax.transAxes, fontsize=7.6, fontweight="bold",
            va="top", bbox=dict(boxstyle="round,pad=0.25", facecolor=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.8))
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="lower right", frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 38. Lorenz Inequality Curve + Gini Coefficient
def plot_lorenz_gini(
    curves_dict: Dict[str, Sequence[float]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(curves_dict.keys()), title)
    title = _sanitize_scripts_for_active_font(title)[0]

    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=300)
    ax.plot([0, 100], [0, 100], color="#7F8C9A", ls="--", lw=1.0, label="Perfect equality")
    for i, (nm, raw) in enumerate(curves_dict.items()):
        v = np.sort(np.maximum(0.0, np.asarray(raw, float)))
        cum = np.concatenate([[0.0], np.cumsum(v) / max(float(v.sum()), 1e-9) * 100.0])
        px = np.linspace(0, 100, len(cum))
        area = float(np.trapezoid(cum / 100.0, px / 100.0)) if hasattr(np, "trapezoid") else float(np.trapz(cum / 100.0, px / 100.0))
        gini = 1.0 - 2.0 * area
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ax.plot(px, cum, color=col, lw=1.9, label=f"{_short_label(nm, 14)} (G={gini:.3f})")
        if i == 0:
            ax.fill_between(px, cum, px, color=PASTELS["sky"], alpha=0.28)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Cumulative Population (%)", fontsize=8.5)
    ax.set_ylabel("Cumulative Outcome Share (%)", fontsize=8.5)
    ax.set_title(_ct(title, 40), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.13, right=0.95, top=0.89, bottom=0.12)
    return _save_pair(fig, out_stem)


# 39. Interaction Marginal Effect + Moderator Density Histogram
def plot_marginal_effects_hist(
    z_grid: Sequence[float],
    me: Sequence[float],
    ci_half: Sequence[float],
    z_samples: Sequence[float],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    zg = np.asarray(z_grid, float); mv = np.asarray(me, float); ci = np.abs(np.asarray(ci_half, float))
    zs = np.asarray(z_samples, float)
    fig, ax = plt.subplots(figsize=(6.9, 4.35), dpi=300)
    ax_h = ax.twinx()
    ax_h.hist(zs, bins=18, color=PASTELS["slate"], edgecolor="#FFFFFF", alpha=0.65, zorder=0)
    ax_h.set_ylim(0, float(np.histogram(zs, bins=18)[0].max()) * 3.8)
    ax_h.set_yticks([]); ax_h.spines[["top", "right", "left"]].set_visible(False)

    ax.set_zorder(ax_h.get_zorder() + 1); ax.patch.set_visible(False)
    ax.axhline(0.0, color="#7F8C9A", ls="--", lw=0.9)
    ax.fill_between(zg, mv - ci, mv + ci, color=PASTELS["sky"], alpha=0.55)
    ax.plot(zg, mv, color=OKABE_ITO[0], lw=2.0, label="Marginal effect (95% CI)")
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper left", frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 40. Log-Log Power-Law Scaling Law Curve
def plot_scaling_law_loglog(
    compute_dict: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(compute_dict.keys()), xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    fig, ax = plt.subplots(figsize=(6.8, 4.35), dpi=300)
    for i, (nm, (xs, ys)) in enumerate(compute_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        xa = np.maximum(1e-9, np.asarray(xs, float)); ya = np.maximum(1e-9, np.asarray(ys, float))
        ax.scatter(xa, ya, s=30, facecolors="#FFFFFF", edgecolors=col, lw=1.25, zorder=3)
        res = linregress(np.log10(xa), np.log10(ya))
        xg = np.logspace(np.log10(xa.min()), np.log10(xa.max()), 60)
        yg = 10.0 ** (res.intercept + res.slope * np.log10(xg))
        ax.plot(xg, yg, color=col, lw=1.8, label=f"{_short_label(nm, 14)} (\u03b1={_fmt_minus(f'{res.slope:.2f}')}, R\u00b2={res.rvalue**2:.3f})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_ct(title, 48), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(which="major", color="#E5E9EE", lw=0.7)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 41. Token Attention Weight Matrix + Marginal Attention Sink Strip
def plot_attention_token_map(
    attn: Sequence[Sequence[float]],
    tokens: Sequence[str],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    tk = [_short_label(str(t), 9) for t in tokens]
    _ensure_glyph_font(tk, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    mat = np.maximum(0.0, np.asarray(attn, float))
    n = mat.shape[0]
    col_mean = mat.mean(axis=0)
    fig, (ax_top, ax_hm) = plt.subplots(2, 1, figsize=(6.4, 5.2), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.0, 3.8], "hspace": 0.08})
    ax_top.bar(range(n), col_mean, color=PASTELS["lavender"], edgecolor=CHARCOAL, lw=0.7, width=0.65)
    ax_top.set_ylabel("Mean\nAttn.", fontsize=7.2); ax_top.spines[["top", "right"]].set_visible(False)
    ax_top.tick_params(axis="x", length=0); ax_top.tick_params(axis="y", labelsize=6.6)
    im = ax_hm.imshow(mat, cmap=_SEQ_TEAL, aspect="auto")
    ax_hm.set_xticks(range(n)); ax_hm.set_xticklabels(tk, fontsize=7.4, rotation=32, ha="right")
    ax_hm.set_yticks(range(n)); ax_hm.set_yticklabels(tk, fontsize=7.4)
    ax_hm.set_xlabel("Key Token", fontsize=8.3); ax_hm.set_ylabel("Query Token", fontsize=8.3)
    for sp in ax_hm.spines.values():
        sp.set_color(CHARCOAL); sp.set_linewidth(0.8)
    cb = fig.colorbar(im, ax=[ax_top, ax_hm], fraction=0.042, pad=0.03)
    cb.ax.tick_params(labelsize=6.8)
    fig.suptitle(_ct(title, 44), fontsize=9.7, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.89, bottom=0.15)
    return _save_pair(fig, out_stem)


# 42. 2D Loss Landscape Contour + Optimization Trajectory
def plot_loss_landscape_contour(
    gx: Sequence[float],
    gy: Sequence[float],
    Z: Sequence[Sequence[float]],
    traj_x: Sequence[float],
    traj_y: Sequence[float],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(title)
    title = _sanitize_scripts_for_active_font(title)[0]

    X, Y = np.meshgrid(np.asarray(gx, float), np.asarray(gy, float))
    Zm = np.asarray(Z, float)
    tx, ty = np.asarray(traj_x, float), np.asarray(traj_y, float)
    fig, ax = plt.subplots(figsize=(6.5, 4.75), dpi=300)
    cf = ax.contourf(X, Y, Zm, levels=16, cmap=_BLUE_CMAP, alpha=0.88)
    ax.contour(X, Y, Zm, levels=8, colors=CHARCOAL, linewidths=0.45, alpha=0.45)
    ax.plot(tx, ty, color=OKABE_ITO[1], lw=2.0, marker="o", ms=3.5, mfc="#FFFFFF", zorder=4, label="Optimizer path")
    ax.scatter([tx[0]], [ty[0]], s=56, marker="s", color=PASTELS["amber"], edgecolors=CHARCOAL, lw=0.9, zorder=5, label="Start")
    ax.scatter([tx[-1]], [ty[-1]], s=96, marker="*", color=OKABE_ITO[2], edgecolors=CHARCOAL, lw=0.7, zorder=6, label="Optimum")
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Loss", fontsize=7.8); cb.ax.tick_params(labelsize=6.8)
    ax.set_xlabel("Filter Direction 1", fontsize=8.5); ax.set_ylabel("Filter Direction 2", fontsize=8.5)
    ax.set_title(_ct(title, 44), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CFD7DF", fontsize=7.2)
    fig.subplots_adjust(left=0.11, right=0.88, top=0.89, bottom=0.13)
    return _save_pair(fig, out_stem)


# 43. 2D Hyperparameter Sensitivity Grid + Marginal Means
def plot_hyperparam_sensitivity_grid(
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    matrix: Sequence[Sequence[float]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    rl = [str(x) for x in row_labels]; cl = [str(x) for x in col_labels]
    _ensure_glyph_font(rl, cl, xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)

    mat = np.asarray(matrix, float)
    nr, nc = mat.shape
    best_r, best_c = divmod(int(np.argmax(mat)), nc)
    fig = plt.figure(figsize=(6.8, 4.9), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[4.0, 1.0], height_ratios=[0.95, 3.8], wspace=0.08, hspace=0.08)
    ax_t = fig.add_subplot(gs[0, 0]); ax_m = fig.add_subplot(gs[1, 0]); ax_r = fig.add_subplot(gs[1, 1], sharey=ax_m)
    ax_c = fig.add_subplot(gs[0, 1]); ax_c.axis("off")

    ax_m.imshow(mat, cmap=_SEQ_TEAL, aspect="auto")
    vmin, vmax = float(mat.min()), float(mat.max())
    for i in range(nr):
        for j in range(nc):
            tc = "#FFFFFF" if (mat[i, j] - vmin) / max(vmax - vmin, 1e-9) > 0.62 else CHARCOAL
            ax_m.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold" if (i, j) == (best_r, best_c) else "normal")
    ax_m.add_patch(Rectangle((best_c - 0.48, best_r - 0.48), 0.96, 0.96, fill=False, edgecolor=OKABE_ITO[1], lw=2.0, zorder=4))
    ax_m.set_xticks(range(nc)); ax_m.set_xticklabels(cl, fontsize=7.5)
    ax_m.set_yticks(range(nr)); ax_m.set_yticklabels(rl, fontsize=7.5)
    ax_m.set_xlabel(xlabel, fontsize=8.4); ax_m.set_ylabel(ylabel, fontsize=8.4)
    ax_t.bar(range(nc), mat.mean(axis=0), color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.75, width=0.6)
    ax_t.set_xlim(-0.5, nc - 0.5); ax_t.set_xticks([]); ax_t.set_ylabel("Col μ", fontsize=7.0)
    ax_t.set_ylim(vmin - 0.2 * (vmax - vmin + 1), vmax + 0.15 * (vmax - vmin + 1)); ax_t.spines[["top", "right"]].set_visible(False)
    ax_r.barh(range(nr), mat.mean(axis=1), color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.75, height=0.6)
    ax_r.set_xlim(vmin - 0.2 * (vmax - vmin + 1), vmax + 0.15 * (vmax - vmin + 1)); ax_r.tick_params(axis="y", labelleft=False); ax_r.set_xlabel("Row μ", fontsize=7.0)
    ax_r.spines[["top", "right"]].set_visible(False)
    ax_c.text(0.5, 0.5, f"Best\n{mat[best_r, best_c]:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.3", facecolor=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.8))
    fig.suptitle(_ct(title, 46), fontsize=9.7, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.13)
    return _save_pair(fig, out_stem)


# 44. Polar Wind-Rose Stacked Frequency Histogram
def plot_wind_rose_polar(
    angles_deg: Sequence[float],
    speeds: Sequence[float],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(title)
    title = _sanitize_scripts_for_active_font(title)[0]

    ang = np.asarray(angles_deg, float) % 360.0
    spd = np.maximum(0.0, np.asarray(speeds, float))
    n_dir = 16
    dir_edges = np.linspace(0, 360, n_dir + 1)
    spd_bins = [(0, 4, "0–4 m/s"), (4, 8, "4–8 m/s"), (8, 12, "8–12 m/s"), (12, 99, ">12 m/s")]
    cols = [PASTELS["sky"], PASTELS["mint"], PASTELS["amber"], PASTELS["coral"]]
    centers = np.deg2rad(0.5 * (dir_edges[:-1] + dir_edges[1:]))
    width = 2 * np.pi / n_dir * 0.86

    fig, ax = plt.subplots(figsize=(5.7, 5.2), dpi=300, subplot_kw={"polar": True})
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontsize=8.0, fontweight="bold")
    ax.set_rlabel_position(22.5)
    bottom = np.zeros(n_dir)
    for (s0, s1, lbl), col in zip(spd_bins, cols):
        msk = (spd >= s0) & (spd < s1)
        h, _ = np.histogram(ang[msk], bins=dir_edges)
        pct = h / max(len(ang), 1) * 100.0
        ax.bar(centers, pct, width=width, bottom=bottom, color=col, edgecolor=CHARCOAL, lw=0.65, label=lbl)
        bottom += pct
    ax.grid(color="#DCE2E8", lw=0.7)
    ax.spines["polar"].set_color(CHARCOAL); ax.spines["polar"].set_linewidth(0.85)
    ax.set_title(_ct(title, 40), fontsize=9.7, fontweight="bold", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=7.4)
    fig.subplots_adjust(left=0.10, right=0.90, top=0.85, bottom=0.17)
    return _save_pair(fig, out_stem)


# 45. Stacked Offset XRD / Raman / FTIR Spectra Waterfall
def plot_stacked_spectra_waterfall(
    x: Sequence[float],
    spectra_dict: Dict[str, Sequence[float]],
    xlabel: str,
    title: str,
    out_stem: Path,
    guide_xs: Optional[Sequence[float]] = None,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(spectra_dict.keys()), xlabel, title)
    xlabel, title = _sanitize_scripts_for_active_font(xlabel, title)

    xa = np.asarray(x, float)
    items = list(spectra_dict.items())
    max_amp = max(float(np.ptp(np.asarray(v, float))) for _, v in items) if items else 1.0
    step = max(1e-3, max_amp * 0.92)
    fig, ax = plt.subplots(figsize=(7.1, 4.55), dpi=300)
    if guide_xs:
        for gx in guide_xs:
            ax.axvline(float(gx), color="#B8C2CC", ls="--", lw=0.8, zorder=0)
    for i, (nm, raw) in enumerate(items):
        yv = np.asarray(raw, float)
        yv = yv - float(np.min(yv)) + i * step
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ax.plot(xa, yv, color=col, lw=1.65, zorder=3)
        ax.text(float(xa.max()) + (float(xa.max() - xa.min())) * 0.015, float(yv[0]) + 0.16 * step,
                _short_label(str(nm), 14), ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax.set_xlim(float(xa.min()), float(xa.max()) + (float(xa.max() - xa.min())) * 0.22)
    ax.set_yticks([]); ax.set_ylabel("Intensity (a.u., offset)", fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_title(_ct(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 46. 2D Potential Contour + Streamline Vector Field
def plot_streamplot_vector_field(
    gx: Sequence[float],
    gy: Sequence[float],
    U: Sequence[Sequence[float]],
    V: Sequence[Sequence[float]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(title)
    title = _sanitize_scripts_for_active_font(title)[0]

    xa = np.asarray(gx, float); ya = np.asarray(gy, float)
    Ua = np.asarray(U, float); Va = np.asarray(V, float)
    spd = np.sqrt(Ua**2 + Va**2)
    fig, ax = plt.subplots(figsize=(6.5, 4.7), dpi=300)
    cf = ax.contourf(xa, ya, spd, levels=14, cmap=_SEQ_TEAL, alpha=0.58)
    ax.streamplot(xa, ya, Ua, Va, color=CHARCOAL, linewidth=0.95, density=1.25, arrowsize=0.9)
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("|v|", fontsize=8.0); cb.ax.tick_params(labelsize=6.8)
    ax.set_xlabel("x", fontsize=8.6); ax.set_ylabel("y", fontsize=8.6)
    ax.set_title(_ct(title, 44), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    for sp in ax.spines.values():
        sp.set_color(CHARCOAL); sp.set_linewidth(0.85)
    fig.subplots_adjust(left=0.11, right=0.88, top=0.89, bottom=0.13)
    return _save_pair(fig, out_stem)


# 47. Interpolated Filled Ternary Phase Contour
def plot_ternary_contour_filled(
    comp_abc: Sequence[Tuple[float, float, float]],
    values: Sequence[float],
    labels_abc: Tuple[str, str, str],
    cbar_label: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(labels_abc), cbar_label, title)
    cbar_label, title = _sanitize_scripts_for_active_font(cbar_label, title)

    arr = np.maximum(0.0, np.asarray(comp_abc, float))
    s = np.where(arr.sum(axis=1, keepdims=True) > 0, arr.sum(axis=1, keepdims=True), 1.0)
    arr = arr / s
    a, b, c = arr[:, 0], arr[:, 1], arr[:, 2]
    h = np.sqrt(3.0) / 2.0
    xs = b + 0.5 * c; ys = c * h
    vals = np.asarray(values, float)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    tri = mtri.Triangulation(xs, ys)
    cf = ax.tricontourf(tri, vals, levels=12, cmap=_BLUE_CMAP)
    ax.tricontour(tri, vals, levels=6, colors=CHARCOAL, linewidths=0.45, alpha=0.45)
    ax.add_patch(Polygon([[0, 0], [1, 0], [0.5, h]], closed=True, fill=False, edgecolor=CHARCOAL, lw=1.35))
    bi = int(np.argmax(vals))
    ax.scatter([xs[bi]], [ys[bi]], s=110, marker="*", color=OKABE_ITO[1], edgecolor=CHARCOAL, lw=0.7, zorder=5)
    ax.text(0.5, h + 0.045, labels_abc[2], ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.text(-0.03, -0.04, labels_abc[0], ha="right", va="top", fontsize=8.4, fontweight="bold")
    ax.text(1.03, -0.04, labels_abc[1], ha="left", va="top", fontsize=8.4, fontweight="bold")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-0.16, 1.16); ax.set_ylim(-0.12, h + 0.14)
    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", fraction=0.045, pad=0.04, shrink=0.72)
    cb.set_label(cbar_label, fontsize=7.8); cb.ax.tick_params(labelsize=6.8)
    ax.set_title(_ct(title, 42), fontsize=9.7, fontweight="bold", pad=8)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.89, bottom=0.12)
    return _save_pair(fig, out_stem)


# 48. Research Phase Timeline / Milestone Gantt Chart
def plot_research_timeline_gantt(
    tasks: Sequence[Tuple[str, float, float, str]],
    xlabel: str,
    title: str,
    out_stem: Path,
    now_x: Optional[float] = None,
) -> Tuple[Path, Path]:
    """`tasks` rows: (label, start, duration, phase_group)."""
    apply_topjournal_rc()
    _ensure_glyph_font([t[0] for t in tasks], [t[3] for t in tasks], xlabel, title)
    xlabel, title = _sanitize_scripts_for_active_font(xlabel, title)

    groups = list(dict.fromkeys(t[3] for t in tasks))
    gcol = {g: _PASTEL_LIST[i % len(_PASTEL_LIST)] for i, g in enumerate(groups)}
    fig, ax = plt.subplots(figsize=(7.3, 4.15), dpi=300)
    ys = np.arange(len(tasks))
    for i, (nm, st, dur, grp) in enumerate(tasks):
        ax.barh(i, dur, left=st, height=0.56, color=gcol[grp], edgecolor=CHARCOAL, lw=0.85, zorder=3)
        ax.scatter([st + dur], [i], marker="D", s=26, color=OKABE_ITO[0], edgecolor=CHARCOAL, lw=0.7, zorder=4)
    if now_x is not None:
        ax.axvline(now_x, color=OKABE_ITO[1], ls="--", lw=1.1, label="Current")
    ax.set_yticks(ys); ax.set_yticklabels([_short_label(t[0], 22) for t in tasks], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_title(_ct(title, 50), fontsize=9.7, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#EAEAEA", lw=0.65)
    handles = [Patch(facecolor=gcol[g], edgecolor=CHARCOAL, lw=0.75, label=g) for g in groups]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=min(4, len(groups)), frameon=False, fontsize=7.4)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.89, bottom=0.22)
    return _save_pair(fig, out_stem)


# 49. Paired Dual-Distribution Summary (Box + Jitter | ECDF)
def plot_dual_dist_box_ecdf(
    groups_dict: Dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    names = [_short_label(str(k), 12) for k in groups_dict.keys()]
    _ensure_glyph_font(names, ylabel, title)
    ylabel, title = _sanitize_scripts_for_active_font(ylabel, title)

    rng = np.random.default_rng(19)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), dpi=300)
    data = [np.asarray(v, float) for v in groups_dict.values()]
    bp = ax1.boxplot(data, tick_labels=names, patch_artist=True, widths=0.52, showfliers=False)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(_PASTEL_LIST[i % len(_PASTEL_LIST)]); patch.set_edgecolor(CHARCOAL); patch.set_linewidth(0.85)
    for med in bp["medians"]:
        med.set_color(CHARCOAL); med.set_linewidth(1.5)
    for i, arr in enumerate(data):
        jit = rng.uniform(-0.14, 0.14, size=len(arr))
        ax1.scatter(np.full(len(arr), i + 1) + jit, arr, s=12, facecolors="#FFFFFF", edgecolors=OKABE_ITO[i % len(OKABE_ITO)], lw=0.7, alpha=0.8, zorder=3)
        sx = np.sort(arr); sy = np.arange(1, len(sx) + 1) / max(len(sx), 1)
        ax2.step(sx, sy, where="post", color=OKABE_ITO[i % len(OKABE_ITO)], lw=1.7, label=names[i])
    ax1.set_ylabel(ylabel, fontsize=8.4); ax1.set_title("(a) Box & Replicates", fontsize=9.0, fontweight="bold", loc="left")
    ax2.set_xlabel(ylabel, fontsize=8.4); ax2.set_ylabel("Cumulative Prob.", fontsize=8.4); ax2.set_title("(b) Empirical CDF", fontsize=9.0, fontweight="bold", loc="left")
    for a_i in (ax1, ax2):
        a_i.spines[["top", "right"]].set_visible(False); a_i.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.4)
    fig.suptitle(_ct(title, 54), fontsize=9.7, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.16, wspace=0.26)
    return _save_pair(fig, out_stem)


# 50. Clinical / Causal Subgroup Forest Plot w/ Interaction p-Value Column
def plot_subgroup_forest_interaction(
    rows: Sequence[Tuple[str, int, float, float, float, str]],
    xlabel: str,
    title: str,
    out_stem: Path,
    null_x: float = 1.0,
) -> Tuple[Path, Path]:
    """`rows`: (subgroup_label, n, estimate, lo95, hi95, p_interaction_str)."""
    apply_topjournal_rc()
    _ensure_glyph_font([r[0] for r in rows], xlabel, title)
    xlabel, title = _sanitize_scripts_for_active_font(xlabel, title)

    n_r = len(rows)
    est = np.array([float(r[2]) for r in rows])
    lo = np.array([float(r[3]) for r in rows])
    hi = np.array([float(r[4]) for r in rows])
    ys = np.arange(n_r)

    fig = plt.figure(figsize=(7.6, max(3.9, 0.44 * n_r + 1.5)), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 2.2, 1.45], wspace=0.08)
    ax_l = fig.add_subplot(gs[0, 0]); ax_f = fig.add_subplot(gs[0, 1], sharey=ax_l); ax_r = fig.add_subplot(gs[0, 2], sharey=ax_l)

    ax_l.set_xlim(0, 1); ax_l.axis("off")
    ax_r.set_xlim(0, 1); ax_r.axis("off")
    ax_l.text(0.02, -0.82, "Subgroup", fontsize=7.6, fontweight="bold", va="center")
    ax_l.text(0.95, -0.82, "N", fontsize=7.6, fontweight="bold", ha="right", va="center")
    ax_r.text(0.02, -0.82, "Est. [95% CI]", fontsize=7.6, fontweight="bold", va="center")
    ax_r.text(0.98, -0.82, "p-int.", fontsize=7.6, fontweight="bold", ha="right", va="center")

    for i, (lbl, nv, ev, lv, hv, pi) in enumerate(rows):
        if i % 2 == 0:
            ax_f.axhspan(i - 0.45, i + 0.45, color="#F4F6F9", zorder=0)
        ax_l.text(0.02, i, _short_label(str(lbl), 20), fontsize=7.5, va="center", color=CHARCOAL)
        ax_l.text(0.95, i, str(nv), fontsize=7.5, ha="right", va="center", color=CHARCOAL)
        ax_r.text(0.02, i, f"{ev:.2f} [{lv:.2f}, {hv:.2f}]", fontsize=7.1, va="center", color=CHARCOAL)
        ax_r.text(0.98, i, str(pi), fontsize=7.1, ha="right", va="center", color=CHARCOAL)

    ax_f.axvline(null_x, color="#7F8C9A", ls="--", lw=1.0, zorder=1)
    ax_f.errorbar(est, ys, xerr=[np.maximum(0, est - lo), np.maximum(0, hi - est)], fmt="s", ms=5.0,
                  color=OKABE_ITO[0], ecolor=CHARCOAL, elinewidth=1.1, capsize=2.8, zorder=3)
    ax_f.set_ylim(-1.15, n_r - 0.3); ax_f.invert_yaxis()
    x_span = max(0.2, float(hi.max() - lo.min()))
    ax_f.set_xlim(min(float(lo.min()), null_x) - 0.14 * x_span, max(float(hi.max()), null_x) + 0.14 * x_span)
    ax_f.set_yticks([]); ax_f.set_xlabel(xlabel, fontsize=8.3)
    ax_f.spines[["top", "right", "left"]].set_visible(False); ax_f.grid(axis="x", color="#EAEAEA", lw=0.6)
    fig.suptitle(_ct(title, 52), fontsize=9.7, fontweight="bold", y=0.96)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.86, bottom=0.14)
    return _save_pair(fig, out_stem)
