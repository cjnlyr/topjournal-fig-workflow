"""Twelve extended publication-grade top-journal composite figure templates (V4.0).

Zero extra dependencies beyond Matplotlib, NumPy, and SciPy — works identically across
Windows, Linux, and macOS (pure #FFFFFF canvas, Okabe-Ito & muted pastel palette,
#232B33 charcoal strokes, Arial/Liberation Sans + CJK promotion, stixsans mathtext,
Unicode minus, >= 6pt floor, 300 DPI PNG + Type-42 vector PDF).

Together with the 6 flagship templates in `templates.topjournal_styles`, this provides
18 self-contained Python generators mapped directly from the 32 fine-grained archetypes
in `corpus_library/template_registry.json`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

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


def _fmt_minus(val: str) -> str:
    return val.replace("-", "\u2212")


def _safe_kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 3 or float(np.std(v)) < 1e-9:
        mu = float(np.mean(v)) if len(v) else float(np.mean(grid))
        bw = max(1e-3, (float(grid.max()) - float(grid.min())) * 0.04)
        y = np.exp(-0.5 * ((grid - mu) / bw) ** 2)
        return y / max(float(y.max()), 1e-9)
    try:
        y = gaussian_kde(v)(grid)
        return y / max(float(y.max()), 1e-9)
    except Exception:
        mu, sd = float(np.mean(v)), max(1e-3, float(np.std(v)))
        y = np.exp(-0.5 * ((grid - mu) / sd) ** 2)
        return y / max(float(y.max()), 1e-9)


def _km_curve(t: np.ndarray, e: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Kaplan-Meier estimator with Greenwood 95% CI & censored event coordinates."""
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    mask = np.isfinite(t) & (t >= 0)
    t, e = t[mask], (e[mask] > 0).astype(int)
    if len(t) == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([])
    uniq = np.sort(np.unique(t))
    ts, surv, lo, hi = [0.0], [1.0], [1.0], [1.0]
    cens_t = []
    s = 1.0
    gw = 0.0
    n_risk = len(t)
    for u in uniq:
        at_u = t == u
        d = int(e[at_u].sum())
        c = int((e[at_u] == 0).sum())
        if d > 0 and n_risk > 0:
            s *= (1.0 - d / float(n_risk))
            if n_risk > d:
                gw += d / float(n_risk * (n_risk - d))
            se = s * np.sqrt(max(0.0, gw))
            ts.append(float(u))
            surv.append(s)
            lo.append(max(0.0, s - 1.96 * se))
            hi.append(min(1.0, s + 1.96 * se))
        if c > 0:
            cens_t.append((float(u), s))
        n_risk -= (d + c)
    return np.array(ts), np.array(surv), np.array(lo), np.array(hi), np.array(cens_t, dtype=float)


# 7. Kaplan-Meier Survival Curve + Greenwood 95% CI + Aligned Number-at-Risk Table
def plot_kaplan_meier_survival(
    groups: Sequence[str],
    times_list: Sequence[Sequence[float]],
    events_list: Sequence[Sequence[int]],
    title: str,
    out_stem: Path,
    xlabel: str = "Follow-Up Time (months)",
    p_value: Optional[float] = None,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(groups, title, xlabel)
    groups, title, xlabel = _sanitize_scripts_for_active_font(groups, title, xlabel)
    n_g = len(groups)
    max_t = max((float(np.nanmax(t)) if len(t) else 1.0 for t in times_list), default=1.0)
    max_t = max(1.0, max_t)

    fig = plt.figure(figsize=(6.8, 4.9), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 0.38 * n_g + 0.35], hspace=0.38)
    ax = fig.add_subplot(gs[0])
    ax_tab = fig.add_subplot(gs[1])

    tick_ts = np.linspace(0.0, max_t, 6)
    for i, (g, t_raw, e_raw) in enumerate(zip(groups, times_list, events_list)):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ts, sv, lo, hi, ct = _km_curve(np.asarray(t_raw, float), np.asarray(e_raw, int))
        ax.step(ts, sv, where="post", color=col, lw=1.9, label=_short_label(str(g), 22))
        ax.fill_between(ts, lo, hi, step="post", color=col, alpha=0.14)
        if len(ct) > 0:
            ax.scatter(ct[:, 0], ct[:, 1], marker="+", s=34, color=col, lw=1.1, zorder=4)
        t_clean = np.asarray(t_raw, float)
        t_clean = t_clean[np.isfinite(t_clean)]
        y_pos = n_g - 1 - i
        ax_tab.text(-0.02 * max_t, y_pos, _short_label(str(g), 14), ha="right", va="center", fontsize=7.2, color=col, fontweight="bold")
        for tk in tick_ts:
            nr = int(np.sum(t_clean >= tk))
            ax_tab.text(tk, y_pos, str(nr), ha="center", va="center", fontsize=7.2, color=CHARCOAL)

    if p_value is not None and np.isfinite(p_value):
        p_txt = "Log-rank p < 0.001" if p_value < 0.001 else f"Log-rank p = {p_value:.3f}"
        ax.text(0.03, 0.12, p_txt, transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=CHARCOAL)

    ax.set_xlim(0, max_t * 1.03)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(tick_ts)
    ax.set_xticklabels([f"{tk:.0f}" for tk in tick_ts], fontsize=8.0)
    ax.set_ylabel("Survival Probability", fontsize=8.8)
    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_title(_wrap_label(title, 54, 2) if len(str(title)) > 50 else title, fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.7)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.22), frameon=False, fontsize=7.8)

    ax_tab.set_xlim(0, max_t * 1.03)
    ax_tab.set_ylim(-0.6, n_g - 0.35)
    ax_tab.axis("off")
    ax_tab.text(-0.02 * max_t, n_g - 0.15, "At risk", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=CHARCOAL)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.90, bottom=0.06)
    return _save_pair(fig, out_stem)


# 8. Hierarchically Clustered Z-Score Heatmap + Row/Col Dendrograms + Annotation Strip
def plot_clustered_heatmap_annotated(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    out_stem: Path,
    col_groups: Optional[Sequence[str]] = None,
    cmap: str = "RdBu_r",
    zscore_rows: bool = True,
    cbar_label: str = "Row Z-Score",
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(row_labels, col_labels, col_groups or [], title, cbar_label)
    row_labels, col_labels, title, cbar_label = _sanitize_scripts_for_active_font(row_labels, col_labels, title, cbar_label)
    mat = np.nan_to_num(np.asarray(matrix, float), nan=0.0, posinf=0.0, neginf=0.0)
    if zscore_rows and mat.shape[1] >= 2:
        mu = mat.mean(axis=1, keepdims=True)
        sd = np.where(mat.std(axis=1, keepdims=True) < 1e-9, 1.0, mat.std(axis=1, keepdims=True))
        mat = np.clip((mat - mu) / sd, -2.8, 2.8)

    r_ord = np.arange(mat.shape[0])
    c_ord = np.arange(mat.shape[1])
    Z_r = linkage(pdist(mat + 1e-9 * np.arange(mat.size).reshape(mat.shape)), method="average") if mat.shape[0] >= 3 else None
    Z_c = linkage(pdist(mat.T + 1e-9 * np.arange(mat.size).reshape(mat.T.shape)), method="average") if mat.shape[1] >= 3 else None

    fig = plt.figure(figsize=(7.2, 6.2), dpi=300)
    gs = fig.add_gridspec(3, 2, width_ratios=[0.95, 5.2], height_ratios=[0.85, 0.22 if col_groups else 0.03, 4.6], hspace=0.05, wspace=0.04)
    ax_dr = fig.add_subplot(gs[2, 0])
    ax_dc = fig.add_subplot(gs[0, 1])
    ax_grp = fig.add_subplot(gs[1, 1])
    ax_hm = fig.add_subplot(gs[2, 1])

    if Z_r is not None:
        dr = dendrogram(Z_r, orientation="left", ax=ax_dr, no_labels=True, color_threshold=0, above_threshold_color=CHARCOAL)
        r_ord = np.array(dr["leaves"], int)
        for ln in ax_dr.collections:
            ln.set_linewidth(0.85)
    ax_dr.axis("off")

    if Z_c is not None:
        dc = dendrogram(Z_c, ax=ax_dc, no_labels=True, color_threshold=0, above_threshold_color=CHARCOAL)
        c_ord = np.array(dc["leaves"], int)
        for ln in ax_dc.collections:
            ln.set_linewidth(0.85)
    ax_dc.set_title(_wrap_label(title, 48, 2) if len(str(title)) > 44 else title, fontsize=9.6, fontweight="bold", loc="left", pad=6)
    ax_dc.axis("off")

    mat_p = mat[np.ix_(r_ord, c_ord)]
    if col_groups is not None and len(col_groups) == mat.shape[1]:
        uniq_g = list(dict.fromkeys([str(g) for g in col_groups]))
        g_map = {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(uniq_g)}
        for ci, orig_c in enumerate(c_ord):
            ax_grp.add_patch(plt.Rectangle((ci - 0.5, 0), 1.0, 1.0, facecolor=g_map[str(col_groups[orig_c])], edgecolor="#FFFFFF", lw=0.8))
        ax_grp.set_xlim(-0.5, mat.shape[1] - 0.5)
        ax_grp.set_ylim(0, 1)
    ax_grp.axis("off")

    vmax = max(1.0, float(np.max(np.abs(mat_p))))
    im = ax_hm.imshow(mat_p, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax_hm.set_yticks(np.arange(mat.shape[0]))
    ax_hm.set_yticklabels([_short_label(str(row_labels[i]), 16) for i in r_ord], fontsize=6.9)
    ax_hm.yaxis.tick_right()
    ax_hm.set_xticks(np.arange(mat.shape[1]))
    ax_hm.set_xticklabels([_short_label(str(col_labels[j]), 12) for j in c_ord], rotation=38, ha="right", fontsize=7.0)
    ax_hm.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", lw=0.9)
    ax_hm.tick_params(which="minor", bottom=False, left=False, right=False)
    for sp in ax_hm.spines.values():
        sp.set_color(CHARCOAL); sp.set_linewidth(0.8)

    cbar = fig.colorbar(im, ax=ax_hm, orientation="horizontal", fraction=0.048, pad=0.20, aspect=30)
    cbar.set_label(cbar_label, fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.4)
    fig.subplots_adjust(left=0.04, right=0.84, top=0.91, bottom=0.14)
    return _save_pair(fig, out_stem)


# 9. Volcano Differential Expression Plot with Greedy Non-Overlapping Top-Hit Callouts
def plot_volcano_differential(
    features: Sequence[str],
    log2fc: Sequence[float],
    pvals: Sequence[float],
    title: str,
    out_stem: Path,
    fc_thresh: float = 1.0,
    p_thresh: float = 0.05,
    top_n_labels: int = 8,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(features, title)
    features, title = _sanitize_scripts_for_active_font(features, title)
    fc = np.nan_to_num(np.asarray(log2fc, float), nan=0.0)
    pv = np.clip(np.nan_to_num(np.asarray(pvals, float), nan=1.0), 1e-30, 1.0)
    nlp = -np.log10(pv)
    p_cut = -np.log10(max(p_thresh, 1e-30))

    up = (fc >= fc_thresh) & (nlp >= p_cut)
    dn = (fc <= -fc_thresh) & (nlp >= p_cut)
    ns = ~(up | dn)

    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=300)
    ax.scatter(fc[ns], nlp[ns], s=14, color="#BCC5CE", alpha=0.55, lw=0, label=f"NS ({int(ns.sum())})")
    ax.scatter(fc[dn], nlp[dn], s=22, facecolors="#FFFFFF", edgecolors=OKABE_ITO[0], lw=1.0, alpha=0.90, label=f"Down ({int(dn.sum())})")
    ax.scatter(fc[up], nlp[up], s=22, facecolors="#FFFFFF", edgecolors=OKABE_ITO[1], lw=1.0, alpha=0.90, label=f"Up ({int(up.sum())})")

    ax.axvline(fc_thresh, color="#7F8C9A", ls="--", lw=0.85)
    ax.axvline(-fc_thresh, color="#7F8C9A", ls="--", lw=0.85)
    ax.axhline(p_cut, color="#7F8C9A", ls="--", lw=0.85)

    x_lim = max(fc_thresh * 2.1, float(np.max(np.abs(fc))) * 1.18 if len(fc) else 2.5)
    y_lim = max(p_cut * 1.6, float(np.max(nlp)) * 1.18 if len(nlp) else 5.0)
    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(-0.08 * y_lim, y_lim)

    # Greedy non-overlapping placement for top significant features
    sig_idx = np.nonzero(up | dn)[0]
    if len(sig_idx) > 0:
        score = nlp[sig_idx] * np.abs(fc[sig_idx])
        top_idx = sig_idx[np.argsort(-score)[:top_n_labels]]
        placed: List[Tuple[float, float, float, float]] = []
        cand_offsets = [
            (0.05, 0.06), (-0.05, 0.06), (0.09, 0.12), (-0.09, 0.12),
            (0.11, -0.09), (-0.11, -0.09), (0.04, 0.16), (-0.04, 0.16),
            (0.16, 0.02), (-0.16, 0.02), (0.06, -0.15), (-0.06, -0.15),
            (0.19, 0.14), (-0.19, 0.14), (0.19, -0.15), (-0.19, -0.15),
            (0.08, 0.24), (-0.08, 0.24), (0.12, -0.23), (-0.12, -0.23),
        ]
        for idx_i in top_idx:
            nx = (fc[idx_i] + x_lim) / (2.0 * x_lim)
            ny = nlp[idx_i] / y_lim
            lbl = _short_label(str(features[idx_i]), 14)
            # Conservative rendered text footprint (pad slightly to avoid near-touching OBB collisions)
            tw, th = 0.022 * len(lbl) + 0.055, 0.082
            best = (0.05, 0.06)
            best_c = 1e9
            best_b = (nx, ny, nx + tw, ny + th)
            for ox, oy in cand_offsets:
                # Never shoot labels left off the y-axis spine into '−log10(Adjusted p-value)'!
                if nx < 0.22:
                    ox_adj = abs(ox)
                elif nx > 0.78:
                    ox_adj = -abs(ox)
                else:
                    ox_adj = abs(ox) if fc[idx_i] >= 0 else -abs(ox)
                cx0 = nx + ox_adj - (0.0 if ox_adj >= 0 else tw)
                cx1 = cx0 + tw
                cy0 = ny + oy - th / 2
                cy1 = cy0 + th
                cost = 0.0
                if cx0 < 0.05 or cx1 > 0.96 or cy0 < 0.05 or cy1 > 0.95:
                    cost += 220.0
                for b0, b1, b2, b3 in placed:
                    ix = min(cx1, b2) - max(cx0, b0)
                    iy = min(cy1, b3) - max(cy0, b1)
                    if ix > -0.015 and iy > -0.012:
                        cost += 140.0 + max(0.0, ix + 0.015) * max(0.0, iy + 0.012) * 3000.0
                cost += 0.5 * (abs(ox) + abs(oy))
                if cost < best_c:
                    best_c = cost; best = (ox_adj, oy); best_b = (cx0, cy0, cx1, cy1)
            placed.append(best_b)
            tx = fc[idx_i] + best[0] * 2.0 * x_lim
            ty = nlp[idx_i] + best[1] * y_lim
            ha = "left" if best[0] >= 0 else "right"
            ax.annotate(
                lbl, (fc[idx_i], nlp[idx_i]), xytext=(tx, ty), ha=ha, va="center",
                fontsize=7.2, color=CHARCOAL,
                arrowprops=dict(arrowstyle="-", color="#9AA4AF", lw=0.65, shrinkA=1, shrinkB=3),
            )

    ax.set_xlabel(r"$\log_2$ Fold Change", fontsize=8.8)
    ax.set_ylabel(r"$-\log_{10}$ (Adjusted p-value)", fontsize=8.8)
    ax.set_title(_wrap_label(title, 50, 2) if len(str(title)) > 46 else title, fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.0)
    fig.tight_layout()
    return _save_pair(fig, out_stem)


# 10. 2D UMAP / t-SNE Embedding + Soft KDE Contours + Composition Bar Strip
def plot_umap_embedding_density(
    xy: np.ndarray,
    labels: Sequence[str],
    title: str,
    out_stem: Path,
    xlabel: str = "UMAP-1",
    ylabel: str = "UMAP-2",
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(labels, title, xlabel, ylabel)
    labels, title, xlabel, ylabel = _sanitize_scripts_for_active_font(labels, title, xlabel, ylabel)
    coords = np.nan_to_num(np.asarray(xy, float), nan=0.0)
    lbl_arr = np.asarray([str(x) for x in labels])
    uniq = list(dict.fromkeys(lbl_arr.tolist()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.85, 0.95]})
    counts = []
    for i, nm in enumerate(uniq):
        m = lbl_arr == nm
        pts = coords[m]
        col = OKABE_ITO[i % len(OKABE_ITO)]
        counts.append(int(m.sum()))
        ax1.scatter(pts[:, 0], pts[:, 1], s=14, color=col, alpha=0.68, lw=0, zorder=2)
        if len(pts) >= 12 and float(np.std(pts[:, 0])) > 1e-4 and float(np.std(pts[:, 1])) > 1e-4:
            try:
                gx = np.linspace(pts[:, 0].min() - 0.8, pts[:, 0].max() + 0.8, 36)
                gy = np.linspace(pts[:, 1].min() - 0.8, pts[:, 1].max() + 0.8, 36)
                XX, YY = np.meshgrid(gx, gy)
                zz = gaussian_kde(pts.T)(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                lvl = float(np.quantile(zz[zz > 0], 0.72))
                ax1.contour(XX, YY, zz, levels=[lvl], colors=[col], linewidths=1.0, alpha=0.85, zorder=3)
            except Exception:
                pass
        if len(pts) > 0:
            cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
            ax1.text(
                cx, cy, _short_label(nm, 12), ha="center", va="center", fontsize=7.4, fontweight="bold",
                color=CHARCOAL, zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            )

    ax1.set_xlabel(xlabel, fontsize=8.6)
    ax1.set_ylabel(ylabel, fontsize=8.6)
    ax1.set_title(_wrap_label(f"(a) {title}", 36, 2) if len(str(title)) > 34 else f"(a) {title}", fontsize=9.2, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(color="#EFEFEF", lw=0.6)

    pct = np.array(counts, float) / max(1.0, float(sum(counts))) * 100.0
    ord_i = np.argsort(pct)
    y = np.arange(len(uniq))
    ax2.barh(y, pct[ord_i], color=[OKABE_ITO[i % len(OKABE_ITO)] for i in ord_i], edgecolor=CHARCOAL, lw=0.75, height=0.60, alpha=0.82)
    for yi, idx_i in enumerate(ord_i):
        ax2.text(pct[idx_i] + max(1.0, float(pct.max()) * 0.04), yi, f"{pct[idx_i]:.1f}%", va="center", fontsize=7.2, color=CHARCOAL)
    ax2.set_yticks(y)
    ax2.set_yticklabels([_short_label(uniq[i], 14) for i in ord_i], fontsize=7.6)
    ax2.set_xlim(0, max(10.0, float(pct.max()) * 1.32))
    ax2.set_xlabel("Share (%)", fontsize=8.4)
    ax2.set_title("(b) Cluster Composition", fontsize=9.2, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#EAEAEA", lw=0.65)
    fig.tight_layout(w_pad=1.8)
    return _save_pair(fig, out_stem)


# 11. Economics / Policy DID Event-Study Dynamic Coefficient Plot
def plot_event_study_did(
    rel_times: Sequence[int],
    coefs: Sequence[float],
    ci_lo: Sequence[float],
    ci_hi: Sequence[float],
    title: str,
    out_stem: Path,
    xlabel: str = "Years Relative to Policy Shock",
    ylabel: str = "Dynamic ATT Estimate (95% CI)",
    pretrend_p: Optional[float] = None,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(title, xlabel, ylabel)
    title, xlabel, ylabel = _sanitize_scripts_for_active_font(title, xlabel, ylabel)
    rt = np.asarray(rel_times, float)
    cf = np.nan_to_num(np.asarray(coefs, float), nan=0.0)
    lo = np.nan_to_num(np.asarray(ci_lo, float), nan=cf)
    hi = np.nan_to_num(np.asarray(ci_hi, float), nan=cf)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    ax.axvspan(float(rt.min()) - 0.5, -0.5, color="#F3F5F8", alpha=0.95, zorder=0, label="Pre-treatment")
    ax.axhline(0.0, color="#7F8C9A", ls="--", lw=0.95, zorder=1)
    ax.axvline(-0.5, color=OKABE_ITO[1], ls=":", lw=1.2, zorder=1, label="Policy onset")

    pre = rt < 0
    post = rt >= 0
    if pre.any():
        ax.errorbar(rt[pre], cf[pre], yerr=[cf[pre] - lo[pre], hi[pre] - cf[pre]],
                    fmt="o", ms=5.5, mfc="#FFFFFF", mec="#5B6775", ecolor="#5B6775", elinewidth=1.25, capsize=3.0, mew=1.4, zorder=4, label="Pre-trend coef.")
    if post.any():
        ax.errorbar(rt[post], cf[post], yerr=[cf[post] - lo[post], hi[post] - cf[post]],
                    fmt="s", ms=5.5, mfc="#FFFFFF", mec=OKABE_ITO[0], ecolor=OKABE_ITO[0], elinewidth=1.35, capsize=3.0, mew=1.5, zorder=4, label="Post-treatment ATT")
    ax.plot(rt, cf, color=CHARCOAL, lw=0.9, alpha=0.45, zorder=2)

    if pretrend_p is not None and np.isfinite(pretrend_p):
        ax.text(0.03, 0.90, f"Pre-trend F-test p = {pretrend_p:.3f}", transform=ax.transAxes,
                fontsize=7.8, color=CHARCOAL, bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#C8D0D8", lw=0.8))

    ax.set_xticks(rt)
    ax.set_xticklabels([_fmt_minus(f"{int(round(t))}") for t in rt], fontsize=8.0)
    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_wrap_label(title, 52, 2) if len(str(title)) > 48 else title, fontsize=9.5, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=7.6)
    fig.tight_layout()
    return _save_pair(fig, out_stem)


# 12. Three-Panel Clinical / ML ROC + Precision-Recall + Calibration Reliability Curve
def plot_roc_pr_calibration(
    models_dict: Dict[str, Tuple[Sequence[int], Sequence[float]]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

    apply_topjournal_rc()
    _ensure_glyph_font(list(models_dict.keys()), title)
    title = _sanitize_scripts_for_active_font(title)[0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.9, 3.65), dpi=300)
    prev = 0.5
    for i, (name, (yt_raw, yp_raw)) in enumerate(models_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        yt = np.asarray(yt_raw, int)
        yp = np.clip(np.nan_to_num(np.asarray(yp_raw, float), nan=0.5), 0.0, 1.0)
        prev = float(yt.mean()) if len(yt) else 0.5
        if len(np.unique(yt)) >= 2:
            fpr, tpr, _ = roc_curve(yt, yp)
            auc = roc_auc_score(yt, yp)
            prec, rec, _ = precision_recall_curve(yt, yp)
            ap = average_precision_score(yt, yp)
        else:
            fpr, tpr, auc = np.array([0, 1]), np.array([0, 1]), 0.5
            prec, rec, ap = np.array([prev, prev]), np.array([0, 1]), prev
        brier = brier_score_loss(yt, yp) if len(yt) else 0.25

        ax1.plot(fpr, tpr, color=col, lw=1.7, label=f"{_short_label(name, 13)} ({auc:.3f})")
        ax2.plot(rec, prec, color=col, lw=1.7, label=f"{_short_label(name, 13)} ({ap:.3f})")

        # Reliability curve (6 quantile/equal bins)
        bins = np.linspace(0, 1, 7)
        bx, by = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            bm = (yp >= b0) & (yp < b1 if b1 < 1.0 else yp <= b1)
            if bm.sum() >= 3:
                bx.append(float(yp[bm].mean()))
                by.append(float(yt[bm].mean()))
        ax3.plot(bx, by, "o-", color=col, ms=4.2, mfc="#FFFFFF", mew=1.2, lw=1.5, label=f"{_short_label(name, 11)} (B={brier:.3f})")

    ax1.plot([0, 1], [0, 1], color="#9AA4AF", ls="--", lw=0.85)
    ax2.axhline(prev, color="#9AA4AF", ls="--", lw=0.85)
    ax3.plot([0, 1], [0, 1], color="#9AA4AF", ls="--", lw=0.85)

    for a, xl, yl, ttl in [
        (ax1, "False Positive Rate", "True Positive Rate", "(a) ROC Curve (AUC)"),
        (ax2, "Recall", "Precision", "(b) Precision–Recall (AP)"),
        (ax3, "Mean Predicted Prob.", "Observed Fraction", "(c) Calibration (Brier)"),
    ]:
        a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.04)
        a.set_xlabel(xl, fontsize=8.0); a.set_ylabel(yl, fontsize=8.0)
        a.set_title(ttl, fontsize=8.6, fontweight="bold", loc="left")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#EEEEEE", lw=0.6)
        a.legend(loc="lower right" if a is ax1 else ("lower left" if a is ax2 else "upper left"), frameon=False, fontsize=6.6)

    fig.suptitle(title, fontsize=9.8, fontweight="bold", color=CHARCOAL, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.3)
    return _save_pair(fig, out_stem)


# 13. Pure-Matplotlib Bezier Alluvial / Sankey Multi-Stage Flow Diagram
def plot_sankey_alluvial_flow(
    stage_nodes: Sequence[Sequence[str]],
    flows: Sequence[Tuple[int, int, int, float]],
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """`flows` rows: (stage_idx_from, node_idx_from, node_idx_to, value) linking stage_idx -> stage_idx + 1."""
    apply_topjournal_rc()
    flat_lbls = [lbl for st in stage_nodes for lbl in st]
    _ensure_glyph_font(flat_lbls, title)
    title = _sanitize_scripts_for_active_font(title)[0]

    n_st = len(stage_nodes)
    # Compute node totals from incoming/outgoing flows
    totals = [[0.0 for _ in st] for st in stage_nodes]
    for s0, i0, i1, v in flows:
        val = max(0.0, float(v))
        if s0 == 0:
            totals[s0][i0] += val
        totals[s0 + 1][i1] += val
    # Reconcile stage 0..n_st-2 outgoing if larger than incoming
    out_sum = [[0.0 for _ in st] for st in stage_nodes]
    for s0, i0, i1, v in flows:
        out_sum[s0][i0] += max(0.0, float(v))
    for s in range(n_st):
        for k in range(len(stage_nodes[s])):
            totals[s][k] = max(totals[s][k], out_sum[s][k], 1e-6)

    max_col = max(sum(col) for col in totals)
    gap_frac = 0.08 * max_col
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=300)
    node_w = 0.28
    xs = np.linspace(0.7, 6.9 - node_w, n_st)

    # Vertical positions per node (centered per stage)
    pos: List[List[Tuple[float, float]]] = []
    for s in range(n_st):
        col_h = sum(totals[s]) + gap_frac * max(0, len(stage_nodes[s]) - 1)
        y_cur = col_h + (max_col * 1.28 - col_h) * 0.5
        st_pos = []
        for k, tot in enumerate(totals[s]):
            st_pos.append((y_cur - tot, y_cur))
            y_cur -= (tot + gap_frac)
        pos.append(st_pos)

    out_cur = [[pos[s][k][1] for k in range(len(stage_nodes[s]))] for s in range(n_st)]
    in_cur = [[pos[s][k][1] for k in range(len(stage_nodes[s]))] for s in range(n_st)]

    for s0, i0, i1, v in flows:
        val = max(0.0, float(v))
        if val <= 0:
            continue
        x0 = xs[s0] + node_w
        x1 = xs[s0 + 1]
        y0_top = out_cur[s0][i0]; y0_bot = y0_top - val; out_cur[s0][i0] = y0_bot
        y1_top = in_cur[s0 + 1][i1]; y1_bot = y1_top - val; in_cur[s0 + 1][i1] = y1_bot
        xm = (x0 + x1) * 0.5
        verts = [
            (x0, y0_top), (xm, y0_top), (xm, y1_top), (x1, y1_top),
            (x1, y1_bot), (xm, y1_bot), (xm, y0_bot), (x0, y0_bot), (x0, y0_top),
        ]
        codes = [
            MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
        ]
        col = OKABE_ITO[i0 % len(OKABE_ITO)]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=col, edgecolor="none", alpha=0.34, zorder=1))

    for s in range(n_st):
        col_tot = max(sum(totals[s]), 1e-6)
        for k, nm in enumerate(stage_nodes[s]):
            yb, yt = pos[s][k]
            fill = _PASTEL_LIST[(s * 2 + k) % len(_PASTEL_LIST)]
            ax.add_patch(FancyBboxPatch(
                (xs[s], yb), node_w, max(yt - yb, 1e-4),
                boxstyle="round,pad=0.0,rounding_size=0.03",
                facecolor=fill, edgecolor=CHARCOAL, lw=0.95, zorder=3,
            ))
            lbl = f"{_short_label(str(nm), 14)}\n{totals[s][k]:.0f} ({totals[s][k]/col_tot*100:.0f}%)"
            ha = "right" if s == 0 else ("left" if s == n_st - 1 else "left")
            tx = xs[s] - 0.09 if s == 0 else xs[s] + node_w + 0.09
            ax.text(tx, (yb + yt) * 0.5, lbl, ha=ha, va="center", fontsize=7.0, linespacing=1.35, color=CHARCOAL, zorder=5)

    ax.set_xlim(-0.55, 8.15)
    ax.set_ylim(-0.04 * max_col, max_col * 1.38)
    ax.axis("off")
    ax.text(-0.45, max_col * 1.33, title, fontsize=9.8, fontweight="bold", color=CHARCOAL, va="center")
    fig.tight_layout()
    return _save_pair(fig, out_stem)


# 14. Pure-Matplotlib Equilateral Ternary Simplex Phase / Composition Diagram
def plot_ternary_phase_simplex(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    c_vals: Sequence[float],
    z_vals: Sequence[float],
    labels_abc: Tuple[str, str, str],
    title: str,
    out_stem: Path,
    z_label: str = "Performance Metric",
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(labels_abc), title, z_label)
    title, z_label = _sanitize_scripts_for_active_font(title, z_label)
    a = np.maximum(0.0, np.nan_to_num(np.asarray(a_vals, float), nan=0.0))
    b = np.maximum(0.0, np.nan_to_num(np.asarray(b_vals, float), nan=0.0))
    c = np.maximum(0.0, np.nan_to_num(np.asarray(c_vals, float), nan=0.0))
    s = np.where((a + b + c) < 1e-9, 1.0, a + b + c)
    a, b, c = a / s, b / s, c / s
    z = np.nan_to_num(np.asarray(z_vals, float), nan=0.0)

    h = np.sqrt(3.0) / 2.0
    xs = b + 0.5 * c
    ys = h * c

    fig, ax = plt.subplots(figsize=(6.2, 5.5), dpi=300)
    ax.set_aspect("equal")
    ax.add_patch(Polygon([[0, 0], [1, 0], [0.5, h]], closed=True, facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=1.25, zorder=1))

    for g in [0.2, 0.4, 0.6, 0.8]:
        ax.plot([g * 0.5, 1.0 - g * 0.5], [h * g, h * g], color="#E3E8EE", lw=0.7, zorder=0)
        ax.plot([g, g * 0.5], [0, h * g], color="#E3E8EE", lw=0.7, zorder=0)
        ax.plot([g, 0.5 + g * 0.5], [0, h * (1.0 - g)], color="#E3E8EE", lw=0.7, zorder=0)
        ax.text(g * 0.5 - 0.03, h * g, f"{int(g*100)}", ha="right", va="center", fontsize=6.8, color="#6B7785")
        ax.text(g, -0.035, f"{int(g*100)}", ha="center", va="top", fontsize=6.8, color="#6B7785")
        ax.text(0.5 + g * 0.5 + 0.03, h * (1.0 - g), f"{int(g*100)}", ha="left", va="center", fontsize=6.8, color="#6B7785")

    sc = ax.scatter(xs, ys, c=z, s=46, cmap="viridis", edgecolor=CHARCOAL, lw=0.65, alpha=0.92, zorder=4)
    ax.text(0.5, h + 0.055, str(labels_abc[2]), ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CHARCOAL)
    ax.text(-0.04, -0.06, str(labels_abc[0]), ha="right", va="top", fontsize=9.0, fontweight="bold", color=CHARCOAL)
    ax.text(1.04, -0.06, str(labels_abc[1]), ha="left", va="top", fontsize=9.0, fontweight="bold", color=CHARCOAL)
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.14, h + 0.14)
    ax.axis("off")
    ax.set_title(title, fontsize=9.6, fontweight="bold", loc="center", pad=10)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.048, pad=0.04, aspect=26)
    cbar.set_label(z_label, fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    return _save_pair(fig, out_stem)


# 15. Stacked KDE Ridgeline / Joyplot Distribution Evolution
def plot_ridgeline_joyplot(
    groups: Sequence[str],
    samples_list: Sequence[Sequence[float]],
    xlabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(groups, xlabel, title)
    groups, xlabel, title = _sanitize_scripts_for_active_font(groups, xlabel, title)
    clean_s = [np.asarray(s, float)[np.isfinite(np.asarray(s, float))] for s in samples_list]
    all_v = np.concatenate([s for s in clean_s if len(s) > 0]) if any(len(s) for s in clean_s) else np.array([0.0, 1.0])
    lo, hi = float(all_v.min()), float(all_v.max())
    pad = max(1e-3, (hi - lo) * 0.12)
    grid = np.linspace(lo - pad, hi + pad, 200)

    n = len(groups)
    fig, ax = plt.subplots(figsize=(6.8, max(3.9, 0.62 * n + 1.45)), dpi=300)
    gap = 0.68
    for i, (g, vals) in enumerate(zip(groups, clean_s)):
        y0 = (n - 1 - i) * gap
        dens = _safe_kde(vals, grid) * 0.92
        col = OKABE_ITO[i % len(OKABE_ITO)]
        fill = _PASTEL_LIST[i % len(_PASTEL_LIST)]
        ax.fill_between(grid, y0, y0 + dens, color=fill, alpha=0.88, zorder=i + 1)
        ax.plot(grid, y0 + dens, color=CHARCOAL, lw=1.05, zorder=i + 2)
        ax.axhline(y0, color=CHARCOAL, lw=0.65, alpha=0.45, zorder=i + 1)
        if len(vals) > 0:
            med = float(np.median(vals))
            idx_m = int(np.argmin(np.abs(grid - med)))
            ax.plot([med, med], [y0, y0 + dens[idx_m]], color=col, lw=1.8, zorder=i + 3)
            ax.text(grid.max() + (hi - lo) * 0.02, y0 + 0.10, f"med {med:.1f}", fontsize=7.0, color=CHARCOAL, va="bottom")
        ax.text(grid.min() - (hi - lo) * 0.03, y0 + 0.08, _short_label(str(g), 14), ha="right", va="bottom", fontsize=7.9, fontweight="bold", color=CHARCOAL)

    ax.set_xlim(grid.min() - (hi - lo) * 0.04, grid.max() + (hi - lo) * 0.18)
    ax.set_ylim(-0.15, (n - 1) * gap + 1.15)
    ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_title(_wrap_label(title, 52, 2) if len(str(title)) > 48 else title, fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#EAEAEA", lw=0.65)
    fig.subplots_adjust(left=0.20, right=0.95, top=0.89, bottom=0.14)
    return _save_pair(fig, out_stem)


# 16. Multi-Series Time Trajectory + 95% CI Ribbon + Event Window + Inset Zoom
def plot_timeseries_ci_ribbon(
    x: Sequence[float],
    series_dict: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
    event_window: Optional[Tuple[float, float, str]] = None,
    zoom_xlim: Optional[Tuple[float, float]] = None,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(list(series_dict.keys()), xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)
    xa = np.asarray(x, float)

    fig, ax = plt.subplots(figsize=(7.2, 4.35), dpi=300)
    if event_window is not None:
        ew0, ew1, ew_lbl = event_window
        ax.axvspan(ew0, ew1, color="#F3F5F8", alpha=0.95, zorder=0)
        ax.text((ew0 + ew1) * 0.5, 0.96, str(ew_lbl), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.0, color="#5B6775")

    lstyles = ["-", "--", "-.", ":"]
    for i, (nm, (y_m, y_ci)) in enumerate(series_dict.items()):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        ym = np.nan_to_num(np.asarray(y_m, float), nan=0.0)
        yc = np.maximum(0.0, np.nan_to_num(np.asarray(y_ci, float), nan=0.0))
        ax.plot(xa, ym, color=col, lw=1.9, ls=lstyles[i % 4], label=_short_label(str(nm), 18))
        ax.fill_between(xa, ym - yc, ym + yc, color=col, alpha=0.14)

    if zoom_xlim is not None:
        zm = (xa >= zoom_xlim[0]) & (xa <= zoom_xlim[1])
        if zm.sum() >= 2:
            axin = ax.inset_axes([0.58, 0.14, 0.36, 0.36])
            for i, (nm, (y_m, y_ci)) in enumerate(series_dict.items()):
                col = OKABE_ITO[i % len(OKABE_ITO)]
                ym = np.nan_to_num(np.asarray(y_m, float), nan=0.0)
                yc = np.maximum(0.0, np.nan_to_num(np.asarray(y_ci, float), nan=0.0))
                axin.plot(xa[zm], ym[zm], color=col, lw=1.4, ls=lstyles[i % 4])
                axin.fill_between(xa[zm], ym[zm] - yc[zm], ym[zm] + yc[zm], color=col, alpha=0.14)
            axin.tick_params(labelsize=6.4)
            axin.spines[["top", "right"]].set_visible(False)
            for sp in ("left", "bottom"):
                axin.spines[sp].set_color(CHARCOAL); axin.spines[sp].set_linewidth(0.7)
            ax.indicate_inset_zoom(axin, edgecolor="#8A94A0", lw=0.75)

    ax.set_xlabel(xlabel, fontsize=8.6)
    ax.set_ylabel(ylabel, fontsize=8.6)
    ax.set_title(_wrap_label(title, 52, 2) if len(str(title)) > 48 else title, fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(series_dict)), frameon=False, fontsize=7.8)
    if zoom_xlim is not None:
        fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.22)
    else:
        fig.tight_layout()
    return _save_pair(fig, out_stem)


# 17. Paired Horizontal Dumbbell + Signed Delta Lollipop Strip
def plot_dumbbell_slope_paired(
    categories: Sequence[str],
    vals_before: Sequence[float],
    vals_after: Sequence[float],
    lbl_before: str,
    lbl_after: str,
    xlabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    _ensure_glyph_font(categories, lbl_before, lbl_after, xlabel, title)
    categories, xlabel, title = _sanitize_scripts_for_active_font(categories, xlabel, title)
    vb = np.nan_to_num(np.asarray(vals_before, float), nan=0.0)
    va = np.nan_to_num(np.asarray(vals_after, float), nan=0.0)
    delta = va - vb
    ord_i = np.argsort(delta)
    y = np.arange(len(categories))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, max(3.9, 0.44 * len(categories) + 1.45)), dpi=300, sharey=True, gridspec_kw={"width_ratios": [1.5, 0.95]})
    for yi, idx_i in enumerate(ord_i):
        ax1.plot([vb[idx_i], va[idx_i]], [yi, yi], color="#A8B3BF", lw=1.7, zorder=1)
    ax1.scatter(vb[ord_i], y, s=50, facecolors="#FFFFFF", edgecolors=OKABE_ITO[0], lw=1.6, zorder=4, label=lbl_before)
    ax1.scatter(va[ord_i], y, s=50, marker="s", facecolors="#FFFFFF", edgecolors=OKABE_ITO[1], lw=1.6, zorder=4, label=lbl_after)
    ax1.set_yticks(y)
    ax1.set_yticklabels([_short_label(str(categories[i]), 18) for i in ord_i], fontsize=8.0)
    ax1.set_xlabel(xlabel, fontsize=8.4)
    ax1.set_title(f"(a) {title}", fontsize=9.2, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", color="#EAEAEA", lw=0.65)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=False, fontsize=7.8)

    d_abs = max(1e-3, float(np.max(np.abs(delta))))
    ax2.axvline(0.0, color="#7F8C9A", ls="--", lw=0.9)
    for yi, idx_i in enumerate(ord_i):
        d_val = delta[idx_i]
        col = OKABE_ITO[2] if d_val >= 0 else OKABE_ITO[1]
        ax2.hlines(yi, 0.0, d_val, color=col, lw=1.9)
        ax2.plot(d_val, yi, "o", ms=5.2, mfc="#FFFFFF", mec=col, mew=1.4)
        off = d_abs * 0.07 * (1.0 if d_val >= 0 else -1.0)
        ha = "left" if d_val >= 0 else "right"
        ax2.text(d_val + off, yi, _fmt_minus(f"{d_val:+.1f}"), va="center", ha=ha, fontsize=7.2, color=CHARCOAL)
    ax2.set_xlim(min(-d_abs * 1.38, -0.1 * d_abs), max(d_abs * 1.38, 0.1 * d_abs))
    ax2.set_xlabel(r"Paired Change ($\Delta$)", fontsize=8.4)
    ax2.set_title("(b) Net Delta", fontsize=9.2, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#EAEAEA", lw=0.65)
    fig.tight_layout(w_pad=1.6)
    return _save_pair(fig, out_stem)


# 18. Spectroscopy / XPS / XRD / Raman Peak Deconvolution + Residual Strip (Origin Niche!)
def plot_spectra_peak_deconv(
    x: Sequence[float],
    y_obs: Sequence[float],
    peaks: Sequence[Tuple[str, float, float, float]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_stem: Path,
) -> Tuple[Path, Path]:
    """`peaks` rows: (label, center_x, amplitude, sigma_width) rendered as Gaussian components."""
    apply_topjournal_rc()
    _ensure_glyph_font([p[0] for p in peaks], xlabel, ylabel, title)
    xlabel, ylabel, title = _sanitize_scripts_for_active_font(xlabel, ylabel, title)
    xa = np.asarray(x, float)
    yo = np.nan_to_num(np.asarray(y_obs, float), nan=0.0)

    y_fit = np.zeros_like(xa)
    comps = []
    for nm, mu, amp, sig in peaks:
        sw = max(1e-4, float(sig))
        c = float(amp) * np.exp(-0.5 * ((xa - float(mu)) / sw) ** 2)
        comps.append((str(nm), float(mu), float(amp), c))
        y_fit += c
    resid = yo - y_fit

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.9), dpi=300, sharex=True, gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.10})
    y_span = max(1e-3, float(yo.max() - yo.min()))
    for i, (nm, mu, amp, c) in enumerate(comps):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        fill = _PASTEL_LIST[i % len(_PASTEL_LIST)]
        ax1.fill_between(xa, 0.0, c, color=fill, alpha=0.55, zorder=1)
        ax1.plot(xa, c, color=col, lw=1.15, ls="--", zorder=2, label=f"{_short_label(nm, 12)} ({mu:.1f})")
        y_env = max(amp, float(np.interp(mu, xa, y_fit)))
        lbl_y = y_env + y_span * (0.075 + (0.045 if i % 2 == 1 else 0.0))
        ax1.annotate(
            _short_label(nm, 10),
            (mu, y_env),
            xytext=(mu, lbl_y),
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=CHARCOAL,
            arrowprops=dict(arrowstyle="-", color="#9AA4AF", lw=0.6, shrinkA=1, shrinkB=2),
        )

    ax1.scatter(xa[:: max(1, len(xa) // 85)], yo[:: max(1, len(xa) // 85)], s=12, facecolors="#FFFFFF", edgecolors="#7A8694", lw=0.75, zorder=3, label="Observed")
    ax1.plot(xa, y_fit, color=CHARCOAL, lw=1.7, zorder=4, label="Total fit")
    ax1.set_ylim(-0.04 * y_span, float(max(yo.max(), y_fit.max())) * 1.28)
    ax1.set_ylabel(ylabel, fontsize=8.6)
    ax1.set_title(_wrap_label(title, 52, 2) if len(str(title)) > 48 else title, fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", color="#EAEAEA", lw=0.65)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.0, ncol=2)

    r_abs = max(1e-3, float(np.max(np.abs(resid))) * 1.4)
    ax2.axhline(0.0, color="#7F8C9A", ls="--", lw=0.8)
    ax2.plot(xa, resid, color=OKABE_ITO[0], lw=1.1)
    ax2.fill_between(xa, 0.0, resid, color=PASTELS["sky"], alpha=0.55)
    ax2.set_ylim(-r_abs, r_abs)
    ax2.set_ylabel("Resid.", fontsize=8.0)
    ax2.set_xlabel(xlabel, fontsize=8.6)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#EAEAEA", lw=0.65)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.91, bottom=0.12, hspace=0.10)
    return _save_pair(fig, out_stem)
