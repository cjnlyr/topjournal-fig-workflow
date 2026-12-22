"""Six high-impact & novel top-journal composite figure styles (300 DPI PNG + vector PDF).

Every style enforces the 5 empirical laws distilled from our CC-BY top-journal corpus:
  1. Pure flat white canvas (#FFFFFF), generous whitespace (62-76%).
  2. Restrained saturation (Okabe-Ito accents + muted semantic pastel fills + #232B33 charcoal).
  3. Clean Arial/Helvetica typography (>= 7pt body, >= 6pt floor, true Unicode minus, pdf.fonttype=42).
  4. Multi-panel quantitative synthesis (raw points + uncertainty + effect size / attribution).
  5. Exact 1:1 equal-aspect micro-rounded geometry on architecture/workflow schematics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
from scipy.stats import gaussian_kde

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]
PASTELS = {
    "sky": "#C6E0F5",
    "lavender": "#DDD4F0",
    "mint": "#C8EAD3",
    "amber": "#FBD9A5",
    "coral": "#F9CFCB",
    "slate": "#E1E6EC",
}
CHARCOAL = "#232B33"


def apply_topjournal_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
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


def _save_pair(fig: plt.Figure, out_stem: Path, dpi: int = 300) -> Tuple[Path, Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.55, 1.0]}, dpi=300)
    rng = np.random.default_rng(7)
    xs = np.arange(len(groups))

    for i, (lbl, vals) in enumerate(zip(groups, samples)):
        v = np.asarray(vals, dtype=float)
        col = OKABE_ITO[i % len(OKABE_ITO)]
        # Half-violin density to the left
        kde = gaussian_kde(v)
        ys = np.linspace(v.min() - v.std() * 0.4, v.max() + v.std() * 0.4, 120)
        dens = kde(ys)
        dens = dens / dens.max() * 0.30
        ax1.fill_betweenx(ys, i - dens - 0.04, i - 0.04, color=col, alpha=0.26, edgecolor=col, lw=0.9)
        # Raw jittered points to the right
        jit = rng.uniform(0.05, 0.22, size=len(v))
        ax1.scatter(i + jit, v, s=16, color=col, alpha=0.35, edgecolors="none", zorder=2)
        # Open white-filled mean ± SD marker
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        ax1.errorbar(i, mu, yerr=sd, fmt="o", ms=6.0, mfc="#FFFFFF", mec=col, ecolor=CHARCOAL, elinewidth=1.25, capsize=3.0, mew=1.5, zorder=4)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(groups, fontsize=8.5)
    ax1.set_ylabel(ylabel, fontsize=9)
    ax1.set_title(f"(a) {title}", fontsize=9.5, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", color="#EAEAEA", lw=0.7)

    # Panel (b): Bootstrap paired difference distribution
    i0, i1 = paired_compare[0], paired_compare[1] if paired_compare[1] >= 0 else len(samples) - 1
    a, b = np.asarray(samples[i0], dtype=float), np.asarray(samples[i1], dtype=float)
    n = min(len(a), len(b))
    diff = b[:n] - a[:n]
    boots = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(1000)])
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    mu_d = float(diff.mean())

    ax2.axvline(0.0, color="#7F7F7F", ls="--", lw=1.0)
    kde_b = gaussian_kde(boots)
    bx = np.linspace(boots.min() - boots.std() * 0.5, boots.max() + boots.std() * 0.5, 140)
    by = kde_b(bx)
    ax2.fill_between(bx, 0, by, color=PASTELS["sky"], edgecolor=OKABE_ITO[0], lw=1.2, alpha=0.85)
    ax2.errorbar(mu_d, by.max() * 0.14, xerr=[[mu_d - ci_lo], [ci_hi - mu_d]], fmt="o", ms=6.2,
                 mfc="#FFFFFF", mec=OKABE_ITO[1], ecolor=CHARCOAL, elinewidth=1.5, capsize=3.5, mew=1.5, zorder=5)
    ax2.text(mu_d, by.max() * 1.04, f"Δ = {mu_d:+.2f}  (95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}])",
             ha="center", va="bottom", fontsize=7.6, color=CHARCOAL)
    ax2.set_ylim(0, by.max() * 1.24)
    ax2.set_xlabel(f"Paired Effect Δ ({groups[i1]} − {groups[i0]})", fontsize=8.5)
    ax2.set_ylabel("Bootstrap Density", fontsize=8.5)
    ax2.set_title("(b) Effect-Size Distribution", fontsize=9.5, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=2.0)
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"width_ratios": [1.5, 1.0]}, dpi=300)
    c_arr, s_arr, sz_arr = np.asarray(costs, float), np.asarray(scores, float), np.asarray(sizes, float)
    uniq_fam = list(dict.fromkeys(families))
    fam_col = {f: OKABE_ITO[i % len(OKABE_ITO)] for i, f in enumerate(uniq_fam)}

    # Compute Pareto frontier (minimize cost, maximize score)
    order = np.argsort(c_arr)
    pareto_idx = []
    best_s = -1e9
    for idx in order:
        if s_arr[idx] > best_s:
            pareto_idx.append(int(idx))
            best_s = s_arr[idx]
    ax1.step(c_arr[pareto_idx], s_arr[pareto_idx], where="post", color="#7F7F7F", ls="--", lw=1.2, zorder=1, label="Pareto Frontier")

    for fam in uniq_fam:
        mask = [f == fam for f in families]
        ax1.scatter(
            c_arr[mask], s_arr[mask], s=np.clip(sz_arr[mask] * 14, 38, 220),
            facecolors="#FFFFFF", edgecolors=fam_col[fam], lw=1.7, zorder=3, label=fam,
        )
    # Use log x-scale cleanly when cost spans > 8x (prevents label crowding on low-latency points)
    if c_arr.max() / max(c_arr.min(), 1e-6) > 8.0 and (c_arr > 0).all():
        ax1.set_xscale("log")
        ax1.set_xlim(c_arr.min() * 0.55, c_arr.max() * 2.2)
    # Non-overlapping staggered annotations
    offsets_xy = [(6, 7), (6, -13), (-56, 7), (-34, 11), (8, -12), (-42, -13)]
    for i, nm in enumerate(models):
        dx, dy = offsets_xy[i % len(offsets_xy)]
        ax1.annotate(nm, (c_arr[i], s_arr[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, color=CHARCOAL)

    ax1.set_ylim(s_arr.min() - 3.0, s_arr.max() + 2.8)
    ax1.set_xlabel(xlabel, fontsize=8.8)
    ax1.set_ylabel(ylabel, fontsize=8.8)
    ax1.set_title(f"(a) {title}", fontsize=9.5, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(color="#EAEAEA", lw=0.7)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5, ncol=1)

    # Panel (b): Efficiency Ratio (Score / Cost^0.5) sorted lollipop strip
    eff = s_arr / np.sqrt(np.maximum(c_arr, 0.1))
    ord_e = np.argsort(eff)
    y = np.arange(len(models))
    for yi, idx in enumerate(ord_e):
        col = fam_col[families[idx]]
        ax2.hlines(yi, 0, eff[idx], color=col, lw=1.6, alpha=0.75)
        ax2.plot(eff[idx], yi, "o", ms=6.0, mfc="#FFFFFF", mec=col, mew=1.5)
        ax2.text(eff[idx] + eff.max() * 0.03, yi, f"{eff[idx]:.1f}", va="center", fontsize=7.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels([models[i] for i in ord_e], fontsize=7.8)
    ax2.set_xlim(0, eff.max() * 1.24)
    ax2.set_xlabel("Efficiency Index (Score / √Cost)", fontsize=8.5)
    ax2.set_title("(b) Pareto Efficiency Rank", fontsize=9.5, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=2.0)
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
    """Invented clutter-free replacement for radar/spider polygons: polar IQR band + radial lollipops."""
    apply_topjournal_rc()
    n = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ang_closed = np.concatenate([angles, [angles[0]]])
    q25_c = np.concatenate([q25_vals, [q25_vals[0]]])
    q75_c = np.concatenate([q75_vals, [q75_vals[0]]])

    fig = plt.figure(figsize=(5.6, 5.2), dpi=300)
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.2, color="#7F7F7F")
    ax.yaxis.grid(True, color="#E2E6EC", lw=0.8)
    ax.xaxis.grid(True, color="#D8DDE4", lw=0.75, ls="--")
    ax.spines["polar"].set_color(CHARCOAL)
    ax.spines["polar"].set_linewidth(0.85)

    # Shaded empirical top-journal IQR reference band (zero harsh polygon overlaps!)
    ax.fill_between(ang_closed, q25_c, q75_c, color=PASTELS["sky"], alpha=0.55, label="Top-Journal IQR Band")
    ax.plot(ang_closed, q25_c, color="#84B4CC", lw=0.9, ls=":")
    ax.plot(ang_closed, q75_c, color="#84B4CC", lw=0.9, ls=":")

    markers = ["o", "s", "^", "D"]
    offsets = np.linspace(-0.07, 0.07, max(1, len(series_dict)))
    for s_i, (name, vals) in enumerate(series_dict.items()):
        col = OKABE_ITO[s_i % len(OKABE_ITO)]
        mk = markers[s_i % len(markers)]
        for a, v in zip(angles + offsets[s_i], vals):
            ax.plot([a, a], [0.0, v], color=col, lw=1.4, alpha=0.75)
            ax.plot(a, v, marker=mk, ms=6.4, mfc="#FFFFFF", mec=col, mew=1.55, zorder=5)
        ax.plot([], [], marker=mk, ms=6.2, mfc="#FFFFFF", mec=col, mew=1.5, color=col, lw=1.4, label=name)

    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=8.3, fontweight="bold", color=CHARCOAL)
    ax.tick_params(axis="x", pad=16)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=min(3, len(series_dict) + 1), frameon=False, fontsize=8.0)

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
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.0, 5.6), dpi=300)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")

    cmap = plt.get_cmap("RdBu_r")
    for i in range(n):
        for j in range(n):
            v = float(corr_mat[i, j])
            norm_v = (np.clip(v, -1.0, 1.0) + 1.0) / 2.0
            if i == j:
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F4F6F9", edgecolor="#FFFFFF", lw=1.2)
                ax.add_patch(rect)
                ax.text(j, i, labels[i], ha="center", va="center", fontsize=8.0, fontweight="bold", color=CHARCOAL)
            elif i > j:
                # Lower triangle: crisp shaded tile + exact value
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(norm_v), edgecolor="#FFFFFF", lw=1.2)
                ax.add_patch(rect)
                txt_col = "#FFFFFF" if abs(v) > 0.55 else CHARCOAL
                ax.text(j, i, f"{v:+.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=7.6, color=txt_col)
            else:
                # Upper triangle: proportional circle + significance stars
                rect = Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#FFFFFF", edgecolor="#EAEAEA", lw=0.7)
                ax.add_patch(rect)
                rad = 0.08 + 0.36 * abs(v)
                circ = Circle((j, i), rad, facecolor=cmap(norm_v), edgecolor=CHARCOAL, lw=0.75)
                ax.add_patch(circ)
                if pval_mat is not None:
                    pv = float(pval_mat[i, j])
                    stars = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
                    if stars:
                        ax.text(j, i, stars, ha="center", va="center", fontsize=7.5, fontweight="bold",
                                color="#FFFFFF" if abs(v) > 0.55 else CHARCOAL)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.048, pad=0.06, shrink=0.78)
    cbar.set_label("Pearson Correlation r (Lower: Value | Upper: |r| & Significance)", fontsize=8.2)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=10)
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
    n_stages = len(stages)
    col_w = 2.65
    gap = 0.55
    x_span = 0.4 + n_stages * col_w + (n_stages - 1) * gap + 0.4
    max_nodes = max(len(st["nodes"]) for st in stages)
    y_span = 1.45 + max_nodes * 1.15 + 0.75
    phys_scale = 0.76
    fig, ax = plt.subplots(figsize=(x_span * phys_scale, y_span * phys_scale), dpi=300)
    ax.set_xlim(0, x_span)
    ax.set_ylim(0, y_span)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(0.4, y_span - 0.35, title, fontsize=10.0, fontweight="bold", color=CHARCOAL, va="center")

    stage_centers: List[Tuple[float, float]] = []
    for s_i, st in enumerate(stages):
        x0 = 0.4 + s_i * (col_w + gap)
        ax.text(x0 + col_w / 2, y_span - 0.80, str(st["header"]), ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=CHARCOAL)
        nodes = st["nodes"]
        bh = 0.82
        top_y = y_span - 1.20
        prev_bot = None
        mid_y_sum = 0.0
        for n_i, nd in enumerate(nodes):
            y0 = top_y - (n_i + 1) * bh - n_i * 0.28
            fill = PASTELS.get(str(nd.get("tone", "sky")), str(nd.get("tone", PASTELS["sky"])))
            box = FancyBboxPatch(
                (x0, y0), col_w, bh,
                boxstyle="round,pad=0.0,rounding_size=0.065",
                facecolor=fill, edgecolor=CHARCOAL, lw=1.05,
                joinstyle="round", capstyle="round",
            )
            ax.add_patch(box)
            ax.text(x0 + col_w / 2, y0 + bh * 0.65, str(nd["title"]), ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=CHARCOAL)
            ax.text(x0 + col_w / 2, y0 + bh * 0.28, str(nd["detail"]), ha="center", va="center",
                    fontsize=7.0, color=CHARCOAL)
            if prev_bot is not None:
                ax.annotate("", xy=(x0 + col_w / 2, y0 + bh + 0.03), xytext=(x0 + col_w / 2, prev_bot - 0.03),
                            arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=0.95))
            prev_bot = y0
            mid_y_sum += y0 + bh / 2
        stage_centers.append((x0, mid_y_sum / max(1, len(nodes))))

        # Vertical dashed stage divider + inter-stage arrow
        if s_i < n_stages - 1:
            div_x = x0 + col_w + gap / 2
            ax.plot([div_x, div_x], [0.95, y_span - 0.62], ls="--", color="#B8C0C8", lw=0.8)
            cy = stage_centers[s_i][1]
            ax.annotate("", xy=(x0 + col_w + gap - 0.05, cy), xytext=(x0 + col_w + 0.05, cy),
                        arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=1.1))

    # Crisp framed single-row bottom legend bar
    leg_h = 0.48
    leg_box = FancyBboxPatch(
        (0.4, 0.22), x_span - 0.8, leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.055",
        facecolor="#FFFFFF", edgecolor=CHARCOAL, lw=0.95,
        joinstyle="round", capstyle="round",
    )
    ax.add_patch(leg_box)
    step_x = (x_span - 1.1) / max(1, len(legend_items))
    for k, (lbl, tone) in enumerate(legend_items):
        lx = 0.65 + k * step_x
        sw = FancyBboxPatch(
            (lx, 0.35), 0.26, 0.22,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=PASTELS.get(tone, tone), edgecolor=CHARCOAL, lw=0.9,
        )
        ax.add_patch(sw)
        ax.text(lx + 0.34, 0.46, lbl, va="center", ha="left", fontsize=7.5, color=CHARCOAL)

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8), gridspec_kw={"width_ratios": [1.3, 1.25]}, dpi=300)
    y = np.arange(len(factors))
    b_arr, lo_arr, hi_arr = np.asarray(betas, float), np.asarray(ci_lo, float), np.asarray(ci_hi, float)

    ax1.axvline(0.0, color="#7F7F7F", ls="--", lw=1.0)
    for i in range(len(factors)):
        sig = (lo_arr[i] > 0) or (hi_arr[i] < 0)
        col = OKABE_ITO[0] if b_arr[i] >= 0 else OKABE_ITO[1]
        if not sig:
            col = "#7F7F7F"
        ax1.errorbar(b_arr[i], i, xerr=[[b_arr[i] - lo_arr[i]], [hi_arr[i] - b_arr[i]]],
                     fmt="o", ms=6.0, mfc="#FFFFFF", mec=col, ecolor=col, elinewidth=1.4, capsize=3.0, mew=1.5)
        ax1.text(hi_arr.max() + (hi_arr.max() - lo_arr.min()) * 0.08, i,
                 f"{b_arr[i]:+.2f} [{lo_arr[i]:+.2f}, {hi_arr[i]:+.2f}]".replace("-", "\u2212"),
                 va="center", fontsize=7.3, color=CHARCOAL)
    ax1.set_yticks(y); ax1.set_yticklabels(factors, fontsize=8.2)
    ax1.set_xlim(lo_arr.min() - 0.15, hi_arr.max() + (hi_arr.max() - lo_arr.min()) * 0.65)
    ax1.set_xlabel("Standardized Effect β (95% CI)", fontsize=8.6)
    ax1.set_title(f"(a) {title}", fontsize=9.3, fontweight="bold", loc="left")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", color="#EAEAEA", lw=0.7)

    # Panel (b): Cumulative Ablation Waterfall
    x_w = np.arange(len(steps_lbl))
    running = baseline_val
    bottoms, heights, cols = [], [], []
    for i, d in enumerate(step_deltas):
        if i == 0:
            bottoms.append(0.0); heights.append(baseline_val); cols.append(PASTELS["slate"])
        elif i == len(step_deltas) - 1:
            bottoms.append(0.0); heights.append(running); cols.append(PASTELS["sky"])
        else:
            b0 = running if d >= 0 else running + d
            bottoms.append(b0); heights.append(abs(d)); cols.append(PASTELS["mint"] if d >= 0 else PASTELS["coral"])
            running += d

    ax2.bar(x_w, heights, bottom=bottoms, width=0.56, color=cols, edgecolor=CHARCOAL, lw=0.95)
    for i, (b0, h0, d) in enumerate(zip(bottoms, heights, step_deltas)):
        lbl_v = f"{h0:.1f}" if i in (0, len(step_deltas) - 1) else f"{d:+.1f}".replace("-", "\u2212")
        ax2.text(i, b0 + h0 + max(heights) * 0.02, lbl_v, ha="center", va="bottom", fontsize=7.6, fontweight="bold" if i == len(step_deltas) - 1 else "normal")
    ax2.set_xticks(x_w)
    ax2.set_xticklabels(steps_lbl, fontsize=7.5, rotation=32, ha="right")
    ax2.set_ylim(0, max(b + h for b, h in zip(bottoms, heights)) * 1.18)
    ax2.set_ylabel("Cumulative Metric (%)", fontsize=8.6)
    ax2.set_title("(b) Cumulative Ablation Waterfall", fontsize=9.3, fontweight="bold", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", color="#EAEAEA", lw=0.7)

    fig.tight_layout(w_pad=1.8)
    return _save_pair(fig, out_stem)
