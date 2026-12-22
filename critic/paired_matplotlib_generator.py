"""Same-data paired (flawed_matplotlib, publication_grade_matplotlib) generator for realistic Critic training & testing.

Addresses the classic flaw of synthetic-filter negatives (blur/sepia): every pair renders the
EXACT SAME underlying quantitative data twice — once with a realistic Python/AI plotting bug
(tick/text collision, legend covering data, default RGB/jet rainbow, gray wash, clipped margins,
tiny DejaVu fonts, stretched schematic ovals, or sparse toy bars) and once following strict
top-journal publication standards (pure #FFFFFF canvas, Okabe-Ito palette, Arial/Helvetica,
despine, 300 DPI PNG + vector PDF).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]
PASTEL_FILLS = ["#C6E0F5", "#DDD4F0", "#C8EAD3", "#FBD9A5", "#F9CFCB", "#E1E6EC"]

REAL_DEFECT_FAMILIES = [
    "text_overlap_collision",
    "legend_data_collision",
    "default_spines_rainbow",
    "tinted_canvas_wash",
    "margin_clipped_labels",
    "tiny_font_dejavu",
    "stretched_schematic_boxes",
    "sparse_toy_plot",
]


def _set_pub_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#232B33",
        "axes.linewidth": 0.9,
        "xtick.color": "#232B33",
        "ytick.color": "#232B33",
        "text.color": "#232B33",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _set_amateur_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def generate_one_pair(
    pair_idx: int,
    out_dir: Path,
    save_pdf: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate one matched (flawed, clean) publication figure pair from the exact same data."""
    rng = np.random.default_rng(50_000 + pair_idx)
    defect = REAL_DEFECT_FAMILIES[pair_idx % len(REAL_DEFECT_FAMILIES)]
    out_dir.mkdir(parents=True, exist_ok=True)

    flawed_png = out_dir / f"pair_{pair_idx:04d}_flawed_{defect}.png"
    clean_png = out_dir / f"pair_{pair_idx:04d}_clean_{defect}.png"
    flawed_pdf = flawed_png.with_suffix(".pdf") if save_pdf else None
    clean_pdf = clean_png.with_suffix(".pdf") if save_pdf else None

    if defect == "text_overlap_collision":
        cats = [f"Transformer-Variant-{k+1} (2026)" for k in range(7)]
        means = rng.uniform(72, 94, size=7)
        sds = rng.uniform(1.0, 3.2, size=7)

        # FLAWED: Horizontal unrotated overlapping tick labels + colliding value texts + DejaVu
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=130)
        bars = ax.bar(cats, means, yerr=sds, color=["red", "blue", "green", "orange", "purple", "cyan", "magenta"])
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.3, f"{m:.2f}% (±std)", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Model Benchmark Accuracy Across Seven Baselines")
        fig.savefig(flawed_png, dpi=130)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Horizontal sorted bar + open markers + Okabe-Ito + crisp non-overlapping layout
        _set_pub_rc()
        order = np.argsort(means)
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)
        y = np.arange(len(cats))
        colors = [OKABE_ITO[0] if i == len(cats) - 1 else "#9CB4CC" for i in range(len(cats))]
        ax.barh(y, means[order], xerr=sds[order], color=colors, edgecolor="#232B33", lw=0.8, height=0.62, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([cats[i] for i in order], fontsize=8.5)
        for yi, idx_i in enumerate(order):
            ax.text(means[idx_i] + sds[idx_i] + 0.7, yi, f"{means[idx_i]:.1f}%", va="center", fontsize=8)
        ax.set_xlim(55, 104)
        ax.set_xlabel("Validation Accuracy (%, mean ± SD)", fontsize=9)
        ax.set_title("Benchmark Accuracy Comparison (n = 5 seeds)", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#EAEAEA", lw=0.7)
        ax.set_axisbelow(True)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "ai_cs"
        rationale = "Long category labels on the x-axis collide horizontally and bar value labels overlap error bars. Switch to sorted horizontal bars, Arial typography, Okabe-Ito accents, and clean margins."

    elif defect == "legend_data_collision":
        epochs = np.arange(1, 41)
        curves = [0.65 + 0.27 * (1 - np.exp(-epochs / (8 + 3 * k))) + rng.normal(0, 0.008, len(epochs)) for k in range(4)]
        names = ["Proposed Multi-Scale Model", "Baseline Transformer-L", "ResNet-50 Pretrained", "Zero-Shot Reference"]

        # FLAWED: Giant opaque boxed legend right over the curves + loud RGB + all spines
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=130)
        for c, nm, col in zip(curves, names, ["red", "lime", "blue", "magenta"]):
            ax.plot(epochs, c, lw=2.2, color=col, label=nm)
        ax.legend(loc="center", fontsize=11, frameon=True, framealpha=1.0, edgecolor="black")
        ax.grid(True, color="black", lw=0.8)
        ax.set_xlabel("Epoch"); ax.set_ylabel("F1 Score")
        ax.set_title("Training Curves")
        fig.savefig(flawed_png, dpi=130)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Okabe-Ito curves + shaded CI + borderless bottom legend outside data area
        _set_pub_rc()
        fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300)
        styles = ["-", "--", "-.", ":"]
        for c, nm, col, ls in zip(curves, names, OKABE_ITO[:4], styles):
            ax.plot(epochs, c, lw=1.9, color=col, ls=ls, label=nm)
            ax.fill_between(epochs, c - 0.012, c + 0.012, color=col, alpha=0.14)
        ax.set_xlabel("Training Epoch", fontsize=9)
        ax.set_ylabel("Macro F1 Score", fontsize=9)
        ax.set_title("Convergence Trajectories Across Model Families (mean ± 95% CI)", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAEAEA", lw=0.7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.5)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "ai_cs"
        rationale = "Opaque boxed legend sits directly on top of plotted trajectories with harsh primary RGB lines and heavy black gridlines. Place a borderless shared legend below the axes and apply Okabe-Ito palette with whisper-light horizontal grids."

    elif defect == "default_spines_rainbow":
        mat = rng.uniform(0.35, 0.98, size=(8, 8))
        np.fill_diagonal(mat, rng.uniform(0.92, 0.99, size=8))
        lbls = [f"C{i+1}" for i in range(8)]

        # FLAWED: Jet rainbow heatmap + low-res + unreadable colored numbers
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=110)
        im = ax.imshow(mat, cmap="jet", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(8)); ax.set_xticklabels(lbls)
        ax.set_yticks(range(8)); ax.set_yticklabels(lbls)
        ax.set_title("Cross-Class Confusion Matrix", color="blue")
        fig.savefig(flawed_png, dpi=110)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Monochromatic Blues + white cell dividers + auto contrast text + bottom horizontal colorbar
        _set_pub_rc()
        fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=300)
        im = ax.imshow(mat * 100, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(8)); ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_yticks(range(8)); ax.set_yticklabels(lbls, fontsize=8.5)
        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=1.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(8):
            for j in range(8):
                v = mat[i, j] * 100
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="#FFFFFF" if v > 55 else "#232B33")
        ax.set_xlabel("Predicted Class", fontsize=9); ax.set_ylabel("Reference Class", fontsize=9)
        ax.set_title("Normalized Cross-Class Accuracy (%)", fontsize=10, fontweight="bold", loc="left", pad=8)
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.14)
        cbar.set_label("Agreement (%)", fontsize=8.5)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "multidisciplinary"
        rationale = "Non-perceptual jet rainbow colormap distorts quantitative perception and fails colorblind accessibility. Switch to monochromatic Blues with white cell dividers, adaptive text contrast, and a centered horizontal colorbar."

    elif defect == "tinted_canvas_wash":
        x = rng.normal(0, 1.2, 90)
        y = 1.45 * x - 0.8 + rng.normal(0, 0.75, 90)

        # FLAWED: Heavy gray/beige wash + bright neon dots + thick box frame
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(5.0, 3.8), dpi=120)
        fig.patch.set_facecolor("#DCDFE6")
        ax.set_facecolor("#C8CED8")
        ax.scatter(x, y, color="lime", edgecolor="red", s=55)
        ax.set_xlabel("Predictor X"); ax.set_ylabel("Response Y")
        ax.set_title("Regression Fit")
        fig.savefig(flawed_png, dpi=120, facecolor=fig.get_facecolor())
        if flawed_pdf:
            fig.savefig(flawed_pdf, facecolor=fig.get_facecolor())
        plt.close(fig)

        # CLEAN: Pure #FFFFFF canvas + open markers + fit line + CI band + clean stats
        _set_pub_rc()
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        r_val = float(np.corrcoef(x, y)[0, 1])
        fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=300)
        ax.scatter(x, y, s=30, facecolors="#FFFFFF", edgecolors=OKABE_ITO[0], lw=1.2, alpha=0.85, label="Observed (n = 90)")
        ax.plot(xs, np.polyval(coef, xs), color=OKABE_ITO[1], lw=1.9, label=f"OLS fit (r = {r_val:.2f})")
        ax.set_xlabel("Standardized Predictor X (z-score)", fontsize=9)
        ax.set_ylabel("Observed Response Y (units)", fontsize=9)
        ax.set_title("Linear Response Calibration", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAEAEA", lw=0.7)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "earth_climate"
        rationale = "Tinted gray figure and axes background wash violates pure #FFFFFF journal canvas standards. Enforce pure white canvas, white-filled Okabe-Ito markers, and clean regression line."

    elif defect == "margin_clipped_labels":
        t = np.linspace(2005, 2025, 21)
        s1 = np.cumsum(rng.normal(0.08, 0.12, len(t)))
        s2 = np.cumsum(rng.normal(0.03, 0.10, len(t)))

        # FLAWED: Manual narrow margins clipping axis titles & tick labels right off the canvas!
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(5.0, 3.3), dpi=130)
        fig.subplots_adjust(left=0.04, bottom=0.04, right=0.98, top=0.96)
        ax.plot(t, s1, lw=2, label="High-Emission Scenario")
        ax.plot(t, s2, lw=2, label="Mitigation Pathway")
        ax.set_xlabel("Observation Year (2005–2025)", fontsize=13)
        ax.set_ylabel("Cumulative Anomaly (°C)", fontsize=13)
        ax.set_title("Regional Temperature Anomaly Trajectory", fontsize=13)
        ax.legend()
        fig.savefig(flawed_png, dpi=130)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Proper tight margins, zero clipping, shaded uncertainty, Unicode minus
        _set_pub_rc()
        fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=300)
        ax.axhline(0.0, color="#999999", ls="--", lw=0.9)
        ax.plot(t, s1, color=OKABE_ITO[1], lw=2.0, marker="o", ms=4, mfc="#FFFFFF", label="High-Emission Scenario")
        ax.plot(t, s2, color=OKABE_ITO[0], lw=2.0, marker="s", ms=4, mfc="#FFFFFF", label="Mitigation Pathway")
        ax.set_xlabel("Observation Year", fontsize=9)
        ax.set_ylabel("Cumulative Anomaly (°C)", fontsize=9)
        ax.set_title("Regional Temperature Anomaly Trajectory (2005–2025)", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAEAEA", lw=0.7)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "earth_climate"
        rationale = "Axis labels and tick labels are clipped past the outer page/image border because subplots_adjust is too tight and bbox_inches='tight' was omitted."

    elif defect == "tiny_font_dejavu":
        groups = ["Control", "Dose 10 mg", "Dose 25 mg", "Dose 50 mg"]
        data = [rng.normal(50 + 8 * k, 6.5, 35) for k in range(4)]

        # FLAWED: Tiny unreadable 4.2pt DejaVu text + ASCII minus + low DPI
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=95)
        ax.boxplot(data, tick_labels=groups)
        ax.tick_params(labelsize=4.2)
        ax.set_xlabel("Treatment Cohort (mg/kg)", fontsize=4.5)
        ax.set_ylabel("Biomarker Delta (-20 to +100)", fontsize=4.5)
        ax.set_title("Dose-Response Biomarker Shift", fontsize=5.0)
        fig.savefig(flawed_png, dpi=95)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Box + raw strip jitter overlay + >= 8pt Arial + Okabe-Ito + crisp 300 DPI
        _set_pub_rc()
        fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)
        pos = np.arange(1, 5)
        bp = ax.boxplot(data, positions=pos, widths=0.42, patch_artist=True, showfliers=False)
        for patch, col in zip(bp["boxes"], PASTEL_FILLS[:4]):
            patch.set_facecolor(col); patch.set_edgecolor("#232B33"); patch.set_linewidth(1.0)
        for med in bp["medians"]:
            med.set_color("#232B33"); med.set_linewidth(1.5)
        for idx_g, vals in enumerate(data):
            jit = rng.uniform(-0.14, 0.14, len(vals))
            ax.scatter(pos[idx_g] + jit, vals, s=16, facecolors="#FFFFFF", edgecolors=OKABE_ITO[idx_g % 4], lw=0.9, alpha=0.85, zorder=3)
        ax.set_xticks(pos); ax.set_xticklabels(groups, fontsize=8.5)
        ax.set_ylabel("Biomarker Concentration (ng/mL)", fontsize=9)
        ax.set_title("Dose-Response Biomarker Distribution (n = 35 per cohort)", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#EAEAEA", lw=0.7)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "life_medicine"
        rationale = "Sub-floor 4.2pt DejaVu Sans typography and low-DPI export fail journal legibility requirements (hard floor >= 6.0pt). Upgrade to Arial 8.5–10pt, overlay raw data points over boxplots, and render at 300 DPI."

    elif defect == "stretched_schematic_boxes":
        stages = [
            ("Stage A: Intake", "CSV / Raw Signals\n(n = 3,200)"),
            ("Stage B: Retrieval", "SigLIP-SO400M\nTop-K Exemplars"),
            ("Stage C: Render", "Deterministic Python\n300 DPI + PDF"),
            ("Stage D: Critic", "OpenCV + PyMuPDF\nScore >= 85"),
        ]
        # FLAWED: Stretched non-equal aspect ratio + loud colored borders + oversized pill rounding + text overflow
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(8.8, 2.1), dpi=120)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)  # intentionally mismatched aspect -> oval corners!
        ax.axis("off")
        for i, (t1, t2) in enumerate(stages):
            bx = FancyBboxPatch((0.4 + i * 2.4, 2.0), 2.1, 6.0, boxstyle="round,pad=0.35,rounding_size=1.2",
                                facecolor=["#FF99CC", "#99FF99", "#99CCFF", "#FFFF66"][i],
                                edgecolor=["red", "green", "blue", "orange"][i], lw=3.0)
            ax.add_patch(bx)
            ax.text(1.45 + i * 2.4, 5.0, f"{t1}\n{t2}\nExtra Long Overflowing Text Block", ha="center", va="center", fontsize=10, fontweight="bold")
        fig.savefig(flawed_png, dpi=120)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: Exact 1:1 equal physical aspect + pad=0.0 micro-rounded #232B33 charcoal boxes + semantic pastel fills
        _set_pub_rc()
        x_span, y_span = 11.2, 3.2
        scale = 0.72
        fig, ax = plt.subplots(figsize=(x_span * scale, y_span * scale), dpi=300)
        ax.set_xlim(0, x_span); ax.set_ylim(0, y_span)
        ax.set_aspect("equal")
        ax.axis("off")
        bw, bh = 2.25, 1.55
        y0 = 0.95
        for i, (t1, t2) in enumerate(stages):
            x0 = 0.35 + i * 2.75
            box = FancyBboxPatch(
                (x0, y0), bw, bh,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=PASTEL_FILLS[i], edgecolor="#232B33", lw=1.05,
                joinstyle="round", capstyle="round",
            )
            ax.add_patch(box)
            ax.text(x0 + bw / 2, y0 + bh * 0.68, t1, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#232B33")
            ax.text(x0 + bw / 2, y0 + bh * 0.30, t2, ha="center", va="center", fontsize=7.5, color="#232B33")
            if i < len(stages) - 1:
                ax.annotate("", xy=(x0 + bw + 0.44, y0 + bh / 2), xytext=(x0 + bw + 0.06, y0 + bh / 2),
                            arrowprops=dict(arrowstyle="-|>", color="#232B33", lw=1.05))
                ax.plot([x0 + bw + 0.25, x0 + bw + 0.25], [0.55, 2.75], ls="--", color="#B8C0C8", lw=0.75)
        ax.text(0.35, 2.85, "End-to-End Closed-Loop Scientific Figure Workflow", fontsize=9.5, fontweight="bold", color="#232B33")
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "engineering_agriculture"
        rationale = "Schematic boxes have stretched elliptical corners (missing ax.set_aspect('equal')), neon colored borders, oversized pad rounding, and text overflowing box boundaries. Enforce 1:1 physical aspect, pad=0.0 micro-rounded #232B33 charcoal outlines, and flat semantic pastel fills."

    else:  # sparse_toy_plot
        labels = ["Method A", "Method B", "Proposed"]
        vals_raw = [rng.normal(76, 3.2, 18), rng.normal(82, 2.8, 18), rng.normal(91.5, 1.9, 18)]

        # FLAWED: Bare 3-bar toy chart without error bars, raw points, units, or despining
        _set_amateur_rc()
        fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=115)
        ax.bar(labels, [v.mean() for v in vals_raw], color="blue", width=0.35)
        ax.set_title("Results")
        fig.savefig(flawed_png, dpi=115)
        if flawed_pdf:
            fig.savefig(flawed_pdf)
        plt.close(fig)

        # CLEAN: 2-panel paired synthesis (a) mean±SD + individual runs (b) effect-size gain distribution
        _set_pub_rc()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=300)
        xs = np.arange(3)
        means = [v.mean() for v in vals_raw]
        sds = [v.std(ddof=1) for v in vals_raw]
        for i in range(3):
            jit = rng.uniform(-0.15, 0.15, len(vals_raw[i]))
            ax1.scatter(xs[i] + jit, vals_raw[i], s=18, color=OKABE_ITO[i], alpha=0.30, zorder=2)
            ax1.errorbar(xs[i], means[i], yerr=sds[i], fmt="o", ms=6.5, mfc="#FFFFFF", mec=OKABE_ITO[i], ecolor=OKABE_ITO[i], elinewidth=1.4, capsize=3.5, mew=1.5, zorder=4)
        ax1.set_xticks(xs); ax1.set_xticklabels(labels, fontsize=8.5)
        ax1.set_ylabel("Detection mAP@50 (%)", fontsize=9)
        ax1.set_title("(a) Per-Seed Performance (n = 18)", fontsize=9.5, fontweight="bold", loc="left")
        ax1.spines[["top", "right"]].set_visible(False); ax1.grid(axis="y", color="#EAEAEA", lw=0.7)

        diffs = vals_raw[2] - vals_raw[1]
        ax2.hist(diffs, bins=9, color="#C6E0F5", edgecolor="#232B33", lw=0.8)
        ax2.axvline(diffs.mean(), color=OKABE_ITO[1], lw=1.8, ls="--", label=f"Mean gain +{diffs.mean():.1f}%")
        ax2.set_xlabel("Paired Gain: Proposed − Method B (%)", fontsize=9)
        ax2.set_ylabel("Trial Count", fontsize=9)
        ax2.set_title("(b) Paired Improvement Distribution", fontsize=9.5, fontweight="bold", loc="left")
        ax2.spines[["top", "right"]].set_visible(False); ax2.grid(axis="y", color="#EAEAEA", lw=0.7)
        ax2.legend(loc="upper left", frameon=False, fontsize=8.5)
        fig.tight_layout(w_pad=2.0)
        fig.savefig(clean_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        if clean_pdf:
            fig.savefig(clean_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        disc = "engineering_agriculture"
        rationale = "Sparse default 3-bar toy chart hides replicate variance, lacks y-axis units and error bars, and uses loud primary blue. Upgrade to a 2-panel raw-points + open-marker mean±SD + paired-gain synthesis."

    flawed_rec = {
        "pair_id": pair_idx,
        "role": "flawed",
        "defect_family": defect,
        "discipline": disc,
        "png_path": str(flawed_png),
        "pdf_path": str(flawed_pdf) if flawed_pdf else None,
        "rationale": rationale,
    }
    clean_rec = {
        "pair_id": pair_idx,
        "role": "clean_publication",
        "defect_family": "clean_publication",
        "discipline": disc,
        "png_path": str(clean_png),
        "pdf_path": str(clean_pdf) if clean_pdf else None,
        "rationale": "Clean publication-grade reference satisfying pure #FFFFFF canvas, Okabe-Ito palette, crisp Arial typography, zero collisions, and 300 DPI + vector PDF output.",
    }
    return flawed_rec, clean_rec


def generate_batch(n_pairs: int, out_dir: Path, save_pdf: bool = False) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i in range(n_pairs):
        fl, cl = generate_one_pair(i, out_dir, save_pdf=save_pdf)
        records.append(fl)
        records.append(cl)
    return records
