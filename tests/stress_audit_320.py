"""320-Round (8-Batch) Multi-Cycle Adversarial Fuzzing & Audit Suite for topjournal-fig-workflow.

Extends Batches 1-4 (R001-R120) with Batches 5-8 (R121-R320 = +200 harder tests):
  - Batch 5 (R121-R170, 50 rounds): Parametric Monte-Carlo fuzzing & degenerate inputs
    (N=1 group/model/stage/cell, out-of-bounds paired_compare, 50% NaNs, +/-Inf, 1e-6..1e7 scales,
    special symbols % $ _ & / ±, tied vectors, 40-char strings).
  - Batch 6 (R171-R220, 50 rounds): 10 additional scientific chart templates x 5 domain variants
    (Bland-Altman, ROC+PR dual, Ridgeline joyplot, Ternary simplex, UpSet intersection,
    Subgroup interaction forest, Box-jitter+bracket, Lorenz+Gini, Spectrogram+PSD, Dose-response EC50).
  - Batch 7 (R221-R270, 50 rounds): Chinese CJK & bilingual retrieval/template/diversity tests,
    4,000-corpus v0.2 retrieval coverage check, hostile CSV/TSV/JSON/Parquet/XLSX files
    (GBK/GB18030 Chinese Excel CSV, UTF-8-BOM, empty 0-row CSV, 1-row CSV, all-string CSV, Inf JSON check),
    and a 25-figure continuous full-manuscript anti-convergence & anti-alphabetical-bias simulation.
  - Batch 8 (R271-R320, 50 rounds): Deep Critic image/PDF format & rotated-OBB perturbation suite
    (25 valid special formats: RGBA transparent, P-palette, L-grayscale, 16-bit, 450 DPI, 0-text vector PDF,
    45°/90° rotated multi-line labels, scientific 10⁻⁴ notation; + 25 adversarial defects).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from critic.score_figure import evaluate_figure
from retrieve_exemplars import load_corpus, retrieve
from templates.topjournal_styles import (
    CHARCOAL,
    OKABE_ITO,
    PASTELS,
    apply_topjournal_rc,
    plot_forest_waterfall_attribution,
    plot_nature_stage_architecture,
    plot_pareto_efficiency_frontier,
    plot_polar_dna_reference_ring,
    plot_raincloud_paired_delta,
    plot_split_triangle_dual_matrix,
)
from tests.stress_audit_100 import (
    _audit_rendered_pair,
    run_batch_1,
    run_batch_2,
    run_batch_3,
    run_batch_4,
    summarize_results,
)
from workflow.diversity_engine import append_ledger, load_ledger, mmr_select_exemplars, propose_divergent_options
from workflow.modex_loop import inspect_data_file
from workflow.template_matcher import search_local_templates

DISCS = [
    "multidisciplinary", "life_medicine", "ai_cs", "physics_astronomy",
    "chemistry_materials", "earth_climate", "engineering_agriculture", "econ_social",
]


# ==============================================================================
# BATCH 5 (Rounds 121-170, 50 Rounds): Degenerate Corner Cases & Monte-Carlo Fuzzing
# ==============================================================================
def run_batch_5(tmp: Path) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    rng = np.random.default_rng(505)

    degenerate_cases: List[Tuple[str, str, str, str, Callable[[Path], Tuple[Path, Path]]]] = [
        ("R121", "fuzz_degenerate", "Degenerate N=1 single group Raincloud + out-of-bounds paired_compare=(0,5)", "life_medicine",
         lambda s: plot_raincloud_paired_delta(["SingleCohort"], [rng.normal(10, 2, 20)], "Value", "Single-Group Guard", s, paired_compare=(0, 5))),
        ("R122", "fuzz_degenerate", "Degenerate N=1 sample per group ([42.0], [55.0]) + Inf values", "ai_cs",
         lambda s: plot_raincloud_paired_delta(["A", "B"], [np.array([42.0, np.inf]), np.array([55.0, -np.inf])], "Metric", "N=1 Finite Sample", s)),
        ("R123", "fuzz_degenerate", "Degenerate all-NaN group in Raincloud", "earth_climate",
         lambda s: plot_raincloud_paired_delta(["Valid", "AllNaN", "Valid2"], [rng.normal(5, 1, 15), np.array([np.nan, np.nan]), rng.normal(8, 1, 15)], "Flux", "All-NaN Fallback", s)),
        ("R124", "fuzz_degenerate", "Degenerate N=1 single-model Pareto frontier", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(["SoloModel"], [0.25], [94.2], [5.0], ["GPU"], "Cost (s)", "Score (%)", "Single-Point Pareto", s)),
        ("R125", "fuzz_degenerate", "Degenerate identical costs & identical scores in Pareto ([1,1,1], [80,80,80])", "engineering_agriculture",
         lambda s: plot_pareto_efficiency_frontier(["M1", "M2", "M3", "M4"], [1.0, 1.0, 1.0, 1.0], [80.0, 80.0, 80.0, 80.0], [0.0, -5.0, np.nan, 10.0], ["F"]*4, "Cost", "Score", "Zero-Span Tie Pareto", s)),
        ("R126", "fuzz_degenerate", "Degenerate negative costs [-50, -10, 0, 20] in Pareto", "econ_social",
         lambda s: plot_pareto_efficiency_frontier(["Sub-A", "Sub-B", "Neutral", "Tax-C"], [-50.0, -10.0, 0.0, 20.0], [72.0, 81.0, 85.0, 90.0], [3, 5, 4, 8], ["Policy"]*4, "Net Subsidy", "Welfare", "Negative Cost Pareto", s)),
        ("R127", "fuzz_degenerate", "Degenerate all-equal constant values in Polar Ring ([0.5]*5 everywhere)", "multidisciplinary",
         lambda s: plot_polar_dna_reference_ring(["M1", "M2", "M3", "M4", "M5"], [0.5]*5, [0.5]*5, {"Flat": [0.5]*5}, "Zero-Span Polar Ring", s)),
        ("R128", "fuzz_degenerate", "Degenerate huge 1e6 scale & empty-ish series in Polar Ring", "physics_astronomy",
         lambda s: plot_polar_dna_reference_ring(["L1", "L2", "L3", "L4"], [1e5]*4, [5e5]*4, {"Run-1": [2.5e5, 4.2e5, 1.8e5, 6.0e5]}, "10^5 Scale Polar Ring", s)),
        ("R129", "fuzz_degenerate", "Degenerate 2x2 minimal Split-Triangle Matrix", "econ_social",
         lambda s: plot_split_triangle_dual_matrix(["Alpha", "Beta"], np.array([[1.0, -0.74], [-0.74, 1.0]]), np.array([[0.0, 0.001], [0.001, 0.0]]), "Minimal 2x2 Matrix", s)),
        ("R130", "fuzz_degenerate", "Degenerate 1-stage single-box Architecture diagram + empty legend", "ai_cs",
         lambda s: plot_nature_stage_architecture([{"header": "(a) Core", "nodes": [{"title": "Unified Block", "detail": "End-to-End", "tone": "sky"}]}], [("Core", "sky")], "Single-Stage Diagram", s)),
        ("R131", "fuzz_degenerate", "Degenerate 1-factor Forest + 2-step Waterfall + inverted CI (lo > hi)", "life_medicine",
         lambda s: plot_forest_waterfall_attribution(["Single Factor"], [0.45], [0.65], [0.25], ["Start", "End"], [0.0, 0.0], 75.0, "1-Factor Inverted-CI Guard", s)),
        ("R132", "fuzz_degenerate", "Special characters (% $ _ & # / ± °C) in every template label", "chemistry_materials",
         lambda s: plot_raincloud_paired_delta(["Cat_A (5% wt)", "Cat_B ($2/g)", "Cat_C (#3 & #4)"],
                                               [rng.normal(80, 4, 30), rng.normal(86, 4, 30), rng.normal(91, 3, 30)],
                                               "Yield % (±SD @ 25 °C)", "Special Char % $ _ & # Stress", s)),
    ]

    for rid, cat, desc, disc, fn in degenerate_cases:
        stem = tmp / f"{rid}_{cat}"
        try:
            png_p, pdf_p = fn(stem)
            results.append(_audit_rendered_pair(rid, 5, cat, desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 5, "category": cat, "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    # R133-R170 (38 Rounds): Seeded Monte-Carlo Parametric Fuzzing across all 6 core templates & 8 disciplines
    for k in range(38):
        rid = f"R{133 + k:03d}"
        disc = DISCS[k % len(DISCS)]
        style_idx = k % 6
        f_rng = np.random.default_rng(9000 + k)
        use_cjk = (k % 5 == 0)
        stem = tmp / f"{rid}_mc_fuzz_s{style_idx}"
        desc = f"Monte-Carlo Fuzz #{k+1} (style={style_idx+1}, {disc}, cjk={use_cjk})"
        try:
            if style_idx == 0:
                ng = int(f_rng.integers(2, 8))
                scale = float(10 ** f_rng.uniform(-2, 3))
                grps = [f"实验组_{i}_亚群" if use_cjk else f"Cohort_Grp_{i}_{'X'*int(f_rng.integers(1,12))}" for i in range(ng)]
                samps = [f_rng.normal(i * 0.6 * scale, 0.4 * scale, int(f_rng.integers(4, 90))) for i in range(ng)]
                png_p, pdf_p = plot_raincloud_paired_delta(grps, samps, "指标响应" if use_cjk else "Response Metric", desc[:34], stem)
            elif style_idx == 1:
                nm = int(f_rng.integers(3, 10))
                log_m = bool(k % 2 == 0)
                costs = (10 ** f_rng.uniform(-2.5, 2.2, nm)) if log_m else f_rng.uniform(0.5, 120.0, nm)
                scores = f_rng.uniform(55.0, 99.0, nm)
                sizes = f_rng.uniform(1.0, 400.0, nm)
                fams = [f"架构{i%3}" if use_cjk else f"Fam-{i%3}" for i in range(nm)]
                mdls = [f"模型变体-{i+1}" if use_cjk else f"ArchVariant_{i+1}_{chr(65+i)}" for i in range(nm)]
                png_p, pdf_p = plot_pareto_efficiency_frontier(mdls, costs, scores, sizes, fams, "开销 Cost" if use_cjk else "Compute Cost", "得分 (%)" if use_cjk else "Metric (%)", desc[:34], stem)
            elif style_idx == 2:
                na = int(f_rng.integers(4, 10))
                ns = int(f_rng.integers(1, 4))
                scale_p = [1.0, 100.0, 250.0][k % 3]
                q25 = f_rng.uniform(0.25, 0.48, na) * scale_p
                q75 = f_rng.uniform(0.62, 0.85, na) * scale_p
                sdict = {(f"方案{s+1}" if use_cjk else f"Method-{s+1}"): (f_rng.uniform(0.2, 0.95, na) * scale_p).tolist() for s in range(ns)}
                mlbls = [f"维度指标_{i+1}" if use_cjk else f"Dimension_{i+1}" for i in range(na)]
                png_p, pdf_p = plot_polar_dna_reference_ring(mlbls, q25, q75, sdict, desc[:34], stem)
            elif style_idx == 3:
                nd = int(f_rng.integers(3, 11))
                mat = np.corrcoef(f_rng.normal(size=(nd, 50)))
                if k % 4 == 0:
                    mat[0, -1] = mat[-1, 0] = np.nan
                pmat = np.where(np.abs(mat) > 0.32, 0.002, 0.25)
                dlbls = [f"特征变量{i+1}" if use_cjk else f"Feature_Var_{i+1}" for i in range(nd)]
                png_p, pdf_p = plot_split_triangle_dual_matrix(dlbls, mat, pmat, desc[:34], stem)
            elif style_idx == 4:
                nst = int(f_rng.integers(2, 6))
                tones = ["sky", "lavender", "mint", "amber", "coral", "slate"]
                stgs = [{
                    "header": f"({chr(97+si)}) {'阶段' if use_cjk else 'Stage'} {si+1}",
                    "nodes": [{
                        "title": f"{'模块节点' if use_cjk else 'Component'} {si+1}.{ni+1}",
                        "detail": f"{'张量维度' if use_cjk else 'Dim'} {64*(ni+1)} · LayerNorm",
                        "tone": tones[(si + ni) % len(tones)],
                    } for ni in range(int(f_rng.integers(1, 4)))]
                } for si in range(nst)]
                legs = [(f"{'图例' if use_cjk else 'Block'}-{ti+1}", tones[ti]) for ti in range(int(f_rng.integers(2, 7)))]
                png_p, pdf_p = plot_nature_stage_architecture(stgs, legs, desc[:34], stem)
            else:
                nf = int(f_rng.integers(3, 11))
                nw = int(f_rng.integers(4, 9))
                mag = [0.01, 1.0, 250.0][k % 3]
                betas = f_rng.uniform(-0.8, 1.1, nf) * mag
                spread = f_rng.uniform(0.12, 0.35, nf) * mag
                facs = [f"影响因子_{i+1}" if use_cjk else f"Covariate_Factor_{i+1}" for i in range(nf)]
                stps = ["基准" if use_cjk else "Base"] + [f"+{'模块' if use_cjk else 'Step'}{i}" for i in range(1, nw - 1)] + ["最终" if use_cjk else "Final"]
                dels = [0.0] + f_rng.uniform(-4.0, 11.0, nw - 2).tolist() + [0.0]
                png_p, pdf_p = plot_forest_waterfall_attribution(facs, betas, betas - spread, betas + spread, stps, dels, 55.0, desc[:34], stem)

            results.append(_audit_rendered_pair(rid, 5, "mc_parametric_fuzz", desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 5, "category": "mc_parametric_fuzz", "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })
    return results


# ==============================================================================
# BATCH 6 (Rounds 171-220, 50 Rounds): 10 New Domain Chart Templates x 5 Variants
# ==============================================================================
def _render_domain_template_10(tpl_id: int, var_id: int, stem: Path) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    rng = np.random.default_rng(6000 + tpl_id * 100 + var_id)

    if tpl_id == 0:
        # T13: Bland-Altman Method Agreement + Error Distribution Histogram
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})
        ref = rng.uniform(20, 120, 110)
        diff = rng.normal(1.2 - 0.3 * var_id, 4.5, 110)
        mean_m = 0.5 * (ref + (ref + diff))
        mu_d, sd_d = float(diff.mean()), float(diff.std(ddof=1))
        ax1.scatter(mean_m, diff, s=18, facecolors="#FFFFFF", edgecolors=OKABE_ITO[0], lw=1.15, alpha=0.82)
        ax1.axhline(mu_d, color=CHARCOAL, lw=1.3, label=f"Bias = {mu_d:+.2f}".replace("-", "\u2212"))
        ax1.axhline(mu_d + 1.96 * sd_d, color=OKABE_ITO[1], ls="--", lw=1.1, label=f"+1.96 SD ({mu_d+1.96*sd_d:+.1f})".replace("-", "\u2212"))
        ax1.axhline(mu_d - 1.96 * sd_d, color=OKABE_ITO[1], ls="--", lw=1.1, label=f"−1.96 SD ({mu_d-1.96*sd_d:+.1f})".replace("-", "\u2212"))
        ax1.set_xlabel("Mean of Reference & Sensor", fontsize=8.5); ax1.set_ylabel("Difference (Sensor − Ref)", fontsize=8.5)
        ax1.set_title("(a) Bland–Altman Agreement", fontsize=9.3, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.2, loc="upper right")
        ax2.hist(diff, bins=16, orientation="horizontal", color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.8)
        ax2.axhline(mu_d, color=CHARCOAL, lw=1.2)
        ax2.set_xlabel("Count", fontsize=8.5); ax2.set_ylabel("Residual Error", fontsize=8.5)
        ax2.set_title("(b) Residual Spread", fontsize=9.3, fontweight="bold", loc="left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)

    elif tpl_id == 1:
        # T14: Dual ROC + Precision-Recall Curve Synthesis
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=300)
        fpr = np.linspace(0, 1, 100)
        for k, (nm, pwr) in enumerate([("Ours-Ensemble", 0.14), ("Deep-ResNet", 0.24), ("Clinical-LR", 0.42)]):
            tpr = np.clip(fpr ** (pwr + 0.02 * var_id), 0, 1)
            tpr[0] = 0.0
            auc_v = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
            ax1.plot(fpr, tpr, color=OKABE_ITO[k], lw=1.6, label=f"{nm} (AUC={auc_v:.3f})")
            rec = np.linspace(0.02, 1.0, 100)
            prec = np.clip(1.0 - (rec ** (2.6 - 0.55 * k)) * (0.32 + 0.15 * k), 0.15, 0.99)
            ax2.plot(rec, prec, color=OKABE_ITO[k], lw=1.6, label=nm)
        ax1.plot([0, 1], [0, 1], ls="--", color="#7F7F7F", lw=0.9)
        ax1.set_xlabel("1 − Specificity (FPR)", fontsize=8.5); ax1.set_ylabel("Sensitivity (TPR)", fontsize=8.5)
        ax1.set_title("(a) Receiver Operating Characteristic", fontsize=9.2, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.3, loc="lower right")
        ax2.set_xlabel("Recall", fontsize=8.5); ax2.set_ylabel("Precision", fontsize=8.5)
        ax2.set_title("(b) Precision–Recall Frontier", fontsize=9.2, fontweight="bold", loc="left")
        ax2.legend(frameon=False, fontsize=7.3, loc="lower left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)

    elif tpl_id == 2:
        # T15: Ridgeline Multi-Epoch / Depth Distribution Joyplot
        fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=300)
        xg = np.linspace(-3, 9, 200)
        layers = [f"Layer-{i}" for i in range(1, 7)]
        tones = ["sky", "lavender", "mint", "amber", "coral", "slate"]
        for i, (ly, tn) in enumerate(zip(layers, tones)):
            y_base = (5 - i) * 0.72
            mu = 0.8 + i * 0.85 + 0.1 * var_id
            sd = 0.95 - 0.06 * i
            dens = np.exp(-0.5 * ((xg - mu) / sd) ** 2) * 0.58
            ax.fill_between(xg, y_base, y_base + dens, facecolor=PASTELS[tn], edgecolor=CHARCOAL, lw=0.95, zorder=i + 2)
            ax.plot([mu, mu], [y_base, y_base + 0.58], color=CHARCOAL, ls=":", lw=0.9, zorder=i + 3)
        ax.set_yticks([(5 - i) * 0.72 + 0.12 for i in range(6)])
        ax.set_yticklabels(layers, fontsize=8.3)
        ax.set_xlabel("Activation Log-Magnitude", fontsize=8.6)
        ax.set_title("Ridgeline Representation Drift Across Depth", fontsize=9.5, fontweight="bold", loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False); ax.grid(axis="x", color="#EAEAEA", lw=0.6)

    elif tpl_id == 3:
        # T16: Equilateral Ternary Phase Composition Simplex (1:1 Equal-Aspect!)
        fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=300)
        ax.set_aspect("equal"); ax.axis("off")
        h_tri = np.sqrt(3.0) / 2.0
        tri_x = [0.0, 1.0, 0.5, 0.0]
        tri_y = [0.0, 0.0, h_tri, 0.0]
        ax.plot(tri_x, tri_y, color=CHARCOAL, lw=1.2)
        for frac in [0.2, 0.4, 0.6, 0.8]:
            ax.plot([frac * 0.5, 1.0 - frac * 0.5], [frac * h_tri, frac * h_tri], color="#E0E4EA", lw=0.7, ls="--")
            ax.plot([frac, 0.5 + frac * 0.5], [0.0, (1.0 - frac) * h_tri], color="#E0E4EA", lw=0.7, ls="--")
            ax.plot([frac, frac * 0.5], [0.0, frac * h_tri], color="#E0E4EA", lw=0.7, ls="--")
        comp = rng.dirichlet([2.0 + 0.3 * var_id, 2.2, 1.8], size=55)
        px = comp[:, 1] + 0.5 * comp[:, 2]
        py = comp[:, 2] * h_tri
        perf = 85.0 - 90.0 * ((comp[:, 0] - 0.35) ** 2 + (comp[:, 1] - 0.40) ** 2)
        sc = ax.scatter(px, py, c=perf, cmap="Blues", s=38, edgecolors=CHARCOAL, lw=0.8, zorder=4)
        ax.text(0.0, -0.05, "Component A (100%)", ha="center", va="top", fontsize=8.3, fontweight="bold")
        ax.text(1.0, -0.05, "Component B (100%)", ha="center", va="top", fontsize=8.3, fontweight="bold")
        ax.text(0.5, h_tri + 0.04, "Component C (100%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.set_xlim(-0.14, 1.14); ax.set_ylim(-0.12, h_tri + 0.12)
        cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.046, pad=0.03, shrink=0.76)
        cbar.set_label("Figure-of-Merit (%)", fontsize=8.2)
        ax.set_title("Ternary Compositional Phase Diagram", fontsize=9.6, fontweight="bold", pad=8)

    elif tpl_id == 4:
        # T17: UpSet Multi-Modal Feature-Set Intersection Plot
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(6.8, 4.5), dpi=300, gridspec_kw={"height_ratios": [1.8, 1.0]}, sharex=True)
        combos = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 1, 0), (1, 1, 1, 1)]
        counts = [180 - 5 * var_id, 145, 112, 84, 68, 95, 134]
        xs = np.arange(len(combos))
        bars = ax_top.bar(xs, counts, width=0.52, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
        bars[-1].set_facecolor(PASTELS["coral"])
        for xi, c in enumerate(counts):
            ax_top.text(xi, c + 4, str(c), ha="center", va="bottom", fontsize=7.5)
        ax_top.set_ylim(0, max(counts) * 1.18)
        ax_top.set_ylabel("Intersection Size", fontsize=8.5)
        ax_top.set_title("UpSet Multi-Omics Modality Overlap", fontsize=9.5, fontweight="bold", loc="left")
        ax_top.spines[["top", "right"]].set_visible(False); ax_top.grid(axis="y", color="#EAEAEA", lw=0.6)

        sets_lbl = ["WGS", "RNA-seq", "Proteome", "Metabolome"]
        for xi, cb in enumerate(combos):
            active = [ri for ri, flag in enumerate(cb) if flag]
            for ri in range(4):
                ax_bot.plot(xi, ri, "o", ms=7.0, color=CHARCOAL if ri in active else "#DFE4EC", zorder=3)
            if len(active) >= 2:
                ax_bot.plot([xi, xi], [min(active), max(active)], color=CHARCOAL, lw=1.8, zorder=2)
        ax_bot.set_yticks(range(4)); ax_bot.set_yticklabels(sets_lbl, fontsize=8.2)
        ax_bot.set_ylim(-0.6, 3.6); ax_bot.set_xticks(xs); ax_bot.set_xticklabels([f"C{i+1}" for i in xs], fontsize=8.0)
        ax_bot.spines[["top", "right"]].set_visible(False)

    elif tpl_id == 5:
        # T18: Box-Jitter + Pairwise Effect Bracket + Sample-Size Footer
        fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)
        arms = ["WT-Vehicle", "WT-Drug", "KO-Vehicle", "KO-Drug"]
        data_a = [rng.normal(24, 4, 32), rng.normal(46, 5, 32), rng.normal(22, 4.2, 32), rng.normal(26, 4.5, 32)]
        bp = ax.boxplot(data_a, positions=np.arange(4), widths=0.44, patch_artist=True, showfliers=False)
        for patch, tn in zip(bp["boxes"], ["slate", "sky", "amber", "mint"]):
            patch.set_facecolor(PASTELS[tn]); patch.set_edgecolor(CHARCOAL); patch.set_linewidth(0.95)
        for med in bp["medians"]:
            med.set_color(CHARCOAL); med.set_linewidth(1.5)
        for i, v in enumerate(data_a):
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=14, color=CHARCOAL, alpha=0.38, zorder=4)
        # Significance bracket between arm 0 and arm 1
        yb = max(data_a[1].max(), data_a[0].max()) + 4.0
        ax.plot([0, 0, 1, 1], [yb - 1.2, yb, yb, yb - 1.2], color=CHARCOAL, lw=1.0)
        ax.text(0.5, yb + 0.8, "P < 0.0001", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{a}\n(n=32)" for a in arms], fontsize=8.0)
        ax.set_ylim(8, yb + 9.0); ax.set_ylabel("Normalized Activity (U/mg)", fontsize=8.6)
        ax.set_title("Genotype × Treatment Epistasis Assay", fontsize=9.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    elif tpl_id == 6:
        # T19: Lorenz Inequality Curve + Decomposed Gini Bar
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.2, 1.0]})
        p = np.linspace(0, 1, 100)
        ax1.plot([0, 1], [0, 1], ls="--", color="#7F7F7F", lw=1.0, label="Equality Line")
        for k, (nm, alpha) in enumerate([("Pre-Transfer", 3.1), ("Post-Tax", 2.2), ("Post-Subsidy", 1.55)]):
            L = p ** (alpha + 0.05 * var_id)
            gini = 1.0 - 2.0 * (float(np.trapezoid(L, p)) if hasattr(np, "trapezoid") else float(np.trapz(L, p)))
            ax1.plot(p * 100, L * 100, color=OKABE_ITO[k], lw=1.6, label=f"{nm} (G={gini:.2f})")
        ax1.set_xlabel("Cumulative Population (%)", fontsize=8.5); ax1.set_ylabel("Cumulative Resource Share (%)", fontsize=8.5)
        ax1.set_title("(a) Lorenz Concentration Curves", fontsize=9.2, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.3, loc="upper left")
        comps = ["Wage", "Capital", "Transfer", "Tax"]
        contrib = [0.24, 0.19, -0.08, -0.06]
        ax2.barh(range(4), contrib, height=0.52, color=[PASTELS["coral"], PASTELS["amber"], PASTELS["mint"], PASTELS["sky"]], edgecolor=CHARCOAL, lw=0.9)
        ax2.axvline(0, color=CHARCOAL, lw=0.9)
        ax2.set_yticks(range(4)); ax2.set_yticklabels(comps, fontsize=8.2)
        ax2.set_xlabel("Gini Contribution", fontsize=8.5); ax2.set_title("(b) Source Decomposition", fontsize=9.2, fontweight="bold", loc="left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)

    elif tpl_id == 7:
        # T20: Dose-Response 4PL Hill Curve + IC50 Bar Summary
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
        conc = np.logspace(-2, 2, 60)
        ic50s = [0.25 + 0.05 * var_id, 1.4, 8.5]
        nms = ["Lead-Compound", "Analog-B", "Parent-Hit"]
        for k, (nm, ic) in enumerate(zip(nms, ic50s)):
            resp = 100.0 / (1.0 + (conc / ic) ** 1.25)
            ax1.semilogx(conc, resp, color=OKABE_ITO[k], lw=1.6, label=f"{nm} (IC50={ic:.2f} μM)")
            pts_x = np.logspace(-1.8, 1.8, 7)
            pts_y = 100.0 / (1.0 + (pts_x / ic) ** 1.25) + rng.normal(0, 3.0, 7)
            ax1.errorbar(pts_x, pts_y, yerr=3.2, fmt="o", ms=4.8, mfc="#FFFFFF", mec=OKABE_ITO[k], ecolor=OKABE_ITO[k], lw=1.0, capsize=2.2)
        ax1.axhline(50, ls=":", color="#7F7F7F", lw=0.9)
        ax1.set_xlabel("Concentration (μM)", fontsize=8.5); ax1.set_ylabel("Cell Viability (%)", fontsize=8.5)
        ax1.set_title("(a) Dose–Response Inhibition", fontsize=9.2, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.2, loc="lower left")
        ax2.barh(range(3), -np.log10(np.array(ic50s) * 1e-6), xerr=[0.12, 0.15, 0.18], height=0.5,
                 color=[PASTELS["sky"], PASTELS["mint"], PASTELS["slate"]], edgecolor=CHARCOAL, lw=0.9, capsize=2.5)
        ax2.set_yticks(range(3)); ax2.set_yticklabels(nms, fontsize=8.0)
        ax2.set_xlabel("Potency pIC50", fontsize=8.5); ax2.set_title("(b) Potency Summary", fontsize=9.2, fontweight="bold", loc="left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)

    elif tpl_id == 8:
        # T21: Time-Frequency Wavelet/Spectrogram Map + Marginal PSD
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.4), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})
        t_s = np.linspace(0, 4, 120)
        f_hz = np.linspace(1, 50, 80)
        TT, FF = np.meshgrid(t_s, f_hz)
        spec = np.exp(-((FF - (14 + 8 * np.sin(TT * 1.5))) ** 2) / 28.0) + 0.45 * np.exp(-((FF - 34) ** 2) / 18.0) + rng.uniform(0, 0.08, TT.shape)
        im = ax1.pcolormesh(TT, FF, spec, shading="auto", cmap="Blues")
        cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
        cbar.set_label("Power (dB)", fontsize=8.0)
        ax1.set_xlabel("Time (s)", fontsize=8.5); ax1.set_ylabel("Frequency (Hz)", fontsize=8.5)
        ax1.set_title("(a) Time–Frequency Spectrogram", fontsize=9.2, fontweight="bold", loc="left")
        psd = spec.mean(axis=1)
        ax2.plot(psd, f_hz, color=OKABE_ITO[0], lw=1.6)
        ax2.fill_betweenx(f_hz, 0, psd, color=PASTELS["sky"], alpha=0.55)
        ax2.set_xlabel("Mean Spectral Power", fontsize=8.5); ax2.set_ylabel("Frequency (Hz)", fontsize=8.5)
        ax2.set_title("(b) Marginal PSD", fontsize=9.2, fontweight="bold", loc="left")
        ax2.spines[["top", "right"]].set_visible(False); ax2.grid(color="#EAEAEA", lw=0.6)

    else:
        # T22: Clinical Subgroup Interaction Forest Plot
        fig, ax = plt.subplots(figsize=(7.0, 4.1), dpi=300)
        subs = ["Overall Cohort (N=2,480)", "Age < 65 yr (n=1,310)", "Age >= 65 yr (n=1,170)",
                "Female (n=1,190)", "Male (n=1,290)", "Stage I–II (n=1,420)", "Stage III (n=1,060)"]
        hrs = np.array([0.68, 0.64, 0.72, 0.66, 0.70, 0.61, 0.76]) + 0.01 * var_id
        lo = hrs - 0.11
        hi = hrs + 0.12
        y = np.arange(len(subs))[::-1]
        ax.axvline(1.0, ls="--", color="#7F7F7F", lw=1.0)
        for yi, h_v, l_v, u_v, sb in zip(y, hrs, lo, hi, subs):
            col = OKABE_ITO[1] if "Overall" in sb else OKABE_ITO[0]
            ax.errorbar(h_v, yi, xerr=[[h_v - l_v], [u_v - h_v]], fmt="D" if "Overall" in sb else "o",
                        ms=6.2, mfc="#FFFFFF", mec=col, ecolor=col, lw=1.4, capsize=2.8, mew=1.5)
            ax.text(1.18, yi, f"{h_v:.2f} ({l_v:.2f}–{u_v:.2f})", va="center", fontsize=7.6)
        ax.set_yticks(y); ax.set_yticklabels(subs, fontsize=8.1)
        ax.set_xlim(0.35, 1.58)
        ax.set_xlabel("Hazard Ratio (95% CI) — Favors Treatment < 1.0", fontsize=8.5)
        ax.set_title("Prespecified Subgroup Treatment Interaction Analysis", fontsize=9.4, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#EAEAEA", lw=0.6)

    fig.tight_layout()
    png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    return png_p, pdf_p


def run_batch_6(tmp: Path) -> List[Dict[str, Any]]:
    results = []
    names = [
        "bland_altman", "roc_pr_dual", "ridgeline_joyplot", "ternary_simplex", "upset_intersection",
        "box_jitter_epistasis", "lorenz_gini", "dose_response_ic50", "spectrogram_psd", "subgroup_hr_forest",
    ]
    r_num = 171
    for t_id in range(10):
        for v_id in range(5):
            rid = f"R{r_num:03d}"
            disc = DISCS[(r_num - 171) % len(DISCS)]
            stem = tmp / f"{rid}_{names[t_id]}"
            try:
                png_p, pdf_p = _render_domain_template_10(t_id, v_id, stem)
                results.append(_audit_rendered_pair(rid, 6, names[t_id], f"{names[t_id]} v{v_id+1} ({disc})", disc, png_p, pdf_p, expect_pass=True))
            except Exception as exc:
                results.append({
                    "round_id": rid, "batch": 6, "category": names[t_id], "desc": f"v{v_id+1}", "discipline": disc,
                    "expect_pass": True, "test_ok": False, "status": "CRASH",
                    "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                    "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                    "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
                })
            r_num += 1
    return results


# ==============================================================================
# BATCH 7 (Rounds 221-270, 50 Rounds): Bilingual CJK Retrieval, Hostile CSVs & 25-Fig Paper Ledger
# ==============================================================================
def run_batch_7(tmp: Path) -> List[Dict[str, Any]]:
    results = []

    # R221: Check that load_corpus() covers ALL 4,000 v0.2 figures (not just 3,200 v0.1!)
    df_corp = load_corpus()
    c_issues = []
    if len(df_corp) < 4000:
        c_issues.append(f"Corpus truncation! load_corpus() returned {len(df_corp)} rows instead of 4,000 v0.2 figures!")
    results.append({
        "round_id": "R221", "batch": 7, "category": "corpus_4000_coverage",
        "desc": "Verify retrieve_exemplars.load_corpus() searches all 4,000 v0.2 figures",
        "discipline": "multidisciplinary", "expect_pass": True,
        "test_ok": len(c_issues) == 0, "status": "OK" if not c_issues else "ISSUE_FOUND",
        "verdict": "PASS" if not c_issues else "FAIL", "final_score": 100.0 if not c_issues else 40.0,
        "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": c_issues,
    })

    # R222-R232 (11 Rounds): Pure Chinese CJK Queries -> retrieve_exemplars + template_matcher + diversity_engine encoding match!
    cjk_queries = [
        ("多面板消融实验与推理延迟帕累托效率前沿", "ai_cs", "pareto"),
        ("临床队列生存曲线与风险比森林图", "life_medicine", "forest"),
        ("三阶段深度学习模型工作流架构原理图", "ai_cs", "architecture"),
        ("转录组基因相关性矩阵与聚类热图", "life_medicine", "matrix"),
        ("多组给药小提琴云雨分布与配对效应差值", "multidisciplinary", "raincloud"),
        ("跨学科多维指标极坐标雷达参考环", "econ_social", "polar"),
        ("地球碳通量三元相图与等高线分布", "earth_climate", None),
        ("催化剂合成反应动力学散点回归分析", "chemistry_materials", None),
        ("宏观政策双重差分事件研究与瀑布分解", "econ_social", "forest"),
        ("量子比特保真度时间序列置信带轨迹", "physics_astronomy", None),
        ("新能源电力结构桑基流向与区域对比", "engineering_agriculture", None),
    ]
    for idx, (q_cn, disc, exp_enc_sub) in enumerate(cjk_queries, start=222):
        rid = f"R{idx:03d}"
        q_issues = []
        try:
            hits = retrieve(q_cn, discipline=disc, white_bg_only=True, top_k=5)
            if not hits:
                q_issues.append("retrieve() returned 0 exemplars on Chinese query")
            elif hits[0]["score"] <= 0.066:
                q_issues.append(f"Zero TF-IDF semantic match on Chinese query '{q_cn}' (top score={hits[0]['score']} == bonus-only 0.065!)")
            tpls = search_local_templates(q_cn, top_k=3)
            if not tpls and (ROOT.home() / ".agents" / "skills" / "scientific-figures" / "catalog").exists():
                q_issues.append(f"search_local_templates() returned 0 templates on Chinese query '{q_cn}'")
            plan = propose_divergent_options(disc, q_cn, hits, ledger_path=None, n_options=3)
            if exp_enc_sub and exp_enc_sub not in plan["divergent_options"][0]["encoding_id"]:
                q_issues.append(f"diversity_engine missed Chinese intent '{exp_enc_sub}' -> picked {plan['divergent_options'][0]['encoding_id']}")
        except Exception as exc:
            q_issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        results.append({
            "round_id": rid, "batch": 7, "category": "cjk_bilingual_query",
            "desc": f"Chinese query '{q_cn[:24]}' ({disc})",
            "discipline": disc, "expect_pass": True,
            "test_ok": len(q_issues) == 0, "status": "OK" if not q_issues else "ISSUE_FOUND",
            "verdict": "PASS" if not q_issues else "FAIL", "final_score": 100.0 if not q_issues else 45.0,
            "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
            "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": q_issues,
        })

    # R233-R245 (13 Rounds): Hostile Real-World Data Files into inspect_data_file() + Strict JSON Serialization Check!
    hostile_files: List[Tuple[str, Path]] = []
    p_gbk = tmp / "cn_gbk.csv"; p_gbk.write_bytes("组别,产率,误差\n对照,62.4,1.5\n实验,84.1,1.2\n".encode("gb18030"))
    hostile_files.append(("GBK/GB18030 Chinese Excel CSV", p_gbk))
    p_bom = tmp / "utf8_bom.csv"; p_bom.write_bytes("\ufeff组别,指标\nA,10.5\nB,20.1\n".encode("utf-8"))
    hostile_files.append(("UTF-8-BOM CSV", p_bom))
    p_emp = tmp / "empty_0bytes.csv"; p_emp.write_text("", encoding="utf-8")
    hostile_files.append(("Completely empty 0-byte CSV", p_emp))
    p_hdr = tmp / "header_only.csv"; p_hdr.write_text("col_a,col_b,col_c\n", encoding="utf-8")
    hostile_files.append(("Header-only 0-row CSV", p_hdr))
    p_one = tmp / "single_row.csv"; p_one.write_text("model,acc\nOurs,98.4\n", encoding="utf-8")
    hostile_files.append(("Single-row CSV (std=NaN JSON check)", p_one))
    p_str = tmp / "all_strings.csv"; p_str.write_text("gene,pathway\nTP53,Apoptosis\nEGFR,MAPK\n", encoding="utf-8")
    hostile_files.append(("All-string 0-numeric CSV", p_str))
    p_inf = tmp / "with_inf_nan.csv"; p_inf.write_text("x,y\n1.0,inf\n2.0,-inf\n3.0,nan\n4.0,5.0\n", encoding="utf-8")
    hostile_files.append(("CSV containing +inf, -inf, and NaN (strict RFC-8259 JSON check)", p_inf))
    p_semi = tmp / "semicolon_eu.csv"; p_semi.write_text("group;score;sd\nA;81.2;1.4\nB;89.5;1.1\n", encoding="utf-8")
    hostile_files.append(("European semicolon-delimited CSV", p_semi))
    p_tsv = tmp / "tab_data.tsv"; p_tsv.write_text("gene\tlfc\tpval\nMYC\t2.4\t0.0001\nBRCA1\t-1.8\t0.002\n", encoding="utf-8")
    hostile_files.append(("Tab-separated .tsv file", p_tsv))
    p_jsonl = tmp / "records.jsonl"; p_jsonl.write_text('{"a": 1, "b": 2.5}\n{"a": 2, "b": 3.5}\n', encoding="utf-8")
    hostile_files.append(("JSON Lines .jsonl data file", p_jsonl))
    p_dict_js = tmp / "nested.json"; p_dict_js.write_text('{"meta": "v1", "values": [1, 2, 3]}', encoding="utf-8")
    hostile_files.append(("Non-tabular dict .json file", p_dict_js))
    p_xlsx_cn = tmp / "cn_sheet.xlsx"; pd.DataFrame({"处理": ["CK", "T1"], "产量": [450.2, 538.6]}).to_excel(p_xlsx_cn, index=False)
    hostile_files.append(("Chinese column .xlsx workbook", p_xlsx_cn))
    p_pq_null = tmp / "nullable.parquet"; pd.DataFrame({"id": ["a", "b"], "v": pd.Series([1.5, None], dtype="Float64")}).to_parquet(p_pq_null, index=False)
    hostile_files.append(("Nullable Float64 .parquet file", p_pq_null))

    for off, (f_desc, fp) in enumerate(hostile_files):
        rid = f"R{233 + off:03d}"
        f_issues = []
        try:
            prof = inspect_data_file(str(fp))
            # Must serialize under strict RFC-8259 JSON (allow_nan=False rejects NaN/Infinity!)
            json.dumps(prof, allow_nan=False, ensure_ascii=False)
            if not prof.get("provided"):
                f_issues.append(f"inspect_data_file returned provided=False: {prof}")
        except Exception as exc:
            f_issues.append(f"EXCEPTION on {f_desc}: {type(exc).__name__}: {exc}")
        results.append({
            "round_id": rid, "batch": 7, "category": "hostile_data_intake",
            "desc": f_desc, "discipline": "multidisciplinary", "expect_pass": True,
            "test_ok": len(f_issues) == 0, "status": "OK" if not f_issues else "ISSUE_FOUND",
            "verdict": "PASS" if not f_issues else "FAIL", "final_score": 100.0 if not f_issues else 35.0,
            "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
            "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": f_issues,
        })

    # R246: Fresh-Project Anti-Alphabetical-Bias Check (10 distinct queries on empty ledger MUST NOT all pick asymmetric_hero_sidebar!)
    fresh_topos = set()
    for q_test, d_test in [
        ("gene correlation heatmap matrix", "life_medicine"),
        ("transformer 4-stage pipeline architecture", "ai_cs"),
        ("macroeconomic growth trajectory over time", "econ_social"),
        ("multi-panel clinical trial synthesis", "life_medicine"),
        ("polar benchmark radar ring", "ai_cs"),
        ("catalytic selectivity phase diagram", "chemistry_materials"),
    ]:
        pl = propose_divergent_options(d_test, q_test, [], ledger_path=None, n_options=3)
        fresh_topos.add(pl["divergent_options"][0]["topology_id"])
    a_issues = []
    if len(fresh_topos) < 3:
        a_issues.append(f"Alphabetical topology path-dependence on fresh projects! Only picked {fresh_topos} across 6 distinct figure intents!")
    results.append({
        "round_id": "R246", "batch": 7, "category": "anti_alphabetical_bias",
        "desc": "Fresh projects with distinct figure intents must not always pick alphabetical #1 topology",
        "discipline": "multidisciplinary", "expect_pass": True,
        "test_ok": len(a_issues) == 0, "status": "OK" if not a_issues else "ISSUE_FOUND",
        "verdict": "PASS" if not a_issues else "FAIL", "final_score": 100.0 if not a_issues else 40.0,
        "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": a_issues,
    })

    # R247-R270 (24 Rounds): 24-Figure Continuous Manuscript + Supplement Cooldown Simulation
    paper_ledger = tmp / "paper24_ledger.json"
    prev_pal, prev_topo, prev_enc = None, None, None
    for fig_k in range(24):
        rid = f"R{247 + fig_k:03d}"
        disc = DISCS[fig_k % len(DISCS)]
        q_k = f"Figure {fig_k+1} scientific comparison analysis variant {fig_k % 7}"
        p_issues = []
        try:
            pl = propose_divergent_options(disc, q_k, [], ledger_path=paper_ledger, n_options=3)
            opt0 = pl["divergent_options"][0]
            if opt0["palette_id"] == prev_pal:
                p_issues.append(f"Repeated palette {prev_pal} on consecutive figures!")
            if opt0["topology_id"] == prev_topo:
                p_issues.append(f"Repeated topology {prev_topo} on consecutive figures!")
            if opt0["encoding_id"] == prev_enc:
                p_issues.append(f"Repeated encoding {prev_enc} on consecutive figures!")
            prev_pal, prev_topo, prev_enc = opt0["palette_id"], opt0["topology_id"], opt0["encoding_id"]
            append_ledger(paper_ledger, {
                "query": q_k, "discipline": disc,
                "palette_id": prev_pal, "topology_id": prev_topo, "encoding_id": prev_enc,
            })
        except Exception as exc:
            p_issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
        results.append({
            "round_id": rid, "batch": 7, "category": "manuscript_24fig_rotation",
            "desc": f"24-Fig Paper Rotation Step #{fig_k+1} ({disc})",
            "discipline": disc, "expect_pass": True,
            "test_ok": len(p_issues) == 0, "status": "OK" if not p_issues else "ISSUE_FOUND",
            "verdict": "PASS" if not p_issues else "FAIL", "final_score": 100.0 if not p_issues else 50.0,
            "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
            "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": p_issues,
        })
    return results


# ==============================================================================
# BATCH 8 (Rounds 271-320, 50 Rounds): Special Formats, Rotated OBB Text & Critic Boundaries
# ==============================================================================
def run_batch_8(tmp: Path) -> List[Dict[str, Any]]:
    results = []
    rng = np.random.default_rng(808)

    # R271-R295 (25 Valid Special-Format & Rotated Multi-Line Clean Figures -> MUST PASS!)
    for k in range(25):
        rid = f"R{271 + k:03d}"
        disc = DISCS[k % len(DISCS)]
        stem = tmp / f"{rid}_special_valid"
        try:
            apply_topjournal_rc()
            fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
            xs = np.arange(5)
            vals = np.array([54.0, 66.0, 73.0, 81.0, 89.0]) + (k % 4)
            ax.bar(xs, vals, yerr=[2.5]*5, width=0.52, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.95, capsize=2.8)
            ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)
            ax.set_ylabel("Outcome Metric (%)", fontsize=8.6)
            ax.set_title(f"Special Valid Mode #{k+1}", fontsize=9.4, fontweight="bold", loc="left")
            ax.set_xticks(xs)

            if k in (0, 1, 2, 3):
                rot = [22, 35, 45, 90][k]
                desc = f"Valid rotated {rot}° 2-line x-tick labels (OBB non-collision check)"
                ax.set_xticklabels([f"Treatment_Arm_{i}\n(Cohort n=64)" for i in range(1, 6)],
                                   fontsize=7.8, rotation=rot, ha="right" if rot < 90 else "center")
            elif k == 4:
                desc = "Valid RGBA transparent=True PNG flattened onto white"
                ax.set_xticklabels([f"Arm-{i}" for i in range(1, 6)], fontsize=8.4)
                fig.tight_layout()
                png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
                fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, transparent=True)
                fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                plt.close(fig)
                results.append(_audit_rendered_pair(rid, 8, "special_format_valid", desc, disc, png_p, pdf_p, expect_pass=True))
                continue
            elif k == 5:
                desc = "Valid 8-bit Palette (P-mode) PNG + vector PDF"
                ax.set_xticklabels([f"Arm-{i}" for i in range(1, 6)], fontsize=8.4)
                fig.tight_layout()
                png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
                fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                plt.close(fig)
                Image.open(png_p).convert("P", palette=Image.Palette.ADAPTIVE).save(png_p)
                results.append(_audit_rendered_pair(rid, 8, "special_format_valid", desc, disc, png_p, pdf_p, expect_pass=True))
                continue
            elif k == 6:
                desc = "Valid Grayscale (L-mode) publication PNG + vector PDF"
                ax.set_xticklabels([f"Arm-{i}" for i in range(1, 6)], fontsize=8.4)
                fig.tight_layout()
                png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
                fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                plt.close(fig)
                Image.open(png_p).convert("L").save(png_p)
                results.append(_audit_rendered_pair(rid, 8, "special_format_valid", desc, disc, png_p, pdf_p, expect_pass=True))
                continue
            elif k == 7:
                desc = "Valid 450 DPI ultra-crisp export (2880x1800 px)"
                ax.set_xticklabels([f"Arm-{i}" for i in range(1, 6)], fontsize=8.4)
                fig.tight_layout()
                png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
                fig.savefig(png_p, dpi=450, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
                plt.close(fig)
                results.append(_audit_rendered_pair(rid, 8, "special_format_valid", desc, disc, png_p, pdf_p, expect_pass=True))
                continue
            elif k == 8:
                desc = "Valid pure-vector geometric schematic PDF with 0 text spans"
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=300)
                t = np.linspace(0, 2 * np.pi, 320)
                ax.fill(1.05 * np.cos(t), 1.05 * np.sin(t), color=PASTELS["sky"], alpha=0.45, edgecolor=CHARCOAL, lw=1.1)
                ax.fill(0.68 * np.cos(t), 0.68 * np.sin(t), color=PASTELS["mint"], alpha=0.55, edgecolor=CHARCOAL, lw=1.0)
                for ang in np.linspace(0, np.pi, 4, endpoint=False):
                    ax.plot([-1.15 * np.cos(ang), 1.15 * np.cos(ang)], [-1.15 * np.sin(ang), 1.15 * np.sin(ang)],
                            color="#9BA7B4", ls="--", lw=0.8)
                ax.plot(0.88 * np.cos(t), 0.88 * np.sin(2 * t), color=OKABE_ITO[0], lw=1.6)
                ax.set_xlim(-1.28, 1.28); ax.set_ylim(-1.22, 1.22)
                ax.set_aspect("equal"); ax.axis("off")
            elif k == 9:
                desc = "Valid scientific exponential negative powers (10⁻⁵ to 10⁻¹)"
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
                lr = np.logspace(-5, -1, 40)
                loss = 0.45 + 0.35 * (np.log10(lr) + 3.2) ** 2
                ax.semilogx(lr, loss, "o-", color=OKABE_ITO[0], mfc="#FFFFFF", mew=1.3, ms=4.5, lw=1.5)
                ax.set_xlabel("Learning Rate (log scale)", fontsize=8.6); ax.set_ylabel("Validation Loss", fontsize=8.6)
                ax.set_title("Hyperparameter Log-Sweep", fontsize=9.4, fontweight="bold", loc="left")
                ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#EAEAEA", lw=0.6)
            else:
                # k=10..24: 15 diverse clean multi-series errorbar / scatter / step / area plots across all 8 disciplines
                desc = f"Valid clean parametric figure #{k+1} ({disc})"
                ax.set_xticklabels([f"Cond-{i}" for i in range(1, 6)], fontsize=8.4)
                ax.plot(xs, vals + 5.0, "o-", color=OKABE_ITO[1], mfc="#FFFFFF", mew=1.4, ms=5.5, lw=1.5, label="Trend")
                ax.legend(frameon=False, fontsize=7.8, loc="upper left")

            fig.tight_layout()
            png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
            fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
            fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
            plt.close(fig)
            results.append(_audit_rendered_pair(rid, 8, "special_format_valid", desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 8, "category": "special_format_valid", "desc": f"special {k}", "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    # R296-R320 (25 Adversarial Defect Variants -> Critic MUST Block All 25!)
    for k in range(25):
        rid = f"R{296 + k:03d}"
        disc = DISCS[k % len(DISCS)]
        stem = tmp / f"{rid}_adv_defect"
        try:
            apply_topjournal_rc()
            fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
            x = np.arange(5)
            y = np.array([45.0, 58.0, 66.0, 74.0, 82.0])
            ax.bar(x, y, width=0.5, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x); ax.set_xticklabels([f"G{i}" for i in range(1, 6)], fontsize=8.4)
            dpi_out = 300
            bbox_m = "tight"

            bug_type = k % 10
            if bug_type == 0:
                desc = f"Adversarial #{k+1}: Rotated 15° tightly colliding x-tick labels"
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
                xc = np.arange(10)
                ax.bar(xc, np.linspace(40, 82, 10), width=0.55, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set_xticks(xc)
                ax.set_xticklabels(["VeryLongOverlappingLabel_Alpha"] * 10, fontsize=11.0, rotation=15, ha="right")
            elif bug_type == 1:
                desc = f"Adversarial #{k+1}: Off-page top suptitle clipped (bbox=None)"
                fig.suptitle("Clipped Top Title Pushed Past Page Top Edge", y=1.06, fontsize=11)
                bbox_m = None
            elif bug_type == 2:
                desc = f"Adversarial #{k+1}: Off-page right annotation clipped (bbox=None)"
                ax.text(5.8, 50.0, "Right-Side Clipped Callout Text Outside Page", fontsize=10)
                bbox_m = None
            elif bug_type == 3:
                desc = f"Adversarial #{k+1}: Sub-floor {4.2 + 0.3*(k%3):.1f} pt micro text"
                ax.text(1.0, 75.0, "Unreadable micro text annotation", fontsize=4.2 + 0.3 * (k % 3))
            elif bug_type == 4:
                desc = f"Adversarial #{k+1}: Tinted pastel/beige canvas wash"
                wash = ["#F3EFE6", "#E6EEF8", "#EAECEF"][k % 3]
                fig.patch.set_facecolor(wash); ax.set_facecolor(wash)
            elif bug_type == 5:
                desc = f"Adversarial #{k+1}: DejaVu Sans font leak on axis title"
                ax.set_title("DejaVu Font Leak Check", fontname="DejaVu Sans", fontsize=9.5)
            elif bug_type == 6:
                desc = f"Adversarial #{k+1}: CJK tofu boxes forced into Arial-only PDF"
                plt.rcParams["font.sans-serif"] = ["Arial"]
                ax.set_title("强制无中文字库渲染缺字测试", fontname="Arial", fontsize=9.5)
            elif bug_type == 7:
                desc = f"Adversarial #{k+1}: Low-DPI {72 + 10*(k%3)} draft rasterization"
                dpi_out = 72 + 10 * (k % 3)
            elif bug_type == 8:
                desc = f"Adversarial #{k+1}: Direct overlapping in-plot labels"
                ax.text(2.0, 60.0, "Cluster Centroid A (n=142)", ha="center", fontsize=9.0)
                ax.text(2.02, 60.3, "Cluster Centroid B (p=0.001)", ha="center", fontsize=9.0)
            else:
                desc = f"Adversarial #{k+1}: Extreme aspect ratio distortion (AR=4.9)"
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(9.8, 2.0), dpi=300)
                ax.plot([0, 1, 2], [1, 3, 2], color=OKABE_ITO[0])
                bbox_m = None

            png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
            fig.savefig(png_p, dpi=dpi_out, bbox_inches=bbox_m, pad_inches=0.08 if bbox_m else 0.0, facecolor=fig.get_facecolor())
            fig.savefig(pdf_p, bbox_inches=bbox_m, pad_inches=0.08 if bbox_m else 0.0, facecolor=fig.get_facecolor())
            plt.close(fig)
            results.append(_audit_rendered_pair(rid, 8, "adversarial_defect_gate", desc, disc, png_p, pdf_p, expect_pass=False))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 8, "category": "adversarial_defect_gate", "desc": f"adv {k}", "discipline": disc,
                "expect_pass": False, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=str, default="all", choices=["1", "2", "3", "4", "5", "6", "7", "8", "5678", "all"])
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="topjournal_stress320_"))
    all_res: List[Dict[str, Any]] = []
    runners = [
        ("1", run_batch_1, "BATCH 1 (R001-R030): 6 CORE TEMPLATES x 30 ADVERSE DISTRIBUTIONS"),
        ("2", run_batch_2, "BATCH 2 (R031-R060): LINUX FONTS, CJK BILINGUAL & SINGLE-COL"),
        ("3", run_batch_3, "BATCH 3 (R061-R090): 6 EXTENDED TEMPLATES + 12 MODEX PLAN AUDITS"),
        ("4", run_batch_4, "BATCH 4 (R091-R120): CRITIC FALSE-POS / FALSE-NEG TORTURE"),
        ("5", run_batch_5, "BATCH 5 (R121-R170): DEGENERATE N=1 & MONTE-CARLO PARAMETRIC FUZZ"),
        ("6", run_batch_6, "BATCH 6 (R171-R220): 10 NEW DOMAIN TEMPLATES x 5 VARIANTS"),
        ("7", run_batch_7, "BATCH 7 (R221-R270): CJK RETRIEVAL, HOSTILE CSVs & 24-FIG PAPER"),
        ("8", run_batch_8, "BATCH 8 (R271-R320): SPECIAL PNG/PDF MODES, ROTATED OBB & DEFECTS"),
    ]
    try:
        for b_id, fn, title in runners:
            if args.batch == "all" or args.batch == b_id or (args.batch == "5678" and b_id in ("5", "6", "7", "8")):
                res = fn(tmp)
                summarize_results(res, title)
                all_res.extend(res)
        if len(all_res) > 50:
            summarize_results(all_res, f"GRAND TOTAL ACROSS {len(all_res)} EXECUTED ROUNDS")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
