"""120-Round Multi-Batch Adversarial Audit & Stress Harness for topjournal-fig-workflow.

Runs in 4 batches of 30 rounds each (= 120 rounds total) across diverse data distributions,
user constraints (single/double column, CJK Chinese, math/Greek Unicode, Linux font fallback),
12 chart templates (6 core + 6 extended scientific templates), `modex_loop plan` multi-format
inputs, and adversarial Critic false-positive / false-negative torture cases.

Also inspects generated vector PDFs via PyMuPDF for unmapped tofu glyphs (.notdef / CID 0 /
missing font coverage) that standard PNG inspection misses!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import pymupdf

from critic.deterministic_audit import _get_ttf_cmap
from critic.score_figure import evaluate_figure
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
from workflow.diversity_engine import append_ledger, load_ledger, mmr_select_exemplars, propose_divergent_options
from workflow.modex_loop import inspect_data_file

ROOT = Path(__file__).resolve().parents[1]


def detect_pdf_tofu_or_missing_glyphs(pdf_path: Path) -> Dict[str, Any]:
    """Detect missing/unmapped tofu glyphs in a Matplotlib-exported Type-42 PDF.

    Checks two independent signals:
      1. Embedded font binary stream / ToUnicode & glyph widths via PyMuPDF: characters rendered
         as replacement char U+FFFD or unprintable boxes, or characters missing from the
         resolved TTF font's cmap table!
      2. Exact TTF cmap verification against the actual font family selected in rcParams / PDF spans!
    """
    if not pdf_path.exists():
        return {"checked": False, "tofu_count": 0, "tofu_samples": []}

    doc = pymupdf.open(str(pdf_path))
    tofu_samples: List[str] = []
    fonts_seen: List[str] = []
    try:
        for page in doc:
            for f in page.get_fonts(full=True):
                if len(f) > 3 and f[3]:
                    fonts_seen.append(str(f[3]))
            blocks = page.get_text("dict").get("blocks", [])
            for blk in blocks:
                for line in blk.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text") or ""
                        f_name = str(sp.get("font") or "")
                        f_low = f_name.lower()
                        is_math_pua = ("nonunicode" in f_low) or ("cmsy" in f_low) or ("cmmi" in f_low) or ("cmex" in f_low)
                        cmap = _get_ttf_cmap(f_name) if f_name else None
                        for ch in txt:
                            if ch.isspace():
                                continue
                            cp = ord(ch)
                            if is_math_pua and 0xE000 <= cp <= 0xF8FF:
                                continue
                            if cp == 0xFFFD:
                                tofu_samples.append(f"U+FFFD in '{txt[:20]}' ({f_name})")
                            elif cmap is not None and cp > 127 and cp not in cmap:
                                tofu_samples.append(f"'{ch}' (U+{cp:04X}) missing in {f_name}")
    finally:
        doc.close()

    dedup = list(dict.fromkeys(tofu_samples))
    return {
        "checked": True,
        "pdf_fonts": sorted(set(fonts_seen)),
        "tofu_count": len(dedup),
        "tofu_samples": dedup[:8],
    }


def _audit_rendered_pair(
    round_id: str,
    batch_num: int,
    category: str,
    desc: str,
    discipline: str,
    png_p: Path,
    pdf_p: Path,
    expect_pass: bool = True,
) -> Dict[str, Any]:
    rep = evaluate_figure(png_p, discipline=discipline, pdf_path=pdf_p)
    tofu = detect_pdf_tofu_or_missing_glyphs(pdf_p)
    col = rep["deterministic"]["pdf_typography"].get("text_collision_count", 0)
    clip = rep["deterministic"]["pdf_typography"].get("page_edge_clipped_count", 0)
    deja = rep["deterministic"]["pdf_typography"].get("has_dejavu_fallback", False)
    nc = rep["neural_pixel_critic"]["neural_overall_score"] if rep["neural_pixel_critic"] else -1.0
    n_cls = rep["neural_pixel_critic"]["predicted_class"] if rep["neural_pixel_critic"] else "none"

    has_tofu = tofu["tofu_count"] > 0
    if expect_pass:
        ok = (rep["verdict"] == "PASS") and (not has_tofu)
    else:
        # Strict requirement: Critic ITSELF must block every intentionally defective torture case (verdict != PASS)
        ok = rep["verdict"] != "PASS"

    issues = []
    if expect_pass and rep["verdict"] != "PASS":
        issues.append(f"verdict={rep['verdict']} (final={rep['final_score']}, L1={rep['deterministic']['overall_score']}, L2={nc} [{n_cls}])")
        for d in rep["deterministic"]["defects"]:
            issues.append(f"L1_{d['severity']}:{d['axis']} -> {d['issue'][:90]}")
    if expect_pass and has_tofu:
        issues.append(f"TOFU_GLYPHS({tofu['tofu_count']}): {tofu['tofu_samples'][:3]}")
    if (not expect_pass) and rep["verdict"] == "PASS" and not has_tofu:
        issues.append(f"FALSE_PASS on defective plot! final={rep['final_score']} (L1={rep['deterministic']['overall_score']}, L2={nc})")

    return {
        "round_id": round_id,
        "batch": batch_num,
        "category": category,
        "desc": desc,
        "discipline": discipline,
        "expect_pass": expect_pass,
        "test_ok": ok,
        "status": "OK" if ok else "ISSUE_FOUND",
        "verdict": rep["verdict"],
        "final_score": rep["final_score"],
        "l1_score": rep["deterministic"]["overall_score"],
        "l2_score": nc,
        "l2_class": n_cls,
        "pdf_collisions": col,
        "pdf_clipped": clip,
        "dejavu": deja,
        "tofu_count": tofu["tofu_count"],
        "tofu_samples": tofu["tofu_samples"][:4],
        "issues": issues,
    }


# ==============================================================================
# BATCH 1 (Rounds 001-030): 6 Core Templates x 30 Adverse Data Distributions
# ==============================================================================
def run_batch_1(tmp: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(101)
    cases: List[Tuple[str, str, str, str, Callable[[Path], Tuple[Path, Path]]]] = [
        # Raincloud (R001-R005)
        ("R001", "raincloud", "Skewed log-normal biomarker (5 groups, n=180)", "life_medicine",
         lambda s: plot_raincloud_paired_delta(["Ctrl", "Dose-1", "Dose-2", "Dose-3", "Combo"],
                                               [rng.lognormal(2.0 + 0.18 * i, 0.45, 180) for i in range(5)],
                                               "Serum Cytokine (pg/mL)", "Skewed Biomarker Response", s)),
        ("R002", "raincloud", "Tiny sample size n=3 per group", "econ_social",
         lambda s: plot_raincloud_paired_delta(["Pre", "Post", "Follow-up"],
                                               [np.array([12.1, 14.3, 13.0]), np.array([18.4, 19.2, 17.8]), np.array([17.5, 18.9, 18.1])],
                                               "Policy Index", "Small-N Pilot Trial", s)),
        ("R003", "raincloud", "Zero-variance constant baseline group ([50,50,50,50])", "engineering_agriculture",
         lambda s: plot_raincloud_paired_delta(["Fixed Spec", "Adaptive A", "Adaptive B"],
                                               [np.full(25, 50.0), rng.normal(58.4, 3.1, 25), rng.normal(63.2, 2.8, 25)],
                                               "Yield Efficiency (%)", "Constant Baseline vs Adaptive", s)),
        ("R004", "raincloud", "Negative values + 20-sigma extreme outlier", "physics_astronomy",
         lambda s: plot_raincloud_paired_delta(["Mode A", "Mode B", "Mode C"],
                                               [rng.normal(-15.0, 4.0, 50), np.append(rng.normal(-8.0, 3.5, 49), [75.0]), rng.normal(-3.2, 2.9, 50)],
                                               "Phase Shift (mrad)", "Cryogenic Detuning Distribution", s)),
        ("R005", "raincloud", "8 groups + unbalanced n + NaNs inside array", "earth_climate",
         lambda s: plot_raincloud_paired_delta([f"Basin-{i}" for i in range(1, 9)],
                                               [np.append(rng.normal(30 + i * 3, 5.0, 15 + i * 8), [np.nan, np.nan]) for i in range(8)],
                                               "Runoff Anomaly (mm/yr)", "Multi-Basin Hydrological Spread", s)),

        # Pareto (R006-R010) — Muse's 74.0 FAIL hot zone!
        ("R006", "pareto", "Scattered 8 models across 4 orders of magnitude (0.002-45s)", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(
             ["Rule-Tiny", "MLP-48d", "MobileViT", "ResNet-50", "ViT-B/16", "SigLIP-400M", "Qwen3-VL-4B", "VLM-72B"],
             [0.002, 0.012, 0.045, 0.09, 0.25, 0.42, 1.85, 45.0],
             [71.2, 88.4, 86.1, 89.5, 92.0, 96.8, 97.4, 97.9],
             [0.5, 1.0, 3.5, 8.0, 14.0, 22.0, 30.0, 65.0],
             ["CPU", "CPU", "Edge", "GPU", "GPU", "GPU", "VLM", "VLM"],
             "Latency (s)", "AUROC (%)", "Scattered 4-Magnitude Pareto", s)),
        ("R007", "pareto", "Zero & negative cost values + tied costs", "engineering_agriculture",
         lambda s: plot_pareto_efficiency_frontier(
             ["Zero-Overhead", "Base-A", "Base-B", "Opt-1", "Opt-2"],
             [0.0, 1.5, 1.5, 4.2, 9.8],
             [62.0, 74.5, 78.2, 88.1, 91.0],
             [1.0, 2.0, 2.5, 4.0, 6.0],
             ["Passive", "Active", "Active", "Hybrid", "Hybrid"],
             "Extra Power (W)", "Recovery (%)", "Zero-Cost Edge Pareto", s)),
        ("R008", "pareto", "10 tightly clustered models (annotation collision stress)", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(
             [f"Model-v{i}" for i in range(1, 11)],
             [1.05, 1.10, 1.12, 1.18, 1.22, 1.25, 1.31, 1.35, 1.40, 1.48],
             [90.1, 90.4, 90.2, 90.9, 91.1, 90.8, 91.5, 91.7, 91.6, 92.0],
             [4.0] * 10,
             ["Transformer"] * 5 + ["SSM"] * 5,
             "Latency (ms)", "Top-1 Acc (%)", "Tightly Clustered Ablation", s)),
        ("R009", "pareto", "Sparse 4-point Pareto audited under life_medicine square DNA", "life_medicine",
         lambda s: plot_pareto_efficiency_frontier(
             ["Assay-A", "Assay-B", "Panel-C", "Seq-D"],
             [15.0, 45.0, 180.0, 950.0],
             [76.0, 88.5, 94.2, 96.1],
             [2.0, 4.0, 8.0, 16.0],
             ["Rapid", "Rapid", "Targeted", "WGS"],
             "Turnaround Time (min)", "Sensitivity (%)", "Diagnostic Assay Trade-off", s)),
        ("R010", "pareto", "Extreme marker sizes [100..1500] + single family", "chemistry_materials",
         lambda s: plot_pareto_efficiency_frontier(
             ["Cat-Ni", "Cat-Co", "Cat-Fe", "Cat-Pt", "Cat-Ru", "Cat-Ir"],
             [12.0, 28.0, 9.5, 420.0, 190.0, 510.0],
             [68.0, 79.0, 64.0, 95.5, 91.2, 96.8],
             [120.0, 300.0, 90.0, 1100.0, 650.0, 1500.0],
             ["Catalyst"] * 6,
             "Precursor Cost ($/kg)", "Faradaic Efficiency (%)", "Electrocatalyst Cost Frontier", s)),

        # Polar DNA (R011-R015) — Muse's top-thumbnail [0,100] clipping hot zone!
        ("R011", "polar", "Unnormalized [0, 100] percentage inputs (clipping test)", "multidisciplinary",
         lambda s: plot_polar_dna_reference_ring(
             ["Accuracy", "Calibration", "Robustness", "Data Eff.", "Speed", "Interpretability"],
             [62.0, 55.0, 48.0, 50.0, 60.0, 45.0],
             [82.0, 78.0, 74.0, 75.0, 85.0, 72.0],
             {"Ours-V2": [94.5, 89.2, 86.0, 88.4, 91.0, 84.5], "Baseline": [70.2, 61.5, 52.0, 58.0, 74.0, 51.0]},
             "Percentage-Scale [0-100] Polar Ring", s)),
        ("R012", "polar", "Mixed raw scales (values up to 350.0)", "earth_climate",
         lambda s: plot_polar_dna_reference_ring(
             ["AR x50", "Journals x5", "Multi %", "Sat x300", "White %"],
             [55.0, 25.0, 20.0, 35.0, 62.0],
             [95.0, 45.0, 48.0, 52.0, 75.0],
             {"Earth": [68.0, 50.0, 29.0, 48.0, 68.0], "Physics": [72.5, 30.0, 43.0, 45.0, 69.3]},
             "Mixed Raw Units Polar Profile", s)),
        ("R013", "polar", "8 radial axes + 4 series simultaneously", "life_medicine",
         lambda s: plot_polar_dna_reference_ring(
             ["AUROC", "AUPRC", "F1", "Sens", "Spec", "PPV", "NPV", "Calib"],
             [0.70] * 8, [0.88] * 8,
             {f"Cohort-{c}": np.clip(rng.normal(0.83, 0.08, 8), 0.4, 0.99).tolist() for c in ["UKB", "MIMIC", "eICU", "External"]},
             "Multi-Cohort 8-Metric Clinical Validation", s)),
        ("R014", "polar", "Minimum 3 radial axes + negative values", "econ_social",
         lambda s: plot_polar_dna_reference_ring(
             ["Growth", "Stability", "Equity"],
             [-0.2, 0.1, 0.0], [0.5, 0.7, 0.6],
             {"Regime A": [0.45, 0.62, -0.10], "Regime B": [0.15, 0.35, 0.55]},
             "Tri-Axis Macroeconomic Trade-off", s)),
        ("R015", "polar", "10 radial axes with 16-char labels", "ai_cs",
         lambda s: plot_polar_dna_reference_ring(
             [f"Benchmark-Task-{i:02d}" for i in range(1, 11)],
             [0.45] * 10, [0.75] * 10,
             {"Foundation-XL": np.linspace(0.65, 0.92, 10).tolist(), "Distilled-4B": np.linspace(0.58, 0.86, 10).tolist()},
             "10-Axis Multi-Task Capability Ring", s)),

        # Split-Triangle Matrix (R016-R020)
        ("R016", "matrix", "12x12 high-dimensional correlation matrix", "life_medicine",
         lambda s: (lambda m: plot_split_triangle_dual_matrix(
             [f"Gene_{i:02d}" for i in range(1, 13)], m, np.abs(m) * 0.01, "12x12 Transcriptomic Co-Expression", s
         ))(np.corrcoef(rng.normal(size=(12, 80))))),
        ("R017", "matrix", "Tiny 3x3 correlation matrix", "econ_social",
         lambda s: plot_split_triangle_dual_matrix(
             ["GDP", "CPI", "Unemp"], np.array([[1.0, 0.42, -0.68], [0.42, 1.0, -0.21], [-0.68, -0.21, 1.0]]),
             np.array([[0.0, 0.008, 0.0002], [0.008, 0.0, 0.15], [0.0002, 0.15, 0.0]]), "3x3 Macro Matrix", s)),
        ("R018", "matrix", "Matrix with NaNs and exact +/-1.0 entries", "chemistry_materials",
         lambda s: plot_split_triangle_dual_matrix(
             ["dG", "E_ads", "d_band", "CN", "Strain"],
             np.array([[1.0, -1.0, 0.72, np.nan, -0.45], [-1.0, 1.0, -0.72, 0.31, 0.45],
                       [0.72, -0.72, 1.0, 0.12, -0.88], [np.nan, 0.31, 0.12, 1.0, 0.05], [-0.45, 0.45, -0.88, 0.05, 1.0]]),
             None, "Descriptor Collinearity with Missing Pairs", s)),
        ("R019", "matrix", "9x9 matrix with 14-char diagonal labels (box overflow stress)", "ai_cs",
         lambda s: (lambda m: plot_split_triangle_dual_matrix(
             ["Embed_Dim", "Attn_Heads", "Context_Len", "Throughput", "Mem_Peak_GB", "ZeroShot_AUC", "Calib_ECE", "Latency_P95", "Energy_Wh"],
             m, np.where(np.abs(m) > 0.3, 0.002, 0.2), "9x9 Scaling Law Correlation Matrix", s
         ))(np.corrcoef(rng.normal(size=(9, 60))))),
        ("R020", "matrix", "6x6 near-zero noise matrix (pval=None)", "physics_astronomy",
         lambda s: plot_split_triangle_dual_matrix(
             [f"Ch-{i}" for i in range(1, 7)], np.eye(6) + rng.uniform(-0.06, 0.06, (6, 6)) * (1 - np.eye(6)),
             None, "Detector Cross-Talk Null Matrix", s)),

        # 1:1 Stage Architecture (R021-R025)
        ("R021", "architecture", "Minimal 2-stage x 1-node schematic", "ai_cs",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) Encoder", "nodes": [{"title": "Frozen ViT", "detail": "384px · fp16", "tone": "sky"}]},
              {"header": "(b) Head", "nodes": [{"title": "Linear Probe", "detail": "7-way Softmax", "tone": "mint"}]}],
             [("Backbone", "sky"), ("Classifier", "mint")], "Minimal Two-Stage Probe", s)),
        ("R022", "architecture", "Wide 5-stage x 3-node pipeline + 6 legend items", "engineering_agriculture",
         lambda s: plot_nature_stage_architecture(
             [{"header": f"({chr(97+i)}) Stage {i+1}", "nodes": [
                 {"title": f"Module {i+1}.{j+1}", "detail": f"Tensor {32*(j+1)}d · ReLU", "tone": ["sky", "lavender", "mint"][j]}
                 for j in range(3)]} for i in range(5)],
             [("Sensing", "sky"), ("Encoding", "lavender"), ("Control", "mint"), ("Audit", "amber"), ("Alert", "coral"), ("Archive", "slate")],
             "End-to-End 5-Stage Cyber-Physical Architecture", s)),
        ("R023", "architecture", "Asymmetric node counts (1 -> 4 -> 2)", "multidisciplinary",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) Input", "nodes": [{"title": "Raw Cohort", "detail": "N = 14,200", "tone": "slate"}]},
              {"header": "(b) Parallel Omics", "nodes": [
                  {"title": "Genomics", "detail": "WGS Variants", "tone": "sky"},
                  {"title": "Proteomics", "detail": "Olink 3k", "tone": "lavender"},
                  {"title": "Metabolomics", "detail": "LC-MS/MS", "tone": "mint"},
                  {"title": "Clinical EHR", "detail": "ICD-10 Longitudinal", "tone": "amber"}]},
              {"header": "(c) Decision", "nodes": [
                  {"title": "Risk Score", "detail": "Calibrated HR", "tone": "coral"},
                  {"title": "Subtyping", "detail": "4 Clusters", "tone": "sky"}]}],
             [("Cohort", "slate"), ("Omics", "sky"), ("Clinical", "amber"), ("Endpoint", "coral")],
             "Asymmetric Multi-Omics Integration Workflow", s)),
        ("R024", "architecture", "Long node title (30 chars) & detail (42 chars) box overflow stress", "life_medicine",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) Preprocessing & QC", "nodes": [
                 {"title": "Automated Artifact Rejection & Filtering", "detail": "Bandpass 0.5-45 Hz + ICA Ocular Subtraction", "tone": "sky"},
                 {"title": "Spatial Surface Laplacian Referencing", "detail": "64-Channel Spherical Spline Interpolation", "tone": "lavender"}]},
              {"header": "(b) Decoding & Calibration", "nodes": [
                 {"title": "Riemannian Tangent-Space Classifier", "detail": "L2-Penalized Logistic Regression (5-Fold CV)", "tone": "mint"},
                 {"title": "Conformal Prediction Set Calibration", "detail": "Target Coverage 1 - alpha = 95.0% Guarantee", "tone": "coral"}]}],
             [("Signal QC", "sky"), ("Spatial Filter", "lavender"), ("Decoder", "mint"), ("Conformal Gate", "coral")],
             "Long-Text Neuroengineering Pipeline", s)),
        ("R025", "architecture", "Custom hex colors + 7 legend items crowding bottom bar", "earth_climate",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) Satellite", "nodes": [{"title": "Sentinel-2 L2A", "detail": "10m Multispectral", "tone": "#D8EAF8"}]},
              {"header": "(b) Flux Tower", "nodes": [{"title": "Eddy Covariance", "detail": "Half-Hourly NEE", "tone": "#E4F2DC"}]},
              {"header": "(c) Assimilation", "nodes": [{"title": "EnKF Inversion", "detail": "Carbon Sink Map", "tone": "#FBE5D6"}]}],
             [(f"Layer-{k}", c) for k, c in enumerate(["sky", "mint", "amber", "coral", "lavender", "slate", "#D8EAF8"], 1)],
             "7-Legend Earth Observation Pipeline", s)),

        # Forest + Waterfall (R026-R030)
        ("R026", "forest", "12 regression factors + 9 waterfall steps (crowding stress)", "econ_social",
         lambda s: plot_forest_waterfall_attribution(
             [f"Determinant Factor {i:02d}" for i in range(1, 13)],
             np.linspace(-0.45, 0.82, 12), np.linspace(-0.62, 0.65, 12), np.linspace(-0.28, 0.99, 12),
             ["Base", "+FE", "+Controls", "+Cluster", "+IV", "+Lag", "+Spatial", "+Match", "Final"],
             [0.0, 6.2, 4.5, -2.1, 5.8, 3.0, 2.4, 1.9, 0.0], 54.0,
             "12-Factor Econometric Specification Audit", s)),
        ("R027", "forest", "Mixed positive & negative waterfall deltas", "earth_climate",
         lambda s: plot_forest_waterfall_attribution(
             ["Albedo", "Aerosol", "Cloud Feedback", "Water Vapor", "CO2 Forcing"],
             [-0.35, -0.48, 0.22, 0.61, 0.94], [-0.52, -0.68, -0.05, 0.44, 0.78], [-0.18, -0.28, 0.49, 0.78, 1.10],
             ["Pre-Ind", "+CO2", "+CH4", "-Aerosol", "-LandUse", "Net"],
             [0.0, 1.65, 0.55, -0.62, -0.18, 0.0], 0.20,
             "Radiative Forcing Attribution & Cancellation", s)),
        ("R028", "forest", "Large-magnitude beta coefficients (-1450 to +3280)", "engineering_agriculture",
         lambda s: plot_forest_waterfall_attribution(
             ["Drip Irrig.", "N-Split", "Biochar", "Heat Stress"],
             [1850.0, 920.0, 640.0, -1450.0], [1420.0, 580.0, 290.0, -1890.0], [2280.0, 1260.0, 990.0, -1010.0],
             ["Control", "+Irrig", "+N-Split", "+Biochar", "-Heat", "Harvest"],
             [0.0, 18.5, 9.2, 6.4, -14.5, 0.0], 62.0,
             "Agronomic Yield Drivers (kg/ha)", s)),
        ("R029", "forest", "Micro-decimal effect sizes (0.0012 to -0.0034)", "chemistry_materials",
         lambda s: plot_forest_waterfall_attribution(
             ["Lattice Strain", "Vacancy %", "Dopant Radius", "Anneal Temp"],
             [0.0034, 0.0019, -0.0028, 0.0007], [0.0021, 0.0008, -0.0041, -0.0004], [0.0047, 0.0030, -0.0015, 0.0018],
             ["Pristine", "+Strain", "+Vacancy", "+Dopant", "Final"],
             [0.0, 0.14, 0.09, 0.19, 0.0], 1.42,
             "Trace Lattice Perturbation Effects", s)),
        ("R030", "forest", "Only 2 factors, all non-significant crossing zero", "life_medicine",
         lambda s: plot_forest_waterfall_attribution(
             ["Placebo Arm", "Low-Dose Arm"],
             [0.04, -0.03], [-0.22, -0.28], [0.30, 0.22],
             ["Baseline", "+Arm1", "+Arm2", "End"],
             [0.0, 1.2, -0.8, 0.0], 50.0,
             "Null Clinical Trial Interim Check", s)),
    ]

    results = []
    for rid, cat, desc, disc, fn in cases:
        stem = tmp / f"{rid}_{cat}"
        try:
            png_p, pdf_p = fn(stem)
            results.append(_audit_rendered_pair(rid, 1, cat, desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 1, "category": cat, "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [],
                "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })
    return results


# ==============================================================================
# BATCH 2 (Rounds 031-060): Linux Font Tofu, CJK Chinese/Math & Column Constraints
# ==============================================================================
def run_batch_2(tmp: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(202)
    results = []

    # R031-R040: Simulate Linux container WITHOUT Arial/Helvetica (only Liberation Sans / STIX / DejaVu fallback traps)
    linux_cases = [
        ("R031", "linux_font", "Linux Liberation Sans: Raincloud with Greek Δ & − minus", "multidisciplinary",
         lambda s: plot_raincloud_paired_delta(["Control", "Treated"], [rng.normal(-5.0, 2.0, 40), rng.normal(3.5, 2.2, 40)],
                                               "Δ Signal (−dB)", "Linux Font Greek Δ & Minus Test", s)),
        ("R032", "linux_font", "Linux Liberation Sans: Pareto with √Cost & μs symbols", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(["A", "B", "C", "D"], [10.0, 40.0, 180.0, 900.0],
                                                   [82.0, 90.5, 95.2, 97.1], [2.0, 4.0, 8.0, 15.0],
                                                   ["CPU", "CPU", "GPU", "GPU"],
                                                   "Latency (μs)", "Accuracy (%)", "Linux √Cost & μs Glyph Test", s)),
        ("R033", "linux_font", "Linux Liberation Sans: Forest with β, ±, ≥, p < 0.001", "life_medicine",
         lambda s: plot_forest_waterfall_attribution(["Age ≥ 65", "BMI ± SD", "ΔeGFR"], [0.42, -0.28, 0.65],
                                                     [0.21, -0.45, 0.44], [0.63, -0.11, 0.86],
                                                     ["Base", "+Age", "+BMI", "+eGFR", "Final"],
                                                     [0.0, 8.5, 4.2, 11.0, 0.0], 60.0, "Clinical β & ≥ Glyph Audit", s)),
        ("R034", "linux_font", "Linux Liberation Sans: Geometric Unicode ○ □ △ in text", "physics_astronomy",
         lambda s: plot_polar_dna_reference_ring(["Mode ○", "Mode □", "Mode △", "Phase Δ", "Flux Φ"],
                                                 [0.4]*5, [0.75]*5, {" Laser-A": [0.62, 0.71, 0.55, 0.80, 0.68]},
                                                 "Unicode Geometric ○/□/△ & Greek Φ Audit", s)),
        ("R035", "linux_font", "Mathtext $R^2$, $\\Delta$, $\\mu \\pm \\sigma$ DejaVu-leak audit", "chemistry_materials",
         lambda s: plot_pareto_efficiency_frontier(["DFT-PBE", "HSE06", "CCSD(T)", "ML-IP"],
                                                   [1.0, 18.0, 950.0, 0.15], [78.0, 91.0, 99.2, 95.4],
                                                   [3.0, 5.0, 12.0, 4.0], ["DFT", "DFT", "Wavefunc", "ML"],
                                                   "CPU Hours ($10^2$ h)", " Fit $R^2$ (%)", "Mathtext Fontset Audit ($\\Delta E$)", s)),
    ]
    # Also test R036-R040 across remaining styles with Linux Liberation Sans override
    more_linux = [
        ("R036", "linux_font", "Linux Liberation Sans: Split-Triangle negative −0.85 tiles", "econ_social",
         lambda s: plot_split_triangle_dual_matrix(["Rate", "Spread", "Vol", "Flow"],
                                                   np.array([[1, -0.85, 0.61, -0.32], [-0.85, 1, -0.54, 0.29],
                                                             [0.61, -0.54, 1, -0.71], [-0.32, 0.29, -0.71, 1]]),
                                                   np.full((4, 4), 0.0005), "Linux Unicode Minus Matrix", s)),
        ("R037", "linux_font", "Linux Liberation Sans: 1:1 Architecture with arrows & bullets", "ai_cs",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) Ingest", "nodes": [{"title": " Raw Stream", "detail": "128 kHz · ΔΣ ADC", "tone": "sky"}]},
              {"header": "(b) Filter", "nodes": [{"title": "FIR Low-Pass", "detail": "Cutoff ≤ 4.2 kHz", "tone": "mint"}]},
              {"header": "(c) Output", "nodes": [{"title": "Calibrated μV", "detail": "SNR ≥ 32 dB", "tone": "coral"}]}],
             [("Input", "sky"), ("DSP", "mint"), ("Readout", "coral")], "Linux DSP Symbols ΔΣ ≤ ≥ μV", s)),
        ("R038", "linux_font", "Superscript/subscript Unicode R² CO₂ H₂O PM₂.₅", "earth_climate",
         lambda s: plot_forest_waterfall_attribution(
             ["CO₂ Flux", "CH₄ Uptake", "PM₂.₅ Load", "H₂O Vapor"],
             [0.72, 0.35, -0.51, 0.28], [0.55, 0.18, -0.69, 0.11], [0.89, 0.52, -0.33, 0.45],
             ["Base", "+CO₂", "+CH₄", "+PM₂.₅", "Final R²"], [0.0, 14.0, 6.5, 8.2, 0.0], 58.0,
             "Atmospheric Subscript/Superscript Unicode Audit", s)),
        ("R039", "linux_font", "Permille ‰, degree °C, micro μmol·m⁻²·s⁻¹", "engineering_agriculture",
         lambda s: plot_raincloud_paired_delta(["22 °C", "28 °C", "34 °C"],
                                               [rng.normal(18.5, 2.1, 40), rng.normal(22.4, 2.4, 40), rng.normal(14.1, 3.0, 40)],
                                               "Photosynthesis (μmol·m⁻²·s⁻¹)", "Canopy Thermal Response (°C / ‰)", s)),
        ("R040", "linux_font", "En-dash –, multiplication ×, angstrom Å", "physics_astronomy",
         lambda s: plot_pareto_efficiency_frontier(["1.2 Å", "1.5 Å", "2.0 Å", "3.0 Å"],
                                                   [2.5, 6.0, 18.0, 75.0], [84.0, 91.5, 96.0, 97.2],
                                                   [3.0, 5.0, 7.0, 10.0], ["Grid"] * 4,
                                                   "Mesh Cost (10³ × GPU·s)", "Resolution Score (1.0–3.0 Å)", " Lattice Spacing Å & × Audit", s)),
    ]

    for rid, cat, desc, disc, fn in linux_cases + more_linux:
        stem = tmp / f"{rid}_{cat}"
        try:
            # Force Liberation Sans ahead of Arial after apply_topjournal_rc by monkeypatching rcParams temporarily
            orig_rc = apply_topjournal_rc
            import templates.topjournal_styles as tjs

            def _linux_rc():
                orig_rc()
                cur = list(plt.rcParams.get("font.sans-serif", []))
                non_win = [f for f in cur if f not in ("Arial", "Helvetica")]
                plt.rcParams["font.sans-serif"] = non_win if non_win else ["Liberation Sans"]

            tjs.apply_topjournal_rc = _linux_rc
            try:
                png_p, pdf_p = fn(stem)
            finally:
                tjs.apply_topjournal_rc = orig_rc
            results.append(_audit_rendered_pair(rid, 2, cat, desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 2, "category": cat, "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [],
                "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    # R041-R050: Chinese CJK + English Bilingual Scientific Figures across all 6 templates!
    cjk_cases = [
        ("R041", "cjk_bilingual", "Chinese CJK Raincloud: 对照组 vs 实验组 & 效应量 Δ", "life_medicine",
         lambda s: plot_raincloud_paired_delta(["对照组", "低剂量组", "中剂量组", "联合给药组"],
                                               [rng.normal(45, 6, 45), rng.normal(52, 6, 45), rng.normal(61, 5.5, 45), rng.normal(71, 5, 45)],
                                               "肿瘤抑制率 (%)", "多组给药响应分布与配对效应", s)),
        ("R042", "cjk_bilingual", "Chinese CJK Pareto: 模型推理延迟 vs 准确率帕累托前沿", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(["轻量规则", "像素网络", "多模态融合", "视觉大模型-4B"],
                                                   [0.015, 0.038, 0.12, 0.45], [88.5, 96.8, 98.7, 98.2],
                                                   [1.2, 2.0, 8.0, 14.0], ["本地 CPU", "本地 CPU", "云端 L4", "云端 VLM"],
                                                   "单图推理延迟 (s)", "审图判别 AUC (%)", "精度与延迟帕累托前沿", s)),
        ("R043", "cjk_bilingual", "Chinese CJK Polar DNA: 六维学科视觉特征极坐标环", "multidisciplinary",
         lambda s: plot_polar_dna_reference_ring(["留白率", "长宽比规范", "多子图率", "边缘锐度", "色彩克制", "纯白画布"],
                                                 [0.62, 0.45, 0.22, 0.50, 0.80, 0.99], [0.73, 0.72, 0.48, 0.68, 0.88, 1.00],
                                                 {"综合顶刊": [0.67, 0.46, 0.44, 0.68, 0.86, 1.00], "人工智能": [0.62, 0.70, 0.19, 0.62, 0.85, 1.00]},
                                                 "跨学科顶刊视觉基因参考环", s)),
        ("R044", "cjk_bilingual", "Chinese CJK Split-Triangle Matrix: 环境变量相关性矩阵", "earth_climate",
         lambda s: plot_split_triangle_dual_matrix(["降水量", "地表温度", "土壤碳库", "植被指数", "蒸散发"],
                                                   np.array([[1, -0.42, 0.68, 0.75, 0.58], [-0.42, 1, -0.51, -0.36, 0.44],
                                                             [0.68, -0.51, 1, 0.64, 0.39], [0.75, -0.36, 0.64, 1, 0.62], [0.58, 0.44, 0.39, 0.62, 1]]),
                                                   np.full((5, 5), 0.002), "陆地碳水通量耦合矩阵", s)),
        ("R045", "cjk_bilingual", "Chinese CJK 1:1 Stage Architecture: 三阶段闭环工作流架构图", "engineering_agriculture",
         lambda s: plot_nature_stage_architecture(
             [{"header": "(a) 数据与检索", "nodes": [{"title": "真实实验数据输入", "detail": "CSV / Excel / 样本量校验", "tone": "sky"},
                                                  {"title": "四千顶刊范例检索", "detail": "MMR 多样性重排", "tone": "sky"}]},
              {"header": "(b) 锁定与渲染", "nodes": [{"title": "学科视觉参数锁定", "detail": "长宽比 · 色板 · 字体", "tone": "lavender"},
                                                  {"title": "本机确定性渲染", "detail": "300 DPI PNG + 矢量 PDF", "tone": "mint"}]},
              {"header": "(c) 三层机器审图", "nodes": [{"title": "5ms 矢量碰撞检测", "detail": "PyMuPDF + 48维像素网", "tone": "amber"},
                                                  {"title": "Visual Jev 4B", "detail": "共享前缀八题语义裁决", "tone": "coral"}]}],
             [("数据检索", "sky"), ("参数锁定", "lavender"), ("本地直出", "mint"), ("本地审图", "amber"), ("云端语义", "coral")],
             "反趋同顶刊科研制图闭环架构", s)),
        ("R046", "cjk_bilingual", "Chinese CJK Forest + Waterfall: 政策效应森林图与消融瀑布图", "econ_social",
         lambda s: plot_forest_waterfall_attribution(["数字基建投入", "研发补贴强度", "碳交易试点", "融资约束指数", "外部关税冲击"],
                                                     [0.54, 0.38, 0.46, -0.41, -0.29], [0.39, 0.21, 0.30, -0.58, -0.45], [0.69, 0.55, 0.62, -0.24, -0.13],
                                                     ["基准模型", "+个体固定", "+时间固定", "+工具变量", "+空间溢出", "最终模型"],
                                                     [0.0, 11.4, 7.8, 9.2, 5.6, 0.0], 56.0, "全要素生产率驱动机制分解", s)),
        ("R047", "cjk_bilingual", "Mixed Chinese + English + Chemical formulas (LiFePO₄ / CO₂)", "chemistry_materials",
         lambda s: plot_raincloud_paired_delta(["未改性 LFP", "碳包覆 LFP/C", "氮掺杂 N-LFP"],
                                               [rng.normal(138, 4.5, 40), rng.normal(152, 3.8, 40), rng.normal(161, 3.2, 40)],
                                               "比容量 Specific Capacity (mAh·g⁻¹)", "正极材料倍率性能对比", s)),
        ("R048", "cjk_bilingual", "Mixed Chinese + Quantum Physics notation", "physics_astronomy",
         lambda s: plot_pareto_efficiency_frontier(["超导量子比特", "离子阱阵列", "中性原子阵列", "光量子芯片"],
                                                   [0.08, 1.2, 0.45, 0.02], [99.4, 99.8, 99.5, 98.9],
                                                   [5.0, 8.0, 12.0, 4.0], ["固态", "囚禁离子", "里德堡", "光子"],
                                                   "双比特门操作时间 (μs)", "门保真度 Fidelity (%)", "量子硬件保真度—速度前沿", s)),
        ("R049", "cjk_bilingual", "Chinese 8-factor Forest plot with negative numbers", "econ_social",
         lambda s: plot_forest_waterfall_attribution(
             ["核心解释变量 DID", "企业规模 ln(Size)", "资产负债率 Lev", "现金流比率 CFO", "董事会独立性", "地区市场化指数", "行业竞争度 HHI", "环境规制强度"],
             [0.62, 0.31, -0.38, 0.44, 0.12, 0.49, -0.22, 0.55],
             [0.46, 0.18, -0.54, 0.28, -0.06, 0.33, -0.39, 0.38],
             [0.78, 0.44, -0.22, 0.60, 0.30, 0.65, -0.05, 0.72],
             ["OLS", "+行业FE", "+年份FE", "+省份聚类", "+PSM-DID", "稳健估计"],
             [0.0, 8.2, 6.4, 5.1, 7.3, 0.0], 61.0, "绿色创新政策多维稳健性检验", s)),
        ("R050", "cjk_bilingual", "Chinese 7x7 Split-Triangle Matrix", "life_medicine",
         lambda s: (lambda m: plot_split_triangle_dual_matrix(
             ["白细胞", "C反应蛋白", "降钙素原", "白介素-6", "乳酸", "血小板", "SOFA评分"],
             m, np.full((7, 7), 0.004), "脓毒症生物标志物交互矩阵", s
         ))(np.corrcoef(rng.normal(size=(7, 90))))),
    ]

    for rid, cat, desc, disc, fn in cjk_cases:
        stem = tmp / f"{rid}_{cat}"
        try:
            png_p, pdf_p = fn(stem)
            results.append(_audit_rendered_pair(rid, 2, cat, desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 2, "category": cat, "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [],
                "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    # R051-R060: Long Category Names (28-38 chars) & Single-Column (3.5 in) Journal Width Constraints
    long_and_col_cases = [
        ("R051", "long_labels", "Raincloud with 28-char x-axis group names (tick collision stress)", "life_medicine",
         lambda s: plot_raincloud_paired_delta(
             ["Standard-of-Care Chemotherapy", "Targeted Kinase Inhibitor", "Dual Immune Checkpoint Blockade", "Sequential Combination Regimen"],
             [rng.normal(40, 7, 45), rng.normal(54, 6, 45), rng.normal(66, 7, 45), rng.normal(78, 5.5, 45)],
             "Progression-Free Survival (mo)", "Long Regimen Label Stress", s)),
        ("R052", "long_labels", "Pareto with 26-char model names (annotation collision stress)", "ai_cs",
         lambda s: plot_pareto_efficiency_frontier(
             ["ResNet50-ImageNet1K-Base", "ConvNeXt-Large-384-FT", "ViT-SO400M-14-SigLIP-384", "Qwen3-VL-4B-VisualJev-LoRA", "InternVL2.5-8B-Multimodal"],
             [0.04, 0.11, 0.18, 0.45, 1.35], [84.2, 90.8, 96.4, 98.2, 98.5],
             [4.0, 9.0, 14.0, 18.0, 28.0], ["CNN", "CNN", "ViT", "VLM-4B", "VLM-8B"],
             "Inference Latency (s/fig)", "Holdout ROC-AUC (%)", "Long Model Identifier Frontier", s)),
        ("R053", "long_labels", "Polar Ring with 24-char metric labels around perimeter", "econ_social",
         lambda s: plot_polar_dna_reference_ring(
             ["Fiscal Transparency Index", "Monetary Policy Credibility", "Labor Market Flexibility", "Green Bond Liquidity", "Cross-Border Capital Flow", "Regulatory Quality Score"],
             [0.45]*6, [0.78]*6, {"OECD Median": [0.72, 0.76, 0.68, 0.64, 0.74, 0.79], "Emerging Markets": [0.51, 0.58, 0.62, 0.49, 0.55, 0.53]},
             "Institutional Governance 6-Axis Ring", s)),
        ("R054", "long_labels", "Forest + Waterfall with 32-char covariate names & 20-char step names", "life_medicine",
         lambda s: plot_forest_waterfall_attribution(
             ["Baseline Systolic Blood Pressure", "Chronic Kidney Disease Stage >=3", "Prior Myocardial Infarction History", "High-Sensitivity Troponin-T Quartile", "Left Ventricular Ejection Fraction"],
             [0.48, 0.62, 0.55, 0.74, -0.59], [0.32, 0.45, 0.38, 0.58, -0.75], [0.64, 0.79, 0.72, 0.90, -0.43],
             ["Clinical Base", "+Echo Metrics", "+Biomarkers", "+Genomic PRS", "Full Model"],
             [0.0, 7.4, 9.8, 4.5, 0.0], 68.0, "Cardiovascular Risk Attribution", s)),
        ("R055", "long_labels", "Split-Triangle 7x7 with 18-char variable names", "earth_climate",
         lambda s: (lambda m: plot_split_triangle_dual_matrix(
             ["SeaSurface_Temp", "Tropospheric_O3", "Stratospheric_H2O", "Aerosol_Opt_Depth", "Cloud_Albedo_Forc", "Meridional_Wind", "Ocean_Heat_Uptake"],
             m, np.full((7, 7), 0.003), "Long-Name Climate Coupling Matrix", s
         ))(np.corrcoef(rng.normal(size=(7, 70))))),
    ]

    # R056-R060: Single-column Nature journal constraint (width=3.5 in @ 400 DPI -> crisp >=1400 px!)
    def _single_col_plot(kind: int, stem: Path) -> Tuple[Path, Path]:
        apply_topjournal_rc()
        fig, ax = plt.subplots(figsize=(3.55, 2.85), dpi=400)
        x = np.linspace(0, 10, 40)
        if kind == 1:
            for i, (nm, col) in enumerate(zip(["Control", "Catalyst-A", "Catalyst-B"], OKABE_ITO[:3])):
                y = 20 + (18 + i * 14) * (1 - np.exp(-x / (2.8 - 0.4 * i)))
                noise = rng.normal(0, 1.4, size=len(x))
                ax.scatter(x, y + noise, s=11, color=col, alpha=0.28, edgecolors="none")
                ax.plot(x, y, color=col, lw=1.5, label=nm)
            ax.set_xlabel("Reaction Time (h)", fontsize=8.5)
            ax.set_ylabel("Conversion Yield (%)", fontsize=8.5)
            ax.set_title("Single-Column Kinetics (89 mm)", fontsize=9.2, fontweight="bold", loc="left")
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        elif kind == 2:
            cats = ["Method A", "Method B", "Method C", "Method D", "Ours (V2)"]
            vals = [71.4, 76.8, 81.2, 85.9, 93.4]
            errs = [2.1, 1.9, 1.7, 1.5, 1.1]
            y_pos = np.arange(len(cats))
            cols = ["#9BA7B4"] * 4 + [OKABE_ITO[0]]
            ax.barh(y_pos, vals, xerr=errs, height=0.56, color=cols, edgecolor=CHARCOAL, lw=0.85, capsize=2.5)
            for yi, (v, e) in enumerate(zip(vals, errs)):
                ax.text(v + e + 1.2, yi, f"{v:.1f}%", va="center", fontsize=7.5)
            ax.set_yticks(y_pos); ax.set_yticklabels(cats, fontsize=8.0)
            ax.set_xlim(0, 108)
            ax.set_xlabel("Balanced Accuracy (%)", fontsize=8.5)
            ax.set_title("Single-Column Benchmark", fontsize=9.2, fontweight="bold", loc="left")
        elif kind == 3:
            # Single-column calibration reliability curve
            p_pred = np.linspace(0.05, 0.95, 10)
            p_obs_1 = np.clip(p_pred + np.array([-0.04, -0.02, 0.01, 0.02, -0.01, 0.01, 0.02, -0.01, 0.01, -0.01]), 0, 1)
            p_obs_0 = np.clip(p_pred ** 1.45, 0, 1)
            ax.plot([0, 1], [0, 1], ls="--", color="#7F7F7F", lw=1.0, label="Ideal")
            ax.plot(p_pred, p_obs_0, "s-", color=OKABE_ITO[1], mfc="#FFFFFF", mew=1.3, ms=4.8, lw=1.3, label="Uncalibrated")
            ax.plot(p_pred, p_obs_1, "o-", color=OKABE_ITO[0], mfc="#FFFFFF", mew=1.4, ms=5.0, lw=1.5, label="Isotonic Calib.")
            ax.set_xlabel("Predicted Probability", fontsize=8.5)
            ax.set_ylabel("Observed Event Rate", fontsize=8.5)
            ax.set_title("Single-Column Reliability", fontsize=9.2, fontweight="bold", loc="left")
            ax.legend(frameon=False, fontsize=7.3, loc="upper left")
        elif kind == 4:
            # Single-column 300 DPI test (3.5 x 2.8 @ 300 DPI = 1050 x 840 px -> tests s_res < 1200 px penalty!)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)
            for i, col in enumerate(OKABE_ITO[:3]):
                v = rng.normal(50 + 12 * i, 6, 35)
                ax.boxplot(v, positions=[i], widths=0.42, patch_artist=True,
                           boxprops=dict(facecolor=PASTELS[["sky", "mint", "amber"][i]], edgecolor=CHARCOAL, lw=0.9),
                           medianprops=dict(color=CHARCOAL, lw=1.4))
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Low", "Med", "High"], fontsize=8.2)
            ax.set_ylabel("Response Score", fontsize=8.5)
            ax.set_title("89 mm Single-Col @ 300 DPI", fontsize=9.0, fontweight="bold", loc="left")
        else:
            # Single-column tall 2x1 stacked panel (3.5 x 4.8 @ 300 DPI)
            plt.close(fig)
            fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.8), dpi=300, sharex=True)
            t = np.linspace(0, 24, 60)
            a1.plot(t, np.sin(t / 3.8) * 12 + 25, color=OKABE_ITO[0], lw=1.5)
            a1.fill_between(t, np.sin(t / 3.8) * 12 + 22, np.sin(t / 3.8) * 12 + 28, color=OKABE_ITO[0], alpha=0.2)
            a1.set_ylabel("Temp (°C)", fontsize=8.3); a1.set_title("(a) Diurnal Cycle", fontsize=9.0, fontweight="bold", loc="left")
            a2.bar(t[::4], np.abs(np.cos(t[::4] / 4.0)) * 45 + 10, width=1.1, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.8)
            a2.set_ylabel("Flux (W/m²)", fontsize=8.3); a2.set_xlabel("Hour of Day (h)", fontsize=8.5)
            a2.set_title("(b) Surface Heat Flux", fontsize=9.0, fontweight="bold", loc="left")
            for a in (a1, a2):
                a.spines[["top", "right"]].set_visible(False)
                a.grid(color="#EAEAEA", lw=0.6)
            fig.tight_layout()
            png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
            fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
            fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
            plt.close(fig)
            return png_p, pdf_p

        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#EAEAEA", lw=0.6)
        fig.tight_layout()
        dpi_save = 300 if kind == 4 else 400
        png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        fig.savefig(png_p, dpi=dpi_save, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        return png_p, pdf_p

    single_col_cases = [
        ("R056", "single_col", "89mm single-col kinetics @ 400 DPI", "chemistry_materials", lambda s: _single_col_plot(1, s)),
        ("R057", "single_col", "89mm single-col horizontal bar @ 400 DPI", "ai_cs", lambda s: _single_col_plot(2, s)),
        ("R058", "single_col", "89mm single-col reliability curve @ 400 DPI", "life_medicine", lambda s: _single_col_plot(3, s)),
        ("R059", "single_col", "89mm single-col (3.5x2.8 in) @ 300 DPI (1050px width penalty check)", "multidisciplinary", lambda s: _single_col_plot(4, s)),
        ("R060", "single_col", "89mm single-col tall 2x1 stacked (AR=0.73) @ 300 DPI", "earth_climate", lambda s: _single_col_plot(5, s)),
    ]

    for rid, cat, desc, disc, fn in long_and_col_cases + single_col_cases:
        stem = tmp / f"{rid}_{cat}"
        try:
            png_p, pdf_p = fn(stem)
            results.append(_audit_rendered_pair(rid, 2, cat, desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 2, "category": cat, "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [],
                "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })
    return results


# ==============================================================================
# BATCH 3 (Rounds 061-090): 6 Extended Scientific Templates + 12 modex_loop plan Audits
# ==============================================================================
def _render_extended_template(tpl_idx: int, variant: int, stem: Path) -> Tuple[Path, Path]:
    apply_topjournal_rc()
    rng = np.random.default_rng(300 + tpl_idx * 10 + variant)

    if tpl_idx == 1:
        # Extended Template 7: Multi-Trajectory Time-Series + 95% CI Ribbon + Direct End-Labels
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})
        epochs = np.linspace(1, 50, 50)
        for i, (nm, col) in enumerate(zip(["Ours (Closed-Loop)", "SFT Baseline", "Zero-Shot Prompt"], OKABE_ITO[:3])):
            asymp = [94.5, 86.2, 74.8][i] - variant * 1.5
            mu = asymp - (32 - 4 * i) * np.exp(-epochs / (9.0 + 3 * i))
            ci = (2.8 - 0.5 * i) * np.exp(-epochs / 35.0) + 0.6
            ax1.plot(epochs, mu, color=col, lw=1.6, label=nm)
            ax1.fill_between(epochs, mu - ci, mu + ci, color=col, alpha=0.18)
        ax1.set_xlabel("Training Epoch", fontsize=8.5); ax1.set_ylabel("Validation Score (%)", fontsize=8.5)
        ax1.set_title("(a) Convergence Trajectory (95% CI)", fontsize=9.3, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.6, loc="lower right")
        # Companion final-epoch error-bar comparison
        finals = [94.2 - variant, 85.9 - variant, 74.6 - variant]
        sds = [0.8, 1.4, 2.1]
        y = np.arange(3)
        ax2.barh(y, finals, xerr=sds, height=0.52, color=[PASTELS["sky"], PASTELS["lavender"], PASTELS["slate"]], edgecolor=CHARCOAL, lw=0.9, capsize=2.8)
        ax2.set_yticks(y); ax2.set_yticklabels(["Ours", "SFT", "Zero-Shot"], fontsize=8.2)
        ax2.set_xlim(0, 108); ax2.set_xlabel("Final Holdout (%)", fontsize=8.5)
        ax2.set_title("(b) Converged Holdout", fontsize=9.3, fontweight="bold", loc="left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)
        fig.tight_layout(w_pad=1.8)

    elif tpl_idx == 2:
        # Extended Template 8: Volcano Differential Expression + Top-Hit Direct Callouts
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
        lfc = rng.normal(0, 1.25, 450)
        nlp = rng.exponential(1.4, 450) + 0.35 * (lfc ** 2)
        up = (lfc >= 1.0) & (nlp >= 2.0)
        dn = (lfc <= -1.0) & (nlp >= 2.0)
        ns = ~(up | dn)
        ax1.scatter(lfc[ns], nlp[ns], s=12, color="#CBD3DC", alpha=0.55, label=f"NS ({ns.sum()})")
        ax1.scatter(lfc[dn], nlp[dn], s=18, color=OKABE_ITO[0], alpha=0.75, label=f"Down ({dn.sum()})")
        ax1.scatter(lfc[up], nlp[up], s=18, color=OKABE_ITO[1], alpha=0.75, label=f"Up ({up.sum()})")
        ax1.axvline(1.0, ls="--", color="#7F7F7F", lw=0.8); ax1.axvline(-1.0, ls="--", color="#7F7F7F", lw=0.8)
        ax1.axhline(2.0, ls="--", color="#7F7F7F", lw=0.8)
        ax1.set_xlabel("Log2 Fold Change", fontsize=8.5); ax1.set_ylabel("−Log10 Adjusted P", fontsize=8.5)
        ax1.set_title("(a) Differential Volcano Profile", fontsize=9.3, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.5, loc="upper left")
        # Pathway enrichment lollipop
        paths = ["OXPHOS", "IFN-γ Resp.", "Cell Cycle", "EMT Signaling", " Glycolysis"]
        nes = [1.4, 1.8, 2.1, 2.4, 2.75]
        yp = np.arange(len(paths))
        ax2.hlines(yp, 0, nes, color=OKABE_ITO[1], lw=1.6)
        ax2.plot(nes, yp, "o", ms=6.2, mfc="#FFFFFF", mec=OKABE_ITO[1], mew=1.5)
        ax2.set_yticks(yp); ax2.set_yticklabels(paths, fontsize=8.0)
        ax2.set_xlim(0, 3.3); ax2.set_xlabel("Normalized Enrichment (NES)", fontsize=8.5)
        ax2.set_title("(b) Enriched Pathways", fontsize=9.3, fontweight="bold", loc="left")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)
        fig.tight_layout(w_pad=1.8)

    elif tpl_idx == 3:
        # Extended Template 9: Kaplan-Meier Step Survival + Number-at-Risk Table Panel
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.6), dpi=300, gridspec_kw={"height_ratios": [3.0, 1.0]}, sharex=True)
        t_grid = np.linspace(0, 36, 37)
        s_hi = np.exp(-t_grid / (48.0 + variant * 4))
        s_lo = np.exp(-t_grid / (21.0 + variant * 2))
        ax1.step(t_grid, s_hi * 100, where="post", color=OKABE_ITO[0], lw=1.7, label="Biomarker-Low (HR = 0.44)")
        ax1.fill_between(t_grid, np.clip(s_hi * 100 - 5, 0, 100), np.clip(s_hi * 100 + 5, 0, 100), step="post", color=OKABE_ITO[0], alpha=0.16)
        ax1.step(t_grid, s_lo * 100, where="post", color=OKABE_ITO[1], lw=1.7, label="Biomarker-High (Log-rank P < 0.001)")
        ax1.fill_between(t_grid, np.clip(s_lo * 100 - 6, 0, 100), np.clip(s_lo * 100 + 6, 0, 100), step="post", color=OKABE_ITO[1], alpha=0.16)
        ax1.set_ylim(0, 105); ax1.set_ylabel("Overall Survival (%)", fontsize=8.8)
        ax1.set_title("Kaplan–Meier Survival & At-Risk Cohort", fontsize=9.6, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.8, loc="lower left")
        ax1.spines[["top", "right"]].set_visible(False); ax1.grid(color="#EAEAEA", lw=0.6)

        checkpoints = [0, 6, 12, 18, 24, 30, 36]
        ax2.axis("off")
        ax2.set_ylim(0, 3)
        ax2.text(-1.5, 2.2, "No. at risk", fontsize=8.0, fontweight="bold", ha="right", va="center")
        ax2.text(-1.5, 1.3, "Low-Risk", fontsize=8.0, color=OKABE_ITO[0], fontweight="bold", ha="right", va="center")
        ax2.text(-1.5, 0.4, "High-Risk", fontsize=8.0, color=OKABE_ITO[1], fontweight="bold", ha="right", va="center")
        for cp in checkpoints:
            n1 = int(round(240 * np.exp(-cp / 48.0)))
            n2 = int(round(240 * np.exp(-cp / 21.0)))
            ax2.text(cp, 2.2, f"{cp}m", fontsize=7.8, fontweight="bold", ha="center", va="center")
            ax2.text(cp, 1.3, str(n1), fontsize=7.8, ha="center", va="center")
            ax2.text(cp, 0.4, str(n2), fontsize=7.8, ha="center", va="center")
        ax1.set_xlim(-6, 38)
        fig.tight_layout()

    elif tpl_idx == 4:
        # Extended Template 10: 2D Phase / Response-Surface Contour + Slice Cross-Section
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.3), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})
        xg = np.linspace(200, 600, 80)
        yg = np.linspace(1.0, 9.0, 80)
        XX, YY = np.meshgrid(xg, yg)
        ZZ = 92.0 * np.exp(-((XX - 420) ** 2) / (2 * 95 ** 2) - ((YY - 5.4) ** 2) / (2 * 1.9 ** 2))
        cf = ax1.contourf(XX, YY, ZZ, levels=10, cmap="Blues")
        cs = ax1.contour(XX, YY, ZZ, levels=[40, 60, 75, 85], colors=CHARCOAL, linewidths=0.75)
        ax1.clabel(cs, fmt="%d%%", fontsize=7.2)
        ax1.plot(420, 5.4, "o", ms=6.5, mfc="#FFFFFF", mec=OKABE_ITO[1], mew=1.8)
        cbar = fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.04)
        cbar.set_label("Selectivity (%)", fontsize=8.0)
        ax1.set_xlabel("Temperature (°C)", fontsize=8.5); ax1.set_ylabel("Pressure (MPa)", fontsize=8.5)
        ax1.set_title("(a) Catalytic Operating Regime", fontsize=9.3, fontweight="bold", loc="left")

        for p_cut, col in zip([3.0, 5.4, 7.5], OKABE_ITO[:3]):
            z_slice = 92.0 * np.exp(-((xg - 420) ** 2) / (2 * 95 ** 2) - ((p_cut - 5.4) ** 2) / (2 * 1.9 ** 2))
            ax2.plot(xg, z_slice, color=col, lw=1.6, label=f"P = {p_cut:.1f} MPa")
        ax2.set_xlabel("Temperature (°C)", fontsize=8.5); ax2.set_ylabel("Selectivity (%)", fontsize=8.5)
        ax2.set_title("(b) Isobaric Thermal Slices", fontsize=9.3, fontweight="bold", loc="left")
        ax2.spines[["top", "right"]].set_visible(False); ax2.grid(color="#EAEAEA", lw=0.6)
        ax2.legend(frameon=False, fontsize=7.5, loc="lower center")
        fig.tight_layout(w_pad=1.8)

    elif tpl_idx == 5:
        # Extended Template 11: Scatter Regression + Marginal Histograms (2x2 Joint Grid)
        fig = plt.figure(figsize=(5.6, 5.2), dpi=300)
        gs = fig.add_gridspec(2, 2, width_ratios=[3.6, 1.0], height_ratios=[1.0, 3.6], hspace=0.08, wspace=0.08)
        ax_main = fig.add_subplot(gs[1, 0])
        ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
        ax_rgt = fig.add_subplot(gs[1, 1], sharey=ax_main)

        xv = rng.normal(12.0, 3.2, 160)
        yv = 1.65 * xv + 8.0 + rng.normal(0, 3.5, 160)
        ax_main.scatter(xv, yv, s=20, facecolors="#FFFFFF", edgecolors=OKABE_ITO[0], lw=1.1, alpha=0.8)
        m_fit, b_fit = np.polyfit(xv, yv, 1)
        xf = np.linspace(xv.min(), xv.max(), 80)
        ax_main.plot(xf, m_fit * xf + b_fit, color=OKABE_ITO[1], lw=1.7, label=f"Slope = {m_fit:.2f} (r = 0.84)")
        ax_main.set_xlabel("Predicted Binding Affinity (kcal/mol)", fontsize=8.6)
        ax_main.set_ylabel("Experimental Kd Affinity", fontsize=8.6)
        ax_main.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax_main.spines[["top", "right"]].set_visible(False); ax_main.grid(color="#EAEAEA", lw=0.6)

        ax_top.hist(xv, bins=18, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.75)
        ax_top.set_title("Joint Regression & Marginal Densities", fontsize=9.6, fontweight="bold", loc="left")
        ax_top.spines[["top", "right", "left"]].set_visible(False); ax_top.set_yticks([]); ax_top.tick_params(labelbottom=False)

        ax_rgt.hist(yv, bins=18, orientation="horizontal", color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.75)
        ax_rgt.spines[["top", "right", "bottom"]].set_visible(False); ax_rgt.set_xticks([]); ax_rgt.tick_params(labelleft=False)

    else:
        # Extended Template 12: Multi-Group Stacked Proportion + Paired Dumbbell Change
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.2, 1.2]})
        regions = ["North", "East", "South", "West", "Central"]
        s1 = np.array([42, 35, 28, 50, 38], dtype=float)
        s2 = np.array([33, 40, 44, 30, 37], dtype=float)
        s3 = 100.0 - s1 - s2
        y = np.arange(len(regions))
        ax1.barh(y, s1, height=0.56, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.85, label="Solar")
        ax1.barh(y, s2, left=s1, height=0.56, color=PASTELS["mint"], edgecolor=CHARCOAL, lw=0.85, label="Wind")
        ax1.barh(y, s3, left=s1 + s2, height=0.56, color=PASTELS["amber"], edgecolor=CHARCOAL, lw=0.85, label="Hydro")
        ax1.set_yticks(y); ax1.set_yticklabels(regions, fontsize=8.3)
        ax1.set_xlim(0, 100); ax1.set_xlabel("Clean Mix Share (%)", fontsize=8.5)
        ax1.set_title("(a) Generation Composition", fontsize=9.3, fontweight="bold", loc="left")
        ax1.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

        v2020 = np.array([28, 34, 41, 22, 31])
        v2026 = np.array([61, 68, 74, 55, 64])
        for yi, (a0, a1_v) in enumerate(zip(v2020, v2026)):
            ax2.plot([a0, a1_v], [yi, yi], color=CHARCOAL, lw=1.3, zorder=1)
            ax2.plot(a0, yi, "s", ms=5.8, mfc="#FFFFFF", mec=OKABE_ITO[1], mew=1.4, zorder=3, label="2020" if yi == 0 else "")
            ax2.plot(a1_v, yi, "o", ms=6.2, mfc="#FFFFFF", mec=OKABE_ITO[0], mew=1.5, zorder=3, label="2026" if yi == 0 else "")
        ax2.set_yticks(y); ax2.set_yticklabels(regions, fontsize=8.3)
        ax2.set_xlim(10, 88); ax2.set_xlabel("Renewable Penetration (%)", fontsize=8.5)
        ax2.set_title("(b) Six-Year Transition Shift", fontsize=9.3, fontweight="bold", loc="left")
        ax2.legend(frameon=False, fontsize=7.6, loc="lower right")
        for a in (ax1, ax2):
            a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color="#EAEAEA", lw=0.6)
        fig.tight_layout(w_pad=1.8)

    png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    return png_p, pdf_p


def run_batch_3(tmp: Path) -> List[Dict[str, Any]]:
    results = []
    discs = ["ai_cs", "life_medicine", "physics_astronomy", "chemistry_materials", "earth_climate", "engineering_agriculture", "econ_social", "multidisciplinary"]
    tpl_names = {
        1: "ext_timeseries_ribbon",
        2: "ext_volcano_enrichment",
        3: "ext_kaplan_meier_risk",
        4: "ext_contour_phase_slice",
        5: "ext_joint_scatter_marginal",
        6: "ext_stacked_dumbbell",
    }
    r_num = 61
    for t_idx in range(1, 7):
        for v in range(3):
            rid = f"R{r_num:03d}"
            disc = discs[(r_num - 61) % len(discs)]
            stem = tmp / f"{rid}_{tpl_names[t_idx]}"
            try:
                png_p, pdf_p = _render_extended_template(t_idx, v, stem)
                results.append(_audit_rendered_pair(rid, 3, tpl_names[t_idx], f"{tpl_names[t_idx]} variant {v+1} ({disc})", disc, png_p, pdf_p, expect_pass=True))
            except Exception as exc:
                results.append({
                    "round_id": rid, "batch": 3, "category": tpl_names[t_idx], "desc": f"variant {v+1}", "discipline": disc,
                    "expect_pass": True, "test_ok": False, "status": "CRASH",
                    "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                    "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                    "tofu_count": 0, "tofu_samples": [],
                    "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
                })
            r_num += 1

    # R079-R090: 12 consecutive modex_loop plan & diversity-ledger stress audits across CSV/XLSX/Parquet/JSON & 8 disciplines
    ledger_p = tmp / "stress_used_styles_ledger.json"
    df_sample = pd.DataFrame({"group": ["A", "B", "C", "D"], "val": [12.4, 18.9, 25.1, 31.0], "err": [1.1, 1.4, 0.9, 1.6]})
    f_csv = tmp / "d.csv"; df_sample.to_csv(f_csv, index=False)
    f_xlsx = tmp / "d.xlsx"; df_sample.to_excel(f_xlsx, index=False)
    f_pq = tmp / "d.parquet"; df_sample.to_parquet(f_pq, index=False)
    f_js = tmp / "d.json"; df_sample.to_json(f_js, orient="records")
    data_files = [f_csv, f_xlsx, f_pq, f_js]
    queries = [
        "ablation accuracy vs FLOPs Pareto frontier",
        "clinical survival Kaplan-Meier and hazard ratio forest",
        "multi-stage transformer architecture workflow schematic",
        "transcriptomic correlation matrix and volcano plot",
        "seasonal hydroclimate raincloud distribution andpaired delta",
        "polar multi-metric benchmark ring across cohorts",
        "catalytic phase contour diagram and selectivity",
        "policy DID event study forest and waterfall attribution",
        "single-cell UMAP cluster proportion stacked bar",
        "quantum gate fidelity trajectory ribbon",
        "macroeconomic panel regression dumbbell comparison",
        "remote sensing carbon sink spatial budget",
    ]
    import sys
    sys.path.insert(0, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts"))
    from retrieve_exemplars import retrieve
    from critic.deterministic_audit import _load_dna

    dna_all = _load_dna()
    prev_combo = None
    for k in range(12):
        rid = f"R{79 + k:03d}"
        disc = discs[k % len(discs)]
        df_p = data_files[k % len(data_files)]
        q = queries[k]
        issues = []
        try:
            prof = inspect_data_file(str(df_p))
            if not prof.get("provided") or prof.get("rows") != 4:
                issues.append(f"Data profiler failed on {df_p.suffix}: {prof}")
            hist = load_ledger(ledger_p)
            ex = mmr_select_exemplars(retrieve(q, discipline=disc, white_bg_only=True, top_k=15),
                                      {h.get("exemplar_doi") for h in hist[-3:]},
                                      {h.get("chart_type") for h in hist[-2:]}, top_k=5)
            plan = propose_divergent_options(disc, q, ex, ledger_path=ledger_p, n_options=3)
            opts = plan["divergent_options"]
            if len(opts) < 3:
                issues.append(f"Expected 3 divergent options, got {len(opts)}")
            # Check that the 3 simultaneous options do not duplicate palette or topology
            pals_3 = [o["palette_id"] for o in opts]
            topos_3 = [o["topology_id"] for o in opts]
            if len(set(pals_3)) < 3 or len(set(topos_3)) < 3:
                issues.append(f"Within-plan option collision: palettes={pals_3}, topologies={topos_3}")

            primary = opts[0]
            cur_combo = (primary["palette_id"], primary["topology_id"], primary["encoding_id"])
            if prev_combo == cur_combo:
                issues.append(f"Consecutive figure path-dependence! Repeated exact combo {cur_combo}")
            prev_combo = cur_combo

            # Check if plan's recommended AR fights deterministic_audit's discipline AR range!
            dna = dna_all.get(disc, {})
            rec_ar = float(primary["recommended_ar"])
            q25 = float(dna.get("q25_aspect_ratio", 0.9))
            q75 = float(dna.get("q75_aspect_ratio", 2.1))
            if rec_ar < q25 * 0.60 or rec_ar > max(3.6, q75 * 1.65):
                issues.append(f"Plan-vs-Critic AR conflict: recommended AR={rec_ar} outside {disc} gate [{q25*0.60:.2f}, {max(3.6, q75*1.65):.2f}]")

            append_ledger(ledger_p, {
                "query": q, "discipline": disc,
                "palette_id": primary["palette_id"],
                "topology_id": primary["topology_id"],
                "encoding_id": primary["encoding_id"],
                "exemplar_doi": primary["anchored_exemplar"]["doi"] if primary.get("anchored_exemplar") else None,
                "chart_type": primary["anchored_exemplar"]["chart_type_siglip"] if primary.get("anchored_exemplar") else None,
            })
        except Exception as exc:
            issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")

        results.append({
            "round_id": rid, "batch": 3, "category": "modex_plan_diversity",
            "desc": f"Plan #{k+1} ({df_p.suffix}, {disc}): {q[:36]}",
            "discipline": disc, "expect_pass": True,
            "test_ok": len(issues) == 0,
            "status": "OK" if len(issues) == 0 else "ISSUE_FOUND",
            "verdict": "PASS" if len(issues) == 0 else "FAIL",
            "final_score": 100.0 if len(issues) == 0 else 50.0,
            "l1_score": 100.0, "l2_score": 100.0, "l2_class": "plan_audit",
            "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
            "tofu_count": 0, "tofu_samples": [], "issues": issues,
        })
    return results


# ==============================================================================
# BATCH 4 (Rounds 091-120): Adversarial Critic Torture (15 Valid Edge + 15 Subtle Bugs)
# ==============================================================================
def run_batch_4(tmp: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(404)
    results = []

    # R091-R105: 15 Genuinely Clean, Valid Edge-Case Top-Journal Figures (False-Positive Torture!)
    def _valid_edge(idx: int, stem: Path) -> Tuple[str, str, Path, Path]:
        apply_topjournal_rc()
        if idx == 1:
            # Wide 1x3 AI/CS Triptych (AR ~ 2.55)
            disc, desc = "ai_cs", "Valid wide 1x3 triptych (AR~2.55)"
            fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2), dpi=300)
            for k, ax in enumerate(axes):
                x = np.linspace(0, 5, 30)
                ax.plot(x, np.tanh(x * (0.6 + 0.3 * k)) * 90, color=OKABE_ITO[k], lw=1.6)
                ax.fill_between(x, np.tanh(x * (0.6 + 0.3 * k)) * 85, np.tanh(x * (0.6 + 0.3 * k)) * 93, color=OKABE_ITO[k], alpha=0.18)
                ax.set_title(f"({chr(97+k)}) Task-{k+1}", fontsize=9.2, fontweight="bold", loc="left")
                ax.set_xlabel("Compute Scale", fontsize=8.4); ax.set_ylabel("Score (%)", fontsize=8.4)
                ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#EAEAEA", lw=0.6)
        elif idx == 2:
            # High-whitespace minimalist Econ/Social Event-Study plot (white_ratio ~ 0.90)
            disc, desc = "econ_social", "Valid minimalist Econ event-study (high whitespace)"
            fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=300)
            t = np.arange(-5, 6)
            est = np.array([-0.02, 0.01, -0.01, 0.00, 0.00, 0.18, 0.29, 0.34, 0.31, 0.33, 0.35])
            ci = np.array([0.07]*4 + [0.0] + [0.08]*6)
            ax.axhline(0, color="#7F7F7F", lw=0.9, ls="--"); ax.axvline(-0.5, color=OKABE_ITO[1], lw=0.9, ls=":")
            ax.errorbar(t, est, yerr=ci, fmt="o-", color=OKABE_ITO[0], mfc="#FFFFFF", mew=1.5, ms=5.8, capsize=3.0, lw=1.4)
            ax.set_xlabel("Years Relative to Policy Reform", fontsize=8.8)
            ax.set_ylabel("Estimated Treatment Effect (95% CI)", fontsize=8.8)
            ax.set_title("Dynamic Difference-in-Differences Event Study", fontsize=9.6, fontweight="bold", loc="left")
            ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)
        elif idx == 3:
            # Tall 3x2 Life/Medicine 6-Panel Grid (AR ~ 0.78)
            disc, desc = "life_medicine", "Valid tall 3x2 6-panel synthesis (AR~0.78)"
            fig, axes = plt.subplots(3, 2, figsize=(6.4, 8.0), dpi=300)
            for k, ax in enumerate(axes.ravel()):
                v1, v2 = rng.normal(50, 8, 30), rng.normal(64, 8, 30)
                bp = ax.boxplot([v1, v2], tick_labels=["WT", "KO"], widths=0.45, patch_artist=True)
                for p, c in zip(bp["boxes"], [PASTELS["sky"], PASTELS["coral"]]):
                    p.set_facecolor(c); p.set_edgecolor(CHARCOAL); p.set_linewidth(0.9)
                for med in bp["medians"]:
                    med.set_color(CHARCOAL); med.set_linewidth(1.4)
                ax.set_title(f"({chr(97+k)}) Marker-{k+1}", fontsize=9.0, fontweight="bold", loc="left")
                ax.set_ylabel("Expression", fontsize=8.2)
                ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)
        elif idx == 4:
            # Pure Monochrome + Single Vermilion Focal Series (mean_sat ~ 0.03)
            disc, desc = "physics_astronomy", "Valid monochrome + single focal accent (low saturation)"
            fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
            w_num = np.linspace(400, 900, 200)
            for b in range(4):
                ax.plot(w_num, np.exp(-((w_num - (520 + b * 65)) ** 2) / 1200.0) * (0.5 + 0.1 * b), color="#9BA7B4", lw=1.1, label="Background Modes" if b == 0 else "")
            ax.plot(w_num, np.exp(-((w_num - 650) ** 2) / 800.0) * 0.96, color="#D55E00", lw=1.9, label="Resonant Peak (650 nm)")
            ax.set_xlabel("Wavelength (nm)", fontsize=8.8); ax.set_ylabel("Normalized Intensity (a.u.)", fontsize=8.8)
            ax.set_title("Cavity Photoluminescence Spectrum", fontsize=9.6, fontweight="bold", loc="left")
            ax.legend(frameon=False, fontsize=7.8); ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#EAEAEA", lw=0.6)
        elif idx == 5:
            # Dense 10x14 Blues Heatmap (white_ratio ~ 0.34)
            disc, desc = "chemistry_materials", "Valid dense 10x14 Blues heatmap (low whitespace)"
            fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=300)
            mat = rng.uniform(0.1, 0.95, (10, 14))
            im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=1)
            cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
            cbar.set_label("Conversion Fraction", fontsize=8.2)
            ax.set_xticks(range(14)); ax.set_xticklabels([f"L{i}" for i in range(1, 15)], fontsize=7.5)
            ax.set_yticks(range(10)); ax.set_yticklabels([f"Metal-{i}" for i in range(1, 11)], fontsize=7.8)
            ax.set_title("Combinatorial Ligand–Metal Screening Grid", fontsize=9.5, fontweight="bold", loc="left")
        elif idx in (6, 7, 8, 9, 10):
            # 5 Scattered Pareto frontiers with varying aspect ratios (1.8, 2.0, 2.2, 2.4) across 5 disciplines! (Muse's exact failure class!)
            disc = ["ai_cs", "engineering_agriculture", "multidisciplinary", "chemistry_materials", "earth_climate"][idx - 6]
            ar_t = [1.8, 2.0, 2.15, 1.9, 2.25][idx - 6]
            desc = f"Valid scattered 6-point Pareto ({disc}, figsize AR={ar_t})"
            pts_c = rng.uniform(0.05, 50.0, 6); pts_c.sort()
            pts_s = np.sort(rng.uniform(72.0, 97.5, 6)) + rng.normal(0, 1.2, 6)
            png_p, pdf_p = plot_pareto_efficiency_frontier(
                [f"Sys-{m}" for m in "ABCDEF"], pts_c, pts_s, [2, 4, 7, 11, 16, 22],
                ["Fast", "Fast", "Mid", "Mid", "Heavy", "Heavy"],
                "Compute Cost (GPU·h)", "Target Score (%)", f"Scattered Pareto ({disc})", stem,
            )
            return disc, desc, png_p, pdf_p
        else:
            # idx 11..15: Multi-panel combinations (log-log spectrum, dual violin+scatter, errorbar grid, stacked area, calibration+ROC)
            disc = ["physics_astronomy", "earth_climate", "life_medicine", "engineering_agriculture", "multidisciplinary"][idx - 11]
            desc = f"Valid 2-panel domain synthesis #{idx - 10} ({disc})"
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.4), dpi=300)
            k_freq = np.logspace(0, 2.5, 60)
            a1.loglog(k_freq, 100 * (k_freq ** (-5.0 / 3.0)), color=OKABE_ITO[0], lw=1.7, label="k^(−5/3) Cascade")
            a1.scatter(k_freq[::3], 100 * (k_freq[::3] ** (-5.0 / 3.0)) * rng.uniform(0.82, 1.2, len(k_freq[::3])), s=16, facecolors="#FFFFFF", edgecolors=OKABE_ITO[1], lw=1.2)
            a1.set_xlabel("Wavenumber k", fontsize=8.4); a1.set_ylabel("Energy E(k)", fontsize=8.4)
            a1.set_title("(a) Power-Law Scaling", fontsize=9.2, fontweight="bold", loc="left"); a1.legend(frameon=False, fontsize=7.5)
            cats = ["Q1", "Q2", "Q3", "Q4"]
            a2.bar(cats, [24, 38, 52, 69], yerr=[2.5, 3.1, 2.8, 3.4], width=0.5, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9, capsize=2.8)
            a2.set_xlabel("Regime Quartile", fontsize=8.4); a2.set_ylabel("Flux Amplitude", fontsize=8.4)
            a2.set_title("(b) Quartile Summary", fontsize=9.2, fontweight="bold", loc="left")
            for a in (a1, a2):
                a.spines[["top", "right"]].set_visible(False); a.grid(color="#EAEAEA", lw=0.6)

        fig.tight_layout()
        png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        plt.close(fig)
        return disc, desc, png_p, pdf_p

    for i in range(1, 16):
        rid = f"R{90 + i:03d}"
        stem = tmp / f"{rid}_valid_edge"
        try:
            disc, desc, png_p, pdf_p = _valid_edge(i, stem)
            results.append(_audit_rendered_pair(rid, 4, "valid_edge_fp_check", desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 4, "category": "valid_edge_fp_check", "desc": f"valid edge {i}", "discipline": "multidisciplinary",
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    # R106-R120: 15 Subtle Real Plotting Defects (False-Negative Torture — Critic MUST Block Every Single One!)
    def _subtle_bug(idx: int, stem: Path) -> Tuple[str, str, Path, Path]:
        apply_topjournal_rc()
        fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
        x = np.arange(5)
        y = np.array([42.0, 58.0, 64.0, 71.0, 83.0])
        ax.bar(x, y, width=0.5, color=PASTELS["sky"], edgecolor=CHARCOAL, lw=0.9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x); ax.set_xticklabels([f"Group-{i}" for i in range(1, 6)], fontsize=8.5)
        ax.set_ylabel("Outcome (%)", fontsize=8.8)
        ax.set_title("Subtle Defect Injection Test", fontsize=9.5, fontweight="bold", loc="left")
        dpi_out = 300
        bbox_mode: Optional[str] = "tight"

        if idx == 1:
            desc = "Bug 1: Single colliding annotation pair in PDF"
            ax.text(2.0, 68.0, "p = 0.0012 (significant)", ha="center", fontsize=8.5)
            ax.text(2.05, 68.2, "Δ = +14.8% vs Ctrl", ha="center", fontsize=8.5)
        elif idx == 2:
            desc = "Bug 2: Micro 4.8 pt footnote/tick text (<6.0 pt floor)"
            ax.text(0.5, 78.0, "n = 124 independent replicates", fontsize=4.8)
        elif idx == 3:
            desc = "Bug 3: DejaVu Sans fallback font leak"
            for lbl in ax.get_xticklabels():
                lbl.set_fontname("DejaVu Sans")
        elif idx == 4:
            desc = "Bug 4: Light gray #ECEFF4 background canvas wash"
            fig.patch.set_facecolor("#ECEFF4"); ax.set_facecolor("#ECEFF4")
        elif idx == 5:
            desc = "Bug 5: Dark UI theme canvas (#181C24)"
            fig.patch.set_facecolor("#181C24"); ax.set_facecolor("#181C24")
        elif idx == 6:
            desc = "Bug 6: Low-resolution 95 DPI draft export (570x361 px)"
            dpi_out = 95
        elif idx == 7:
            desc = "Bug 7: Clipped y-axis label outside fixed page border"
            ax.set_ylabel("Very Long Y-Axis Title Shifted Outside Page Margin", fontsize=10, labelpad=48)
            bbox_mode = None
        elif idx == 8:
            desc = "Bug 8: Harsh 6-hue rainbow/jet neon bars"
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
            cols_neon = ["#FF0000", "#FFAA00", "#00FF00", "#00FFFF", "#0000FF", "#FF00FF"]
            ax.bar(range(6), [70, 75, 80, 78, 82, 85], width=0.82, color=cols_neon)
            ax.set_title("Rainbow Neon Bars", fontsize=9.5)
        elif idx == 9:
            desc = "Bug 9: Extreme stretched aspect ratio (AR = 5.2)"
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(10.4, 2.0), dpi=300)
            ax.plot(np.linspace(0, 10, 50), np.sin(np.linspace(0, 10, 50)), color=OKABE_ITO[0])
            bbox_mode = None
        elif idx == 10:
            desc = "Bug 10: Blurry upscaled raster figure"
            png_tmp = stem.parent / f"{stem.name}_raw.png"
            fig.savefig(png_tmp, dpi=45, facecolor="#FFFFFF")
            plt.close(fig)
            from PIL import Image as PILImage
            im_low = PILImage.open(png_tmp).resize((1800, 1140), PILImage.Resampling.BILINEAR)
            png_p = stem.with_suffix(".png")
            pdf_p = stem.with_suffix(".pdf")
            im_low.save(png_p)
            im_low.save(pdf_p, "PDF", resolution=300.0)
            return "multidisciplinary", desc, png_p, pdf_p
        elif idx == 11:
            desc = "Bug 11: Washed-out light-gray text & spines (#9EA6B0)"
            ax.spines["left"].set_color("#B0B7C0"); ax.spines["bottom"].set_color("#B0B7C0")
            ax.tick_params(colors="#B0B7C0"); ax.yaxis.label.set_color("#B0B7C0"); ax.title.set_color("#B0B7C0")
            for bar in ax.patches:
                bar.set_edgecolor("#C5CCD4")
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_color("#B0B7C0")
        elif idx == 12:
            desc = "Bug 12: Overlapping unrotated long x-tick labels"
            ax.set_xticklabels(["Hyperparameter_Config_Alpha", "Hyperparameter_Config_Beta",
                                "Hyperparameter_Config_Gamma", "Hyperparameter_Config_Delta",
                                "Hyperparameter_Config_Epsilon"], fontsize=9.0)
        elif idx == 13:
            desc = "Bug 13: Empty ultra-sparse canvas (>96% empty white)"
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=300)
            ax.plot([0.48, 0.52], [0.48, 0.52], color=OKABE_ITO[0], lw=0.5)
            ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
            bbox_mode = None
        elif idx == 14:
            desc = "Bug 14: Legend text colliding directly with in-plot annotations"
            for xi, yi in zip(x, y):
                ax.text(xi, 43.0, f"Mean={yi:.1f}%", ha="center", fontsize=8.8)
            ax.legend([ax.patches[0]], ["Primary Cohort Mean Outcome (%)"], loc="center", frameon=False, fontsize=9.5)
        else:
            desc = "Bug 15: Unmapped CJK characters forced onto Arial-only PDF (tofu boxes)"
            plt.rcParams["font.sans-serif"] = ["Arial"]
            ax.set_xticklabels(["中文缺字A", "中文缺字B", "中文缺字C", "中文缺字D", "中文缺字E"], fontname="Arial", fontsize=8.5)

        png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        fig.savefig(png_p, dpi=dpi_out, bbox_inches=bbox_mode, pad_inches=0.08 if bbox_mode else 0.0, facecolor=fig.get_facecolor())
        fig.savefig(pdf_p, bbox_inches=bbox_mode, pad_inches=0.08 if bbox_mode else 0.0, facecolor=fig.get_facecolor())
        plt.close(fig)
        return "multidisciplinary", desc, png_p, pdf_p

    for i in range(1, 16):
        rid = f"R{105 + i:03d}"
        stem = tmp / f"{rid}_subtle_bug"
        try:
            disc, desc, png_p, pdf_p = _subtle_bug(i, stem)
            results.append(_audit_rendered_pair(rid, 4, "subtle_bug_fn_check", desc, disc, png_p, pdf_p, expect_pass=False))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 4, "category": "subtle_bug_fn_check", "desc": f"bug {i}", "discipline": "multidisciplinary",
                "expect_pass": False, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    return results


def summarize_results(results: List[Dict[str, Any]], label: str) -> None:
    tot = len(results)
    ok_cnt = sum(1 for r in results if r["test_ok"])
    crashes = [r for r in results if r["status"] == "CRASH"]
    issues = [r for r in results if not r["test_ok"]]
    tofu_hits = [r for r in results if r["expect_pass"] and r["tofu_count"] > 0]
    print(f"\n================ {label} ({tot} ROUNDS) ================")
    print(f"Passed Audit Expectations : {ok_cnt}/{tot} ({ok_cnt/max(1,tot)*100:.1f}%)")
    print(f"Crashes / Exceptions      : {len(crashes)}")
    print(f"Tofu / Missing PDF Glyphs : {len(tofu_hits)}")
    print(f"Total Issues Discovered   : {len(issues)}")
    by_cat = Counter(r["category"] for r in issues)
    if by_cat:
        print("Issues by category        :", dict(by_cat))
    for r in issues:
        print(f"  [{r['round_id']} | B{r['batch']} | {r['category']}] {r['desc']}")
        for msg in r["issues"][:4]:
            print(f"     -> {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=str, default="all", choices=["1", "2", "3", "4", "12", "34", "all"])
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="topjournal_stress120_"))
    all_res: List[Dict[str, Any]] = []
    try:
        if args.batch in ("1", "12", "all"):
            b1 = run_batch_1(tmp)
            summarize_results(b1, "BATCH 1: 6 CORE TEMPLATES x 30 ADVERSE DATA DISTRIBUTIONS")
            all_res.extend(b1)
        if args.batch in ("2", "12", "all"):
            b2 = run_batch_2(tmp)
            summarize_results(b2, "BATCH 2: LINUX FONTS, CJK CHINESE/MATH & SINGLE-COL CONSTRAINTS")
            all_res.extend(b2)
        if args.batch in ("3", "34", "all"):
            b3 = run_batch_3(tmp)
            summarize_results(b3, "BATCH 3: 6 EXTENDED TEMPLATES + 12 MODEX PLAN AUDITS")
            all_res.extend(b3)
        if args.batch in ("4", "34", "all"):
            b4 = run_batch_4(tmp)
            summarize_results(b4, "BATCH 4: ADVERSARIAL CRITIC FALSE-POS / FALSE-NEG TORTURE")
            all_res.extend(b4)

        if len(all_res) > 30:
            summarize_results(all_res, "GRAND TOTAL ACROSS ALL EXECUTED BATCHES")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
