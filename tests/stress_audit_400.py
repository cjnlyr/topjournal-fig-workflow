"""400-Round (9-Batch) Full Multi-Cycle Adversarial & Real-World Field Regression Suite.

Combines Batches 1-8 (R001-R320) with Batch 9 (R321-R400 = +80 rounds):
  - R321-R330 (10 Real-World Field Regression Rounds):
      * R321: Heterogeneous multi-table nested JSON (`inspect_data_file` + `modex_loop plan`)
              where top-level keys contain unequal-length sub-tables & metadata dicts.
      * R322: Full 4,000-figure v0.2 corpus + 103 canonical centroids + zero pandas FutureWarning check.
      * R323: 4-figure consecutive trajectory/scissors -> comparison -> waterfall -> architecture
              workflow proving 100.0/100 Portfolio Diversity Score & encoding-to-topology coupling
              (`stage_architecture_1to1` -> `wide_1x3_stage_strip`, never `focused_single_dense`).
      * R324: High-pastel 300 DPI double-column (7.5 in) chart with crisp 0.85 pt #11161C strokes
              (`ink_p05_full` full-resolution dark-ink contrast check -> L1=100.0, zero false low-contrast).
      * R325: Ultra-HD 8.8 in @ 300 DPI (2640x1520 px) clean 2-panel figure (`log_width` OOD saturation check).
      * R326: Valid 7.4 in 1:1 4-stage Chinese architecture with wrapped 2-line centered node subtitles (0 box overflow).
      * R327 [Adversarial Defect]: English single-line node subtitle bursting +60 pt past rounded FancyBboxPatch border.
      * R328 [Adversarial Defect]: Chinese single-line node subtitle overflowing shrunk 7.4 in FancyBboxPatch border.
      * R329: Custom double-column (7.5 in) bilingual waterfall bridge with negative Unicode minus (−1.68%) & #11161C borders.
      * R330 [Adversarial Defect]: Narrow closed pastel bar with wide centered interior label bursting past bar borders.
  - R331-R400 (70 Unseen Fresh-Seed Multi-Palette & Multi-Template Monte-Carlo Stress Rounds):
      * Sweeps all 6 curated palette families, 8 disciplines, bilingual CJK + Western labels,
        single-column (3.55 in @ 400 DPI) & double-column (7.4-7.6 in @ 300 DPI) journal layouts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from retrieve_exemplars import load_corpus, retrieve
from templates.topjournal_styles import (
    CHARCOAL,
    OKABE_ITO,
    PASTELS,
    _ensure_glyph_font,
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
from tests.stress_audit_320 import (
    DISCS,
    run_batch_5,
    run_batch_6,
    run_batch_7,
    run_batch_8,
)
from workflow.diversity_engine import PALETTE_FAMILIES, append_ledger, propose_divergent_options
from workflow.modex_loop import inspect_data_file


def run_batch_9(tmp: Path) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    # R321: Heterogeneous multi-table nested JSON (unequal list lengths + dict metadata)
    r321_issues: List[str] = []
    nested_json = tmp / "verified_multi_table_bundle.json"
    nested_payload = {
        "meta": {"project": "longitudinal_audit", "currency": "CNY_M", "verified": True},
        "annual_trajectory": [
            {"year": 2021, "rev_yoy": 28.4, "net_margin": 12.6},
            {"year": 2022, "rev_yoy": 32.1, "net_margin": 13.8},
            {"year": 2023, "rev_yoy": 39.5, "net_margin": 14.9},
            {"year": 2024, "rev_yoy": 21.0, "net_margin": 14.4},
            {"year": 2025, "rev_yoy": 16.8, "net_margin": 12.72},
        ],
        "sub_brand_matrix": [
            {"brand": "Core_A", "share_pct": 71.2, "growth_pct": 14.5},
            {"brand": "Sub_B", "share_pct": 16.4, "growth_pct": 35.2},
            {"brand": "Sub_C", "share_pct": 12.4, "growth_pct": 24.8},
        ],
        "waterfall_bridge_24_25": [
            {"step": "2024 Base", "delta": 14.40},
            {"step": "Gross Margin", "delta": 0.82},
            {"step": "Channel Mix", "delta": -1.45},
            {"step": "R&D Invest", "delta": -0.58},
            {"step": "Tax & Other", "delta": -0.47},
            {"step": "2025 Final", "delta": 12.72},
        ],
    }
    nested_json.write_text(json.dumps(nested_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        prof = inspect_data_file(str(nested_json))
        json.dumps(prof, allow_nan=False)
        if prof.get("format") != "nested_multi_table_json":
            r321_issues.append(f"Expected nested_multi_table_json format, got {prof.get('format')}")
        if set(prof.get("top_level_keys", [])) != set(nested_payload.keys()):
            r321_issues.append(f"Missing top_level_keys: {prof}")
        spec_out = tmp / "r321_spec.json"
        cp = subprocess.run(
            [
                sys.executable, "-m", "workflow.modex_loop", "plan",
                "--query", "营收增速与净利率剪刀差演化及归因瀑布",
                "--discipline", "econ_social",
                "--data", str(nested_json),
                "--out", str(spec_out),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if cp.returncode != 0 or not spec_out.exists():
            r321_issues.append(f"modex_loop plan failed on nested JSON: rc={cp.returncode}, err={cp.stderr[-240:]}")
    except Exception as exc:
        r321_issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
    results.append({
        "round_id": "R321", "batch": 9, "category": "field_regression",
        "desc": "Heterogeneous multi-table nested JSON (unequal list lengths) in inspect_data_file & modex_loop plan",
        "discipline": "econ_social", "expect_pass": True,
        "test_ok": len(r321_issues) == 0, "status": "OK" if not r321_issues else "ISSUE_FOUND",
        "verdict": "PASS" if not r321_issues else "FAIL", "final_score": 100.0 if not r321_issues else 0.0,
        "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": r321_issues,
    })

    # R322: 4,000-row v0.2 corpus + >=100 canonical centroids + zero pandas FutureWarning
    r322_issues: List[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df_c = load_corpus()
            hits = retrieve("multi-panel trajectory margin growth waterfall", discipline="econ_social", top_k=5)
            fw = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        if len(df_c) < 4000:
            r322_issues.append(f"Expected >= 4000 corpus rows, got {len(df_c)}")
        n_canon = int(df_c["is_canonical_exemplar"].sum()) if "is_canonical_exemplar" in df_c.columns else 0
        if n_canon < 100:
            r322_issues.append(f"Expected >= 100 canonical centroids preserved after merge, got {n_canon}")
        if fw:
            r322_issues.append(f"Pandas FutureWarning emitted: {fw[:2]}")
        if not hits:
            r322_issues.append("retrieve() returned empty list")
    except Exception as exc:
        r322_issues.append(f"EXCEPTION: {type(exc).__name__}: {exc}")
    results.append({
        "round_id": "R322", "batch": 9, "category": "field_regression",
        "desc": "4,000-row v0.2 corpus + 103 canonical centroids + zero pandas FutureWarning",
        "discipline": "econ_social", "expect_pass": True,
        "test_ok": len(r322_issues) == 0, "status": "OK" if not r322_issues else "ISSUE_FOUND",
        "verdict": "PASS" if not r322_issues else "FAIL", "final_score": 100.0 if not r322_issues else 0.0,
        "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": r322_issues,
    })

    # R323: 4-figure consecutive real-world rotation -> 100.0/100 Diversity Score & stage_architecture_1to1 -> wide_1x3_stage_strip
    r323_issues: List[str] = []
    led4 = tmp / "field_4fig_ledger.json"
    four_queries = [
        ("revenue growth and net margin scissors trajectory evolution", "econ_social"),
        ("multi-brand market share versus growth rate contrast", "econ_social"),
        ("2024 to 2025 cumulative profit attribution waterfall bridge", "econ_social"),
        ("four-stage closed-loop research verification workflow architecture", "ai_cs"),
    ]
    for step_i, (q_s, d_s) in enumerate(four_queries):
        pl4 = propose_divergent_options(d_s, q_s, [], ledger_path=led4, n_options=3)
        opt_a = pl4["divergent_options"][0]
        if pl4["portfolio_diversity_score"] < 100.0:
            r323_issues.append(f"Step {step_i+1} Diversity Score dropped to {pl4['portfolio_diversity_score']} (<100.0)!")
        if step_i == 0 and opt_a["encoding_id"] != "small_multiples_ribbon":
            r323_issues.append(f"Step 1 trajectory/margin/scissors failed to pick small_multiples_ribbon: got {opt_a['encoding_id']}")
        if opt_a["encoding_id"] == "stage_architecture_1to1" and opt_a["topology_id"] == "focused_single_dense":
            r323_issues.append("Topology mismatch: stage_architecture_1to1 paired with square focused_single_dense (AR=1.08)!")
        if step_i == 3 and opt_a["topology_id"] != "wide_1x3_stage_strip":
            r323_issues.append(f"Step 4 architecture expected wide_1x3_stage_strip, got {opt_a['topology_id']}")
        append_ledger(led4, {
            "query": q_s, "discipline": d_s,
            "palette_id": opt_a["palette_id"], "topology_id": opt_a["topology_id"], "encoding_id": opt_a["encoding_id"],
        })
    results.append({
        "round_id": "R323", "batch": 9, "category": "field_regression",
        "desc": "4-figure consecutive trajectory -> contrast -> waterfall -> architecture (100.0 Diversity & topology coupling)",
        "discipline": "econ_social", "expect_pass": True,
        "test_ok": len(r323_issues) == 0, "status": "OK" if not r323_issues else "ISSUE_FOUND",
        "verdict": "PASS" if not r323_issues else "FAIL", "final_score": 100.0 if not r323_issues else 0.0,
        "l1_score": 100.0, "l2_score": 100.0, "l2_class": "workflow",
        "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False, "tofu_count": 0, "tofu_samples": [], "issues": r323_issues,
    })

    # R324: High-pastel 300 DPI double-column (7.5 in) chart with crisp 0.85 pt #11161C lines (ink_p05_full check)
    stem324 = tmp / "R324_high_pastel_crisp"
    apply_topjournal_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.2), dpi=300)
    cats = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    ax1.bar(cats, [78, 84, 89, 86, 92], width=0.68, color=PASTELS["sky"], edgecolor="#11161C", lw=0.85)
    ax1.set_ylim(0, 105); ax1.set_ylabel("Retention (%)", fontsize=8.5, color="#11161C")
    ax1.set_title("(a) Large Pastel Fill + 0.85pt Dark Stroke", fontsize=9.3, fontweight="bold", loc="left", color="#11161C")
    xg = np.linspace(0, 4, 60)
    ax2.fill_between(xg, 20, 75 + 10 * np.sin(xg), color=PASTELS["lavender"], alpha=0.88, edgecolor="#11161C", lw=0.85)
    ax2.set_ylim(0, 105); ax2.set_xlabel("Quarter Index", fontsize=8.5, color="#11161C")
    ax2.set_title("(b) Dense Pastel Area Band", fontsize=9.3, fontweight="bold", loc="left", color="#11161C")
    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.spines["left"].set_linewidth(0.85); a.spines["bottom"].set_linewidth(0.85)
    fig.tight_layout()
    p324_png, p324_pdf = stem324.with_suffix(".png"), stem324.with_suffix(".pdf")
    fig.savefig(p324_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p324_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    res324 = _audit_rendered_pair("R324", 9, "field_regression", "High-pastel 300 DPI chart with 0.85pt #11161C strokes (ink_p05_full check)", "econ_social", p324_png, p324_pdf, expect_pass=True)
    if res324["l1_score"] < 99.0:
        res324["test_ok"] = False; res324["status"] = "ISSUE_FOUND"
        res324["issues"].append(f"Expected L1 >= 99.0 without washed-out false positive, got L1={res324['l1_score']}")
    results.append(res324)

    # R325: Ultra-HD 8.8 in @ 300 DPI (2640+ px wide) clean 2-panel figure (log_width OOD saturation check)
    stem325 = tmp / "R325_ultrahd_8p8in"
    p325_png, p325_pdf = plot_forest_waterfall_attribution(
        ["Digital R&D", "Supply Chain", "Brand Equity", "Channel Mix", "Scale Economy", "ESG Rating"],
        [0.48, 0.31, 0.55, -0.29, 0.22, 0.18],
        [0.32, 0.16, 0.39, -0.44, 0.08, 0.03],
        [0.64, 0.46, 0.71, -0.14, 0.36, 0.33],
        ["2024 Base", "+R&D", "+Brand", "−Channel", "+Scale", "+ESG", "2025 Final"],
        [0.0, 4.2, 5.1, -2.4, 1.9, 1.1, 0.0],
        64.0,
        "Wide 8.6+ Inch 300 DPI Attribution Audit",
        stem325,
    )
    results.append(_audit_rendered_pair("R325", 9, "field_regression", "Ultra-HD >2500px wide 300 DPI 2-panel composite (log_width OOD check)", "econ_social", p325_png, p325_pdf, expect_pass=True))

    # R326: Valid 7.4 in 1:1 4-stage Chinese architecture with wrapped 2-line centered subtitles (0 box overflow)
    stem326 = tmp / "R326_valid_cjk_2line_arch"
    apply_topjournal_rc()
    _ensure_glyph_font("四阶段数据核验与反趋同制图闭环 原始多表校验 双行居中副标题")
    x_sp, y_sp = 11.2, 5.2
    sc_p = 7.4 / x_sp
    fig, ax = plt.subplots(figsize=(x_sp * sc_p, y_sp * sc_p), dpi=300)
    ax.set_xlim(0, x_sp); ax.set_ylim(0, y_sp); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.35, 4.78, "四阶段数据核验与反趋同科研制图闭环", fontsize=9.5, fontweight="bold", color=CHARCOAL)
    tones4 = ["sky", "lavender", "mint", "amber"]
    for idx_s in range(4):
        bx0 = 0.35 + idx_s * 2.72
        ax.text(bx0 + 1.18, 4.18, f"({chr(97+idx_s)}) 阶段 {idx_s+1}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=CHARCOAL)
        for idx_n in range(2):
            by0 = 2.65 - idx_n * 1.55
            box = FancyBboxPatch(
                (bx0, by0), 2.36, 1.18,
                boxstyle="round,pad=0.0,rounding_size=0.065",
                facecolor=PASTELS[tones4[idx_s]], edgecolor=CHARCOAL, lw=1.05,
            )
            ax.add_patch(box)
            ax.text(bx0 + 1.18, by0 + 0.84, f"核心模块 {idx_s+1}.{idx_n+1}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=CHARCOAL)
            ax.text(bx0 + 1.18, by0 + 0.34, "多表数据一致性校验\n双行居中无溢出排版", ha="center", va="center", fontsize=6.6, linespacing=1.45, color=CHARCOAL)
    p326_png, p326_pdf = stem326.with_suffix(".png"), stem326.with_suffix(".pdf")
    fig.savefig(p326_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p326_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    results.append(_audit_rendered_pair("R326", 9, "field_regression", "Valid 7.4in 1:1 Chinese 4-stage architecture with 2-line wrapped node subtitles", "ai_cs", p326_png, p326_pdf, expect_pass=True))

    # R327 [Adversarial Defect]: English single-line node subtitle bursting +60 pt past rounded FancyBboxPatch border
    stem327 = tmp / "R327_defect_en_box_overflow"
    apply_topjournal_rc()
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=300)
    ax.set_xlim(0, 7.2); ax.set_ylim(0, 3.8); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.4, 3.4, "Architecture Node Border Overflow Defect Test", fontsize=9.5, fontweight="bold", color=CHARCOAL)
    for idx_s, tn in enumerate(["sky", "mint"]):
        bx0 = 0.6 + idx_s * 3.3
        box = FancyBboxPatch((bx0, 1.2), 2.1, 1.3, boxstyle="round,pad=0.0,rounding_size=0.065",
                             facecolor=PASTELS[tn], edgecolor=CHARCOAL, lw=1.05)
        ax.add_patch(box)
        ax.text(bx0 + 1.05, 2.05, f"Stage {idx_s+1} Core", ha="center", va="center", fontsize=8.2, fontweight="bold", color=CHARCOAL)
        ax.text(bx0 + 1.05, 1.55, "Unwrapped Ultra-Long Subtitle Text Bursting Right Through Box Borders",
                ha="center", va="center", fontsize=8.0, color=CHARCOAL)
    p327_png, p327_pdf = stem327.with_suffix(".png"), stem327.with_suffix(".pdf")
    fig.savefig(p327_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p327_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    results.append(_audit_rendered_pair("R327", 9, "field_regression_defect", "Defect: English node subtitle bursting +60pt outside rounded FancyBboxPatch", "ai_cs", p327_png, p327_pdf, expect_pass=False))

    # R328 [Adversarial Defect]: Chinese single-line subtitle overflowing shrunk 7.4 in FancyBboxPatch border (Fig 4 Draft 1 bug!)
    stem328 = tmp / "R328_defect_cjk_box_overflow"
    apply_topjournal_rc()
    _ensure_glyph_font("缩画布后单行超长中文副标题撑破圆角方框边界测试")
    fig, ax = plt.subplots(figsize=(7.4, 3.7), dpi=300)
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 5.6); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.4, 5.0, "架构图缩画布后中文副标题溢出圆角框测试", fontsize=9.4, fontweight="bold", color=CHARCOAL)
    for idx_s, tn in enumerate(["sky", "lavender", "coral"]):
        bx0 = 0.5 + idx_s * 3.55
        box = FancyBboxPatch((bx0, 1.8), 2.15, 1.35, boxstyle="round,pad=0.0,rounding_size=0.065",
                             facecolor=PASTELS[tn], edgecolor=CHARCOAL, lw=1.05)
        ax.add_patch(box)
        ax.text(bx0 + 1.075, 2.72, f"核心模块 {idx_s+1}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=CHARCOAL)
        ax.text(bx0 + 1.075, 2.20, "单行超长中文副标题在缩窄双栏画布后直接撑出圆角方框左右边界",
                ha="center", va="center", fontsize=7.6, color=CHARCOAL)
    p328_png, p328_pdf = stem328.with_suffix(".png"), stem328.with_suffix(".pdf")
    fig.savefig(p328_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p328_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    results.append(_audit_rendered_pair("R328", 9, "field_regression_defect", "Defect: Chinese single-line subtitle bursting outside shrunk 7.4in FancyBboxPatch", "ai_cs", p328_png, p328_pdf, expect_pass=False))

    # R329: Custom double-column (7.5 in) bilingual waterfall bridge with Unicode minus (−1.68%) & wide 0.68 bars
    stem329 = tmp / "R329_valid_bilingual_waterfall"
    apply_topjournal_rc()
    _ensure_glyph_font("2024基准 毛利提升 渠道投放 研发投入 2025净利率 同比 −1.68%")
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    steps_w = ["2024基准", "+毛利优化", "−渠道费用", "−研发投入", "2025终值"]
    bottoms_w = [0.0, 14.40, 13.77, 12.72, 0.0]
    heights_w = [14.40, 0.82, 1.45, 1.05, 12.72]
    cols_w = [PASTELS["slate"], PASTELS["mint"], PASTELS["coral"], PASTELS["coral"], PASTELS["sky"]]
    xw = np.arange(len(steps_w))
    ax.bar(xw, heights_w, bottom=bottoms_w, width=0.66, color=cols_w, edgecolor="#11161C", lw=0.95)
    for xi, b0, h0, lbl_v in zip(xw, bottoms_w, heights_w, ["14.40%", "+0.82%", "−1.45%", "−1.05%", "12.72%"]):
        ax.text(xi, b0 + h0 + 0.35, lbl_v, ha="center", va="bottom", fontsize=7.8, color="#11161C")
    ax.set_xticks(xw); ax.set_xticklabels(steps_w, fontsize=8.3)
    ax.set_ylim(0, 18.2); ax.set_ylabel("净利率归因 (%)", fontsize=8.6)
    ax.set_title("2024→2025 累计归因瀑布桥（同比 −1.68%）", fontsize=9.5, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#EAEAEA", lw=0.6)
    fig.tight_layout()
    p329_png, p329_pdf = stem329.with_suffix(".png"), stem329.with_suffix(".pdf")
    fig.savefig(p329_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p329_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    results.append(_audit_rendered_pair("R329", 9, "field_regression", "Valid 7.5in bilingual waterfall bridge (width=0.66, −1.68% Unicode minus, #11161C)", "econ_social", p329_png, p329_pdf, expect_pass=True))

    # R330 [Adversarial Defect]: Narrow closed pastel bar with wide centered interior label bursting past bar borders
    stem330 = tmp / "R330_defect_narrow_bar_overflow"
    apply_topjournal_rc()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    xb = np.arange(3)
    hb = [65.0, 74.0, 82.0]
    ax.bar(xb, hb, width=0.26, color=PASTELS["coral"], edgecolor=CHARCOAL, lw=1.0)
    for xi, hi in zip(xb, hb):
        ax.text(xi, hi * 0.5, f"YoY Delta = −16.85% (p<0.01)", ha="center", va="center", fontsize=8.5, color=CHARCOAL)
    ax.set_xticks(xb); ax.set_xticklabels(["Seg-A", "Seg-B", "Seg-C"], fontsize=8.4)
    ax.set_ylim(0, 96); ax.set_ylabel("Margin (%)", fontsize=8.5)
    ax.set_title("Narrow Bar Interior Label Overflow Defect", fontsize=9.4, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p330_png, p330_pdf = stem330.with_suffix(".png"), stem330.with_suffix(".pdf")
    fig.savefig(p330_png, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    fig.savefig(p330_pdf, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
    plt.close(fig)
    results.append(_audit_rendered_pair("R330", 9, "field_regression_defect", "Defect: Narrow closed pastel bar with wide interior centered label bursting borders", "econ_social", p330_png, p330_pdf, expect_pass=False))

    # R331-R400 (70 Unseen Fresh-Seed Multi-Palette & Multi-Template Monte-Carlo Stress Rounds)
    pal_keys = list(PALETTE_FAMILIES.keys())
    for k in range(70):
        rid = f"R{331 + k:03d}"
        disc = DISCS[k % len(DISCS)]
        pal_id = pal_keys[k % len(pal_keys)]
        pal = PALETTE_FAMILIES[pal_id]
        f_rng = np.random.default_rng(77000 + k)
        use_cjk = (k % 3 == 0)
        mode = k % 7
        stem = tmp / f"{rid}_unseen_mc_m{mode}"
        desc = f"Unseen Seed #{k+1} ({pal_id}, {disc}, mode={mode+1}, cjk={use_cjk})"
        try:
            if mode == 0:
                ng = int(f_rng.integers(3, 7))
                grps = [f"队列组_{i+1}" if use_cjk else f"Treatment_{i+1}" for i in range(ng)]
                samps = [f_rng.normal(25.0 + i * 6.5, 4.2, int(f_rng.integers(18, 65))) for i in range(ng)]
                png_p, pdf_p = plot_raincloud_paired_delta(grps, samps, "临床终点 (%)" if use_cjk else "Endpoint (%)", desc[:32], stem)
            elif mode == 1:
                nm = int(f_rng.integers(4, 9))
                costs = 10 ** f_rng.uniform(-1.8, 1.9, nm)
                scores = f_rng.uniform(68.0, 98.5, nm)
                sizes = f_rng.uniform(2.0, 180.0, nm)
                fams = [f"簇-{i%3}" if use_cjk else f"Cluster-{i%3}" for i in range(nm)]
                mdls = [f"模型-{i+1}" if use_cjk else f"Model_{i+1}" for i in range(nm)]
                png_p, pdf_p = plot_pareto_efficiency_frontier(mdls, costs, scores, sizes, fams, "延迟 (ms)" if use_cjk else "Latency (ms)", "精度 (%)" if use_cjk else "Accuracy (%)", desc[:32], stem)
            elif mode == 2:
                na = int(f_rng.integers(5, 9))
                q25 = f_rng.uniform(0.35, 0.52, na)
                q75 = f_rng.uniform(0.68, 0.86, na)
                sdict = {
                    ("本工作" if use_cjk else "Proposed"): f_rng.uniform(0.70, 0.94, na).tolist(),
                    ("基线" if use_cjk else "Baseline"): f_rng.uniform(0.38, 0.66, na).tolist(),
                }
                mlbls = [f"指标_{i+1}" if use_cjk else f"Metric_{i+1}" for i in range(na)]
                png_p, pdf_p = plot_polar_dna_reference_ring(mlbls, q25, q75, sdict, desc[:32], stem)
            elif mode == 3:
                nd = int(f_rng.integers(4, 9))
                mat = np.corrcoef(f_rng.normal(size=(nd, 65)))
                pmat = np.where(np.abs(mat) > 0.30, 0.003, 0.22)
                dlbls = [f"因子_{i+1}" if use_cjk else f"Factor_{i+1}" for i in range(nd)]
                png_p, pdf_p = plot_split_triangle_dual_matrix(dlbls, mat, pmat, desc[:32], stem)
            elif mode == 4:
                nst = int(f_rng.integers(2, 5))
                tones = ["sky", "lavender", "mint", "amber", "coral", "slate"]
                stgs = [{
                    "header": f"({chr(97+si)}) {'阶段' if use_cjk else 'Phase'} {si+1}",
                    "nodes": [{
                        "title": f"{'子模块' if use_cjk else 'Block'} {si+1}.{ni+1}",
                        "detail": f"{'通道' if use_cjk else 'Ch'} {32*(ni+1)} · Norm",
                        "tone": tones[(si + ni) % len(tones)],
                    } for ni in range(int(f_rng.integers(1, 4)))]
                } for si in range(nst)]
                legs = [(f"{'类别' if use_cjk else 'Type'}-{ti+1}", tones[ti]) for ti in range(int(f_rng.integers(2, 6)))]
                png_p, pdf_p = plot_nature_stage_architecture(stgs, legs, desc[:32], stem)
            elif mode == 5:
                nf = int(f_rng.integers(4, 9))
                nw = int(f_rng.integers(5, 8))
                betas = f_rng.uniform(-0.65, 0.95, nf)
                spr = f_rng.uniform(0.12, 0.26, nf)
                facs = [f"解释变量_{i+1}" if use_cjk else f"Variable_{i+1}" for i in range(nf)]
                stps = ["基准" if use_cjk else "Base"] + [f"+S{i}" for i in range(1, nw - 1)] + ["终值" if use_cjk else "Final"]
                dels = [0.0] + f_rng.uniform(-2.5, 7.5, nw - 2).tolist() + [0.0]
                png_p, pdf_p = plot_forest_waterfall_attribution(facs, betas, betas - spr, betas + spr, stps, dels, 60.0, desc[:32], stem)
            else:
                # Custom double-column (7.45 in) multi-palette scissors trajectory + residual bar synthesis
                apply_topjournal_rc()
                if use_cjk:
                    _ensure_glyph_font("时序演化与剪刀差 营收增速 净利率 差值分解 年度")
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.45, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
                yrs = np.arange(2020, 2026)
                s1 = 18.0 + np.cumsum(f_rng.normal(1.8, 3.0, len(yrs)))
                s2 = 11.0 + np.cumsum(f_rng.normal(0.6, 1.6, len(yrs)))
                acc = pal["accents"]
                pas = pal["pastels"]
                ax1.fill_between(yrs, s2, s1, color=pas[0], alpha=0.55, label="剪刀差带" if use_cjk else "Scissors Band")
                ax1.plot(yrs, s1, "o-", color=acc[0], mfc="#FFFFFF", mew=1.5, ms=5.5, lw=1.6, label="营收增速" if use_cjk else "Growth A")
                ax1.plot(yrs, s2, "s--", color=acc[1], mfc="#FFFFFF", mew=1.5, ms=5.2, lw=1.5, label="净利率" if use_cjk else "Margin B")
                ax1.set_xlabel("年度" if use_cjk else "Year", fontsize=8.5)
                ax1.set_ylabel("比率 (%)" if use_cjk else "Rate (%)", fontsize=8.5)
                ax1.set_title("(a) " + ("时序剪刀差演化" if use_cjk else "Scissors Trajectory"), fontsize=9.3, fontweight="bold", loc="left")
                ax1.legend(frameon=False, fontsize=7.3, loc="best")
                gap_v = s1 - s2
                ax2.bar([str(y)[-2:] for y in yrs], gap_v, width=0.58, color=pas[2], edgecolor=CHARCOAL, lw=0.9)
                ax2.axhline(0.0, color="#7F7F7F", lw=0.8, ls="--")
                ax2.set_xlabel("年度" if use_cjk else "Year", fontsize=8.5)
                ax2.set_ylabel("差值 (pp)" if use_cjk else "Spread (pp)", fontsize=8.5)
                ax2.set_title("(b) " + ("差值分解" if use_cjk else "Spread Attribution"), fontsize=9.3, fontweight="bold", loc="left")
                for a in (ax1, ax2):
                    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#EAEAEA", lw=0.6)
                fig.tight_layout()
                png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
                fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
                fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.10, facecolor="#FFFFFF")
                plt.close(fig)

            results.append(_audit_rendered_pair(rid, 9, "unseen_palette_mc", desc, disc, png_p, pdf_p, expect_pass=True))
        except Exception as exc:
            results.append({
                "round_id": rid, "batch": 9, "category": "unseen_palette_mc", "desc": desc, "discipline": disc,
                "expect_pass": True, "test_ok": False, "status": "CRASH",
                "verdict": "CRASH", "final_score": 0.0, "l1_score": 0.0, "l2_score": 0.0,
                "l2_class": "crash", "pdf_collisions": 0, "pdf_clipped": 0, "dejavu": False,
                "tofu_count": 0, "tofu_samples": [], "issues": [f"EXCEPTION: {type(exc).__name__}: {exc}"],
            })

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="400-Round Multi-Cycle Adversarial & Real-World Regression Suite.")
    ap.add_argument("--batch", type=str, default="all", help="Comma-separated batch ids (1..9) or 'all'")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="topjournal_stress400_"))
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
        ("9", run_batch_9, "BATCH 9 (R321-R400): FIELD BUG REGRESSIONS + 70 UNSEEN PALETTE/SEED SWEEPS"),
    ]
    selected = {x.strip() for x in args.batch.split(",")} if args.batch != "all" else {b for b, _, _ in runners}
    try:
        for b_id, fn, title in runners:
            if b_id in selected:
                res = fn(tmp)
                summarize_results(res, title)
                all_res.extend(res)
        if len(all_res) > 80:
            summarize_results(all_res, f"GRAND TOTAL ACROSS {len(all_res)} EXECUTED ROUNDS")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
