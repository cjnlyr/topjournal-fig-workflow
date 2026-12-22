"""V4.0/V5.0 Adversarial & Integration Audit Suite (24 rounds: V4-01..V4-24).

Covers:
  - All 12 V4.0 extended templates (clean renders + adverse NaN/Inf/edge-case fuzz + CJK labels)
  - Clean 8,000-fig fine-grained SigLIP index integrity (`8,000/8,000`, `>=200` fine centroids, `50` templates in `template_registry.json`)
  - Categorized `corpus_library` filters (`--template`, `--fine-archetype`, `--fine-canonical-only`, cp1252-safe stdout!)
  - Optional `workflow.origin_handoff.export_origin_handoff_pack` UTF-8-SIG CSV + style guide
  - `critic.score_figure` transparent L2 AR-guard reporting (`l2_floor_applied`, `neural_overall_score_raw`)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from corpus_library.fetch_library import filter_figures, load_catalog
from critic.score_figure import evaluate_figure
from templates.extended_templates import (
    plot_clustered_heatmap_annotated,
    plot_dumbbell_slope_paired,
    plot_event_study_did,
    plot_kaplan_meier_survival,
    plot_ridgeline_joyplot,
    plot_roc_pr_calibration,
    plot_sankey_alluvial_flow,
    plot_spectra_peak_deconv,
    plot_ternary_phase_simplex,
    plot_timeseries_ci_ribbon,
    plot_umap_embedding_density,
    plot_volcano_differential,
)
from workflow.origin_handoff import export_origin_handoff_pack


def run_v4_audit() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="topjournal_v4_audit_"))
    rng = np.random.default_rng(404)
    results: List[Dict] = []

    def check(rid: str, desc: str, fn):
        issues: List[str] = []
        try:
            res = fn()
            if isinstance(res, tuple) and len(res) == 3:
                png_p, pdf_p, disc = res
                rep = evaluate_figure(png_p, discipline=disc, pdf_path=pdf_p)
                if rep["verdict"] != "PASS":
                    issues.append(f"verdict={rep['verdict']} final={rep['final_score']} L1={rep['deterministic']['overall_score']} L2={rep['neural_pixel_critic']['neural_overall_score'] if rep['neural_pixel_critic'] else -1}")
                pt = rep["deterministic"]["pdf_typography"]
                if pt.get("has_dejavu_fallback"):
                    issues.append("DejaVu fallback")
                if pt.get("missing_glyph_count", 0) > 0:
                    issues.append(f"Missing glyphs: {pt.get('missing_glyph_samples')}")
                if pt.get("text_collision_count", 0) > 0:
                    issues.append(f"Collisions: {pt.get('text_collision_samples')}")
                if pt.get("box_text_overflow_count", 0) > 0:
                    issues.append(f"Box overflows: {pt.get('box_text_overflow_samples')}")
            elif isinstance(res, list):
                issues.extend(res)
        except Exception as e:
            issues.append(f"CRASH: {type(e).__name__}: {e}")
        results.append({"id": rid, "desc": desc, "ok": len(issues) == 0, "issues": issues})
        tag = "PASS" if not issues else "FAIL"
        print(f"  [{tag}] {rid}: {desc}" + (f" -> {issues}" if issues else ""))

    # V4-01..V4-12: All 12 new templates clean publication check
    check("V4-01", "KM survival + Greenwood CI + at-risk", lambda: (
        *plot_kaplan_meier_survival(["A", "B"], [np.clip(rng.exponential(30, 80), 1, 60), np.clip(rng.exponential(18, 80), 1, 60)], [(rng.random(80) < 0.5).astype(int), (rng.random(80) < 0.7).astype(int)], "Survival Test", tmp / "v01", p_value=0.002),
        "life_medicine",
    ))
    check("V4-02", "Clustered heatmap + dendrograms + group strip", lambda: (
        *plot_clustered_heatmap_annotated(rng.normal(0, 1, (10, 8)), [f"G{i}" for i in range(10)], [f"S{j}" for j in range(8)], "Heatmap Test", tmp / "v02", col_groups=["T"]*4+["C"]*4),
        "life_medicine",
    ))
    check("V4-03", "Volcano differential + non-overlapping callouts", lambda: (
        *plot_volcano_differential([f"M{i}" for i in range(180)], rng.normal(0, 1.4, 180), 10 ** (-rng.uniform(0.1, 6, 180)), "Volcano Test", tmp / "v03"),
        "life_medicine",
    ))
    check("V4-04", "UMAP embedding + KDE contours + composition bar", lambda: (
        *plot_umap_embedding_density(np.vstack([rng.normal([-2, 0], 0.7, (50, 2)), rng.normal([2, 1], 0.7, (50, 2))]), ["C1"]*50+["C2"]*50, "UMAP Test", tmp / "v04"),
        "life_medicine",
    ))
    check("V4-05", "DID event study dynamic ATT + pretrend badge", lambda: (
        *plot_event_study_did([-3, -2, -1, 0, 1, 2, 3], [0.01, -0.02, 0, 0.15, 0.25, 0.31, 0.34], [-0.08, -0.1, 0, 0.05, 0.14, 0.20, 0.22], [0.1, 0.06, 0, 0.25, 0.36, 0.42, 0.46], "DID Test", tmp / "v05", pretrend_p=0.54),
        "econ_social",
    ))
    yt = (rng.random(300) < 0.4).astype(int)
    yp = np.clip(yt * 0.55 + rng.uniform(0, 0.5, 300), 0.01, 0.99)
    check("V4-06", "ROC + PR + Calibration 3-panel clinical benchmark", lambda: (
        *plot_roc_pr_calibration({"ModelA": (yt, yp), "ModelB": (yt, np.clip(yp * 0.7 + 0.1, 0.01, 0.99))}, "ROC/PR/Cal Test", tmp / "v06"),
        "ai_cs",
    ))
    check("V4-07", "Pure-Matplotlib Bezier Sankey alluvial flow", lambda: (
        *plot_sankey_alluvial_flow([["Src1", "Src2"], ["Mid1", "Mid2"], ["Dst1", "Dst2"]], [(0,0,0,20),(0,0,1,10),(0,1,0,15),(0,1,1,12),(1,0,0,22),(1,0,1,13),(1,1,0,10),(1,1,1,12)], "Sankey Test", tmp / "v07"),
        "earth_climate",
    ))
    tp = rng.dirichlet([1.2, 1.2, 1.2], 70)
    check("V4-08", "Equilateral ternary simplex scatter", lambda: (
        *plot_ternary_phase_simplex(tp[:,0], tp[:,1], tp[:,2], tp[:,0]*100, ("A%", "B%", "C%"), "Ternary Test", tmp / "v08"),
        "chemistry_materials",
    ))
    check("V4-09", "Stacked KDE ridgeline joyplot", lambda: (
        *plot_ridgeline_joyplot(["T1", "T2", "T3", "T4"], [rng.normal(10+2*k, 1.8, 80) for k in range(4)], "Score", "Ridgeline Test", tmp / "v09"),
        "econ_social",
    ))
    xt = np.linspace(0, 20, 40)
    check("V4-10", "Time-series CI ribbon + event window + inset zoom", lambda: (
        *plot_timeseries_ci_ribbon(xt, {"G1": (xt*0.2+1, np.full_like(xt, 0.3)), "G2": (xt*0.1+1, np.full_like(xt, 0.25))}, "Month", "Val", "TS Test", tmp / "v10", event_window=(5, 8, "Event"), zoom_xlim=(12, 18)),
        "earth_climate",
    ))
    check("V4-11", "Paired dumbbell + signed delta lollipop", lambda: (
        *plot_dumbbell_slope_paired(["M1", "M2", "M3", "M4", "M5"], [60, 65, 70, 72, 68], [67, 73, 68, 81, 74], "Pre", "Post", "Acc (%)", "Dumbbell Test", tmp / "v11"),
        "ai_cs",
    ))
    bx = np.linspace(280, 292, 180)
    pks = [("C–C", 284.8, 1.0, 0.6), ("C–O", 286.4, 0.48, 0.7), ("C=O", 288.0, 0.28, 0.7)]
    yob = sum(a * np.exp(-0.5 * ((bx - m) / s) ** 2) for _, m, a, s in pks) + rng.normal(0, 0.02, len(bx))
    check("V4-12", "Spectra XPS peak deconvolution + residual", lambda: (
        *plot_spectra_peak_deconv(bx, yob, pks, "Binding Energy (eV)", "Intensity (a.u.)", "XPS Test", tmp / "v12"),
        "chemistry_materials",
    ))

    # V4-13..V4-18: Adverse NaN / zero-variance / single-group / CJK stress tests
    check("V4-13", "Ridgeline NaN + zero-variance constant series", lambda: (
        *plot_ridgeline_joyplot(["Const", "WithNaN", "Normal"], [[5.0]*20, [np.nan, 4.0, 5.0, 6.0, np.inf], rng.normal(6, 1, 30)], "Metric", "Adverse Ridge", tmp / "v13"),
        "multidisciplinary",
    ))
    check("V4-14", "Volcano all-NaN / single-point guard", lambda: (
        *plot_volcano_differential(["A", "B"], [np.nan, 2.0], [np.nan, 0.001], "Adverse Volcano", tmp / "v14"),
        "life_medicine",
    ))
    check("V4-15", "KM survival single group + zero-event censored", lambda: (
        *plot_kaplan_meier_survival(["Censored"], [np.array([5, 10, 15, 20])], [np.array([0, 0, 0, 0])], "Zero-Event KM", tmp / "v15"),
        "life_medicine",
    ))
    check("V4-16", "Spectra CJK bilingual labels (no tofu)", lambda: (
        *plot_spectra_peak_deconv(bx, yob, [("碳碳键", 284.8, 1.0, 0.6), ("碳氧键", 286.4, 0.48, 0.7)], "结合能 (eV)", "相对强度 (a.u.)", "材料光电子能谱分峰拟合", tmp / "v16"),
        "chemistry_materials",
    ))
    check("V4-17", "Ternary zero-sum row guard", lambda: (
        *plot_ternary_phase_simplex([0.0, 1, 2, 3], [0.0, 2, 1, 1], [0.0, 1, 2, 1], [10, 20, 30, 40], ("A", "B", "C"), "Zero-Sum Ternary", tmp / "v17"),
        "chemistry_materials",
    ))
    check("V4-18", "Clustered heatmap 2x2 minimal + NaN guard", lambda: (
        *plot_clustered_heatmap_annotated(np.array([[1.0, np.nan], [2.0, 2.0]]), ["R1", "R2"], ["C1", "C2"], "Minimal Heatmap", tmp / "v18"),
        "multidisciplinary",
    ))

    # V4-19..V4-24: Index, template registry, CP1252 CLI, Origin handoff, transparent L2 guard
    def _chk_idx():
        df = pd.read_parquet(ROOT / "registry" / "enriched_metadata.parquet")
        reg = json.loads((ROOT / "corpus_library" / "template_registry.json").read_text(encoding="utf-8"))
        errs = []
        if len(df) != 8000: errs.append(f"rows={len(df)}")
        if int(df["fine_archetype"].isna().sum()) != 0: errs.append("NaN fine_archetype")
        if int(df["is_fine_canonical"].sum()) < 200: errs.append(f"too few fine centroids: {int(df['is_fine_canonical'].sum())}")
        if reg["n_builtin_templates"] != 50: errs.append(f"templates={reg['n_builtin_templates']}")
        return errs
    check("V4-19", "8,000 clean fine index + >=200 centroids + 50-template registry", _chk_idx)

    def _chk_cat_filters():
        cat = load_catalog()
        errs = []
        if len(filter_figures(cat, template="plot_kaplan_meier_survival")) < 40: errs.append("KM filter < 40")
        if len(filter_figures(cat, fine_archetype="spectra_xrd_ftir_waveform")) < 200: errs.append("spectra filter < 200")
        if len(filter_figures(cat, fine_canonical_only=True)) != cat["n_fine_canonical_centroids"]: errs.append("fine canonical mismatch")
        return errs
    check("V4-20", "corpus_library filters (template/fine-archetype/centroid)", _chk_cat_filters)

    def _chk_cp1252():
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "cp1252"
        p = subprocess.run(
            [sys.executable, "-m", "corpus_library.fetch_library", "--fine-canonical-only", "--dry-run"],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        return [] if (p.returncode == 0 and "Matched" in p.stdout) else [f"rc={p.returncode} err={p.stderr[:200]}"]
    check("V4-21", "fetch_library CP1252 Windows console safety (no star crash)", _chk_cp1252)

    def _chk_origin():
        csv_src = ROOT / "battle_test" / "real_discipline_dna.csv"
        g = export_origin_handoff_pack(csv_src, tmp / "origin_pack", discipline="econ_social")
        errs = []
        if not (tmp / "origin_pack" / "origin_data.csv").exists(): errs.append("missing origin_data.csv")
        if not (tmp / "origin_pack" / "origin_style_guide.json").exists(): errs.append("missing origin_style_guide.json")
        if g["rows"] != 8: errs.append(f"rows={g['rows']}")
        return errs
    check("V4-22", "Optional OriginPro UTF-8-SIG handoff pack exporter", _chk_origin)

    def _chk_l2_transparency():
        r1 = ROOT / "battle_test" / "fig_round1_repaired.png"
        r1p = ROOT / "battle_test" / "fig_round1_repaired.pdf"
        if not r1.exists():
            return []
        rep = evaluate_figure(r1, discipline="multidisciplinary", pdf_path=r1p)
        nc = rep["neural_pixel_critic"]
        errs = []
        if "neural_overall_score_raw" not in nc or "l2_floor_applied" not in nc:
            errs.append("missing transparent L2 guard keys")
        return errs
    check("V4-23", "score_figure transparent L2 raw/effective/floor_applied keys", _chk_l2_transparency)

    def _chk_all_50_importable():
        import importlib
        reg = json.loads((ROOT / "corpus_library" / "template_registry.json").read_text(encoding="utf-8"))
        errs = []
        for fn_name in reg["builtin_templates"]:
            found = False
            for mod_n in (
                "templates.topjournal_styles",
                "templates.extended_templates",
                "templates.extended_templates_v4b",
                "templates.extended_templates_v5",
            ):
                m = importlib.import_module(mod_n)
                if hasattr(m, fn_name):
                    found = True; break
            if not found:
                errs.append(f"Missing template fn: {fn_name}")
        return errs
    check("V4-24", "All 50 templates importable from template_registry.json", _chk_all_50_importable)

    shutil.rmtree(tmp, ignore_errors=True)
    n_pass = sum(1 for r in results if r["ok"])
    print(f"\n================ V4.0 AUDIT TOTAL: {n_pass}/{len(results)} ({n_pass/len(results)*100:.1f}%) ================")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(run_v4_audit())
