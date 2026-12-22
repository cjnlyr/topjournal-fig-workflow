"""Render & Critic-audit all 12 V4.1 templates (#19-#30 -> 30 built-in total)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from critic.score_figure import evaluate_figure
from templates.extended_templates_v4b import (
    plot_bland_altman_agreement,
    plot_bubble_ashby_quadrant,
    plot_confusion_matrix_annotated,
    plot_dual_axis_lag_ccf,
    plot_ecdf_qq_diagnostics,
    plot_phylogenetic_cladogram,
    plot_radar_spider_comparison,
    plot_stacked_area_composition,
    plot_taylor_diagram_skill,
    plot_upset_intersection,
    plot_violin_beeswarm_compact,
    plot_waterfall_shap_bridge,
)

OUT_GAL = ROOT / "docs" / "samples" / "v4b_extended_templates_gallery.jpg"


def main() -> int:
    rng = np.random.default_rng(202612)
    with tempfile.TemporaryDirectory(prefix="tj_v4b_gal_") as td:
        tmp = Path(td)
        specs = []

        # 19. Confusion matrix
        cm = np.array([[86, 6, 4, 2], [5, 79, 9, 4], [3, 8, 82, 5], [2, 3, 6, 88]], float)
        specs.append(("19. Confusion + P/R", "ai_cs", plot_confusion_matrix_annotated(cm, ["Class A", "Class B", "Class C", "Class D"], "Normalized Confusion Matrix with Marginals", tmp / "t19")))
        # 20. Radar spider
        specs.append(("20. Radar Spider", "engineering_agriculture", plot_radar_spider_comparison(["Accuracy", "Latency", "Memory", "Robustness", "Fairness", "Efficiency"], {"V4 Model": [92, 86, 88, 90, 84, 91], "Baseline": [78, 72, 69, 71, 74, 68], "Compact": [84, 94, 95, 79, 80, 92]}, "Multi-Metric Model Trade-off Radar", tmp / "t20")))
        # 21. Stacked area
        yrs = np.arange(2016, 2027)
        specs.append(("21. Stacked Area 100%", "earth_climate", plot_stacked_area_composition(yrs, {"Solar": np.linspace(6, 28, 11), "Wind": np.linspace(10, 26, 11), "Hydro": np.linspace(22, 18, 11), "Nuclear": np.linspace(18, 12, 11), "Fossil": np.linspace(44, 16, 11)}, "Year", "Generation Share (%)", "Power Grid Decarbonization Composition (2016\u20132026)", tmp / "t21")))
        # 22. Ashby quadrant bubble
        n_b = 34
        bx = rng.uniform(1.0, 9.0, n_b)
        by = 0.65 * bx + rng.normal(2.5, 1.3, n_b)
        specs.append(("22. Ashby Quadrant", "chemistry_materials", plot_bubble_ashby_quadrant(bx, by, rng.uniform(10, 90, n_b), [f"M{i}" for i in range(n_b)], rng.choice(["Alloy", "Polymer", "Ceramic"], n_b), "Specific Stiffness (GPa\u00b7cm\u00b3/g)", "Fracture Toughness (MPa\u00b7m\u00bd)", "Ashby Materials Selection Quadrant", tmp / "t22")))
        # 23. UpSet
        inter = [([0], 42), ([1], 31), ([2], 25), ([0, 1], 58), ([0, 2], 29), ([1, 2], 21), ([0, 1, 2], 74), ([0, 3], 18), ([1, 3], 14), ([0, 1, 2, 3], 36)]
        specs.append(("23. UpSet Intersect", "life_medicine", plot_upset_intersection(["RNA-seq", "ATAC-seq", "Proteome", "Metabolome"], inter, "Multi-Omics Feature Set Intersections", tmp / "t23")))
        # 24. Bland-Altman
        ma = rng.uniform(40, 140, 75)
        mb = ma - rng.normal(1.2, 4.1, 75)
        specs.append(("24. Bland\u2013Altman", "life_medicine", plot_bland_altman_agreement(ma, mb, "mmHg", "Method Agreement: Wearable vs Reference Cuff", tmp / "t24")))
        # 25. SHAP Waterfall
        specs.append(("25. SHAP Waterfall", "ai_cs", plot_waterfall_shap_bridge(["Feature A", "Feature B", "Noise", "Prior", "Calib."], [6.4, 4.1, -2.2, 3.3, -0.8], 71.2, "Macro F1 (%)", "SHAP Attribution Bridge from Baseline to V4", tmp / "t25")))
        # 26. ECDF + Q-Q
        ga = rng.normal(5.2, 1.1, 90); gb = rng.normal(4.4, 1.25, 90)
        specs.append(("26. ECDF + Q\u2013Q", "econ_social", plot_ecdf_qq_diagnostics(ga, gb, "Treatment", "Control", "Outcome Score", "Distribution Shift & Normality Diagnostics", tmp / "t26")))
        # 27. Violin + Beeswarm
        gdict = {k: rng.normal(mu, 0.7, 26) for k, mu in [("Ctrl", 2.1), ("Low", 2.9), ("Mid", 3.8), ("High", 4.7)]}
        specs.append(("27. Violin + Swarm", "life_medicine", plot_violin_beeswarm_compact(gdict, "Normalized Expression", "Dose-Response Violin & Beeswarm Comparison", tmp / "t27", p_annot=(0, 3, "p < 0.001"))))
        # 28. Lag CCF
        lags = np.arange(-8, 9)
        ccf = np.exp(-0.5 * ((lags - 2) / 2.2) ** 2) * 0.78 + rng.normal(0, 0.06, len(lags))
        specs.append(("28. Lag Cross-Corr", "earth_climate", plot_dual_axis_lag_ccf(lags, ccf, 0.22, "Lag (months)", "ENSO\u2013Precipitation Cross-Correlation by Lag", tmp / "t28")))
        # 29. Phylogenetic cladogram + trait heatmap
        taxa = ["Taxon A", "Taxon B", "Taxon C", "Taxon D", "Taxon E", "Taxon F", "Taxon G", "Taxon H"]
        tmat = rng.normal(0, 1.0, (8, 5))
        tmat[:3, :2] += 1.8; tmat[3:6, 2:4] += 1.5
        specs.append(("29. Phylo Cladogram", "life_medicine", plot_phylogenetic_cladogram(taxa, tmat, ["T1", "T2", "T3", "T4", "T5"], "Rooted Cladogram & Aligned Trait Heatmap", tmp / "t29")))
        # 30. Taylor diagram
        mods = {"ESM-V4": (0.97, 0.94), "CMIP-A": (1.16, 0.87), "CMIP-B": (0.82, 0.83), "Reanalysis": (1.03, 0.96), "Baseline": (1.28, 0.72)}
        specs.append(("30. Taylor Diagram", "earth_climate", plot_taylor_diagram_skill(mods, 1.0, "Global Precipitation Model Skill (Taylor)", tmp / "t30")))

        results = []
        print("=== 12 NEW V4.1 TEMPLATES (#19-#30) · L1+L2 CRITIC AUDIT ===")
        for label, disc, (png_p, pdf_p) in specs:
            rep = evaluate_figure(png_p, discipline=disc, pdf_path=pdf_p)
            l1 = rep["deterministic"]["overall_score"]
            npc = rep.get("neural_pixel_critic") or {}
            l2 = npc.get("neural_overall_score_raw", npc.get("neural_overall_score", -1.0))
            col = rep["deterministic"]["pdf_typography"].get("text_collision_count", 0)
            bov = rep["deterministic"]["pdf_typography"].get("box_text_overflow_count", 0)
            dj = rep["deterministic"]["pdf_typography"].get("has_dejavu_fallback", False)
            note = " [AR-guard]" if npc.get("l2_floor_applied") else ""
            print(f"  {label:24s} | [{rep['verdict']:4s}] Final={rep['final_score']:5.1f} (L1={l1:5.1f}, L2={l2:5.1f}{note}, col={col}, bov={bov}, DejaVu={dj})")
            if rep["verdict"] != "PASS":
                for d in rep["deterministic"].get("defects", []):
                    print(f"      DEFECT: [{d['severity']}] {d['axis']}: {d['issue']}")
            results.append((label, disc, png_p, rep))

        # Build crisp 3 x 4 contact sheet
        W, H, cols, rows, pad, hdr = 640, 440, 3, 4, 20, 66
        canvas = Image.new("RGB", (cols * W + (cols + 1) * pad, rows * H + (rows + 1) * pad + hdr), "#FFFFFF")
        draw = ImageDraw.Draw(canvas)
        try:
            f_hdr = ImageFont.truetype("arialbd.ttf", 24)
            f_lbl = ImageFont.truetype("arialbd.ttf", 16)
        except Exception:
            f_hdr = ImageFont.load_default(); f_lbl = ImageFont.load_default()
        mean_sc = sum(r["final_score"] for _, _, _, r in results) / len(results)
        all_ok = all(r["verdict"] == "PASS" for _, _, _, r in results)
        draw.text((pad, 20), f"V4.1 Extended Library: Templates #19–#30 (30 Built-In Total · {sum(r['verdict']=='PASS' for _,_,_,r in results)}/12 PASS · Mean {mean_sc:.1f}/100)", fill="#1B222A", font=f_hdr)

        for idx, (label, disc, png_p, rep) in enumerate(results):
            r_i, c_i = divmod(idx, cols)
            x0 = pad + c_i * (W + pad); y0 = hdr + pad + r_i * (H + pad)
            im = Image.open(png_p).convert("RGB")
            im.thumbnail((W - 8, H - 38), Image.Resampling.LANCZOS)
            draw.rectangle([x0, y0, x0 + W, y0 + H - 30], outline="#232B33", width=2)
            canvas.paste(im, (x0 + (W - im.width) // 2, y0 + ((H - 30) - im.height) // 2))
            draw.text((x0 + 2, y0 + H - 24), f"{label}  [{disc}]  {rep['final_score']:.1f}/100", fill="#1B222A", font=f_lbl)

        OUT_GAL.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(OUT_GAL, "JPEG", quality=92)
        print(f"Saved V4.1 gallery -> {OUT_GAL} ({OUT_GAL.stat().st_size/1024:.1f} KB) | ALL_PASS={all_ok}")
        return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
