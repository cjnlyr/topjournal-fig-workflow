"""Render & Critic-audit all 20 V5.0 templates (#31-#50 -> 50 built-in total) + panel_composer demo."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from critic.score_figure import evaluate_figure
from templates.extended_templates_v5 import (
    plot_attention_token_map,
    plot_cumulative_incidence,
    plot_dose_response_4pl,
    plot_dual_dist_box_ecdf,
    plot_enrichment_dotplot,
    plot_hyperparam_sensitivity_grid,
    plot_lorenz_gini,
    plot_loss_landscape_contour,
    plot_manhattan_gwas,
    plot_marginal_effects_hist,
    plot_rdd_discontinuity,
    plot_research_timeline_gantt,
    plot_scaling_law_loglog,
    plot_scrna_dotplot_matrix,
    plot_spec_curve_coefplot,
    plot_stacked_spectra_waterfall,
    plot_streamplot_vector_field,
    plot_subgroup_forest_interaction,
    plot_ternary_contour_filled,
    plot_wind_rose_polar,
)
from workflow.panel_composer import compose_multipanel

OUT_GAL = ROOT / "docs" / "samples" / "v5_extended_templates_gallery.jpg"
OUT_COMP = ROOT / "docs" / "samples" / "multipanel_composer_demo.jpg"


def main() -> int:
    rng = np.random.default_rng(202650)
    with tempfile.TemporaryDirectory(prefix="tj_v5_gal_") as td:
        tmp = Path(td)
        specs = []

        # 31. Enrichment dotplot
        specs.append(("31. GO/KEGG DotPlot", "life_medicine", plot_enrichment_dotplot(
            ["Cytokine signaling", "Oxidative phosph.", "Cell cycle G2/M", "T-cell activation", "DNA repair", "ECM remodeling", "Apoptosis", "Angiogenesis"],
            [0.14, 0.22, 0.19, 0.26, 0.11, 0.17, 0.15, 0.21], [14, 28, 22, 34, 9, 18, 16, 25], [2.4, 5.1, 4.3, 6.2, 1.9, 3.6, 3.1, 4.8],
            "Pathway Enrichment Analysis (Top Terms)", tmp / "t31")))
        # 32. Manhattan GWAS
        ch = np.repeat(np.arange(1, 13), 45)
        pos = np.tile(np.linspace(0, 100, 45), 12)
        pv = 10.0 ** (-rng.exponential(1.1, len(ch)))
        pv[110] = 1e-11; pv[111] = 3e-9; pv[320] = 4e-10; pv[480] = 2e-8
        specs.append(("32. GWAS Manhattan", "life_medicine", plot_manhattan_gwas(ch, pos, pv, "Genome-Wide Association Scan (12 Chr.)", tmp / "t32")))
        # 33. Dose-response 4PL
        ld = np.array([-9, -8.3, -7.7, -7.1, -6.5, -5.9, -5.3, -4.7])
        def _dr(x, ic, h): return 5.0 + 95.0 / (1.0 + 10.0 ** ((ic - x) * h))
        specs.append(("33. 4PL IC50 Curve", "chemistry_materials", plot_dose_response_4pl(
            ld, {"Compound A": (_dr(ld, -7.2, -1.1) + rng.normal(0, 2.2, 8), np.full(8, 3.5)),
                 "Compound B": (_dr(ld, -6.1, -0.95) + rng.normal(0, 2.2, 8), np.full(8, 3.8))},
            "log$_{10}$ [Inhibitor] (M)", "Cell Viability (%)", "4-Parameter Logistic Dose\u2013Response Fit", tmp / "t33")))
        # 34. Cumulative incidence
        tt = np.linspace(0, 60, 25)
        specs.append(("34. Cum. Incidence", "life_medicine", plot_cumulative_incidence(
            tt, {"Primary event": (0.42 * (1 - np.exp(-tt / 22)), np.full(25, 0.03)),
                 "Competing risk": (0.18 * (1 - np.exp(-tt / 30)), np.full(25, 0.02))},
            "Follow-Up Time (months)", "Competing-Risks Cumulative Incidence", tmp / "t34")))
        # 35. scRNA dotplot
        specs.append(("35. scRNA DotPlot", "life_medicine", plot_scrna_dotplot_matrix(
            ["T-Cell", "B-Cell", "Myeloid", "NK", "Epithelial"], ["CD3D", "MS4A1", "LYZ", "NKG7", "EPCAM", "CCR7", "GNLY", "HLA-DRA"],
            rng.uniform(10, 95, (5, 8)), rng.normal(0, 1.1, (5, 8)), "Single-Cell Marker Gene Expression", tmp / "t35")))
        # 36. Spec curve coefplot
        n_m = 20
        est = rng.normal(0.18, 0.08, n_m); ci = rng.uniform(0.05, 0.11, n_m)
        smat = rng.uniform(0, 1, (5, n_m)) > 0.45
        specs.append(("36. Spec Curve", "econ_social", plot_spec_curve_coefplot(
            est, ci, smat, ["Year FE", "Region FE", "Cluster SE", "Controls", "Winsorized"],
            "Effect Estimate (95% CI)", "Multiverse Specification Curve (20 Models)", tmp / "t36")))
        # 37. RDD discontinuity
        xr = rng.uniform(-5, 5, 160)
        yr = 2.0 + 0.4 * xr + 2.8 * (xr >= 0) + rng.normal(0, 0.65, 160)
        specs.append(("37. RDD Cutoff", "econ_social", plot_rdd_discontinuity(xr, yr, 0.0, "Running Variable (centered)", "Outcome Score", "Regression Discontinuity Treatment Jump", tmp / "t37")))
        # 38. Lorenz Gini
        specs.append(("38. Lorenz + Gini", "econ_social", plot_lorenz_gini(
            {"2020 Baseline": rng.lognormal(0, 0.85, 400), "2025 Post-Policy": rng.lognormal(0, 0.52, 400)},
            "Income Distribution Lorenz Curve", tmp / "t38")))
        # 39. Marginal effects + hist
        zg = np.linspace(-2, 2, 40)
        specs.append(("39. Marginal Effect", "econ_social", plot_marginal_effects_hist(
            zg, 0.35 + 0.28 * zg, 0.16 + 0.04 * zg**2, rng.normal(0, 0.9, 250),
            "Moderator (Z-score)", "Marginal Effect of Treatment", "Interaction Effect Over Moderator Density", tmp / "t39")))
        # 40. Scaling law log-log
        cs = np.logspace(17, 23, 8)
        specs.append(("40. Scaling Law", "ai_cs", plot_scaling_law_loglog(
            {"Dense": (cs, 18.0 * (cs / 1e17) ** -0.095 * rng.uniform(0.96, 1.04, 8)),
             "MoE-V4": (cs, 14.5 * (cs / 1e17) ** -0.105 * rng.uniform(0.96, 1.04, 8))},
            "Training Compute (FLOPs)", "Validation Loss", "Compute-Optimal Power-Law Scaling", tmp / "t40")))
        # 41. Attention token map
        tks = ["[CLS]", "The", "model", "attends", "strongly", "to", "key", "genes", "."]
        am = rng.dirichlet(np.ones(len(tks)) * 0.7, size=len(tks))
        specs.append(("41. Attention Map", "ai_cs", plot_attention_token_map(am, tks, "Multi-Head Token Attention & Sink Strip", tmp / "t41")))
        # 42. Loss landscape contour
        gx = np.linspace(-2, 2, 40); gy = np.linspace(-2, 2, 40)
        XX, YY = np.meshgrid(gx, gy)
        ZZ = 0.7 * XX**2 + 1.4 * YY**2 + 0.25 * np.sin(2.5 * XX) * np.cos(2.5 * YY)
        ts = np.linspace(0, 1, 14)
        specs.append(("42. Loss Landscape", "ai_cs", plot_loss_landscape_contour(
            gx, gy, ZZ, -1.7 * (1 - ts)**1.3, 1.5 * (1 - ts)**1.1, "2D Loss Landscape & Optimization Path", tmp / "t42")))
        # 43. Hyperparam sensitivity grid
        hmat = np.array([[79.1, 82.4, 84.0, 82.1], [81.5, 86.3, 88.2, 85.4], [80.2, 85.0, 87.1, 83.9], [77.8, 81.9, 83.3, 80.5]])
        specs.append(("43. Hyperparam Grid", "ai_cs", plot_hyperparam_sensitivity_grid(
            ["1e-4", "3e-4", "1e-3", "3e-3"], ["16", "32", "64", "128"], hmat, "Batch Size", "Learning Rate", "Hyperparameter Grid & Marginal Means", tmp / "t43")))
        # 44. Wind rose polar
        specs.append(("44. Wind Rose Polar", "earth_climate", plot_wind_rose_polar(
            rng.normal(220, 52, 400), rng.gamma(2.5, 2.8, 400), "Annual Wind Direction & Speed Rose", tmp / "t44")))
        # 45. Stacked spectra waterfall
        tw = np.linspace(10, 70, 200)
        def _pk(mu, amp, sd): return amp * np.exp(-0.5 * ((tw - mu) / sd) ** 2)
        specs.append(("45. Stacked Spectra", "chemistry_materials", plot_stacked_spectra_waterfall(
            tw, {"Pristine": _pk(26, 1.0, 1.4) + _pk(44, 0.7, 1.6),
                 "Annealed": _pk(26.8, 1.1, 1.2) + _pk(44.5, 0.85, 1.3),
                 "Doped 5%": _pk(27.5, 1.2, 1.3) + _pk(45.2, 0.9, 1.4)},
            "2\u03b8 (degrees)", "Stacked XRD Diffraction Patterns", tmp / "t45", guide_xs=[26.0, 44.0])))
        # 46. Streamplot vector field
        ux = np.linspace(-2, 2, 25); uy = np.linspace(-2, 2, 25)
        UX, UY = np.meshgrid(ux, uy)
        specs.append(("46. Streamplot Field", "physics_astronomy", plot_streamplot_vector_field(
            ux, uy, -1 - UX**2 + UY, 1 + UX - UY**2, "2D Velocity Potential & Streamlines", tmp / "t46")))
        # 47. Ternary filled contour
        raw_c = rng.dirichlet([1.2, 1.2, 1.2], size=65)
        vals_c = 85.0 - 90.0 * ((raw_c[:, 0] - 0.35)**2 + (raw_c[:, 1] - 0.40)**2)
        specs.append(("47. Ternary Contour", "chemistry_materials", plot_ternary_contour_filled(
            raw_c, vals_c, ("Fe", "Co", "Ni"), "Selectivity (%)", "Filled Ternary Catalyst Phase Contour", tmp / "t47")))
        # 48. Research timeline Gantt
        specs.append(("48. Timeline Gantt", "engineering_agriculture", plot_research_timeline_gantt(
            [("Data curation", 0, 2.5, "Phase 1"), ("Model training", 2.0, 3.0, "Phase 2"),
             ("Adversarial audit", 4.5, 2.0, "Phase 2"), ("Field validation", 6.0, 2.8, "Phase 3"), ("Manuscript", 8.0, 2.0, "Phase 4")],
            "Timeline (months)", "Project Milestones & Phase Gantt", tmp / "t48", now_x=6.2)))
        # 49. Dual Box + ECDF
        specs.append(("49. Box + ECDF Dual", "econ_social", plot_dual_dist_box_ecdf(
            {"Base": rng.normal(48, 8, 35), "Method A": rng.normal(57, 7, 35), "Method B": rng.normal(64, 6.5, 35)},
            "Efficiency Score", "Dual Distribution Summary (Box & ECDF)", tmp / "t49")))
        # 50. Subgroup forest interaction
        specs.append(("50. Subgroup Forest", "life_medicine", plot_subgroup_forest_interaction(
            [("Overall", 1240, 0.74, 0.65, 0.85, "\u2014"),
             ("Age < 65", 690, 0.69, 0.58, 0.82, "0.24"),
             ("Age >= 65", 550, 0.80, 0.66, 0.97, ""),
             ("Female", 610, 0.72, 0.60, 0.86, "0.68"),
             ("Male", 630, 0.76, 0.64, 0.91, "")],
            "Hazard Ratio (95% CI)", "Subgroup Treatment Effect & Interaction", tmp / "t50", null_x=1.0)))

        results = []
        print("=== 20 NEW V5.0 TEMPLATES (#31-#50 -> 50 TOTAL) · L1+L2 CRITIC AUDIT ===")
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

        # Compose 4x5 contact sheet
        W, H, cols, rows, pad, hdr = 490, 340, 4, 5, 16, 62
        canvas = Image.new("RGB", (cols * W + (cols + 1) * pad, rows * H + (rows + 1) * pad + hdr), "#FFFFFF")
        draw = ImageDraw.Draw(canvas)
        try:
            f_hdr = ImageFont.truetype("arialbd.ttf", 23)
            f_lbl = ImageFont.truetype("arialbd.ttf", 14)
        except Exception:
            f_hdr = f_lbl = ImageFont.load_default()
        n_pass = sum(1 for _, _, _, r in results if r["verdict"] == "PASS")
        mean_sc = sum(r["final_score"] for _, _, _, r in results) / len(results)
        draw.text((pad, 18), f"V5.0 Orthogonal Library: Templates #31–#50 (50 Built-In Total · {n_pass}/20 PASS · Mean {mean_sc:.1f}/100)", fill="#1B222A", font=f_hdr)
        for idx, (label, disc, png_p, rep) in enumerate(results):
            r_i, c_i = divmod(idx, cols)
            x0 = pad + c_i * (W + pad); y0 = hdr + pad + r_i * (H + pad)
            im = Image.open(png_p).convert("RGB")
            im.thumbnail((W - 8, H - 34), Image.Resampling.LANCZOS)
            draw.rectangle([x0, y0, x0 + W, y0 + H - 26], outline="#232B33", width=1)
            canvas.paste(im, (x0 + (W - im.width) // 2, y0 + ((H - 26) - im.height) // 2))
            draw.text((x0 + 2, y0 + H - 21), f"{label} [{disc}] {rep['final_score']:.1f}", fill="#1B222A", font=f_lbl)
        OUT_GAL.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(OUT_GAL, "JPEG", quality=90)
        print(f"Saved V5.0 gallery -> {OUT_GAL} ({OUT_GAL.stat().st_size/1024:.1f} KB) | ALL_PASS={n_pass == 20}")

        # Demo multi-panel composer (2x2 synthesis plate!)
        comp_png, comp_pdf = compose_multipanel(
            [("Pathway Enrichment", specs[0][2][0]), ("Scaling Law", specs[9][2][0]),
             ("RDD Treatment Jump", specs[6][2][0]), ("Subgroup Interaction", specs[19][2][0])],
            layout="2x2",
            out_stem=tmp / "comp_demo",
            suptitle="Multi-Panel Composer Demo: 2×2 Synthesis Plate",
            footnote="Synthetic demo data rendered via workflow/panel_composer.py from 4 orthogonal V5.0 templates.",
        )
        Image.open(comp_png).convert("RGB").save(OUT_COMP, "JPEG", quality=92)
        rep_c = evaluate_figure(comp_png, discipline="multidisciplinary", pdf_path=comp_pdf)
        print(f"COMPOSER DEMO 2x2: [{rep_c['verdict']}] Final={rep_c['final_score']:.1f} (L1={rep_c['deterministic']['overall_score']:.1f})")
        return 0 if n_pass == 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
