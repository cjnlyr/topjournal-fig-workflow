"""Render & L1+L2 Critic-audit all 12 NEW V4.0 extended top-journal templates (18 total with core 6)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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

ROOT = Path(__file__).resolve().parents[1]
OUT_TMP = Path(tempfile.mkdtemp(prefix="topjournal_v4_gallery_"))


def render_all() -> None:
    rng = np.random.default_rng(202604)
    rendered = []

    # 7. Kaplan-Meier Survival
    t1 = np.clip(rng.exponential(36, 95), 1, 60)
    t2 = np.clip(rng.exponential(22, 95), 1, 60)
    t3 = np.clip(rng.exponential(15, 90), 1, 60)
    e1 = (rng.random(95) < 0.45).astype(int)
    e2 = (rng.random(95) < 0.65).astype(int)
    e3 = (rng.random(90) < 0.78).astype(int)
    p, f = plot_kaplan_meier_survival(
        ["Targeted + IO", "Standard Care", "Control"],
        [t1, t2, t3], [e1, e2, e3],
        "Overall Survival by Treatment Regimen", OUT_TMP / "07_km_survival", p_value=0.0004,
    )
    rendered.append(("7. Kaplan–Meier + At-Risk", "life_medicine", p, f))

    # 8. Clustered Heatmap + Dendrograms
    mat = rng.normal(0, 0.8, (14, 12))
    mat[:5, :6] += 2.1; mat[5:10, 6:] += 1.9; mat[10:, :4] -= 1.8
    r_lbl = [f"Gene_{i+1:02d}" for i in range(14)]
    c_lbl = [f"S{j+1:02d}" for j in range(12)]
    c_grp = ["Treated"] * 6 + ["Control"] * 6
    p, f = plot_clustered_heatmap_annotated(
        mat, r_lbl, c_lbl, "Clustered Differential Expression Heatmap", OUT_TMP / "08_clustermap", col_groups=c_grp,
    )
    rendered.append(("8. Clustered Heatmap", "life_medicine", p, f))

    # 9. Volcano Differential
    n_g = 260
    fc = rng.normal(0, 1.35, n_g)
    pv = 10 ** (-np.abs(fc) * rng.uniform(0.6, 2.2, n_g) - rng.uniform(0.05, 0.9, n_g))
    pv = np.clip(pv, 1e-12, 1.0)
    feats = [f"G{i+1}" for i in range(n_g)]
    p, f = plot_volcano_differential(
        feats, fc, pv, "Differential Transcriptome Response (Volcano)", OUT_TMP / "09_volcano", top_n_labels=8,
    )
    rendered.append(("9. Volcano Differential", "life_medicine", p, f))

    # 10. UMAP Embedding + KDE Contours + Composition Strip
    centers = [(-3.0, -1.5), (2.6, 2.2), (2.8, -2.5), (-1.8, 3.0)]
    xy_l, lb_l = [], []
    for nm, (cx, cy), cnt in zip(["T-Cell", "B-Cell", "Myeloid", "Epithelial"], centers, [95, 70, 55, 45]):
        xy_l.append(rng.normal([cx, cy], [0.85, 0.85], (cnt, 2)))
        lb_l.extend([nm] * cnt)
    p, f = plot_umap_embedding_density(
        np.vstack(xy_l), lb_l, "Single-Cell Manifold & Composition", OUT_TMP / "10_umap",
    )
    rendered.append(("10. UMAP + KDE Density", "life_medicine", p, f))

    # 11. DID Event-Study Dynamic Coefficients
    rt = list(range(-5, 6))
    coefs = [0.02, -0.03, 0.01, -0.01, 0.0, 0.14, 0.28, 0.36, 0.42, 0.45, 0.48]
    se = [0.055, 0.05, 0.048, 0.045, 0.02, 0.052, 0.058, 0.06, 0.062, 0.064, 0.068]
    lo = [c - 1.96 * s for c, s in zip(coefs, se)]
    hi = [c + 1.96 * s for c, s in zip(coefs, se)]
    p, f = plot_event_study_did(
        rt, coefs, lo, hi, "Dynamic Policy Treatment Effect (DID)", OUT_TMP / "11_event_study", pretrend_p=0.612,
    )
    rendered.append(("11. DID Event Study", "econ_social", p, f))

    # 12. ROC + PR + Calibration
    yt = (rng.random(400) < 0.35).astype(int)
    yp1 = np.clip(yt * 0.62 + rng.beta(2, 5, 400) * 0.55 + rng.normal(0.05, 0.08, 400), 0.01, 0.99)
    yp2 = np.clip(yt * 0.45 + rng.beta(2, 4, 400) * 0.65 + rng.normal(0.05, 0.10, 400), 0.01, 0.99)
    p, f = plot_roc_pr_calibration(
        {"Proposed V4": (yt, yp1), "Baseline": (yt, yp2)},
        "Clinical Risk Discrimination & Calibration", OUT_TMP / "12_roc_pr_cal",
    )
    rendered.append(("12. ROC + PR + Calibration", "ai_cs", p, f))

    # 13. Pure-Matplotlib Sankey / Alluvial Flow
    p, f = plot_sankey_alluvial_flow(
        [["Solar", "Wind", "Hydro"], ["Grid", "Storage"], ["Industry", "Urban", "Export"]],
        [
            (0, 0, 0, 32), (0, 0, 1, 14),
            (0, 1, 0, 26), (0, 1, 1, 12),
            (0, 2, 0, 16),
            (1, 0, 0, 38), (1, 0, 1, 24), (1, 0, 2, 12),
            (1, 1, 0, 11), (1, 1, 1, 10), (1, 1, 2, 5),
        ],
        "Regional Clean Energy Allocation Flow (TWh)", OUT_TMP / "13_sankey",
    )
    rendered.append(("13. Sankey Alluvial Flow", "earth_climate", p, f))

    # 14. Ternary Phase Simplex
    pts = rng.dirichlet([1.5, 1.5, 1.5], size=95)
    zv = 100.0 * np.exp(-((pts[:, 0] - 0.35) ** 2 + (pts[:, 1] - 0.42) ** 2) / 0.12)
    p, f = plot_ternary_phase_simplex(
        pts[:, 0], pts[:, 1], pts[:, 2], zv,
        ("Fe (%)", "Co (%)", "Ni (%)"), "Ternary Catalyst Activity Simplex", OUT_TMP / "14_ternary", z_label="Faradaic Eff. (%)",
    )
    rendered.append(("14. Ternary Phase Simplex", "chemistry_materials", p, f))

    # 15. Ridgeline Joyplot
    p, f = plot_ridgeline_joyplot(
        ["2021", "2022", "2023", "2024", "2025", "2026"],
        [rng.normal(52 + 4.5 * k, 5.5 - 0.3 * k, 120) for k in range(6)],
        "Composite Efficiency Score (%)", "Longitudinal Distribution Shift (2021–2026)", OUT_TMP / "15_ridgeline",
    )
    rendered.append(("15. Ridgeline Joyplot", "econ_social", p, f))

    # 16. Timeseries + 95% CI Ribbon + Inset Zoom
    xt = np.linspace(0, 24, 60)
    y_a = 1.8 + 0.12 * xt + 0.18 * np.sin(xt * 0.6)
    y_b = 1.6 + 0.06 * xt + 0.12 * np.cos(xt * 0.5)
    p, f = plot_timeseries_ci_ribbon(
        xt,
        {"Intervention": (y_a, np.full_like(xt, 0.24)), "Reference": (y_b, np.full_like(xt, 0.20))},
        "Elapsed Time (months)", "Normalized Yield", "Multi-Series Trajectory with Zoomed Inset",
        OUT_TMP / "16_timeseries", event_window=(8, 12, "Trial Phase"), zoom_xlim=(14, 21),
    )
    rendered.append(("16. Time-Series CI + Zoom", "earth_climate", p, f))

    # 17. Paired Dumbbell + Signed Delta
    cats_d = ["Vision-S", "Vision-M", "Speech-B", "Tabular-L", "Multi-Modal", "Graph-XL", "Bio-FM"]
    vb = [68.2, 74.0, 71.5, 79.1, 76.4, 72.8, 80.5]
    va = [75.8, 82.4, 70.1, 86.2, 88.9, 81.3, 89.7]
    p, f = plot_dumbbell_slope_paired(
        cats_d, vb, va, "Baseline", "V4 Optimized", "Macro F1 (%)", "Paired Benchmark Gain", OUT_TMP / "17_dumbbell",
    )
    rendered.append(("17. Paired Dumbbell + Δ", "ai_cs", p, f))

    # 18. Spectra Peak Deconvolution + Residual (Origin Niche!)
    be = np.linspace(280, 293, 240)
    peaks = [
        ("C–C", 284.8, 1.00, 0.62),
        ("C–O", 286.3, 0.52, 0.68),
        ("C=O", 287.8, 0.34, 0.72),
        ("O–C=O", 289.1, 0.22, 0.75),
    ]
    y_true = sum(a * np.exp(-0.5 * ((be - m) / s) ** 2) for _, m, a, s in peaks)
    y_obs = y_true + rng.normal(0, 0.025, len(be))
    p, f = plot_spectra_peak_deconv(
        be, y_obs, peaks, "Binding Energy (eV)", "Normalized Intensity (a.u.)",
        "C 1s XPS Peak Deconvolution & Residual", OUT_TMP / "18_spectra_xps",
    )
    rendered.append(("18. XPS Peak Deconv (Origin)", "chemistry_materials", p, f))

    print("=== 12 NEW V4.0 EXTENDED TEMPLATES · L1+L2 CRITIC AUDIT ===")
    scores = []
    all_pass = True
    for title_s, disc, png_p, pdf_p in rendered:
        rep = evaluate_figure(png_p, discipline=disc, pdf_path=pdf_p)
        scores.append(rep["final_score"])
        col = rep["deterministic"]["pdf_typography"].get("text_collision_count", 0)
        bov = rep["deterministic"]["pdf_typography"].get("box_text_overflow_count", 0)
        deja = rep["deterministic"]["pdf_typography"].get("has_dejavu_fallback", False)
        nc = rep["neural_pixel_critic"]["neural_overall_score"] if rep["neural_pixel_critic"] else -1
        fl = " [AR-guard]" if (rep["neural_pixel_critic"] or {}).get("l2_floor_applied") else ""
        print(f"  {title_s:29s} | [{rep['verdict']:4s}] Final={rep['final_score']:5.1f} (L1={rep['deterministic']['overall_score']:5.1f}, L2={nc:5.1f}{fl}, col={col}, bov={bov}, DejaVu={deja})")
        if rep["verdict"] != "PASS":
            all_pass = False
            for d in rep["deterministic"]["defects"]:
                print(f"      DEFECT: [{d['severity']}] {d['axis']}: {d['issue']}")

    # Compose 4x3 showcase gallery
    cols, rows = 3, 4
    cw, ch, pad, hdr = 520, 355, 18, 54
    canvas = Image.new("RGB", (pad + cols * (cw + pad), hdr + pad + rows * (ch + 28 + pad)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("arialbd.ttf", 22)
        fl_f = ImageFont.truetype("arialbd.ttf", 14)
    except Exception:
        ft = fl_f = ImageFont.load_default()
    pass_cnt = sum(1 for title_s, disc, png_p, pdf_p in rendered if evaluate_figure(png_p, discipline=disc, pdf_path=pdf_p)["verdict"] == "PASS")
    draw.text((pad, 14), f"V4.0 Extended Library: 12 New Templates (18 Total · {pass_cnt}/12 PASS · Mean {np.mean(scores):.1f}/100)", fill=(35, 43, 51), font=ft)
    for idx, (title_s, disc, png_p, _) in enumerate(rendered):
        r_i, c_i = divmod(idx, cols)
        x0 = pad + c_i * (cw + pad)
        y0 = hdr + pad + r_i * (ch + 28 + pad)
        im = Image.open(png_p).convert("RGB")
        im.thumbnail((cw - 10, ch - 10), Image.Resampling.LANCZOS)
        draw.rectangle([x0, y0, x0 + cw, y0 + ch], outline=(35, 43, 51), width=1)
        canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + (ch - im.height) // 2))
        draw.text((x0 + 4, y0 + ch + 5), f"{title_s}  [{disc}]", fill=(35, 43, 51), font=fl_f)

    out_jpg = ROOT / "docs" / "samples" / "v4_extended_templates_gallery.jpg"
    canvas.save(out_jpg, format="JPEG", quality=92, optimize=True)
    print(f"Saved V4 12-template gallery -> {out_jpg} ({out_jpg.stat().st_size/1024:.1f} KB) | ALL_PASS={all_pass}")
    shutil.rmtree(OUT_TMP, ignore_errors=True)


if __name__ == "__main__":
    render_all()
