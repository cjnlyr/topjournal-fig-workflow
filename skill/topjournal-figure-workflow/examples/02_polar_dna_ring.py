"""Example 2 (Synthetic Data): Polar Dot-Lollipop + IQR Benchmark Reference Ring.

DATA NOTICE: All numbers below are **synthetic demonstration data** created solely to
illustrate this clutter-free alternative to overlapping spider/radar polygons.

Run from the repository root:
    python skill/topjournal-figure-workflow/examples/02_polar_dna_ring.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from critic.score_figure import evaluate_figure
from templates.topjournal_styles import plot_polar_dna_reference_ring


def main() -> None:
    metrics = ["Accuracy", "Calibration", "Robustness", "Efficiency", "Speed", "Interpretability"]
    # Synthetic IQR benchmark band and method scores in [0, 1]
    q25_vals = [0.62, 0.55, 0.48, 0.50, 0.58, 0.46]
    q75_vals = [0.80, 0.76, 0.72, 0.74, 0.82, 0.70]
    series_dict = {
        "Proposed Method": [0.92, 0.87, 0.83, 0.86, 0.89, 0.81],
        "Baseline Model": [0.69, 0.61, 0.53, 0.59, 0.73, 0.52],
    }
    out_stem = Path(__file__).resolve().parent / "02_polar_dna_ring"
    png_p, pdf_p = plot_polar_dna_reference_ring(
        metrics=metrics,
        q25_vals=q25_vals,
        q75_vals=q75_vals,
        series_dict=series_dict,
        title="Demo (Synthetic Data): Polar IQR Reference Ring",
        out_stem=out_stem,
    )
    report = evaluate_figure(png_p, discipline="multidisciplinary", pdf_path=pdf_p)
    print(f"[Example 2] {report['verdict']} | Score={report['final_score']}/100 | L1={report['deterministic']['overall_score']} | L2={report['neural_pixel_critic']['neural_overall_score'] if report['neural_pixel_critic'] else 'N/A'}")
    print(f"  PNG: {png_p.name} | PDF: {pdf_p.name} | Fixes: {len(report['actionable_fixes'])}")


if __name__ == "__main__":
    main()
