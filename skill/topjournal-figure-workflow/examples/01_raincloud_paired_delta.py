"""Example 1 (Synthetic Data): Raincloud Distribution + Bootstrap Paired Effect-Size Delta.

DATA NOTICE: All numbers below are **synthetic demonstration data** generated with a fixed
NumPy seed (42) solely to verify installation, plotting, and the Critic gate. Replace with
your real experimental CSV/Excel/Parquet dataset for publication figures.

Run from the repository root:
    python skill/topjournal-figure-workflow/examples/01_raincloud_paired_delta.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from critic.score_figure import evaluate_figure
from templates.topjournal_styles import plot_raincloud_paired_delta


def main() -> None:
    rng = np.random.default_rng(42)
    groups = ["Control", "Low Dose", "Mid Dose", "High Dose"]
    # Synthetic demonstration measurements (replace with real cohort data)
    samples = [
        rng.normal(42.0, 5.5, 45),
        rng.normal(49.5, 5.0, 45),
        rng.normal(58.2, 4.8, 45),
        rng.normal(66.4, 4.6, 45),
    ]
    out_stem = Path(__file__).resolve().parent / "01_raincloud_paired_delta"
    png_p, pdf_p = plot_raincloud_paired_delta(
        groups=groups,
        samples=samples,
        ylabel="Synthetic Response Index (%)",
        title="Demo (Synthetic Data): Dose Response & Paired Δ",
        out_stem=out_stem,
        paired_compare=(0, -1),
    )
    report = evaluate_figure(png_p, discipline="life_medicine", pdf_path=pdf_p)
    print(f"[Example 1] {report['verdict']} | Score={report['final_score']}/100 | L1={report['deterministic']['overall_score']} | L2={report['neural_pixel_critic']['neural_overall_score'] if report['neural_pixel_critic'] else 'N/A'}")
    print(f"  PNG: {png_p.name} | PDF: {pdf_p.name} | Fixes: {len(report['actionable_fixes'])}")


if __name__ == "__main__":
    main()
