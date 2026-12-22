"""Example 3 (Synthetic Data): 1:1 Equal-Aspect Three-Stage Workflow Architecture Diagram.

DATA NOTICE: This schematic shows a **self-contained demonstration pipeline** using
illustrative labels solely to demonstrate true quarter-circle micro-rounded boxes,
uniform dark charcoal (#232B33) borders, flat semantic pastel fills, and zero text overflow.

Run from the repository root:
    python skill/topjournal-figure-workflow/examples/03_stage_architecture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from critic.score_figure import evaluate_figure
from templates.topjournal_styles import plot_nature_stage_architecture


def main() -> None:
    stages = [
        {
            "header": "(a) Intake & Plan",
            "nodes": [
                {"title": "Validated Dataset", "detail": "CSV / Excel / Nested JSON", "tone": "sky"},
                {"title": "Exemplar Retrieval", "detail": "MMR Top-Journal Anchors", "tone": "sky"},
            ],
        },
        {
            "header": "(b) Spec & Render",
            "nodes": [
                {"title": "Lock Visual Spec", "detail": "AR · Palette · Type-42 Fonts", "tone": "lavender"},
                {"title": "Local Deterministic", "detail": "300 DPI PNG + Vector PDF", "tone": "mint"},
            ],
        },
        {
            "header": "(c) Automated Gate",
            "nodes": [
                {"title": "Vector & Box Audit", "detail": "OBB Collision + Box Overflow", "tone": "amber"},
                {"title": "Local Pixel Critic", "detail": "48-dim CPU Scorer (<40 ms)", "tone": "coral"},
            ],
        },
    ]
    legend_items = [
        ("Data & Retrieval", "sky"),
        ("Spec Lock", "lavender"),
        ("Rendering", "mint"),
        ("Vector Audit", "amber"),
        ("Neural Critic", "coral"),
    ]
    out_stem = Path(__file__).resolve().parent / "03_stage_architecture"
    png_p, pdf_p = plot_nature_stage_architecture(
        stages=stages,
        legend_items=legend_items,
        title="Demo Schematic: Self-Contained Publication Figure Workflow",
        out_stem=out_stem,
    )
    report = evaluate_figure(png_p, discipline="ai_cs", pdf_path=pdf_p)
    print(f"[Example 3] {report['verdict']} | Score={report['final_score']}/100 | L1={report['deterministic']['overall_score']} | L2={report['neural_pixel_critic']['neural_overall_score'] if report['neural_pixel_critic'] else 'N/A'}")
    print(f"  PNG: {png_p.name} | PDF: {pdf_p.name} | Fixes: {len(report['actionable_fixes'])}")


if __name__ == "__main__":
    main()
