"""Modex-style end-to-end closed-loop scientific figure workflow CLI.

Stages:
  1. `plan`: Intake real CSV/Excel/JSON data + query -> retrieve real CC-BY top-journal exemplars
             + empirical discipline visual DNA + matching local scientific-figures template -> emit `figure_spec.json`.
  2. `run`:  Execute a Python plotting script -> render 300 DPI PNG + vector PDF -> run unified Critic
             (`deterministic_audit` + `topjournal_pixel_critic_v1.pt`) -> emit `critic_report.json` with PASS/FAIL gate & fix list.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skill" / "topjournal-figure-workflow" / "scripts"))

from critic.score_figure import evaluate_figure
from retrieve_exemplars import retrieve
from workflow.diversity_engine import append_ledger, load_ledger, mmr_select_exemplars, propose_divergent_options
from workflow.template_matcher import search_local_templates

DNA_PATH = ROOT / "registry" / "discipline_visual_dna.json"

CURATED_NOVEL_STYLES = [
    {"style_id": "raincloud_paired_delta", "module": "templates.topjournal_styles", "best_for": "group distributions + bootstrap paired effect size delta (Life/Med, Multidisciplinary, Econ)"},
    {"style_id": "pareto_efficiency_frontier", "module": "templates.topjournal_styles", "best_for": "accuracy vs FLOPs/latency Pareto frontier + efficiency lollipop rank (AI/CS, Engineering)"},
    {"style_id": "polar_dna_reference_ring", "module": "templates.topjournal_styles", "best_for": "[INVENTED] clutter-free polar dot-lollipop + IQR reference band replacing spider/radar charts"},
    {"style_id": "split_triangle_dual_matrix", "module": "templates.topjournal_styles", "best_for": "dual-encoded correlation/agreement matrix (lower Blues values + upper proportional significance circles)"},
    {"style_id": "nature_stage_architecture", "module": "templates.topjournal_styles", "best_for": "1:1 true-circular micro-rounded multi-stage pipeline/workflow diagram with dashed stage dividers"},
    {"style_id": "forest_waterfall_attribution", "module": "templates.topjournal_styles", "best_for": "effect-size forest plot with tabular 95% CI column + cumulative ablation waterfall"},
]


def inspect_data_file(data_path: Optional[str]) -> Dict[str, Any]:
    if not data_path:
        return {"provided": False}
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    ext = p.suffix.lower()
    try:
        disp_path = p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        disp_path = p.name
    if ext == ".csv":
        df = pd.read_csv(p)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif ext == ".parquet":
        df = pd.read_parquet(p)
    elif ext == ".json":
        df = pd.read_json(p)
    else:
        return {"provided": True, "path": disp_path, "note": f"Unparsed format {ext}"}
    return {
        "provided": True,
        "path": disp_path,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_summary": df.describe().round(4).to_dict() if len(df.select_dtypes("number").columns) else {},
    }


def cmd_plan(args: argparse.Namespace) -> None:
    dna_all = json.loads(DNA_PATH.read_text(encoding="utf-8")) if DNA_PATH.exists() else {}
    dna = dna_all.get(args.discipline, {})
    data_profile = inspect_data_file(args.data)

    ledger_path = Path(args.ledger) if args.ledger else (Path(args.out).parent / "used_styles_ledger.json")
    hist = load_ledger(ledger_path)
    recent_dois = {h.get("exemplar_doi") for h in hist[-3:] if h.get("exemplar_doi")}
    recent_types = {h.get("chart_type") for h in hist[-2:] if h.get("chart_type")}

    raw_exemplars = retrieve(
        args.query,
        discipline=args.discipline,
        white_bg_only=True,
        canonical_only=args.canonical_only,
        top_k=max(12, args.top_k * 3),
    )
    exemplars = mmr_select_exemplars(raw_exemplars, recent_dois, recent_types, top_k=args.top_k)
    templates = search_local_templates(args.query, top_k=args.top_k)
    diversity_plan = propose_divergent_options(args.discipline, args.query, exemplars, ledger_path=ledger_path, n_options=3)
    primary_opt = diversity_plan["divergent_options"][0] if diversity_plan["divergent_options"] else None

    target_ar = float(primary_opt["recommended_ar"]) if primary_opt else float(dna.get("median_aspect_ratio", 1.45))
    col_w = 7.2 if args.layout == "double_col" else 3.5
    spec = {
        "workflow": "topjournal-fig-workflow (Modex closed-loop · Anti-Convergence V1.2)",
        "discipline": args.discipline,
        "query": args.query,
        "data_profile": data_profile,
        "anti_convergence_plan": diversity_plan,
        "locked_visual_spec": {
            "canvas_facecolor": "#FFFFFF",
            "figsize_inches": [round(col_w, 2), round(col_w / max(0.8, min(2.2, target_ar)), 2)],
            "dpi": 300,
            "export_formats": ["png", "pdf"],
            "pdf_fonttype": 42,
            "target_white_bg_ratio": dna.get("median_white_bg_ratio", 0.68),
            "target_saturation_ceiling": 0.35,
            "empirical_discipline_ar_iqr": [dna.get("q25_aspect_ratio"), dna.get("q75_aspect_ratio")],
            "selected_palette_family": primary_opt["palette_id"] if primary_opt else "okabe_ito_classic",
            "selected_palette_accents": primary_opt["accents"] if primary_opt else ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F7F7F"],
            "selected_topology": primary_opt["topology_id"] if primary_opt else "balanced_2x2_synthesis",
            "selected_encoding": primary_opt["encoding_id"] if primary_opt else "open_markers_over_raw",
            "empirical_journal_swatches": dna.get("top_hex_swatches", [])[:6],
            "spines": "hide top & right; left/bottom #232B33 0.9pt",
            "typography": "Arial/Helvetica (or Times New Roman/Tinos) + SimSun/SimHei CJK fallback; body 7-9pt; floor >=6.0pt; true Unicode minus",
        },
        "retrieved_top_journal_exemplars": exemplars,
        "matched_local_code_templates": templates,
        "curated_and_invented_styles": CURATED_NOVEL_STYLES,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.record_ledger and primary_opt:
        append_ledger(ledger_path, {
            "query": args.query,
            "discipline": args.discipline,
            "palette_id": primary_opt["palette_id"],
            "topology_id": primary_opt["topology_id"],
            "encoding_id": primary_opt["encoding_id"],
            "exemplar_doi": primary_opt["anchored_exemplar"]["doi"] if primary_opt.get("anchored_exemplar") else None,
            "chart_type": primary_opt["anchored_exemplar"]["chart_type_siglip"] if primary_opt.get("anchored_exemplar") else None,
        })
    print(f"[PLAN] Locked anti-convergence figure spec -> {out_p} (Diversity Score: {diversity_plan['portfolio_diversity_score']}/100)")
    for opt in diversity_plan["divergent_options"]:
        print(f"  [{opt['option_id']}] Palette={opt['palette_id']} | Topology={opt['topology_id']} | Encoding={opt['encoding_id']}")
    print(f"  Discipline: {args.discipline} | Recommended figsize: {spec['locked_visual_spec']['figsize_inches']} in @ 300 DPI")
    print(f"  Retrieved real CC-BY exemplars : {len(exemplars)}")
    for e in exemplars[:3]:
        print(f"    - {e['journal']} ({e['year']}) [{e['chart_type_siglip']}] AR={e['aspect_ratio']} | {e['doi']}")
    print(f"  Matched local code templates   : {len(templates)}")
    for t in templates[:3]:
        print(f"    - {t['script_name']} ({t['catalog_group']}) | exists={t['script_exists']}")


def cmd_run(args: argparse.Namespace) -> None:
    if args.script:
        print(f"[EXEC] Running plotting script: {args.script}")
        subprocess.run([sys.executable, args.script], check=True)

    report = evaluate_figure(
        args.image,
        discipline=args.discipline,
        pdf_path=args.pdf,
        pass_threshold=args.pass_threshold,
    )
    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[CRITIC GATE] {report['verdict']} | Score: {report['final_score']}/100 (threshold {args.pass_threshold})")
    for k, v in report["deterministic"]["axis_scores"].items():
        print(f"  - {k:24s}: {v:5.1f}")
    if report["neural_pixel_critic"]:
        nc = report["neural_pixel_critic"]
        print(f"  - neural_pixel_critic   : {nc['neural_overall_score']:5.1f} (class={nc['predicted_class']}, p_clean={nc['clean_probability']:.3f})")
    if report["actionable_fixes"]:
        print("Fix directives for next Executor round:")
        for i, fx in enumerate(report["actionable_fixes"], 1):
            print(f"  {i}. {fx}")
    else:
        print("All Critic gates passed cleanly!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Modex-style Top-Journal Closed-Loop Figure Workflow.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Intake data + retrieve CC-BY exemplars + match code templates -> figure_spec.json")
    p_plan.add_argument("--query", required=True)
    p_plan.add_argument("--discipline", default="multidisciplinary")
    p_plan.add_argument("--data", default=None)
    p_plan.add_argument("--layout", choices=["single_col", "double_col"], default="double_col")
    p_plan.add_argument("--canonical-only", action="store_true")
    p_plan.add_argument("--top-k", type=int, default=5)
    p_plan.add_argument("--ledger", default=None, help="Path to used_styles_ledger.json for anti-convergence cooldown")
    p_plan.add_argument("--record-ledger", action="store_true", help="Append Option_A to the anti-convergence ledger")
    p_plan.add_argument("--out", default="figure_spec.json")
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="Render script + run unified Critic gate -> critic_report.json")
    p_run.add_argument("--script", default=None, help="Optional Python script to execute before auditing")
    p_run.add_argument("--image", required=True, help="Rendered PNG path")
    p_run.add_argument("--pdf", default=None, help="Optional companion vector PDF path")
    p_run.add_argument("--discipline", default="multidisciplinary")
    p_run.add_argument("--pass-threshold", type=float, default=85.0)
    p_run.add_argument("--report-out", default=None)
    p_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
