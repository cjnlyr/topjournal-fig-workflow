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
from workflow.template_matcher import search_local_templates

DNA_PATH = ROOT / "registry" / "discipline_visual_dna.json"


def inspect_data_file(data_path: Optional[str]) -> Dict[str, Any]:
    if not data_path:
        return {"provided": False}
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(p)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif ext == ".parquet":
        df = pd.read_parquet(p)
    elif ext == ".json":
        df = pd.read_json(p)
    else:
        return {"provided": True, "path": str(p), "note": f"Unparsed format {ext}"}
    return {
        "provided": True,
        "path": str(p),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_summary": df.describe().round(4).to_dict() if len(df.select_dtypes("number").columns) else {},
    }


def cmd_plan(args: argparse.Namespace) -> None:
    dna_all = json.loads(DNA_PATH.read_text(encoding="utf-8")) if DNA_PATH.exists() else {}
    dna = dna_all.get(args.discipline, {})
    data_profile = inspect_data_file(args.data)

    exemplars = retrieve(
        args.query,
        discipline=args.discipline,
        white_bg_only=True,
        canonical_only=args.canonical_only,
        top_k=args.top_k,
    )
    templates = search_local_templates(args.query, top_k=args.top_k)

    target_ar = float(dna.get("median_aspect_ratio", 1.45))
    col_w = 7.2 if args.layout == "double_col" else 3.5
    spec = {
        "workflow": "topjournal-fig-workflow (Modex closed-loop)",
        "discipline": args.discipline,
        "query": args.query,
        "data_profile": data_profile,
        "locked_visual_spec": {
            "canvas_facecolor": "#FFFFFF",
            "figsize_inches": [round(col_w, 2), round(col_w / max(0.8, min(2.2, target_ar)), 2)],
            "dpi": 300,
            "export_formats": ["png", "pdf"],
            "pdf_fonttype": 42,
            "target_white_bg_ratio": dna.get("median_white_bg_ratio", 0.68),
            "target_saturation_ceiling": 0.35,
            "empirical_discipline_ar_iqr": [dna.get("q25_aspect_ratio"), dna.get("q75_aspect_ratio")],
            "recommended_okabe_ito_palette": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F7F7F"],
            "empirical_journal_swatches": dna.get("top_hex_swatches", [])[:6],
            "spines": "hide top & right; left/bottom #232B33 0.9pt",
            "typography": "Arial/Helvetica (or Times New Roman/Tinos) + SimSun/SimHei CJK fallback; body 7-9pt; floor >=6.0pt; true Unicode minus",
        },
        "retrieved_top_journal_exemplars": exemplars,
        "matched_local_code_templates": templates,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PLAN] Locked figure spec -> {out_p}")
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
