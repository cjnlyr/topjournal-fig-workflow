"""Standalone CLI for the independent Aesthetic & Composition Scorer (V6).

Strictly isolated from ``critic/score_figure.py``:
- Returns exit code 0 on valid scoring (does NOT emit compliance PASS/FAIL).
- Returns exit code 2 on missing/unreadable input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .composition_scorer import score_aesthetic_image
from .deai_features import extract_deai_dict
from .rule_engine import JOURNAL_SPECS, VALID_ROLES, evaluate_aesthetic_rules


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent 5-axis CPU Aesthetic & Composition Scorer (0-10, isolated from critic/)."
    )
    parser.add_argument("image", help="Path to rendered figure (PNG/JPG/WebP).")
    parser.add_argument("--deai", action="store_true", help="Include 12-dim De-AI visual features.")
    parser.add_argument("--rules", action="store_true", help="Run deterministic Notion-distilled aesthetic/De-AI rule engine.")
    parser.add_argument("--role", default="auto", choices=list(VALID_ROLES), help="Figure role preset for rule engine.")
    parser.add_argument("--journal", default="generic", choices=list(JOURNAL_SPECS.keys()), help="Journal spec preset for rule engine.")
    parser.add_argument("--pdf", default=None, help="Optional vector PDF for font/LaTeX/size rule checks.")
    parser.add_argument("--script", default=None, help="Optional Python plotting script for static hygiene checks.")
    parser.add_argument("--v3", action="store_true", help="Run optional SigLIP+DeAI18 Ranker v3 inference (requires torch + timm).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    p = Path(args.image)
    if not p.is_file():
        print(f"ERROR: image not found: {p}", file=sys.stderr)
        return 2

    try:
        res = score_aesthetic_image(p)
        if args.deai:
            all_feats = extract_deai_dict(p, include_diagnostics=True)
            diag_keys = ("tab10_tint_hit", "rect_box_count", "rect_area_cv", "max_equal_cluster", "box_soup_risk")
            res["deai_features"] = {k: v for k, v in all_feats.items() if k not in diag_keys}
            res["diagnostics_non_v2"] = {k: all_feats[k] for k in diag_keys if k in all_feats}
        if args.rules:
            res["rule_engine"] = evaluate_aesthetic_rules(
                p,
                role=args.role,
                journal=args.journal,
                pdf_path=args.pdf,
                script_path=args.script,
            )
        if args.v3:
            from .ranker_v3 import score_ranker_v3

            res["ranker_v3"] = score_ranker_v3(p)
    except Exception as exc:
        print(f"ERROR: failed to score image: {exc}", file=sys.stderr)
        return 2

    if args.json:
        text = json.dumps(res, ensure_ascii=True, indent=2)
        print(text)
        return 0

    print(f"Aesthetic Composition Score (isolated from critic): {res['score_0_10']:.2f}/10 [{res['band']}]")
    print(f"  Image: {res['image']}")
    for name, info in res["axes"].items():
        print(f"  - {name:20s}: {info['score']:4.2f}/10  ({info['detail']})")
    if args.deai and "deai_features" in res:
        print("  De-AI 12-dim features:")
        for k, v in res["deai_features"].items():
            print(f"    * {k:20s}: {v:.4f}")
        if res.get("diagnostics_non_v2"):
            print("  Diagnostics (separate from v2 vector):")
            for k, v in res["diagnostics_non_v2"].items():
                print(f"    * {k:20s}: {v:.4f}")
    if args.rules and "rule_engine" in res:
        re_out = res["rule_engine"]
        sm = re_out["summary"]
        print(
            f"  Deterministic Rule Engine ({re_out['engine_version']}, role={re_out['role']}, journal={re_out['journal']}): "
            f"{re_out['engine_score_0_100']:.1f}/100 "
            f"[pass={sm['pass']} warn={sm['warn']} fail={sm['fail']} skip={sm['skip']} manual={sm['manual']}]"
        )
        for rr in re_out["rules"]:
            if rr["status"] in ("warn", "fail", "manual"):
                print(f"    [{rr['status'].upper():6s}] {rr['rule_id']} ({rr['source_ref']}): {rr['message']}")
    if args.v3 and "ranker_v3" in res:
        v3 = res["ranker_v3"]
        if v3.get("available"):
            print(
                f"  Aesthetic Ranker v3 ({v3['model_id']}, device={v3['device']}): "
                f"P(Gold)={v3['v3_prob_gold']:.4f} (logit={v3['v3_logit']:+.4f})"
            )
        else:
            hint = f" [{v3['install_hint']}]" if v3.get("install_hint") else ""
            print(f"  Aesthetic Ranker v3: unavailable — {v3.get('error', 'unknown error')}{hint}")
    if res["recommendations"]:
        print("  Suggestions:")
        for tip in res["recommendations"]:
            print(f"    * {tip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
