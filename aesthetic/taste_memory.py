"""Persistent Local Visual Taste Memory (isolated outside git repo).

Inspired by `AgentFigureGallery`:
Every ``approve`` archives a Gold anchor; every ``reject`` / ``revise`` records
reason tags into permanent anti-patterns and regenerates ``LIVING_STYLE_GUIDE.md``.

Default storage: ``~/.topjournal/`` (override with ``TOPJOURNAL_PROFILE_DIR``).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_VERDICTS = ("approve", "reject", "revise")


def get_profile_dir() -> Path:
    env_dir = os.environ.get("TOPJOURNAL_PROFILE_DIR", "").strip()
    base = Path(env_dir) if env_dir else (Path.home() / ".topjournal")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _log_path(profile_dir: Path) -> Path:
    return profile_dir / "taste_log.jsonl"


def _guide_path(profile_dir: Path) -> Path:
    return profile_dir / "LIVING_STYLE_GUIDE.md"


def load_entries(profile_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    pdir = profile_dir or get_profile_dir()
    lp = _log_path(pdir)
    if not lp.is_file():
        return []
    entries: List[Dict[str, Any]] = []
    for line in lp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                entries.append(obj)
        except json.JSONDecodeError:
            continue
    return entries


def rebuild_living_guide(profile_dir: Optional[Path] = None) -> Path:
    pdir = profile_dir or get_profile_dir()
    entries = load_entries(pdir)
    approves = [e for e in entries if e.get("verdict") == "approve"]
    rejects = [e for e in entries if e.get("verdict") in ("reject", "revise")]

    pos_tags: Counter[str] = Counter()
    neg_tags: Counter[str] = Counter()
    palette_wins: Counter[str] = Counter()
    for e in approves:
        for t in e.get("tags", []):
            pos_tags[str(t)] += 1
        if e.get("palette"):
            palette_wins[str(e["palette"])] += 1
    for e in rejects:
        for t in e.get("tags", []):
            neg_tags[str(t)] += 1

    lines: List[str] = [
        "# Living Visual Style Guide (Auto-Distilled)",
        "",
        f"- **Updated (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}",
        f"- **Iteration**: {len(entries)} total verdicts (`{len(approves)}` approved Gold anchors, `{len(rejects)}` revisions/rejections)",
        "",
        "## Preferred Qualities (Reinforce)",
    ]
    if pos_tags:
        for tag, cnt in pos_tags.most_common(12):
            lines.append(f"- `+ {tag}` ({cnt}x)")
    else:
        lines.append("- *(No approved tags recorded yet.)*")

    lines.extend(["", "## Preferred Palettes"])
    if palette_wins:
        for pal, cnt in palette_wins.most_common(8):
            lines.append(f"- `{pal}` ({cnt}x)")
    else:
        lines.append("- *(No palette preferences recorded yet.)*")

    lines.extend(["", "## Enforced Anti-Patterns (Avoid Repeating)"])
    if neg_tags:
        for tag, cnt in neg_tags.most_common(15):
            lines.append(f"- `- {tag}` ({cnt}x)")
    else:
        lines.append("- *(No rejection tags recorded yet.)*")

    lines.extend(["", "## Recent Feedback Log"])
    for e in entries[-10:][::-1]:
        tags_s = ", ".join(e.get("tags", [])) or "none"
        lines.append(
            f"- **{e.get('verdict', '').upper()}** | `{e.get('chart_type', 'unknown')}` | "
            f"palette=`{e.get('palette', '-')}` | tags=`{tags_s}` | {e.get('reason', '')}"
        )
    if not entries:
        lines.append("- *(Empty — submit verdicts via Figure Studio or `python -m aesthetic.taste_memory`.)*")

    gp = _guide_path(pdir)
    gp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gp


def record_feedback(
    verdict: str,
    chart_type: str = "unknown",
    palette: str = "",
    tags: Optional[List[str]] = None,
    reason: str = "",
    spec: Optional[Dict[str, Any]] = None,
    profile_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    v = verdict.strip().lower()
    if v not in VALID_VERDICTS:
        raise ValueError(f"verdict must be one of {VALID_VERDICTS}, got {verdict!r}")
    pdir = profile_dir or get_profile_dir()
    if isinstance(tags, str):
        tags = [tags]
    clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    entry: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "verdict": v,
        "chart_type": str(chart_type),
        "palette": str(palette),
        "tags": clean_tags,
        "reason": str(reason).strip(),
    }
    if spec is not None:
        entry["spec"] = spec
    with _log_path(pdir).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    guide_path = rebuild_living_guide(pdir)
    entries = load_entries(pdir)
    return {
        "ok": True,
        "entry": entry,
        "total_entries": len(entries),
        "guide_path": str(guide_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Manage persistent local visual taste memory.")
    parser.add_argument("--verdict", choices=list(VALID_VERDICTS), help="Record approve/reject/revise verdict.")
    parser.add_argument("--chart-type", default="unknown")
    parser.add_argument("--palette", default="")
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--reason", default="")
    parser.add_argument("--show", action="store_true", help="Print current LIVING_STYLE_GUIDE.md.")
    args = parser.parse_args(argv)

    pdir = get_profile_dir()
    if args.verdict:
        res = record_feedback(
            verdict=args.verdict,
            chart_type=args.chart_type,
            palette=args.palette,
            tags=args.tags,
            reason=args.reason,
            profile_dir=pdir,
        )
        print(f"Recorded {args.verdict} (total={res['total_entries']}) -> {res['guide_path']}")
        return 0

    gp = rebuild_living_guide(pdir)
    print(gp.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
