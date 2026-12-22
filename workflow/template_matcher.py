"""Bridge between our real CC-BY top-journal corpus and local `scientific-figures` (1,219 templates)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skill" / "topjournal-figure-workflow" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from retrieve_exemplars import expand_bilingual_query

DEFAULT_SF_ROOT = Path(
    os.environ.get(
        "SCIENTIFIC_FIGURES_ROOT",
        str(Path.home() / ".agents" / "skills" / "scientific-figures"),
    )
)


def search_local_templates(
    query: str,
    sf_root: Path = DEFAULT_SF_ROOT,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Search local scientific-figures catalog/ markdown files for matching matplotlib generators."""
    cat_dir = sf_root / "catalog"
    if not cat_dir.exists():
        return []

    expanded_q = expand_bilingual_query(query)
    tokens = list(dict.fromkeys(t.lower() for t in re.findall(r"[a-zA-Z0-9_\u4e00-\u9fff]{2,}", expanded_q)))
    if not tokens:
        return []

    hits: List[Dict[str, Any]] = []
    for md in sorted(cat_dir.glob("*.md")):
        if md.name.upper() == "INDEX.MD":
            continue
        text = md.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if not line.startswith("|") or ".py" not in line:
                continue
            low = line.lower()
            score = sum(2 if re.search(rf"\b{re.escape(t)}\b", low) else (1 if t in low else 0) for t in tokens)
            if score <= 0:
                continue
            m_py = re.search(r"([a-zA-Z0-9_]+\.py)", line)
            if not m_py:
                continue
            script_name = m_py.group(1)
            script_path = sf_root / "scripts" / script_name
            cols = [c.strip() for c in line.strip("|").split("|")]
            hits.append({
                "match_score": score,
                "catalog_group": md.stem,
                "script_name": script_name,
                "script_relpath": f"scripts/{script_name}",
                "script_exists": script_path.exists(),
                "summary": " | ".join(cols[:4])[:220],
            })

    hits.sort(key=lambda x: (-x["match_score"], x["script_name"]))
    seen = set()
    dedup = []
    for h in hits:
        if h["script_name"] not in seen:
            seen.add(h["script_name"])
            dedup.append(h)
            if len(dedup) >= top_k:
                break
    return dedup
