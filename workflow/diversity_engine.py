"""Anti-Convergence & Visual Anti-Path-Dependence Engine for Top-Journal Figures.

Prevents "template monoculture" across a multi-figure paper or repeated workflow runs via:
  1. Six curated colorblind-safe, restrained top-journal palette families (never locked to one palette).
  2. Five distinct multi-panel canvas topologies and three visual encoding grammars.
  3. Project-level Visual History Ledger with cooldown penalties on recently used palettes, topologies,
     chart archetypes, and exemplar DOIs.
  4. Maximal Marginal Relevance (MMR) exemplar reranking and mandatory 3-way divergent visual proposals.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skill" / "topjournal-figure-workflow" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from retrieve_exemplars import expand_bilingual_query

# 6 distinct, restrained, publication-grade colorblind-safe palette families
PALETTE_FAMILIES: Dict[str, Dict[str, Any]] = {
    "okabe_ito_classic": {
        "label": "Okabe–Ito Universal (Clean High-Contrast)",
        "accents": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#7F7F7F"],
        "pastels": ["#C6E0F5", "#FBD9A5", "#C8EAD3", "#DDD4F0", "#F9CFCB", "#E1E6EC"],
        "best_disciplines": ["multidisciplinary", "engineering_agriculture", "ai_cs"],
    },
    "nature_npg_muted": {
        "label": "Nature Portfolio NPG (Muted Editorial)",
        "accents": ["#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#F39B7F", "#8491B4"],
        "pastels": ["#D4DCEB", "#F9D6D0", "#C8EBE4", "#D2EFF6", "#FCE4DA", "#E3E6EE"],
        "best_disciplines": ["multidisciplinary", "life_medicine", "chemistry_materials"],
    },
    "science_aaas_crisp": {
        "label": "Science / AAAS (Deep Indigo–Emerald)",
        "accents": ["#3B4992", "#BB0021", "#008B45", "#631879", "#008280", "#808180"],
        "pastels": ["#D5D9EE", "#F4CFD6", "#CBE7D8", "#E1D0E8", "#CCE7E6", "#E5E6E8"],
        "best_disciplines": ["physics_astronomy", "multidisciplinary", "chemistry_materials"],
    },
    "lancet_clinical_slate": {
        "label": "Lancet / Clinical (Navy–Teal–Plum)",
        "accents": ["#00468B", "#AD002A", "#42B540", "#0099B4", "#925E9F", "#7E8C99"],
        "pastels": ["#CBDCEE", "#F2CCD5", "#D6EED6", "#CBEBF1", "#E7D9EC", "#E2E6EA"],
        "best_disciplines": ["life_medicine", "econ_social"],
    },
    "copernicus_earth_terracotta": {
        "label": "Copernicus / Earth (Slate–Terracotta–Sage)",
        "accents": ["#2B5C8F", "#C85A32", "#3B8E76", "#C9962E", "#7A6A9B", "#6E7B85"],
        "pastels": ["#D0DFEE", "#F3D9CE", "#D1E8E1", "#F4E8CC", "#E3DFEC", "#E2E6E9"],
        "best_disciplines": ["earth_climate", "engineering_agriculture"],
    },
    "editorial_monochrome_accent": {
        "label": "Minimalist Monochrome + Focal Vermilion/Blue",
        "accents": ["#1A2026", "#5B6775", "#9BA7B4", "#C0392B", "#0072B2", "#CBD3DC"],
        "pastels": ["#E4E7EC", "#EDF0F4", "#F5F7FA", "#F9D5D2", "#CFE3F5", "#F0F2F5"],
        "best_disciplines": ["econ_social", "physics_astronomy", "ai_cs"],
    },
}

LAYOUT_TOPOLOGIES: List[Dict[str, Any]] = [
    {"id": "asymmetric_hero_sidebar", "desc": "Asymmetric 1.5:1 left hero panel + right stacked effect/summary sidebar", "ar_hint": 1.65},
    {"id": "balanced_2x2_synthesis", "desc": "Balanced 2x2 four-panel Nature synthesis grid (a)(b)(c)(d)", "ar_hint": 1.28},
    {"id": "wide_1x3_stage_strip", "desc": "Wide horizontal 3-stage triptych (a)|(b)|(c) with dashed dividers", "ar_hint": 2.10},
    {"id": "top_banner_bottom_split", "desc": "Top wide overview/trajectory banner over two complementary bottom panels", "ar_hint": 1.35},
    {"id": "focused_single_dense", "desc": "High-density single-frame dual-encoding visual (e.g., Split-Triangle Matrix or Polar DNA Ring)", "ar_hint": 1.08},
]

ENCODING_GRAMMARS: List[Dict[str, Any]] = [
    {"id": "open_markers_over_raw", "desc": "White-filled open markers (○/□/△) + error bars layered over faint raw replicate dots"},
    {"id": "raincloud_effect_delta", "desc": "Half-violin KDE + inner quantile strip + companion bootstrap Gardner–Altman Δ panel"},
    {"id": "polar_iqr_lollipop_ring", "desc": "[Invented] Clutter-free polar IQR benchmark band + radial dot-lollipops (zero polygon overlap)"},
    {"id": "pareto_step_lollipop", "desc": "Stepped Pareto frontier + proportional parameter bubbles + sorted efficiency lollipop strip"},
    {"id": "split_dual_matrix", "desc": "Split lower quantitative heatmap + upper proportional significance bubble matrix"},
    {"id": "forest_waterfall_combo", "desc": "Tabular CI Forest coefficient panel + cumulative step-by-step attribution waterfall"},
    {"id": "small_multiples_ribbon", "desc": "Faceted small-multiples trajectories with shaded 95% CI ribbons & direct end-of-line labels"},
    {"id": "stage_architecture_1to1", "desc": "Strict 1:1 equal-aspect micro-rounded charcoal-outlined semantic pastel stage pipeline"},
]


def load_ledger(ledger_path: Path) -> List[Dict[str, Any]]:
    if not ledger_path.exists():
        return []
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        return [entry for entry in data if isinstance(entry, dict)]
    except Exception:
        return []


def append_ledger(ledger_path: Path, entry: Dict[str, Any]) -> None:
    hist = load_ledger(ledger_path)
    hist.append(entry)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(hist[-20:], indent=2, ensure_ascii=False), encoding="utf-8")


def mmr_select_exemplars(
    candidates: List[Dict[str, Any]],
    recent_dois: Set[str],
    recent_archetypes: Set[str],
    top_k: int = 5,
    lam: float = 0.65,
) -> List[Dict[str, Any]]:
    """Maximal Marginal Relevance reranking to enforce journal, DOI, and archetype diversity."""
    if not candidates:
        return []
    pool = list(candidates)
    selected: List[Dict[str, Any]] = []
    used_dois: Set[str] = set()
    used_journals: Dict[str, int] = {}
    used_types: Dict[str, int] = {}

    while pool and len(selected) < top_k:
        best_i, best_val = 0, -1e9
        for i, c in enumerate(pool):
            rel = float(c.get("score", 0.0))
            if c.get("doi") in recent_dois:
                rel -= 0.30
            if c.get("chart_type_siglip") in recent_archetypes:
                rel -= 0.12
            # Redundancy penalty vs already-selected items
            red = 0.0
            if c.get("doi") in used_dois:
                red += 0.60
            if used_journals.get(c.get("journal", ""), 0) >= 1:
                red += 0.18 * used_journals[c.get("journal", "")]
            ctype = c.get("chart_type_siglip") or ""
            if ctype and used_types.get(ctype, 0) >= 1:
                red += 0.22 * used_types[ctype]
            val = lam * rel - (1.0 - lam) * red
            if val > best_val:
                best_val, best_i = val, i

        pick = pool.pop(best_i)
        selected.append(pick)
        if pick.get("doi"):
            used_dois.add(pick["doi"])
        j = pick.get("journal", "")
        used_journals[j] = used_journals.get(j, 0) + 1
        ct = pick.get("chart_type_siglip") or ""
        if ct:
            used_types[ct] = used_types.get(ct, 0) + 1
    return selected


def propose_divergent_options(
    discipline: str,
    query: str,
    exemplars: List[Dict[str, Any]],
    ledger_path: Optional[Path] = None,
    n_options: int = 3,
) -> Dict[str, Any]:
    """Generate 3 maximally distinct top-journal visual design concepts, cooling down recently used choices."""
    hist = load_ledger(ledger_path) if ledger_path else []
    recent = hist[-3:]
    last_entry = hist[-1] if hist else {}
    recent_pals = {h.get("palette_id") for h in recent if h.get("palette_id")}
    recent_topos = {h.get("topology_id") for h in recent if h.get("topology_id")}
    recent_encs = {h.get("encoding_id") for h in recent if h.get("encoding_id")}

    ql = expand_bilingual_query(query).lower()

    def _tie_hash(kind: str, item_id: str) -> str:
        return hashlib.md5(f"{discipline}:{ql}:{kind}:{item_id}".encode("utf-8")).hexdigest()

    # Rank palettes: strictly avoid immediate consecutive repeat, cool down recent 3, prefer discipline fit
    pal_ranked = sorted(
        PALETTE_FAMILIES.items(),
        key=lambda kv: (
            kv[0] == last_entry.get("palette_id"),        # Never repeat immediately previous figure!
            kv[0] in recent_pals,                         # Unused in last 3 figures first!
            discipline not in kv[1]["best_disciplines"],  # Discipline match first!
            _tie_hash("pal", kv[0]),
        ),
    )

    # Rank topologies: intent-aware + discipline-aware + anti-path-dependence cooldown + hash tie-breaker
    def _topo_score(t: Dict[str, Any]) -> float:
        tid = t["id"]
        sc = 0.0
        if re.search(r"\b(matrix|heatmap|correlation|polar|radar|ring|ternary|simplex)\b", ql) and tid == "focused_single_dense":
            sc += 2.6
        if re.search(r"\b(workflow|architecture|pipeline|stage|schematic|flowchart|triptych)\b", ql) and tid == "wide_1x3_stage_strip":
            sc += 2.6
        if re.search(r"\b(trajectory|time\s*series|temporal|longitudinal|overview|ribbon|spectrum)\b", ql) and tid == "top_banner_bottom_split":
            sc += 2.6
        if re.search(r"\b(multi-panel|composite|synthesis|trial|cohort|omics)\b", ql) and tid == "balanced_2x2_synthesis":
            sc += 2.6
        if re.search(r"\b(pareto|frontier|raincloud|violin|delta|forest|waterfall|ablation)\b", ql) and tid == "asymmetric_hero_sidebar":
            sc += 2.3
        if tid == last_entry.get("topology_id"):
            sc -= 6.5
        elif tid in recent_topos:
            sc -= 3.4
        return sc

    topo_ranked = sorted(LAYOUT_TOPOLOGIES, key=lambda t: (-_topo_score(t), _tie_hash("topo", t["id"])))

    # Rank encodings: weighted word-boundary query relevance (explicit chart-type nouns outweigh modifiers) + strict cooldown
    def _enc_score(e: Dict[str, Any]) -> float:
        eid = e["id"]
        sc = 0.0
        if eid == "stage_architecture_1to1":
            if re.search(r"\b(workflow|architecture|pipeline|schematic|flowchart|diagram)\b", ql):
                sc += 3.4
        elif eid == "split_dual_matrix":
            if re.search(r"\b(matrix|heatmap|clustermap|confusion)\b", ql):
                sc += 3.4
            elif re.search(r"\bcorrelation\b", ql):
                sc += 2.2
        elif eid == "pareto_step_lollipop":
            if re.search(r"\b(pareto|frontier|flops)\b", ql):
                sc += 3.5
            elif re.search(r"\b(latency|efficiency|trade-off)\b", ql):
                sc += 1.6
            elif re.search(r"\bbenchmark\b", ql):
                sc += 0.8
        elif eid == "polar_iqr_lollipop_ring":
            if re.search(r"\b(polar|radar|spider|ring|circos)\b", ql):
                sc += 3.5
            elif re.search(r"\b(multi-metric|profile|dna)\b", ql):
                sc += 1.2
        elif eid == "forest_waterfall_combo":
            if re.search(r"\b(forest|waterfall|event\s+study|hazard)\b", ql):
                sc += 3.4
            elif re.search(r"\b(ablation|attribution|ci)\b", ql):
                sc += 1.6
            elif re.search(r"\beffect\b", ql):
                sc += 0.8
        elif eid == "raincloud_effect_delta":
            if re.search(r"\b(raincloud|violin|boxplot|half-violin)\b", ql):
                sc += 3.5
            elif re.search(r"\b(distribution|paired|dose)\b", ql):
                sc += 1.4
        elif eid == "small_multiples_ribbon":
            if re.search(r"\b(time\s*series|trajectory|scissors|ribbon|evolution)\b", ql):
                sc += 3.2
            elif re.search(r"\b(temporal|margin|growth|trend|yoy)\b", ql):
                sc += 1.5
            elif re.search(r"\bcurve\b", ql):
                sc += 0.9
        elif eid == "open_markers_over_raw":
            if re.search(r"\b(replicate|raw|scatter|versus|vs|contrast)\b", ql):
                sc += 2.3
            elif re.search(r"\b(compare|comparison)\b", ql):
                sc += 1.0
        if eid == last_entry.get("encoding_id"):
            sc -= 6.5  # strict anti-consecutive-repetition lock!
        elif eid in recent_encs:
            sc -= 3.4  # always outweighs single keyword boost across 3-figure window
        return sc

    enc_ranked = sorted(ENCODING_GRAMMARS, key=lambda e: (-_enc_score(e), _tie_hash("enc", e["id"])))

    def _enc_topo_compat(eid: str, tid: str) -> float:
        """Couple layout topology to chosen visual encoding (e.g. stage_architecture_1to1 -> wide_1x3_stage_strip, never AR=1.08 square)."""
        if eid == "stage_architecture_1to1":
            if tid == "wide_1x3_stage_strip":
                return 3.5
            if tid == "focused_single_dense":
                return -4.0
        elif eid in ("polar_iqr_lollipop_ring", "split_dual_matrix"):
            if tid == "focused_single_dense":
                return 3.2
            if tid == "wide_1x3_stage_strip":
                return -2.5
        elif eid == "small_multiples_ribbon":
            if tid in ("top_banner_bottom_split", "balanced_2x2_synthesis"):
                return 1.8
        elif eid in ("pareto_step_lollipop", "raincloud_effect_delta", "forest_waterfall_combo"):
            if tid == "asymmetric_hero_sidebar":
                return 1.5
        return 0.0

    remaining_topos = list(LAYOUT_TOPOLOGIES)
    options: List[Dict[str, Any]] = []
    n_sel = min(n_options, len(pal_ranked), len(remaining_topos), len(enc_ranked))
    for k in range(n_sel):
        pal_id, pal_info = pal_ranked[k]
        enc = enc_ranked[k]
        # Pick best compatible topology not yet used by earlier options in this proposal
        remaining_topos.sort(
            key=lambda t: (- (_topo_score(t) + _enc_topo_compat(enc["id"], t["id"])), _tie_hash("topo", t["id"]))
        )
        topo = remaining_topos.pop(0)
        ex_ref = exemplars[k] if k < len(exemplars) else (exemplars[0] if exemplars else None)
        options.append({
            "option_id": f"Option_{chr(65 + k)}",
            "palette_id": pal_id,
            "palette_label": pal_info["label"],
            "accents": pal_info["accents"],
            "pastels": pal_info["pastels"],
            "topology_id": topo["id"],
            "topology_desc": topo["desc"],
            "recommended_ar": topo["ar_hint"],
            "encoding_id": enc["id"],
            "encoding_desc": enc["desc"],
            "anchored_exemplar": {
                "journal": ex_ref["journal"],
                "year": ex_ref["year"],
                "doi": ex_ref["doi"],
                "chart_type_siglip": ex_ref.get("chart_type_siglip"),
            } if ex_ref else None,
            "cooldown_avoided": {
                "palette_fresh": pal_id not in recent_pals,
                "topology_fresh": topo["id"] not in recent_topos,
                "encoding_fresh": enc["id"] not in recent_encs,
            },
        })

    # Compute portfolio diversity score across recent history + Option_A
    unique_pals = len({h.get("palette_id") for h in recent if h.get("palette_id")} | {options[0]["palette_id"]})
    unique_encs = len({h.get("encoding_id") for h in recent if h.get("encoding_id")} | {options[0]["encoding_id"]})
    denom = max(1, len(recent) + 1)
    diversity_index = round(0.5 * (unique_pals / denom + unique_encs / denom) * 100.0, 1)

    return {
        "anti_convergence_active": True,
        "recent_ledger_count": len(recent),
        "portfolio_diversity_score": diversity_index,
        "divergent_options": options,
    }
