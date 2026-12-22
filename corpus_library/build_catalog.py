"""Generate a browsable, fine-grained categorized template catalog under `corpus_library/` (V5.0).

Reads `registry/enriched_metadata.parquet` (clean 8,000-fig CC-BY/CC0 corpus with fine taxonomy
+ 50 built-in Python templates) and builds lightweight Git-friendly indexes — zero WebP binaries
committed to Git:
  - corpus_library/README.md                         (8x16 + 32-archetype + 50-template overview)
  - corpus_library/catalog_index.json                (compact records with dual-source Release/OA pointers)
  - corpus_library/by_discipline/<discipline>.md     (8 discipline catalogs)
  - corpus_library/by_archetype/<coarse_type>.md     (16 coarse SigLIP archetype catalogs)
  - corpus_library/by_fine_archetype/<fine_type>.md  (active fine-grained archetype catalogs)
  - corpus_library/by_template/<template_fn>.md      (mapped built-in Python template catalogs)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = ROOT / "registry" / "enriched_metadata.parquet"
STATS_PATH = ROOT / "registry" / "dataset_stats.json"
TPL_REG_PATH = ROOT / "corpus_library" / "template_registry.json"
LIB_DIR = ROOT / "corpus_library"
DISC_DIR = LIB_DIR / "by_discipline"
ARCH_DIR = LIB_DIR / "by_archetype"
FINE_DIR = LIB_DIR / "by_fine_archetype"
TPL_DIR = LIB_DIR / "by_template"


def _safe_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    try:
        return [str(x) for x in list(val)]
    except Exception:
        return []


def _md_escape(s: str) -> str:
    return str(s or "").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def build_catalog() -> Dict[str, Any]:
    v03_ids_path = ROOT / "registry" / "v03_available_ids.txt"
    v03_ids = set(
        ln.strip() for ln in v03_ids_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ) if v03_ids_path.exists() else set()
    df = pd.read_parquet(PARQUET_PATH)
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    release_tag = str(stats["release_tag"])
    repo_slug = "cjnlyr/topjournal-fig-workflow"
    has_fine = "fine_archetype" in df.columns

    assert len(df) == int(stats["total_figures"]), f"Expected {stats['total_figures']} rows, got {len(df)}"
    assert int(df["chart_type_siglip"].isna().sum()) == 0, "Found unenriched chart_type_siglip rows!"

    for d_out in (DISC_DIR, ARCH_DIR, FINE_DIR, TPL_DIR):
        d_out.mkdir(parents=True, exist_ok=True)
        for old_md in d_out.glob("*.md"):
            old_md.unlink()

    records: List[Dict[str, Any]] = []
    by_disc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_arch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_fine: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_tpl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    matrix: Dict[str, Counter] = defaultdict(Counter)
    fine_matrix: Dict[str, Counter] = defaultdict(Counter)

    sort_cols = ["discipline", "fine_archetype" if has_fine else "chart_type_siglip", "is_canonical_exemplar", "chart_type_conf", "year"]
    df_sorted = df.sort_values(by=sort_cols, ascending=[True, True, False, False, False])

    for _, row in df_sorted.iterrows():
        pal = _safe_list(row.get("dominant_hex_palette"))[:5]
        cap = _md_escape(str(row.get("caption", "")))[:120]
        rec = {
            "id": str(row["figure_id"]),
            "d": str(row["discipline"]),
            "ct": str(row["chart_type_siglip"]),
            "ct2": str(row.get("chart_type_siglip_top2", "")),
            "conf": round(float(row.get("chart_type_conf", 0.0)), 4),
            "canon": bool(row.get("is_canonical_exemplar", False)),
            "fa": str(row.get("fine_archetype", row["chart_type_siglip"])),
            "fa2": str(row.get("fine_archetype_secondary", "")),
            "fconf": round(float(row.get("fine_archetype_conf", row.get("chart_type_conf", 0.0))), 4),
            "fsrc": str(row.get("fine_archetype_source", "coarse_only")),
            "fcanon": bool(row.get("is_fine_canonical", row.get("is_canonical_exemplar", False))),
            "tpl": str(row.get("recommended_template", "")),
            "mq": str(row.get("template_match_quality", "")),
            "j": str(row["journal"]),
            "y": int(row["year"]),
            "doi": str(row["doi"]),
            "lic": str(row["license_spdx"]),
            "w": int(row["width"]),
            "h": int(row["height"]),
            "ar": round(float(row["aspect_ratio"]), 3),
            "wb": round(float(row["white_bg_ratio"]), 3),
            "pal": pal,
            "sh": str(row["shard_name"]),
            "sr": "v0.3-corpus" if str(row["figure_id"]) in v03_ids else "",
            "mp": str(row["member_path"]),
            "url": str(row.get("image_source_url", "")),
            "cap": cap,
        }
        records.append(rec)
        by_disc[rec["d"]].append(rec)
        by_arch[rec["ct"]].append(rec)
        by_fine[rec["fa"]].append(rec)
        if rec["tpl"]:
            by_tpl[rec["tpl"]].append(rec)
        matrix[rec["d"]][rec["ct"]] += 1
        fine_matrix[rec["d"]][rec["fa"]] += 1

    discs = sorted(by_disc.keys())
    archs = sorted(by_arch.keys())
    fines = sorted(by_fine.keys())
    tpls = sorted(by_tpl.keys())
    n_canon = sum(1 for r in records if r["canon"])
    n_fcanon = sum(1 for r in records if r["fcanon"])

    tpl_reg = json.loads(TPL_REG_PATH.read_text(encoding="utf-8")) if TPL_REG_PATH.exists() else {}
    n_all_tpls = int(tpl_reg.get("n_builtin_templates", len(tpls)))
    n_v03 = sum(1 for r in records if r["sr"] == "v0.3-corpus")
    n_oa = len(records) - n_v03
    catalog_payload = {
        "version": str(tpl_reg.get("version", "V5.0")) if has_fine else "V3.0",
        "release_tag": release_tag,
        "shard_fallback_tag": "v0.3-corpus",
        "n_in_v03_shards": n_v03,
        "n_direct_oa_only": n_oa,
        "repo_slug": repo_slug,
        "total_figures": len(records),
        "n_disciplines": len(discs),
        "n_archetypes": len(archs),
        "n_fine_archetypes": len(fines),
        "n_builtin_templates": n_all_tpls,
        "n_canonical_centroids": n_canon,
        "n_fine_canonical_centroids": n_fcanon,
        "disciplines": discs,
        "archetypes": archs,
        "fine_archetypes": fines,
        "builtin_templates": tpl_reg.get("builtin_templates", tpls),
        "matrix_discipline_x_archetype": {d: dict(sorted(matrix[d].items())) for d in discs},
        "matrix_discipline_x_fine": {d: dict(sorted(fine_matrix[d].items())) for d in discs},
        "figures": records,
    }
    (LIB_DIR / "catalog_index.json").write_text(
        json.dumps(catalog_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # 1. Per-discipline catalogs (8)
    for d in discs:
        rows_d = by_disc[d]
        sh = rows_d[0]["sh"]
        mb = stats["shards"][sh]["size_mb"]
        fa_cnt = Counter(r["fa"] for r in rows_d)
        n_d_v03 = sum(1 for r in rows_d if r["sr"] == "v0.3-corpus")
        n_d_oa = len(rows_d) - n_d_v03
        lines = [
            f"# Discipline Reference Library: `{d}` ({len(rows_d)} Verified Figures · V5.0)",
            "",
            f"- **Dual-Source Pull**: `{n_d_v03}` figures in [`v0.3-corpus/{sh}`](https://github.com/{repo_slug}/releases/download/v0.3-corpus/{sh}) + `{n_d_oa}` newly added clean figures pulled directly via verified OA `image_source_url` (zero 404s)",
            f"- **Fine Centroids ★**: `{sum(1 for r in rows_d if r['fcanon'])}` | **Coarse Centroids**: `{sum(1 for r in rows_d if r['canon'])}`",
            "```bash",
            f"python -m corpus_library.fetch_library --discipline {d} --out corpus_library/downloaded",
            "```",
            "",
            "## Fine-Grained Archetype Breakdown",
            "",
            "| Fine Archetype | Count | Recommended Template |",
            "| :--- | :---: | :--- |",
        ]
        for fa, cnt in fa_cnt.most_common():
            tpl_n = next((r["tpl"] for r in rows_d if r["fa"] == fa), "")
            lines.append(f"| [`{fa}`](../by_fine_archetype/{fa}.md) | **{cnt}** | [`{tpl_n}`](../by_template/{tpl_n}.md) |")
        lines += [
            "",
            f"## Figure Index (Fine Centroids ★ First; {len(rows_d)} rows)",
            "",
            "| ★ | Figure ID | Fine Archetype | Template | Journal (Year) | Size (AR) | WB | Palette |",
            "| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
        ]
        for r in sorted(rows_d, key=lambda x: (not x["fcanon"], x["fa"], -x["fconf"])):
            star = "★" if r["fcanon"] else ""
            pal_s = " ".join(f"`{h}`" for h in r["pal"][:2])
            lines.append(
                f"| {star} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['fa']}` | `{r['tpl']}` | "
                f"{_md_escape(r['j'])} ({r['y']}) | {r['w']}×{r['h']} ({r['ar']:.2f}) | {r['wb']*100:.0f}% | {pal_s} |"
            )
        (DISC_DIR / f"{d}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Per-coarse-archetype catalogs (16)
    for ct in archs:
        rows_c = sorted(by_arch[ct], key=lambda r: (not r["canon"], -r["conf"], r["d"], r["id"]))
        d_counts = Counter(r["d"] for r in rows_c)
        lines = [
            f"# Coarse Visual Archetype: `{ct}` ({len(rows_c)} Figures)",
            "",
            "```bash",
            f"python -m corpus_library.fetch_library --archetype {ct} --limit 30 --out corpus_library/downloaded",
            "```",
            "",
            "| Discipline | Count |",
            "| :--- | :---: |",
            *[f"| [`{d}`](../by_discipline/{d}.md) | {cnt} |" for d, cnt in d_counts.most_common()],
            "",
            "| ★ | Figure ID | Discipline | Fine Sub-Type | Journal (Year) | Size (AR) |",
            "| :---: | :--- | :--- | :--- | :--- | :---: |",
            *[
                f"| {'★' if r['canon'] else ''} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['d']}` | `{r['fa']}` | {_md_escape(r['j'])} ({r['y']}) | {r['w']}×{r['h']} ({r['ar']:.2f}) |"
                for r in rows_c[:300]
            ],
        ]
        if len(rows_c) > 300:
            lines.append(f"\n> Showing top 300 of {len(rows_c)} figures here for fast GitHub rendering. All {len(rows_c)} records are in `catalog_index.json` and pullable via `fetch_library.py`.")
        (ARCH_DIR / f"{ct}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Per-fine-archetype catalogs (31+ active)
    tpl_reg = json.loads(TPL_REG_PATH.read_text(encoding="utf-8")) if TPL_REG_PATH.exists() else {}
    for fa in fines:
        rows_f = sorted(by_fine[fa], key=lambda r: (not r["fcanon"], r["fsrc"] != "seed_caption_siglip", -r["fconf"], r["d"], r["id"]))
        d_counts = Counter(r["d"] for r in rows_f)
        tpl_n = rows_f[0]["tpl"]
        meta_fa = tpl_reg.get("archetypes", {}).get(fa, {})
        lines = [
            f"# Fine Archetype: `{fa}` ({len(rows_f)} Verified Figures)",
            "",
            f"- **Recommended Template**: [`{tpl_n}`](../by_template/{tpl_n}.md) (`{meta_fa.get('module','')}`, match=`{meta_fa.get('match_quality','')}`)",
            f"- **Summary**: {meta_fa.get('description','')}",
            f"- **Fine Centroids ★**: `{sum(1 for r in rows_f if r['fcanon'])}` | **Seed / SigLIP-Proto**: `{sum(1 for r in rows_f if r['fsrc']=='seed_caption_siglip')}` / `{sum(1 for r in rows_f if r['fsrc']=='siglip_prototype')}`",
            "```bash",
            f"python -m corpus_library.fetch_library --fine-archetype {fa} --limit 25 --out corpus_library/downloaded",
            "```",
            "",
            "| Discipline | Count |",
            "| :--- | :---: |",
            *[f"| [`{d}`](../by_discipline/{d}.md) | {cnt} |" for d, cnt in d_counts.most_common()],
            "",
            "| ★ | Figure ID | Discipline | Source | Conf | Journal (Year) | Size (AR) |",
            "| :---: | :--- | :--- | :--- | :---: | :--- | :---: |",
            *[
                f"| {'★' if r['fcanon'] else ''} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['d']}` | `{r['fsrc']}` | {r['fconf']:.2f} | {_md_escape(r['j'])} ({r['y']}) | {r['w']}×{r['h']} ({r['ar']:.2f}) |"
                for r in rows_f[:250]
            ],
        ]
        if len(rows_f) > 250:
            lines.append(f"\n> Showing top 250 of {len(rows_f)} figures for fast web preview; all {len(rows_f)} are in `catalog_index.json`.")
        (FINE_DIR / f"{fa}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Per-Python-template catalogs (18 built-in templates)
    for tpl_n in tpls:
        rows_t = sorted(by_tpl[tpl_n], key=lambda r: (not r["fcanon"], r["mq"] != "exact", -r["fconf"], r["d"]))
        fa_cnt = Counter(r["fa"] for r in rows_t)
        mod_n = tpl_reg.get("builtin_template_modules", {}).get(tpl_n, "templates.extended_templates")
        lines = [
            f"# Built-In Python Template: `{tpl_n}` ({len(rows_t)} Matched Corpus Figures)",
            "",
            f"- **Import**: `from {mod_n} import {tpl_n}`",
            f"- **Mapped Fine Archetypes**: " + ", ".join(f"`{k}` ({v})" for k, v in fa_cnt.most_common()),
            "```bash",
            f"python -m corpus_library.fetch_library --template {tpl_n} --limit 20 --out corpus_library/downloaded",
            "```",
            "",
            "| ★ | Figure ID | Discipline | Fine Archetype | Match | Journal (Year) | AR |",
            "| :---: | :--- | :--- | :--- | :---: | :--- | :---: |",
            *[
                f"| {'★' if r['fcanon'] else ''} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['d']}` | `{r['fa']}` | `{r['mq']}` | {_md_escape(r['j'])} ({r['y']}) | {r['ar']:.2f} |"
                for r in rows_t[:200]
            ],
        ]
        if len(rows_t) > 200:
            lines.append(f"\n> Showing top 200 of {len(rows_t)} figures; all {len(rows_t)} are indexed in `catalog_index.json`.")
        (TPL_DIR / f"{tpl_n}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. Top-level corpus_library/README.md
    readme = [
        f"# Top-Journal Fine-Grained Reference & Template Library (`{len(records):,}` Figures · `{release_tag}` · V5.0)",
        "",
        f"Categorized browse & on-demand fetch index covering **all `{len(records):,}` clean CC-BY/CC0 top-journal figures** "
        f"across **`{len(discs)}` disciplines × `{len(fines)}` active fine-grained archetypes** (`{len(archs)}` coarse SigLIP classes, "
        f"**`{n_fcanon}` fine canonical centroids**), alongside **`{n_all_tpls}` built-in pure-Python templates** (`{len(tpls)}` directly mapped to corpus archetypes).",
        "",
        f"> **Zero-Bloat Git & Zero-404 Dual-Source Fetching**: Raw `.webp` images stay outside Git. "
        f"`fetch_library.py` pulls `{n_v03:,}` surviving clean figures from [GitHub Release `v0.3-corpus`](https://github.com/{repo_slug}/releases/tag/v0.3-corpus) "
        f"(only extracting whitelisted clean IDs) and fetches the `{n_oa:,}` newly added `v0.4-clean` figures directly from their verified open-access `image_source_url` "
        "into `<out>/<discipline>/<fine_archetype>/<figure_id>.webp` plus a `manifest.json`. *(Bulk `v0.4-clean` tarballs are not yet mirrored to Releases.)*",
        "",
        "> **Interactive HTML Explorer**: Open [`corpus_library/index.html`](index.html) directly in any browser (zero server, zero CDN, works offline via `file://` or GitHub Pages) to browse thumbnails first, filter live across discipline × fine archetype × template × provenance × aspect ratio × white canvas %, check figures into a **Selection Cart**, and copy exact `--ids` / `--ids-file` pull commands.",
        "",
        "## Quick Pull Commands",
        "",
        "```bash",
        "# 1. Print full discipline x fine-archetype x template matrix (offline, instant)",
        "python -m corpus_library.fetch_library --list",
        "",
        "# 2. Pull figures matching ANY mapped Python template (e.g., Kaplan-Meier survival)",
        "python -m corpus_library.fetch_library --template plot_kaplan_meier_survival --limit 15 --out corpus_library/downloaded",
        "",
        "# 3. Pull figures by fine-grained archetype (e.g., XPS/XRD/Raman spectra or DID event studies)",
        "python -m corpus_library.fetch_library --fine-archetype spectra_xrd_ftir_waveform --discipline chemistry_materials --limit 20 --out corpus_library/downloaded",
        "",
        f"# 4. Pull ALL {n_fcanon} fine-grained canonical centroids across 8 disciplines",
        "python -m corpus_library.fetch_library --fine-canonical-only --out corpus_library/downloaded",
        "",
        "# 5. Pull by English or Chinese keyword search",
        "python -m corpus_library.fetch_library --query \"volcano differential expression\" --discipline life_medicine --limit 10 --out corpus_library/downloaded",
        "```",
        "",
        f"## Mapped Built-In Python Templates (`{len(tpls)}` mapped / `{n_all_tpls}` total in `templates/`)",
        "",
        "| Built-In Python Function | Matched Figs | Fine Centroids ★ | Catalog |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for tpl_n in sorted(tpls, key=lambda t: -len(by_tpl[t])):
        rows_t = by_tpl[tpl_n]
        readme.append(
            f"| **`{tpl_n}`** | {len(rows_t)} | {sum(1 for r in rows_t if r['fcanon'])} | [`by_template/{tpl_n}.md`](by_template/{tpl_n}.md) |"
        )

    readme += [
        "",
        f"## `{len(fines)}` Active Fine-Grained Archetypes (`by_fine_archetype/`)",
        "",
        "| Fine Archetype | Figures | Fine ★ | Seed / SigLIP-Proto | Built-In Template | Catalog |",
        "| :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for fa in sorted(fines, key=lambda k: -len(by_fine[k])):
        rows_f = by_fine[fa]
        n_seed = sum(1 for r in rows_f if r["fsrc"] == "seed_caption_siglip")
        n_pr = sum(1 for r in rows_f if r["fsrc"] == "siglip_prototype")
        readme.append(
            f"| `{fa}` | {len(rows_f)} | {sum(1 for r in rows_f if r['fcanon'])} | {n_seed} / {n_pr} | `{rows_f[0]['tpl']}` | [`by_fine_archetype/{fa}.md`](by_fine_archetype/{fa}.md) |"
        )

    readme += [
        "",
        "## Browse by Discipline (`by_discipline/`)",
        "",
        "| Discipline | Figures | Fine Centroids ★ | Shard Size | Catalog |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for d in discs:
        rows_d = by_disc[d]
        sh = rows_d[0]["sh"]
        mb = stats["shards"][sh]["size_mb"]
        readme.append(
            f"| **`{d}`** | {len(rows_d)} | {sum(1 for r in rows_d if r['fcanon'])} | {mb} MB | [`by_discipline/{d}.md`](by_discipline/{d}.md) |"
        )

    readme += ["", "## Rebuild Index & HTML Explorer", "", "```bash", "python -m corpus_library.build_fine_index --visual-index <path/to/visual_index_so400m_v0.4-corpus.npz>", "python -m corpus_library.build_catalog", "python -m corpus_library.build_explorer", "```"]
    (LIB_DIR / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in LIB_DIR.rglob("*") if p.is_file() and p.suffix in {".md", ".json"})
    print(
        f"[CATALOG V5] {len(records)} figs ({n_v03} v0.3 + {n_oa} OA) | {len(discs)} disc | {len(fines)} fine archetypes | "
        f"{len(tpls)}/{n_all_tpls} templates | {n_fcanon} fine centroids | size = {total_bytes / (1024*1024):.2f} MiB"
    )
    return catalog_payload


if __name__ == "__main__":
    build_catalog()
