"""Generate a browsable, categorized 5,600-figure template catalog under `corpus_library/`.

Reads `registry/enriched_metadata.parquet` (100% SigLIP-SO400M indexed, 0 unenriched rows)
and builds lightweight Git-friendly indexes — zero WebP binaries committed to Git:
  - corpus_library/README.md
  - corpus_library/catalog_index.json  (5,600 compact records with Release shard pointers)
  - corpus_library/by_discipline/<discipline>.md  (8 discipline catalogs)
  - corpus_library/by_archetype/<chart_type>.md   (16 SigLIP visual archetype catalogs)

Every real WebP image can be fetched on demand by discipline, visual archetype, canonical
centroid flag, journal, or search query via `python -m corpus_library.fetch_library`.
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
LIB_DIR = ROOT / "corpus_library"
DISC_DIR = LIB_DIR / "by_discipline"
ARCH_DIR = LIB_DIR / "by_archetype"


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
    df = pd.read_parquet(PARQUET_PATH)
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    release_tag = str(stats["release_tag"])
    repo_slug = "cjnlyr/topjournal-fig-workflow"

    assert len(df) == int(stats["total_figures"]), f"Expected {stats['total_figures']} rows, got {len(df)}"
    assert int(df["chart_type_siglip"].isna().sum()) == 0, "Found unenriched chart_type_siglip rows!"

    DISC_DIR.mkdir(parents=True, exist_ok=True)
    ARCH_DIR.mkdir(parents=True, exist_ok=True)

    # Clear stale markdown files before rebuilding
    for old_md in list(DISC_DIR.glob("*.md")) + list(ARCH_DIR.glob("*.md")):
        old_md.unlink()

    records: List[Dict[str, Any]] = []
    by_disc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_arch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    matrix: Dict[str, Counter] = defaultdict(Counter)

    df_sorted = df.sort_values(
        by=["discipline", "chart_type_siglip", "is_canonical_exemplar", "chart_type_conf", "year"],
        ascending=[True, True, False, False, False],
    )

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
            "mp": str(row["member_path"]),
            "url": str(row.get("image_source_url", "")),
            "cap": cap,
        }
        records.append(rec)
        by_disc[rec["d"]].append(rec)
        by_arch[rec["ct"]].append(rec)
        matrix[rec["d"]][rec["ct"]] += 1

    discs = sorted(by_disc.keys())
    archs = sorted(by_arch.keys())
    n_canon = sum(1 for r in records if r["canon"])

    # 1. Write compact machine-readable index
    catalog_payload = {
        "release_tag": release_tag,
        "repo_slug": repo_slug,
        "total_figures": len(records),
        "n_disciplines": len(discs),
        "n_archetypes": len(archs),
        "n_canonical_centroids": n_canon,
        "disciplines": discs,
        "archetypes": archs,
        "matrix_discipline_x_archetype": {d: dict(sorted(matrix[d].items())) for d in discs},
        "figures": records,
    }
    idx_path = LIB_DIR / "catalog_index.json"
    idx_path.write_text(json.dumps(catalog_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 2. Write 8 per-discipline markdown catalogs
    for d in discs:
        rows_d = by_disc[d]
        shard_name = rows_d[0]["sh"]
        shard_mb = stats["shards"][shard_name]["size_mb"]
        ct_counts = Counter(r["ct"] for r in rows_d)
        lines = [
            f"# Discipline Reference Library: `{d}` ({len(rows_d)} Verified CC-BY/CC0 Figures)",
            "",
            f"- **Release Shard**: [`{shard_name}`](https://github.com/{repo_slug}/releases/download/{release_tag}/{shard_name}) (`{shard_mb} MB`)",
            f"- **Canonical Centroids**: `{sum(1 for r in rows_d if r['canon'])}`",
            f"- **Pull Entire Discipline (auto-sorted into `<archetype>/` folders)**:",
            "```bash",
            f"python -m corpus_library.fetch_library --discipline {d} --out corpus_library/downloaded/{d}",
            "```",
            "",
            "## Archetype Breakdown",
            "",
            "| Visual Archetype (`SigLIP-SO400M`) | Count | Pull Command |",
            "| :--- | :---: | :--- |",
        ]
        for ct, cnt in ct_counts.most_common():
            lines.append(
                f"| [`{ct}`](../by_archetype/{ct}.md) | **{cnt}** | "
                f"`python -m corpus_library.fetch_library --discipline {d} --archetype {ct} --out corpus_library/downloaded` |"
            )
        lines += [
            "",
            "## Full Figure Index (Canonical Centroids ★ Listed First Within Each Archetype)",
            "",
            "| ★ | Figure ID | Archetype | Journal (Year) | Size (AR) | White BG | License | Palette | Shard Member |",
            "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
        ]
        for r in rows_d:
            star = "★" if r["canon"] else ""
            pal_s = " ".join(f"`{h}`" for h in r["pal"][:3])
            j_short = _md_escape(r["j"])
            lines.append(
                f"| {star} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['ct']}` | {j_short} ({r['y']}) | "
                f"{r['w']}×{r['h']} ({r['ar']:.2f}) | {r['wb']*100:.0f}% | {r['lic']} | {pal_s} | `{r['mp']}` |"
            )
        (DISC_DIR / f"{d}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Write 16 per-archetype markdown catalogs
    for ct in archs:
        rows_c = sorted(by_arch[ct], key=lambda r: (not r["canon"], -r["conf"], r["d"], r["id"]))
        d_counts = Counter(r["d"] for r in rows_c)
        lines = [
            f"# Visual Archetype Library: `{ct}` ({len(rows_c)} Verified CC-BY/CC0 Figures)",
            "",
            f"- **Disciplines Covered**: `{len(d_counts)}` | **Canonical Centroids**: `{sum(1 for r in rows_c if r['canon'])}`",
            f"- **Pull Top 30 Archetype Figures (auto-sorted into `<discipline>/<archetype>/`)**:",
            "```bash",
            f"python -m corpus_library.fetch_library --archetype {ct} --limit 30 --out corpus_library/downloaded",
            "```",
            "",
            "## Discipline Breakdown",
            "",
            "| Discipline | Count | Pull Command |",
            "| :--- | :---: | :--- |",
        ]
        for d, cnt in d_counts.most_common():
            lines.append(
                f"| [`{d}`](../by_discipline/{d}.md) | **{cnt}** | "
                f"`python -m corpus_library.fetch_library --discipline {d} --archetype {ct} --out corpus_library/downloaded` |"
            )
        lines += [
            "",
            "## Full Figure Index (★ = Canonical Centroid)",
            "",
            "| ★ | Figure ID | Discipline | Journal (Year) | Conf | Size (AR) | White BG | Palette | Shard Member |",
            "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
        ]
        for r in rows_c:
            star = "★" if r["canon"] else ""
            pal_s = " ".join(f"`{h}`" for h in r["pal"][:3])
            lines.append(
                f"| {star} | [`{r['id']}`](https://doi.org/{r['doi']}) | `{r['d']}` | {_md_escape(r['j'])} ({r['y']}) | "
                f"{r['conf']:.2f} | {r['w']}×{r['h']} ({r['ar']:.2f}) | {r['wb']*100:.0f}% | {pal_s} | `{r['mp']}` |"
            )
        (ARCH_DIR / f"{ct}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Write top-level corpus_library/README.md with cross-tab matrix
    readme = [
        f"# Top-Journal Reference Template Library (`{len(records):,}` Verified Figures · `{release_tag}`)",
        "",
        f"Categorized browse & on-demand fetch index for **all `{len(records):,}` dual-layer audited CC-BY/CC0 top-journal figures** "
        f"across **`{len(discs)}` disciplines × `{len(archs)}` `SigLIP-SO400M` visual archetypes** (`{n_canon}` canonical centroids).",
        "",
        f"> **Zero-Bloat Git Design**: Raw `.webp` images (`{stats['total_shards_mb']} MB`) stay on "
        f"[GitHub Release `{release_tag}`](https://github.com/{repo_slug}/releases/tag/{release_tag}) instead of Git history. "
        "Every Markdown/JSON index lives right here in Git (~7.5 MiB uncompressed text), and `fetch_library.py` downloads and sorts **only the category you ask for** "
        "into `<out>/<discipline>/<archetype>/<figure_id>.webp` plus a `manifest.json`.",
        "",
        "## Quick Pull Commands",
        "",
        "```bash",
        "# 1. Inspect the full 8 x 16 category matrix (offline, instant)",
        "python -m corpus_library.fetch_library --list",
        "",
        "# 2. Pull ALL 700 figures for one discipline (auto-sorted by visual archetype)",
        "python -m corpus_library.fetch_library --discipline ai_cs --out corpus_library/downloaded",
        "",
        "# 3. Pull ONLY one visual archetype inside a discipline (e.g., 25 raincloud/violin figs)",
        "python -m corpus_library.fetch_library --discipline econ_social --archetype violin_box_raincloud --limit 25 --out corpus_library/downloaded",
        "",
        "# 4. Pull ALL 110 canonical centroid exemplars across all 8 disciplines",
        "python -m corpus_library.fetch_library --canonical-only --out corpus_library/downloaded",
        "",
        "# 5. Search by keyword (English or Chinese) and materialize actual WebP images",
        "python -m corpus_library.fetch_library --query \"survival forest plot clinical\" --discipline life_medicine --limit 10 --out corpus_library/downloaded",
        "```",
        "",
        "## Browse by Discipline (`by_discipline/`)",
        "",
        "| Discipline | Figures | Canonical ★ | Shard Size | Catalog |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for d in discs:
        rows_d = by_disc[d]
        sh = rows_d[0]["sh"]
        mb = stats["shards"][sh]["size_mb"]
        readme.append(
            f"| **`{d}`** | {len(rows_d)} | {sum(1 for r in rows_d if r['canon'])} | {mb} MB | [`by_discipline/{d}.md`](by_discipline/{d}.md) |"
        )

    readme += [
        "",
        "## Browse by Visual Archetype (`by_archetype/`)",
        "",
        "| Visual Archetype (`SigLIP-SO400M`) | Figures | Canonical ★ | Disciplines | Catalog |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for ct in sorted(archs, key=lambda c: -len(by_arch[c])):
        rows_c = by_arch[ct]
        readme.append(
            f"| **`{ct}`** | {len(rows_c)} | {sum(1 for r in rows_c if r['canon'])} | {len({r['d'] for r in rows_c})} | [`by_archetype/{ct}.md`](by_archetype/{ct}.md) |"
        )

    readme += [
        "",
        "## Full `8 Disciplines × 16 Archetypes` Matrix",
        "",
        "| Archetype \\ Discipline | " + " | ".join(f"`{d.split('_')[0]}`" for d in discs) + " | Total |",
        "| :--- | " + " | ".join(":---:" for _ in discs) + " | :---: |",
    ]
    for ct in sorted(archs, key=lambda c: -len(by_arch[c])):
        cells = [str(matrix[d].get(ct, 0)) for d in discs]
        readme.append(f"| `{ct}` | " + " | ".join(cells) + f" | **{len(by_arch[ct])}** |")

    readme += [
        "",
        "## Rebuild Catalog After Future Corpus Expansions",
        "",
        "```bash",
        "python -m corpus_library.build_catalog",
        "```",
    ]
    (LIB_DIR / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in LIB_DIR.rglob("*") if p.is_file() and p.suffix in {".md", ".json"})
    print(
        f"[CATALOG] Built {len(records)} figures across {len(discs)} disciplines x {len(archs)} archetypes "
        f"({n_canon} canonical centroids) | catalog size = {total_bytes / (1024*1024):.2f} MiB"
    )
    return catalog_payload


if __name__ == "__main__":
    build_catalog()
