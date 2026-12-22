"""On-demand categorized image fetcher for the 5,600-figure top-journal reference library.

Downloads ONLY the needed discipline shard(s) from GitHub Release `v0.3-corpus` (zero Git LFS,
zero bloat inside the repo) and extracts selected figures organized cleanly as:
    <out>/<discipline>/<chart_type_siglip>/<figure_id>.webp
along with a `manifest.json` carrying full DOI, journal, license, aspect ratio, and palette metadata.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "corpus_library" / "catalog_index.json"
SKILL_SCRIPTS = ROOT / "skill" / "topjournal-figure-workflow" / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))


def load_catalog() -> Dict[str, Any]:
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CATALOG_PATH}. Run `python -m corpus_library.build_catalog` first."
        )
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def print_matrix(cat: Dict[str, Any]) -> None:
    discs = cat["disciplines"]
    archs = cat["archetypes"]
    mx = cat["matrix_discipline_x_archetype"]
    print(f"=== TOP-JOURNAL TEMPLATE LIBRARY ({cat['total_figures']} figs | {cat['release_tag']} | {cat['n_canonical_centroids']} canonical centroids) ===")
    print(f"Disciplines ({len(discs)}): {', '.join(discs)}")
    print("\nCounts by Visual Archetype (SigLIP-SO400M):")
    arch_totals = {a: sum(mx[d].get(a, 0) for d in discs) for a in archs}
    for a, tot in sorted(arch_totals.items(), key=lambda kv: -kv[1]):
        per_d = ", ".join(f"{d.split('_')[0]}={mx[d].get(a,0)}" for d in discs if mx[d].get(a, 0) > 0)
        print(f"  - {a:28s}: {tot:4d}  ({per_d})")
    print("\nCounts by Discipline:")
    for d in discs:
        print(f"  - {d:24s}: {sum(mx[d].values()):4d}")


def filter_figures(
    cat: Dict[str, Any],
    discipline: Optional[str] = None,
    archetype: Optional[str] = None,
    journal: Optional[str] = None,
    canonical_only: bool = False,
    white_bg_min: Optional[float] = None,
    query: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    figs = cat["figures"]
    if discipline:
        dl = discipline.strip().lower()
        figs = [r for r in figs if r["d"].lower() == dl]
    if archetype:
        al = archetype.strip().lower()
        figs = [r for r in figs if r["ct"].lower() == al or al in r["ct"].lower()]
    if journal:
        jl = journal.strip().lower()
        figs = [r for r in figs if jl in r["j"].lower()]
    if canonical_only:
        figs = [r for r in figs if r["canon"]]
    if white_bg_min is not None:
        figs = [r for r in figs if float(r["wb"]) >= white_bg_min]

    if query:
        from retrieve_exemplars import retrieve  # lazy import keeps --list super fast

        k_fetch = max(50, (limit or 30) * 3)
        hits = retrieve(
            query=query,
            discipline=discipline,
            chart_tag=archetype,
            canonical_only=canonical_only,
            top_k=k_fetch,
        )
        by_id = {r["id"]: r for r in figs}
        ordered = [by_id[h["figure_id"]] for h in hits if h["figure_id"] in by_id]
        figs = ordered
    else:
        figs = sorted(figs, key=lambda r: (not r["canon"], -r["conf"], r["d"], r["ct"], r["id"]))

    if limit is not None and limit > 0:
        figs = figs[:limit]
    return figs


def _download_shard(repo_slug: str, release_tag: str, shard_name: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / shard_name
    if target.exists() and target.stat().st_size > 1024 * 100:
        return target
    url = f"https://github.com/{repo_slug}/releases/download/{release_tag}/{shard_name}"
    print(f"[DL] Fetching {shard_name} from {release_tag}...", flush=True)
    tmp_p = target.with_suffix(".part")
    with requests.get(url, stream=True, timeout=240) as r:
        r.raise_for_status()
        with open(tmp_p, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp_p.replace(target)
    return target


def fetch_images(
    selected: List[Dict[str, Any]],
    out_dir: Path,
    cat: Dict[str, Any],
    cache_dir: Optional[Path] = None,
    keep_cache: bool = False,
) -> Dict[str, Any]:
    if not selected:
        print("[FETCH] 0 matching figures for the given filters.")
        return {"count": 0, "files": []}

    out_dir.mkdir(parents=True, exist_ok=True)
    auto_tmp = False
    if cache_dir is None:
        base_tmp = os.environ.get("TOPJOURNAL_CACHE_DIR")
        if base_tmp:
            cache_dir = Path(base_tmp) / "shards"
        else:
            cache_dir = Path(tempfile.mkdtemp(prefix="topjournal_fetch_"))
            auto_tmp = True

    by_shard: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in selected:
        by_shard[r["sh"]].append(r)

    extracted_manifest: List[Dict[str, Any]] = []
    try:
        for shard_name, items in sorted(by_shard.items()):
            shard_p = _download_shard(cat["repo_slug"], cat["release_tag"], shard_name, cache_dir)
            want_map = {r["mp"]: r for r in items}
            with tarfile.open(shard_p, "r:gz") as tar:
                members = {m.name: m for m in tar.getmembers() if m.isfile()}
                for mp, rec in want_map.items():
                    m = members.get(mp)
                    if m is None:
                        continue
                    dest = out_dir / rec["d"] / rec["ct"] / f"{rec['id']}.webp"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tar.extractfile(m)
                    if src_f is None:
                        continue
                    dest.write_bytes(src_f.read())
                    extracted_manifest.append({**rec, "local_path": str(dest)})
    finally:
        if auto_tmp and not keep_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)

    manifest = {
        "release_tag": cat["release_tag"],
        "count": len(extracted_manifest),
        "by_discipline": dict(Counter(r["d"] for r in extracted_manifest)),
        "by_archetype": dict(Counter(r["ct"] for r in extracted_manifest)),
        "figures": extracted_manifest,
    }
    manifest_p = out_dir / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FETCH] Extracted {len(extracted_manifest)}/{len(selected)} figures -> {out_dir}")
    print(f"[FETCH] Manifest written -> {manifest_p}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Browse and pull categorized real CC-BY/CC0 top-journal figures from v0.3-corpus."
    )
    ap.add_argument("--list", action="store_true", help="Print the full 8-discipline x 16-archetype matrix and exit.")
    ap.add_argument("--discipline", type=str, default=None, help="Filter by discipline (e.g., ai_cs, life_medicine).")
    ap.add_argument("--archetype", type=str, default=None, help="Filter by SigLIP visual archetype (e.g., heatmap_clustermap).")
    ap.add_argument("--journal", type=str, default=None, help="Case-insensitive substring match on journal name.")
    ap.add_argument("--canonical-only", action="store_true", help="Select only the 110 canonical centroid exemplars.")
    ap.add_argument("--white-bg-min", type=float, default=None, help="Minimum white background ratio (e.g., 0.65).")
    ap.add_argument("--query", type=str, default=None, help="Rank matching figures by English/Chinese TF-IDF query.")
    ap.add_argument("--limit", type=int, default=None, help="Max number of figures to pull.")
    ap.add_argument("--dry-run", action="store_true", help="Print matched records & shards without downloading.")
    ap.add_argument("--out", type=str, default="corpus_library/downloaded", help="Output directory for pulled WebP files.")
    ap.add_argument("--cache-dir", type=str, default=None, help="Optional shard cache dir (defaults to temp or TOPJOURNAL_CACHE_DIR).")
    ap.add_argument("--keep-cache", action="store_true", help="Keep downloaded shard tar.gz files in temp cache.")
    args = ap.parse_args()

    cat = load_catalog()
    if args.list:
        print_matrix(cat)
        return

    selected = filter_figures(
        cat,
        discipline=args.discipline,
        archetype=args.archetype,
        journal=args.journal,
        canonical_only=args.canonical_only,
        white_bg_min=args.white_bg_min,
        query=args.query,
        limit=args.limit,
    )
    shards_needed = sorted({r["sh"] for r in selected})
    print(f"[SELECT] Matched {len(selected)} figures across {len(shards_needed)} shard(s): {shards_needed}")
    if args.dry_run:
        for r in selected[:15]:
            star = "★" if r["canon"] else " "
            print(f"  {star} {r['d']}/{r['ct']}/{r['id']}.webp | {r['j']} ({r['y']}) | AR={r['ar']} | WB={r['wb']:.2f}")
        if len(selected) > 15:
            print(f"  ... (+{len(selected) - 15} more)")
        return

    cache_p = Path(args.cache_dir) if args.cache_dir else None
    fetch_images(selected, Path(args.out), cat, cache_dir=cache_p, keep_cache=args.keep_cache)


if __name__ == "__main__":
    main()
