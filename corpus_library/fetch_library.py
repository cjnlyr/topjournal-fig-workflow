"""On-demand categorized image fetcher for the V5.0 8,000-figure clean reference library.

Downloads surviving figures from GitHub Release `v0.3-corpus` discipline shards (zero Git LFS,
zero bloat inside the repo) and fetches newly added clean `v0.4-clean` figures directly from
their verified open-access `image_source_url` (zero 404s, zero unverified redistribution).
Organizes extracted figures cleanly as:
    <out>/<discipline>/<fine_archetype>/<figure_id>.webp
along with a `manifest.json` carrying full DOI, journal, license, aspect ratio, palette,
fine archetype, and recommended built-in Python template function.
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


def _safe_star(is_canon: bool) -> str:
    if not is_canon:
        return " "
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "\u2605".encode(enc)
        return "\u2605"
    except Exception:
        return "*"


def load_catalog() -> Dict[str, Any]:
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CATALOG_PATH}. Run `python -m corpus_library.build_catalog` first."
        )
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def print_matrix(cat: Dict[str, Any]) -> None:
    discs = cat["disciplines"]
    fines = cat.get("fine_archetypes", cat["archetypes"])
    mx_f = cat.get("matrix_discipline_x_fine", cat["matrix_discipline_x_archetype"])
    print(
        f"=== TOP-JOURNAL TEMPLATE LIBRARY {cat.get('version','V5.0')} "
        f"({cat['total_figures']} figs | {cat['release_tag']} | "
        f"{len(fines)} fine archetypes | {cat.get('n_builtin_templates', 50)} built-in templates | "
        f"{cat.get('n_fine_canonical_centroids', cat['n_canonical_centroids'])} fine centroids) ==="
    )
    print(f"Disciplines ({len(discs)}): {', '.join(discs)}")
    print("\nCounts by Fine-Grained Archetype:")
    totals = {a: sum(mx_f[d].get(a, 0) for d in discs) for a in fines}
    for a, tot in sorted(totals.items(), key=lambda kv: -kv[1]):
        tpl_hint = next((r.get("tpl", "") for r in cat["figures"] if r.get("fa", r["ct"]) == a), "")
        print(f"  - {a:34s}: {tot:4d}  -> {tpl_hint}")
    print("\nCounts by Built-In Python Template:")
    t_cnt = Counter(r.get("tpl", "") for r in cat["figures"] if r.get("tpl"))
    for tn, cnt in t_cnt.most_common():
        print(f"  - {tn:36s}: {cnt:4d}")


def filter_figures(
    cat: Dict[str, Any],
    discipline: Optional[str] = None,
    archetype: Optional[str] = None,
    fine_archetype: Optional[str] = None,
    template: Optional[str] = None,
    journal: Optional[str] = None,
    canonical_only: bool = False,
    fine_canonical_only: bool = False,
    white_bg_min: Optional[float] = None,
    query: Optional[str] = None,
    ids: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    figs = cat["figures"]
    if ids:
        id_set = {x.strip() for x in ids if x.strip()}
        figs = [r for r in figs if r["id"] in id_set]
    if discipline:
        dl = discipline.strip().lower()
        figs = [r for r in figs if r["d"].lower() == dl]
    if archetype:
        al = archetype.strip().lower()
        figs = [r for r in figs if r["ct"].lower() == al or al in r["ct"].lower()]
    if fine_archetype:
        fl = fine_archetype.strip().lower()
        figs = [r for r in figs if r.get("fa", r["ct"]).lower() == fl or fl in r.get("fa", r["ct"]).lower()]
    if template:
        tl = template.strip().lower()
        figs = [r for r in figs if r.get("tpl", "").lower() == tl or tl in r.get("tpl", "").lower()]
    if journal:
        jl = journal.strip().lower()
        figs = [r for r in figs if jl in r["j"].lower()]
    if canonical_only:
        figs = [r for r in figs if r["canon"]]
    if fine_canonical_only:
        figs = [r for r in figs if r.get("fcanon", r["canon"])]
    if white_bg_min is not None:
        figs = [r for r in figs if float(r["wb"]) >= white_bg_min]

    if query:
        from retrieve_exemplars import retrieve

        k_fetch = max(50, (limit or 30) * 3)
        hits = retrieve(
            query=query,
            discipline=discipline,
            chart_tag=archetype,
            canonical_only=canonical_only,
            top_k=k_fetch,
        )
        by_id = {r["id"]: r for r in figs}
        figs = [by_id[h["figure_id"]] for h in hits if h["figure_id"] in by_id]
    else:
        figs = sorted(
            figs,
            key=lambda r: (
                not r.get("fcanon", r["canon"]),
                r.get("fsrc", "") != "seed_caption_siglip",
                -r.get("fconf", r["conf"]),
                r["d"],
                r.get("fa", r["ct"]),
                r["id"],
            ),
        )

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

    by_shard: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    direct_oa: List[Dict[str, Any]] = []
    for r in selected:
        sr = str(r.get("sr", cat["release_tag"]) if "sr" in r else cat["release_tag"]).strip()
        if sr:
            by_shard[(sr, r["sh"])].append(r)
        else:
            direct_oa.append(r)

    extracted_manifest: List[Dict[str, Any]] = []
    try:
        for (sr_tag, shard_name), items in sorted(by_shard.items()):
            shard_p = _download_shard(cat["repo_slug"], sr_tag, shard_name, cache_dir / sr_tag)
            want_map = {r["mp"]: r for r in items}
            with tarfile.open(shard_p, "r:gz") as tar:
                members = {m.name: m for m in tar.getmembers() if m.isfile()}
                for mp, rec in want_map.items():
                    m = members.get(mp)
                    if m is None:
                        continue
                    sub_dir = rec.get("fa", rec["ct"])
                    dest = out_dir / rec["d"] / sub_dir / f"{rec['id']}.webp"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tar.extractfile(m)
                    if src_f is None:
                        continue
                    dest.write_bytes(src_f.read())
                    extracted_manifest.append({**rec, "local_path": str(dest), "fetch_mode": f"release:{sr_tag}"})
        if direct_oa:
            print(f"[OA] Fetching {len(direct_oa)} v0.4-clean figure(s) directly from verified OA source URLs...", flush=True)
            headers = {"User-Agent": "topjournal-fig-workflow/5.0 (open-access research catalog)"}
            failed_oa = 0
            for rec in direct_oa:
                url = str(rec.get("url", "")).strip()
                if not url:
                    failed_oa += 1
                    continue
                try:
                    resp = requests.get(url, headers=headers, timeout=25)
                    resp.raise_for_status()
                    sub_dir = rec.get("fa", rec["ct"])
                    dest = out_dir / rec["d"] / sub_dir / f"{rec['id']}.webp"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    from io import BytesIO
                    from PIL import Image
                    im = Image.open(BytesIO(resp.content)).convert("RGB")
                    im.save(dest, "WEBP", quality=92)
                    extracted_manifest.append({**rec, "local_path": str(dest), "fetch_mode": "oa_direct"})
                except Exception as exc:
                    failed_oa += 1
                    print(f"[OA-SKIP] {rec['id']}: {exc}", flush=True)
            if failed_oa:
                print(f"[OA] Note: {failed_oa}/{len(direct_oa)} direct OA download(s) failed or moved (check DOI link).", flush=True)
    finally:
        if auto_tmp and not keep_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)

    manifest = {
        "release_tag": cat["release_tag"],
        "count": len(extracted_manifest),
        "by_discipline": dict(Counter(r["d"] for r in extracted_manifest)),
        "by_fine_archetype": dict(Counter(r.get("fa", r["ct"]) for r in extracted_manifest)),
        "by_template": dict(Counter(r.get("tpl", "") for r in extracted_manifest)),
        "figures": extracted_manifest,
    }
    manifest_p = out_dir / "manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FETCH] Extracted {len(extracted_manifest)}/{len(selected)} figures -> {out_dir}")
    print(f"[FETCH] Manifest written -> {manifest_p}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Browse and pull categorized real CC-BY/CC0 top-journal figures (V5.0: 32 fine archetypes, 50 built-in templates)."
    )
    ap.add_argument("--list", action="store_true", help="Print full fine-archetype & template count matrix.")
    ap.add_argument("--discipline", type=str, default=None)
    ap.add_argument("--archetype", type=str, default=None, help="Filter by coarse 16-class SigLIP archetype.")
    ap.add_argument("--fine-archetype", type=str, default=None, help="Filter by fine 32-class archetype.")
    ap.add_argument("--template", type=str, default=None, help="Filter by built-in Python template function name.")
    ap.add_argument("--journal", type=str, default=None)
    ap.add_argument("--canonical-only", action="store_true", help="Select only the 110 coarse canonical centroids.")
    ap.add_argument("--fine-canonical-only", action="store_true", help="Select only the 192 fine canonical centroids.")
    ap.add_argument("--white-bg-min", type=float, default=None)
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--ids", type=str, default=None, help="Comma-separated exact figure_ids to pull.")
    ap.add_argument("--ids-file", type=str, default=None, help="Path to a text/JSON file containing figure_ids (one per line or JSON array).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=str, default="corpus_library/downloaded")
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    cat = load_catalog()
    if args.list:
        print_matrix(cat)
        return

    ids_list: Optional[List[str]] = None
    if args.ids or args.ids_file:
        ids_list = []
        if args.ids:
            ids_list.extend(x.strip() for x in args.ids.split(",") if x.strip())
        if args.ids_file:
            raw_ids = Path(args.ids_file).read_text(encoding="utf-8").strip()
            if raw_ids.startswith("["):
                parsed = json.loads(raw_ids)
                ids_list.extend(str(x).strip() for x in parsed if str(x).strip())
            else:
                ids_list.extend(
                    ln.strip() for ln in raw_ids.splitlines() if ln.strip() and not ln.strip().startswith("#")
                )

    selected = filter_figures(
        cat,
        discipline=args.discipline,
        archetype=args.archetype,
        fine_archetype=args.fine_archetype,
        template=args.template,
        journal=args.journal,
        canonical_only=args.canonical_only,
        fine_canonical_only=args.fine_canonical_only,
        white_bg_min=args.white_bg_min,
        query=args.query,
        ids=ids_list,
        limit=args.limit,
    )
    shards_needed = sorted({(r.get("sr", cat["release_tag"]) or "oa_direct") + ":" + (r["sh"] if r.get("sr", cat["release_tag"]) else "image_source_url") for r in selected})
    n_rel = sum(1 for r in selected if r.get("sr", cat["release_tag"]))
    n_oa = len(selected) - n_rel
    print(f"[SELECT] Matched {len(selected)} figures ({n_rel} Release shard + {n_oa} direct OA URL) across {len(shards_needed)} source(s): {shards_needed}")
    if args.dry_run:
        for r in selected[:15]:
            star = _safe_star(bool(r.get("fcanon", r["canon"])))
            print(
                f"  {star} {r['d']}/{r.get('fa', r['ct'])}/{r['id']}.webp | "
                f"tpl={r.get('tpl','')} | {r['j']} ({r['y']}) | AR={r['ar']}"
            )
        if len(selected) > 15:
            print(f"  ... (+{len(selected) - 15} more)")
        return

    cache_p = Path(args.cache_dir) if args.cache_dir else None
    fetch_images(selected, Path(args.out), cat, cache_dir=cache_p, keep_cache=args.keep_cache)


if __name__ == "__main__":
    main()
