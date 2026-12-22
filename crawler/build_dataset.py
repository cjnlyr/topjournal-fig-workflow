"""Master multi-discipline CC-BY top-journal figure dataset builder & GitHub Releases packager."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont

from .arxiv_ccby_harvester import iter_arxiv_ccby_candidates
from .copernicus_harvester import iter_copernicus_candidates
from .epmc_harvester import iter_epmc_candidates
from .image_qc import hamming_distance_hex, infer_caption_tags, validate_and_encode_image
from .license_guard import caption_has_third_party_restriction, normalize_open_license
from .nature_openalex_harvester import iter_nature_openalex_candidates

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "registry" / "journal_matrix.json"
CACHE_DIR = Path(os.environ.get("TOPJOURNAL_CACHE_DIR", str(ROOT / ".raw_cache")))
SHARDS_DIR = CACHE_DIR / "shards"
IMG_DIR = CACHE_DIR / "images"
REGISTRY_DIR = ROOT / "registry"
SAMPLES_DIR = ROOT / "docs" / "samples"

REPO_SLUG = "cjnlyr/topjournal-fig-workflow"
USER_AGENT = f"TopJournalFigWorkflow/0.1 (CC-BY corpus builder; https://github.com/{REPO_SLUG})"


class DedupIndex:
    """Thread-safe perceptual dHash + canonical URL deduplicator."""

    def __init__(self, hamming_threshold: int = 4):
        self._lock = threading.Lock()
        self._urls: Set[str] = set()
        self._ids: Set[str] = set()
        self._hashes: List[str] = []
        self._exact_hashes: Set[str] = set()
        self.hamming_threshold = hamming_threshold

    def reserve_if_unique(self, fig_id: str, url: str, dhash: str) -> bool:
        with self._lock:
            if fig_id in self._ids or url in self._urls or dhash in self._exact_hashes:
                return False
            for existing in self._hashes:
                if hamming_distance_hex(dhash, existing) <= self.hamming_threshold:
                    return False
            self._ids.add(fig_id)
            self._urls.add(url)
            self._exact_hashes.add(dhash)
            self._hashes.append(dhash)
            return True

    def preload(self, records: List[Dict[str, Any]]) -> None:
        with self._lock:
            for r in records:
                self._ids.add(r["figure_id"])
                self._urls.add(r["image_source_url"])
                dh = r["dhash_64"]
                if dh not in self._exact_hashes:
                    self._exact_hashes.add(dh)
                    self._hashes.append(dh)


def _slugify(s: str, max_len: int = 40) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return clean[:max_len] or "item"


def _make_figure_id(cand: Dict[str, Any]) -> str:
    j_slug = _slugify(cand["journal"], 20)
    id_part = _slugify(cand.get("doi") or cand.get("arxiv_id") or cand.get("pmcid") or "id", 36)
    lbl_part = _slugify(cand.get("fig_label", "fig"), 14)
    digest = hashlib.sha1(f"{cand['doi']}|{cand['fig_label']}|{cand['candidate_urls'][0]}".encode()).hexdigest()[:6]
    return f"{j_slug}_{id_part}_{lbl_part}_{digest}"


def _download_first_valid(
    s: requests.Session,
    urls: List[str],
    timeout: int = 25,
) -> Optional[Tuple[str, bytes, Dict[str, Any]]]:
    for url in urls:
        for attempt in range(2):
            try:
                r = s.get(url, timeout=timeout, allow_redirects=True)
                if r.status_code == 200 and len(r.content) >= 5_000:
                    ct = (r.headers.get("Content-Type") or "").lower()
                    if "html" in ct or "xml" in ct or "svg" in ct:
                        break
                    res = validate_and_encode_image(r.content)
                    if res is not None:
                        webp_bytes, meta = res
                        return url, webp_bytes, meta
                elif r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
    return None


def _iter_source_candidates(src: Dict[str, Any], discipline: str, max_articles: int, max_figs: int, session: requests.Session):
    h = src["harvester"]
    if h in ("epmc_springer", "epmc_plos"):
        return iter_epmc_candidates(
            journal=src["journal"],
            discipline=discipline,
            publisher=src["publisher"],
            mode=h,
            plos_slug=src.get("plos_slug", "plosbiology"),
            max_articles=max_articles,
            max_figs_per_article=max_figs,
            session=session,
        )
    if h == "openalex_nature":
        return iter_nature_openalex_candidates(
            journal=src["journal"],
            issn=src["issn"],
            discipline=discipline,
            publisher=src["publisher"],
            max_articles=max_articles,
            max_figs_per_article=max_figs,
            session=session,
        )
    if h == "openalex_copernicus":
        return iter_copernicus_candidates(
            journal=src["journal"],
            issn=src["issn"],
            discipline=discipline,
            publisher=src["publisher"],
            max_articles=max_articles,
            max_figs_per_article=max_figs,
            session=session,
        )
    if h == "openalex_arxiv_html":
        return iter_arxiv_ccby_candidates(
            journal=src["journal"],
            arxiv_query=src["arxiv_query"],
            arxiv_categories=src.get("arxiv_categories", []),
            discipline=discipline,
            publisher=src["publisher"],
            max_articles=max_articles,
            max_figs_per_article=max_figs,
            session=session,
        )
    raise ValueError(f"Unknown harvester: {h}")


def harvest_discipline(
    discipline: str,
    spec: Dict[str, Any],
    scale: float,
    max_figs_per_article: int,
    release_tag: str,
    dedup: DedupIndex,
    existing_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Harvest all target journals for one discipline with spillover fallback."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    disc_dir = IMG_DIR / discipline
    disc_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{discipline}.tar.gz"
    release_dl = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{shard_name}"

    records = [r for r in existing_records if r["discipline"] == discipline]
    per_journal_have = Counter(r["journal"] for r in records)
    disc_target = max(1, int(round(spec["target"] * scale)))

    if len(records) >= disc_target:
        print(f"[{discipline}] Already satisfied ({len(records)}/{disc_target}), skipping.")
        return records

    sources = spec["sources"]

    # Pass 1: per-source quota; Pass 2 (if shortfall): spillover on highest-yield sources
    for pass_idx in (1, 2):
        if len(records) >= disc_target:
            break
        for src in sources:
            if len(records) >= disc_target:
                break
            src_quota = max(1, int(round(src["quota"] * scale)))
            if pass_idx == 1:
                need = src_quota - per_journal_have[src["journal"]]
            else:
                need = disc_target - len(records)
            if need <= 0:
                continue

            # Request generous article count to cover filtering/QC
            max_articles = max(12, int(need * 1.4) + 15) if pass_idx == 1 else max(30, int(need * 2.0) + 25)
            got_this_round = 0
            print(f"[{discipline}] Pass {pass_idx} | {src['journal']} | target +{need} (have {len(records)}/{disc_target})")

            try:
                cand_iter = _iter_source_candidates(src, discipline, max_articles, max_figs_per_article, session)
                for cand in cand_iter:
                    if got_this_round >= need or len(records) >= disc_target:
                        break
                    # Final license re-verification + third-party caption restriction guard
                    lic = normalize_open_license(cand["license_spdx"])
                    if lic is None or caption_has_third_party_restriction(cand.get("caption")):
                        continue
                    dl = _download_first_valid(session, cand["candidate_urls"])
                    if dl is None:
                        continue
                    final_url, webp_bytes, img_meta = dl
                    fig_id = _make_figure_id(cand)
                    if not dedup.reserve_if_unique(fig_id, final_url, img_meta["dhash_64"]):
                        continue

                    member_path = f"{discipline}/{fig_id}.webp"
                    out_file = disc_dir / f"{fig_id}.webp"
                    out_file.write_bytes(webp_bytes)

                    tags, panels = infer_caption_tags(cand["caption"])
                    record = {
                        "figure_id": fig_id,
                        "source_api": cand["source_api"],
                        "doi": cand["doi"],
                        "pmcid": cand["pmcid"],
                        "arxiv_id": cand["arxiv_id"],
                        "article_url": cand["article_url"],
                        "image_source_url": final_url,
                        "journal": cand["journal"],
                        "publisher": cand["publisher"],
                        "year": int(cand["year"]),
                        "discipline": discipline,
                        "article_title": cand["article_title"],
                        "license_spdx": lic[0],
                        "license_url": lic[1],
                        "license_verified_from": cand["license_verified_from"],
                        "fig_label": cand["fig_label"],
                        "caption": cand["caption"],
                        "chart_tags_heuristic": tags,
                        "panel_labels_detected": panels,
                        **img_meta,
                        "release_tag": release_tag,
                        "shard_name": shard_name,
                        "member_path": member_path,
                        "release_download_url": release_dl,
                    }
                    records.append(record)
                    per_journal_have[src["journal"]] += 1
                    got_this_round += 1

                    # Incremental progress checkpoint
                    with (CACHE_DIR / f"progress_{discipline}.jsonl").open("a", encoding="utf-8") as pf:
                        pf.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if len(records) % 25 == 0:
                        print(f"   [{discipline}] progress: {len(records)}/{disc_target}")
            except Exception as exc:
                print(f"   [{discipline}] WARN {src['journal']}: {exc}")

    print(f"[{discipline}] DONE: {len(records)}/{disc_target} verified CC-BY figures.")
    return records


def package_shards(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Bundle harvested WebP images per discipline into clean tar.gz shards for GitHub Releases."""
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    by_disc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_disc[r["discipline"]].append(r)

    shard_info: Dict[str, Dict[str, Any]] = {}
    for disc, items in sorted(by_disc.items()):
        shard_path = SHARDS_DIR / f"shard_{disc}.tar.gz"
        added = 0
        with tarfile.open(shard_path, "w:gz") as tar:
            for r in items:
                img_path = IMG_DIR / r["member_path"]
                if img_path.exists():
                    tar.add(img_path, arcname=r["member_path"])
                    added += 1
        size_mb = round(shard_path.stat().st_size / (1024 * 1024), 2)
        shard_info[f"shard_{disc}.tar.gz"] = {
            "discipline": disc,
            "file_count": added,
            "size_mb": size_mb,
            "local_path": str(shard_path),
        }
        print(f"[PACK] {shard_path.name}: {added} figures, {size_mb} MB")
    return shard_info


def render_contact_sheet(records: List[Dict[str, Any]], out_path: Path, per_disc: int = 3) -> None:
    """Create a clean 8-discipline visual QC contact sheet (small JPEG/PNG committed to docs/samples/)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_disc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_disc[r["discipline"]].append(r)

    discs = sorted(by_disc.keys())
    if not discs:
        return

    cell_w, cell_h = 340, 230
    pad = 14
    header_h = 46
    cols = per_disc
    rows = len(discs)
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + 26 + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("arial.ttf", 18)
        font_lbl = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_lbl = ImageFont.load_default()

    draw.text(
        (pad, 12),
        f"Top-Journal CC-BY Figure Corpus Sample ({len(records)} verified figures across {len(discs)} disciplines)",
        fill=(35, 43, 51),
        font=font_title,
    )

    for r_idx, disc in enumerate(discs):
        items = by_disc[disc]
        # Pick evenly spaced samples
        step = max(1, len(items) // max(1, per_disc))
        chosen = items[::step][:per_disc]
        y0 = header_h + pad + r_idx * (cell_h + 26 + pad)
        for c_idx, rec in enumerate(chosen):
            x0 = pad + c_idx * (cell_w + pad)
            img_p = IMG_DIR / rec["member_path"]
            if not img_p.exists():
                continue
            try:
                with Image.open(img_p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cell_w - 6, cell_h - 6), Image.Resampling.LANCZOS)
                    ox = x0 + (cell_w - im.width) // 2
                    oy = y0 + (cell_h - im.height) // 2
                    draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline=(35, 43, 51), width=1)
                    canvas.paste(im, (ox, oy))
            except Exception:
                pass
            cap_short = f"[{disc}] {rec['journal'][:28]} ({rec['year']})"
            draw.text((x0 + 2, y0 + cell_h + 4), cap_short[:50], fill=(35, 43, 51), font=font_lbl)

    canvas.save(out_path, format="JPEG", quality=88, optimize=True)
    print(f"[QC] Contact sheet saved: {out_path} ({round(out_path.stat().st_size / 1024, 1)} KB)")


def write_registry(records: List[Dict[str, Any]], shard_info: Dict[str, Dict[str, Any]], release_tag: str) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = REGISTRY_DIR / "figures_metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(records)
    parquet_path = REGISTRY_DIR / "figures_metadata.parquet"
    df.to_parquet(parquet_path, index=False)

    stats = {
        "release_tag": release_tag,
        "total_figures": len(records),
        "unique_articles": len({r["doi"] for r in records}),
        "by_discipline": dict(Counter(r["discipline"] for r in records)),
        "by_journal": dict(Counter(r["journal"] for r in records).most_common()),
        "by_license": dict(Counter(r["license_spdx"] for r in records)),
        "by_year": dict(sorted(Counter(r["year"] for r in records).items())),
        "by_source_api": dict(Counter(r["source_api"] for r in records)),
        "top_chart_tags_heuristic": dict(Counter(t for r in records for t in r.get("chart_tags_heuristic", [])).most_common(15)),
        "shards": {k: {kk: vv for kk, vv in v.items() if kk != "local_path"} for k, v in shard_info.items()},
        "total_shards_mb": round(sum(v["size_mb"] for v in shard_info.values()), 2),
    }
    stats_path = REGISTRY_DIR / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REG] Wrote {len(records)} records -> {jsonl_path.name}, {parquet_path.name}, {stats_path.name}")


def upload_release_shards(release_tag: str, shard_info: Dict[str, Dict[str, Any]], gh_config_dir: Optional[str]) -> None:
    env = os.environ.copy()
    if gh_config_dir:
        env["GH_CONFIG_DIR"] = gh_config_dir

    # Create release if it doesn't exist yet
    check = subprocess.run(
        ["gh", "release", "view", release_tag, "--repo", REPO_SLUG],
        env=env,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        notes = (
            f"Automated CC-BY / CC0 top-journal scientific figure shards ({release_tag}).\n\n"
            f"All figures are strictly verified CC-BY (4.0/3.0/2.0) or CC0-1.0 with full DOI, journal, "
            f"and caption provenance in `registry/figures_metadata.parquet`."
        )
        subprocess.run(
            ["gh", "release", "create", release_tag, "--repo", REPO_SLUG, "--title", f"Top-Journal CC-BY Figure Corpus ({release_tag})", "--notes", notes],
            env=env,
            check=True,
        )

    files = [v["local_path"] for v in shard_info.values() if Path(v["local_path"]).exists()]
    for fp in files:
        print(f"[GH] Uploading {Path(fp).name} -> {REPO_SLUG}@{release_tag}...")
        subprocess.run(
            ["gh", "release", "upload", release_tag, fp, "--repo", REPO_SLUG, "--clobber"],
            env=env,
            check=True,
        )
    print(f"[GH] All {len(files)} shards uploaded cleanly to Release {release_tag}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest CC-BY top-journal figures across 8 disciplines.")
    ap.add_argument("--scale", type=float, default=1.0, help="Scale factor on matrix targets (e.g. 0.05 for smoke test, 1.0 for 1500 figs)")
    ap.add_argument("--release-tag", type=str, default="v0.1-corpus")
    ap.add_argument("--workers", type=int, default=8, help="Parallel discipline workers")
    ap.add_argument("--resume", action="store_true", help="Resume from .raw_cache/progress_*.jsonl")
    ap.add_argument("--upload-release", action="store_true", help="Upload packaged shards to GitHub Releases")
    ap.add_argument("--gh-config-dir", type=str, default=os.environ.get("GH_CONFIG_DIR", ""))
    ap.add_argument("--cleanup-cache", action="store_true", help="Delete .raw_cache/ after upload to keep local disk clean")
    args = ap.parse_args()

    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    existing: List[Dict[str, Any]] = []
    if args.resume:
        for p in CACHE_DIR.glob("progress_*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if (IMG_DIR / rec["member_path"]).exists():
                        existing.append(rec)
        print(f"[RESUME] Loaded {len(existing)} already-downloaded verified figures.")
    else:
        for p in CACHE_DIR.glob("progress_*.jsonl"):
            p.unlink(missing_ok=True)

    dedup = DedupIndex(hamming_threshold=4)
    dedup.preload(existing)

    t0 = time.time()
    all_records: List[Dict[str, Any]] = []
    discs = matrix["disciplines"]
    max_figs = int(matrix.get("max_figs_per_article", 3))

    with ThreadPoolExecutor(max_workers=min(args.workers, len(discs))) as ex:
        futs = {
            ex.submit(
                harvest_discipline,
                disc,
                spec,
                args.scale,
                max_figs,
                args.release_tag,
                dedup,
                existing,
            ): disc
            for disc, spec in discs.items()
        }
        for fut in as_completed(futs):
            disc = futs[fut]
            try:
                recs = fut.result()
                all_records.extend(recs)
            except Exception as e:
                print(f"[{disc}] FATAL: {e}")

    # Deterministic sort by discipline, journal, year desc, figure_id
    all_records.sort(key=lambda r: (r["discipline"], r["journal"], -int(r["year"]), r["figure_id"]))

    shard_info = package_shards(all_records)
    write_registry(all_records, shard_info, args.release_tag)
    render_contact_sheet(all_records, SAMPLES_DIR / "corpus_contact_sheet.jpg", per_disc=3)

    if args.upload_release:
        upload_release_shards(args.release_tag, shard_info, args.gh_config_dir or None)

    if args.cleanup_cache:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        print("[CLEANUP] Removed local .raw_cache/ — zero figure binaries left on disk.")

    elapsed = round(time.time() - t0, 1)
    print(f"[COMPLETE] {len(all_records)} CC-BY figures built in {elapsed}s.")


if __name__ == "__main__":
    main()
