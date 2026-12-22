"""Targeted rare & novel chart-style CC-BY expansion via free Europe PMC full-text JATS XML API.

Avoids OpenAlex paid `search=` 429 limits completely by querying Europe PMC's free full-text
index across verified CC-BY Springer Nature / Nature Portfolio / PLOS journals for specific
under-represented & diverse chart styles:
  Sankey / alluvial, Circos / radar / polar, ternary / contour / Pareto, violin / raincloud /
  boxplot, forest plot / Kaplan-Meier / ROC, heatmap / clustermap, workflow / architecture,
  and ablation / benchmark comparisons.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import requests

from .build_dataset import (
    CACHE_DIR,
    IMG_DIR,
    REGISTRY_DIR,
    REPO_SLUG,
    SAMPLES_DIR,
    USER_AGENT,
    DedupIndex,
    _download_first_valid,
    _make_figure_id,
    package_shards,
    render_contact_sheet,
    upload_release_shards,
    write_registry,
)
from .epmc_harvester import _clean_text, _extract_xml_license
from .image_qc import infer_caption_tags
from .license_guard import caption_has_third_party_restriction, normalize_open_license

TARGET_DIVERSE_TAGS = {
    "architecture_workflow",
    "distribution_violin_box",
    "heatmap_matrix",
    "survival_forest_clinical",
    "bar_grouped_stacked",
    "network_graph_sankey",
    "radar_polar_circos",
    "ternary_contour_phase",
    "scatter_regression",
}

# Verified CC-BY journals in Europe PMC + style-specific full-text queries per discipline
EPMC_STYLE_PLANS: Dict[str, List[Dict[str, Any]]] = {
    "multidisciplinary": [
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "Sankey OR alluvial OR radar OR circos", "quota": 45},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "violin OR raincloud OR heatmap OR workflow", "quota": 45},
        {"journal": "Nature", "mode": "epmc_springer", "kw": "heatmap OR violin OR workflow OR forest", "quota": 35},
    ],
    "life_medicine": [
        {"journal": "Nature Methods", "mode": "epmc_springer", "kw": "workflow OR pipeline OR violin OR benchmark", "quota": 45},
        {"journal": "Nature Medicine", "mode": "epmc_springer", "kw": "Kaplan-Meier OR forest OR ROC OR heatmap", "quota": 45},
        {"journal": "PLOS Biology", "mode": "epmc_plos", "plos_slug": "plosbiology", "kw": "violin OR heatmap OR network OR workflow", "quota": 35},
    ],
    "ai_cs": [
        {"journal": "Nature Machine Intelligence", "mode": "epmc_springer", "kw": "ablation OR workflow OR heatmap OR Pareto OR benchmark", "quota": 35},
        {"journal": "npj Digital Medicine", "mode": "epmc_springer", "kw": "ROC OR calibration OR forest OR heatmap OR workflow", "quota": 50},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(ablation OR transformer OR neural) AND (heatmap OR workflow OR radar)", "quota": 40},
    ],
    "physics_astronomy": [
        {"journal": "Communications Physics", "mode": "epmc_springer", "kw": "schematic OR workflow OR phase OR contour OR heatmap", "quota": 45},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(quantum OR photonics OR topological) AND (phase diagram OR contour OR schematic)", "quota": 50},
        {"journal": "Scientific Reports", "mode": "epmc_springer", "kw": "(quantum OR optics OR astrophysics) AND (ternary OR radar OR polar)", "quota": 30},
    ],
    "chemistry_materials": [
        {"journal": "Communications Chemistry", "mode": "epmc_springer", "kw": "ternary OR heatmap OR workflow OR scatter OR benchmark", "quota": 55},
        {"journal": "Communications Materials", "mode": "epmc_springer", "kw": "ashby OR ternary OR phase OR heatmap OR workflow", "quota": 35},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(catalyst OR alloy OR battery) AND (ternary OR Pareto OR heatmap)", "quota": 35},
    ],
    "earth_climate": [
        {"journal": "Communications Earth & Environment", "mode": "epmc_springer", "kw": "Sankey OR ternary OR violin OR heatmap OR regression", "quota": 60},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(climate OR hydrology OR carbon) AND (Sankey OR radar OR ternary OR violin)", "quota": 65},
    ],
    "engineering_agriculture": [
        {"journal": "Communications Engineering", "mode": "epmc_springer", "kw": "Pareto OR radar OR workflow OR heatmap OR benchmark", "quota": 55},
        {"journal": "Nature Food", "mode": "epmc_springer", "kw": "Sankey OR violin OR heatmap OR radar OR regression", "quota": 35},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(agriculture OR crop OR energy OR grid) AND (Sankey OR Pareto OR waterfall)", "quota": 35},
    ],
    "econ_social": [
        {"journal": "Nature Human Behaviour", "mode": "epmc_springer", "kw": "forest OR violin OR network OR heatmap OR regression", "quota": 45},
        {"journal": "PLOS ONE", "mode": "epmc_plos", "plos_slug": "plosone", "kw": "(econometrics OR policy OR inequality) AND (Sankey OR forest plot OR violin OR radar)", "quota": 45},
        {"journal": "Nature Communications", "mode": "epmc_springer", "kw": "(economic OR social OR policy) AND (Sankey OR forest OR network OR radar)", "quota": 35},
    ],
}


def iter_epmc_style_candidates(
    journal: str,
    kw_query: str,
    discipline: str,
    existing_dois: set,
    mode: str = "epmc_springer",
    plos_slug: str = "plosbiology",
    max_articles: int = 120,
    s: Optional[requests.Session] = None,
) -> Iterator[Dict[str, Any]]:
    sess = s or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)

    query = f'JOURNAL:"{journal}" AND ({kw_query}) AND OPEN_ACCESS:y AND LICENSE:"cc by" AND PUB_YEAR:[2023 TO 2026]'
    cursor = "*"
    fetched = 0

    while fetched < max_articles:
        try:
            r = sess.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={
                    "query": query,
                    "format": "json",
                    "pageSize": 50,
                    "cursorMark": cursor,
                    "resultType": "core",
                    "sort": "P_PDATE_D desc",
                },
                timeout=20,
            )
            r.raise_for_status()
            payload = r.json()
        except Exception:
            break
        results = payload.get("resultList", {}).get("result", [])
        if not results:
            break

        for item in results:
            if fetched >= max_articles:
                break
            pmcid = item.get("pmcid")
            doi = (item.get("doi") or "").strip()
            if not pmcid or not doi or doi in existing_dois:
                continue
            existing_dois.add(doi)
            fetched += 1
            try:
                xr = sess.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", timeout=20)
                if xr.status_code != 200 or not xr.text.strip():
                    continue
                root = ET.fromstring(xr.text)
            except Exception:
                continue

            lic = _extract_xml_license(root)
            if lic is None:
                continue
            spdx, lic_url = lic
            title = (item.get("title") or "").strip().rstrip(".")
            year = int(item.get("pubYear") or 2025)
            pub = "PLOS" if mode == "epmc_plos" else "Springer Nature"

            figs_got = 0
            for fig in root.iter("fig"):
                if figs_got >= 3:
                    break
                label = _clean_text(fig.find("label")) or fig.attrib.get("id", "") or f"Fig{figs_got+1}"
                if re.search(r"(extended\s+data|supplementary|supp\.)", label, re.I):
                    continue
                caption = _clean_text(fig.find("caption"))
                if len(caption) < 25:
                    continue
                tags, _ = infer_caption_tags(caption)
                # Keep only figures whose caption actually exhibits our diverse target styles
                if not (set(tags) & TARGET_DIVERSE_TAGS):
                    continue
                graphic = fig.find(".//graphic")
                if graphic is None:
                    continue
                href = (graphic.attrib.get("{http://www.w3.org/1999/xlink}href") or "").strip()
                if not href:
                    continue
                if mode == "epmc_springer":
                    stem = re.sub(r"\.(webp|png|jpg|jpeg|tif|tiff)$", "", href, flags=re.I)
                    doi_enc = urllib.parse.quote(doi, safe="")
                    cand_urls = [
                        f"https://media.springernature.com/lw1200/springer-static/image/art%3A{doi_enc}/MediaObjects/{stem}.png",
                        f"https://media.springernature.com/lw1200/springer-static/image/art%3A{doi_enc}/MediaObjects/{stem}.jpg",
                    ]
                else:
                    m = re.search(r"(g\d+)", href)
                    if not m:
                        continue
                    cand_urls = [f"https://journals.plos.org/{plos_slug}/article/figure/image?size=large&id={doi}.{m.group(1)}"]

                figs_got += 1
                yield {
                    "source_api": mode,
                    "doi": doi,
                    "pmcid": pmcid,
                    "arxiv_id": None,
                    "article_url": f"https://doi.org/{doi}",
                    "candidate_urls": cand_urls,
                    "journal": journal,
                    "publisher": pub,
                    "year": year,
                    "discipline": discipline,
                    "article_title": title,
                    "license_spdx": spdx,
                    "license_url": lic_url,
                    "license_verified_from": f"europepmc_jats_xml:{pmcid}",
                    "fig_label": label,
                    "caption": caption,
                }
        nxt = payload.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.12)


def ensure_base_hydrated(base_release: str, base_records: List[Dict[str, Any]], stats: Dict[str, Any]) -> None:
    """Hydrate base v0.1 images only if missing locally in .raw_cache/images/."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    missing = [r["shard_name"] for r in base_records if not (IMG_DIR / r["member_path"]).exists()]
    shards_needed = sorted(set(missing))
    if not shards_needed:
        print(f"[HYDRATE] All {len(base_records)} base images already present in .raw_cache/images/ — skipping download.")
        return
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    for sh in shards_needed:
        url = f"https://github.com/{REPO_SLUG}/releases/download/{base_release}/{sh}"
        tar_p = CACHE_DIR / f"base_{sh}"
        print(f"[HYDRATE] Pulling {sh} from {base_release}...")
        with s.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with tar_p.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        with tarfile.open(tar_p, "r:gz") as tar:
            tar.extractall(IMG_DIR)
        tar_p.unlink(missing_ok=True)


def expand_discipline(
    discipline: str,
    sources: List[Dict[str, Any]],
    target_new: int,
    release_tag: str,
    dedup: DedupIndex,
    existing_dois: set,
) -> List[Dict[str, Any]]:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    disc_dir = IMG_DIR / discipline
    disc_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{discipline}.tar.gz"
    release_dl = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{shard_name}"

    added: List[Dict[str, Any]] = []
    local_dois = set(existing_dois)
    for pass_idx in (1, 2):
        if len(added) >= target_new:
            break
        for src in sources:
            if len(added) >= target_new:
                break
            need = src["quota"] if pass_idx == 1 else (target_new - len(added))
            max_art = max(60, int(need * 2.2) + 30)
            got = 0
            print(f"[v0.2:{discipline}] Pass {pass_idx} | {src['journal']} ({src['kw'][:28]}) | target +{need} (have +{len(added)}/{target_new})", flush=True)
            for cand in iter_epmc_style_candidates(
                src["journal"], src["kw"], discipline,
                existing_dois=local_dois,
                mode=src.get("mode", "epmc_springer"),
                plos_slug=src.get("plos_slug", "plosbiology"),
                max_articles=max_art, s=s,
            ):
                if got >= need or len(added) >= target_new:
                    break
                lic = normalize_open_license(cand["license_spdx"])
                if lic is None or caption_has_third_party_restriction(cand.get("caption")):
                    continue
                dl = _download_first_valid(s, cand["candidate_urls"])
                if dl is None:
                    continue
                final_url, webp_bytes, img_meta = dl
                fig_id = _make_figure_id(cand)
                if not dedup.reserve_if_unique(fig_id, final_url, img_meta["dhash_64"]):
                    continue
                member_path = f"{discipline}/{fig_id}.webp"
                (disc_dir / f"{fig_id}.webp").write_bytes(webp_bytes)
                tags, panels = infer_caption_tags(cand["caption"])
                rec = {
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
                added.append(rec)
                got += 1
                if len(added) % 25 == 0:
                    print(f"   [v0.2:{discipline}] targeted progress: +{len(added)}/{target_new}", flush=True)
    print(f"[v0.2:{discipline}] DONE: +{len(added)}/{target_new} diverse-style CC-BY figures.", flush=True)
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted rare & novel chart-style CC-BY expansion via free Europe PMC API.")
    ap.add_argument("--per-disc", type=int, default=125)
    ap.add_argument("--base-release", type=str, default="v0.1-corpus")
    ap.add_argument("--new-release", type=str, default="v0.2-corpus")
    ap.add_argument("--upload-release", action="store_true")
    ap.add_argument("--gh-config-dir", type=str, default=os.environ.get("GH_CONFIG_DIR", ""))
    ap.add_argument("--cleanup-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    base_records = [
        json.loads(line)
        for line in (REGISTRY_DIR / "figures_metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_stats = json.loads((REGISTRY_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    print(f"[BASE] Loaded {len(base_records)} existing records.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ensure_base_hydrated(args.base_release, base_records, base_stats)

    # Re-tag base records with updated taxonomy rules (radar_polar_circos, ternary_contour_phase) and update release pointer
    for r in base_records:
        tags, panels = infer_caption_tags(r.get("caption", ""))
        r["chart_tags_heuristic"] = tags
        r["panel_labels_detected"] = panels
        r["release_tag"] = args.new_release
        r["release_download_url"] = f"https://github.com/{REPO_SLUG}/releases/download/{args.new_release}/{r['shard_name']}"

    dedup = DedupIndex(hamming_threshold=4)
    dedup.preload(base_records)
    existing_dois = {r["doi"] for r in base_records}

    new_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(expand_discipline, disc, srcs, args.per_disc, args.new_release, dedup, existing_dois): disc
            for disc, srcs in EPMC_STYLE_PLANS.items()
        }
        for fut in as_completed(futs):
            disc = futs[fut]
            try:
                new_records.extend(fut.result())
            except Exception as e:
                print(f"[v0.2:{disc}] ERR: {e}")

    all_records = base_records + new_records
    all_records.sort(key=lambda r: (r["discipline"], r["journal"], -int(r["year"]), r["figure_id"]))

    shard_info = package_shards(all_records)
    write_registry(all_records, shard_info, args.new_release)
    render_contact_sheet(all_records, SAMPLES_DIR / "corpus_contact_sheet.jpg", per_disc=3)

    if args.upload_release:
        upload_release_shards(args.new_release, shard_info, args.gh_config_dir or None)

    if args.cleanup_cache:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        print("[CLEANUP] Removed .raw_cache/ — zero raw binaries left locally.")

    print(f"[v0.2 COMPLETE] {len(base_records)} base + {len(new_records)} targeted = {len(all_records)} total CC-BY figures in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
