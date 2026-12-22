"""Purge flagged third-party/BioRender/stock/consent figures & refill to exact 8,000 pure native CC-BY charts.

Set TOPJOURNAL_CACHE_DIR and TOPJOURNAL_THUMBS_DIR to keep raw binaries off the system drive.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
from PIL import Image

from crawler.build_dataset import (
    IMG_DIR,
    REGISTRY_DIR,
    REPO_SLUG,
    SAMPLES_DIR,
    DedupIndex,
    _download_first_valid,
    _make_figure_id,
    render_contact_sheet,
    write_registry,
)
from crawler.image_qc import infer_caption_tags
from crawler.license_guard import caption_has_third_party_restriction, normalize_open_license
from crawler.targeted_expand import USER_AGENT, _discover_epmc_dois, _scrape_nature_article

# Native quantitative statistical figure queries (avoids workflow/illustration/BioRender/Flaticon entirely!)
NATIVE_STATS_PLANS: Dict[str, List[Dict[str, str]]] = {
    "multidisciplinary": [
        {"journal": "Nature Communications", "kw": "boxplot OR violin OR Kaplan-Meier OR ROC OR scatter OR regression OR heatmap"},
        {"journal": "Nature", "kw": "boxplot OR violin OR regression OR scatter OR heatmap"},
        {"journal": "Scientific Reports", "kw": "boxplot OR violin OR ROC OR Kaplan-Meier OR regression OR heatmap"},
    ],
    "life_medicine": [
        {"journal": "Nature Medicine", "kw": "Kaplan-Meier OR forest OR ROC OR boxplot OR waterfall OR calibration"},
        {"journal": "Communications Biology", "kw": "volcano OR heatmap OR boxplot OR violin OR PCA OR UMAP"},
        {"journal": "Nature Methods", "kw": "benchmark OR violin OR scatter OR heatmap OR boxplot"},
        {"journal": "Scientific Reports", "kw": "Kaplan-Meier OR volcano OR boxplot OR violin OR ROC"},
    ],
    "ai_cs": [
        {"journal": "npj Digital Medicine", "kw": "ROC OR calibration OR confusion OR forest OR SHAP OR Kaplan-Meier"},
        {"journal": "Nature Machine Intelligence", "kw": "confusion OR ablation OR Pareto OR scaling OR boxplot OR heatmap"},
        {"journal": "Scientific Reports", "kw": "confusion OR ROC OR SHAP OR Pareto OR boxplot"},
    ],
    "physics_astronomy": [
        {"journal": "Communications Physics", "kw": "phase OR contour OR spectrum OR scatter OR histogram"},
        {"journal": "Scientific Reports", "kw": "quantum OR optics OR magnetic OR spectrum OR contour"},
    ],
    "chemistry_materials": [
        {"journal": "Communications Chemistry", "kw": "XPS OR XRD OR Raman OR heatmap OR ternary OR scatter"},
        {"journal": "Communications Materials", "kw": "phase OR ternary OR scatter OR boxplot OR spectrum"},
    ],
    "earth_climate": [
        {"journal": "Communications Earth & Environment", "kw": "regression OR boxplot OR scatter OR histogram OR anomaly"},
        {"journal": "Scientific Reports", "kw": "climate OR hydrology OR emissions OR regression OR boxplot"},
    ],
    "engineering_agriculture": [
        {"journal": "Communications Engineering", "kw": "Pareto OR radar OR boxplot OR histogram OR scatter"},
        {"journal": "Nature Food", "kw": "boxplot OR violin OR forest OR scatter OR heatmap"},
        {"journal": "Scientific Reports", "kw": "Pareto OR radar OR boxplot OR regression OR optimization"},
    ],
    "econ_social": [
        {"journal": "Communications Psychology", "kw": "violin OR raincloud OR boxplot OR forest OR correlation OR regression"},
        {"journal": "Nature Human Behaviour", "kw": "forest OR violin OR histogram OR regression OR correlation"},
        {"journal": "Scientific Reports", "kw": "regression OR correlation OR boxplot OR histogram OR policy"},
    ],
}

# Reject schematic/illustration/photo captions during refill so we only bring back crisp native charts
_SKIP_ILLUSTRATION_RE = re.compile(
    r"\b(?:illustration|schematic|workflow|cartoon|silhouette|photograph|photo\s+of|map\s+imagery|satellite\s+imagery|reproduced\s+from|adapted\s+from)\b",
    re.I,
)

THUMBS_ROOT = Path(os.environ.get("TOPJOURNAL_THUMBS_DIR", "thumbs"))


def _refill_disc(
    disc: str,
    need: int,
    release_tag: str,
    dedup: DedupIndex,
    shared_dois: set,
    doi_lock: threading.Lock,
) -> List[Dict[str, Any]]:
    if need <= 0:
        return []
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    disc_dir = IMG_DIR / disc
    disc_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{disc}.tar.gz"
    release_dl = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{shard_name}"
    added: List[Dict[str, Any]] = []

    for src in NATIVE_STATS_PLANS[disc]:
        if len(added) >= need:
            break
        with doi_lock:
            seen_snap = set(shared_dois)
        raw_items = _discover_epmc_dois(s, src["journal"], src["kw"], seen_snap, max_dois=max(60, need * 4))
        art_items = []
        with doi_lock:
            for it in raw_items:
                if it["doi"] not in shared_dois:
                    shared_dois.add(it["doi"])
                    art_items.append(it)
        if not art_items:
            continue

        def _proc(it):
            cands = _scrape_nature_article(it, src["journal"], disc, "epmc_nature_clean", strict_diverse=False)
            ls = requests.Session()
            ls.headers["User-Agent"] = USER_AGENT
            out = []
            for c in cands:
                cap = c.get("caption", "")
                if caption_has_third_party_restriction(cap) or _SKIP_ILLUSTRATION_RE.search(cap):
                    continue
                lic = normalize_open_license(c["license_spdx"])
                if lic is None:
                    continue
                dl = _download_first_valid(ls, c["candidate_urls"])
                if dl is None:
                    continue
                out.append((c, lic, dl))
            return out

        with ThreadPoolExecutor(max_workers=2) as ex:
            for i in range(0, len(art_items), 12):
                if len(added) >= need:
                    break
                futs = [ex.submit(_proc, it) for it in art_items[i : i + 12]]
                for fut in as_completed(futs):
                    try:
                        res = fut.result()
                    except Exception:
                        res = []
                    for cand, lic, dl in res:
                        if len(added) >= need:
                            break
                        final_url, webp_bytes, img_meta = dl
                        fig_id = _make_figure_id(cand)
                        if not dedup.reserve_if_unique(fig_id, final_url, img_meta["dhash_64"]):
                            continue
                        mp = f"{disc}/{fig_id}.webp"
                        img_p = disc_dir / f"{fig_id}.webp"
                        img_p.write_bytes(webp_bytes)
                        # Build matching 300x225 WebP thumbnail
                        if THUMBS_ROOT.parent.exists():
                            tp = THUMBS_ROOT / mp
                            tp.parent.mkdir(parents=True, exist_ok=True)
                            im = Image.open(img_p).convert("RGB")
                            im.thumbnail((300, 225), Image.Resampling.LANCZOS)
                            im.save(tp, "WEBP", quality=56, method=4)
                        tags, panels = infer_caption_tags(cand["caption"])
                        added.append({
                            "figure_id": fig_id, "source_api": cand["source_api"], "doi": cand["doi"],
                            "pmcid": cand["pmcid"], "arxiv_id": None, "article_url": cand["article_url"],
                            "image_source_url": final_url, "journal": cand["journal"], "publisher": cand["publisher"],
                            "year": int(cand["year"]), "discipline": disc, "article_title": cand["article_title"],
                            "license_spdx": lic[0], "license_url": lic[1],
                            "license_verified_from": cand["license_verified_from"],
                            "fig_label": cand["fig_label"], "caption": cand["caption"],
                            "chart_tags_heuristic": tags, "panel_labels_detected": panels,
                            **img_meta, "release_tag": release_tag, "shard_name": shard_name,
                            "member_path": mp, "release_download_url": release_dl,
                        })
    print(f"[REFILL:{disc}] +{len(added)}/{need} clean native stats figures.", flush=True)
    return added


def main() -> None:
    t0 = time.time()
    release_tag = "v0.4-clean"
    recs = []
    with (REGISTRY_DIR / "figures_metadata.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    kept, purged = [], []
    # Explicit manual IDs caught in pass 2 (e.g. non-CC-BY reproduced Kaplan, etc.)
    manual_drop = {
        "arxiv_ai_cs_cc_by_10_48550_arxiv_2402_08797_figure_7_442255",
    }
    for r in recs:
        if r["figure_id"] in manual_drop or caption_has_third_party_restriction(r.get("caption")):
            purged.append(r)
            (IMG_DIR / r["member_path"]).unlink(missing_ok=True)
            (THUMBS_ROOT / r["member_path"]).unlink(missing_ok=True)
        else:
            r["release_tag"] = release_tag
            r["release_download_url"] = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{r['shard_name']}"
            kept.append(r)

    purged_by_disc = Counter(r["discipline"] for r in purged)
    cur_counts = Counter(r["discipline"] for r in kept)
    deficits = {d: max(0, 1000 - cur_counts.get(d, 0)) for d in sorted(NATIVE_STATS_PLANS.keys()) if cur_counts.get(d, 0) < 1000}
    print(f"[PURGE] Kept {len(kept)} | Purged {len(purged)} | Deficits to 1000/disc: {deficits}", flush=True)
    if purged:
        tmp_log = Path(os.environ.get("TOPJOURNAL_TMP_DIR", tempfile.gettempdir())) / "purged_v04_clean_ids.json"
        tmp_log.parent.mkdir(parents=True, exist_ok=True)
        tmp_log.write_text(json.dumps([r["figure_id"] for r in purged], indent=2), encoding="utf-8")

    dedup = DedupIndex(hamming_threshold=4)
    dedup.preload(kept)
    shared_dois = {r["doi"] for r in kept}
    doi_lock = threading.Lock()

    new_recs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(_refill_disc, disc, cnt, release_tag, dedup, shared_dois, doi_lock)
            for disc, cnt in sorted(deficits.items())
        ]
        for fut in as_completed(futs):
            new_recs.extend(fut.result())

    all_recs = kept + new_recs
    all_recs.sort(key=lambda r: (r["discipline"], r["journal"], -int(r["year"]), r["figure_id"]))

    # Preserve existing shard_size metadata estimate (avoid slow re-tarring 917 MB locally unless needed)
    old_stats = json.loads((REGISTRY_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    shard_info = old_stats.get("shards", {})
    for sh_name in list(shard_info.keys()):
        shard_info[sh_name]["count"] = sum(1 for r in all_recs if r["shard_name"] == sh_name)
    write_registry(all_recs, shard_info, release_tag)
    render_contact_sheet(all_recs, SAMPLES_DIR / "corpus_contact_sheet.jpg", per_disc=3)

    # Confirm exact thumbnail count matches 8,000!
    n_thumbs = sum(1 for _ in THUMBS_ROOT.rglob("*.webp")) if THUMBS_ROOT.exists() else 0
    print(f"[DONE v0.4-clean] {len(kept)} kept + {len(new_recs)} refilled = {len(all_recs)} total | thumbs={n_thumbs} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
