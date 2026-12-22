"""Fast targeted diverse-style CC-BY corpus expansion (v0.1 3,200 -> v0.2 4,000 figures).

Uses zero OpenAlex calls and zero slow EPMC fullTextXML calls:
  1. Europe PMC JSON `lite` search (full-text style keywords: Sankey, violin, radar, ternary,
     Pareto, forest, Kaplan-Meier, heatmap, workflow) -> returns 100 fresh CC-BY DOIs/call
     -> direct fast `nature.com/articles/{slug}` HTML scraping + HTML CC-BY verification.
  2. Crossref API (`api.crossref.org/journals/{issn}/works`, recent 2024-2026) -> direct
     `nature.com/articles/{slug}` HTML or Copernicus EGU JATS XML for 100% Gold OA journals
     not heavily indexed in Europe PMC (e.g. HSSC, Communications Psychology/Engineering/Earth).

Every accepted figure passes:
  - Direct publisher-page CC-BY/CC0 license verification (strictly rejects NC/ND/SA)
  - Caption-level third-party rights restriction screening
  - Perceptual dHash-64 + canonical URL + DOI-level dedup against the 3,200 v0.1 base corpus
  - Image QC (min size, aspect ratio, non-blank, crisp WebP encoding)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tarfile
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from .build_dataset import (
    CACHE_DIR,
    IMG_DIR,
    REGISTRY_DIR,
    REPO_SLUG,
    SAMPLES_DIR,
    DedupIndex,
    _download_first_valid,
    _make_figure_id,
    package_shards,
    render_contact_sheet,
    upload_release_shards,
    write_registry,
)
from .image_qc import infer_caption_tags
from .license_guard import caption_has_third_party_restriction, normalize_open_license
from .nature_openalex_harvester import _upgrade_springer_url, _verify_nature_page_license

USER_AGENT = "TopJournalFigWorkflow/0.2 (CC-BY corpus builder; mailto:research@topjournal-fig-workflow.org)"

# Under-represented & diverse top-journal visual archetypes prioritized in Pass 1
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

# Verified CC-BY Nature Portfolio & Copernicus journals per discipline (all verified HTTP 200)
EXPANSION_PLANS: Dict[str, List[Dict[str, Any]]] = {
    "multidisciplinary": [
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "Sankey OR alluvial OR radar OR circos OR ternary OR Pareto", "quota": 80},
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "violin OR raincloud OR forest OR heatmap OR workflow", "quota": 75},
        {"mode": "epmc_nature", "journal": "Nature", "kw": "violin OR heatmap OR Sankey OR workflow OR forest OR Pareto", "quota": 60},
        {"mode": "crossref_nature", "journal": "Nature Communications", "issn": "2041-1723", "quota": 70},
    ],
    "life_medicine": [
        {"mode": "epmc_nature", "journal": "Nature Methods", "kw": "workflow OR pipeline OR violin OR benchmark OR radar OR heatmap", "quota": 65},
        {"mode": "epmc_nature", "journal": "Nature Medicine", "kw": "Kaplan-Meier OR forest OR ROC OR heatmap OR Sankey OR violin", "quota": 65},
        {"mode": "epmc_nature", "journal": "Communications Biology", "kw": "violin OR heatmap OR circos OR network OR workflow OR volcano", "quota": 70},
        {"mode": "crossref_nature", "journal": "Communications Medicine", "issn": "2730-664X", "quota": 70},
    ],
    "ai_cs": [
        {"mode": "epmc_nature", "journal": "npj Digital Medicine", "kw": "ROC OR forest OR heatmap OR workflow OR calibration OR Sankey", "quota": 70},
        {"mode": "epmc_nature", "journal": "Nature Machine Intelligence", "kw": "ablation OR workflow OR heatmap OR Pareto OR benchmark OR radar", "quota": 60},
        {"mode": "epmc_nature", "journal": "Nature Computational Science", "kw": "workflow OR benchmark OR heatmap OR Pareto OR violin OR scatter", "quota": 55},
        {"mode": "crossref_nature", "journal": "Scientific Data", "issn": "2052-4463", "quota": 85},
    ],
    "physics_astronomy": [
        {"mode": "epmc_nature", "journal": "Communications Physics", "kw": "schematic OR phase OR contour OR heatmap OR radar OR polar", "quota": 75},
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "(quantum OR photonics OR topological) AND (phase diagram OR contour OR schematic OR heatmap)", "quota": 75},
        {"mode": "crossref_nature", "journal": "Communications Physics", "issn": "2399-3650", "quota": 75},
        {"mode": "crossref_nature", "journal": "npj Quantum Information", "issn": "2056-6387", "quota": 55},
    ],
    "chemistry_materials": [
        {"mode": "epmc_nature", "journal": "Communications Chemistry", "kw": "ternary OR heatmap OR workflow OR scatter OR benchmark OR contour", "quota": 75},
        {"mode": "epmc_nature", "journal": "Communications Materials", "kw": "ternary OR phase OR heatmap OR workflow OR Pareto OR ashby", "quota": 75},
        {"mode": "crossref_nature", "journal": "npj Computational Materials", "issn": "2057-3960", "quota": 70},
        {"mode": "crossref_nature", "journal": "Communications Chemistry", "issn": "2399-3669", "quota": 70},
    ],
    "earth_climate": [
        {"mode": "epmc_nature", "journal": "Communications Earth & Environment", "kw": "Sankey OR ternary OR violin OR heatmap OR regression OR radar", "quota": 80},
        {"mode": "crossref_nature", "journal": "Communications Earth & Environment", "issn": "2662-4435", "quota": 75},
        {"mode": "crossref_nature", "journal": "npj Climate and Atmospheric Science", "issn": "2397-3722", "quota": 65},
        {"mode": "crossref_copernicus", "journal": "Atmospheric Chemistry and Physics", "issn": "1680-7324", "quota": 60},
    ],
    "engineering_agriculture": [
        {"mode": "epmc_nature", "journal": "Communications Engineering", "kw": "Pareto OR radar OR workflow OR heatmap OR benchmark OR contour", "quota": 80},
        {"mode": "crossref_nature", "journal": "Communications Engineering", "issn": "2731-3395", "quota": 75},
        {"mode": "epmc_nature", "journal": "Nature Food", "kw": "Sankey OR violin OR heatmap OR radar OR regression OR waterfall", "quota": 55},
        {"mode": "crossref_nature", "journal": "npj Clean Water", "issn": "2059-7037", "quota": 60},
        {"mode": "crossref_nature", "journal": "npj Sustainable Agriculture", "issn": "2731-9202", "quota": 60},
    ],
    "econ_social": [
        {"mode": "crossref_nature", "journal": "Humanities and Social Sciences Communications", "issn": "2662-9992", "quota": 80},
        {"mode": "crossref_nature", "journal": "Communications Psychology", "issn": "2731-9121", "quota": 75},
        {"mode": "epmc_nature", "journal": "Nature Human Behaviour", "kw": "forest OR violin OR network OR heatmap OR regression OR Sankey", "quota": 60},
        {"mode": "crossref_nature", "journal": "Nature Cities", "issn": "2731-9997", "quota": 60},
    ],
}

# Sparse fine-archetype queries specifically prioritized for v0.4-corpus (5,600 -> 8,000)
V04_SPARSE_TAGS = {
    "heatmap_matrix",
    "survival_forest_clinical",
    "bar_grouped_stacked",
    "network_graph_sankey",
    "radar_polar_circos",
    "ternary_contour_phase",
    "omics_volcano_umap",
}

V04_SPARSE_PLANS: Dict[str, List[Dict[str, Any]]] = {
    "multidisciplinary": [
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "\"confusion matrix\" OR \"clustermap\" OR \"dendrogram\" OR \"waterfall\" OR \"SHAP\" OR \"radar plot\"", "quota": 110},
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "\"difference-in-differences\" OR \"event study\" OR \"ternary\" OR \"circos\" OR \"alluvial\" OR \"Sankey\"", "quota": 100},
        {"mode": "epmc_nature", "journal": "Nature", "kw": "\"Kaplan-Meier\" OR \"waterfall\" OR \"phylogenetic\" OR \"Pareto\" OR \"ternary\" OR \"forest plot\"", "quota": 90},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "\"event study\" OR \"difference-in-differences\" OR \"Sankey\" OR \"circos\" OR \"ternary\" OR \"radar plot\"", "quota": 120},
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "heatmap OR violin OR Pareto OR \"lollipop\" OR \"dumbbell\" OR network", "quota": 120},
    ],
    "life_medicine": [
        {"mode": "epmc_nature", "journal": "Nature Medicine", "kw": "\"Kaplan-Meier\" OR \"survival\" OR \"waterfall\" OR \"calibration curve\" OR \"decision curve\" OR \"forest plot\"", "quota": 110},
        {"mode": "epmc_nature", "journal": "Communications Biology", "kw": "\"clustermap\" OR \"dendrogram\" OR \"phylogenetic\" OR \"circos\" OR \"volcano plot\" OR \"chord diagram\"", "quota": 110},
        {"mode": "epmc_nature", "journal": "Nature Methods", "kw": "\"confusion matrix\" OR \"radar\" OR \"Pareto\" OR \"alluvial\" OR \"Sankey\" OR \"dumbbell\"", "quota": 95},
        {"mode": "epmc_nature", "journal": "Communications Medicine", "kw": "\"Kaplan-Meier\" OR \"forest plot\" OR \"ROC\" OR \"calibration\" OR \"Sankey\" OR \"heatmap\"", "quota": 100},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "\"Kaplan-Meier\" OR \"nomogram\" OR \"decision curve\" OR \"clustermap\" OR \"circos\" OR \"chord diagram\"", "quota": 110},
    ],
    "ai_cs": [
        {"mode": "epmc_nature", "journal": "npj Digital Medicine", "kw": "\"confusion matrix\" OR \"calibration\" OR \"decision curve\" OR \"SHAP\" OR \"waterfall\" OR \"Kaplan-Meier\"", "quota": 120},
        {"mode": "epmc_nature", "journal": "Nature Machine Intelligence", "kw": "\"confusion matrix\" OR \"Pareto\" OR \"radar\" OR \"SHAP\" OR \"heatmap\" OR \"Sankey\"", "quota": 105},
        {"mode": "epmc_nature", "journal": "Nature Computational Science", "kw": "\"Pareto\" OR \"confusion matrix\" OR \"clustermap\" OR \"radar\" OR \"network\" OR \"waterfall\"", "quota": 95},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "\"confusion matrix\" OR \"SHAP\" OR \"Pareto frontier\" OR \"ablation\" OR \"ROC curve\" OR \"t-SNE\"", "quota": 120},
        {"mode": "crossref_nature", "journal": "Scientific Data", "issn": "2052-4463", "quota": 100},
    ],
    "physics_astronomy": [
        {"mode": "epmc_nature", "journal": "Communications Physics", "kw": "\"phase diagram\" OR \"ternary\" OR \"polar plot\" OR \"contour\" OR \"heatmap\" OR \"network\"", "quota": 115},
        {"mode": "epmc_nature", "journal": "npj Quantum Information", "kw": "\"confusion matrix\" OR \"heatmap\" OR \"Pareto\" OR \"radar\" OR \"polar\" OR \"circuit\"", "quota": 90},
        {"mode": "epmc_nature", "journal": "Nature Communications", "kw": "(quantum OR photonics OR condensed) AND (\"phase diagram\" OR \"ternary\" OR \"polar\" OR \"Sankey\" OR \"heatmap\")", "quota": 115},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "(optics OR quantum OR magnetic OR plasma) AND (\"phase diagram\" OR \"polar plot\" OR \"contour\" OR \"heatmap\")", "quota": 120},
        {"mode": "crossref_nature", "journal": "Communications Physics", "issn": "2399-3650", "quota": 100},
    ],
    "chemistry_materials": [
        {"mode": "epmc_nature", "journal": "Communications Materials", "kw": "\"ternary\" OR \"phase diagram\" OR \"Ashby\" OR \"Pareto\" OR \"SHAP\" OR \"radar\"", "quota": 115},
        {"mode": "epmc_nature", "journal": "Communications Chemistry", "kw": "\"ternary\" OR \"heatmap\" OR \"dendrogram\" OR \"clustermap\" OR \"network\" OR \"Sankey\"", "quota": 110},
        {"mode": "epmc_nature", "journal": "npj Computational Materials", "kw": "\"SHAP\" OR \"Pareto\" OR \"ternary\" OR \"confusion matrix\" OR \"heatmap\" OR \"UMAP\"", "quota": 105},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "(catalyst OR alloy OR perovskite OR battery) AND (\"ternary\" OR \"phase diagram\" OR \"XPS\" OR \"radar\")", "quota": 115},
        {"mode": "crossref_nature", "journal": "npj Computational Materials", "issn": "2057-3960", "quota": 95},
    ],
    "earth_climate": [
        {"mode": "epmc_nature", "journal": "Communications Earth & Environment", "kw": "\"Sankey\" OR \"alluvial\" OR \"ternary\" OR \"waterfall\" OR \"radar\" OR \"taylor diagram\"", "quota": 115},
        {"mode": "epmc_nature", "journal": "npj Climate and Atmospheric Science", "kw": "\"heatmap\" OR \"ternary\" OR \"taylor\" OR \"event study\" OR \"network\" OR \"violin\"", "quota": 95},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "(climate OR hydrology OR basin OR emissions) AND (\"Sankey\" OR \"ternary\" OR \"chord diagram\" OR \"taylor diagram\")", "quota": 115},
        {"mode": "crossref_copernicus", "journal": "Earth System Science Data", "issn": "1866-3516", "quota": 90},
        {"mode": "crossref_copernicus", "journal": "Hydrology and Earth System Sciences", "issn": "1607-7938", "quota": 80},
        {"mode": "crossref_copernicus", "journal": "Geoscientific Model Development", "issn": "1991-9603", "quota": 70},
    ],
    "engineering_agriculture": [
        {"mode": "epmc_nature", "journal": "Communications Engineering", "kw": "\"Pareto\" OR \"radar\" OR \"Sankey\" OR \"confusion matrix\" OR \"SHAP\" OR \"waterfall\"", "quota": 120},
        {"mode": "epmc_nature", "journal": "Nature Food", "kw": "\"Sankey\" OR \"alluvial\" OR \"waterfall\" OR \"ternary\" OR \"radar\" OR \"forest plot\"", "quota": 95},
        {"mode": "epmc_nature", "journal": "npj Clean Water", "kw": "\"ternary\" OR \"heatmap\" OR \"radar\" OR \"Pareto\" OR \"Sankey\" OR \"SHAP\"", "quota": 90},
        {"mode": "epmc_nature", "journal": "npj Sustainable Agriculture", "kw": "\"heatmap\" OR \"network\" OR \"forest\" OR \"radar\" OR \"Sankey\" OR \"ternary\"", "quota": 85},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "(energy OR grid OR crop OR robotics) AND (\"Pareto frontier\" OR \"Sankey\" OR \"radar plot\" OR \"waterfall\" OR \"confusion matrix\")", "quota": 120},
        {"mode": "crossref_nature", "journal": "Communications Engineering", "issn": "2731-3395", "quota": 90},
    ],
    "econ_social": [
        {"mode": "epmc_nature", "journal": "Nature Human Behaviour", "kw": "\"event study\" OR \"difference-in-differences\" OR \"forest plot\" OR \"coefficient\" OR \"Sankey\" OR \"alluvial\"", "quota": 115},
        {"mode": "epmc_nature", "journal": "Humanities and Social Sciences Communications", "kw": "\"difference-in-differences\" OR \"event study\" OR \"parallel trend\" OR \"network\" OR \"Sankey\" OR \"heatmap\"", "quota": 125},
        {"mode": "epmc_nature", "journal": "Communications Psychology", "kw": "\"forest plot\" OR \"raincloud\" OR \"network\" OR \"violin\" OR \"correlation matrix\" OR \"dumbbell\"", "quota": 105},
        {"mode": "epmc_nature", "journal": "Nature Cities", "kw": "\"event study\" OR \"difference-in-differences\" OR \"Sankey\" OR \"choropleth\" OR \"heatmap\" OR \"forest plot\"", "quota": 95},
        {"mode": "epmc_nature", "journal": "Scientific Reports", "kw": "(\"difference-in-differences\" OR \"event study\" OR \"policy shock\" OR \"staggered\" OR \"DID estimate\")", "quota": 110},
        {"mode": "crossref_nature", "journal": "Humanities and Social Sciences Communications", "issn": "2662-9992", "quota": 100},
    ],
}

_EPMC_LOCK = threading.Semaphore(3)
_CROSSREF_LOCK = threading.Semaphore(4)


def _discover_epmc_dois(
    session: requests.Session,
    journal: str,
    kw_query: str,
    existing_dois: set,
    max_dois: int = 80,
) -> List[Dict[str, Any]]:
    """Fast EPMC JSON-lite search returning fresh CC-BY Nature Portfolio DOIs."""
    query = f'JOURNAL:"{journal}" AND ({kw_query}) AND OPEN_ACCESS:y AND LICENSE:"cc by" AND PUB_YEAR:[2020 TO 2026]'
    cursor = "*"
    found: List[Dict[str, Any]] = []
    pages = 0
    while len(found) < max_dois and pages < 12:
        pages += 1
        try:
            with _EPMC_LOCK:
                r = session.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={
                        "query": query,
                        "format": "json",
                        "pageSize": 100,
                        "cursorMark": cursor,
                        "resultType": "lite",
                        "sort": "P_PDATE_D desc",
                    },
                    timeout=20,
                )
            if r.status_code != 200:
                break
            payload = r.json()
        except Exception:
            break
        results = payload.get("resultList", {}).get("result", [])
        if not results:
            break
        for item in results:
            doi = (item.get("doi") or "").strip()
            if not doi or doi in existing_dois or not (doi.startswith("10.1038/") or doi.startswith("10.1057/")):
                continue
            existing_dois.add(doi)
            found.append({
                "doi": doi,
                "pmcid": item.get("pmcid"),
                "title": (item.get("title") or "").strip().rstrip("."),
                "year": int(item.get("pubYear") or 2025),
            })
            if len(found) >= max_dois:
                break
        nxt = payload.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.1)
    return found


def _discover_crossref_dois(
    session: requests.Session,
    issn: str,
    existing_dois: set,
    max_dois: int = 80,
    doi_prefixes: Tuple[str, ...] = ("10.1038/", "10.1057/"),
) -> List[Dict[str, Any]]:
    """Fast Crossref journal listing returning recent 2024-2026 article DOIs."""
    found: List[Dict[str, Any]] = []
    offset = 0
    for _ in range(10):
        if len(found) >= max_dois:
            break
        try:
            with _CROSSREF_LOCK:
                r = session.get(
                    f"https://api.crossref.org/journals/{issn}/works",
                    params={
                        "filter": "from-pub-date:2020-01-01,type:journal-article",
                        "sort": "published",
                        "order": "desc",
                        "rows": 100,
                        "offset": offset,
                        "select": "DOI,title,published,license",
                    },
                    timeout=25,
                )
            if r.status_code != 200:
                break
            items = r.json().get("message", {}).get("items", [])
        except Exception:
            break
        if not items:
            break
        for item in items:
            doi = (item.get("DOI") or "").strip()
            if not doi or doi in existing_dois or not doi.startswith(doi_prefixes):
                continue
            # Quick Crossref license screen if present (skip explicit NC/ND)
            lics = item.get("license") or []
            if lics:
                urls = " ".join(str(x.get("URL", "")) for x in lics)
                if re.search(r"by-nc|by-nd|by-sa", urls, re.I) and "licenses/by/" not in urls.lower():
                    continue
            existing_dois.add(doi)
            title_list = item.get("title") or [""]
            pub_parts = ((item.get("published") or {}).get("date-parts") or [[2025]])[0]
            year = int(pub_parts[0]) if pub_parts else 2025
            found.append({
                "doi": doi,
                "pmcid": None,
                "title": str(title_list[0]).strip().rstrip("."),
                "year": year,
            })
            if len(found) >= max_dois:
                break
        offset += 100
        time.sleep(0.12)
    return found


def _scrape_nature_article(
    item: Dict[str, Any],
    journal: str,
    discipline: str,
    source_api: str,
    strict_diverse: bool,
) -> List[Dict[str, Any]]:
    """Fetch a single nature.com article HTML, verify CC-BY on-page, return candidate figures."""
    doi = item["doi"]
    slug = doi.split("/")[-1]
    art_url = f"https://www.nature.com/articles/{slug}"
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    try:
        ar = s.get(art_url, timeout=18)
        if ar.status_code == 429:
            time.sleep(1.5)
            ar = s.get(art_url, timeout=18)
        if ar.status_code != 200:
            return []
        soup = BeautifulSoup(ar.text, "lxml")
    except Exception:
        return []

    lic = _verify_nature_page_license(soup)
    if lic is None:
        return []
    spdx, lic_url = lic

    cands: List[Dict[str, Any]] = []
    for fig in soup.select("figure"):
        if len(cands) >= 3:
            break
        img = fig.find("img")
        if img is None:
            continue
        src = (img.get("src") or img.get("data-src") or "").strip()
        if "media.springernature.com" not in src or "MediaObjects" not in src:
            continue
        if re.search(r"MOESM|ESM|InlineEquation|Extended", src, re.I):
            continue

        cap_el = fig.find("figcaption")
        caption = " ".join(cap_el.get_text(" ", strip=True).split()) if cap_el else ""
        desc_el = fig.select_one(".c-article-section__figure-description, p")
        if desc_el:
            extra = " ".join(desc_el.get_text(" ", strip=True).split())
            if extra and extra not in caption:
                caption = (caption + " " + extra).strip()
        if len(caption) < 25:
            alt = (img.get("alt") or "").strip()
            if len(alt) >= 25:
                caption = alt
            else:
                continue

        if re.search(r"extended\s+data|supplementary", caption[:60], re.I):
            continue
        if caption_has_third_party_restriction(caption):
            continue

        tags, _ = infer_caption_tags(caption)
        if strict_diverse:
            if not (set(tags) & TARGET_DIVERSE_TAGS):
                continue
        else:
            if tags == ["general_scientific"]:
                continue

        m_lbl = re.match(r"^(Fig\.?\s*\d+[a-z]?)", caption, re.I)
        label = m_lbl.group(1) if m_lbl else f"Fig. {len(cands) + 1}"
        cands.append({
            "source_api": source_api,
            "doi": doi,
            "pmcid": item.get("pmcid"),
            "arxiv_id": None,
            "article_url": art_url,
            "candidate_urls": _upgrade_springer_url(src),
            "journal": journal,
            "publisher": "Springer Nature",
            "year": item["year"],
            "discipline": discipline,
            "article_title": item["title"],
            "license_spdx": spdx,
            "license_url": lic_url,
            "license_verified_from": f"{source_api}+nature_html:{doi}",
            "fig_label": label,
            "caption": caption,
        })
    return cands


def _clean_xml_text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split()).strip()


def _scrape_copernicus_article(
    item: Dict[str, Any],
    journal: str,
    discipline: str,
    strict_diverse: bool,
) -> List[Dict[str, Any]]:
    doi = item["doi"]
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    try:
        pr = s.get(f"https://doi.org/{doi}", timeout=18, allow_redirects=True)
        if pr.status_code != 200:
            return []
        base_url = pr.url
        xml_links = re.findall(r'href="([^"]+\.xml)"', pr.text)
        if not xml_links:
            return []
        xml_url = urllib.parse.urljoin(base_url, xml_links[0])
        xr = s.get(xml_url, timeout=18)
        if xr.status_code != 200:
            return []
        root = ET.fromstring(xr.text)
    except Exception:
        return []

    lic = None
    for l_el in root.iter("license"):
        parts = [
            l_el.attrib.get("license-type", ""),
            l_el.attrib.get("{http://www.w3.org/1999/xlink}href", ""),
            _clean_xml_text(l_el),
        ]
        for c in l_el.iter():
            if c.attrib.get("{http://www.w3.org/1999/xlink}href"):
                parts.append(c.attrib["{http://www.w3.org/1999/xlink}href"])
        lic = normalize_open_license(" ".join(parts))
        if lic is not None:
            break
    if lic is None:
        return []
    spdx, lic_url = lic
    xml_dir = xml_url.rsplit("/", 1)[0] + "/"

    cands: List[Dict[str, Any]] = []
    for fig in root.iter("fig"):
        if len(cands) >= 3:
            break
        label = _clean_xml_text(fig.find("label")) or f"Figure {len(cands) + 1}"
        caption = _clean_xml_text(fig.find("caption"))
        if len(caption) < 25 or caption_has_third_party_restriction(caption):
            continue
        tags, _ = infer_caption_tags(caption)
        if strict_diverse and not (set(tags) & TARGET_DIVERSE_TAGS):
            continue
        g = fig.find(".//graphic")
        if g is None:
            continue
        href = (g.attrib.get("{http://www.w3.org/1999/xlink}href") or "").strip()
        if not href:
            continue
        img_url = urllib.parse.urljoin(xml_dir, href)
        cand_urls = [re.sub(r"\.pdf$", ".png", img_url, flags=re.I)] if img_url.lower().endswith(".pdf") else [img_url]
        cands.append({
            "source_api": "crossref_copernicus",
            "doi": doi,
            "pmcid": None,
            "arxiv_id": None,
            "article_url": base_url,
            "candidate_urls": cand_urls,
            "journal": journal,
            "publisher": "Copernicus (EGU)",
            "year": item["year"],
            "discipline": discipline,
            "article_title": item["title"],
            "license_spdx": spdx,
            "license_url": lic_url,
            "license_verified_from": f"copernicus_jats_xml:{doi}",
            "fig_label": label,
            "caption": caption,
        })
    return cands


def ensure_base_hydrated_and_clean(base_release: str, base_records: List[Dict[str, Any]]) -> None:
    """Ensure all base v0.1 images exist and purge any stray orphan webp files."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    valid_rel = {r["member_path"].replace("/", os.sep) for r in base_records}
    orphans = 0
    for p in list(IMG_DIR.rglob("*.webp")):
        if str(p.relative_to(IMG_DIR)) not in valid_rel:
            p.unlink(missing_ok=True)
            orphans += 1
    if orphans:
        print(f"[CLEAN] Purged {orphans} stray orphan webp files from .raw_cache/images/")

    missing = [r["shard_name"] for r in base_records if not (IMG_DIR / r["member_path"]).exists()]
    shards_needed = sorted(set(missing))
    if not shards_needed:
        print(f"[HYDRATE] All {len(base_records)} base images verified in .raw_cache/images/.")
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
    shared_dois: set,
    doi_lock: threading.Lock,
) -> List[Dict[str, Any]]:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    disc_dir = IMG_DIR / discipline
    disc_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{discipline}.tar.gz"
    release_dl = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{shard_name}"

    added: List[Dict[str, Any]] = []

    def _claim_new_dois(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        with doi_lock:
            for it in items:
                if it["doi"] not in shared_dois:
                    shared_dois.add(it["doi"])
                    out.append(it)
        return out

    for pass_idx, strict_diverse in ((1, True), (2, False)):
        if len(added) >= target_new:
            break
        for src in sources:
            if len(added) >= target_new:
                break
            need = min(src["quota"], target_new - len(added)) if pass_idx == 1 else (target_new - len(added))
            if need <= 0:
                continue
            max_dois = max(90, int(need * 2.4) + 25)
            print(f"[{release_tag}:{discipline}] P{pass_idx} | {src['mode']} | {src['journal']} | target +{need} (have +{len(added)}/{target_new})", flush=True)

            # Snapshot existing DOIs for fast discovery filtering
            with doi_lock:
                seen_snap = set(shared_dois)

            mode = src["mode"]
            if mode == "epmc_nature":
                raw_items = _discover_epmc_dois(s, src["journal"], src["kw"], seen_snap, max_dois=max_dois)
            elif mode == "crossref_nature":
                raw_items = _discover_crossref_dois(s, src["issn"], seen_snap, max_dois=max_dois, doi_prefixes=("10.1038/", "10.1057/"))
            elif mode == "crossref_copernicus":
                raw_items = _discover_crossref_dois(s, src["issn"], seen_snap, max_dois=max_dois, doi_prefixes=("10.5194/",))
            else:
                raw_items = []

            art_items = _claim_new_dois(raw_items)
            if not art_items:
                continue

            got_src = 0
            # Parallel article fetch inside each discipline (3 workers x 8 disciplines = 24 concurrent)
            with ThreadPoolExecutor(max_workers=3) as aex:
                def _process_one(it):
                    if mode == "crossref_copernicus":
                        cands = _scrape_copernicus_article(it, src["journal"], discipline, strict_diverse)
                    else:
                        cands = _scrape_nature_article(it, src["journal"], discipline, mode, strict_diverse)
                    if not cands:
                        return []
                    local_s = requests.Session()
                    local_s.headers["User-Agent"] = USER_AGENT
                    ok_list = []
                    for c in cands:
                        lic = normalize_open_license(c["license_spdx"])
                        if lic is None or caption_has_third_party_restriction(c.get("caption")):
                            continue
                        dl = _download_first_valid(local_s, c["candidate_urls"])
                        if dl is None:
                            continue
                        ok_list.append((c, lic, dl))
                    return ok_list

                # Submit in small waves so we stop immediately once quota is satisfied
                wave_size = 12
                for w_start in range(0, len(art_items), wave_size):
                    if got_src >= need or len(added) >= target_new:
                        break
                    wave = art_items[w_start : w_start + wave_size]
                    futs = [aex.submit(_process_one, it) for it in wave]
                    for fut in as_completed(futs):
                        try:
                            results = fut.result()
                        except Exception:
                            results = []
                        for cand, lic, dl in results:
                            if got_src >= need or len(added) >= target_new:
                                break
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
                            got_src += 1
                            if len(added) % 25 == 0:
                                print(f"   [{release_tag}:{discipline}] progress: +{len(added)}/{target_new}", flush=True)

    print(f"[{release_tag}:{discipline}] DONE: +{len(added)}/{target_new} diverse-style CC-BY figures.", flush=True)
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast targeted diverse-style CC-BY expansion (v0.1 -> v0.4).")
    ap.add_argument("--per-disc", type=int, default=100)
    ap.add_argument("--base-release", type=str, default="v0.1-corpus")
    ap.add_argument("--new-release", type=str, default="v0.2-corpus")
    ap.add_argument("--plan-set", type=str, default="v02", choices=["v02", "v04"])
    ap.add_argument("--upload-release", action="store_true")
    ap.add_argument("--gh-config-dir", type=str, default=os.environ.get("GH_CONFIG_DIR", ""))
    ap.add_argument("--cleanup-cache", action="store_true")
    args = ap.parse_args()

    global TARGET_DIVERSE_TAGS
    plans = V04_SPARSE_PLANS if args.plan_set == "v04" else EXPANSION_PLANS
    if args.plan_set == "v04":
        TARGET_DIVERSE_TAGS = V04_SPARSE_TAGS

    t0 = time.time()
    base_records = [
        json.loads(line)
        for line in (REGISTRY_DIR / "figures_metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[BASE] Loaded {len(base_records)} existing records.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ensure_base_hydrated_and_clean(args.base_release, base_records)

    # Re-tag base records with expanded taxonomy rules and point to v0.2-corpus release
    for r in base_records:
        tags, panels = infer_caption_tags(r.get("caption", ""))
        r["chart_tags_heuristic"] = tags
        r["panel_labels_detected"] = panels
        r["release_tag"] = args.new_release
        r["release_download_url"] = f"https://github.com/{REPO_SLUG}/releases/download/{args.new_release}/{r['shard_name']}"

    dedup = DedupIndex(hamming_threshold=4)
    dedup.preload(base_records)
    shared_dois = {r["doi"] for r in base_records}
    doi_lock = threading.Lock()

    new_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(expand_discipline, disc, srcs, args.per_disc, args.new_release, dedup, shared_dois, doi_lock): disc
            for disc, srcs in plans.items()
        }
        for fut in as_completed(futs):
            disc = futs[fut]
            try:
                new_records.extend(fut.result())
            except Exception as e:
                print(f"[{args.new_release}:{disc}] ERR: {e}")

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

    print(f"[{args.new_release} COMPLETE] {len(base_records)} base + {len(new_records)} targeted = {len(all_records)} total CC-BY figures in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
