"""Copernicus Publications (EGU Earth/Climate journals: ACP, ESSD, HESS, GMD — 100% CC-BY 4.0) harvester."""
from __future__ import annotations

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, Iterator, Optional

import requests

from .license_guard import normalize_open_license

USER_AGENT = "TopJournalFigWorkflow/0.1 (CC-BY scientific figure corpus; https://github.com/cjnlyr/topjournal-fig-workflow)"


def _clean_text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split()).strip()


def iter_copernicus_candidates(
    journal: str,
    issn: str,
    discipline: str,
    publisher: str = "Copernicus (EGU)",
    max_articles: int = 35,
    max_figs_per_article: int = 3,
    session: Optional[requests.Session] = None,
) -> Iterator[Dict]:
    """Query OpenAlex for Copernicus EGU CC-BY articles and harvest direct JATS XML + high-res PNGs."""
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)

    page = 1
    fetched = 0
    while fetched < max_articles and page <= 10:
        try:
            r = s.get(
                "https://api.openalex.org/works",
                params={
                    "filter": f"primary_location.source.issn:{issn},best_oa_location.license:cc-by,publication_year:2022-2026,type:article",
                    "sort": "cited_by_count:desc",
                    "per-page": 25,
                    "page": page,
                    "select": "doi,title,publication_year,best_oa_location",
                },
                timeout=20,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception:
            break

        if not results:
            break

        for w in results:
            if fetched >= max_articles:
                break
            doi_url = w.get("doi") or ""
            doi = doi_url.replace("https://doi.org/", "").strip()
            oa = w.get("best_oa_location") or {}
            landing = oa.get("landing_page_url") or doi_url
            if not doi or not landing:
                continue
            fetched += 1

            try:
                pr = s.get(landing, timeout=20, allow_redirects=True)
                if pr.status_code != 200:
                    continue
                base_url = pr.url
                xml_links = re.findall(r'href="([^"]+\.xml)"', pr.text)
                if not xml_links:
                    continue
                xml_url = urllib.parse.urljoin(base_url, xml_links[0])
                xr = s.get(xml_url, timeout=20)
                if xr.status_code != 200:
                    continue
                root = ET.fromstring(xr.text)
            except Exception:
                continue

            # Verify CC-BY license in Copernicus JATS XML
            lic = None
            for l_el in root.iter("license"):
                parts = [
                    l_el.attrib.get("license-type", ""),
                    l_el.attrib.get("{http://www.w3.org/1999/xlink}href", ""),
                    _clean_text(l_el),
                ]
                for c in l_el.iter():
                    if c.attrib.get("{http://www.w3.org/1999/xlink}href"):
                        parts.append(c.attrib["{http://www.w3.org/1999/xlink}href"])
                lic = normalize_open_license(" ".join(parts))
                if lic is not None:
                    break
            if lic is None:
                continue
            spdx, lic_url = lic

            title = (w.get("title") or "").strip().rstrip(".")
            year = int(w.get("publication_year") or 2025)
            xml_dir = xml_url.rsplit("/", 1)[0] + "/"

            figs_from_article = 0
            for fig in root.iter("fig"):
                if figs_from_article >= max_figs_per_article:
                    break
                label = _clean_text(fig.find("label")) or f"Figure {figs_from_article + 1}"
                caption = _clean_text(fig.find("caption"))
                if len(caption) < 25:
                    continue
                g = fig.find(".//graphic")
                if g is None:
                    continue
                href = (g.attrib.get("{http://www.w3.org/1999/xlink}href") or "").strip()
                if not href:
                    continue
                # Copernicus graphic href is often e.g. https://acp.copernicus.org/.../acp-25-797-2025-f01.png or relative
                img_url = urllib.parse.urljoin(xml_dir, href)
                # Prefer PNG over PDF if graphic points to .pdf
                cand_urls = []
                if img_url.lower().endswith(".pdf"):
                    cand_urls.append(re.sub(r"\.pdf$", ".png", img_url, flags=re.I))
                else:
                    cand_urls.append(img_url)
                    if not re.search(r"\.(png|jpg|jpeg|webp)$", img_url, re.I):
                        cand_urls.append(img_url + ".png")

                figs_from_article += 1
                yield {
                    "source_api": "openalex_copernicus",
                    "doi": doi,
                    "pmcid": None,
                    "arxiv_id": None,
                    "article_url": base_url,
                    "candidate_urls": cand_urls,
                    "journal": journal,
                    "publisher": publisher,
                    "year": year,
                    "discipline": discipline,
                    "article_title": title,
                    "license_spdx": spdx,
                    "license_url": lic_url,
                    "license_verified_from": f"copernicus_jats_xml:{doi}",
                    "fig_label": label,
                    "caption": caption,
                }
            time.sleep(0.15)
        page += 1
