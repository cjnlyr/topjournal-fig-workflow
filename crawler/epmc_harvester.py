"""Europe PMC JATS XML harvester for Springer Nature / Nature Portfolio & PLOS CC-BY figures."""
from __future__ import annotations

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, Iterator, List, Optional

import requests

from .license_guard import normalize_open_license

USER_AGENT = "TopJournalFigWorkflow/0.1 (CC-BY scientific figure corpus; https://github.com/cjnlyr/topjournal-fig-workflow)"


def _clean_text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    txt = " ".join("".join(el.itertext()).split())
    return txt.strip()


def _extract_xml_license(root: ET.Element) -> Optional[tuple[str, str]]:
    for lic in root.iter("license"):
        parts = [
            lic.attrib.get("license-type", ""),
            lic.attrib.get("{http://www.w3.org/1999/xlink}href", ""),
            _clean_text(lic),
        ]
        for child in lic.iter():
            href = child.attrib.get("{http://www.w3.org/1999/xlink}href", "")
            if href:
                parts.append(href)
        res = normalize_open_license(" ".join(parts))
        if res is not None:
            return res
    return None


def iter_epmc_candidates(
    journal: str,
    discipline: str,
    publisher: str,
    mode: str = "epmc_springer",
    plos_slug: str = "plosbiology",
    max_articles: int = 80,
    max_figs_per_article: int = 3,
    session: Optional[requests.Session] = None,
) -> Iterator[Dict]:
    """Yield verified CC-BY candidate figure dicts from Europe PMC JATS XML."""
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)

    cursor = "*"
    fetched_articles = 0
    query = f'JOURNAL:"{journal}" AND OPEN_ACCESS:y AND LICENSE:"cc by" AND PUB_YEAR:[2022 TO 2026]'

    while fetched_articles < max_articles:
        try:
            r = s.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={
                    "query": query,
                    "format": "json",
                    "pageSize": min(50, max_articles - fetched_articles + 10),
                    "cursorMark": cursor,
                    "resultType": "core",
                    "sort": "CITED desc",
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
            if fetched_articles >= max_articles:
                break
            pmcid = item.get("pmcid")
            doi = (item.get("doi") or "").strip()
            if not pmcid or not doi:
                continue
            fetched_articles += 1

            # Fetch JATS XML
            try:
                xr = s.get(
                    f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                    timeout=20,
                )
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
            article_url = f"https://doi.org/{doi}"

            figs_from_article = 0
            for fig in root.iter("fig"):
                if figs_from_article >= max_figs_per_article:
                    break
                fig_id_attr = fig.attrib.get("id", "")
                label = _clean_text(fig.find("label")) or fig_id_attr or f"Fig{figs_from_article+1}"
                # Skip Extended Data / Supplementary unless needed; prioritize main figures
                if re.search(r"(extended\s+data|supplementary|supp\.)", label, re.I):
                    continue
                caption_el = fig.find("caption")
                caption = _clean_text(caption_el)
                if len(caption) < 25:
                    continue

                graphic = fig.find(".//graphic")
                if graphic is None:
                    continue
                href = graphic.attrib.get("{http://www.w3.org/1999/xlink}href", "").strip()
                if not href:
                    continue

                candidate_urls: List[str] = []
                if mode == "epmc_springer":
                    stem = re.sub(r"\.(webp|png|jpg|jpeg|tif|tiff)$", "", href, flags=re.I)
                    doi_enc = urllib.parse.quote(doi, safe="")
                    candidate_urls = [
                        f"https://media.springernature.com/lw1200/springer-static/image/art%3A{doi_enc}/MediaObjects/{stem}.png",
                        f"https://media.springernature.com/lw1200/springer-static/image/art%3A{doi_enc}/MediaObjects/{stem}.jpg",
                        f"https://media.springernature.com/full/springer-static/image/art%3A{doi_enc}/MediaObjects/{stem}.png",
                    ]
                elif mode == "epmc_plos":
                    m = re.search(r"(g\d+)", href)
                    if not m:
                        continue
                    candidate_urls = [
                        f"https://journals.plos.org/{plos_slug}/article/figure/image?size=large&id={doi}.{m.group(1)}",
                    ]
                else:
                    continue

                figs_from_article += 1
                yield {
                    "source_api": mode,
                    "doi": doi,
                    "pmcid": pmcid,
                    "arxiv_id": None,
                    "article_url": article_url,
                    "candidate_urls": candidate_urls,
                    "journal": journal,
                    "publisher": publisher,
                    "year": year,
                    "discipline": discipline,
                    "article_title": title,
                    "license_spdx": spdx,
                    "license_url": lic_url,
                    "license_verified_from": f"europepmc_jats_xml:{pmcid}",
                    "fig_label": label,
                    "caption": caption,
                }

        next_cursor = payload.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(0.15)
