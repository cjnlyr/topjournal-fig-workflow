"""OpenAlex CC-BY + Nature Portfolio HTML harvester (Nature Physics/Chemistry/Materials/Energy/Climate/etc.)."""
from __future__ import annotations

import re
import time
from typing import Dict, Iterator, List, Optional

import requests
from bs4 import BeautifulSoup

from .license_guard import normalize_open_license

USER_AGENT = "TopJournalFigWorkflow/0.1 (CC-BY scientific figure corpus; https://github.com/cjnlyr/topjournal-fig-workflow)"


def _verify_nature_page_license(soup: BeautifulSoup) -> Optional[tuple[str, str]]:
    """Verify CC-BY/CC0 license directly from the Nature article HTML metadata & rights section."""
    # Check meta tags first
    for m in soup.find_all("meta"):
        name = (m.get("name") or m.get("property") or "").lower()
        if "right" in name or "license" in name:
            res = normalize_open_license(m.get("content", ""))
            if res is not None:
                return res
    # Check creativecommons link in rights/license area
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "creativecommons.org/licenses/" in href or "creativecommons.org/publicdomain/zero/" in href:
            res = normalize_open_license(href + " " + a.get_text(" ", strip=True))
            if res is not None:
                return res
            # If the page explicitly links to an NC/ND license, abort immediately
            if re.search(r"by-nc|by-nd|by-sa", href, re.I):
                return None
    return None


def _upgrade_springer_url(src: str) -> List[str]:
    if src.startswith("//"):
        src = "https:" + src
    elif src.startswith("/"):
        src = "https://media.springernature.com" + src
    # Upgrade thumbnails (m312, lw685) to crisp lw1200 (and keep original as fallback)
    upgraded = re.sub(r"/(?:m\d+|lw\d+)/", "/lw1200/", src)
    urls = [upgraded]
    if src != upgraded:
        urls.append(src)
    return urls


def iter_nature_openalex_candidates(
    journal: str,
    issn: str,
    discipline: str,
    publisher: str = "Springer Nature",
    max_articles: int = 60,
    max_figs_per_article: int = 3,
    session: Optional[requests.Session] = None,
) -> Iterator[Dict]:
    """Query OpenAlex for CC-BY articles in a Nature Portfolio journal and parse figures from nature.com."""
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)

    page = 1
    fetched = 0
    while fetched < max_articles and page <= 16:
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
            oa_lic = (w.get("best_oa_location") or {}).get("license", "")
            if not doi or normalize_open_license(oa_lic) is None:
                continue
            slug = doi.split("/")[-1]
            if not slug:
                continue
            fetched += 1

            art_url = f"https://www.nature.com/articles/{slug}"
            try:
                ar = s.get(art_url, timeout=20)
                if ar.status_code != 200:
                    continue
                soup = BeautifulSoup(ar.text, "lxml")
            except Exception:
                continue

            lic = _verify_nature_page_license(soup)
            if lic is None:
                continue
            spdx, lic_url = lic

            title = (w.get("title") or "").strip().rstrip(".")
            year = int(w.get("publication_year") or 2025)

            figs_from_article = 0
            for fig in soup.select("figure"):
                if figs_from_article >= max_figs_per_article:
                    break
                img = fig.find("img")
                if img is None:
                    continue
                src = (img.get("src") or img.get("data-src") or "").strip()
                if "media.springernature.com" not in src or "MediaObjects" not in src:
                    continue
                # Skip tiny inline equations or MOESM supplementary icons
                if re.search(r"MOESM|ESM|InlineEquation|Extended", src, re.I):
                    continue

                cap_el = fig.find("figcaption")
                caption = " ".join(cap_el.get_text(" ", strip=True).split()) if cap_el else ""
                # Also grab figure description paragraph inside nature figure wrapper
                desc_el = fig.select_one(".c-article-section__figure-description, p")
                if desc_el:
                    extra = " ".join(desc_el.get_text(" ", strip=True).split())
                    if extra and extra not in caption:
                        caption = (caption + " " + extra).strip()
                if len(caption) < 20:
                    alt = (img.get("alt") or "").strip()
                    if len(alt) >= 20:
                        caption = alt
                    else:
                        continue

                m_lbl = re.match(r"^(Fig\.?\s*\d+[a-z]?)", caption, re.I)
                label = m_lbl.group(1) if m_lbl else f"Fig. {figs_from_article + 1}"
                if re.search(r"extended\s+data|supplementary", caption[:60], re.I):
                    continue

                figs_from_article += 1
                yield {
                    "source_api": "openalex_springer",
                    "doi": doi,
                    "pmcid": None,
                    "arxiv_id": None,
                    "article_url": art_url,
                    "candidate_urls": _upgrade_springer_url(src),
                    "journal": journal,
                    "publisher": publisher,
                    "year": year,
                    "discipline": discipline,
                    "article_title": title,
                    "license_spdx": spdx,
                    "license_url": lic_url,
                    "license_verified_from": f"openalex+nature_html:{doi}",
                    "fig_label": label,
                    "caption": caption,
                }
            time.sleep(0.15)
        page += 1
