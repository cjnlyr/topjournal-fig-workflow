"""arXiv strictly CC-BY/CC0 HTML5 figure harvester (AI/CS, Physics, Econ/Stat).

Double-verifies license directly on https://arxiv.org/abs/{id} (rejects arXiv default
non-exclusive license, NC, ND, and SA) before downloading any figure from arxiv.org/html/{id}.
"""
from __future__ import annotations

import re
import time
import urllib.parse
from typing import Dict, Iterator, List, Optional

import requests
from bs4 import BeautifulSoup

from .license_guard import caption_has_third_party_restriction, normalize_open_license

USER_AGENT = "TopJournalFigWorkflow/0.1 (CC-BY scientific figure corpus; https://github.com/cjnlyr/topjournal-fig-workflow)"

# Reject pure AI-generated demo art, photo showcases, code diffs, and non-chart screenshots from arXiv HTML
_NONCHART_ARXIV_RE = re.compile(
    r"\b(?:sample\s+generation|sample\s+\w+\s+outputs?|showcases?\s+of|gallery\s+of\s+3d|file\s+diff|"
    r"janus\s+artifacts|interactive\s+generation\s+results|prediction\s+samples|"
    r"qualitative\s+comparison[s]?\s+(?:for|between).*(?:localization|object|portrait|video)|"
    r"aerial\s+view\s+of\s+the\s+.*town|photo[- ]?realistic\s+image\s+generation)\b",
    re.IGNORECASE,
)
_NONCHART_ARXIV_SRC_RE = re.compile(r"(?:stop_sign|banana|portrait|minecraft|game_frame|demo_video)", re.IGNORECASE)


def _verify_arxiv_abs_license(s: requests.Session, arxiv_id: str) -> Optional[tuple[str, str]]:
    """Fetch official arxiv.org/abs/{id} and confirm CC-BY or CC0 license badge."""
    try:
        r = s.get(f"https://arxiv.org/abs/{arxiv_id}", timeout=15)
        if r.status_code != 200:
            return None
        m = re.search(r'class="abs-license"[^>]*>.*?href="([^"]+)"', r.text, flags=re.S)
        if not m:
            return None
        return normalize_open_license(m.group(1))
    except Exception:
        return None


def iter_arxiv_ccby_candidates(
    journal: str,
    arxiv_query: str,
    arxiv_categories: List[str],
    discipline: str,
    publisher: str = "arXiv (CC-BY)",
    max_articles: int = 80,
    max_figs_per_article: int = 3,
    session: Optional[requests.Session] = None,
) -> Iterator[Dict]:
    """Find CC-BY arXiv preprints via OpenAlex, double-verify on arxiv.org/abs, harvest figures from arxiv.org/html."""
    s = session or requests.Session()
    s.headers.setdefault("User-Agent", USER_AGENT)

    seen_ids = set()
    fetched = 0
    page = 1

    while fetched < max_articles and page <= 25:
        try:
            r = s.get(
                "https://api.openalex.org/works",
                params={
                    "search": arxiv_query,
                    "filter": "primary_location.source.id:S4306400194,best_oa_location.license:cc-by,publication_year:2024-2026",
                    "sort": "cited_by_count:desc",
                    "per-page": 25,
                    "page": page,
                    "select": "doi,title,publication_year,best_oa_location,primary_topic",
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
            oa = w.get("best_oa_location") or {}
            landing = oa.get("landing_page_url") or ""
            doi_raw = (w.get("doi") or "").replace("https://doi.org/", "")
            m = re.search(r"(\d{4}\.\d{4,5})", landing + " " + doi_raw)
            if not m:
                continue
            aid = m.group(1)
            if aid in seen_ids:
                continue
            seen_ids.add(aid)

            # Double-verify strict CC-BY / CC0 on arxiv.org/abs/{aid}
            lic = _verify_arxiv_abs_license(s, aid)
            if lic is None:
                continue
            spdx, lic_url = lic

            # Fetch HTML5 rendering of paper
            html_url = f"https://arxiv.org/html/{aid}"
            try:
                hr = s.get(html_url, timeout=20, allow_redirects=True)
                if hr.status_code != 200 or "No HTML" in hr.text[:1500]:
                    continue
                soup = BeautifulSoup(hr.text, "lxml")
            except Exception:
                continue

            fetched += 1
            base_url = hr.url if hr.url.endswith("/") else hr.url + "/"
            title = (w.get("title") or "").strip().rstrip(".")
            year = int(w.get("publication_year") or 2025)
            doi = doi_raw or f"10.48550/arXiv.{aid}"

            figs_from_article = 0
            for fig in soup.select("figure.ltx_figure, figure"):
                if figs_from_article >= max_figs_per_article:
                    break
                # Skip nested subfigures (only take top-level figure containers or single clear figures)
                if fig.find_parent("figure") is not None:
                    continue
                cap_el = fig.find("figcaption")
                caption = " ".join(cap_el.get_text(" ", strip=True).split()) if cap_el else ""
                if len(caption) < 25:
                    continue
                if re.match(r"^\s*Table\s+\d+", caption, re.I):
                    continue
                if caption_has_third_party_restriction(caption) or _NONCHART_ARXIV_RE.search(caption):
                    continue

                # Pick main raster image inside figure (skip icons/logos/data URIs/AI photo assets)
                imgs = fig.find_all("img")
                chosen_src = None
                for img in imgs:
                    src = (img.get("src") or "").strip()
                    if not src or src.startswith("data:") or "static.arxiv.org" in src or src.lower().endswith(".svg"):
                        continue
                    if _NONCHART_ARXIV_SRC_RE.search(src):
                        continue
                    chosen_src = src
                    break
                if not chosen_src:
                    continue

                # Resolve relative src cleanly against arxiv html base
                if chosen_src.startswith("http"):
                    full_url = chosen_src
                elif re.match(r"^\d{4}\.\d{4,5}v\d+/", chosen_src):
                    full_url = "https://arxiv.org/html/" + chosen_src
                else:
                    full_url = urllib.parse.urljoin(base_url, chosen_src)

                m_lbl = re.match(r"^(Figure\s*\d+|Fig\.?\s*\d+)", caption, re.I)
                label = m_lbl.group(1) if m_lbl else f"Figure {figs_from_article + 1}"

                figs_from_article += 1
                yield {
                    "source_api": "openalex_arxiv_html",
                    "doi": doi,
                    "pmcid": None,
                    "arxiv_id": aid,
                    "article_url": f"https://arxiv.org/abs/{aid}",
                    "candidate_urls": [full_url],
                    "journal": journal,
                    "publisher": publisher,
                    "year": year,
                    "discipline": discipline,
                    "article_title": title,
                    "license_spdx": spdx,
                    "license_url": lic_url,
                    "license_verified_from": f"arxiv_abs_license:{aid}",
                    "fig_label": label,
                    "caption": caption,
                }
            time.sleep(0.25)
        page += 1
