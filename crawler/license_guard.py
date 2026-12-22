"""Strict machine-readable license allowlist for Public repository compliance.

Only unambiguous CC-BY (4.0 / 3.0 / 2.0) and CC0-1.0 licenses are accepted.
Any NC (NonCommercial), ND (NoDerivatives), SA (ShareAlike), arXiv non-exclusive,
or unknown license is strictly rejected.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

ALLOWED_SPDX = {"CC-BY-4.0", "CC-BY-3.0", "CC-BY-2.0", "CC0-1.0"}

CANONICAL_URLS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-2.0": "https://creativecommons.org/licenses/by/2.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
}

# Explicit reject markers (checked BEFORE allowlist)
_REJECT_RE = re.compile(
    r"(?:by[\s\-]*nc|by[\s\-]*nd|by[\s\-]*sa|nc[\s\-]*nd|nc[\s\-]*sa|non[\s\-]*commercial|no[\s\-]*deriv|share[\s\-]*alike|"
    r"arxiv\.org/licenses/nonexclusive|all\s+rights\s+reserved|copyright\s+only)",
    re.IGNORECASE,
)

# Per-figure third-party rights restriction or non-redistributable asset inside a CC-BY article's caption
_CAPTION_RESTRICT_RE = re.compile(
    r"(?:cc[\s\-]*by[\s\-]*n[cd]|cc[\s\-]*by[\s\-]*sa|"
    r"attribution[\s\-]*non[\s\-]*commercial|no[\s\-]*derivatives|"
    r"reprint(?:ed)?\s+(?:with|by)\s+(?:kind\s+)?permission|"
    r"reproduced\s+(?:with|by)\s+(?:kind\s+)?permission|"
    r"adapted\s+(?:with|by)\s+(?:kind\s+)?permission|"
    r"permission\s+(?:from|of)\s+(?:the\s+)?(?:elsevier|springer|wiley|ieee|aaas|acs|rsc|royal\s+society|oxford\s+university\s+press|cambridge\s+university\s+press|taylor\s*&\s*francis|sage\s+public|bmj|lancet|jama|mit\s+press|pnas|cell\s*press|nature|uk\s*biobank|publication|publisher|author)|"
    r"with\s+(?:kind\s+)?permission\s+from\b|"
    r"reproduced\s+from\s+ref\.?\s*\d+\s*,\s*(?:wiley|cell|elsevier|aaas|ieee|pnas)|"
    r"copyright\s+(?:19|20)\d\d\s+(?:cell|elsevier|wiley|aaas|ieee|acs|rsc|springer|nature)|"
    r"(?-i:[Cc]opyright\s+[A-Z][a-z]+)|"
    r"reprinted\s+courtesy\s+of|courtesy\s+of\s*\[|all\s+rights\s+reserved|"
    r"\bbioren(?:der)?\b|"
    r"\b(?:istock|shutterstock|alamy|getty\s*images|dreamstime|adobe\s+stock|123rf|depositphotos|freepik|freekpik|unsplash|pexels|pixabay|flaticon|vecteezy|thenounproject|noun\s+project|servier\s+medical|smart\.servier|canva(?:\s+pro)?|iconscout|pngtree|vectormine|stockcake)\b|"
    r"\b(?:chicago|yale)\s+face\s+database\b|\bcourtesy\s+of\s+the\s+patient\b|\bwritten\s+(?:informed\s+)?consent\s+for\s+publication\b|"
    r"\bphoto\s+credit\s*:|(?-i:\b[Ii]llustration\s+by\s+[A-Z][a-z]+)|(?-i:\bcourtesy\s+of\s+[A-Z][a-z]+\s+[A-Z][a-z]+)|"
    r"\buk\s+biobank\s*©|\bgoogle\s+(?:earth|maps|satellite)\b|\bbing\s+satellite\b|\bcnes/airbus\b|\bmaxar\s+technolog\w*\b|"
    r"\b(?:basemap\s*©\s*esri|©\s*esri|esri\s+world\s+(?:imagery|topographic)|powered\s+by\s+esri|basemap\s+sources?:\s*esri)\b)",
    re.IGNORECASE,
)

# Restrictive standalone © markers (allow open-data attributions like OpenStreetMap ODbL / NASA / ECMWF)
_SAFE_COPYRIGHT_CONTEXT_RE = re.compile(
    r"(?:openstreetmap|odbl|natural\s*earth|nasa|ecmwf|copernicus|geobasis-de|dl-de|cc[\s\-]*by)",
    re.IGNORECASE,
)


def caption_has_third_party_restriction(caption: str | None) -> bool:
    """Return True if a figure's own caption notes a restricted/stock/BioRender/ND/NC/SA third-party asset."""
    if not caption:
        return False
    if _CAPTION_RESTRICT_RE.search(caption):
        return True
    if "©" in caption:
        # Inspect local window around each © symbol; reject unless tied to an explicit open-data notice
        for m in re.finditer("©", caption):
            win = caption[max(0, m.start() - 35) : min(len(caption), m.end() + 55)]
            if not _SAFE_COPYRIGHT_CONTEXT_RE.search(win):
                return True
    return False


def normalize_open_license(raw: str | None) -> Optional[Tuple[str, str]]:
    """Return (spdx_id, canonical_url) if strictly CC-BY or CC0, else None."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    if _REJECT_RE.search(text):
        return None

    low = text.lower()

    # CC0 / Public Domain Dedication
    if (
        "publicdomain/zero/1.0" in low
        or re.search(r"\bcc0(?:\s*1\.0|\-1\.0)?\b", low)
        or "creative commons zero" in low
    ):
        return ("CC0-1.0", CANONICAL_URLS["CC0-1.0"])

    # CC BY 4.0
    if (
        "creativecommons.org/licenses/by/4.0" in low
        or re.search(r"\bcc[\s\-]*by[\s\-]*4\.0\b", low)
        or "attribution 4.0" in low
    ):
        return ("CC-BY-4.0", CANONICAL_URLS["CC-BY-4.0"])

    # CC BY 3.0
    if (
        "creativecommons.org/licenses/by/3.0" in low
        or re.search(r"\bcc[\s\-]*by[\s\-]*3\.0\b", low)
        or "attribution 3.0" in low
    ):
        return ("CC-BY-3.0", CANONICAL_URLS["CC-BY-3.0"])

    # CC BY 2.0
    if (
        "creativecommons.org/licenses/by/2.0" in low
        or re.search(r"\bcc[\s\-]*by[\s\-]*2\.0\b", low)
        or "attribution 2.0" in low
    ):
        return ("CC-BY-2.0", CANONICAL_URLS["CC-BY-2.0"])

    # OpenAlex / Europe PMC shorthand "cc-by" or "cc by" (without NC/ND/SA)
    if re.fullmatch(r"cc[\s\-]*by", low):
        return ("CC-BY-4.0", CANONICAL_URLS["CC-BY-4.0"])

    return None
