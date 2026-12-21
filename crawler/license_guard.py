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
    r"(?:by-nc|by-nd|by-sa|nc-nd|nc-sa|noncommercial|noderiv|sharealike|"
    r"arxiv\.org/licenses/nonexclusive|all\s+rights\s+reserved|copyright\s+only)",
    re.IGNORECASE,
)

# Per-figure third-party rights restriction inside a CC-BY article's caption
_CAPTION_RESTRICT_RE = re.compile(
    r"(?:cc\s*by[\s\-]*n[cd]|cc\s*by[\s\-]*sa|reprinted\s+with\s+permission|"
    r"reproduced\s+with\s+permission|adapted\s+with\s+permission|"
    r"reprinted\s+courtesy\s+of|courtesy\s+of\s*\[|all\s+rights\s+reserved|"
    r"permission\s+from\s+(?:elsevier|springer|wiley|ieee|aaas|acs|rsc))",
    re.IGNORECASE,
)


def caption_has_third_party_restriction(caption: str | None) -> bool:
    """Return True if a figure's own caption notes a restricted/ND/NC third-party sub-asset."""
    if not caption:
        return False
    return bool(_CAPTION_RESTRICT_RE.search(caption))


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
