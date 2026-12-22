# Dataset Card — Top-Journal CC-BY Figure Corpus (`v0.4-clean`)

## Summary

- **Purpose**: Provide empirical layout/palette/aspect-ratio statistics, fine-grained visual archetype indexing, and reference exemplars for reproducible scientific figure generation (`topjournal-fig-workflow`).
- **Size**: `8,000` figures (`1,000 × 8` balanced disciplines).
- **Licensing**: Dual-layer audited **`CC-BY-4.0` / `CC-BY-3.0` / `CC-BY-2.0` / `CC0-1.0`** at both article-page level and per-figure caption level. See [`NOTICE.md`](NOTICE.md) for attribution, derivative-thumbnail disclosure, and takedown policy.

## Scope & Known Biases (Transparency)

1. **Open-Access Publisher Skew**: Because strictly non-OA / NC / ND publishers are excluded, the corpus leans heavily toward open-access **Springer Nature / Nature Portfolio** (`Nature Communications`, `Scientific Reports`, `Communications *`, `npj *`, `Nature`, etc.), **Copernicus EGU**, **PLOS**, and **CC-BY arXiv** preprints. Closed-access journals (*Science/AAAS*, *Cell*, *PNAS*, *NEJM*, *Lancet*, *IEEE*, *ACM*) are **not** represented.
2. **Temporal Skew**: Recent publication years (2022–2026) predominate due to API recency sorting and open-access availability.
3. **Model Scope**: Bundled Tier-2A Critic checkpoints (`critic/weights/topjournal_pixel_critic_v1.npz`, `118 KB`) operate on 48-dimensional global/edge/color image statistics and evaluate visual polish relative to this corpus + controlled defects — they do **not** memorize copyrighted pixel content and do **not** replace human peer review for statistical or scientific accuracy.

## Audit & Compliance Cleanup History

- **Initial `v0.4-corpus` (8,000 rows)** adversarial copyright audit identified:
  - ~`31` confirmed third-party restricted sub-assets (stock photos, reprinted publisher panels, `Non Commercial` / `CC-BY-SA` silhouettes, `Chicago Face Database`, proprietary satellite basemaps);
  - `189` `BioRender.com` gray-zone figures (excluded proactively because standalone dataset redistribution terms differ from journal-article publication).
- **Remediation**: `crawler/license_guard.py` was expanded to block all listed third-party/stock/map/BioRender markers; all flagged items were purged from `registry/`, live `gh-pages` thumbnails, and replaced with freshly audited native scientific figures passing the strengthened guard (`audit_dataset.py`: `0` errors).
- **Clinical/Portrait Privacy Scan**: `0` patient-photograph/facial-consent hits across all `8,000` captions.

## Citation & Modification Notice

All preview thumbnails served via GitHub Pages are resized (`<= 300×225 px`) WebP derivatives. Original figures remain linked by DOI for verification and proper author citation.
