# Dataset Card — Top-Journal CC-BY Figure Corpus (`v0.4-clean`)

## Summary

- **Purpose**: Provide empirical layout/palette/aspect-ratio statistics, fine-grained visual archetype indexing, and reference exemplars for reproducible scientific figure generation (`topjournal-fig-workflow`).
- **Size**: `8,000` figures (`1,000 × 8` balanced disciplines).
- **Licensing**: Dual-layer audited **`CC-BY-4.0` / `CC-BY-3.0` / `CC-BY-2.0` / `CC0-1.0`** at both article-page level and per-figure caption level. See [`NOTICE.md`](NOTICE.md) for attribution, derivative-thumbnail disclosure, and takedown policy.

## Scope & Known Biases (Transparency)

1. **Open-Access Publisher Skew**: Because strictly non-OA / NC / ND publishers are excluded, the corpus leans heavily toward open-access **Springer Nature / Nature Portfolio** (`Nature Communications`, `Scientific Reports`, `Communications *`, `npj *`, `Nature`, etc.), **Copernicus EGU**, **PLOS**, and **CC-BY arXiv** preprints. Closed-access journals (*Science/AAAS*, *Cell*, *PNAS*, *NEJM*, *Lancet*, *IEEE*, *ACM*) are **not** represented.
2. **Temporal Skew**: Recent publication years (2022–2026) predominate due to API recency sorting and open-access availability.
3. **Model Scope**: Bundled Tier-2A Critic checkpoints (`critic/weights/topjournal_pixel_critic_v1.npz`, `118 KB`) operate on 48-dimensional global/edge/color image statistics and evaluate visual polish relative to this clean corpus + controlled defects — they do **not** memorize copyrighted pixel content and do **not** replace human peer review for statistical or scientific accuracy.

## Audit & Compliance Cleanup History

- **Initial `v0.4-corpus` (8,000 rows)** adversarial copyright audits identified and purged **`259` flagged items total** across two rounds:
  - **Pass 1–2 (`248` purged)**: ~`31` confirmed third-party restricted sub-assets (stock photos, reprinted publisher panels, `Non Commercial` / `CC-BY-SA` silhouettes, `Chicago Face Database`, proprietary satellite basemaps) + `189` `BioRender.com` gray-zone figures + manual exclusions.
  - **Pass 3 Post-Completion Re-Audit (`11` purged)**: Caught regex word-boundary (`\b`) bugs that had missed `Maxar Technologies`, `with permission from the Royal Society of Chemistry`, `Yale Face Database`, `Photo credit:` / `Illustration by` / `courtesy of` credits, and `Esri World Topographic / Powered by Esri` basemaps; fixed all regexes in `crawler/license_guard.py`, added a permanent CI zero-hit assertion, and replaced all `259` items with audited native scientific figures.
- **Pass 4 Non-Chart Photo & Centroid Quality Audit (`14` purged)**: Visual contact-sheet review of all `129` `white_bg_ratio < 0.05` thumbnails purged `13` AI-generated demo photos/art/code diffs (incl. `Chameleon stop_sign.png`) + `1` plain text box, replaced them with native scientific charts (`273` total replaced vs. initial `v0.4-corpus`), and added `WB >= 0.25` chart-classification + `WB >= 0.35` / `seed_caption_siglip` `★ Centroid` guards in `corpus_library/build_fine_index.py`.
- **V5 Clean Retraining & Full SigLIP Re-Index (`v0.4-clean`)**: Retrained both Critic tiers and regenerated `ViT-SO400M-14-SigLIP-384` embeddings strictly from the `8,000/8,000` audited clean whitelist (`0` `license_guard` hits, `0` purged items present, `118` coarse centroids, `223` fine centroids, `0/223` low-WB fine centroids). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for V5 Clean vs. V4/V3 metrics.
- **V5.2 600-Round Adversarial Audit Refill (`3` purged -> `276` total replaced)**: A fresh 600-round V5.1 adversarial sweep caught `3` residual arXiv non-chart images (`objaverse_banana.png` at `WB=0.887`, `av_lane_merged` dashcam frame, and `Emergence World` 3D town screenshot); all `3` were purged, replaced with audited native charts (`2` `npj Digital Medicine` + `1` `Communications Psychology`), verified 1:1 on live thumbnails (`8,000/8,000`), and enforced permanently in CI via `_NONCHART_ARXIV_RE` / `_NONCHART_ARXIV_SRC_RE`. Current corpus: `5,426` `v0.3-corpus` + `2,574` OA direct, `3,559` unique DOIs, `7,997/8,000` SigLIP-SO400M (`6,008` `seed_caption_siglip` + `1,989` `siglip_prototype` + `3` `seed_caption_clean_refill`).
- **Remediation**: All `273` flagged/non-chart items were purged from `registry/`, `corpus_library/`, and live `gh-pages` thumbnails (`8,000/8,000` exact 1:1 bijection verified; `audit_dataset.py`: `0` errors).
- **Clinical/Portrait Privacy Scan**: `0` patient-photograph, facial-database, or facial-consent hits across all `8,000` captions.
- **V6.8 Expansion Registry (`registry/expansion_v05_ccby.jsonl`, `1,082` new rows -> `9,082` combined)**: Added an isolated, audited metadata expansion table beyond locked `v0.4-clean` (`8,000` rows), preserving `critic/` isolation and the CI `8,000/8,000` thumbnail bijection (`audit_dataset.py`: `0` errors). Comprises `244` visually audited `v66` real figures + `838` freshly downloaded/deduplicated open-access figures across **`1,053` unique new DOIs** (`PLOS` `410`, `eLife` `394`, `arXiv CC-BY` `222`, `Springer Nature` `36`, `OWID` `17`, `Copernicus EGU` `3`; licenses: `1,067` `CC-BY-4.0` + `15` `CC0-1.0`). Zero DOI/URL/`dhash_64` overlap with `v0.4-clean` and zero internal duplicates; `2` `PLOS` rows caught by `crawler.license_guard` (`by SA` and `adapted ... by-nc` in caption) were purged immediately (`0` residual hits). Preview images are cached locally outside git (`release_download_url: null` until a future `v0.5` shard release).
- **Legacy Release Note**: `v0.3-corpus` Release tarballs remain on GitHub as historical archives; `fetch_library.py` never extracts purged IDs (strict `catalog_index.json` whitelist + dual-source direct OA fetch for newly added figures).

## Citation & Modification Notice

All preview thumbnails served via GitHub Pages are resized (`<= 300×225 px`) WebP derivatives. Original figures remain linked by DOI for verification and proper author citation.
