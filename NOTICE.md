# Third-Party Notices, CC-BY Attribution & Takedown Policy

## 1. Software vs. Corpus Licensing

- **Source code, 50 built-in Python plotting templates, multi-panel composer, Critic engines, tests, and portable Skill files**: licensed under the **[MIT License](LICENSE)**. All built-in gallery figures (`docs/samples/invented_styles_gallery.jpg`, `v4_extended_templates_gallery.jpg`, `v4b_extended_templates_gallery.jpg`, `v5_extended_templates_gallery.jpg`, `multipanel_composer_demo.jpg`) are original code rendered strictly from **synthetic demonstration data**.
- **Reference Scientific Figure Corpus (`registry/`, GitHub Releases, and preview thumbnails on GitHub Pages)**: contains only figures sourced from open-access scholarly articles verified under **`CC-BY-4.0`**, **`CC-BY-3.0`**, **`CC-BY-2.0`**, or **`CC0-1.0`**. Copyright remains with the respective original authors/publishers as credited per record.

## 2. Mandatory CC-BY-4.0 §3(a)(1)(B) Modification Notice

- **GitHub Pages preview thumbnails (`corpus_library/thumbs/`)** are **modified derivatives** of the original CC-BY/CC0 article figures: each image has been **resized to fit within `300 × 225` px and transcoded to lossy WebP (`quality=56`)** solely for fast visual browsing and selection.
- Every record links directly to its **original article DOI (`https://doi.org/...`)**, **journal**, **article title**, **year**, and **canonical Creative Commons license URL (`license_url`)** in `registry/figures_metadata.parquet`, `corpus_library/catalog_index.json`, and the live [HTML Explorer](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/).
- No endorsement by any original author, journal, or publisher is implied.

## 3. Proactive Third-Party Sub-Asset Exclusion (`crawler/license_guard.py`)

Even inside CC-BY articles, individual figures occasionally embed third-party assets (e.g., stock photography, reprinted publisher panels, proprietary satellite basemaps, restricted face databases, `CC-BY-NC`/`SA` silhouettes, or `BioRender.com` icons). `crawler/license_guard.py` and `crawler/audit_dataset.py` actively screen and exclude captions mentioning:

- `BioRender` (`created with BioRender.com`)
- Commercial/non-CC-BY stock platforms (`iStock`, `Shutterstock`, `Alamy`, `Getty Images`, `Dreamstime`, `Adobe Stock`, `123RF`, `Depositphotos`, `Freepik`, `Unsplash`, `Pexels`, `Pixabay`)
- Third-party permissions, `CC-BY-NC`/`ND`/`SA` (incl. spaced `Non Commercial`), restricted datasets (`Chicago Face Database`, `Yale Face Database`), `UK Biobank©` reproduced imagery, and publisher copyrights (`Cell Press`, `Wiley`, `Elsevier`, `AAAS`, `IEEE`, `RSC`, etc.)
- Proprietary satellite/map basemaps (`Google Earth/Maps/Satellite`, `Bing Satellite`, `CNES/Airbus`, `Maxar Technologies`, `Esri World Imagery/Topographic`)

## 4. Known Schema Limitation

`registry/figures_metadata.parquet` currently records `journal`, `publisher`, `article_title`, `year`, `doi`, `article_url`, and `license_url` for **100%** of entries. Full per-article author lists (`authors`) are not yet stored in this schema version; we recommend citing the original DOI/authors whenever adapting any visual concept, and future harvests will capture `authors` directly.

## 5. Fast Takedown / Removal Policy

If you are a copyright holder, author, or representative and believe any figure, thumbnail, or metadata record should be removed or corrected, please open an issue at:

> https://github.com/cjnlyr/topjournal-fig-workflow/issues

Include the `figure_id` or `doi` and a brief description. Flagged items will be promptly removed from the live catalog, GitHub Pages thumbnails, and subsequent corpus releases.
