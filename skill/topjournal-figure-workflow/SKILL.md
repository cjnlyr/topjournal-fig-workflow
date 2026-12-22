---
name: topjournal-figure-workflow
description: >-
  Self-contained, anti-convergence scientific figure workflow for researchers and AI
  agents. Includes 50 built-in pure-Python publication templates (6 core + 12 V4.0 +
  12 V4.1 + 20 V5.0 orthogonal domain templates), a multi-panel `(a)–(f)` composer,
  an anti-convergence rotation engine, a local zero-account CPU Critic (PyMuPDF vector
  OBB collision, box-overflow, glyph-tofu linter + <10 ms NumPy V5 Clean multi-layout Pixel
  Critic, 118 KB), and an optional 8,000-figure clean CC-BY/CC0 reference library
  (8 disciplines, 55 journals, 3,559 DOIs, 31/32 fine archetypes, 223 fine centroids,
  plus optional OriginPro UTF-8-SIG handoff). Use whenever planning, designing, coding,
  or auditing publication-ready scientific figures.
---

# Top-Journal Scientific Figure Workflow (Self-Contained · V5.0)

Start **lightweight (Tier 1: Templates + Local Checker)**: no PyTorch, no GPU, no API keys, and no corpus download required. When you want full manuscript planning or reference figures, enable the composer/rotation engine or optional CC-BY/CC0 library.

6-stage closed loop:
**Anti-Convergence Guard → Data Intake → Exemplar Retrieval (Optional) → Spec Lock → Local 300 DPI Rendering → Adversarial Critic & Self-Check**.

---

## Included Self-Contained Package Contents
- **50 Built-In Pure-Python Templates (Zero GPU, Zero Paid Licenses)**:
  - `templates/topjournal_styles.py` (`#1–#6` core composites): raincloud+delta, Pareto, Polar DNA ring, split-triangle matrix, 1:1 stage architecture, forest+waterfall.
  - `templates/extended_templates.py` (`#7–#18` V4.0 domain): Kaplan–Meier survival, clustered heatmap, volcano, UMAP, DID event study, ROC/PR/calibration, Sankey alluvial, ternary simplex, ridgeline, time-series zoom, dumbbell slope, XPS/XRD/Raman peak deconvolution.
  - `templates/extended_templates_v4b.py` (`#19–#30` V4.1 domain): confusion matrix, radar, stacked area, Ashby bubble quadrant, UpSet, Bland–Altman, SHAP waterfall, ECDF/Q–Q, violin+beeswarm, lag CCF, phylogenetic cladogram, Taylor diagram.
  - `templates/extended_templates_v5.py` (`#31–#50` V5.0 orthogonal): GO dot plot, GWAS Manhattan, 4PL IC50, cumulative incidence, scRNA dot plot, specification curve, RDD, Lorenz/Gini, marginal effects, scaling law, attention map, loss landscape, hyperparameter grid, wind rose, stacked spectra, streamplot, ternary contour, Gantt, box+ECDF, subgroup forest.
  - **Multi-Panel Composer (`workflow/panel_composer.py`)**: stitches 2–6 rendered panels into journal-ready `(a)–(f)` composites (`1x2`, `2x2`, `2x3`, `hero_left`).
  - Optional zero-license **OriginPro UTF-8-SIG handoff export** (`workflow/origin_handoff.py`).
- **Local Zero-Account Critic**:
  - **Tier-1 (`critic/deterministic_audit.py`, ~15 ms CPU)**: `PyMuPDF` exact 2D oriented-bounding-box (OBB) vector text-collision detection, closed-box/bar text-overflow detection (`box_text_overflow_count`), TTF `cmap` missing-glyph/tofu check, `DejaVu` / `<6 pt` / ASCII minus checks, pure `#FFFFFF` canvas, full-resolution dark-ink contrast (`ink_p05_full`), and edge clipping.
  - **Tier-2A Local (`critic/weights/topjournal_pixel_critic_v1.npz`, 118 KB, <10 ms CPU, pure NumPy/SciPy)**: **V5 Clean multi-layout** 48-dim OpenCV neural critic trained strictly on the **`8,000` audited clean `v0.4-clean` figures** (`18,080` samples total: `8,000` CC-BY + `8,000` 6-axis defects + `800` symmetric dual-scale Matplotlib pairs + `240` native 300-DPI width-matched wide pairs across 4 distinct layout families; `1.45×` Color loss weight): **`val_auc = 0.9724`**, **`journal_pair = 98.59%`**, **`real_mpl_pair = 100.0%`**, **`wide_mpl_pair = 100.0%`** (`100.0` clean vs `45.3` flawed), **`defect_acc = 91.92%`**, **`defect_f1 = 0.9109`**. Bit-exact NumPy export (`max_diff = 1.821e-05`); requires **zero PyTorch install**.
  - **Optional Cloud Tier-2B / Vision Review**: `topjournal_siglip_critic_v1.pt` (`SigLIP-SO400M` + OpenCV Fusion V5 Clean: **`val_auc = 0.9903`**, **`journal_pair = 99.27%`**, **`defect_acc = 96.21%`**, **`defect_f1 = 0.9601`**, Color recall **`90%`**). If a vision-capable model is available, run one extra qualitative visual review pass on the rendered PNG; otherwise rely on Tier-1 + Tier-2A + human eye check.
- **Optional 8,000 Clean CC-BY/CC0 Reference Figure Corpus (`v0.4-clean`)**: `1,000 × 8` disciplines, `3,559` unique DOIs, `55` journals/collections (`registry/figures_metadata.parquet`, `registry/enriched_metadata.parquet`, `registry/canonical_exemplars.csv`, `registry/discipline_visual_dna.json`). Purged `276` items total (`259` third-party/BioRender/stock/consent/basemap + `14` non-chart AI demo/screenshot images + `3` residual arXiv non-chart demos caught by V5.2 600-round audit) and refilled with audited native figures (`0` audit errors). Browse thumbnails online via **GitHub Pages** (`https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/`) and pull only selected items via `corpus_library/fetch_library.py` (dual-source: `5,426` surviving clean IDs from `v0.3-corpus` Release shards + `2,574` newly added `v0.4-clean` figures directly via verified OA `image_source_url`, zero 404s).
- **Fine-Grained Index (`corpus_library/`, V5.2)**: `118` coarse centroids + **`223` fine-grained `(discipline, fine_archetype)` centroids** (`0/223` low-WB non-imaging centroids; `WB >= 0.35` + `seed_caption_siglip` guard) across **`31/32` active fine archetypes** with **`7,997/8,000` (99.96%) clean SigLIP-SO400M coverage** (`6,008` `seed_caption_siglip` + `1,989` `siglip_prototype` + `3` `seed_caption_clean_refill`), registering all **`50` built-in templates** (`23` directly mapped to fine archetypes) in `corpus_library/template_registry.json`.
- **Runnable Examples (`examples/`)**: 3 self-contained scripts using clearly labeled **synthetic demonstration data** + pre-rendered sample PNG/PDF pairs:
  - [`examples/01_raincloud_paired_delta.py`](examples/01_raincloud_paired_delta.py)
  - [`examples/02_polar_dna_ring.py`](examples/02_polar_dna_ring.py)
  - [`examples/03_stage_architecture.py`](examples/03_stage_architecture.py)

---

## Stage 0 · Anti-Convergence & Anti-Path-Dependence Guard
Prevent consecutive figures in a paper from collapsing into a single repetitive template:
1. Run `python -m workflow.modex_loop plan --record-ledger ...` so **MMR exemplar reranking** + `workflow/diversity_engine.py` (`used_styles_ledger.json`) cool down recently used palettes, topologies, encodings, and exemplar DOIs.
2. Rotate across **6 restrained, colorblind-safe palette families** (`okabe_ito_classic`, `nature_npg_muted`, `science_aaas_crisp`, `lancet_clinical_slate`, `copernicus_earth_terracotta`, `editorial_monochrome_accent`), **5 canvas topologies**, and **8 encoding grammars** (with automatic encoding-to-topology coupling, e.g., `stage_architecture_1to1` → `wide_1x3_stage_strip`).
3. Review the **3 divergent visual options (`Option_A / B / C`)** and document why the selected encoding matches the data best.

## Stage 1 · Data & Claim Intake (Anti-Hallucination Gate)
1. Load your real data file (`.csv` UTF-8/GB18030/semicolon/TSV, `.xlsx`, `.parquet`, `.jsonl`, or flat/nested multi-table `.json`), target column width (single-column ~89 mm / 3.5 in, double-column ~183 mm / 7.2–7.6 in), and the **single headline scientific claim**.
2. Never fabricate points, error bars, or baselines. Record sample size (`n`) and uncertainty definition (SD, SEM, 95% CI, IQR).

## Stage 2 · Retrieve Real Top-Journal Exemplars
```bash
python -m workflow.modex_loop plan \
  --query "<chart type and scientific variables (English or Chinese)>" \
  --discipline <multidisciplinary|life_medicine|ai_cs|physics_astronomy|chemistry_materials|earth_climate|engineering_agriculture|econ_social> \
  --data path/to/data.csv \
  --layout double_col \
  --record-ledger \
  --out figure_spec.json
```
Consult [`references/discipline_style_guide.md`](references/discipline_style_guide.md) to align target **aspect ratio**, **whitespace (`64.5%–74.7%`)**, **saturation (`0.117–0.167`)**, and **multi-panel structure**.

## Stage 3 · Lock the Figure Spec (Before Coding)
- **Dimensions**: `(width_in, height_in)` matched to discipline AR & column width, `DPI >= 300`.
- **Layout Grid**: `GridSpec` rows/cols, uniform `(a)–(f)` panel labels.
- **Visual Encoding**: exact variable → channel mapping (x, y, hue, marker shape, uncertainty band, raw-point overlay).
- **Canvas & Typography**: pure `#FFFFFF` canvas, rotated colorblind-safe palette, `Arial/Helvetica/Liberation Sans` (auto-promotes a glyph-complete CJK font when non-ASCII labels are present and converts Unicode super/subscripts cleanly to `stixsans` mathtext), body 7–9 pt, hard floor 6.0 pt, true Unicode minus `−`.
- **Schematic/Workflow Guard**: `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform charcoal outlines (`#232B33`, `0.95–1.25 pt`, never colored outlines), flat semantic pastel fills, and wrapped centered text staying strictly inside box borders.

## Stage 4 · Deterministic Local Rendering
- Render programmatically in Python (`matplotlib` / `seaborn` / `templates/topjournal_styles.py`) — never use generative image models for statistical charts or technical schematics.
- Export **both** `300+ DPI PNG` (`bbox_inches="tight"`, `facecolor="#FFFFFF"`) and editable vector `PDF` (`pdf.fonttype = 42`).

## Stage 5 · Adversarial Critic Loop & Final Self-Check (Max 5 Rounds)
Never deliver the first draft directly:
```bash
python -m critic.score_figure out.png --pdf out.pdf --script plot.py --discipline <discipline>
```
*(V5.1 adds optional `--script` AST static integrity checks — non-zero bar baselines, `jet`/`rainbow` colormaps, `twinx()` dual axes, `dropna()` silent line bridges, unmarked broken axes — plus calibrated WCAG/grayscale/Machado-2009 CVD pixel checks; pass `--no-a11y` to skip.)*
- **Hard Pass Gate**: `PASS` (`final_score >= 85.0`, `high_severity_defects == 0`, `text_collision_count == 0`, `box_text_overflow_count == 0`, `missing_glyph_count == 0`, `has_dejavu_fallback == False`, `neural_overall_score >= 75.0`).
- **Round 1 (Correctness & Geometry)**: fix any OBB text collisions, box/bar overflows, missing glyphs, clipped edges, or unit/data mismatches.
- **Round 2 (Clarity & Anti-Clutter)**: strip redundant borders/legends, lower excessive saturation, tighten sparse panels.
- **Round 3 (Optional Vision Review & Self-Check)**: inspect the final PNG visually (using any available vision model; skip if none is available), compare against retrieved CC-BY exemplars, and confirm every item in [`references/critic_rubric.md`](references/critic_rubric.md).
- Report how many rounds were run and exactly what each round fixed.
