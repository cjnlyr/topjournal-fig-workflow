---
name: topjournal-figure-workflow
description: >-
  Self-contained, anti-convergence scientific figure workflow (V7.0) for researchers
  and AI agents. Includes 57 pure-Python templates/paradigms (50 domain templates +
  V6.3 shape-for-box + V6.9 double-column Arial RdBu-8 paradigms + V7.0 radial chord,
  zero-inflated discrete, and 3D tensor architecture), an offline interactive Figure
  Studio (9 palettes, 6 chart types, grayscale preview, 4 exports), a pre-plot Data
  Advisor, an isolated aesthetic/De-AI/palette-audit layer (`aesthetic/`), a zero-account
  CPU Critic (PyMuPDF OBB + box-overflow + glyph linter + 118 KB NumPy V5 Clean Critic),
  and 9,082 clean CC-BY/CC0 reference figures (8,000 `v0.4-clean` locked + 1,082
  `expansion_v05_ccby.jsonl`). Use whenever planning, designing, coding, or auditing
  publication-ready scientific figures.
---

# Top-Journal Scientific Figure Workflow (Self-Contained · V7.0)

Start **lightweight (Tier 1: Templates + Local Checker)**: no PyTorch, no GPU, no API keys, and no corpus download required. Enable the offline interactive Figure Studio, isolated aesthetic/palette audit layer, multi-panel composer, or optional clean CC-BY/CC0 reference library only when needed.

7-stage closed loop:
**Anti-Convergence Guard → Data Intake & Advisor → Exemplar Retrieval (Optional) → Spec Lock → Local 300 DPI Arial Rendering → Adversarial Critic Gate → Isolated Aesthetic & Palette Audit**.

---

## Included Self-Contained Package Contents

- **57 Built-In Pure-Python Templates & Paradigms (Zero GPU, Zero Paid Licenses)**:
  - `templates/topjournal_styles.py` (`#1–#6` core composites + **9 palette definitions** incl. `MORANDI_EARTH` & `RDBU8_SLATE` / `get_rdbu8_cmap()`): raincloud+delta, Pareto, Polar DNA ring, split-triangle matrix, 1:1 stage architecture (legacy), forest+waterfall.
  - `templates/extended_templates.py` (`#7–#18` V4.0 domain): Kaplan–Meier survival, clustered heatmap, volcano, UMAP, DID event study, ROC/PR/calibration, Sankey alluvial, ternary simplex, ridgeline, time-series zoom, dumbbell slope, XPS/XRD/Raman peak deconvolution.
  - `templates/extended_templates_v4b.py` (`#19–#30` V4.1 domain): confusion matrix, radar, stacked area, Ashby bubble quadrant, UpSet, Bland–Altman, SHAP waterfall, ECDF/Q–Q, violin+beeswarm, lag CCF, phylogenetic cladogram, Taylor diagram.
  - `templates/extended_templates_v5.py` (`#31–#50` V5.0 orthogonal): GO dot plot, GWAS Manhattan, 4PL IC50, cumulative incidence, scRNA dot plot, specification curve, RDD, Lorenz/Gini, marginal effects, scaling law, attention map, loss landscape, hyperparameter grid, wind rose, stacked spectra, streamplot, ternary contour, Gantt, box+ECDF, subgroup forest.
  - `templates/shape_for_box.py` (**V6.3**): `plot_shape_for_box_architecture` — 10 semantic vector glyphs, `2×` focus zone, physical isolation barrier, planar orthogonal arrows, EN+ZH adaptive typography (anti-box-soup replacement for uniform 6-card grids).
  - `templates/v12_paradigms.py` (**V6.9**, `7.20 in` double-column `Arial`, `RdBu-8 + Slate`): `plot_2d_cross_error_envelope` (2D uncertainty crosshairs + single `Pchip` envelope), `plot_top_bar_dual_heatmap` (marginal column bars + diverging heatmap + open-circle absolute magnitude), `plot_paired_bump_heatmaps` (independently sorted heatmaps + `LineCollection` RGB cubic S-curves).
  - `templates/notion_v70_templates.py` (**V7.0**, pure `Arial`, zero non-standard Unicode dependencies): `plot_radial_chord_microforms` (borderless source-colored radial chord + 3-seed stems / shrinkage bars / artifact cards), `plot_zero_inflated_comparison` (discrete grouped bars vs. misleading smooth KDE + paired bootstrap excess), `plot_3d_tensor_architecture` (dashed swimlanes, 3D isometric `P1–P5` tensor pyramid, 1D scalar-level gate inset, pure vector Add/Gate badges, numbered YAML stage ribbon).
  - **Multi-Panel Composer (`workflow/panel_composer.py`)**: stitches 2–6 rendered panels into journal-ready `(a)–(f)` composites (`1x2`, `2x2`, `2x3`, `hero_left`).
  - **Pre-Plot Data Advisor (`workflow/data_advisor.py`)**: inspects CSV/TSV uploads (`utf-8-sig`/`gb18030`/semicolon), blocks `n < 10` bar-only plots (`SMALL_N_NO_BAR_ONLY`), warns against smooth KDE on zero-inflated discrete counts (`ZERO_INFLATED_NO_DEFAULT_KDE`), and generates recommended vs. rejected encodings + statistical disclosure checklists.
  - Optional zero-license **OriginPro UTF-8-SIG handoff export** (`workflow/origin_handoff.py`, dual-row unit header CSV + LabTalk style snippet).

- **Offline Interactive Figure Studio (`studio/`, V6.2–V6.9)**:
  - Run `python -m studio.server` (pure Python `http.server` + single offline HTML page; zero Node/Electron/PyTorch, zero `eval`/`exec`).
  - **6 chart types** (incl. `shape_for_box_arch`), **9 palettes** (incl. `morandi_earth`, `rdbu8_slate`, and `default_mpl_compare`), `89/120/183 mm` column widths, grayscale print preview, GB18030 CSV upload (`csv_b64`), real-time `critic/` + `aesthetic/` + 12-d De-AI gauges, and 4 exports (`300 DPI PNG`, `Type-42 PDF`, `SVG`, and subprocess-runnable `.py` generated via `pprint.pformat`).

- **Isolated Aesthetic, De-AI & Palette Audit Layer (`aesthetic/`, STRICTLY isolated from `critic/`)**:
  - Never modifies `critic/` weights, thresholds, or exit codes; run **after** a figure passes `critic/`.
  - `aesthetic/composition_scorer.py`, `aesthetic/rule_engine.py` (**V7.0**), & `aesthetic/score_aesthetic.py --deai --rules`: 5-axis composition score (`0–10`), 12-dim De-AI features (`aesthetic/deai_features.py`, incl. non-v2 diagnostics `compute_tab10_tint_hit()` and `compute_box_soup_metrics()`), plus deterministic rule engine (`--role`, `--journal nature|science|sciadv|cell|generic`, `--pdf`, `--script`; 3-second squint hierarchy `squint_hierarchy_ratio`, role-gated box-soup exemption on `nn_architecture`/`data_chart`, `manual` status for stranger test & AI disclosure).
  - `aesthetic/weights/aesthetic_ranker_v3.npz` (`8,172 B`, pure NumPy, `timm/vit_so400m_patch14_siglip_384`, **unit-L2 balanced `Sig+0.45*L2(DeAI18)`**, `472` items / `374` DOIs / `6` sources, `isolated_from_critic: true`): **`ALL OOF = 0.9182`**, **`REAL-ONLY = 0.8928`**, **`V66 = 0.9722`**, **`ZERO-SHOT PAIR = 14/16 (87.5%)`**, unbiased **Nested 5-Fold `0.9212 / 0.8979`** (replaces `v2` `0.8226 / 0.6886`; `v2` retained for provenance).
  - `aesthetic/palette_audit.py` (**V6.9**): Machado (2009) CVD (`deut/prot/trit` 1.0) CIE76 `ΔE`, grayscale `|ΔL*|`, and WCAG 2.1 contrast ratio auditor (`RDBU8_SLATE` passes all CVD checks; `morandi_earth` requires redundant linestyles/markers).
  - `aesthetic/taste_memory.py`: logs local approve/reject verdicts & tags to `~/.topjournal/{taste_log.jsonl, LIVING_STYLE_GUIDE.md}` (kept outside git).

- **Local Zero-Account Critic (`critic/`, 100% isolated from `aesthetic/`)**:
  - **Tier-1 (`critic/deterministic_audit.py`, ~15 ms CPU)**: `PyMuPDF` exact 2D oriented-bounding-box (OBB) vector text-collision detection, closed-box/bar text-overflow detection (`box_text_overflow_count`), TTF `cmap` missing-glyph/tofu check, `DejaVu` / `<6 pt` / ASCII minus checks, pure `#FFFFFF` canvas, full-resolution dark-ink contrast (`ink_p05_full`), and edge clipping.
  - **Tier-2A Local (`critic/weights/topjournal_pixel_critic_v1.npz`, 118 KB, <10 ms CPU, pure NumPy/SciPy)**: **V5 Clean multi-layout** 48-dim OpenCV neural critic trained strictly on the `8,000` clean `v0.4-clean` figures (`18,080` samples; **`val_auc = 0.9724`**, **`journal_pair = 98.59%`**, **`real_mpl_pair = 100.0%`**, **`wide_mpl_pair = 100.0%`**, **`defect_acc = 91.92%`**, **`defect_f1 = 0.9109`**, `max_diff = 1.821e-05`).
  - **Optional Cloud Tier-2B / Vision Review**: `topjournal_siglip_critic_v1.pt` (`SigLIP-SO400M` + OpenCV Fusion V5 Clean: **`val_auc = 0.9903`**, **`journal_pair = 99.27%`**, **`defect_acc = 96.21%`**, **`defect_f1 = 0.9601`**, Color recall **`90%`**).

- **Clean CC-BY/CC0 Reference Corpus (`9,082` combined audited figures)**:
  - **Core Locked Set (`v0.4-clean`, `8,000` exact CI-locked rows)**: `1,000 × 8` disciplines, `3,559` unique DOIs, `55` journals (`registry/figures_metadata.parquet`, `0` audit errors, `7,997/8,000` SigLIP coverage, `118` coarse / `223` fine centroids). Browse online via **GitHub Pages** (`https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/`) and pull selectively via `corpus_library/fetch_library.py` (`5,426` from `v0.3-corpus` shards + `2,574` direct OA URLs, zero 404s).
  - **Isolated Expansion (`registry/expansion_v05_ccby.jsonl`, V6.8)**: **`+1,082` rows / `1,053` unique new DOIs** (`CC-BY-4.0: 1,067`, `CC0-1.0: 15`; `PLOS 410`, `eLife 394`, `arXiv CC-BY 222`, `Springer Nature 36`, `OWID 17`, `Copernicus EGU 3`; `0` overlap with `8,000`, `2` caption-restricted PLOS rows purged by `license_guard`).

- **Runnable Examples (`examples/`)**: 3 self-contained synthetic-data scripts + PNG/PDF previews:
  - [`examples/01_raincloud_paired_delta.py`](examples/01_raincloud_paired_delta.py)
  - [`examples/02_polar_dna_ring.py`](examples/02_polar_dna_ring.py)
  - [`examples/03_stage_architecture.py`](examples/03_stage_architecture.py)

---

## Stage 0 · Anti-Convergence & Anti-Path-Dependence Guard
Prevent consecutive figures in a paper from collapsing into a single repetitive template:
1. Run `python -m workflow.modex_loop plan --record-ledger ...` so **MMR exemplar reranking** + `workflow/diversity_engine.py` (`used_styles_ledger.json`) cool down recently used palettes, topologies, encodings, and exemplar DOIs.
2. Rotate across restrained, colorblind-safe palette families (`okabe_ito_classic`, `nature_npg_muted`, `science_aaas_crisp`, `lancet_clinical_slate`, `copernicus_earth_terracotta`, `editorial_monochrome_accent`, plus `morandi_earth` and `rdbu8_slate` in Studio/templates), **5 canvas topologies**, and **8 encoding grammars**.
3. Review the **3 divergent visual options (`Option_A / B / C`)** and document why the selected encoding matches the data best.

## Stage 1 · Data Intake & Advisor (Anti-Hallucination Gate)
1. Load your real data file (`.csv` UTF-8/GB18030/semicolon/TSV, `.xlsx`, `.parquet`, `.jsonl`, or flat/nested multi-table `.json`), target column width (single-column ~89 mm / 3.5 in, double-column ~183 mm / 7.20 in), and the **single headline scientific claim**.
2. Run `workflow.data_advisor` (or upload in Studio) to catch `n < 10` bar-only traps and zero-inflated discrete count KDE pitfalls. Never fabricate points, error bars, or baselines; record `n` and uncertainty definition (SD, SEM, 95% CI, IQR).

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
- **Dimensions**: `(width_in, height_in)` matched to discipline AR & column width (`7.20 in` default double-column), `DPI >= 300`.
- **Layout Grid**: `GridSpec` rows/cols, uniform `(a)–(f)` or lowercase bold `a, b, c, d` panel labels.
- **Visual Encoding**: exact variable → channel mapping (x, y, hue, marker shape, uncertainty band, raw-point overlay); verify discrete vs. continuous distribution choices.
- **Canvas & Typography (`Arial`-first, V6.7)**:
  - Pure `#FFFFFF` canvas, CVD-checked palette (audit via `python -m aesthetic.palette_audit "#2166AC,#D6604D,#64748B"`).
  - Default western/numeric/symbol font: **`Arial`** (`− ± × ÷ ≤ ≥ ≈ ≠ α β γ θ μ σ Δ Σ % °`).
  - For mixed EN+ZH labels **without** inline `$...$` mathtext, `font.family = ["Arial", "Microsoft YaHei", ...]` embeds both `ArialMT` and `MicrosoftYaHei` per glyph with zero warnings.
  - **Gotcha**: Never mix CJK characters and inline `$...$` mathtext in the same string (triggers single-font `mathtext` `¤¤¤¤` tofu); promote the CJK font to index `0` or use Unicode symbols instead. Never use bare `Arial` for `⊕`/`⊙`/`⁻`/`∝`/`◇` — draw vector badges or set `mathtext.fontset = "stix"`.
  - Body 7–9 pt, hard floor `6.0 pt`, true Unicode minus `−`.
- **Schematic/Workflow Guard**: choose `templates/shape_for_box.py` (concept overviews, `≤ 9` nodes, anti-box-soup) or `templates/notion_v70_templates.py` (`plot_3d_tensor_architecture` for neural architectures with `P1–P5` isometric slabs & YAML stage ribbon). Lock `ax.set_aspect("equal")`, micro-rounded corners (`pad=0.0, rounding_size=0.055~0.075`), charcoal outlines (`#232B33`), and wrapped centered text strictly inside borders.

## Stage 4 · Deterministic Local Rendering
- Render programmatically in Python (`matplotlib` / `seaborn` / `templates/` / `studio/`) — never use generative image models for statistical charts or technical schematics.
- Export **both** `300+ DPI PNG` (`facecolor="#FFFFFF"`) and editable vector `PDF` (`pdf.fonttype = 42`; optional `SVG`). Check `pymupdf` `page.get_fonts()` to confirm zero `DejaVuSans` leakage.

## Stage 5 · Adversarial Critic Loop & Isolated Aesthetic Audit (Max 5 Rounds)
Never deliver the first draft directly:
```bash
# Hard compliance gate (non-zero exit code on FAIL)
python -m critic.score_figure out.png --pdf out.pdf --script plot.py --discipline <discipline>

# Optional isolated aesthetic + 12-d De-AI + box-soup diagnostics (never alters critic/)
python -m aesthetic.score_aesthetic out.png --deai

# Optional Machado (2009) CVD / grayscale |ΔL*| / WCAG 2.1 palette check
python -m aesthetic.palette_audit "#2166AC,#D6604D,#64748B" --bg "#FFFFFF"
```
- **Hard Pass Gate**: `PASS` (`final_score >= 85.0`, `high_severity_defects == 0`, `text_collision_count == 0`, `box_text_overflow_count == 0`, `missing_glyph_count == 0`, `has_dejavu_fallback == False`, `neural_overall_score >= 75.0`).
- **Round 1 (Correctness & Geometry)**: fix any OBB text collisions, box/bar overflows, missing glyphs, clipped edges, or unit/data mismatches.
- **Round 2 (Clarity & Anti-Clutter)**: strip redundant borders/legends, check `box_soup_risk` on schematics (note: bar charts/YAML chip ribbons can trigger false positives), tighten sparse panels.
- **Round 3 (Visual Inspection & Self-Check)**: inspect the rendered PNG visually, verify grayscale legibility (`|ΔL*|`) and every item in [`references/critic_rubric.md`](references/critic_rubric.md), and report how many rounds were run and what each round fixed.
- **Note**: `compute_box_soup_metrics()` and `aesthetic/` stay strictly outside `critic/` so compliance pass/fail gates are never polluted by stylistic preferences.
