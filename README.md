# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow` · V2.1)

[![Release v0.2-corpus](https://img.shields.io/badge/GitHub%20Release-v0.2--corpus%20(4%2C000%20CC--BY%20Figs)-0072B2)](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)
[![Colab 01 Visual Index](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)
[![Colab 02 Critic V2](https://img.shields.io/badge/Colab-02%20Critic%20V2%20Training-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/02_train_critic_and_visual_jev.ipynb)
[![Colab 03 Visual Jev 4B](https://img.shields.io/badge/Colab-03%20Visual%20Jev%204B%20Bench-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/03_visual_jev_4b_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-009E73.svg)](LICENSE)
[![Corpus License: CC-BY / CC0](https://img.shields.io/badge/Corpus-100%25%20Verified%20CC--BY%20%2F%20CC0-3C5488)](registry/dataset_stats.json)

> **Self-contained, anti-convergence scientific figure workflow & AI Agent Skill** — backed by **4,000 dual-layer audited CC-BY/CC0 top-journal figures** across 8 disciplines, an **Anti-Convergence Diversity Engine** (`6 palettes × 5 topologies × 8 encodings`), **6 curated & invented composite figure generators**, and a **local zero-account CPU Critic** (`PyMuPDF` vector OBB collision + box/bar border overflow + TTF glyph-tofu audit + `<10 ms` pure-NumPy 48-dim V2 Neural Critic), with optional **`Visual Jev 4B`** shared-prefix semantic review on GPU.

---

## Navigation

- [1. Why This Exists](#1-why-this-exists)
- [2. Six-Stage Closed-Loop Architecture](#2-six-stage-closed-loop-architecture)
- [3. Five Core Engines in Detail](#3-five-core-engines-in-detail)
  - [Engine A · 4,000 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.2-corpus`)](#engine-a--4000-cc-by-top-journal-corpus--empirical-visual-dna-v02-corpus)
  - [Engine B · Anti-Convergence & Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)](#engine-b--anti-convergence--anti-path-dependence-engine-workflowdiversity_enginepy)
  - [Engine C · 6 Curated & Invented Composite Styles (`templates/topjournal_styles.py`)](#engine-c--6-curated--invented-composite-styles-templatestopjournal_stylespy)
  - [Engine D · 3-Tier Hybrid Critic & Live `Visual Jev 4B` Benchmark (`critic/`)](#engine-d--3-tier-hybrid-critic--live-visual-jev-4b-benchmark-critic)
  - [Engine E · Closed-Loop Controller & 3-Round Battle Test (`workflow/modex_loop.py`)](#engine-e--closed-loop-controller--3-round-battle-test-workflowmodex_looppy)
- [4. Hardening & Multi-Cycle 400-Round Adversarial Audit](#4-hardening--multi-cycle-400-round-adversarial-audit)
- [5. Quickstart, CLI & Python API](#5-quickstart-cli--python-api)
- [6. Portable Self-Contained AI Agent Skill](#6-portable-self-contained-ai-agent-skill)
- [7. Repository Structure & Cloud Colab Pipeline](#7-repository-structure--cloud-colab-pipeline)
- [8. Licensing & Zero-Local-Binary Design](#8-licensing--zero-local-binary-design)

---

## 1. Why This Exists

| Common LLM Plotting Failure Mode | How `topjournal-fig-workflow` Fixes It Deterministically |
| :--- | :--- |
| **1. Sparse Toy Default Charts**<br>Default 3-bar Matplotlib plots, `DejaVu Sans` fallbacks, harsh rainbow colors, stretched oval workflow boxes. | **Empirical Top-Journal Grounding**: Anchors figures to **4,000 real CC-BY figures** (`53` journals/collections, `103` `SigLIP-SO400M` centroids) + measured discipline norms (`#FFFFFF` canvas, `62%–76%` whitespace, `0.11–0.17` saturation, `1:1` equal-aspect `#232B33` schematics). |
| **2. Visual Monoculture & Path Dependence**<br>Every figure in a manuscript collapses into the same palette, bar layout, and topology. | **Anti-Convergence Engine (`workflow/diversity_engine.py`)**: Persistent cooldown ledger (`used_styles_ledger.json`) + **MMR exemplar reranking** + encoding-to-topology coupling + **3 divergent proposals (`Option_A / B / C`)** rotating across **6 palettes × 5 topologies × 8 encodings**. |
| **3. Blind First-Draft Delivery**<br>Overlapping rotated labels, text bursting outside rounded boxes/bars, missing CJK/Unicode glyphs (`□`), clipped edges, ASCII hyphen `-` instead of `−`. | **Local Zero-Account Critic Gate**: Hard blocks delivery unless **`final_score >= 85.0`**, **`0` 2D OBB vector collisions**, **`0` box/bar border overflows**, **`0` missing/tofu glyphs**, **`0` `DejaVu` fallbacks**, and **`L2 Neural Score >= 75.0`**. |

---

## 2. Six-Stage Closed-Loop Architecture

```mermaid
flowchart LR
    S0["Stage 0: Anti-Convergence Guard<br/>Cooldown Ledger + 3 Divergent Options"] --> S1["Stage 1: Data Intake<br/>CSV / GB18030 / TSV / Excel / Parquet / Nested JSON"]
    S1 --> S2["Stage 2: Dual Retrieval<br/>4,000 CC-BY Exemplars (MMR) + Optional Templates"]
    S2 --> S3["Stage 3: Empirical Spec Lock<br/>AR, 300 DPI, Palette, Type-42 Fonts, 1:1 Aspect"]
    S3 --> S4["Stage 4: Deterministic Render<br/>Local Python -> 300 DPI PNG + Vector PDF"]
    S4 --> S5["Stage 5: Local L1+L2 Critic (+ Optional Vision)<br/>OBB + Box Overflow + Glyph Audit + 48d NumPy Net"]
    S5 -- "FAIL / WARN (< 85 or high defect)<br/>Emit actionable_fixes[]" --> S4
    S5 -- "PASS (>= 85 & 0 High Defects)" --> OUT["Publication-Ready Delivery<br/>300 DPI PNG + Type-42 Vector PDF + Audit JSON"]
```

---

## 3. Five Core Engines in Detail

### Engine A · 4,000 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.2-corpus`)

All **4,000 figures** (`500 × 8` balanced disciplines, `1,530` unique articles/DOIs, 2022–2026) pass `python -m crawler.audit_dataset` with **0 errors**. Heavy WebP shards (`448.18 MB`) and cloud checkpoints live in **[GitHub Release `v0.2-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)**.

| Discipline | Verified Figs | Release Shard (`v0.2-corpus`) | Median AR (IQR) | Median White Canvas | Multi-Panel `(a)–(f)` | Representative CC-BY Sources (`53` Journals / Collections) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`** | **500** | `shard_multidisciplinary.tar.gz` (73.28 MB) | `1.15` (`0.94–1.48`) | `67.4%` | `44.0%` | *Nature Communications* (330), *Nature* (210) |
| **`life_medicine`** | **500** | `shard_life_medicine.tar.gz` (68.49 MB) | `1.15` (`0.86–1.71`) | `68.5%` | `58.0%` | *Nature Methods* (95), *Nature Medicine* (85), *Communications Biology* (70), *PLOS Biology* (50), *Nat Genet/Neurosci/Biotech/Immunol* |
| **`ai_cs`** | **500** | `shard_ai_cs.tar.gz` (52.46 MB) | `1.75` (`1.17–2.16`) | `62.0%` | `19.0%` | arXiv AI/CS & Multimodal CC-BY (210), *npj Digital Medicine* (120), *Nature Machine Intelligence* (97), *Nature Computational Science* (73) |
| **`physics_astronomy`** | **500** | `shard_physics_astronomy.tar.gz` (45.47 MB) | `1.45` (`1.09–2.05`) | `69.3%` | `42.8%` | *Nature Physics* (164), *Communications Physics* (120), *Nature Astronomy* (60), *Nature Photonics* (60), *npj Quantum Information* (40) |
| **`chemistry_materials`** | **500** | `shard_chemistry_materials.tar.gz` (51.46 MB) | `1.38` (`1.04–1.89`) | `72.2%` | `30.2%` | *Communications Materials* (105), *Communications Chemistry* (100), *npj Computational Materials* (85), *Nature Chemistry* (67), *Nat Mater/Catal/Synth* |
| **`earth_climate`** | **500** | `shard_earth_climate.tar.gz` (63.02 MB) | `1.36` (`1.01–1.87`) | `67.6%` | `28.7%` | *Communications Earth & Environment* (135), *Nat Clim Change/Geosci/Ecol Evol*, *npj Clim Atmos Sci*, Copernicus EGU *ACP/ESSD/HESS/GMD/BG* (150) |
| **`engineering_agriculture`** | **500** | `shard_engineering_agriculture.tar.gz` (55.22 MB) | `1.36` (`1.04–1.79`) | `64.5%` | `32.5%` | *Communications Engineering* (150), *Nature Energy* (80), *Nat Electron/Food/Sustain/Water*, *npj Clean Water/Sustain Agric* |
| **`econ_social`** | **500** | `shard_econ_social.tar.gz` (38.78 MB) | `1.48` (`1.11–1.93`) | `76.1%` | `14.5%` | *Nature Human Behaviour* (123), *Communications Psychology* (118), *Humanities & Social Sciences Communications* (110), *Nature Cities* (69), arXiv Econ/Stat |
| **Total** | **4,000** | **448.18 MB (8 shards) + GPU Models** | **`1.38` mean** | **`99.2%–100%` white bg** | **`1,530` unique DOIs** | **`CC-BY-4.0`: 3,989 · `CC-BY-3.0`: 3 · `CC-BY-2.0`: 3 · `CC0-1.0`: 5** |

- **Archetype Coverage (`v0.2-corpus`)**: `architecture_workflow` (**1,099**), `distribution_violin_box` (**913**), `spectra_phase_3d` (**440**), `scatter_regression` (**419**), `network_graph_sankey` (**394**), `microscopy_imaging` (**354**), `omics_volcano_umap` (**298**), `timeseries_trajectory` (**294**), `heatmap_matrix` (**222**), `survival_forest_clinical` (**117**), `bar_grouped_stacked` (**111**), `geospatial_map` (**111**), `ternary_contour_phase` (**74**), `radar_polar_circos` (**42**).
- **Corpus Retrieval Join**: `retrieve_exemplars.py` loads all **4,000** rows from `figures_metadata.parquet` left-joined with `SigLIP-SO400M` labels and all **103 canonical centroids**, and includes a built-in bilingual CJK-to-English scientific query expansion table so both English and Chinese prompts retrieve relevant exemplars cleanly.

![Top-Journal CC-BY Corpus Contact Sheet](docs/samples/corpus_contact_sheet.jpg)

![Empirical Archetypes Across 8 Disciplines](docs/samples/discipline_archetype_heatmap.png)

---

### Engine B · Anti-Convergence & Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)

Combines **Maximal Marginal Relevance (MMR, $\lambda = 0.65$)** exemplar reranking, a persistent project ledger (`used_styles_ledger.json`), weighted word-boundary intent scoring (fixing substring traps like `"ci"` inside `"scientific"`), strong cooldown penalties (`-6.5` immediate repeat / `-3.4` 3-figure window), and explicit **encoding-to-topology coupling** (e.g., `stage_architecture_1to1` pairs with `wide_1x3_stage_strip`, never square `AR = 1.08`).

| Palette ID | Style & Best-Fit Disciplines | Primary Accents (Hex) | Semantic Pastel Fills (Hex) |
| :--- | :--- | :--- | :--- |
| **`okabe_ito_classic`** | Clean High-Contrast (`multidisciplinary`, `engineering_agriculture`, `ai_cs`) | `#0072B2` `#D55E00` `#009E73` `#CC79A7` `#E69F00` `#7F7F7F` | `#C6E0F5` `#FBD9A5` `#C8EAD3` `#DDD4F0` `#F9CFCB` `#E1E6EC` |
| **`nature_npg_muted`** | Nature Portfolio Editorial (`multidisciplinary`, `life_medicine`, `chemistry_materials`) | `#3C5488` `#E64B35` `#00A087` `#4DBBD5` `#F39B7F` `#8491B4` | `#D4DCEB` `#F9D6D0` `#C8EBE4` `#D2EFF6` `#FCE4DA` `#E3E6EE` |
| **`science_aaas_crisp`** | Deep Indigo–Emerald (`physics_astronomy`, `multidisciplinary`, `chemistry_materials`) | `#3B4992` `#BB0021` `#008B45` `#631879` `#008280` `#808180` | `#D5D9EE` `#F4CFD6` `#CBE7D8` `#E1D0E8` `#CCE7E6` `#E5E6E8` |
| **`lancet_clinical_slate`** | Clinical Navy–Teal–Plum (`life_medicine`, `econ_social`) | `#00468B` `#AD002A` `#42B540` `#0099B4` `#925E9F` `#7E8C99` | `#CBDCEE` `#F2CCD5` `#D6EED6` `#CBEBF1` `#E7D9EC` `#E2E6EA` |
| **`copernicus_earth_terracotta`** | Slate–Terracotta–Sage (`earth_climate`, `engineering_agriculture`) | `#2B5C8F` `#C85A32` `#3B8E76` `#C9962E` `#7A6A9B` `#6E7B85` | `#D0DFEE` `#F3D9CE` `#D1E8E1` `#F4E8CC` `#E3DFEC` `#E2E6E9` |
| **`editorial_monochrome_accent`** | Minimalist Grayscale + Focal Accent (`econ_social`, `physics_astronomy`, `ai_cs`) | `#1A2026` `#5B6775` `#9BA7B4` `#C0392B` `#0072B2` `#CBD3DC` | `#E4E7EC` `#EDF0F4` `#F5F7FA` `#F9D5D2` `#CFE3F5` `#F0F2F5` |

- **5 Canvas Topologies**: `asymmetric_hero_sidebar` (`AR ~1.65`), `balanced_2x2_synthesis` (`AR ~1.28`), `wide_1x3_stage_strip` (`AR ~2.10`), `top_banner_bottom_split` (`AR ~1.35`), `focused_single_dense` (`AR ~1.08`).
- **8 Encoding Grammars**: `open_markers_over_raw`, `raincloud_effect_delta`, `polar_iqr_lollipop_ring` *(novel)*, `pareto_step_lollipop`, `split_dual_matrix`, `forest_waterfall_combo`, `small_multiples_ribbon`, `stage_architecture_1to1`.

---

### Engine C · 6 Curated & Invented Composite Styles (`templates/topjournal_styles.py`)

Every generator emits **both `300 DPI PNG` and editable Type-42 vector `PDF`**, automatically handles `NaN`/`Inf`, zero-variance groups, extreme scales, rotated/wrapped long labels, Linux/macOS/Windows font chains, CJK glyph promotion, and `stixsans` mathtext conversion for missing Unicode super/subscripts.

Current verified gallery audit (`python -m templates.render_styles_gallery` — **6/6 `PASS`, Mean `98.2/100`, Min `94.7/100`, all 6 `L1=100.0`, `0` collisions, `0` `DejaVu`**):

| # | Function in `templates.topjournal_styles` | Design Highlights & Use Case | Latest V2 Critic Score |
| :---: | :--- | :--- | :---: |
| **1** | `plot_raincloud_paired_delta(...)` | Half-violin KDE + raw jittered replicates + mean±SD + **800-bootstrap Gardner–Altman Δ 95% CI** panel. | **`PASS 94.7`** *(L1=100, L2=86.8)* |
| **2** | `plot_pareto_efficiency_frontier(...)` | Stepped Pareto frontier + proportional open bubbles (auto log-x for `>8×` span) + 16-candidate greedy non-overlapping label placer + efficiency lollipop rank. | **`PASS 98.8`** *(L1=100, L2=96.9)* |
| **3** | `plot_polar_dna_reference_ring(...)` *(Novel)* | Clutter-free **IQR reference band + staggered radial dot-lollipops** with auto `[0,1]` / `[0,100]` / arbitrary scaling. | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **4** | `plot_split_triangle_dual_matrix(...)` | Lower shaded correlation tiles (`−` Unicode minus) + upper `|r|`-scaled circles with `*/**/***` significance stars + `N/A` missing-pair tiles. | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **5** | `plot_nature_stage_architecture(...)` | Strict **`1:1` equal-aspect** workflow schematic, `pad=0.0` micro-rounded boxes, uniform `#232B33` borders, framed bottom legend. | **`PASS 100.0`** *(L1=100, L2=99.9)* |
| **6** | `plot_forest_waterfall_attribution(...)` | Standardized effect $\beta$ forest plot with aligned `[95% CI]` tabular column + cumulative ablation waterfall (handles inverted CIs & wide magnitudes). | **`PASS 95.7`** *(L1=100, L2=89.3)* |

![6 Curated and Invented Top-Journal Styles Gallery](docs/samples/invented_styles_gallery.jpg)

---

### Engine D · 3-Tier Hybrid Critic & Live `Visual Jev 4B` Benchmark (`critic/`)

Trained and evaluated on a **strictly DOI-disjoint & pair-disjoint 80/20 split** across **8,960 total samples** (`4,000` CC-BY figures + `4,000` 6-axis degradations + `480` same-data flawed-vs-clean Matplotlib pairs = `960` renders):

| Tier & Model | Corpus | Holdout ROC-AUC | Journal Pair | Real-MPL Pair | 7-Class Acc / F1 | Latency / Fig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier-1 · Deterministic + `PyMuPDF` Vector Linter**<br>(`critic/deterministic_audit.py`) | Zero-training rule engine | — | — | **8/8 Flawed Caught**<br>**0/8 Clean FP** | — | **~15 ms** *(Local CPU)* |
| **Tier-2A · Local 48d Pixel Critic (`v0.2`)**<br>(`topjournal_pixel_critic_v1.npz`, `118 KB`, pure NumPy) | **4,000 + 480 pairs (8,960)** | **0.9682** | **99.50%** | **100.0% (96/96)** | **90.32% / 0.8925** | **<10 ms** *(No PyTorch!)* |
| **Tier-2B · `SigLIP-SO400M` + OpenCV Fusion (`v0.2`)** | **4,000 + 480 pairs (8,960)** | **0.9870** | **99.50%** | **100.0% (96/96)** | **94.52% / 0.9425** | **~120 ms** *(GPU)* |
| **Tier-3 · Optional `Visual Jev 4B` (Zero-Shot)**<br>(`Qwen3-VL-4B-Instruct` + `visual-jev-4b-answer-sft`) | 96 held-out figs | **0.9819**<br>*(1.0000 on MPL)* | — | **100.0% (32/32)** | — | **0.450 s** *(Optional L4)* |

**Latest Tier-1 Hardening**:
- **2D Oriented Bounding Box (OBB) Collision Detection**: Uses Sutherland–Hodgman polygon intersection along `line["dir"]`, eliminating false positives on clean rotated multi-line tick labels while catching genuinely colliding rotated labels.
- **Closed Node Box & Narrow Bar Text Overflow (`box_text_overflow_count`)**: Inspects `PyMuPDF` `page.get_drawings()` (`<3 ms`) to catch labels bursting past rounded `FancyBboxPatch` borders or tall narrow pastel bars.
- **Full-Resolution Dark-Ink Contrast (`ink_p05_full`)**: Prevents 512 px bilinear downsampling from blurring crisp 0.85–1.0 pt dark strokes on large 300 DPI pastel fills into false washed-out warnings.
- **Piecewise Scale Saturation (`pixel_features.py`)**: Caps effective `log_width` / `log_height` scale above `2280 px` (preserving exact aspect ratio) to prevent OOD penalties on crisp double-column `8.0–9.0 in @ 300–450 DPI` renders.

![V2 Critic ROC, Real-Code Separation & 7-Class Confusion Matrix](docs/samples/critic_benchmark_curves_v02.png)

![Zero-Shot Visual Jev 4B 8-Question Shared-Prefix Benchmark](docs/samples/visual_jev_4b_benchmark.png)

---

### Engine E · Closed-Loop Controller & 3-Round Battle Test (`workflow/modex_loop.py`)

Running `python -m battle_test.run_battle_test` on empirical corpus summary data (`battle_test/real_discipline_dna.csv`):
- **Round 0 (Naive Default Matplotlib)**: **`53.0/100 [FAIL]`** — catches gray canvas wash, `DejaVu Sans`, colliding horizontal tick labels, clipped title, low DPI (`L2=42.7`).
- **Round 1 (Repaired Single-Row Draft)**: **`91.2/100 [PASS]`** — all 6 Tier-1 physical & PDF axes hit **`100.0/100`** (`0` collisions, `0` `DejaVu`).
- **Round 2 (Nature `2×2` Multi-Panel Synthesis + Polar DNA IQR Ring)**: **`98.0/100 [PASS]`** — all 6 Tier-1 axes **`100.0/100`**, `L2 Neural Critic` jumps from `65.2` → **`95.1/100`**.

![Modex Closed-Loop Before After](docs/samples/modex_closed_loop_before_after.jpg)

---

## 4. Hardening & Multi-Cycle 560-Round Adversarial Audit

The repository ships full reproducible stress-test harnesses in [`tests/`](tests/):
- [`tests/stress_audit_100.py`](tests/stress_audit_100.py) — Batches 1–4 (`R001–R120`): adverse distributions, Linux fonts, CJK bilingual figures, extended templates, Critic false-positive & false-negative torture.
- [`tests/stress_audit_320.py`](tests/stress_audit_320.py) — Batches 5–8 (`R121–R320`): degenerate `N=1` inputs, Monte-Carlo fuzzing, 10 extra domain chart templates, hostile CSV/GB18030/0-byte/Inf/JSON data files, 24-figure continuous rotation, special RGBA/P/L/450 DPI/0-text PDF modes, rotated OBB collisions.
- [`tests/stress_audit_400.py`](tests/stress_audit_400.py) — Batch 9 (`R321–R400`): real-world field regressions (nested heterogeneous multi-table JSON, 4,000-row zero-warning merge, 4-figure 100.0 diversity rotation, high-pastel dark-ink contrast, ultra-HD `>2500 px` width, box & narrow-bar overflow defects) + 70 unseen multi-palette/multi-seed sweeps.
- [`tests/stress_audit_wave3.py`](tests/stress_audit_wave3.py) — Batches 10–12 (`R401–R560`): real CLI subprocesses, non-ASCII/space paths, corrupted ledger JSON, unknown disciplines, XLSX/Parquet/JSONL/TSV/semicolon CSV, standalone skill portability, exotic raster/PDF modes (`I;16`, CMYK, WebP, TIFF, corrupt PDF), 13 complex chart FP hunts, extreme template fuzz, and 50-figure mega-manuscript rotation.

```bash
python -u tests/stress_audit_400.py --batch all
python -u tests/stress_audit_wave3.py --batch all
```

| Audit Cycle | Scope | Passed Expectations | Crashes | Unexpected Tofu | Key Bugs Found & Eliminated |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cycle 0 (Baseline)** | 120 rounds (`B1–B4`) | `84 / 120` (`70.0%`) | 3 | 10 | Zero-variance/`NaN` KDE crashes, Pareto annotation collisions, Polar `[0,100]` clipping, PDF off-page blindness |
| **Cycle 2 (Discovery)** | 320 rounds (`B1–B8`) | `246 / 320` (`76.9%`) | 1 | 20 | `"ci"` substring trap in `"scientific"`, single-font PDF CJK binding, rotated AABB false collisions, `3,200`-row corpus truncation, GB18030/0-byte/`NaN`-JSON intake |
| **Cycle 3 (+Field Suite)** | 400 rounds (`B1–B9`) | `386 / 400` (`96.5%`) | 0 | 1 | Added nested multi-table JSON, `ink_p05_full`, `box_text_overflow_count`, `2280 px` scale saturation, 70 unseen multi-palette seeds; exposed `U+207B` in YaHei, Raincloud edge clip, narrow bar height cap, CJK intent ties |
| **Cycle 4/5 (Waves 1–2)** | 400 rounds (`B1–B9`) | **`400 / 400` (`100.0%`)** | **0** | **0** | `stixsans` script fallback, `Raincloud` AR & wrapped label, tall narrow bar overflow check, weighted chart-type intent, tightened `4%` rotated OBB |
| **Wave 3 Discovery** | 160 new (`B10–B12`) | `152 / 160` (`95.0%`) | 0 | 2 | Exposed corrupted ledger JSON crashes (`{}`, `null`, non-dict items), unhandled corrupt-PDF `FileDataError`, `I;16` 16-bit PNG bleaching, 100-char `(a)` title collision into `(b)` |
| **Wave 3 Verified** | **160 new (`B10–B12`)** | **`160 / 160` (`100.0%`)** | **0** | **0** | **Strict ledger dict filtering, graceful corrupt-PDF catch, `I;16`/`I`/`F` dynamic-range scaling, 2-line auto-wrapped panel titles (`560 / 560 = 100.0%` combined!)** |

---

## 5. Quickstart, CLI & Python API

```bash
git clone https://github.com/cjnlyr/topjournal-fig-workflow.git
cd topjournal-fig-workflow
pip install -r requirements.txt
```

> **Lightweight & PyTorch-Free Local Setup**: Cloning downloads **<20 MB**, and `pip install -r requirements.txt` runs the full workflow + Critic completely on CPU without PyTorch via the bundled `118 KB` bit-exact NumPy checkpoint (`critic/weights/topjournal_pixel_critic_v1.npz`).

```bash
# 1. Plan figure with anti-convergence rotation & real exemplar retrieval
python -m workflow.modex_loop plan \
  --data battle_test/real_discipline_dna.csv \
  --query "multi-panel accuracy vs latency Pareto frontier and ablation waterfall" \
  --discipline ai_cs \
  --layout double_col \
  --record-ledger \
  --out figure_spec.json

# 2. Render & gate any PNG + vector PDF locally (<60 ms CPU)
python -m workflow.modex_loop run \
  --script my_plot.py \
  --image my_plot.png \
  --pdf my_plot.pdf \
  --discipline multidisciplinary \
  --report-out critic_report.json

# 3. Standalone Critic audit
python -m critic.score_figure path/to/figure.png --pdf path/to/figure.pdf --discipline life_medicine --json
```

---

## 6. Portable Self-Contained AI Agent Skill

[`skill/topjournal-figure-workflow/`](skill/topjournal-figure-workflow/) follows the standard `SKILL.md` format, written in **pure English** with **zero external account requirements** and **3 runnable synthetic-data examples**:

```bash
cp -r skill/topjournal-figure-workflow ~/.agents/skills/topjournal-figure-workflow
```

- [`SKILL.md`](skill/topjournal-figure-workflow/SKILL.md) — 6-stage self-contained workflow & hard Critic pass gate;
- [`references/discipline_style_guide.md`](skill/topjournal-figure-workflow/references/discipline_style_guide.md) — Quantitative AR, whitespace, saturation, and archetype norms across 8 disciplines (`v0.2-corpus`, `4,000` figures);
- [`references/critic_rubric.md`](skill/topjournal-figure-workflow/references/critic_rubric.md) — Deterministic + local Neural + optional vision-model review checklist;
- [`scripts/retrieve_exemplars.py`](skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py) — Full 4,000-row left-joined exemplar retriever with bilingual query expansion;
- [`examples/`](skill/topjournal-figure-workflow/examples/) — 3 runnable **synthetic-data** demonstration scripts + rendered PNG/PDF outputs:
  - [`01_raincloud_paired_delta.py`](skill/topjournal-figure-workflow/examples/01_raincloud_paired_delta.py) (`PASS 98.9/100`)
  - [`02_polar_dna_ring.py`](skill/topjournal-figure-workflow/examples/02_polar_dna_ring.py) (`PASS 99.8/100`)
  - [`03_stage_architecture.py`](skill/topjournal-figure-workflow/examples/03_stage_architecture.py) (`PASS 100.0/100`)

---

## 7. Repository Structure & Cloud Colab Pipeline

```text
topjournal-fig-workflow/
├── colab/
│   ├── 01_visual_index_and_skill_distill.ipynb   # SigLIP-SO400M-384 indexing, 103 centroids & MultiTaskNet
│   ├── 02_train_critic_and_visual_jev.ipynb      # V2 Tier-2A/2B training (multi-scale 7.2-9.0 in positives)
│   └── 03_visual_jev_4b_benchmark.ipynb          # Optional standalone L4 Visual Jev 4B 8-Q benchmark
├── crawler/                                      # CC-BY/CC0 harvesters, dual-layer license guard & auditor
├── critic/
│   ├── deterministic_audit.py                    # OBB collisions, box/bar overflow, glyph tofu, ink_p05_full
│   ├── pixel_features.py                         # 48-dim OpenCV features w/ full-res ink & scale saturation
│   ├── defect_generator.py                       # 6-axis controlled degradation generator
│   ├── paired_matplotlib_generator.py            # Same-data flawed-vs-clean Matplotlib pair generator
│   ├── score_figure.py                           # Unified CPU Critic CLI & API (NumPy exact + optional PyTorch)
│   └── weights/                                  # Bundled 118 KB .npz + 129 KB .pt V2 Critic checkpoints
├── templates/
│   ├── topjournal_styles.py                      # 6 hardened composite figure builders (300 DPI PNG + PDF)
│   └── render_styles_gallery.py                  # Automated render + Critic verification gallery
├── workflow/
│   ├── diversity_engine.py                       # 6-palette x 5-topology x 8-encoding + MMR + ledger
│   ├── template_matcher.py                       # Optional local template bridge (SCIENTIFIC_FIGURES_ROOT)
│   └── modex_loop.py                             # Resilient data intake (incl. nested JSON) + plan/run CLI
├── battle_test/                                  # Reproducible 3-round real-data battle test
├── tests/                                        # 560-round (12-batch) multi-cycle adversarial suite
├── registry/                                     # Metadata Parquet/JSONL, stats, DNA & evaluation reports
└── skill/topjournal-figure-workflow/             # Portable English-only Skill + references + 3 runnable examples
```

> **Optional Colab Runtime Note**: Google Colab pre-installs an older `torchao==0.10.0` incompatible with `peft==0.21.0`. Notebooks `02` and `03` automatically run `pip uninstall -y torchao` and pin `transformers==5.17.0` + `peft==0.21.0` on Cell 1.

---

## 8. Licensing & Zero-Local-Binary Design

1. **Code License**: All Python source code, notebooks, templates, Critic models, tests, and Skill files are released under the **[MIT License](LICENSE)**.
2. **Corpus Dual-Layer Open-License Guard (`crawler/license_guard.py` + `crawler/audit_dataset.py`)**: All **4,000** figures in `v0.2-corpus` are audited at both article-XML/HTML and figure-caption level, admitting strictly **`CC-BY-4.0` (3,989)**, **`CC-BY-3.0` (3)**, **`CC-BY-2.0` (3)**, and **`CC0-1.0` (5)** with full per-figure attribution preserved in `registry/figures_metadata.parquet` / `.jsonl`.
3. **Zero Local Big-Binary Footprint**: Raw image shards (`.raw_cache/`) are git-ignored and hosted exclusively on GitHub Releases, keeping clones lightweight and fast.
