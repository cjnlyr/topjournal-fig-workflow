# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow` · V4.0)

[![Release v0.3-corpus](https://img.shields.io/badge/GitHub%20Release-v0.3--corpus%20(5%2C600%20CC--BY%20Figs)-0072B2)](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.3-corpus)
[![Cross-Platform CI](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml/badge.svg)](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml)
[![Colab 01 Visual Index](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)
[![Colab 04 Critic V3](https://img.shields.io/badge/Colab-04%20Critic%20V3%20Multi--Scale-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/04_retrain_critic_v3_multiscale.ipynb)
[![Colab 03 Visual Jev 4B](https://img.shields.io/badge/Colab-03%20Visual%20Jev%204B%20Bench-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/03_visual_jev_4b_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-009E73.svg)](LICENSE)
[![Corpus License: CC-BY / CC0](https://img.shields.io/badge/Corpus-100%25%20Verified%20CC--BY%20%2F%20CC0-3C5488)](registry/dataset_stats.json)

> **Self-contained, anti-convergence scientific figure workflow & AI Agent Skill** — backed by **5,600 dual-layer audited CC-BY/CC0 top-journal figures** across 8 disciplines (100% indexed via `SigLIP-SO400M-384` into **`31/32` fine-grained archetypes & `192` fine centroids**), an **Anti-Convergence Diversity Engine** (`6 palettes × 5 topologies × 8 encodings`), **18 built-in pure-Python figure templates** (`6` core composites + `12` V4.0 domain templates, plus optional **OriginPro UTF-8-SIG handoff export**), and a **local zero-account CPU Critic** (`PyMuPDF` vector OBB collision + box/bar border overflow + TTF glyph-tofu audit + `<10 ms` pure-NumPy 48-dim **V3 Multi-Scale** Neural Critic).

---

## Navigation

- [1. Why This Exists](#1-why-this-exists)
- [2. Six-Stage Closed-Loop Architecture](#2-six-stage-closed-loop-architecture)
- [3. Five Core Engines in Detail](#3-five-core-engines-in-detail)
  - [Engine A · 5,600 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.3-corpus`)](#engine-a--5600-cc-by-top-journal-corpus--empirical-visual-dna-v03-corpus)
  - [Engine B · Anti-Convergence & Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)](#engine-b--anti-convergence--anti-path-dependence-engine-workflowdiversity_enginepy)
  - [Engine C · 6 Curated & Invented Composite Styles (`templates/topjournal_styles.py`)](#engine-c--6-curated--invented-composite-styles-templatestopjournal_stylespy)
  - [Engine D · 3-Tier Hybrid Critic V3 & Live `Visual Jev 4B` Benchmark (`critic/`)](#engine-d--3-tier-hybrid-critic-v3--live-visual-jev-4b-benchmark-critic)
  - [Engine E · Closed-Loop Controller & 3-Round Battle Test (`workflow/modex_loop.py`)](#engine-e--closed-loop-controller--3-round-battle-test-workflowmodex_looppy)
- [4. Hardening & Multi-Cycle 560-Round Adversarial Audit](#4-hardening--multi-cycle-560-round-adversarial-audit)
- [5. Quickstart, CLI & Python API](#5-quickstart-cli--python-api)
- [6. Portable Self-Contained AI Agent Skill](#6-portable-self-contained-ai-agent-skill)
- [7. Repository Structure & Cloud Colab Pipeline](#7-repository-structure--cloud-colab-pipeline)
- [8. Licensing & Zero-Local-Binary Design](#8-licensing--zero-local-binary-design)

---

## 1. Why This Exists

| Common LLM Plotting Failure Mode | How `topjournal-fig-workflow` Fixes It Deterministically |
| :--- | :--- |
| **1. Sparse Toy Default Charts**<br>Default 3-bar Matplotlib plots, `DejaVu Sans` fallbacks, harsh rainbow colors, stretched oval workflow boxes. | **Empirical Top-Journal Grounding**: Anchors figures to **5,600 real CC-BY figures** (`54` journals/collections, `2,212` DOIs, `110` `SigLIP-SO400M` centroids) + measured discipline norms (`#FFFFFF` canvas, `64.7%–75.5%` whitespace, `0.107–0.158` saturation, `1:1` equal-aspect `#232B33` schematics). |
| **2. Visual Monoculture & Path Dependence**<br>Every figure in a manuscript collapses into the same palette, bar layout, and topology. | **Anti-Convergence Engine (`workflow/diversity_engine.py`)**: Persistent cooldown ledger (`used_styles_ledger.json`) + **MMR exemplar reranking** + encoding-to-topology coupling + **3 divergent proposals (`Option_A / B / C`)** rotating across **6 palettes × 5 topologies × 8 encodings**. |
| **3. Blind First-Draft Delivery**<br>Overlapping rotated labels, text bursting outside rounded boxes/bars, missing CJK/Unicode glyphs (`□`), clipped edges, ASCII hyphen `-` instead of `−`. | **Local Zero-Account Critic Gate**: Hard blocks delivery unless **`final_score >= 85.0`**, **`0` 2D OBB vector collisions**, **`0` box/bar border overflows**, **`0` missing/tofu glyphs**, **`0` `DejaVu` fallbacks**, and **`L2 Neural Score >= 75.0`**. |

---

## 2. Six-Stage Closed-Loop Architecture

```mermaid
flowchart LR
    S0["Stage 0: Anti-Convergence Guard<br/>Cooldown Ledger + 3 Divergent Options"] --> S1["Stage 1: Data Intake<br/>CSV / GB18030 / TSV / Excel / Parquet / Nested JSON"]
    S1 --> S2["Stage 2: Dual Retrieval<br/>5,600 CC-BY Exemplars (MMR) + Optional Templates"]
    S2 --> S3["Stage 3: Empirical Spec Lock<br/>AR, 300 DPI, Palette, Type-42 Fonts, 1:1 Aspect"]
    S3 --> S4["Stage 4: Deterministic Render<br/>Local Python -> 300 DPI PNG + Vector PDF"]
    S4 --> S5["Stage 5: Local L1+L2 V3 Critic (+ Optional Vision)<br/>OBB + Box Overflow + Glyph Audit + 48d NumPy Net"]
    S5 -- "FAIL / WARN (< 85 or high defect)<br/>Emit actionable_fixes[]" --> S4
    S5 -- "PASS (>= 85 & 0 High Defects)" --> OUT["Publication-Ready Delivery<br/>300 DPI PNG + Type-42 Vector PDF + Audit JSON"]
```

---

## 3. Five Core Engines in Detail

### Engine A · 5,600 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.3-corpus`)

All **5,600 figures** (`700 × 8` balanced disciplines, `2,212` unique articles/DOIs, 2022–2026) pass `python -m crawler.audit_dataset` with **0 errors**. All 8 WebP shards (`639.51 MB`) and V3 GPU checkpoints/indices (`13` total assets) live in **[GitHub Release `v0.3-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.3-corpus)**.

| Discipline | Verified Figs | Release Shard (`v0.3-corpus`) | Median AR (IQR) | Median White Canvas | Multi-Panel `(a)–(f)` | Representative CC-BY Sources (`54` Journals / Collections) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`** | **700** | `shard_multidisciplinary.tar.gz` (105.04 MB) | `1.11` (`0.90–1.47`) | `65.5%` | `31.0%` | *Nature Communications* (560), *Nature* (255) |
| **`life_medicine`** | **700** | `shard_life_medicine.tar.gz` (99.62 MB) | `1.07` (`0.83–1.53`) | `67.7%` | **`53.7%`** | *Nature Methods* (160), *Nature Medicine* (150), *Communications Biology* (140), *PLOS Biology* (50), *Nat Genet/Neurosci/Biotech/Immunol* |
| **`ai_cs`** | **700** | `shard_ai_cs.tar.gz` (73.77 MB) | **`1.50`** (`1.00–2.03`) | `66.2%` | `28.7%` | arXiv AI/CS & Multimodal CC-BY (210), *npj Digital Medicine* (190), *Nature Machine Intelligence* (157), *Nature Computational Science* (128), *Scientific Data* (15) |
| **`physics_astronomy`** | **700** | `shard_physics_astronomy.tar.gz` (66.53 MB) | `1.45` (`1.11–1.98`) | `68.0%` | `24.9%` | *Communications Physics* (245), *Nature Physics* (164), *Nature Astronomy* (60), *Nature Photonics* (60), *npj Quantum Information* (40) |
| **`chemistry_materials`** | **700** | `shard_chemistry_materials.tar.gz` (71.67 MB) | `1.39` (`1.05–1.91`) | `69.5%` | `17.6%` | *Communications Chemistry* (175), *Communications Materials* (165), *npj Computational Materials* (150), *Nature Chemistry* (67), *Nat Mater/Catal/Synth* |
| **`earth_climate`** | **700** | `shard_earth_climate.tar.gz` (89.54 MB) | `1.33` (`1.00–1.79`) | `65.6%` | `18.3%` | *Communications Earth & Environment* (290), *npj Clim Atmos Sci* (100), *Nat Clim Change/Geosci/Ecol Evol*, Copernicus EGU *ACP/ESSD/HESS/GMD/BG* (150) |
| **`engineering_agriculture`** | **700** | `shard_engineering_agriculture.tar.gz` (77.58 MB) | `1.36` (`1.02–1.83`) | `64.7%` | `22.4%` | *Communications Engineering* (305), *Nature Food* (95), *Nature Energy* (80), *Nat Electron/Sustain/Water*, *npj Clean Water/Sustain Agric* |
| **`econ_social`** | **700** | `shard_econ_social.tar.gz` (55.76 MB) | `1.40` (`1.05–1.88`) | **`75.5%`** | `16.4%` | *Communications Psychology* (253), *Nature Human Behaviour* (183), *HSSC* (115), *Nature Cities* (69), arXiv Econ/Social (80) |
| **Total** | **5,600** | **639.51 MB (8 shards) + 5 V3 Model Assets** | **`1.33` mean** | **`99.3%–100%` light/white bg** | **`2,212` unique DOIs** | **`CC-BY-4.0`: 5,585 · `CC-BY-3.0`: 7 · `CC-BY-2.0`: 3 · `CC0-1.0`: 5** |

- **Heuristic Chart Coverage (`v0.3-corpus`)**: `architecture_workflow` (**1,800**), `distribution_violin_box` (**1,479**), `scatter_regression` (**743**), `spectra_phase_3d` (**625**), `network_graph_sankey` (**615**), `microscopy_imaging` (**513**), `timeseries_trajectory` (**468**), `omics_volcano_umap` (**404**), `heatmap_matrix` (**357**), `survival_forest_clinical` (**202**), `bar_grouped_stacked` (**171**), `geospatial_map` (**150**), `ternary_contour_phase` (**128**), `radar_polar_circos` (**90**).
- **100% Fine-Grained Visual Index, Interactive HTML Explorer & Categorized Template Library (`corpus_library/`, V4.0)**: `enriched_metadata.parquet`, `discipline_visual_dna.json`, `corpus_library/template_registry.json`, and `visual_index_so400m_v0.3-corpus.npz` (`(5600, 1152)` float16) classify **all 5,600 / 5,600** figures across **`31/32` active fine-grained archetypes** (`4,053` `seed_caption_siglip` + `1,547` `siglip_prototype`, **`192` fine canonical centroids** alongside **`110` coarse centroids**) and map every archetype to one of **`18` built-in Python templates**. Open **[`corpus_library/index.html`](corpus_library/index.html)** locally in any browser (zero-build, offline, no CDN) to inspect the **7-step indexing pipeline**, filter interactively, and copy exact `--ids` / `--ids-file` pull commands:
  ```bash
  python -m corpus_library.fetch_library --list
  python -m corpus_library.fetch_library --template plot_kaplan_meier_survival --limit 15 --out corpus_library/downloaded
  python -m corpus_library.fetch_library --fine-archetype spectra_xrd_ftir_waveform --discipline chemistry_materials --limit 20 --out corpus_library/downloaded
  python -m corpus_library.fetch_library --fine-canonical-only --out corpus_library/downloaded
  ```

> **Scope & Limitations (Transparency)**: Because every figure in `v0.3-corpus` must carry a verified open `CC-BY` / `CC0` license, the corpus is skewed toward open-access Nature Portfolio, Springer Nature, Copernicus EGU, PLOS, and CC-BY arXiv papers (*Nature Communications* = 10%, 2026 = 35.6%) and does not include closed-access journals (*Science/AAAS*, *Cell*, *PNAS*, *NEJM*, *Lancet*, *IEEE*, *ACM*). Likewise, Tier-2A/2B scores reflect visual quality against corpus distributions and synthetic/scripted degradations — they do **not** replace human peer review for scientific correctness (axis zero-baseline integrity, dual-axis bias, SD vs. SEM labeling, or statistical validity).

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

Current verified gallery audit (`python -m templates.render_styles_gallery` — **6/6 `PASS`, Mean `99.1/100`, Min `94.4/100`, all 6 `L1=100.0`, `0` collisions, `0` `DejaVu`**):

| # | Function in `templates.topjournal_styles` | Design Highlights & Use Case | Latest V3 Critic Score |
| :---: | :--- | :--- | :---: |
| **1** | `plot_raincloud_paired_delta(...)` | Half-violin KDE + raw jittered replicates + mean±SD + **800-bootstrap Gardner–Altman Δ 95% CI** panel. | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **2** | `plot_pareto_efficiency_frontier(...)` | Stepped Pareto frontier + proportional open bubbles (auto log-x for `>8×` span) + 16-candidate greedy non-overlapping label placer + efficiency lollipop rank. | **`PASS 100.0`** *(L1=100, L2=99.9)* |
| **3** | `plot_polar_dna_reference_ring(...)` *(Novel)* | Clutter-free **IQR reference band + staggered radial dot-lollipops** with auto `[0,1]` / `[0,100]` / arbitrary scaling. | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **4** | `plot_split_triangle_dual_matrix(...)` | Lower shaded correlation tiles (`−` Unicode minus) + upper `|r|`-scaled circles with `*/**/***` significance stars + `N/A` missing-pair tiles (`N = 5,600` live). | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **5** | `plot_nature_stage_architecture(...)` | Strict **`1:1` equal-aspect** workflow schematic, `pad=0.0` micro-rounded boxes, uniform `#232B33` borders, framed bottom legend. | **`PASS 100.0`** *(L1=100, L2=100.0)* |
| **6** | `plot_forest_waterfall_attribution(...)` | Standardized effect $\beta$ forest plot with aligned `[95% CI]` tabular column + cumulative ablation waterfall (handles inverted CIs & wide magnitudes). | **`PASS 94.4`** *(L1=100, L2=85.9)* |

![6 Curated and Invented Top-Journal Styles Gallery](docs/samples/invented_styles_gallery.jpg)

#### V4.0 Extended Library: 12 New Domain Templates (`templates/extended_templates.py` — **18 Built-In Total**)

All 12 new templates pass `python -m templates.render_v4_gallery` (**12/12 `PASS`, Mean `99.1/100`, `0` collisions, `0` box overflows, `0` `DejaVu`**):

| # | Function in `templates.extended_templates` | Target Fine Archetype & Highlights | Latest V3 Critic Score |
| :---: | :--- | :--- | :---: |
| **7** | `plot_kaplan_meier_survival(...)` | Kaplan–Meier step survival curves + Greenwood 95% CI ribbons + censored ticks + aligned at-risk table. | **`PASS 100.0`** |
| **8** | `plot_clustered_heatmap_annotated(...)` | Hierarchically clustered z-score heatmap with row/column dendrograms + group annotation strip. | **`PASS 100.0`** |
| **9** | `plot_volcano_differential(...)` | Differential volcano plot with threshold crosshairs, counts, and greedy non-overlapping top-hit callouts. | **`PASS 100.0`** |
| **10** | `plot_umap_embedding_density(...)` | 2D UMAP/t-SNE manifold scatter with soft KDE density contours, centroid labels & cluster composition bar. | **`PASS 99.9`** |
| **11** | `plot_event_study_did(...)` | Difference-in-differences / event-study dynamic ATT curve with pre-trend shading & 95% CI bars. | **`PASS 100.0`** |
| **12** | `plot_roc_pr_calibration(...)` | 3-panel clinical/ML benchmark: ROC (AUC) + Precision–Recall (AP) + Calibration reliability (Brier). | **`PASS 99.8`** |
| **13** | `plot_sankey_alluvial_flow(...)` | Pure-Matplotlib multi-stage Bezier alluvial / Sankey flow diagram (zero Graphviz/Plotly binary deps). | **`PASS 91.2`** *(L1=100, L2 AR-guard)* |
| **14** | `plot_ternary_phase_simplex(...)` | Equilateral ternary catalyst / phase simplex scatter with normalized axes & colorbar. | **`PASS 98.8`** |
| **15** | `plot_ridgeline_joyplot(...)` | Stacked KDE ridgeline joyplot with NaN/zero-variance guards, median ticks & aligned labels. | **`PASS 100.0`** |
| **16** | `plot_timeseries_ci_ribbon(...)` | Multi-series trajectory with CI ribbons, shaded event window & inset zoom region. | **`PASS 100.0`** |
| **17** | `plot_dumbbell_slope_paired(...)` | Paired horizontal dumbbell benchmark + signed delta (`Δ`) lollipop readout strip. | **`PASS 100.0`** |
| **18** | `plot_spectra_peak_deconv(...)` | XPS/XRD/Raman/FTIR Gaussian peak deconvolution + total fit + residual panel (pure-Python Origin niche). | **`PASS 100.0`** |

![12 New V4.0 Extended Top-Journal Templates Gallery](docs/samples/v4_extended_templates_gallery.jpg)

> **Why Python Matplotlib/SciPy Core + Optional OriginPro Handoff (Not Proprietary COM)?** Commercial OriginPro COM automation is Windows-only and requires a paid license, breaking open MIT reproducibility, Linux/macOS support, and headless CI. Keeping **Python Matplotlib/SciPy** as the deterministic cross-platform core (covering Origin's peak-fitting niche via `#18 plot_spectra_peak_deconv`) while offering the optional **`workflow/origin_handoff.py`** exporter (`UTF-8-SIG CSV` + `origin_style_guide.json` palette/axis specs) gives global researchers both reproducible automation and seamless manual GUI polish in OriginPro. *(R/`ggplot2` recipes are a natural community-friendly future extension.)*

---

### Engine D · 3-Tier Hybrid Critic V3 & Live `Visual Jev 4B` Benchmark (`critic/`)

Upgraded on **Google Colab Pro+ NVIDIA L4 (`1.47` compute units)** using a **strictly DOI-disjoint & pair-disjoint 80/20 split** across **12,800 total samples** (`5,600` CC-BY figures + `5,600` 6-axis degradations + `640` **symmetric dual-scale** Matplotlib pairs + `160` **native 300-DPI width-matched wide pairs** at `2,280–2,760 px`):

| Tier & Model | Corpus | Holdout ROC-AUC | Journal Pair | Real-MPL Pair | Wide 300-DPI Pair | 7-Class Acc / F1 | Latency / Fig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier-1 · Deterministic + `PyMuPDF` Vector Linter**<br>(`critic/deterministic_audit.py`) | Zero-training rule engine | — | — | **8/8 Flawed Caught**<br>**0/8 Clean FP** | — | — | **~15 ms** *(Local CPU)* |
| **Tier-2A · Local 48d Pixel Critic (`v0.3` V3)**<br>(`topjournal_pixel_critic_v1.npz`, `118 KB`, pure NumPy) | **5,600 + 800 pairs (12,800)** | **0.9718**<br>*(+0.0036 vs V2)* | **98.59%** | **100.0%** | **100.0%**<br>*(`100.0` vs `43.7`)* | **91.92% / 0.9097**<br>*(+1.72% F1 vs V2)* | **<10 ms** *(No PyTorch!)* |
| **Tier-2B · `SigLIP-SO400M` + OpenCV Fusion (`v0.3` V3)** | **5,600 + 800 pairs (12,800)** | **0.9879**<br>*(+0.0009 vs V2)* | **99.38%** | **100.0%** | **100.0%**<br>*(`100.0` vs `45.3`)* | **96.06% / 0.9587**<br>*(+1.62% F1 vs V2)* | **~120 ms** *(GPU)* |
| **Tier-3 · Optional `Visual Jev 4B` (Zero-Shot)**<br>(`Qwen3-VL-4B-Instruct` + `visual-jev-4b-answer-sft`) | 96 held-out figs (`v0.2`) | **0.9819**<br>*(1.0000 on MPL)* | — | **100.0% (32/32)** | — | — | **0.450 s** *(Optional L4)* |

**Verified Local V2 → V3 Un-Guarded Raw L2 A/B Proof** (no score floor, no safety mask):
- `2241×1077` clean wide (`ai_cs`): V2 `95.3` *(false `aspect_stretched_distortion`)* → **V3 `100.0` (`clean_publication`)**; flawed twin: **V3 `47.5` (`canvas_tinted_or_dark`)**.
- `2640×1521` clean wide (`multidisciplinary`): V2 `83.5` *(false `aspect_stretched_distortion`)* → **V3 `100.0` (`clean_publication`)**; flawed twin: **V3 `53.1` (`canvas_tinted_or_dark`)**.
- `2940×1380` clean wide (`ai_cs`): V2 `77.6` *(false `aspect_stretched_distortion`)* → **V3 `100.0` (`clean_publication`)**; flawed twin: **V3 `50.0` (`canvas_tinted_or_dark`)**.
- `2280×1095` stretched oval schematic: **V3 `40.2` (`aspect_stretched_distortion`, `p = 0.9922`, `p_clean = 0.0009`)** — zero width shortcut!
- Pure-NumPy `.npz` vs PyTorch `.pt` parity: **`max_diff = 1.506e-05`** (`< 1e-4` gate).

![V3 Multi-Scale Critic ROC, Wide-300-DPI Separation & 7-Class Recall](docs/samples/critic_benchmark_curves_v03.png)

![Zero-Shot Visual Jev 4B 8-Question Shared-Prefix Benchmark](docs/samples/visual_jev_4b_benchmark.png)

---

### Engine E · Closed-Loop Controller & 3-Round Battle Test (`workflow/modex_loop.py`)

Running `python -m battle_test.run_battle_test` on live `v0.3-corpus` summary data (`battle_test/real_discipline_dna.csv`, `n = 700 × 8` disciplines):
- **Round 0 (Naive Default Matplotlib)**: **`55.5/100 [FAIL]`** — catches gray canvas wash, `DejaVu Sans`, colliding horizontal tick labels, clipped title, low DPI (`L2 = 48.3`).
- **Round 1 (Repaired Single-Row Draft)**: **`91.2/100 [PASS]`** — all 6 Tier-1 physical & PDF axes hit **`100.0/100`** (`0` collisions, `0` `DejaVu`). Raw L2 was `57.0` (`aspect_stretched_distortion` at `AR = 2.08` for `multidisciplinary`), transparently flagged via `l2_floor_applied=true` (`effective=78.0`).
- **Round 2 (Nature `2×2` Multi-Panel Synthesis + Polar DNA IQR Ring)**: **`99.9/100 [PASS]`** — all 6 Tier-1 axes **`100.0/100`**, `L2 Neural Critic` jumps to **`99.8/100`** *(note: upgrading `v0.2 → v0.3` real data shifted two dots close enough to trigger a real IoA=0.181 collision in Tier-1 OBB, which we caught and resolved with leader-line labels)*.

![Modex Closed-Loop Before After](docs/samples/modex_closed_loop_before_after.jpg)

---

## 4. Hardening & Multi-Cycle 560-Round Adversarial Audit

The repository ships full reproducible stress-test harnesses in [`tests/`](tests/):
- [`tests/stress_audit_100.py`](tests/stress_audit_100.py) — Batches 1–4 (`R001–R120`): adverse distributions, Linux fonts, CJK bilingual figures, extended templates, Critic false-positive & false-negative torture.
- [`tests/stress_audit_320.py`](tests/stress_audit_320.py) — Batches 5–8 (`R121–R320`): degenerate `N=1` inputs, Monte-Carlo fuzzing, 10 extra domain chart templates, hostile CSV/GB18030/0-byte/Inf/JSON data files, 24-figure continuous rotation, special RGBA/P/L/450 DPI/0-text PDF modes, rotated OBB collisions.
- [`tests/stress_audit_400.py`](tests/stress_audit_400.py) — Batch 9 (`R321–R400`): real-world field regressions (nested heterogeneous multi-table JSON, full-corpus zero-warning merge, 4-figure 100.0 diversity rotation, high-pastel dark-ink contrast, ultra-HD `>2500 px` width, box & narrow-bar overflow defects) + 70 unseen multi-palette/multi-seed sweeps (**re-verified `80/80 PASS` on V3 weights**).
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
| **V3 Weight Full Rerun** | **All 12 (`B1–B12`)** | **`560 / 560` (`100.0%`)** | **0** | **0** | **Full `B1–B12` re-verified on V3 weights + `v0.3-corpus` (`5,600` figs); `0` regressions, `0` width shortcut (`40.2` stretched oval)** |
| **V4.0 Integration Audit** | **24 new (`V4-01..24`)** | **`24 / 24` (`100.0%`)** | **0** | **0** | **All 12 new templates + NaN/zero-var guards + CJK XPS + `cp1252` console safety + `192` fine centroids + OriginPro handoff + L2 raw/effective transparency** |

---

## 5. Quickstart, CLI & Python API

```bash
git clone https://github.com/cjnlyr/topjournal-fig-workflow.git
cd topjournal-fig-workflow
pip install -r requirements.txt
```

> **Lightweight & PyTorch-Free Local Setup**: Cloning downloads **<25 MB**, and `pip install -r requirements.txt` runs the full workflow + Critic completely on CPU without PyTorch via the bundled `118 KB` bit-exact V3 NumPy checkpoint (`critic/weights/topjournal_pixel_critic_v1.npz`).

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

- [`SKILL.md`](skill/topjournal-figure-workflow/SKILL.md) — 6-stage self-contained V3.0 workflow & hard Critic pass gate;
- [`references/discipline_style_guide.md`](skill/topjournal-figure-workflow/references/discipline_style_guide.md) — Quantitative AR, whitespace, saturation, and archetype norms across 8 disciplines (`v0.3-corpus`, `5,600` figures, 100% SigLIP-indexed);
- [`references/critic_rubric.md`](skill/topjournal-figure-workflow/references/critic_rubric.md) — Deterministic + local Neural + optional vision-model review checklist;
- [`scripts/retrieve_exemplars.py`](skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py) — Full 5,600-row left-joined exemplar retriever with bilingual query expansion (`110` canonical centroids);
- [`examples/`](skill/topjournal-figure-workflow/examples/) — 3 runnable **synthetic-data** demonstration scripts + rendered PNG/PDF outputs:
  - [`01_raincloud_paired_delta.py`](skill/topjournal-figure-workflow/examples/01_raincloud_paired_delta.py) (**`PASS 100.0/100`** on V3)
  - [`02_polar_dna_ring.py`](skill/topjournal-figure-workflow/examples/02_polar_dna_ring.py) (**`PASS 100.0/100`** on V3)
  - [`03_stage_architecture.py`](skill/topjournal-figure-workflow/examples/03_stage_architecture.py) (**`PASS 100.0/100`** on V3)

---

## 7. Repository Structure & Cloud Colab Pipeline

```text
topjournal-fig-workflow/
├── colab/
│   ├── 01_visual_index_and_skill_distill.ipynb   # Original v0.1 SigLIP-SO400M indexing & MultiTaskNet
│   ├── 02_train_critic_and_visual_jev.ipynb      # V2 Tier-2A/2B training (v0.2-corpus)
│   ├── 03_visual_jev_4b_benchmark.ipynb          # Optional standalone L4 Visual Jev 4B 8-Q benchmark
│   └── 04_retrain_critic_v3_multiscale.ipynb     # V3 full 5,600-fig SigLIP index + leakage-free multi-scale Critics
├── corpus_library/                               # Browsable 5,600-fig V4 catalog (8 disc x 31 fine arch -> 18 templates)
│   ├── README.md                                 # Full matrix, 18-template map & quick pull commands
│   ├── template_registry.json                    # 31 fine archetypes -> 18 built-in Python template bindings
│   ├── build_fine_index.py                       # SigLIP-SO400M + caption fine-grained classifier & centroid builder
│   ├── by_discipline/                            # 8 Markdown catalogs (700 figs each)
│   ├── by_archetype/                             # 16 coarse SigLIP-SO400M visual archetype catalogs
│   ├── by_fine_archetype/                        # 31 fine-grained archetype catalogs (192 centroids)
│   ├── by_template/                              # 18 built-in Python template reference catalogs
│   ├── catalog_index.json                        # Compact 5,600-record Release shard pointer index
│   ├── build_catalog.py                          # Deterministic V4 catalog generator
│   └── fetch_library.py                          # Pull WebPs by discipline/archetype/fine-archetype/template/centroid
├── crawler/                                      # CC-BY/CC0 harvesters, dual-layer license guard & auditor
├── critic/
│   ├── deterministic_audit.py                    # OBB collisions, box/bar overflow, glyph tofu, ink_p05_full
│   ├── pixel_features.py                         # 48-dim OpenCV features w/ full-res ink & 2280 px scale cap
│   ├── defect_generator.py                       # 6-axis controlled degradation generator
│   ├── paired_matplotlib_generator.py            # Same-data flawed-vs-clean Matplotlib pair generator
│   ├── score_figure.py                           # Unified CPU Critic CLI & API (NumPy exact + transparent L2 raw/effective)
│   └── weights/                                  # Bundled 118 KB .npz + 129 KB .pt V3 Critic checkpoints
├── templates/
│   ├── topjournal_styles.py                      # 6 core composite figure builders (300 DPI PNG + PDF)
│   ├── extended_templates.py                     # 12 V4.0 domain figure builders (18 total built-in)
│   ├── render_styles_gallery.py                  # Automated 6-style render + Critic verification gallery
│   └── render_v4_gallery.py                      # Automated V4 12-template render + Critic verification gallery
├── workflow/
│   ├── diversity_engine.py                       # 6-palette x 5-topology x 8-encoding + MMR + ledger
│   ├── template_matcher.py                       # Optional local template bridge (SCIENTIFIC_FIGURES_ROOT)
│   ├── origin_handoff.py                         # Optional zero-license OriginPro UTF-8-SIG CSV + style guide exporter
│   └── modex_loop.py                             # Resilient data intake (incl. nested JSON) + plan/run CLI
├── battle_test/                                  # Reproducible 3-round live v0.3-corpus battle test
├── tests/                                        # 560-round (B1-B12) + V4 24-round adversarial suites
├── registry/                                     # Metadata Parquet/JSONL, 100% enriched DNA, stats & metrics
└── skill/topjournal-figure-workflow/             # Portable English-only Skill + references + 3 runnable examples
```

> **Cache Hygiene Note**: Set `TOPJOURNAL_CACHE_DIR=/path/to/scratch` when running `crawler` scripts locally so raw downloads stay out of the repo tree.

---

## 8. Licensing & Zero-Local-Binary Design

1. **Code License**: All Python source code, notebooks, templates, Critic models, tests, and Skill files are released under the **[MIT License](LICENSE)**.
2. **Corpus Dual-Layer Open-License Guard (`crawler/license_guard.py` + `crawler/audit_dataset.py`)**: All **5,600** figures in `v0.3-corpus` are audited at both article-XML/HTML and figure-caption level, admitting strictly **`CC-BY-4.0` (5,585)**, **`CC-BY-3.0` (7)**, **`CC-BY-2.0` (3)**, and **`CC0-1.0` (5)** with full per-figure attribution preserved in `registry/figures_metadata.parquet` / `.jsonl`.
3. **Zero Local Big-Binary Footprint**: Raw image shards (`.raw_cache/`) are git-ignored and hosted exclusively on GitHub Releases (`v0.3-corpus`), keeping clones lightweight and fast.
