# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow` · V2.0)

[![Release v0.2-corpus](https://img.shields.io/badge/GitHub%20Release-v0.2--corpus%20(4%2C000%20CC--BY%20Figs)-0072B2)](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)
[![Colab 01 Visual Index](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)
[![Colab 02 Critic V2](https://img.shields.io/badge/Colab-02%20Critic%20V2%20Training-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/02_train_critic_and_visual_jev.ipynb)
[![Colab 03 Visual Jev 4B](https://img.shields.io/badge/Colab-03%20Visual%20Jev%204B%20Bench-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/03_visual_jev_4b_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-009E73.svg)](LICENSE)
[![Corpus License: CC-BY / CC0](https://img.shields.io/badge/Corpus-100%25%20Verified%20CC--BY%20%2F%20CC0-3C5488)](registry/dataset_stats.json)

> **Modex-style, anti-convergence scientific figure operating system & AI Agent Skill** — backed by **4,000 dual-layer audited CC-BY/CC0 top-journal figures** across 8 disciplines, an **Anti-Convergence Diversity Engine** (`6 palettes × 5 topologies × 8 encodings`), **6 curated & invented composite figure generators**, and a **3-Tier Hybrid Critic** (`<5 ms` `PyMuPDF` vector text-collision linter + `<40 ms` local 48-dim OpenCV Neural Critic + `0.45 s` cloud **`Visual Jev 4B`** 8-question shared-prefix semantic critic).
>
> **中文定位**：一套对标 Modex 的**反趋同顶刊科研制图工作流与通用 AI Agent Skill（V2.0）**——用 **4,000 张真顶刊实证范例检索 + 240 种版式/色板冷却轮换 + 6 大高阶与自创复合图生成器 + 三层机器审图自动闭环**，彻底解决传统 AI 画图“简陋玩具图、张张撞色同质化、文字重叠盲交草稿”三大痛点，且**本机零大图存储负担**（全部图像分卷与 GPU 权重托管于 GitHub Releases）。

---

## Navigation / 目录导航

- [1. Why This Exists (解决三大核心痛点)](#1-why-this-exists-解决三大核心痛点)
- [2. Six-Stage Modex Closed-Loop Architecture (六阶段全自动闭环架构)](#2-six-stage-modex-closed-loop-architecture-六阶段全自动闭环架构)
- [3. Five Core Engines in Detail (五大核心功能引擎详解)](#3-five-core-engines-in-detail-五大核心功能引擎详解)
  - [Engine A · 4,000 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.2-corpus`)](#engine-a--4000-cc-by-top-journal-corpus--empirical-visual-dna-v02-corpus)
  - [Engine B · Anti-Convergence & Visual Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)](#engine-b--anti-convergence--visual-anti-path-dependence-engine-workflowdiversity_enginepy)
  - [Engine C · 6 Curated & Invented Composite Styles (`templates/topjournal_styles.py`)](#engine-c--6-curated--invented-composite-styles-templatestopjournal_stylespy)
  - [Engine D · 3-Tier Hybrid Critic & Live `Visual Jev 4B` Benchmark (`critic/`)](#engine-d--3-tier-hybrid-critic--live-visual-jev-4b-benchmark-critic)
  - [Engine E · Closed-Loop Controller & Real-Data 3-Round Battle Test (`workflow/modex_loop.py`)](#engine-e--closed-loop-controller--real-data-3-round-battle-test-workflowmodex_looppy)
- [4. Quickstart, CLI & Python API Manual (快速上手与命令行/API 手册)](#4-quickstart-cli--python-api-manual-快速上手与命令行api-手册)
- [5. Installing as an AI Agent Skill (安装为通用 Agent Skill)](#5-installing-as-an-ai-agent-skill-安装为通用-agent-skill)
- [6. Repository Structure & Cloud Colab Pipeline (目录结构与云端复现说明)](#6-repository-structure--cloud-colab-pipeline-目录结构与云端复现说明)
- [7. Strict Public-Repo Licensing & Zero-Local-Binary Design (双层版权合规与零本地负担设计)](#7-strict-public-repo-licensing--zero-local-binary-design-双层版权合规与零本地负担设计)

---

## 1. Why This Exists (解决三大核心痛点)

| Common Failure Mode in LLM Plotting (传统 AI 绘图的通病) | How `topjournal-fig-workflow` Solves It Deterministically (本工作流的硬核解法) |
| :--- | :--- |
| **1. Toy Default Plots (简陋玩具图)**<br>3-bar Matplotlib defaults, `DejaVu Sans` fallback font, harsh rainbow colors, stretched oval schematic boxes. | **Empirical Top-Journal Grounding**: Anchors every figure to **4,000 real CC-BY figures** (`53` top journals, `103` `SigLIP-SO400M` centroids) + measured discipline norms (`#FFFFFF` pure white canvas, `62%–76%` whitespace, `0.11–0.17` saturation, `1:1` equal-aspect `#232B33` schematics). |
| **2. Visual Monoculture & Path Dependence (趋同与路径依赖)**<br>Every figure in a paper reuses the exact same blue/orange bar template and layout grid ("AI template face"). | **Anti-Convergence Engine (`workflow/diversity_engine.py`)**: Persistent project cooldown ledger (`used_styles_ledger.json`) + **MMR exemplar reranking** + mandatory **3 divergent proposals (`Option_A / B / C`)** rotating across **6 palettes × 5 topologies × 8 encodings** (`100.0/100` consecutive diversity score). |
| **3. Blind First-Draft Delivery (文字碰撞、盲交草稿)**<br>Overlapping tick labels, legend covering data bars, clipped axis titles, ASCII hyphen minus `-` instead of `−`. | **3-Tier Hybrid Critic Gate**: Hard blocks delivery unless **`final_score >= 85.0`**, **`0` `PyMuPDF` 2D vector text collisions (`<5 ms`)**, **`0` `DejaVu` font fallbacks**, and **`L2 Neural Score >= 75.0`**, emitting actionable repair directives per round. |

---

## 2. Six-Stage Modex Closed-Loop Architecture (六阶段全自动闭环架构)

```mermaid
flowchart LR
    S0["Stage 0: Anti-Convergence Guard<br/>Cooldown Ledger + 3 Divergent Options"] --> S1["Stage 1: Real Data Intake<br/>CSV / Excel / Parquet / JSON Profiler"]
    S1 --> S2["Stage 2: Dual Retrieval<br/>4,000 CC-BY Exemplars (MMR) + Code Templates"]
    S2 --> S3["Stage 3: Empirical Spec Lock<br/>AR, 300 DPI, Palette, Arial/Times, 1:1 Aspect"]
    S3 --> S4["Stage 4: Deterministic Render<br/>Local Python -> 300 DPI PNG + Vector PDF"]
    S4 --> S5["Stage 5: 3-Tier Hybrid Critic<br/>L1 PyMuPDF 5ms + L2 48d Net + L3 Visual Jev 4B"]
    S5 -- "FAIL / WARN (< 85 or collision > 0)<br/>Emit actionable_fixes[]" --> S4
    S5 -- "PASS (>= 85 & 0 High Defects)" --> OUT["Publication-Ready Delivery<br/>300 DPI PNG + Type-42 Vector PDF + Audit JSON"]
```

---

## 3. Five Core Engines in Detail (五大核心功能引擎详解)

### Engine A · 4,000 CC-BY Top-Journal Corpus & Empirical Visual DNA (`v0.2-corpus`)

All **4,000 figures** (`500 × 8` balanced disciplines, `1,530` unique articles/DOIs, 2022–2026) pass `python -m crawler.audit_dataset` with **0 errors**. Heavy WebP shards (`448.18 MB`) and cloud-trained checkpoints live in **[GitHub Release `v0.2-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)**.

| Discipline (八大学科) | Verified Figs | Release Shard (`v0.2-corpus`) | Empirical Median AR (IQR) | Median White Canvas | Multi-Panel `(a)–(f)` Rate | Representative CC-BY Sources (`53` Journals / Collections) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`**<br>综合顶刊 | **500** | `shard_multidisciplinary.tar.gz` (73.28 MB) | `1.15` (`0.94–1.48`) | `67.4%` | `44.0%` | *Nature Communications* (330), *Nature* (210) |
| **`life_medicine`**<br>生命科学与医学 | **500** | `shard_life_medicine.tar.gz` (68.49 MB) | `1.15` (`0.86–1.71`) | `68.5%` | `58.0%` | *Nature Methods* (95), *Nature Medicine* (85), *Communications Biology* (70), *PLOS Biology* (50), *Nat Genet/Neurosci/Biotech/Immunol* |
| **`ai_cs`**<br>人工智能与计算机 | **500** | `shard_ai_cs.tar.gz` (52.46 MB) | `1.75` (`1.17–2.16`) | `62.0%` | `19.0%` | arXiv AI/CS & Multimodal CC-BY (210), *npj Digital Medicine* (120), *Nature Machine Intelligence* (97), *Nature Computational Science* (73) |
| **`physics_astronomy`**<br>物理与天文学 | **500** | `shard_physics_astronomy.tar.gz` (45.47 MB) | `1.45` (`1.07–2.02`) | `69.3%` | `43.0%` | *Nature Physics* (164), *Communications Physics* (120), *Nature Astronomy* (60), *Nature Photonics* (60), *npj Quantum Information* (40) |
| **`chemistry_materials`**<br>化学与材料科学 | **500** | `shard_chemistry_materials.tar.gz` (51.46 MB) | `1.38` (`1.04–1.88`) | `72.2%` | `30.2%` | *Communications Materials* (105), *Communications Chemistry* (100), *npj Computational Materials* (85), *Nature Chemistry* (67), *Nat Mater/Catal/Synth* |
| **`earth_climate`**<br>地球、气候与环境 | **500** | `shard_earth_climate.tar.gz` (63.02 MB) | `1.36` (`1.02–1.88`) | `67.6%` | `28.8%` | *Communications Earth & Environment* (135), *Nat Clim Chang/Geosci/Ecol Evol*, *npj Clim Atmos Sci*, Copernicus EGU *ACP/ESSD/HESS/GMD/BG* (150) |
| **`engineering_agriculture`**<br>工程、能源与农业 | **500** | `shard_engineering_agriculture.tar.gz` (55.22 MB) | `1.36` (`1.04–1.79`) | `64.5%` | `32.5%` | *Communications Engineering* (150), *Nature Energy* (80), *Nat Electron/Food/Sustain/Water*, *npj Clean Water/Sustain Agric* |
| **`econ_social`**<br>经济、统计与社科 | **500** | `shard_econ_social.tar.gz` (38.78 MB) | `1.48` (`1.10–1.97`) | `76.1%` | `14.5%` | *Nature Human Behaviour* (123), *Communications Psychology* (118), *Humanities & Social Sciences Communications* (110), *Nature Cities* (69), arXiv Econ/Stat |
| **Total / 合计** | **4,000** | **448.18 MB (8 shards) + GPU Models** | **`1.38` mean** | **`99.2%–100%` white bg** | **`1,530` unique DOIs** | **`CC-BY-4.0`: 3,989 · `CC-BY-3.0`: 3 · `CC-BY-2.0`: 3 · `CC0-1.0`: 5** |

- **Targeted Rare & Diverse Chart Archetype Coverage (`v0.2-corpus`)**: `architecture_workflow` (**1,099**), `distribution_violin_box` (**913**), `spectra_phase_3d` (**440**), `scatter_regression` (**419**), `network_graph_sankey` (**394**), `microscopy_imaging` (**354**), `omics_volcano_umap` (**298**), `timeseries_trajectory` (**294**), `heatmap_matrix` (**222**), `survival_forest_clinical` (**117**), `bar_grouped_stacked` (**111**), `geospatial_map` (**111**), `ternary_contour_phase` (**74**), `radar_polar_circos` (**42**).
- **Five Hard Empirical Laws Distilled from 4,000 Figures (五条顶刊实证硬法则)**:
  1. **Universal Pure-White Canvas (`99.2%–100.0%`)**: Never put gray/tinted background washes, dark UI themes, or drop-shadow cards behind statistical figures; keep `62%–76%` breathing whitespace.
  2. **Restrained Saturation (`0.113–0.170` median HSV)**: Muted pastel fills paired with dark charcoal ink (`#232B33`) and colorblind-safe focal accents consistently beat neon default palettes.
  3. **Discipline-Matched Aspect Ratio**: Wide `1.6–2.2` for AI/CS pipelines & Pareto rows; compact `1.0–1.4` for *Nature* / Life-Science 4–6 panel syntheses; ultra-clean `76.1%` whitespace for Econ/Social forest & event-study plots.
  4. **Multi-Panel Narrative Synthesis Over Sparse Toy Plots**: `44%–58%` of *Nature* and Life/Medicine figures synthesize complementary views `(a)–(f)` (raw replicate dots + distribution summary + effect size / attribution).
  5. **Strict `1:1` Equal-Aspect Schematic Geometry**: Always lock `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075")`), and uniform `#232B33` (`0.95–1.25 pt`) outlines.

![Top-Journal CC-BY Corpus Contact Sheet](docs/samples/corpus_contact_sheet.jpg)

![Empirical Archetypes Across 8 Disciplines](docs/samples/discipline_archetype_heatmap.png)

---

### Engine B · Anti-Convergence & Visual Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)

To prevent consecutive figures in a manuscript (or repeated LLM runs) from collapsing into identical colors and layouts, `workflow/diversity_engine.py` combines **Maximal Marginal Relevance (MMR, $\lambda = 0.65$)** exemplar reranking with a persistent project ledger (`used_styles_ledger.json`) and emits **3 maximally divergent options (`Option_A / Option_B / Option_C`)** on every `plan` call.

#### 1. Six Colorblind-Safe Top-Journal Palette Families (6 套色盲安全顶刊色板轮换)

| Palette ID | Style & Target Disciplines | Primary Accent Swatches (Hex) | Semantic Pastel Fills (Hex) |
| :--- | :--- | :--- | :--- |
| **`okabe_ito_classic`** | Clean High-Contrast (`multidisciplinary`, `engineering_agriculture`, `ai_cs`) | `#0072B2` `#D55E00` `#009E73` `#CC79A7` `#E69F00` `#7F7F7F` | `#C6E0F5` `#FBD9A5` `#C8EAD3` `#DDD4F0` `#F9CFCB` `#E1E6EC` |
| **`nature_npg_muted`** | Nature Portfolio Editorial (`multidisciplinary`, `life_medicine`, `chemistry_materials`) | `#3C5488` `#E64B35` `#00A087` `#4DBBD5` `#F39B7F` `#8491B4` | `#D4DCEB` `#F9D6D0` `#C8EBE4` `#D2EFF6` `#FCE4DA` `#E3E6EE` |
| **`science_aaas_crisp`** | Deep Indigo–Emerald (`physics_astronomy`, `multidisciplinary`, `chemistry_materials`) | `#3B4992` `#BB0021` `#008B45` `#631879` `#008280` `#808180` | `#D5D9EE` `#F4CFD6` `#CBE7D8` `#E1D0E8` `#CCE7E6` `#E5E6E8` |
| **`lancet_clinical_slate`** | Clinical Navy–Teal–Plum (`life_medicine`, `econ_social`) | `#00468B` `#AD002A` `#42B540` `#0099B4` `#925E9F` `#7E8C99` | `#CBDCEE` `#F2CCD5` `#D6EED6` `#CBEBF1` `#E7D9EC` `#E2E6EA` |
| **`copernicus_earth_terracotta`** | Slate–Terracotta–Sage (`earth_climate`, `engineering_agriculture`) | `#2B5C8F` `#C85A32` `#3B8E76` `#C9962E` `#7A6A9B` `#6E7B85` | `#D0DFEE` `#F3D9CE` `#D1E8E1` `#F4E8CC` `#E3DFEC` `#E2E6E9` |
| **`editorial_monochrome_accent`** | Minimalist Grayscale + Single Focal Accent (`econ_social`, `physics_astronomy`, `ai_cs`) | `#1A2026` `#5B6775` `#9BA7B4` `#C0392B` `#0072B2` `#CBD3DC` | `#E4E7EC` `#EDF0F4` `#F5F7FA` `#F9D5D2` `#CFE3F5` `#F0F2F5` |

#### 2. Five Canvas Topologies × Eight Encoding Grammars (5 种画布拓扑 × 8 种编码语法)

- **5 Canvas Topologies**:
  1. `asymmetric_hero_sidebar` (`AR ~1.65`) — 1.5:1 left hero view + right stacked effect-size/summary sidebar
  2. `balanced_2x2_synthesis` (`AR ~1.28`) — balanced `2×2` four-panel `(a)(b)(c)(d)` Nature synthesis grid
  3. `wide_1x3_stage_strip` (`AR ~2.10`) — horizontal 3-stage triptych `(a)|(b)|(c)` with subtle dashed dividers
  4. `top_banner_bottom_split` (`AR ~1.35`) — wide overview/trajectory banner over two complementary bottom panels
  5. `focused_single_dense` (`AR ~1.08`) — high-density single-frame dual-encoding visual (e.g., Split-Triangle Matrix or Polar DNA Ring)
- **8 Encoding Grammars**: `open_markers_over_raw`, `raincloud_effect_delta`, `polar_iqr_lollipop_ring` *(invented)*, `pareto_step_lollipop`, `split_dual_matrix`, `forest_waterfall_combo`, `small_multiples_ribbon`, `stage_architecture_1to1`.

---

### Engine C · 6 Curated & Invented Composite Styles (`templates/topjournal_styles.py`)

Every generator in `templates/topjournal_styles.py` outputs **both `300 DPI PNG` and editable Type-42 vector `PDF`**, verified **6/6 `PASS`** under our V2 L1+L2 Critic (**Mean `96.5/100`**, `0` text collisions, `0` `DejaVu` fallbacks):

| # | Function in `templates.topjournal_styles` | Design Highlights & Best Use Case | V2 Critic Verdict |
| :---: | :--- | :--- | :---: |
| **1** | `plot_raincloud_paired_delta(...)` | Half-violin KDE + raw jittered replicates + white-core mean±SD marker + companion **1,000-bootstrap Gardner–Altman $\Delta$ 95% CI** panel. | **`PASS` `92.4/100`**<br>*(col=0, DejaVu=False)* |
| **2** | `plot_pareto_efficiency_frontier(...)` | Stepped Pareto optimality frontier + parameter-scaled open bubbles (auto log-x for $>8\times$ latency span) + sorted **Score/$\sqrt{\text{Cost}}$ lollipop rank**. | **`PASS` `97.2/100`**<br>*(col=0, DejaVu=False)* |
| **3** | **`plot_polar_dna_reference_ring(...)`**<br>*(Newly Invented Style · 自创无重叠极坐标图)* | Replaces cluttered spider/radar polygons with a **shaded empirical IQR reference ring** + staggered **radial white-core dot-lollipops** (zero polygon overlap). | **`PASS` `97.6/100`**<br>*(L2=100.0, col=0)* |
| **4** | `plot_split_triangle_dual_matrix(...)` | Lower triangle: crisp shaded numerical correlation tiles with Unicode minus `−`; Upper triangle: $|r|$-scaled circles + `*/**/***` significance stars. | **`PASS` `100.0/100`**<br>*(L1=100, L2=100)* |
| **5** | `plot_nature_stage_architecture(...)` | Strict **`1:1` physical equal-aspect** multi-stage workflow diagram, `pad=0.0` micro-rounded boxes, uniform `#232B33` charcoal outlines, bottom framed legend. | **`PASS` `100.0/100`**<br>*(L1=100, L2=100)* |
| **6** | `plot_forest_waterfall_attribution(...)` | Standardized effect $\beta$ forest plot with aligned right-hand tabular `[95% CI]` column + cumulative step-by-step **ablation waterfall**. | **`PASS` `91.7/100`**<br>*(col=0, DejaVu=False)* |

![6 Curated and Invented Top-Journal Styles Gallery](docs/samples/invented_styles_gallery.jpg)

---

### Engine D · 3-Tier Hybrid Critic & Live `Visual Jev 4B` Benchmark (`critic/`)

Trained and evaluated on a **strictly DOI-disjoint & pair-disjoint 80/20 split** across **8,960 total samples** (`4,000` real CC-BY figures + `4,000` 6-axis controlled degradations + `480` real same-data paired flawed-vs-clean Matplotlib code renders = `960` renders across 8 real coding bugs):

| Tier & Model | Training / Eval Corpus | Holdout ROC-AUC | Journal Pair Win | Real-MPL Pair Win | 7-Class Acc / Macro-F1 | Latency / Figure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier-1 · Deterministic + `PyMuPDF` Vector Linter**<br>(`critic/deterministic_audit.py`) | Zero-training exact rule engine | — | — | **8/8 Flawed Caught**<br>**0/8 Clean False-Pos** | — | **~15 ms** *(Local CPU;<br>`<5 ms` PDF collision)* |
| **Tier-2A · Local 48d OpenCV Neural Critic (`v0.1`)** | 3,200 + 320 pairs (7,040) | 0.9506 | 98.59% | 100.0% | 87.41% / 0.8609 | <40 ms *(Local CPU)* |
| **Tier-2A · Local 48d OpenCV Neural Critic (`v0.2`)**<br>(`critic/weights/topjournal_pixel_critic_v1.pt`, `129 KB`) | **4,000 + 480 pairs (8,960)** | **0.9682 (+0.0176)** | **99.50% (+0.91 pp)** | **100.0% (96/96)** | **90.32% / 0.8925** | **<40 ms *(Local CPU)*** |
| **Tier-2B · `SigLIP-SO400M` + OpenCV Fusion (`v0.1`)** | 3,200 + 320 pairs (7,040) | 0.9797 | 98.59% | 100.0% | 93.67% / 0.9314 | ~120 ms *(Colab L4)* |
| **Tier-2B · `SigLIP-SO400M` + OpenCV Fusion (`v0.2`)** | **4,000 + 480 pairs (8,960)** | **0.9870 (+0.0073)** | **99.50% (+0.91 pp)** | **100.0% (96/96)** | **94.52% / 0.9425** | **~120 ms *(Colab L4)*** |
| **Tier-3 · `Visual Jev 4B` (Zero-Shot, 8-Q Shared Prefix)**<br>(`Qwen3-VL-4B-Instruct` + `visual-jev-4b-answer-sft`) | 96 strictly held-out figs<br>*(32 CC-BY + 32 Clean + 32 Flawed)* | **0.9819**<br>*(1.0000 on MPL)* | — | **100.0% (32/32)** | — | **0.450 s** *(p50 `0.356 s`,<br>all 8 Qs in 1 batch, L4)* |

#### Empirical Proof: Why All 3 Tiers Are Strictly Complementary (三层审图互补的硬实证)

On the 96-figure holdout (`registry/visual_jev_eval_report.json`), zero-shot **`Visual Jev 4B`** scores **CC-BY Top-Journal = `88.46`**, **Clean Matplotlib = `90.41`**, and **Flawed Matplotlib = `71.04`** (`+19.37 pt` gap), with its strongest single question being `publication_density` (`clean 0.7919` vs `flawed 0.2417`, `Δ = +0.5502`):

| Real Matplotlib Plotting Bug (8 类真实代码高频缺陷) | Zero-Shot `Visual Jev 4B` Score *(lower = stronger penalty)* | Caught by Tier-3 (`Visual Jev 4B`)? | Caught by Tier-1 (`PyMuPDF` 5ms) + Tier-2 (48d/SigLIP)? |
| :--- | :---: | :---: | :---: |
| `stretched_schematic_boxes` (圆角方框非等比例拉伸变形) | **`50.20`** | **Strong** (-40.2 pt) | **Strong** (94% Aspect recall) |
| `tinted_canvas_wash` (灰色/有色背景底纹污染) | **`63.40`** | **Strong** (-27.0 pt) | **100% Exact** (`white_bg_ratio` + 94% Canvas recall) |
| `text_overlap_collision` (标题/刻度/数值标签互相重叠) | **`66.33`** | **Strong** (-24.1 pt) | **100% Exact** (`PyMuPDF` 2D line-bbox `IoA >= 0.18`) |
| `margin_clipped_labels` (坐标轴标题贴边裁切) | **`72.55`** | **Moderate-Strong** (-17.9 pt) | **100% Exact** (`border_clip` + PDF page margin check) |
| `sparse_toy_plot` (信息量极低的单薄玩具柱图) | **`74.80`** | **Strong** (`publication_density` Δ=+0.55) | **Strong** (99% Contrast/Toy recall) |
| `default_spines_rainbow` (未去上右框线 + 高饱和彩虹色) | **`76.09`** | **Moderate** (`color_restraint` Δ=+0.22) | **100% Exact** (HSV high-sat pixel detector) |
| `tiny_font_dejavu` (字号 `<6 pt` + `DejaVu Sans` 默认字体) | `79.68` *(softer)* | Soft penalty (-10.7 pt) | **100% Exact** (`PyMuPDF` embedded font & min-pt audit + **100% Blur/Font recall**) |
| `legend_data_collision` (图例框轻微压住柱体/误差棒) | `85.28` *(softer)* | Soft penalty (-5.1 pt) | **Strong** (Tier-1/Tier-2 pairwise ranking `96/96 = 100%`) |

![V2 Critic ROC, Real-Code Separation & 7-Class Confusion Matrix](docs/samples/critic_benchmark_curves_v02.png)

![Zero-Shot Visual Jev 4B 8-Question Shared-Prefix Benchmark](docs/samples/visual_jev_4b_benchmark.png)

---

### Engine E · Closed-Loop Controller & Real-Data 3-Round Battle Test (`workflow/modex_loop.py`)

Running `python -m battle_test.run_battle_test` on real empirical data (`battle_test/real_discipline_dna.csv`) demonstrates the complete automated Critic-guided repair trajectory:
- **Round 0 (Naive Default Matplotlib)**: **`53.0/100 [FAIL]`** — Tier-1 catches gray background wash, `DejaVu Sans` font, 7 pairwise 2D text collisions, clipped title, and low DPI; Tier-2 scores `42.7` (`canvas_tinted_or_dark`) and emits 7 concrete code-fix directives.
- **Round 1 (Single-Row Repaired Draft)**: **`84.9/100 [WARN]`** — Tier-1 passes `100%` typography/margin/white-canvas checks (`0` collisions), but Tier-2 (`68.3`) flags stretched `1×2` wide aspect geometry (`AR = 2.0` vs *Nature* target `1.15–1.35`) and holds below the `85.0` gate.
- **Round 2 (Nature `2×2` Multi-Panel Synthesis + Polar DNA IQR Ring)**: **`98.4/100 [PASS]`** — All 6 Tier-1 physical/PDF axes reach `100.0/100` (`0` collisions, `0` `DejaVu`), Tier-2 Neural Critic reaches **`96.1/100`**, delivering crisp `300 DPI PNG` + Type-42 vector `PDF`.

![Modex Closed-Loop Before After](docs/samples/modex_closed_loop_before_after.jpg)

---

## 4. Quickstart, CLI & Python API Manual (快速上手与命令行/API 手册)

### Installation (环境安装)

```bash
git clone https://github.com/cjnlyr/topjournal-fig-workflow.git
cd topjournal-fig-workflow
pip install -r requirements.txt
# Optional (recommended for <5ms PDF vector text-collision & embedded-font auditing + local L2 Neural Critic):
pip install pymupdf opencv-python-headless torch scipy
```

> **Zero Big-Binary Clone**: Cloning this repository downloads **<20 MB** (including the pre-trained `129 KB` V2 local neural critic `critic/weights/topjournal_pixel_critic_v1.pt` and all 4,000 figure metadata records in `registry/figures_metadata.parquet`). You never need to download the `448 MB` image shards just to plan, render, or Critic-audit figures locally!

### Workflow CLI 1 · Anti-Convergence Figure Planning (`modex_loop plan`)

```bash
python -m workflow.modex_loop plan \
  --data battle_test/real_discipline_dna.csv \
  --query "multi-panel accuracy vs latency Pareto frontier and ablation waterfall" \
  --discipline ai_cs \
  --layout double_col \
  --record-ledger \
  --out figure_spec.json
```
Outputs `figure_spec.json` containing:
- Real input dataset schema & numeric summary (`rows`, `columns`, `dtypes`, quantiles);
- `anti_convergence_plan` with `Option_A / Option_B / Option_C` (rotated palette, topology, encoding, and `portfolio_diversity_score`);
- `locked_visual_spec` (`figsize_inches`, `300 DPI`, Hex accents, empirical journal swatches, font rules);
- Top-5 MMR-diversified CC-BY top-journal exemplars (with DOI, caption, dimensions, and direct media URLs) + matched local templates.

### Workflow CLI 2 · Render & `<60 ms` Local L1+L2 Critic Gate (`modex_loop run` / `critic.score_figure`)

```bash
# Execute a plotting script AND run L1 (PyMuPDF 5ms vector PDF) + L2 (48d V2 Neural Critic) gate:
python -m workflow.modex_loop run \
  --script my_plot.py \
  --image my_plot.png \
  --pdf my_plot.pdf \
  --discipline multidisciplinary \
  --report-out critic_report.json

# Or audit any existing PNG + PDF figure standalone:
python -m critic.score_figure path/to/figure.png --pdf path/to/figure.pdf --discipline life_medicine --json
```

### Python API · Direct Use of the 6 Composite Styles & Critic

```python
from pathlib import Path
from templates.topjournal_styles import plot_polar_dna_reference_ring
from critic.score_figure import evaluate_figure

png_p, pdf_p = plot_polar_dna_reference_ring(
    metrics=["Whitespace", "Aspect Norm", "Multi-Panel", "Edge Density", "Restraint", "White Canvas"],
    q25_vals=[0.62, 0.45, 0.22, 0.50, 0.80, 0.99],
    q75_vals=[0.73, 0.72, 0.48, 0.68, 0.88, 1.00],
    series_dict={
        "Nature / Multidisc": [0.67, 0.46, 0.44, 0.68, 0.86, 1.00],
        "AI / CS":            [0.62, 0.70, 0.19, 0.62, 0.85, 1.00],
    },
    title="Empirical Visual DNA Profile vs. Top-Journal IQR Band",
    out_stem=Path("outputs/fig_polar_dna"),
)

report = evaluate_figure(png_p, discipline="multidisciplinary", pdf_path=pdf_p)
print(report["verdict"], report["final_score"], report["actionable_fixes"])
# -> PASS 97.6 []
```

---

## 5. Installing as an AI Agent Skill (安装为通用 Agent Skill)

The [`skill/topjournal-figure-workflow/`](skill/topjournal-figure-workflow/) directory conforms to the standard `SKILL.md` Agent Skills specification (compatible with **Antigravity, Claude Code, Codex, Cursor, and Notion MCP Skills**):

```bash
# Copy or symlink into your local agent skills directory:
cp -r skill/topjournal-figure-workflow ~/.agents/skills/topjournal-figure-workflow
```

Included inside the self-contained Skill package:
- [`SKILL.md`](skill/topjournal-figure-workflow/SKILL.md) — 6-stage anti-convergence Modex workflow instructions & hard Critic gate rules;
- [`references/discipline_style_guide.md`](skill/topjournal-figure-workflow/references/discipline_style_guide.md) — Empirical AR, whitespace, saturation, and multi-panel benchmarks across all 8 disciplines;
- [`references/critic_rubric.md`](skill/topjournal-figure-workflow/references/critic_rubric.md) — Multi-round adversarial review checklist;
- [`scripts/retrieve_exemplars.py`](skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py) — Zero-binary local exemplar search engine over `registry/enriched_metadata.parquet` & `canonical_exemplars.csv`.

---

## 6. Repository Structure & Cloud Colab Pipeline (目录结构与云端复现说明)

```text
topjournal-fig-workflow/
├── colab/
│   ├── 01_visual_index_and_skill_distill.ipynb   # SigLIP-SO400M-384 indexing, 103 centroids & MultiTaskNet
│   ├── 02_train_critic_and_visual_jev.ipynb      # V2 Tier-2A (48d) + Tier-2B (SigLIP Fusion) training on 8,960 samples
│   └── 03_visual_jev_4b_benchmark.ipynb          # Standalone 3-min live Visual Jev 4B 8-Q Shared-Prefix benchmark
├── crawler/
│   ├── build_dataset.py                          # Base 8-discipline CC-BY top-journal harvester & shard packager
│   ├── targeted_expand.py                        # Fast EPMC JSON-lite + Crossref -> nature.com/Copernicus v0.2 expander
│   ├── license_guard.py                          # Dual-layer SPDX allowlist + caption third-party restriction filter
│   ├── image_qc.py                               # Resolution/aspect/blank filter, dHash-64 dedup & 14-tag taxonomy
│   └── audit_dataset.py                          # Independent zero-error compliance & shard integrity gate
├── critic/
│   ├── deterministic_audit.py                    # Tier-1 OpenCV physical + <5ms PyMuPDF 2D vector PDF text-bbox linter
│   ├── pixel_features.py                         # 48-dim OpenCV perceptual feature extractor
│   ├── defect_generator.py                       # 6-axis controlled degradation generator
│   ├── paired_matplotlib_generator.py            # Same-data flawed-vs-clean Matplotlib generator across 8 real code bugs
│   ├── jev_critic_questions.json                 # 8-question calibrated Visual Jev 4B decision specification
│   ├── score_figure.py                           # Unified <60ms local L1+L2 Critic CLI & Python API
│   └── weights/topjournal_pixel_critic_v1.pt     # Pre-trained V2 48d Neural Critic checkpoint (129 KB, AUC 0.9682)
├── templates/
│   ├── topjournal_styles.py                      # 6 curated & invented composite figure generators (300 DPI PNG + PDF)
│   └── render_styles_gallery.py                  # Automated render + L1+L2 Critic verification of all 6 styles
├── workflow/
│   ├── diversity_engine.py                       # Anti-convergence 6-palette x 5-topology x 8-encoding + MMR + ledger
│   ├── template_matcher.py                       # Optional bridge to local scientific-figures template library
│   └── modex_loop.py                             # End-to-end `plan` & `run` closed-loop CLI controller
├── battle_test/
│   ├── real_discipline_dna.csv                   # Real empirical 8-discipline visual summary dataset
│   ├── figure_spec.json                          # Sample anti-convergence spec generated by `modex_loop plan`
│   └── run_battle_test.py                        # Reproducible 3-round battle test (53.0 FAIL -> 84.9 WARN -> 98.4 PASS)
├── registry/                                     # Lightweight Parquet/JSONL metadata, stats, DNA & V1/V2/Jev reports
└── skill/topjournal-figure-workflow/             # Portable Agent Skill bundle (SKILL.md + references + scripts)
```

> **Colab Runtime Note for `Visual Jev 4B`**: Google Colab pre-installs an older `torchao==0.10.0` that conflicts with `peft==0.21.0`. Both [`02_train_critic_and_visual_jev.ipynb`](colab/02_train_critic_and_visual_jev.ipynb) and [`03_visual_jev_4b_benchmark.ipynb`](colab/03_visual_jev_4b_benchmark.ipynb) automatically run `pip uninstall -y torchao` and pin `transformers==5.17.0` + `peft==0.21.0` on Cell 1 so `Visual Jev 4B` runs out-of-the-box on an NVIDIA L4 GPU.

---

## 7. Strict Public-Repo Licensing & Zero-Local-Binary Design (双层版权合规与零本地负担设计)

1. **Code License**: All Python source code, notebooks, templates, Critic models, and Skill definitions in this repository are licensed under the **[MIT License](LICENSE)**.
2. **Corpus Dual-Layer Open-License Guard (`crawler/license_guard.py` + `crawler/audit_dataset.py`)**:
   - Every one of the **4,000** figures in `v0.2-corpus` is verified at **both** the article metadata/HTML/JATS-XML level **and** the individual figure-caption level (automatically rejecting `NC`, `ND`, `SA`, `"reprinted/adapted with permission"`, `"Courtesy of"`, or third-party copyright notices), admitting strictly **`CC-BY-4.0` (3,989)**, **`CC-BY-3.0` (3)**, **`CC-BY-2.0` (3)**, and **`CC0-1.0` (5)**.
   - Full per-figure attribution (`doi`, `article_title`, `journal`, `publisher`, `year`, `license_spdx`, `license_url`, `image_source_url`) is preserved in [`registry/figures_metadata.parquet`](registry/figures_metadata.parquet) and [`registry/figures_metadata.jsonl`](registry/figures_metadata.jsonl).
3. **Zero Local Big-Binary Footprint**: Raw `.raw_cache/` shards are git-ignored and automatically purged after byte-exact GitHub Release upload, avoiding Git LFS quota limits while keeping local clones fast and lightweight.
