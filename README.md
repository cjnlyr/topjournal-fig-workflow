# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow`)

[![Release v0.2-corpus](https://img.shields.io/badge/GitHub%20Release-v0.2--corpus%20(4%2C000%20CC--BY%20Figs)-blue)](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)
[![Colab 01 Visual Index](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)
[![Colab 02 Critic V2](https://img.shields.io/badge/Colab-02%20Critic%20V2%20Training-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/02_train_critic_and_visual_jev.ipynb)
[![Colab 03 Visual Jev 4B](https://img.shields.io/badge/Colab-03%20Visual%20Jev%204B%20Bench-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/03_visual_jev_4b_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

A **Modex-style**, anti-convergence scientific figure workflow combining an audited multi-discipline top-journal corpus, a **3-Tier Hybrid Critic (5ms Vector PDF + <40ms Local OpenCV Neural Critic + 0.45s Visual Jev 4B)**, **6 curated & invented composite styles**, and an end-to-end closed-loop refinement engine — with **zero raw figure binaries stored locally** (all heavy shards & GPU checkpoints live in GitHub Releases).

---

## Key Capabilities & Verified V2 Milestones

1. **4,000 Machine-Verified CC-BY/CC0 Top-Journal Figures (`v0.2-corpus`, 0 Audit Errors)**:
   - Strictly balanced **`500 × 8` disciplines** (`1,530` unique articles/DOIs across **53 journals & collections**, 2022–2026; `CC-BY-4.0`: 3,989, `CC-BY-3.0`: 3, `CC-BY-2.0`: 3, `CC0-1.0`: 5).
   - Targeted **+800 diverse/rare chart style expansion** over `v0.1-corpus` (`3,200 → 4,000`), boosting `architecture_workflow` (1,099), `distribution_violin_box` (913), `scatter_regression` (419), `network_graph_sankey` (394), `heatmap_matrix` (222), `survival_forest_clinical` (117), `ternary_contour_phase` (74), and `radar_polar_circos` (42).
   - All 8 shards (`448.18 MB`) + GPU weights + `visual_index_so400m_v0.2-corpus.npz` (`4,000 × 1152` fp16) are published in **[GitHub Release `v0.2-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)**.
2. **3-Tier Hybrid Figure Critic (Trained on 4,000 CC-BY + 4,000 6-Axis Defects + 480 Real Same-Data Matplotlib Pairs = 8,960 Samples, Strictly DOI-Disjoint & Pair-Disjoint 80/20 Split)**:
   - **Tier-1 (`critic/deterministic_audit.py`, Local CPU ~15 ms)**: Exact 2D vector PDF text-bbox collision detection via `PyMuPDF` (`IoA >= 0.18` in `<5 ms`), embedded font audit (catches `DejaVu` fallback, `<6 pt` fonts, ASCII hyphen minus), pure `#FFFFFF` canvas & edge clipping checks. Verified **8/8 flawed = FAIL, 8/8 clean = PASS (0 false positives)**.
   - **Tier-2 Model A (`critic/weights/topjournal_pixel_critic_v1.pt`, 129 KB, Local CPU <40 ms)**: 48-dim OpenCV pixel + discipline pairwise ranking & 7-class defect critic.
   - **Tier-2 Model B (`topjournal_siglip_critic_v1.pt`, 2.0 MB, Colab L4)**: `ViT-SO400M-14-SigLIP-384` (1152-dim) + 48-dim OpenCV fusion critic.
   - **Tier-3 (`Visual Jev 4B`: `Qwen/Qwen3-VL-4B-Instruct` + `guanxuyu/visual-jev-4b-answer-sft`, Colab L4)**: Shared-Visual-Prefix 8-question calibrated semantic critic running in **`0.450 s / figure`** (median **`0.356 s`**) with **`0.9819` zero-shot ROC-AUC** and **`32/32 (100.0%)`** real same-data Matplotlib pairwise win rate.
3. **6 Curated & Invented Top-Journal Composite Styles (`templates/topjournal_styles.py`, 6/6 Critic PASS)**:
   - Includes newly invented **`polar_dna_reference_ring`** (clutter-free radial dot-lollipop + shaded top-journal IQR band replacing messy spider polygons), plus `raincloud_paired_delta`, `pareto_efficiency_frontier`, `split_triangle_dual_matrix`, `nature_stage_architecture` (1:1 equal-aspect `#232B33` micro-rounded canvas), and `forest_waterfall_attribution`.
4. **Anti-Convergence & Anti-Path-Dependence Engine (`workflow/diversity_engine.py`)**:
   - Eliminates repetitive "AI monoculture" charts by rotating across **6 colorblind-safe top-journal palette families** × **5 canvas topologies** × **8 encoding grammars**, combining **MMR exemplar reranking** with a persistent project cooldown ledger (`used_styles_ledger.json`) and generating **3 divergent visual options (`Option_A / B / C`)** per figure (`100.0/100` consecutive diversity score).
5. **Modex End-to-End Closed-Loop Battle Test (`battle_test/run_battle_test.py`)**:
   - Real CSV data (`battle_test/real_discipline_dna.csv`) progresses deterministically from **Round 0 Naive Draft (`53.0/100 [FAIL]`, 7 collisions, 7 defects)** → **Round 1 Single-Row Repair (`84.9/100 [WARN]`)** → **Round 2 Nature 2×2 Synthesis (`98.4/100 [PASS]`, 0 collisions, 0 defects)**.

---

## Empirical Critic Benchmarks (`v0.1` vs `v0.2` + Live Visual Jev 4B)

### 1. Corpus Expansion Lift (`v0.1` 3,200 → `v0.2` 4,000 + 480 Real Matplotlib Pairs, Strict DOI-Disjoint Holdout)

| Critic Tier & Model | Corpus / Samples | Holdout ROC-AUC | Journal Pair Acc | Real-MPL Pair Acc | 7-Class Defect Acc | 7-Class Macro-F1 | Latency / Fig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier-2A · Local 48d Pixel Critic (`v0.1`)** | 3,200 + 320 pairs (7,040) | 0.9506 | 98.59% | 100.0% | 87.41% | 0.8609 | <40 ms (CPU) |
| **Tier-2A · Local 48d Pixel Critic (`v0.2`)** | **4,000 + 480 pairs (8,960)** | **0.9682 (+0.0176)** | **99.50% (+0.91 pp)** | **100.0%** | **90.32% (+2.91 pp)** | **0.8925 (+0.0316)** | **<40 ms (CPU)** |
| **Tier-2B · SigLIP-SO400M + OpenCV (`v0.1`)** | 3,200 + 320 pairs (7,040) | 0.9797 | 98.59% | 100.0% | 93.67% | 0.9314 | ~120 ms (L4) |
| **Tier-2B · SigLIP-SO400M + OpenCV (`v0.2`)** | **4,000 + 480 pairs (8,960)** | **0.9870 (+0.0073)** | **99.50% (+0.91 pp)** | **100.0%** | **94.52% (+0.85 pp)** | **0.9425 (+0.0111)** | **~120 ms (L4)** |
| **Tier-3 · Visual Jev 4B (Zero-Shot, 8-Q Shared Prefix)** | 96 strictly held-out figs | **0.9819** *(1.000 on MPL)* | — | **100.0% (32/32)** | — | — | **0.450 s** *(p50 0.356 s, L4)* |

> **Why All 3 Tiers Are Strictly Complementary (Empirical Proof)**: On the 96-figure holdout, zero-shot **Visual Jev 4B** sharply catches macro/semantic layout failures (`stretched_schematic_boxes` 50.2, `tinted_canvas_wash` 63.4, `text_overlap_collision` 66.3, `publication_density` clean 0.79 vs flawed 0.24), whereas subtle vector issues (`tiny_font_dejavu` 79.7, `legend_data_collision` 85.3) receive softer VLM scores — and those exact defects are caught with **100% precision** by **Tier-1 `PyMuPDF` 5ms vector linting** and **Tier-2 (100% `Blur/Font` recall)**.

![V2 Critic ROC, Real-Code Separation & 7-Class Confusion Matrix](docs/samples/critic_benchmark_curves_v02.png)

![Zero-Shot Visual Jev 4B 8-Question Shared-Prefix Benchmark](docs/samples/visual_jev_4b_benchmark.png)

---

## Visual Proof Gallery

### 1. Real-Data Modex 3-Round Closed-Loop Progression (`53.0 FAIL → 84.9 WARN → 98.4 PASS`)
![Modex Closed-Loop Before After](docs/samples/modex_closed_loop_before_after.jpg)

### 2. Six Curated & Invented Top-Journal Composite Styles (`6/6 Critic PASS`)
![6 Curated and Invented Styles Gallery](docs/samples/invented_styles_gallery.jpg)

### 3. Real 8-Discipline Top-Journal CC-BY Sample Contact Sheet (`N = 4,000`, 0 Audit Errors)
![Top-Journal CC-BY Corpus Contact Sheet](docs/samples/corpus_contact_sheet.jpg)

### 4. Empirical Archetypes Across 8 Disciplines (`ViT-SO400M-14-SigLIP-384`, NVIDIA L4)
![Discipline x Archetype Heatmap](docs/samples/discipline_archetype_heatmap.png)

---

## Verified Corpus Breakdown (`v0.2-corpus`)

| Discipline | Figures | Shard Archive ([Release `v0.2-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.2-corpus)) | Top Sources Included (Strictly `CC-BY` / `CC0`) |
| :--- | :---: | :---: | :--- |
| **`multidisciplinary`** | 500 | `shard_multidisciplinary.tar.gz` (73.28 MB) | *Nature Communications* (330), *Nature* (210) |
| **`life_medicine`** | 500 | `shard_life_medicine.tar.gz` (68.49 MB) | *Nature Methods* (95), *Nature Medicine* (85), *Communications Biology* (70), *PLOS Biology* (50), *Nature Genetics/Neuroscience/Biotech/Immunology* |
| **`ai_cs`** | 500 | `shard_ai_cs.tar.gz` (52.46 MB) | arXiv AI/CS & Multimodal CC-BY (210), *npj Digital Medicine* (120), *Nature Machine Intelligence* (97), *Nature Computational Science* (73) |
| **`physics_astronomy`** | 500 | `shard_physics_astronomy.tar.gz` (45.47 MB) | *Nature Physics* (164), *Communications Physics* (120), *Nature Astronomy* (60), *Nature Photonics* (60), *npj Quantum Information* (40) |
| **`chemistry_materials`** | 500 | `shard_chemistry_materials.tar.gz` (51.46 MB) | *Communications Materials* (105), *Communications Chemistry* (100), *npj Computational Materials* (85), *Nature Chemistry* (67), *Nature Materials/Catalysis/Synthesis* |
| **`earth_climate`** | 500 | `shard_earth_climate.tar.gz` (63.02 MB) | *Communications Earth & Environment* (135), *Nature Ecology & Evolution/Geoscience/Climate Change*, *npj Climate & Atmos Sci*, Copernicus EGU *ACP/ESSD/HESS/GMD/BG* (150) |
| **`engineering_agriculture`** | 500 | `shard_engineering_agriculture.tar.gz` (55.22 MB) | *Communications Engineering* (150), *Nature Energy* (80), *Nature Electronics/Food/Sustainability/Water*, *npj Clean Water/Sustainable Agriculture* |
| **`econ_social`** | 500 | `shard_econ_social.tar.gz` (38.78 MB) | *Nature Human Behaviour* (123), *Communications Psychology* (118), *Humanities & Social Sciences Communications* (110), arXiv Econ/Social CC-BY (80), *Nature Cities* (69) |
| **Total** | **4,000** | **448.18 MB (8 shards) + V2 GPU Models & Visual Index** | **53 verified CC-BY/CC0 journals (`1,530` unique DOIs; `CC-BY-4.0`: 3,989, `CC-BY-3.0/2.0`: 6, `CC0-1.0`: 5)** |

---

## Quickstart

### 1. Plan a Non-Convergent Figure Spec (3 Divergent Proposals + Real Exemplars + Local Code Templates)
```bash
python -m workflow.modex_loop plan \
  --query "multi-panel accuracy vs latency Pareto frontier and ablation waterfall" \
  --discipline ai_cs --chart-type pareto_scatter --record-ledger
```

### 2. Audit Any Rendered PNG + Vector PDF Locally in <60 ms (Tier-1 `PyMuPDF` + Tier-2 V2 Pixel Critic)
```bash
python -m critic.score_figure path/to/figure.png --pdf path/to/figure.pdf --discipline multidisciplinary
```

### 3. Reproduce the 6 Curated/Invented Styles & Real-Data 3-Round Battle Test
```bash
python -m templates.render_styles_gallery
python -m battle_test.run_battle_test
```

### 4. Re-Run Cloud GPU Training or Live Visual Jev 4B Benchmark on Google Colab
- **Visual Index & Multi-Task Classifier**: [`colab/01_visual_index_and_skill_distill.ipynb`](colab/01_visual_index_and_skill_distill.ipynb)
- **V2 Critic Training (4,000 CC-BY + 480 Real Matplotlib Pairs)**: [`colab/02_train_critic_and_visual_jev.ipynb`](colab/02_train_critic_and_visual_jev.ipynb)
- **Standalone 3-Minute Visual Jev 4B 8-Question Benchmark**: [`colab/03_visual_jev_4b_benchmark.ipynb`](colab/03_visual_jev_4b_benchmark.ipynb)

> **Strict Public-Repo License Guard**: Every figure passes machine-readable license validation (`crawler/license_guard.py`) plus per-caption third-party rights screening, admitting strictly `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-2.0`, or `CC0-1.0`. Full DOI, journal, and license provenance lives in `registry/figures_metadata.parquet` and `registry/figures_metadata.jsonl`.
