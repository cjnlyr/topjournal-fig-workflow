# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)
[![Release v0.1-corpus](https://img.shields.io/badge/GitHub%20Release-v0.1--corpus%20(3%2C200%20CC--BY%20Figs)-blue)](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.1-corpus)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

A **Modex-style**, exemplar-grounded scientific figure workflow powered by:
1. **3,200 Machine-Verified CC-BY/CC0 Top-Journal Figures** (`400 × 8` balanced academic disciplines, **53 journals & CC-BY collections**, **1,182 unique articles**, 2022–2026) — image binaries stored cleanly in **[GitHub Release `v0.1-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.1-corpus)** (`351.84 MB` across 8 shards) so `.git` stays razor-thin and zero raw figures occupy local disk.
2. **Google Colab Pro+ GPU Indexing & Training Pipeline** (verified end-to-end on **NVIDIA L4 22 GB**):
   - Flagship **`ViT-SO400M-14-SigLIP-384`** (`3200 × 1152` float16 visual index + 16-archetype zero-shot tagging + **103 canonical `discipline × chart_type` centroid exemplars**).
   - Trained **PyTorch Multi-Task Top-Journal Figure Classifier** (`topjournal_classifier_v0.1.pt`, 80/20 stratified holdout: **`68.13%`** 8-way visual discipline accuracy, **`78.59%`** 16-way archetype accuracy, **`81.56%`** multi-panel layout detection, **`88.75%`** white-canvas detection).
   - Exported **`vlm_finetune_dataset.jsonl`** (3,200 multimodal instruction-tuning samples ready for Phase-2 Qwen2.5-VL / PaliGemma LoRA training).
3. **Modex-Style Dual-Agent Skill V1.1** ([`skill/topjournal-figure-workflow/SKILL.md`](skill/topjournal-figure-workflow/SKILL.md)): Real Data Intake → Canonical Top-Journal Exemplar Retrieval → Locked Empirical Visual Spec → Deterministic Local 300 DPI Rendering → Adversarial Critic Loop.

---

## Visual Evidence & Corpus Overview

### 1. Real 8-Discipline Top-Journal Sample Contact Sheet (`N = 3,200`, 0 Audit Errors)
![Top-Journal CC-BY Corpus Contact Sheet](docs/samples/corpus_contact_sheet.jpg)

### 2. Empirical Figure Archetypes Across 8 Disciplines (`ViT-SO400M-14-SigLIP-384`, NVIDIA L4)
![Discipline x Archetype Heatmap](docs/samples/discipline_archetype_heatmap.png)

### 3. Colab L4 GPU Multi-Task Classifier Convergence & Multimodal Retrieval Demo
![Colab L4 Training Curves](docs/samples/training_curves.png)
![SigLIP-SO400M-384 Retrieval Demo](docs/samples/retrieval_demo_grid.png)

---

## Verified Corpus Breakdown (`v0.1-corpus`)

| Discipline | Figures | Shard Archive (GitHub Release) | Top Sources Included (Strictly `CC-BY-4.0` / `CC0-1.0`) |
| :--- | :---: | :---: | :--- |
| **`multidisciplinary`** | 400 | `shard_multidisciplinary.tar.gz` (57.86 MB) | *Nature* (200), *Nature Communications* (200) |
| **`life_medicine`** | 400 | `shard_life_medicine.tar.gz` (54.12 MB) | *Nature Methods* (60), *Nature Medicine* (50), *PLOS Biology* (50), *Nature Genetics* (45), *Nature Neuroscience* (45), *Nature Biotechnology* (40), *Communications Biology* (40), *Nature Immunology* (35), *PLOS Comp Biol* (35) |
| **`ai_cs`** | 400 | `shard_ai_cs.tar.gz` (42.22 MB) | arXiv AI/CS & Multimodal CC-BY (210), *npj Digital Medicine* (80), *Nature Machine Intelligence* (67), *Nature Computational Science* (43) |
| **`physics_astronomy`** | 400 | `shard_physics_astronomy.tar.gz` (34.27 MB) | *Nature Physics* (164), *Communications Physics* (60), *Nature Astronomy* (60), *Nature Photonics* (60), *npj Quantum Information* (40), arXiv Physics CC-BY (16) |
| **`chemistry_materials`** | 400 | `shard_chemistry_materials.tar.gz` (40.37 MB) | *Nature Chemistry* (67), *Communications Materials* (65), *npj Computational Materials* (65), *Communications Chemistry* (60), *Nature Materials* (53), *Nature Catalysis* (45), *Nature Synthesis* (45) |
| **`earth_climate`** | 400 | `shard_earth_climate.tar.gz` (49.40 MB) | *Nature Ecology & Evolution* (55), *Nature Geoscience* (55), *npj Climate & Atmos Sci* (55), *Nature Climate Change* (50), *Commun Earth & Environ* (50), Copernicus EGU *ACP/ESSD/HESS/GMD/BG* (135) |
| **`engineering_agriculture`** | 400 | `shard_engineering_agriculture.tar.gz` (43.93 MB) | *Nature Energy* (80), *Communications Engineering* (60), *Nature Electronics* (50), *npj Clean Water* (50), *Nature Sustainability* (45), *Nature Food* (40), *Nature Water* (40), *npj Sustainable Agriculture* (35) |
| **`econ_social`** | 400 | `shard_econ_social.tar.gz` (29.67 MB) | *Humanities & Social Sciences Communications* (107), *Nature Human Behaviour* (88), arXiv Econ/Social CC-BY (80), *Communications Psychology* (75), *Nature Cities* (50) |
| **Total** | **3,200** | **351.84 MB (8 shards) + ML/VLM bundle** | **53 verified CC-BY/CC0 journals & collections (`CC-BY-4.0`: 3,197; `CC0-1.0`: 3)** |

### Additional Cloud-Trained Artifacts in [Release `v0.1-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.1-corpus)
- `visual_index_so400m_v0.1.npz` (6.7 MB) — `3200 × 1152` float16 L2-normalized `ViT-SO400M-14-SigLIP-384` visual embeddings + 16 archetype prompt embeddings.
- `topjournal_classifier_v0.1.pt` (2.86 MB) — Trained PyTorch multi-task classifier checkpoint (`TopJournalMultiTaskNet`, epoch 23 best holdout).
- `vlm_finetune_dataset.jsonl` (4.52 MB) — 3,200 multimodal instruction-tuning samples formatted for Phase-2 VLM / Critic LoRA fine-tuning.
- `colab_outputs_v0.1.tar.gz` (13.4 MB) — Full portable bundle of all Colab GPU outputs.

---

## Quickstart

### 1. Retrieve Canonical Top-Journal Exemplars Locally (Zero Binary Download Needed)
```bash
pip install pandas pyarrow scikit-learn
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "multi-panel ablation accuracy vs FLOPs scatter and architecture workflow" \
  --discipline ai_cs --canonical-only --white-bg-only --top-k 5
```

### 2. Re-Run or Extend Cloud GPU Indexing & Training on Google Colab
Click **Open In Colab** at the top of this README — Cell 2 automatically pulls all 8 shards from GitHub Releases directly into Colab's cloud disk.

### 3. Extend Corpus & Verify License/Quality Audit
```bash
pip install -r requirements.txt
python -m crawler.build_dataset --scale 1.0 --resume --upload-release --cleanup-cache
python -m crawler.audit_dataset --no-local-shards
```

> **Strict Public-Repo License Guard**: Every figure passes machine-readable license validation (`crawler/license_guard.py`) plus per-caption third-party rights screening, admitting strictly `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-2.0`, or `CC0-1.0`. Full per-figure DOI, journal, and license provenance is preserved in `registry/enriched_metadata.parquet` and `registry/figures_metadata.jsonl`.
