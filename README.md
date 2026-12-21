# Top-Journal Scientific Figure Workflow (`topjournal-fig-workflow`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjnlyr/topjournal-fig-workflow/blob/main/colab/01_visual_index_and_skill_distill.ipynb)

A **Modex-style**, exemplar-grounded scientific figure workflow combining:
1. **Multi-Discipline CC-BY Top-Journal Figure Corpus** (`GitHub Releases` sharded storage — zero local disk bloat, zero `.git` binary bloat), strictly verified `CC-BY` / `CC0` across **8 major academic disciplines** (25+ top journals & CC-BY preprints).
2. **Google Colab Cloud Visual Indexing & Training Pipeline** (`SigLIP` multimodal visual embeddings, 16-class zero-shot chart archetype tagging, canonical `discipline × chart_type` centroid exemplars, and VLM/Critic LoRA fine-tuning JSONL export).
3. **Modex-Style Dual-Agent Skill** (`skill/topjournal-figure-workflow/SKILL.md`): Structured Data Intake → Real Top-Journal Exemplar Retrieval → Locked Visual Spec → Deterministic Local 300 DPI Rendering → Adversarial Critic Loop.

---

## Repository Layout

```text
topjournal-fig-workflow/
├── crawler/         # 4 verified official CC-BY harvesters + strict license guard + image QC + auditor
├── schema/          # Canonical JSON Schema for metadata, RAG retrieval & VLM fine-tuning
├── registry/        # Journal matrix, dataset stats, figures_metadata.{jsonl,parquet} (lightweight!)
├── colab/           # Ready-to-run Colab GPU notebook (SigLIP indexing + style mining + VLM JSONL)
├── skill/           # Modex-style Agent Skill (SKILL.md + exemplar retriever + Critic rubric)
└── docs/            # Architecture spec & visual QC contact sheet
```

## Covered Disciplines & Sources (100% Machine-Verified CC-BY / CC0)

| Discipline | Top Journals & Verified CC-BY Sources |
| :--- | :--- |
| **Multidisciplinary** | *Nature*, *Nature Communications* |
| **Life & Medicine** | *Nature Methods*, *Nature Medicine*, *Nature Biotechnology*, *PLOS Biology* |
| **AI & Computer Science** | *Nature Machine Intelligence*, *Nature Computational Science*, arXiv CC-BY 4.0 (CS/AI) |
| **Physics & Astronomy** | *Nature Physics*, *Communications Physics*, arXiv CC-BY 4.0 (Physics/Astro) |
| **Chemistry & Materials** | *Nature Chemistry*, *Nature Materials*, *Communications Chemistry*, *npj Computational Materials* |
| **Earth & Climate** | *Nature Climate Change*, *Communications Earth & Environment*, Copernicus EGU (*ACP*, *ESSD*, *HESS*) |
| **Engineering & Agriculture** | *Nature Energy*, *Nature Sustainability*, *Nature Food*, *Communications Engineering* |
| **Economics & Social Sciences** | *Nature Human Behaviour*, *Humanities and Social Sciences Communications*, arXiv CC-BY 4.0 (Econ/Stat) |

> **Strict Public-Repo License Policy**: Every single figure passes `crawler/license_guard.py` against machine-readable JATS XML / HTML rights / arXiv abstract license records, admitting **only** `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-2.0`, or `CC0-1.0`. NonCommercial (`NC`), NoDerivatives (`ND`), ShareAlike (`SA`), and arXiv non-exclusive licenses are automatically rejected.

## Quickstart

### 1. Run Cloud Visual Indexing & Training on Google Colab
Click the **Open In Colab** badge above to download the Release shards directly into Colab, compute SigLIP visual embeddings, mine discipline visual DNA, and export `vlm_finetune_dataset.jsonl` without storing any figure binaries locally.

### 2. Retrieve Real Top-Journal Exemplars Locally
```bash
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "multi-panel ablation accuracy vs FLOPs scatter and heatmap" \
  --discipline ai_cs --white-bg-only --top-k 5
```

### 3. Rebuild / Extend the Corpus
```bash
pip install -r requirements.txt
python -m crawler.build_dataset --scale 1.0 --upload-release --cleanup-cache
python -m crawler.audit_dataset --no-local-shards
```
