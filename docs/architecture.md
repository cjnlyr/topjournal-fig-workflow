# Architecture · Top-Journal Scientific Figure Workflow

This project implements a **Modex-style**, evidence-grounded workflow for publication-quality scientific figures across 8 major research disciplines.

## 1. End-to-End Pipeline

```
[Official Open-Access APIs]
  ├─ Europe PMC JATS XML + Springer Nature Media CDN (Nature Portfolio, CC-BY)
  ├─ Europe PMC + PLOS Direct CDN (PLOS Biology / CompBio / Medicine, CC-BY)
  ├─ OpenAlex CC-BY + Nature.com / Copernicus EGU JATS XML (Earth/Climate, SocSci, Energy)
  └─ OpenAlex CC-BY + arXiv HTML5 (CS/AI, Physics, Math, Econ/Stat — strictly CC-BY 4.0)
          │
          ▼  (crawler/license_guard.py + crawler/image_qc.py)
[Quality & License Gate]
  ├─ Strict CC-BY (4.0/3.0/2.0) & CC0-1.0 allowlist (rejects NC, ND, SA, non-exclusive)
  ├─ Min resolution >= 550x280, blank/banner rejection, RGBA->white flattening
  ├─ 64-bit perceptual dHash deduplication (Hamming <= 4)
  └─ Fast visual fingerprint: white_bg_ratio, dominant_hex_palette, saturation, edge_density
          │
          ▼  (GitHub Releases storage — zero local disk bloat, zero .git binary bloat)
[GitHub Data Lake]
  ├─ Git Repo (< 20 MB): crawler/, schema/, registry/figures_metadata.{jsonl,parquet}, colab/, skill/
  └─ GitHub Releases (v0.1-corpus): discipline-sharded WebP tar.gz archives (~50-150 MB each)
          │
          ▼  (colab/01_visual_index_and_skill_distill.ipynb on Colab GPU)
[Colab Cloud GPU Indexing & Training]
  ├─ SigLIP / OpenCLIP multimodal visual embeddings (L2-normalized float16 index)
  ├─ Zero-shot chart taxonomy + visual aesthetic scoring + discipline palette clustering
  ├─ Export VLM / Critic LoRA fine-tuning JSONL (image + caption + structured style spec)
  └─ Sync compact visual index & distilled stats back to GitHub Release / registry/
          │
          ▼  (skill/topjournal-figure-workflow/SKILL.md)
[Modex-Style Dual-Agent Execution Loop]
  1. Intake real data & scientific claim (zero fabricated metrics)
  2. Retrieve top-K real CC-BY top-journal exemplars by discipline + chart type + caption
  3. Lock Figure Spec (canvas size, layout grid, palette, typography, annotations)
  4. Generate local deterministic Python plotting code (300 DPI PNG + vector PDF)
  5. Adversarial Critic Review (deterministic audit + visual inspection, up to 5 rounds)
```

## 2. Why GitHub Releases Instead of Git LFS?

- GitHub Git LFS free tier is capped at **1 GB storage and 1 GB/month bandwidth**, which a single Colab run would exhaust immediately.
- Storing lightweight structured metadata (`JSONL` / `Parquet`) in Git and sharded WebP image archives in **GitHub Releases** keeps `git clone` fast (< 20 MB), avoids LFS quota lockouts, and enables single-command downloads inside Google Colab.

## 3. Compliance & Attribution

Every figure record preserves `doi`, `journal`, `year`, `article_url`, `image_source_url`, `license_spdx`, `license_url`, and `license_verified_from`. Figures are only included when machine-readable metadata confirms `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-2.0`, or `CC0-1.0`.
