---
name: topjournal-figure-workflow
description: >-
  Modex-style evidence-grounded scientific figure workflow backed by 3,200 verified
  CC-BY/CC0 top-journal figures across 8 disciplines (53 journals), a Colab-computed
  ViT-SO400M-14-SigLIP-384 visual index (103 canonical centroid exemplars), and a
  trained PyTorch multi-task style/discipline classifier. Use whenever planning,
  designing, coding, or critically auditing publication-ready figures.
---

# Top-Journal Scientific Figure Workflow (Modex-Style Dual-Agent Skill · V1.1)

This skill replaces ad-hoc generic plotting with a deterministic, exemplar-grounded 5-stage pipeline modeled after **Modex** (Real Data Intake → Real Top-Journal Exemplar Retrieval → Locked Empirical Spec → Deterministic Local 300 DPI Rendering → Adversarial Critic Loop).

## Corpus & Cloud-Trained Assets
- **3,200 verified CC-BY/CC0 top-journal figures** (400 per discipline × 8 disciplines, 1,182 unique articles, 53 journals/preprints) stored in GitHub Release `v0.1-corpus` (`registry/enriched_metadata.parquet`, `registry/canonical_exemplars.csv`, `registry/discipline_visual_dna.json`).
- **Flagship Visual Index**: `visual_index_so400m_v0.1.npz` (`3200 × 1152` float16 `ViT-SO400M-14-SigLIP-384` embeddings, 103 canonical `discipline × chart_type` centroid exemplars).
- **Trained Multi-Task Classifier/Scorer**: `topjournal_classifier_v0.1.pt` (NVIDIA L4 GPU, 80/20 stratified holdout: `val_disc_acc 68.13%`, `val_arch_acc 78.59%`, `val_multi_acc 81.56%`, `val_white_acc 88.75%`).
- **Complementary Template Code**: Combine the real visual exemplars retrieved here with existing local plotting templates (e.g., `scientific-figures` 1,219 generators / `pubstyle`) rather than starting from bare matplotlib defaults.

---

## Stage 1 · Real Data & Claim Intake (Anti-Hallucination Gate)
1. Collect the user's real data file (`.csv`, `.xlsx`, `.json`, `.parquet`) or verified metrics table, target journal/column width (single-column ~89 mm / 3.5 in, double-column ~183 mm / 7.2 in), and the **single headline scientific claim** the figure must establish.
2. Never fabricate data points, error bars, or baseline numbers. Explicitly record sample size (`n`) and uncertainty semantics (SD, SEM, 95% CI, IQR).

## Stage 2 · Retrieve Real Top-Journal Exemplars
Query the enriched 3,200-figure corpus before writing any plotting code:

```bash
# Fast canonical exemplar lookup (103 SigLIP-SO400M centroid templates)
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<chart type and scientific variables>" \
  --discipline <multidisciplinary|life_medicine|ai_cs|physics_astronomy|chemistry_materials|earth_climate|engineering_agriculture|econ_social> \
  --canonical-only --white-bg-only --top-k 5

# Full 3,200-figure search for fine-grained domain layout inspiration
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<chart type and scientific variables>" \
  --discipline <discipline> --chart-tag <archetype> --white-bg-only --top-k 5
```

Consult [`references/discipline_style_guide.md`](references/discipline_style_guide.md) to anchor target **aspect ratio**, **whitespace ratio (`62%–76%`)**, **muted saturation (`0.11–0.17`)**, and **multi-panel structure** to the target discipline's measured top-journal norms.

## Stage 3 · Lock the Figure Spec (Before Coding)
Write a concise spec block before generating code:
- **Dimensions**: exact `(width_in, height_in)` matching target discipline AR & column width, DPI `>= 300`.
- **Layout Grid**: `GridSpec` rows/cols, uniform `(a)`–`(f)` panel labels at equal inch offsets.
- **Visual Encoding**: exact variable → channel mapping (x, y, hue, shape, uncertainty band, raw-point layer).
- **Palette & Typography**: pure `#FFFFFF` canvas, Okabe–Ito or muted Nature-family palette, uniform journal typeface (`Arial/Helvetica` or `Times New Roman/Tinos` + CJK `SimSun/SimHei` fallback), body 7–9 pt, hard floor 6.0 pt, true Unicode minus `−`.
- **Schematic/Workflow Guard**: for any architecture/flowchart/block diagram, enforce `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform dark charcoal borders (`#232B33`, `0.95–1.25 pt`, never colored box borders), flat semantic pastel fills, and a single crisp framed legend.

## Stage 4 · Deterministic Local Rendering
- Render locally via Python (`matplotlib` / `seaborn` / `SciencePlots` / `pubstyle`) — **never** use AI image generation models for statistical charts or engineering architectures.
- Save **both** 300+ DPI PNG (`bbox_inches="tight"`, `facecolor="#FFFFFF"`) and vector PDF (`pdf.fonttype = 42`).

## Stage 5 · Adversarial Critic Loop (Mandatory, Max 5 Rounds)
Never deliver the first draft directly. Visually inspect the rendered image and run [`references/critic_rubric.md`](references/critic_rubric.md):
- **Round 1 (Correctness)**: verify every plotted metric, axis unit, error bar definition, panel letter order, and caption match against the real data.
- **Round 2 (Clarity & Anti-Clutter)**: eliminate label collisions, legend overlaps, top/right spines, decorative gradients, or floating clutter.
- **Round 3 (Top-Journal Alignment)**: compare side-by-side against Stage-2 retrieved CC-BY exemplars and empirical discipline benchmarks; upgrade weak chart encodings.
- Stop only when a full pass finds **zero** remaining defects, and report what each round fixed.
