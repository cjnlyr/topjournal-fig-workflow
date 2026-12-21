---
name: topjournal-figure-workflow
description: >-
  Modex-style evidence-grounded scientific figure workflow backed by a multi-discipline
  CC-BY top-journal figure corpus (Nature Portfolio, PLOS, Copernicus EGU, arXiv CC-BY)
  and Colab-computed SigLIP visual index. Use whenever planning, designing, generating,
  or critically auditing publication-ready figures across multidisciplinary sciences,
  life/medicine, AI/CS, physics, chemistry/materials, earth/climate, engineering/agri,
  and economics/social sciences.
---

# Top-Journal Scientific Figure Workflow (Modex-Style Dual-Agent Skill)

This skill replaces ad-hoc generic plotting with a deterministic, exemplar-grounded 5-stage pipeline modeled after **Modex** (structured intake → exemplar retrieval → locked visual spec → local Python rendering → adversarial Critic loop).

## Stage 1 · Real Data & Claim Intake (Anti-Hallucination Gate)
1. Collect the user's real data file (`.csv`, `.xlsx`, `.json`, `.parquet`) or verified metrics table, target journal/column width (single-column ~89 mm / 3.5 in, double-column ~183 mm / 7.2 in), and the **single headline scientific claim** the figure must prove.
2. Never fabricate intermediate numbers, error bars, or baseline comparisons. Record exact sample sizes (`n`) and uncertainty definitions (SD, SEM, 95% CI, IQR).

## Stage 2 · Retrieve Real Top-Journal Exemplars
Query the harvested CC-BY top-journal corpus (`registry/figures_metadata.parquet` / `enriched_metadata.parquet`) before writing any plotting code:

```bash
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<your chart type and scientific variables>" \
  --discipline <multidisciplinary|life_medicine|ai_cs|physics_astronomy|chemistry_materials|earth_climate|engineering_agriculture|econ_social> \
  --white-bg-only --top-k 5
```

Extract concrete design constraints from the retrieved top-K real exemplars:
- **Canvas & aspect ratio** (`aspect_ratio`, panel grid structure `(a)|(b)|(c)`).
- **Palette discipline** (`dominant_hex_palette` + colorblind-safe Okabe–Ito / muted Nature-family ramps).
- **Information density** (raw points beneath summaries, marginal distributions, threshold lines, shared legends).
- **Discipline norms**: consult [`references/discipline_style_guide.md`](references/discipline_style_guide.md).

## Stage 3 · Lock the Figure Spec (Before Coding)
Write a concise spec block before coding:
- **Dimensions**: exact `(width_in, height_in)` and target DPI (`>= 300`).
- **Grid**: `GridSpec` rows/cols, panel labels `(a)`..`(f)` at uniform inch offsets.
- **Encoding**: exact variable → channel mapping (x, y, hue, marker shape, facet, uncertainty band).
- **Typography**: uniform journal face (`Arial/Helvetica` sans-serif or `Times New Roman/Tinos` serif + SimSun/SimHei CJK fallback), body 7–9 pt, hard floor 6.0 pt, true Unicode minus `−`.
- **Schematic/Workflow Guard**: for any architecture/flowchart/block diagram, enforce `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform dark charcoal outlines (`#232B33`, `0.95–1.25 pt`), and flat semantic pastel fills on pure `#FFFFFF` canvas.

## Stage 4 · Deterministic Local Rendering
- Render locally in Python (`matplotlib` / `seaborn` / `SciencePlots` / `pubstyle`, integrating with existing local template libraries when applicable) — **never** use AI raster image generators for quantitative charts or engineering schematics.
- Export **both** 300+ DPI PNG (`bbox_inches="tight"`, `facecolor="#FFFFFF"`) and vector PDF (`pdf.fonttype = 42`) for submission.

## Stage 5 · Adversarial Critic Loop (Mandatory, Max 5 Rounds)
Never deliver the first draft directly. Inspect the rendered image visually and apply [`references/critic_rubric.md`](references/critic_rubric.md):
- **Round 1 (Correctness)**: verify every plotted number, axis unit, error bar definition, panel order, and statistical label against the raw input data.
- **Round 2 (Clarity & Anti-Clutter)**: eliminate label collisions, legend overlaps, top/right spines, decorative gradients, or floating clutter.
- **Round 3 (Top-Journal Alignment)**: compare side-by-side against Stage-2 retrieved CC-BY exemplars; upgrade weak chart encodings (e.g., bar → strip+box/raincloud; dense curves → small multiples).
- Stop only when a full pass finds **zero** remaining defects, and report what each round fixed.
