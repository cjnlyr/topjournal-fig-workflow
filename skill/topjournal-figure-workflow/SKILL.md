---
name: topjournal-figure-workflow
description: >-
  Self-contained, anti-convergence scientific figure workflow for researchers and AI
  agents. Grounded in 4,000 verified CC-BY/CC0 top-journal figures across 8 disciplines
  (53 journals, 1,530 DOIs), 6 curated/invented composite figure generators, an
  anti-convergence rotation engine, and a local zero-account CPU Critic (PyMuPDF vector
  OBB collision, box-overflow, glyph-tofu linter + <40 ms NumPy V2 Pixel Critic). Use
  whenever planning, designing, coding, or auditing publication-ready scientific figures.
---

# Top-Journal Scientific Figure Workflow (Self-Contained · V2.1)

This skill replaces ad-hoc generic plotting with a **self-contained, user-facing, anti-convergence 6-stage closed loop**:
**Anti-Convergence Guard → Data Intake → Exemplar Retrieval → Spec Lock → Local 300 DPI Rendering → Adversarial Critic & Self-Check**.

No external accounts, API keys, freelance order templates, or cloud GPUs are required. Everything needed to plan, render, and audit publication-ready figures runs **100% locally on CPU**.

---

## Included Self-Contained Package Contents
- **4,000 verified CC-BY/CC0 top-journal figure records (`v0.2-corpus`)**: `500 × 8` disciplines, `1,530` unique articles/DOIs, `53` journals/collections (`registry/figures_metadata.parquet`, `registry/canonical_exemplars.csv`, `registry/discipline_visual_dna.json`).
- **Flagship Visual Index Metadata**: `103` canonical `discipline × chart_type` centroid exemplars indexed via `ViT-SO400M-14-SigLIP-384` (optional full `visual_index_so400m_v0.2-corpus.npz` hosted on GitHub Releases).
- **Local Zero-Account Critic**:
  - **Tier-1 (`critic/deterministic_audit.py`, ~15 ms CPU)**: `PyMuPDF` exact 2D oriented-bounding-box (OBB) vector text-collision detection, closed-box/bar text-overflow detection (`box_text_overflow_count`), TTF `cmap` missing-glyph/tofu check, `DejaVu` / `<6 pt` / ASCII minus checks, pure `#FFFFFF` canvas, full-resolution dark-ink contrast (`ink_p05_full`), and edge clipping.
  - **Tier-2 Local (`critic/weights/topjournal_pixel_critic_v1.npz`, <10 ms CPU, pure NumPy/SciPy)**: V2 48-dim OpenCV neural critic trained on 8,960 samples (`val_auc = 0.9682`, `journal_pair = 99.50%`, `real_mpl_pair = 100.0%`, `defect_f1 = 0.8925`). Requires **zero PyTorch install**.
  - **Optional Vision Review**: If you have access to any vision-capable model (e.g., an image-reading tool or a self-hosted GPU critic such as `Visual Jev 4B`), run one extra qualitative review pass on the rendered PNG; if unavailable, skip it cleanly and rely on Tier-1 + Tier-2.
- **6 Built-In Publication Generators (`templates/topjournal_styles.py`)**: Self-contained 300 DPI PNG + Type-42 vector PDF builders (with optional bridge to an external template folder via `SCIENTIFIC_FIGURES_ROOT` if installed locally).
- **Runnable Examples (`examples/`)**: 3 self-contained scripts using clearly labeled **synthetic demonstration data** + pre-rendered sample PNG/PDF pairs:
  - [`examples/01_raincloud_paired_delta.py`](examples/01_raincloud_paired_delta.py)
  - [`examples/02_polar_dna_ring.py`](examples/02_polar_dna_ring.py)
  - [`examples/03_stage_architecture.py`](examples/03_stage_architecture.py)

---

## Stage 0 · Anti-Convergence & Anti-Path-Dependence Guard
Prevent consecutive figures in a paper from collapsing into a single repetitive template:
1. Run `python -m workflow.modex_loop plan --record-ledger ...` so **MMR exemplar reranking** + `workflow/diversity_engine.py` (`used_styles_ledger.json`) cool down recently used palettes, topologies, encodings, and exemplar DOIs.
2. Rotate across **6 restrained, colorblind-safe palette families** (`okabe_ito_classic`, `nature_npg_muted`, `science_aaas_crisp`, `lancet_clinical_slate`, `copernicus_earth_terracotta`, `editorial_monochrome_accent`), **5 canvas topologies**, and **8 encoding grammars** (with automatic encoding-to-topology coupling, e.g., `stage_architecture_1to1` → `wide_1x3_stage_strip`).
3. Review the **3 divergent visual options (`Option_A / B / C`)** and document why the selected encoding matches the data best.

## Stage 1 · Data & Claim Intake (Anti-Hallucination Gate)
1. Load your real data file (`.csv` UTF-8/GB18030/semicolon/TSV, `.xlsx`, `.parquet`, `.jsonl`, or flat/nested multi-table `.json`), target column width (single-column ~89 mm / 3.5 in, double-column ~183 mm / 7.2–7.6 in), and the **single headline scientific claim**.
2. Never fabricate points, error bars, or baselines. Record sample size (`n`) and uncertainty definition (SD, SEM, 95% CI, IQR).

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
Consult [`references/discipline_style_guide.md`](references/discipline_style_guide.md) to align target **aspect ratio**, **whitespace (`62%–76%`)**, **saturation (`0.11–0.17`)**, and **multi-panel structure**.

## Stage 3 · Lock the Figure Spec (Before Coding)
- **Dimensions**: `(width_in, height_in)` matched to discipline AR & column width, `DPI >= 300`.
- **Layout Grid**: `GridSpec` rows/cols, uniform `(a)–(f)` panel labels.
- **Visual Encoding**: exact variable → channel mapping (x, y, hue, marker shape, uncertainty band, raw-point overlay).
- **Canvas & Typography**: pure `#FFFFFF` canvas, rotated colorblind-safe palette, `Arial/Helvetica/Liberation Sans` (auto-promotes a glyph-complete CJK font when non-ASCII labels are present and converts Unicode super/subscripts cleanly to `stixsans` mathtext), body 7–9 pt, hard floor 6.0 pt, true Unicode minus `−`.
- **Schematic/Workflow Guard**: `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform charcoal outlines (`#232B33`, `0.95–1.25 pt`, never colored outlines), flat semantic pastel fills, and wrapped centered text staying strictly inside box borders.

## Stage 4 · Deterministic Local Rendering
- Render programmatically in Python (`matplotlib` / `seaborn` / `templates/topjournal_styles.py`) — never use generative image models for statistical charts or technical schematics.
- Export **both** `300+ DPI PNG` (`bbox_inches="tight"`, `facecolor="#FFFFFF"`) and editable vector `PDF` (`pdf.fonttype = 42`).

## Stage 5 · Adversarial Critic Loop & Final Self-Check (Max 5 Rounds)
Never deliver the first draft directly:
```bash
python -m critic.score_figure out.png --pdf out.pdf --discipline <discipline>
```
- **Hard Pass Gate**: `PASS` (`final_score >= 85.0`, `high_severity_defects == 0`, `text_collision_count == 0`, `box_text_overflow_count == 0`, `missing_glyph_count == 0`, `has_dejavu_fallback == False`, `neural_overall_score >= 75.0`).
- **Round 1 (Correctness & Geometry)**: fix any OBB text collisions, box/bar overflows, missing glyphs, clipped edges, or unit/data mismatches.
- **Round 2 (Clarity & Anti-Clutter)**: strip redundant borders/legends, lower excessive saturation, tighten sparse panels.
- **Round 3 (Optional Vision Review & Self-Check)**: inspect the final PNG visually (using any available vision model; skip if none is available), compare against retrieved CC-BY exemplars, and confirm every item in [`references/critic_rubric.md`](references/critic_rubric.md).
- Report how many rounds were run and exactly what each round fixed.
