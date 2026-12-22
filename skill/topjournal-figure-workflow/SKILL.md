---
name: topjournal-figure-workflow
description: >-
  Self-contained, anti-convergence scientific figure workflow for researchers and AI
  agents. Grounded in 5,600 verified CC-BY/CC0 top-journal figures across 8 disciplines
  (54 journals, 2,212 DOIs, 31/32 fine-grained archetypes, 192 centroids), 18 built-in
  pure-Python figure templates (6 core + 12 V4 domain templates, plus optional OriginPro
  UTF-8-SIG handoff), an anti-convergence rotation engine, and a local zero-account CPU
  Critic (PyMuPDF vector OBB collision, box-overflow, glyph-tofu linter + <10 ms NumPy
  V3 multi-scale Pixel Critic). Use whenever planning, designing, coding, or auditing
  publication-ready scientific figures.
---

# Top-Journal Scientific Figure Workflow (Self-Contained · V4.0)

This skill replaces ad-hoc generic plotting with a **self-contained, user-facing, anti-convergence 6-stage closed loop**:
**Anti-Convergence Guard → Data Intake → Exemplar Retrieval → Spec Lock → Local 300 DPI Rendering → Adversarial Critic & Self-Check**.

No external accounts, API keys, freelance order templates, or cloud GPUs are required. Everything needed to plan, render, and audit publication-ready figures runs **100% locally on CPU**.

---

## Included Self-Contained Package Contents
- **5,600 verified CC-BY/CC0 top-journal figure records (`v0.3-corpus`)**: `700 × 8` disciplines, `2,212` unique articles/DOIs, `54` journals/collections (`registry/figures_metadata.parquet`, `registry/enriched_metadata.parquet` — 100% enriched, zero unindexed gap — `registry/canonical_exemplars.csv`, `registry/discipline_visual_dna.json`).
- **Full Fine-Grained Visual Index & Template Library (`corpus_library/`, V4.0)**: `110` coarse centroids + **`192` fine-grained `(discipline, fine_archetype)` centroids** across **`31/32` active fine archetypes** (`4,053` `seed_caption_siglip` + `1,547` `siglip_prototype`), mapped to all **`18` built-in templates** in `corpus_library/template_registry.json` (`python -m corpus_library.fetch_library --template <fn> | --fine-archetype <arch> | --fine-canonical-only`). Optional full `visual_index_so400m_v0.3-corpus.npz` (`(5600, 1152)` float16) is hosted on GitHub Releases.
- **Local Zero-Account Critic**:
  - **Tier-1 (`critic/deterministic_audit.py`, ~15 ms CPU)**: `PyMuPDF` exact 2D oriented-bounding-box (OBB) vector text-collision detection, closed-box/bar text-overflow detection (`box_text_overflow_count`), TTF `cmap` missing-glyph/tofu check, `DejaVu` / `<6 pt` / ASCII minus checks, pure `#FFFFFF` canvas, full-resolution dark-ink contrast (`ink_p05_full`), and edge clipping.
  - **Tier-2 Local (`critic/weights/topjournal_pixel_critic_v1.npz`, <10 ms CPU, pure NumPy/SciPy)**: **V3 multi-scale** 48-dim OpenCV neural critic trained on **12,800 samples** (`5,600` CC-BY + `5,600` 6-axis defects + `640` symmetric dual-scale Matplotlib pairs + `160` native 300-DPI width-matched wide pairs at `2,280–2,760 px`): **`val_auc = 0.9718`**, **`journal_pair = 98.59%`**, **`real_mpl_pair = 100.0%`**, **`wide_mpl_pair = 100.0%`** (`100.0` clean vs `43.7` flawed), **`defect_acc = 91.92%`**, **`defect_f1 = 0.9097`**. Bit-exact NumPy export (`max_diff = 1.51e-05`); requires **zero PyTorch install**.
  - **Optional Cloud Tier-2B / Vision Review**: `topjournal_siglip_critic_v1.pt` (`SigLIP-SO400M` + OpenCV Fusion V3: `val_auc = 0.9879`, `defect_acc = 96.06%`, `defect_f1 = 0.9587`, `wide_mpl_pair = 100.0%`) is hosted on GitHub Releases. If you have access to any vision-capable model (e.g., an image-reading tool or a self-hosted GPU critic such as `Visual Jev 4B`), run one extra qualitative review pass on the rendered PNG; if unavailable, skip it cleanly and rely on Tier-1 + Tier-2.
- **18 Built-In Publication Generators (`templates/topjournal_styles.py` + `templates/extended_templates.py`)**: 6 core composites (`raincloud`, `pareto`, `polar_dna_ring`, `split_triangle`, `stage_architecture`, `forest_waterfall`) + 12 V4.0 domain templates (`kaplan_meier_survival`, `clustered_heatmap_annotated`, `volcano_differential`, `umap_embedding_density`, `event_study_did`, `roc_pr_calibration`, `sankey_alluvial_flow`, `ternary_phase_simplex`, `ridgeline_joyplot`, `timeseries_ci_ribbon`, `dumbbell_slope_paired`, `spectra_peak_deconv` for XPS/XRD/Raman/FTIR peak fitting). All run pure CPU Python/Matplotlib/SciPy, plus optional zero-license **OriginPro UTF-8-SIG handoff export** (`workflow/origin_handoff.py`) and optional external template folder bridge (`SCIENTIFIC_FIGURES_ROOT`).
- **Runnable Examples (`examples/`)**: 3 self-contained scripts using clearly labeled **synthetic demonstration data** + pre-rendered sample PNG/PDF pairs (all **100.0 / 100 `PASS`** on V3 Critic):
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
Consult [`references/discipline_style_guide.md`](references/discipline_style_guide.md) to align target **aspect ratio**, **whitespace (`64.7%–75.5%`)**, **saturation (`0.107–0.158`)**, and **multi-panel structure**.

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
