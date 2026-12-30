# topjournal-fig-workflow

[![Live Figure Explorer](https://img.shields.io/badge/Live%20Explorer-Browse%20Thumbnails-009E73)](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/)
[![Cross-Platform CI](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml/badge.svg)](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-0072B2.svg)](LICENSE)

**57 Python publication figure templates, an offline interactive Figure Studio, a zero-PyTorch PDF/PNG quality checker, and an isolated De-AI rule engine + v3 aesthetic ranker — no GPU and no corpus download required.**

Most researchers just want clean, colorblind-safe Matplotlib figures without overlapping labels, tiny fonts, or default gray boxes. Start with **Tier 1** below in under a minute; the full paper workflow, offline Figure Studio, and 9,082-figure open-access corpus are strictly optional.

![Before and After: Default Matplotlib vs V7.1 Top-Journal Workflow](docs/samples/v71_before_vs_after.jpg)

## Aesthetic Scorer (Independent from the Compliance Gate)

`aesthetic/` scores composition on a 0–10 scale across five explainable axes (visual balance, data-ink restraint, type hierarchy, palette harmony, narrative richness), pure CPU, no PyTorch/GPU. It is **strictly isolated** from the `critic/` PASS/FAIL gate: the critic enforces hard standards, the aesthetic scorer only ranks craft and "anti-default" polish among figures that already pass.

![Live Before and After: Default Matplotlib vs Top-Journal + De-AI Rules](docs/samples/v61_deai_before_after.jpg)

Optional experimental L2 ranker weights ship in `aesthetic/weights/` (not wired into the default path; dataset expansion ongoing):
- **`v1`** (`13.8 KB`, `137` items): `SigLIP-SO400M`, `OOF DOI-grouped ROC-AUC = 0.9052`
- **`v2`** (`14.9 KB`, `159` resolution-normalized `<=1280 px` multi-publisher items across *SpringerNature*, *PLOS*, *Copernicus GMD*, and *OWID*, incl. **`30` real non-synthetic controls**): fusing **12 De-AI visual features** with `SigLIP-SO400M` improved both `ALL` (`0.8143 → 0.8226`) and **`REAL-ONLY` (`0.6746 → 0.6886`)**.
- **`v3`** (`8.2 KB`, `472` items / `374` unique DOIs across 6 sources, `timm/vit_so400m_patch14_siglip_384`): **unit-L2 balanced fusion** (`Sig + 0.45*L2(DeAI18)`, adding `BoxSoup_4d` + 3-second squint hierarchy + 4-side frame) reached **`ALL = 0.9182`**, **`REAL-ONLY = 0.8928`**, **`V66 = 0.9722`**, **`ZERO-SHOT PAIR = 14/16`**, and unbiased **Nested 5-Fold CV `0.9212 / 0.8979`** (LOPO: `PLOS 0.9627`, `Copernicus EGU 0.9167`, `arXiv CC-BY 0.8639`).

```bash
python -m aesthetic.score_aesthetic path/to/figure.png
```

See [`aesthetic/README.md`](aesthetic/README.md) for the full A/B ablation and caveats.

---

## Interactive Figure Studio, Data Advisor & Taste Memory (V6.2 · Offline)

Zero Electron, zero Node, zero PyTorch — runs locally in `<0.5 s` from the same lightweight install:

```bash
# 1. Interactive browser Studio (edit chart type, palette, mm width, fonts, grayscale, dual live meters, export PNG/PDF/SVG/.py)
python -m studio.server

# 2. Pre-plot data profiler, n<10 bar trap guard & stats/AI-disclosure checklist
python -m workflow.data_advisor your_data.csv

# 3. Persistent local taste memory (~/.topjournal/LIVING_STYLE_GUIDE.md, outside git)
python -m aesthetic.taste_memory --verdict approve --chart-type trajectory_focus_grey --palette focus_grey_blue --tags focus_grey clean_hierarchy

# 4. Standalone aesthetic + 12-d De-AI feature CLI (isolated from critic/)
python -m aesthetic.score_aesthetic path/to/figure.png --deai

# 5. Machado (2009) CVD ΔE, grayscale |ΔL*|, and WCAG 2.1 contrast palette auditor
python -m aesthetic.palette_audit "#2166AC,#D6604D,#64748B" --bg "#FFFFFF"

# 6. Deterministic aesthetic/De-AI rule engine (isolated from critic/, exit code 0)
python -m aesthetic.score_aesthetic path/to/figure.png --deai --rules --role data_chart --journal nature --pdf path/to/figure.pdf --script plot.py

# 7. Optional SigLIP + DeAI18 Ranker v3 inference (lazy-loads torch + timm only when --v3 is passed)
python -m aesthetic.score_aesthetic path/to/figure.png --rules --v3 --role data_chart
```

---

## Pick Only What You Need (3 Lightweight Tiers)

| Tier | What It Gives You | Download / Dependencies |
| :--- | :--- | :--- |
| **1. Core (Recommended)** | **57 ready-to-use Python templates & V6.3–V7.0 paradigms** (`300 DPI PNG` + editable Type-42 vector `PDF`) + **local figure checker** (`<60 ms` CPU) | Small repo clone + standard scientific Python (`pip install -r requirements.txt`). **No PyTorch, no corpus download.** Bundled checker weights are `118 KB` (pure NumPy). |
| **2. Full Paper Workflow & Studio** | Offline browser **Figure Studio** (`studio/server.py`), multi-panel `(a)–(f)` composer (`workflow/panel_composer.py`), **De-AI rule engine** + **ranker v3** (`aesthetic/`), palette/layout rotation (`workflow/diversity_engine.py`), and optional OriginPro CSV handoff (`workflow/origin_handoff.py`) | Same lightweight install (`<0.5 s` startup; zero Electron/Node). |
| **3. Optional Reference Corpus** | Browse **9,082 CC-BY / CC0 scientific figure thumbnails** online via **[GitHub Pages Explorer](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/)** and pull only the categories or IDs you pick | **Optional.** Raw shards live on GitHub Releases — never downloaded unless you explicitly run `fetch_library.py`. |

---

## Quickstart (Tier 1 · Templates + Local Checker)

```bash
git clone https://github.com/cjnlyr/topjournal-fig-workflow.git
cd topjournal-fig-workflow
pip install -r requirements.txt
```

### 1. Plot with any built-in template

```python
from pathlib import Path
from templates import list_templates, plot_kaplan_meier_survival

# Browse all 57 built-in templates directly from `templates`:
# print(list_templates(search="heatmap"))

png_path, pdf_path = plot_kaplan_meier_survival(
    times=[6, 12, 18, 24, 36, 48],
    events=[1, 0, 1, 0, 1, 0],
    groups=["Treatment", "Treatment", "Control", "Control", "Treatment", "Control"],
    title="Overall Survival by Group",
    out_stem=Path("my_survival"),
)
```

*(See all 57 functions across [`templates/topjournal_styles.py`](templates/topjournal_styles.py) `#1–#6`, [`templates/extended_templates.py`](templates/extended_templates.py) `#7–#18`, [`templates/extended_templates_v4b.py`](templates/extended_templates_v4b.py) `#19–#30`, [`templates/extended_templates_v5.py`](templates/extended_templates_v5.py) `#31–#50`, [`templates/shape_for_box.py`](templates/shape_for_box.py) `#51`, [`templates/v12_paradigms.py`](templates/v12_paradigms.py) `#52–#54`, and [`templates/notion_v70_templates.py`](templates/notion_v70_templates.py) `#55–#57`.)*

### 2. Check any PNG + PDF for layout issues locally

```bash
python -m critic.score_figure my_survival.png --pdf my_survival.pdf --script my_plot.py --discipline life_medicine
```

What the checker catches deterministically on CPU (`PyMuPDF` + `OpenCV` + `118 KB` NumPy net + optional AST `--script`):
- 2D oriented-bounding-box **text collisions** (including rotated labels)
- Text **overflowing rounded schematic boxes or narrow bars**
- Missing glyphs / **tofu boxes** (`□`) and `DejaVu Sans` fallbacks
- Non-white/tinted backgrounds, harsh contrast, clipped edges, tiny `<6 pt` text, ASCII hyphens used as minus signs
- **V5.1 static integrity & accessibility** (`critic/scientific_integrity_audit.py` + `critic/color_accessibility_audit.py`, calibrated on `6,133` white-bg CC-BY statistical charts): truncated non-zero bar baselines, `jet`/`rainbow` colormaps (AST + spectral pixel sweep, zero false positives on `viridis`), `twinx()` dual-axis warnings, `dropna()` silent line bridges, unmarked broken axes, PDF text WCAG `< 2.0:1`, grayscale `|dL*|`, and Machado (2009) red-green CVD collisions

### 3. Combine panels, "shape-for-box" diagrams, or the unified Morandi Earth palette (Optional)

![Unified Morandi Earth Palette Across 2D Heatmap, 3D Surface, Survival & Event Study](docs/samples/v64_morandi_earth_palette.jpg)

`MORANDI_EARTH` + `MORANDI_STYLES` + `get_morandi_cmaps()` + `style_clean_3d_axes()` live in [`templates/topjournal_styles.py`](templates/topjournal_styles.py) (and as the `morandi_earth` palette in `studio/`), locking consistent color roles across all figures with redundant line/marker encoding for grayscale print safety.

![Before and After: Legacy 6-Box Grid vs Declarative Shape-for-Box Architecture](docs/samples/v63_shape_for_box_architecture.jpg)

```python
from templates.shape_for_box import plot_shape_for_box_architecture

# Declarative EN/ZH schematic: semantic icons (table, corpus_cards, plot_canvas,
# shield_gate, radar_pentagon, neural_layers, database, stacked_files), 2x focus zone,
# dashed isolation barrier, and orthogonal planar connectors (zero legend soup).
# Legacy `plot_nature_stage_architecture()` remains intact for compatibility.
```

```python
from workflow.panel_composer import compose_multipanel

compose_multipanel(
    [("Survival", "panel_a.png"), ("ROC & Calibration", "panel_b.png"),
     ("Subgroup Forest", "panel_c.png"), ("Workflow", "panel_d.png")],
    layout="2x2",
    out_stem="figure_1_composite",
)
```

![Multi-Panel Composer 2x2 Demo](docs/samples/multipanel_composer_demo.jpg)

---

## Visual Preview of All 57 Built-In Templates & Paradigms

Rendered from clearly labeled **synthetic demo data** (MIT-licensed original code):

| Module | Templates | Gallery |
| :--- | :--- | :--- |
| `templates/topjournal_styles.py` | `#1–#6`: Raincloud+Delta, Pareto, Polar DNA Ring, Split-Triangle Matrix, 1:1 Architecture (legacy), Forest+Waterfall | [`invented_styles_gallery.jpg`](docs/samples/invented_styles_gallery.jpg) |
| `templates/shape_for_box.py` | **V6.3 Shape-for-Box De-AI Architecture** (10 semantic vector glyphs, 2× focus zone, isolation barrier, planar orthogonal arrows, EN+ZH) | [`v63_shape_for_box_architecture.jpg`](docs/samples/v63_shape_for_box_architecture.jpg) |
| `templates/v12_paradigms.py` | **V6.9 Double-Column Arial Paradigms** (`7.20 in`, `RdBu-8 + Slate`): 2D Error Crosshairs + `Pchip` Envelope, Top-Bar Dual-Encoded Heatmap, Paired Rank-Flip Heatmaps w/ RGB S-Curves | [`v69_paradigms_plate.jpg`](docs/samples/v69_paradigms_plate.jpg) |
| `templates/notion_v70_templates.py` | **V7.0 Radial Chord, Zero-Inflated & 3D Architecture**: Borderless Source-Colored Radial Chord + Microforms, Zero-Inflated Discrete vs. KDE Pitfall, 3D Tensor Pyramid w/ Pure-Vector Add/Gate Badges | [`v70_radial_chord_microforms.jpg`](docs/samples/v70_radial_chord_microforms.jpg) · [`v70_zero_inflated_discrete.jpg`](docs/samples/v70_zero_inflated_discrete.jpg) · [`v70_3d_tensor_architecture.jpg`](docs/samples/v70_3d_tensor_architecture.jpg) |
| `templates/extended_templates.py` | `#7–#18`: Kaplan–Meier, Clustered Heatmap, Volcano, UMAP, DID Event Study, ROC/PR/Calib, Sankey, Ternary, Ridgeline, Time-Series Zoom, Dumbbell, XPS Deconv | [`v4_extended_templates_gallery.jpg`](docs/samples/v4_extended_templates_gallery.jpg) |
| `templates/extended_templates_v4b.py` | `#19–#30`: Confusion Matrix, Radar, Stacked Area, Ashby Quadrant, UpSet, Bland–Altman, SHAP Waterfall, ECDF/Q–Q, Violin+Swarm, Lag CCF, Phylo Cladogram, Taylor | [`v4b_extended_templates_gallery.jpg`](docs/samples/v4b_extended_templates_gallery.jpg) |
| `templates/extended_templates_v5.py` | `#31–#50`: GO DotPlot, Manhattan, 4PL IC50, Cum. Incidence, scRNA DotPlot, Spec Curve, RDD, Lorenz/Gini, Marginal Effects, Scaling Law, Attention Map, Loss Landscape, Hyperparam Grid, Wind Rose, Stacked Spectra, Streamplot, Ternary Contour, Gantt, Box+ECDF, Subgroup Forest | [`v5_extended_templates_gallery.jpg`](docs/samples/v5_extended_templates_gallery.jpg) |

*(Why pure Python instead of OriginPro COM? OriginPro COM requires Windows and a paid license, breaking Linux/macOS and open CI. `workflow/origin_handoff.py` exports optional `UTF-8-SIG` CSVs + palette specs for manual OriginPro editing if desired.)*

---

## Optional: Reference Figure Library & AI Agent Skill

- **Browse thumbnails online (no clone needed)**: **[https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/)** — filter by discipline, visual type, or mapped Python template, then copy an exact pull command:
  ```bash
  python -m corpus_library.fetch_library --template plot_kaplan_meier_survival --limit 10 --out corpus_library/downloaded
  ```
- **Portable AI Agent Skill**: copy [`skill/topjournal-figure-workflow/`](skill/topjournal-figure-workflow/) (pure English, self-contained, 3 runnable synthetic examples) into your agent's skills folder.
- **Anti-convergence CLI** (`workflow/modex_loop.py`): rotate palettes/layouts across consecutive figures in a manuscript when planning a multi-figure paper.

---

## Honest Limitations

- **Not a scientific or statistical reviewer**: The automated score (`0–100`) only reflects visual/layout rules and consistency with our open-access reference corpus. It does **not** verify hypothesis tests, sample sizes, SD vs. SEM labels, dual-axis interpretation, or data honesty.
- **Open-access corpus bias**: Reference figures come strictly from `CC-BY` / `CC0` sources (primarily Springer Nature / Nature Portfolio, Copernicus EGU, PLOS, and CC-BY arXiv) — closed-access venues (*Science*, *Cell*, *PNAS*, *NEJM*, *Lancet*, *IEEE*, *ACM*) are not included.
- **Not a magic substitute for human inspection**: Always open the final exported PNG/PDF yourself before submitting.

---

## Further Reading & Records

- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Critic training details, V3/V4/V5 Clean ROC-AUC tables, cross-OS CI status, and stress-test logs
- **[`DATA_CARD.md`](DATA_CARD.md)** — Corpus composition, publisher skew, and compliance cleanup log
- **[`NOTICE.md`](NOTICE.md)** — MIT vs. CC-BY-4.0 attribution, thumbnail modification notice, and takedown policy
- **[`colab/`](colab/)** — Optional notebooks to rebuild embeddings or retrain the Critic on GPU
