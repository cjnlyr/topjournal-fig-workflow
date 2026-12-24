# topjournal-fig-workflow

[![Live Figure Explorer](https://img.shields.io/badge/Live%20Explorer-Browse%20Thumbnails-009E73)](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/)
[![Cross-Platform CI](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml/badge.svg)](https://github.com/cjnlyr/topjournal-fig-workflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code-MIT-0072B2.svg)](LICENSE)

**Publication-style Python plotting templates, a multi-panel figure composer, and a fast local PDF/PNG quality checker — no PyTorch, no GPU, and no corpus download required.**

Most researchers just want clean, colorblind-safe Matplotlib figures without overlapping labels, tiny fonts, or gray backgrounds. Start with **Tier 1** below in under a minute; the full workflow and reference figure library are strictly optional.

![Before and After: Default Matplotlib vs Multi-Panel Composition](docs/samples/modex_closed_loop_before_after.jpg)

---

## Pick Only What You Need (3 Lightweight Tiers)

| Tier | What It Gives You | Download / Dependencies |
| :--- | :--- | :--- |
| **1. Core (Recommended)** | **50 ready-to-use Python templates** (`300 DPI PNG` + editable Type-42 vector `PDF`) + **local figure checker** (`<60 ms` CPU) | Small repo clone + standard scientific Python (`pip install -r requirements.txt`). **No PyTorch, no corpus download.** Bundled checker weights are `118 KB` (pure NumPy). |
| **2. Full Paper Workflow** | Multi-panel `(a)–(f)` composer (`workflow/panel_composer.py`), palette/layout rotation to avoid repetitive figures (`workflow/diversity_engine.py`), and optional OriginPro CSV handoff (`workflow/origin_handoff.py`) | Same lightweight install. |
| **3. Optional Reference Corpus** | Browse **CC-BY / CC0 scientific figure thumbnails** online via **[GitHub Pages Explorer](https://cjnlyr.github.io/topjournal-fig-workflow/corpus_library/)** and pull only the categories or IDs you pick | **Optional.** Raw shards live on GitHub Releases — never downloaded unless you explicitly run `fetch_library.py`. |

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
from templates.extended_templates import plot_kaplan_meier_survival

png_path, pdf_path = plot_kaplan_meier_survival(
    times=[6, 12, 18, 24, 36, 48],
    events=[1, 0, 1, 0, 1, 0],
    groups=["Treatment", "Treatment", "Control", "Control", "Treatment", "Control"],
    title="Overall Survival by Group",
    out_stem=Path("my_survival"),
)
```

*(See all 50 functions across [`templates/topjournal_styles.py`](templates/topjournal_styles.py) `#1–#6`, [`templates/extended_templates.py`](templates/extended_templates.py) `#7–#18`, [`templates/extended_templates_v4b.py`](templates/extended_templates_v4b.py) `#19–#30`, and [`templates/extended_templates_v5.py`](templates/extended_templates_v5.py) `#31–#50`.)*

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

### 3. Combine panels into a `(a)–(d)` figure (Optional)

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

## Visual Preview of All 50 Built-In Templates

Rendered from clearly labeled **synthetic demo data** (MIT-licensed original code):

| Module | Templates | Gallery |
| :--- | :--- | :--- |
| `templates/topjournal_styles.py` | `#1–#6`: Raincloud+Delta, Pareto, Polar DNA Ring, Split-Triangle Matrix, 1:1 Architecture, Forest+Waterfall | [`invented_styles_gallery.jpg`](docs/samples/invented_styles_gallery.jpg) |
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

## Experimental: Isolated Aesthetic Scorer (`aesthetic/`)

To keep compliance checking and visual taste strictly separated, [`aesthetic/`](aesthetic/) lives in its own module with **zero shared weights, labels, or exit codes** with `critic/`.

- **L1 (pure CPU, no PyTorch)**: 5-axis composition score (`0–10`) for balance, data-ink restraint, hierarchy, palette harmony, and narrative richness:
  ```bash
  python -m aesthetic.score_aesthetic my_survival.png
  ```
- **L2 (optional weights bundled)**: `aesthetic/weights/aesthetic_ranker_v1.npz` (`13.8 KB`, trained independently on Colab T4 via [`colab/04_train_aesthetic_ranker_v1.ipynb`](colab/04_train_aesthetic_ranker_v1.ipynb) on frozen `SigLIP-SO400M` embeddings). Early v1 checkpoint (`137` compliant items: `93` CC-BY 4.0 Gold vs. `44` plain/borderline controls across `105` unique DOI/source groups) achieves **`OOF DOI-grouped ROC-AUC = 0.9052`** (`90.52%` pairwise preference accuracy).
- **Dataset expansion ongoing**: this is an **initial v1 release** — `24` of the `44` controls are default-Matplotlib baselines, and the dataset will continue growing with more real-world CC-BY 4.0 journal figures and compliant-but-plain controls across disciplines.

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
