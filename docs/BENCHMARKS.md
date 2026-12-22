# Benchmarks, Critic Training & Audit Records

This page collects detailed engineering metrics, training curves, and reproducible stress-test records moved out of the main [`README.md`](../README.md) so the front page stays concise and practical.

> **Important Caveat**: All automated Critic scores (`0–100`) are **internal rule + neural consistency metrics** trained against this repository's CC-BY corpus and synthetic/scripted degradations. They do **not** represent journal peer-review verdicts and do **not** detect statistical mistakes (e.g., wrong hypothesis tests, SD vs. SEM mislabeling, or cherry-picked baselines).

---

## 1. Local & Cloud Critic Models (`V5 Clean` vs `V4` vs `V3`)

Trained on **Google Colab Pro+ NVIDIA L4** using a strict DOI-disjoint and pair-disjoint 80/20 split across **`18,080` total samples** (`8,000` CC-BY figures + `8,000` 6-axis controlled degradations + `800` symmetric dual-scale Matplotlib pairs + `240` native 300-DPI wide pairs across **4 distinct layout families**: trajectory+bar, ROC/PR/calibration, heatmap+grouped bar, and 3-stage workflow+gains). Color defect cross-entropy loss was upweighted `1.45×`. **V5 Clean** (`2.04` CU, `0` active sessions) retrained from scratch strictly on the audited `v0.4-clean` whitelist (`0` `license_guard` hits, `0` purged items present, `3,558` DOIs; `0`-baseline bar charts fixed in wide layout 2).

| Model | Training Data | Holdout ROC-AUC | Journal Pair | Real-MPL Pair | Wide 300-DPI Pair | 7-Class Acc / Macro-F1 | Latency / Fig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier-1 · Deterministic + PyMuPDF** | Zero-training rules | — | — | `8/8` flawed caught, `0/8` FP | — | — | `~15 ms` (CPU) |
| **Tier-2A · 48d Pixel Critic V3** (`118 KB` `.npz`) | `12,800` (`v0.3`) | `0.9718` | `98.59%` | `100.0%` | `100.0%` (`100.0` vs `43.7`) | `91.92% / 0.9097` | `<10 ms` (NumPy) |
| **Tier-2A · 48d Pixel Critic V4** (`118 KB` `.npz`) | `18,080` (`v0.4`) | `0.9719` | `98.55%` | `100.0%` | `100.0%` (`100.0` vs `42.5`) | `92.15% / 0.9126` | `<10 ms` (NumPy) |
| **Tier-2A · 48d Pixel Critic V5 Clean** (`118 KB` `.npz`, bundled) | `18,080` (`v0.4-clean`) | **`0.9724`** | **`98.59%`** | `100.0%` | **`100.0%` (`100.0` vs `45.3`)** | `91.92% / 0.9109` | `<10 ms` (NumPy) |
| **Tier-2B · SigLIP-SO400M Fusion V3** | `12,800` (`v0.3`) | `0.9879` | `99.38%` | `100.0%` | `100.0%` (`100.0` vs `45.3`) | `96.06% / 0.9587` | `~120 ms` (GPU) |
| **Tier-2B · SigLIP-SO400M Fusion V4** | `18,080` (`v0.4`) | `0.9896` | `99.37%` | `100.0%` | `100.0%` (`100.0` vs `45.1`) | `95.74% / 0.9530` | `~120 ms` (GPU) |
| **Tier-2B · SigLIP-SO400M Fusion V5 Clean** | `18,080` (`v0.4-clean`) | **`0.9903`** | `99.27%` | `100.0%` | **`100.0%` (`100.0` vs `44.4`)** | **`96.21% / 0.9601`** | `~120 ms` (GPU) |
| **Tier-3 · Optional Visual Jev 4B** (`zero-shot`) | 96 held-out (`v0.2`) | `0.9819` | — | `100.0%` (`32/32`) | — | — | `0.45 s` (L4) |

- **NumPy `.npz` vs PyTorch `.pt` parity (V5 Clean)**: `max_diff = 1.821e-05` (`< 1e-4` gate).
- **Color defect recall (Tier-2B, V3 → V4 → V5 Clean)**: `85% → 89% → 90%` (`+5 pts`).
- Per-class recall (V5 Clean Fusion): `Clean 97%`, `Canvas 97%`, `Color 90%`, `Blur/Font 100%`, `Clip/Col 96%`, `Aspect/Leg 93%`, `Contrast/Toy 100%`.
- Exact machine-readable metrics: [`registry/critic_metrics_v05.json`](../registry/critic_metrics_v05.json) (prior V4: [`registry/critic_metrics_v04.json`](../registry/critic_metrics_v04.json)).

![V5 Clean Multi-Layout Critic ROC, Separation and Defect Recall](samples/critic_benchmark_curves_v05.png)

![Zero-Shot Visual Jev 4B Benchmark](samples/visual_jev_4b_benchmark.png)

---

## 2. Built-In Template Gallery Verification (50 Templates)

All 50 built-in templates were rendered from synthetic data, checked by the local Tier-1 + Tier-2A Critic (`0` text collisions, `0` box/bar overflows, `0` `DejaVu` fallbacks), and visually inspected:

- **Core 6** (`templates/topjournal_styles.py`): `6/6 PASS` (V5 Clean mean **`99.7/100`**; 5 templates at `100.0`, Forest+Waterfall `98.2`).
- **V4.0 `#7–#18`** (`templates/extended_templates.py`): `12/12 PASS` (V5 Clean mean **`99.9/100`**).
- **V4.1 `#19–#30`** (`templates/extended_templates_v4b.py`): `12/12 PASS` (V5 Clean mean **`99.95/100`**).
- **V5.0 `#31–#50`** (`templates/extended_templates_v5.py`): `20/20 PASS` (V5 Clean mean **`99.7/100`**).
- **Multi-Panel Composer `2×2` demo** (`workflow/panel_composer.py`): **`PASS 100.0`** (`L1 = 100.0`).
- **3-Round Battle Test** (`battle_test/run_battle_test.py` on real discipline DNA CSV, V5 Clean Critic): `R0 = 54.1 [FAIL]` → `R1 = 91.2 [PASS]` (raw L2 `70.0`, transparently flagged AR-guard) → `R2 = 100.0 [PASS]` (`p_clean = 0.959`).

---

## 3. Reproducible Stress-Test Suites (`tests/`)

```bash
python -u tests/stress_audit_400.py --batch all
python -u tests/stress_audit_wave3.py --batch all
python -u tests/stress_audit_v4.py
```

| Suite | Scope | Verified Result | Notes |
| :--- | :---: | :---: | :--- |
| `tests/stress_audit_100.py` | `R001–R120` (4 batches) | `120/120` (after fixes; baseline was `84/120`) | Adverse distributions, Linux fonts, CJK labels, Critic FP/FN checks |
| `tests/stress_audit_320.py` | `R121–R320` (4 batches) | `200/200` (baseline `246/320` combined) | `N=1` edge cases, fuzzing, hostile CSV/GB18030/JSON, rotated OBB |
| `tests/stress_audit_400.py` | `R321–R400` (Batch 9) | `80/80` (Ubuntu + Windows CI) | Nested multi-table JSON, box/narrow-bar overflow, high-pastel contrast |
| `tests/stress_audit_wave3.py` | `R401–R560` (Batches 10–12) | `160/160` | Subprocess CLIs, non-ASCII paths, corrupt ledger/PDF, `I;16`/CMYK modes |
| `tests/stress_audit_v4.py` | `V4-01..V4-24` | `24/24` (Ubuntu + Windows CI) | Extended templates, NaN guards, `cp1252` console safety, Origin handoff |

Note: Cross-OS GitHub Actions CI (`ubuntu-latest` + `windows-latest` × Python `3.11` / `3.12`) caught two real bugs invisible on local Windows Anaconda: `cp1252` stdout `UnicodeEncodeError` on `★` and taller `Noto Sans CJK SC` bounding boxes in `R326` on Ubuntu. Both were fixed and verified green.

---

## 4. Corpus Scope, Visual DNA & Licensing

See [`DATA_CARD.md`](../DATA_CARD.md) and [`NOTICE.md`](../NOTICE.md) for full details on:
- Open-access publisher skew (Springer Nature / Nature Portfolio, Copernicus EGU, PLOS, CC-BY arXiv; no closed-access *Science*/*Cell*/*PNAS*/*NEJM*/*Lancet*/*IEEE*/*ACM*)
- Per-figure third-party copyright & non-chart quality audit (`276` flagged/non-chart items purged across Passes 1–5: `259` copyright/privacy/BioRender/basemap + `14` AI demo/text-box images incl. `stop_sign.png` + `3` residual arXiv non-chart demos caught by V5.2 600-round audit — and replaced with native statistical figures; `7,997/8,000` SigLIP-SO400M indexed with `118` coarse / `223` fine centroids, `0/223` low-WB fine centroids; both license & arXiv non-chart filters enforced in CI)
- Mandatory `CC-BY-4.0 §3` derivative thumbnail modification disclosure and takedown policy.

![Empirical Archetypes Across 8 Disciplines](samples/discipline_archetype_heatmap.png)

---

## 5. V5.1 Empirical Color-Accessibility Calibration (`N = 8,000` / `6,133` Stat Subset)

Before choosing thresholds for `critic/color_accessibility_audit.py`, we measured all `8,000` clean CC-BY/CC0 figures (`6,133` white-background statistical charts excluding microscopy, geospatial, and 3D molecular images) using **Machado, Oliveira & Fernandes (2009)** linear-sRGB CVD simulation and WCAG 2.1 contrast (`registry/v51_empirical_calibration.json`):

| Metric (stat subset `N = 6,133`) | `p01` | `p05` | `p10` | `p50` | `p90` | `p95` | V5.1 Threshold & Why |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`wcag_min` vs `#FFFFFF`** (fills/lines) | `1.12` | `1.23` | `1.32` | `1.78` | `3.66` | `4.87` | `warn < 1.23` (`p05`); *pastel fills legitimately sit at 1.3–2.3, so textbook `3.0:1` would flag `81.7%` of Nature/OA charts!* (PDF **text** stays strict: `warn < 3.0`, `fail < 2.0`.) |
| **`gray_dl_min`** (pairwise `\|dL*\|`) | `0.00` | `0.39` | `0.78` | `4.31` | `18.04` | `27.45` | `warn < 0.8` (`p10`); *textbook `15` would flag `83.3%`.* |
| **`cvd_de_min`** (Machado 2009 `dE76`) | `1.34` | `4.19` | `5.48` | `12.14` | `40.90` | `60.82` | `warn < 5.5` (`p10`); `fail < 12.0` **only** when both saturated red & green collide. |
| **`rainbow_bins_strong`** (`>= 5%` share) | `0` | `0` | `0` | `3` | `5` | `6` | `warn >= 6` & `fail >= 7` **plus** full red+yellow/green+cyan+blue sweep (eliminates `viridis` false positives). |
| **`hyper_sat_frac`** (`S >= 0.75, V >= 0.25`) | `0.00` | `0.00` | `0.00` | `0.016` | `0.191` | `0.310` | `warn > 0.35` (`4.1%` tail). |

Verification (`tests/test_v51_integrity_a11y.py`): **`10/10` synthetic flaws/frauds caught**, **`4/4` clean controls passed (`0` high defects)**, **`50/50` built-in templates `PASS`**, Composer `2×2` `PASS 100.0`, and `battle_test` `R0=54.1 [FAIL] → R1=91.2 [PASS] → R2=100.0 [PASS]`.

---

## 6. V5.2 600-Round Adversarial Audit & Clean-Environment Check

A fresh 600-round V5.0/V5.1 stress sweep (`R001–R600`) across all 50 templates (English + CJK + edge data), `panel_composer`, `origin_handoff`, `diversity_engine`, `scientific_integrity_audit` (AST + live Figure), `color_accessibility_audit`, `license_guard`, `8,000`-row corpus hygiene, and CLIs surfaced **19 distinct root causes**, all resolved in V5.2:
- **Unicode Windows paths & color math** (`critic/color_accessibility_audit.py`): replaced `cv2.imread` with `np.fromfile` + `cv2.imdecode` (works on non-ASCII Windows paths), removed broken `vf <= 0.99` cap that dropped `#FF0000`, replaced quantized bin centers with exact pixel means, tuned `rainbow` yellow-green sweep (`0.05 → 0.035`), tuned red-green Machado-2009 threshold (`12.0 → 13.5`), and checked actual PDF background luminance before skipping pale text (`#E5E5E5` now caught!). Re-run: **`B4 100/100 PASS`**.
- **AST & Live Figure integrity** (`critic/scientific_integrity_audit.py`): fixed empty-string `PermissionError: '.'`, per-axis `bar`/`barh`/log tracking, negative `barh` truncation, `plt.cm.jet` / `mpl.colormaps['jet']` / `get_cmap('turbo')`, `dropna(inplace=True)` / chained `.to_numpy()` / `fillna()`, tuple break markers, 3-axis disjoint checks, and non-existent `.py` handling. Re-run: **`B3 100/100 PASS`**.
- **CLI & deterministic safety** (`critic/score_figure.py`, `critic/deterministic_audit.py`): non-zero exit code (`rc=1`) on `FAIL` (including `--script` `syntax_error`), clean `rc=2` on missing PNG (no Traceback), `cp1252`-safe `--json` (`ensure_ascii`), and `1×1` zero-`NaN` `edge_density`.
- **Workflow & template fixes**: `workflow/panel_composer.py` (CJK glyph font selection, RGBA composited on `#FFFFFF`, strict slot overflow `ValueError`), `workflow/origin_handoff.py` (`;` delimiter sniff, reject `.json`/non-positive `figsize`, `allow_nan=False`), `templates/extended_templates.py` (`plot_volcano_differential` keeps extreme-x callouts inside spines: `12/12 V4 gallery ALL_PASS=True`, seed `777` `PASS 97.8 col=0`), `crawler/license_guard.py` (case-sensitive `(?-i:...)` proper-noun credits + expanded publisher permission list + hyphenated NC/ND/SA), and `retrieve_exemplars.py` mtime-keyed cache (`852 ms → 350 ms`).
- **Residual arXiv cleanup**: purged `3` non-chart arXiv figures (`objaverse_banana.png`, dashcam frame, `Emergence World` 3D town) → replaced with `2` `npj Digital Medicine` + `1` `Communications Psychology` native charts (`8,000/8,000` bijection; enforced in CI).
- **Zero-PyTorch clean `venv` check**: fresh isolated `venv` (`torch installed: False`, `pip install -r requirements.txt`) passed `render_styles_gallery` (`6/6`), `test_v51_integrity_a11y.py`, `score_figure` (`100.0/100`), `fetch_library --dry-run`, and standalone `examples/01_raincloud_paired_delta.py` (`100.0/100`).
