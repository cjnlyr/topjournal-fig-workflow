# Aesthetic & Composition Scorer (`aesthetic/`)

An **independent**, explainable, pure-CPU aesthetic and composition scoring module (`0–10` scale), **strictly isolated** from the `critic/` compliance gate (`PASS / WARN / FAIL`, `0–100`).

## Why Isolation Matters

1. **Compliance vs. Craft**: `critic/` catches defects (blur, color casts, rainbow colormaps, clipping, aspect distortion, syntax/integrity bugs). `aesthetic/` measures visual hierarchy, balance, restraint, and palette harmony *among compliant figures*.
2. **Zero Regression / Zero Contamination**: `aesthetic/` never imports from `critic/`, shares zero weights or training labels, and never modifies `critic/score_figure.py` exit codes.
3. **Two-Stage Evaluation**: Always run the `critic/` gate first. Compare figures on `aesthetic/` only after they pass compliance.

## Usage

```bash
python -m aesthetic.score_aesthetic path/to/figure.png
python -m aesthetic.score_aesthetic path/to/figure.png --json
```

No PyTorch or GPU is required (`numpy`, `Pillow`, `opencv-python-headless` only).

## 5 Explainable Axes

1. `visual_balance`: Clean whitespace sweet spot, margin breathing room, and quadrant visual balance.
2. `data_ink_restraint`: White canvas purity, low box/gridline clutter, and clear ink contrast.
3. `type_hierarchy`: Structural legibility and absence of local micro-crowding hotspots.
4. `palette_harmony`: Restrained saturation, limited dominant hue families, and luminance separation.
5. `narrative_richness`: Balanced active content fill and publication-ready aspect ratio.

Axes synthesize design principles from Claus Wilke (*Fundamentals of Data Visualization*), Nicolas P. Rougier (*Scientific Visualization: Python & Matplotlib*), Bang Wong (*Nature Methods Points of View*), and direct-labeling practices from *Our World in Data*.

## Optional L2 Pairwise Ranker Weights (`aesthetic/weights/`)

Trained independently on Google Colab T4 GPU via `colab/04_train_aesthetic_ranker_v1.ipynb` using frozen `google/siglip-so400m-patch14-384` embeddings + strong L2-regularized logistic ranking (`C=0.05`, `class_weight="balanced"`), **strictly isolated from `critic/`**.

- Artifact: `aesthetic/weights/aesthetic_ranker_v1.npz` (`13,805` bytes, pure NumPy)
- Dataset: `137` compliant items (`93` CC-BY 4.0 Gold + `44` plain/borderline controls across `105` unique DOI/source groups)
- **5-Fold DOI-Grouped Cross-Validation** (`aesthetic/weights/aesthetic_metrics_v1.json`):
  - Fold 1: `0.9590` (`n=28`), Fold 2: `0.9545` (`n=28`), Fold 3: `0.9571` (`n=27`), Fold 4: `0.8294` (`n=27`), Fold 5: `0.9013` (`n=27`)
  - **OOF DOI-grouped ROC-AUC**: **`0.9052`**
  - **OOF Pairwise Preference Accuracy**: **`90.52%`**

*(Work-in-progress v1: the curated dataset will continue expanding with more real-world CC-BY 4.0 figures and compliant-but-plain journal controls across disciplines. Currently `24` of the `44` controls are clean default-Matplotlib baselines.)*

### V6.1 Multi-Publisher A/B Ablation (`aesthetic_ranker_v2.npz`)

Trained independently on Google Colab T4 GPU via `colab/05_train_aesthetic_ranker_v2.ipynb` across **159 resolution-normalized (`<=1280 px`) compliant items** (`105` CC-BY 4.0 Gold + `54` Controls: **`30` real non-synthetic plain/template/crowded/inconsistent-colorbar controls** + `24` default-Matplotlib baselines; `118` unique DOIs; `7` sources: *SpringerNature*, *PLOS Biol.*, *PLOS CompBiol.*, *PLOS Med.*, *Copernicus GMD*, *OWID*, *Synthetic_MPL*; `EGU_04` Esri watermark excluded).

| Model (`C`) | `ALL 159` OOF AUC | `REAL-ONLY` OOF AUC (`105` vs `30`) | `REAL-ONLY` Pair Acc | Fold AUCs |
| :--- | ---: | ---: | ---: | :--- |
| `SigLIP_only` (`0.05`) | `0.8143` | `0.6746` | `67.46%` | `[0.8545, 0.8250, 0.9127, 0.7591, 0.7120]` |
| `DeAI_12d_only` (`0.2`) | `0.7910` | `0.6381` | `63.81%` | `[0.8909, 0.7750, 0.7698, 0.8409, 0.7772]` |
| `SigLIP+DeAI_12d` (`0.05`) | `0.8152` | `0.6759` | `67.59%` | `[0.8545, 0.8292, 0.9087, 0.7636, 0.7174]` |
| **`SigLIP+3.5*DeAI_z` (`0.05`, exported)** | **`0.8226`** | **`0.6886`** | **`68.86%`** | `[0.8727, 0.8208, 0.9008, 0.7909, 0.7283]` |

**Key empirical takeaways:**
1. **De-AI visual features add real signal**: fusing the 12 interpretable De-AI features (`white_ratio`, `gray_wash`, `long_lines`, `quad_diff`, `edge_density`, `peak_speckle`, `accent_ratio`, `med_sat`, `luma_std`, `tab10_hit`, `dom_hues`, `aspect_ratio`) improved `SigLIP_only` on both `ALL` (`+0.0083`) and **`REAL-ONLY` (`+0.0140`)**. On its own, `DeAI_12d_only` beat `SigLIP_only` on 3 of the 5 folds.
2. **Why `v2` (`0.8226`) is lower than `v1` (`0.9052`)**: `v2` is **more honest**, not worse. Removing resolution shortcuts (`<=1280 px` normalization) and adding 10 hard real-world non-synthetic journal controls revealed that distinguishing good real journal figures from plain real journal figures (`REAL_ONLY_AUC = 0.6886`) is substantially harder than separating Nature PNGs from synthetic default-Matplotlib plots.
3. **Next lever**: split labels by `figure_role` (`overview_schematic` / `detail_schematic` / `evidence_multipanel` / `single_chart`) and collect within-category pairwise human judgments (`A > B`).

## Deterministic Rule Engine (`aesthetic/rule_engine.py`, V7.0)

Translates documented visualization guides (Nature, Science, Science Advances, Cell Press), Machado (2009) CVD math, and the 41-item De-AI checklist into auditable `pass / warn / fail / skip / manual` checks, **strictly isolated from `critic/`** (CLI always returns exit code `0` for valid images).

```bash
python -m aesthetic.score_aesthetic path/to/figure.png --deai --rules \
  --role data_chart --journal nature --pdf path/to/figure.pdf --script plot.py
```

Key capabilities: default-face detection (`tab10_hit`, `tab10_tint_hit`, `gray_wash`, closed 4-sided frames), accent area budget, Machado (2009) dominant-color CVD/grayscale separation, **3-second squint test (`squint_hierarchy_ratio`, 1/3 blur — `AUC_real = 0.7528` alone on `v66`!)**, role-gated `box_soup_risk` (exempt on `nn_architecture` and `data_chart`), official journal physical column/font-size checks, PDF `DejaVu`/raw-LaTeX/WCAG-AA text checks, and static script hygiene (`proplot`, `ggplot`/`darkgrid`, CJK+`$...$`, missing bare-Arial glyphs). Narrative rules (stranger test, AI disclosure) are surfaced honestly as `status="manual"`.

## V7.1 L2-Balanced Ranker v3 (`aesthetic_ranker_v3.npz`, 472 Items / 374 DOIs)

Trained on local **RTX 4050 Laptop GPU** (`timm/vit_so400m_patch14_siglip_384`, cached on `D:\`, `118s` encoding) across `aesthetic_bundle_v66.zip` (**`472` items**: `320` Gold [`304` real + `16` synth] / `152` Control [`112` real + `40` synth], `374` unique DOIs, `6` sources). Uses **unit-L2 balanced fusion** (`[unit_l2(SigLIP), alpha * unit_l2(zscore(DeAI_12d + BoxSoup_4d + SquintFrame_2d))]`) so handcrafted rule features cannot overwhelm `SigLIP` L2 energy.

| Model (`C=1.0`) | `ALL 472` OOF AUC | `REAL-ONLY` (`304G/112C`) | `REAL_SCHEM` | `V66` | `ZERO-SHOT PAIR` (`16` EN/ZH pairs, real-only train) | Fold AUCs |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `v2` baseline (`159` items) | `0.8226` | `0.6886` | — | — | — | — |
| `SigLIP_only` | `0.9029` | `0.8828` | `0.9619` | `0.9250` | `7/16 (43.8%)` | `[0.9393, 0.8785, 0.9204, 0.8806, 0.9044]` |
| `DeAI_12d_only` (CPU) | `0.8015` | `0.7781` | `0.7942` | `0.8556` | `5/16 (31.3%)` | `[0.8234, 0.8272, 0.8364, 0.7888, 0.7574]` |
| `DeAI18_SquintFrame_only` (CPU) | `0.8450` | `0.8031` | `0.8618` | `0.9444` | **`15/16 (93.8%)`** | `[0.8465, 0.8545, 0.8823, 0.8507, 0.8269]` |
| **`Sig+0.45*L2(DeAI18)` (exported)** | **`0.9182`** | **`0.8928`** | **`0.9608`** | **`0.9722`** | **`14/16 (87.5%)`** | `[0.9360, 0.8964, 0.9337, 0.9287, 0.9169]` |

- **Unbiased Nested 5-Fold GroupKFold**: **`ALL = 0.9212` | `REAL = 0.8979`** (confirms zero hyperparameter-selection overfitting).
- **Cross-Publisher Generalization (Leave-One-Publisher-Out, `LOPO`)**: `PLOS (73G/65C)` **`0.9627`**, `Copernicus EGU (24G/6C)` **`0.9167`**, `arXiv CC-BY (67G/17C)` **`0.8639`**.
- **Known Limitations (honest boundaries)**: `Springer Nature (83G/16C)` scores `0.5881` within-pub OOF (`0.4157` LOPO) and `OWID (12G/5C)` scores `0.3500` OOF (`0.3333` LOPO) — distinguishing subtle *Nature*-vs-*Nature* plain charts and dense-text OWID scatter plots still requires more hard same-publisher controls and pairwise human labels.
- Artifacts: `aesthetic/weights/aesthetic_ranker_v3.npz` (`8,172 B`, pure NumPy) + `aesthetic/weights/aesthetic_metrics_v3.json` (`4,341 B`). Note: CVD color-ramp metrics (`min_cvd_de`, `min_gray_dl`) were excluded from the ML vector after probing showed Simpson's-paradox correlation with color richness (`AUC_real = 0.3389`); they stay in `rule_engine.py` as accessibility checks.
