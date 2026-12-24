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
