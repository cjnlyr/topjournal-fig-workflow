# Empirical Discipline Style Guide (V1 Baseline — Updated Post-Harvest & Colab Mining)

This guide translates top-journal conventions across all 8 corpus disciplines into concrete matplotlib/plotting constraints. Exact empirical metrics (median aspect ratios, white-canvas fractions, dominant palettes, and SigLIP archetype shares) are populated automatically from `registry/dataset_stats.json` and Colab's `discipline_visual_dna.json`.

## Universal Top-Journal Non-Negotiables
- **Canvas**: Pure flat white `#FFFFFF` (except genuine dark-field microscopy/astronomy images).
- **Spines**: Remove top and right spines on 2D axes; thin dark charcoal left/bottom spines (`#232B33`, `0.8–1.0 pt`), outward ticks.
- **Typography**: Consistent sans-serif (`Arial / Helvetica`) or journal serif (`Times New Roman / Tinos`) + CJK fallback (`SimSun` / `SimHei`); never default `DejaVu Sans`; hard floor >= `6.0 pt`; true Unicode minus (`−`).
- **Colorblind Safety**: Prefer Okabe–Ito (`#0072B2`, `#D55E00`, `#009E73`, `#CC79A7`, `#E69F00`, `#56B4E9`, `#7F7F7F`) or muted Nature-family palettes; sequential heatmaps in `Blues`/`viridis`/`cividis`; diverging in `RdBu_r`/`PuOr`.
- **Schematics & Architectures**: Mandatory `ax.set_aspect("equal")` with physically matched `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`pad=0.0, rounding_size=0.055~0.075`), uniform dark charcoal outlines (`#232B33`, `0.95–1.25 pt`), flat semantic pastel fills, single crisp framed legend.

## Discipline-Specific Archetype Anchors
1. **`multidisciplinary` (*Nature*, *Nature Communications*)**: Dense 4–6 panel asymmetric grids (`a`–`f`) pairing a schematic/overview panel with raw-plus-summary statistics and high-contrast annotations.
2. **`life_medicine` (*Nature Methods*, *Nature Medicine*, *Nature Biotechnology*, *PLOS Biology*)**: Violin/raincloud/strip plots over raw points, UMAP/volcano/enrichment panels, Kaplan-Meier survival curves with risk tables, ROC/PR curves with shaded CIs.
3. **`ai_cs` (*Nature Machine Intelligence*, *Nature Computational Science*, arXiv CC-BY)**: Clean left-to-right pipeline diagrams (`(a)|(b)|(c)`), Pareto accuracy-vs-FLOPs/latency scatter plots, ablation grouped bars/heatmaps, training convergence bands.
4. **`physics_astronomy` (*Nature Physics*, *Communications Physics*, arXiv CC-BY)**: High-precision spectra/phase diagrams with inset zooms, dual-axis physical units, log-log scaling laws with slope triangles, crisp error-bar overlays.
5. **`chemistry_materials` (*Nature Chemistry*, *Nature Materials*, *Communications Chemistry*, *npj Computational Materials*)**: XRD/Raman/UV-Vis stacked spectra, parity scatter plots (`R²`/`MAE` inset), property-space Ashby/contour maps, phase stability diagrams.
6. **`earth_climate` (*Nature Climate Change*, *Communications Earth & Environment*, Copernicus *ACP/ESSD/HESS*)**: Equal-area/Robinson global projections with bottom horizontal colorbars, multi-model ensemble envelopes (`mean ± 1 SD`), Taylor/climatology panels.
7. **`engineering_agriculture` (*Nature Energy*, *Nature Sustainability*, *Nature Food*, *Communications Engineering*)**: System efficiency/yield trade-off scatters, Sankey/material-flow diagrams, lifecycle/stacked breakdowns, field-trial paired trajectories.
8. **`econ_social` (*Nature Human Behaviour*, *Humanities & Social Sciences Communications*, arXiv Econ/Stat)**: Coefficient forest plots with 95% CIs and zero reference line, event-study/DiD trajectories, binned scatter/threshold regression plots, choropleth maps.
