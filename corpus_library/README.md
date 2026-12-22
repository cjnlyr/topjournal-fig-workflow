# Top-Journal Fine-Grained Reference & Template Library (`5,600` Figures · `v0.3-corpus` · V4.0)

Categorized browse & on-demand fetch index covering **all `5,600` verified CC-BY/CC0 top-journal figures** across **`8` disciplines × `31` active fine-grained archetypes** (`16` coarse SigLIP classes, **`192` fine canonical centroids**), directly mapped to **`18` built-in pure-Python templates**.

> **Zero-Bloat Git Design**: Raw `.webp` images (`639.51 MB`) remain on [GitHub Release `v0.3-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.3-corpus). Lightweight indexes live right here in Git, and `fetch_library.py` pulls and auto-sorts **only what you ask for** into `<out>/<discipline>/<fine_archetype>/<figure_id>.webp` plus a `manifest.json`.

> **Interactive HTML Explorer**: Open [`corpus_library/index.html`](index.html) directly in any browser (zero server, zero CDN, works offline via `file://` or GitHub Pages) to inspect the **7-step indexing pipeline**, filter live across discipline × fine archetype × template × provenance × aspect ratio × white canvas %, check figures into a **Selection Cart**, and copy exact `--ids` / `--ids-file` pull commands.

## Quick Pull Commands

```bash
# 1. Print full discipline x fine-archetype x template matrix (offline, instant)
python -m corpus_library.fetch_library --list

# 2. Pull figures matching ANY built-in Python template (e.g., Kaplan-Meier survival)
python -m corpus_library.fetch_library --template plot_kaplan_meier_survival --limit 15 --out corpus_library/downloaded

# 3. Pull figures by fine-grained archetype (e.g., XPS/XRD/Raman spectra or DID event studies)
python -m corpus_library.fetch_library --fine-archetype spectra_xrd_ftir_waveform --discipline chemistry_materials --limit 20 --out corpus_library/downloaded

# 4. Pull ALL 192 fine-grained canonical centroids across 8 disciplines
python -m corpus_library.fetch_library --fine-canonical-only --out corpus_library/downloaded

# 5. Pull by English or Chinese keyword search
python -m corpus_library.fetch_library --query "volcano differential expression" --discipline life_medicine --limit 10 --out corpus_library/downloaded
```

## 18 Built-In Python Templates Mapped to `5,600` Real Figures (`by_template/`)

| Built-In Python Function | Matched Figs | Fine Centroids ★ | Catalog |
| :--- | :---: | :---: | :--- |
| **`plot_nature_stage_architecture`** | 1485 | 22 | [`by_template/plot_nature_stage_architecture.md`](by_template/plot_nature_stage_architecture.md) |
| **`plot_spectra_peak_deconv`** | 659 | 14 | [`by_template/plot_spectra_peak_deconv.md`](by_template/plot_spectra_peak_deconv.md) |
| **`plot_raincloud_paired_delta`** | 649 | 23 | [`by_template/plot_raincloud_paired_delta.md`](by_template/plot_raincloud_paired_delta.md) |
| **`plot_timeseries_ci_ribbon`** | 407 | 8 | [`by_template/plot_timeseries_ci_ribbon.md`](by_template/plot_timeseries_ci_ribbon.md) |
| **`plot_pareto_efficiency_frontier`** | 295 | 13 | [`by_template/plot_pareto_efficiency_frontier.md`](by_template/plot_pareto_efficiency_frontier.md) |
| **`plot_clustered_heatmap_annotated`** | 289 | 10 | [`by_template/plot_clustered_heatmap_annotated.md`](by_template/plot_clustered_heatmap_annotated.md) |
| **`plot_dumbbell_slope_paired`** | 278 | 14 | [`by_template/plot_dumbbell_slope_paired.md`](by_template/plot_dumbbell_slope_paired.md) |
| **`plot_forest_waterfall_attribution`** | 274 | 18 | [`by_template/plot_forest_waterfall_attribution.md`](by_template/plot_forest_waterfall_attribution.md) |
| **`plot_split_triangle_dual_matrix`** | 237 | 11 | [`by_template/plot_split_triangle_dual_matrix.md`](by_template/plot_split_triangle_dual_matrix.md) |
| **`plot_ternary_phase_simplex`** | 233 | 12 | [`by_template/plot_ternary_phase_simplex.md`](by_template/plot_ternary_phase_simplex.md) |
| **`plot_umap_embedding_density`** | 191 | 7 | [`by_template/plot_umap_embedding_density.md`](by_template/plot_umap_embedding_density.md) |
| **`plot_ridgeline_joyplot`** | 187 | 8 | [`by_template/plot_ridgeline_joyplot.md`](by_template/plot_ridgeline_joyplot.md) |
| **`plot_volcano_differential`** | 140 | 6 | [`by_template/plot_volcano_differential.md`](by_template/plot_volcano_differential.md) |
| **`plot_sankey_alluvial_flow`** | 125 | 12 | [`by_template/plot_sankey_alluvial_flow.md`](by_template/plot_sankey_alluvial_flow.md) |
| **`plot_roc_pr_calibration`** | 80 | 7 | [`by_template/plot_roc_pr_calibration.md`](by_template/plot_roc_pr_calibration.md) |
| **`plot_kaplan_meier_survival`** | 46 | 3 | [`by_template/plot_kaplan_meier_survival.md`](by_template/plot_kaplan_meier_survival.md) |
| **`plot_polar_dna_reference_ring`** | 24 | 4 | [`by_template/plot_polar_dna_reference_ring.md`](by_template/plot_polar_dna_reference_ring.md) |
| **`plot_event_study_did`** | 1 | 0 | [`by_template/plot_event_study_did.md`](by_template/plot_event_study_did.md) |

## `31` Active Fine-Grained Archetypes (`by_fine_archetype/`)

| Fine Archetype | Figures | Fine ★ | Seed / SigLIP-Proto | Built-In Template | Catalog |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `pipeline_architecture_schematic` | 1003 | 8 | 742 / 261 | `plot_nature_stage_architecture` | [`by_fine_archetype/pipeline_architecture_schematic.md`](by_fine_archetype/pipeline_architecture_schematic.md) |
| `spectra_xrd_ftir_waveform` | 483 | 8 | 411 / 72 | `plot_spectra_peak_deconv` | [`by_fine_archetype/spectra_xrd_ftir_waveform.md`](by_fine_archetype/spectra_xrd_ftir_waveform.md) |
| `mechanism_pathway_diagram` | 446 | 8 | 360 / 86 | `plot_nature_stage_architecture` | [`by_fine_archetype/mechanism_pathway_diagram.md`](by_fine_archetype/mechanism_pathway_diagram.md) |
| `timeseries_ci_ribbon` | 407 | 8 | 300 / 107 | `plot_timeseries_ci_ribbon` | [`by_fine_archetype/timeseries_ci_ribbon.md`](by_fine_archetype/timeseries_ci_ribbon.md) |
| `microscopy_histology_imaging` | 316 | 8 | 275 / 41 | `plot_raincloud_paired_delta` | [`by_fine_archetype/microscopy_histology_imaging.md`](by_fine_archetype/microscopy_histology_imaging.md) |
| `geospatial_choropleth_map` | 266 | 7 | 108 / 158 | `plot_clustered_heatmap_annotated` | [`by_fine_archetype/geospatial_choropleth_map.md`](by_fine_archetype/geospatial_choropleth_map.md) |
| `scatter_ols_marginal` | 258 | 8 | 206 / 52 | `plot_pareto_efficiency_frontier` | [`by_fine_archetype/scatter_ols_marginal.md`](by_fine_archetype/scatter_ols_marginal.md) |
| `heatmap_correlation_matrix` | 224 | 8 | 183 / 41 | `plot_split_triangle_dual_matrix` | [`by_fine_archetype/heatmap_correlation_matrix.md`](by_fine_archetype/heatmap_correlation_matrix.md) |
| `grouped_stacked_benchmark_bar` | 222 | 8 | 179 / 43 | `plot_dumbbell_slope_paired` | [`by_fine_archetype/grouped_stacked_benchmark_bar.md`](by_fine_archetype/grouped_stacked_benchmark_bar.md) |
| `boxplot_jitter_swarm` | 218 | 8 | 181 / 37 | `plot_raincloud_paired_delta` | [`by_fine_archetype/boxplot_jitter_swarm.md`](by_fine_archetype/boxplot_jitter_swarm.md) |
| `phase_diagram_3d_surface` | 201 | 7 | 66 / 135 | `plot_ternary_phase_simplex` | [`by_fine_archetype/phase_diagram_3d_surface.md`](by_fine_archetype/phase_diagram_3d_surface.md) |
| `umap_tsne_embedding` | 191 | 7 | 166 / 25 | `plot_umap_embedding_density` | [`by_fine_archetype/umap_tsne_embedding.md`](by_fine_archetype/umap_tsne_embedding.md) |
| `ridgeline_density_ecdf` | 187 | 8 | 154 / 33 | `plot_ridgeline_joyplot` | [`by_fine_archetype/ridgeline_density_ecdf.md`](by_fine_archetype/ridgeline_density_ecdf.md) |
| `molecular_crystal_structure` | 176 | 6 | 106 / 70 | `plot_spectra_peak_deconv` | [`by_fine_archetype/molecular_crystal_structure.md`](by_fine_archetype/molecular_crystal_structure.md) |
| `forest_effect_size` | 143 | 6 | 82 / 61 | `plot_forest_waterfall_attribution` | [`by_fine_archetype/forest_effect_size.md`](by_fine_archetype/forest_effect_size.md) |
| `volcano_manhattan_differential` | 140 | 6 | 115 / 25 | `plot_volcano_differential` | [`by_fine_archetype/volcano_manhattan_differential.md`](by_fine_archetype/volcano_manhattan_differential.md) |
| `raincloud_violin_distribution` | 115 | 7 | 102 / 13 | `plot_raincloud_paired_delta` | [`by_fine_archetype/raincloud_violin_distribution.md`](by_fine_archetype/raincloud_violin_distribution.md) |
| `roc_pr_calibration_curve` | 80 | 7 | 54 / 26 | `plot_roc_pr_calibration` | [`by_fine_archetype/roc_pr_calibration_curve.md`](by_fine_archetype/roc_pr_calibration_curve.md) |
| `sankey_alluvial_flow` | 77 | 5 | 42 / 35 | `plot_sankey_alluvial_flow` | [`by_fine_archetype/sankey_alluvial_flow.md`](by_fine_archetype/sankey_alluvial_flow.md) |
| `ablation_sensitivity_grid` | 69 | 6 | 24 / 45 | `plot_forest_waterfall_attribution` | [`by_fine_archetype/ablation_sensitivity_grid.md`](by_fine_archetype/ablation_sensitivity_grid.md) |
| `waterfall_attribution_bridge` | 62 | 6 | 17 / 45 | `plot_forest_waterfall_attribution` | [`by_fine_archetype/waterfall_attribution_bridge.md`](by_fine_archetype/waterfall_attribution_bridge.md) |
| `lollipop_dumbbell_slope` | 56 | 6 | 45 / 11 | `plot_dumbbell_slope_paired` | [`by_fine_archetype/lollipop_dumbbell_slope.md`](by_fine_archetype/lollipop_dumbbell_slope.md) |
| `network_graph_chord` | 48 | 7 | 19 / 29 | `plot_sankey_alluvial_flow` | [`by_fine_archetype/network_graph_chord.md`](by_fine_archetype/network_graph_chord.md) |
| `survival_kaplan_meier` | 46 | 3 | 32 / 14 | `plot_kaplan_meier_survival` | [`by_fine_archetype/survival_kaplan_meier.md`](by_fine_archetype/survival_kaplan_meier.md) |
| `bubble_pareto_frontier` | 37 | 5 | 22 / 15 | `plot_pareto_efficiency_frontier` | [`by_fine_archetype/bubble_pareto_frontier.md`](by_fine_archetype/bubble_pareto_frontier.md) |
| `phylogenetic_hierarchical_tree` | 36 | 6 | 10 / 26 | `plot_nature_stage_architecture` | [`by_fine_archetype/phylogenetic_hierarchical_tree.md`](by_fine_archetype/phylogenetic_hierarchical_tree.md) |
| `ternary_simplex_contour` | 32 | 5 | 26 / 6 | `plot_ternary_phase_simplex` | [`by_fine_archetype/ternary_simplex_contour.md`](by_fine_archetype/ternary_simplex_contour.md) |
| `polar_radar_circos` | 24 | 4 | 12 / 12 | `plot_polar_dna_reference_ring` | [`by_fine_archetype/polar_radar_circos.md`](by_fine_archetype/polar_radar_circos.md) |
| `clustermap_dendrogram` | 23 | 3 | 5 / 18 | `plot_clustered_heatmap_annotated` | [`by_fine_archetype/clustermap_dendrogram.md`](by_fine_archetype/clustermap_dendrogram.md) |
| `confusion_table_matrix` | 13 | 3 | 8 / 5 | `plot_split_triangle_dual_matrix` | [`by_fine_archetype/confusion_table_matrix.md`](by_fine_archetype/confusion_table_matrix.md) |
| `event_study_did_trajectory` | 1 | 0 | 1 / 0 | `plot_event_study_did` | [`by_fine_archetype/event_study_did_trajectory.md`](by_fine_archetype/event_study_did_trajectory.md) |

## Browse by Discipline (`by_discipline/`)

| Discipline | Figures | Fine Centroids ★ | Shard Size | Catalog |
| :--- | :---: | :---: | :---: | :--- |
| **`ai_cs`** | 700 | 27 | 73.77 MB | [`by_discipline/ai_cs.md`](by_discipline/ai_cs.md) |
| **`chemistry_materials`** | 700 | 21 | 71.67 MB | [`by_discipline/chemistry_materials.md`](by_discipline/chemistry_materials.md) |
| **`earth_climate`** | 700 | 24 | 89.54 MB | [`by_discipline/earth_climate.md`](by_discipline/earth_climate.md) |
| **`econ_social`** | 700 | 26 | 55.76 MB | [`by_discipline/econ_social.md`](by_discipline/econ_social.md) |
| **`engineering_agriculture`** | 700 | 23 | 77.58 MB | [`by_discipline/engineering_agriculture.md`](by_discipline/engineering_agriculture.md) |
| **`life_medicine`** | 700 | 28 | 99.62 MB | [`by_discipline/life_medicine.md`](by_discipline/life_medicine.md) |
| **`multidisciplinary`** | 700 | 26 | 105.04 MB | [`by_discipline/multidisciplinary.md`](by_discipline/multidisciplinary.md) |
| **`physics_astronomy`** | 700 | 17 | 66.53 MB | [`by_discipline/physics_astronomy.md`](by_discipline/physics_astronomy.md) |

## Rebuild Index & HTML Explorer

```bash
python -m corpus_library.build_fine_index --visual-index <path/to/visual_index_so400m_v0.3-corpus.npz>
python -m corpus_library.build_catalog
python -m corpus_library.build_explorer
```
