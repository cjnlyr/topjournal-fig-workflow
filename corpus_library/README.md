# Top-Journal Fine-Grained Reference & Template Library (`8,000` Figures · `v0.4-clean` · V5.0)

Categorized browse & on-demand fetch index covering **all `8,000` clean CC-BY/CC0 top-journal figures** across **`8` disciplines × `31` active fine-grained archetypes** (`16` coarse SigLIP classes, **`226` fine canonical centroids**), alongside **`50` built-in pure-Python templates** (`23` directly mapped to corpus archetypes).

> **Zero-Bloat Git & Zero-404 Dual-Source Fetching**: Raw `.webp` images stay outside Git. `fetch_library.py` pulls `5,449` surviving clean figures from [GitHub Release `v0.3-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.3-corpus) (only extracting whitelisted clean IDs) and fetches the `2,551` newly added `v0.4-clean` figures directly from their verified open-access `image_source_url` into `<out>/<discipline>/<fine_archetype>/<figure_id>.webp` plus a `manifest.json`. *(Bulk `v0.4-clean` tarballs are not yet mirrored to Releases.)*

> **Interactive HTML Explorer**: Open [`corpus_library/index.html`](index.html) directly in any browser (zero server, zero CDN, works offline via `file://` or GitHub Pages) to browse thumbnails first, filter live across discipline × fine archetype × template × provenance × aspect ratio × white canvas %, check figures into a **Selection Cart**, and copy exact `--ids` / `--ids-file` pull commands.

## Quick Pull Commands

```bash
# 1. Print full discipline x fine-archetype x template matrix (offline, instant)
python -m corpus_library.fetch_library --list

# 2. Pull figures matching ANY mapped Python template (e.g., Kaplan-Meier survival)
python -m corpus_library.fetch_library --template plot_kaplan_meier_survival --limit 15 --out corpus_library/downloaded

# 3. Pull figures by fine-grained archetype (e.g., XPS/XRD/Raman spectra or DID event studies)
python -m corpus_library.fetch_library --fine-archetype spectra_xrd_ftir_waveform --discipline chemistry_materials --limit 20 --out corpus_library/downloaded

# 4. Pull ALL 226 fine-grained canonical centroids across 8 disciplines
python -m corpus_library.fetch_library --fine-canonical-only --out corpus_library/downloaded

# 5. Pull by English or Chinese keyword search
python -m corpus_library.fetch_library --query "volcano differential expression" --discipline life_medicine --limit 10 --out corpus_library/downloaded
```

## Mapped Built-In Python Templates (`23` mapped / `50` total in `templates/`)

| Built-In Python Function | Matched Figs | Fine Centroids ★ | Catalog |
| :--- | :---: | :---: | :--- |
| **`plot_nature_stage_architecture`** | 1764 | 16 | [`by_template/plot_nature_stage_architecture.md`](by_template/plot_nature_stage_architecture.md) |
| **`plot_spectra_peak_deconv`** | 799 | 15 | [`by_template/plot_spectra_peak_deconv.md`](by_template/plot_spectra_peak_deconv.md) |
| **`plot_raincloud_paired_delta`** | 528 | 16 | [`by_template/plot_raincloud_paired_delta.md`](by_template/plot_raincloud_paired_delta.md) |
| **`plot_timeseries_ci_ribbon`** | 474 | 8 | [`by_template/plot_timeseries_ci_ribbon.md`](by_template/plot_timeseries_ci_ribbon.md) |
| **`plot_split_triangle_dual_matrix`** | 443 | 8 | [`by_template/plot_split_triangle_dual_matrix.md`](by_template/plot_split_triangle_dual_matrix.md) |
| **`plot_ternary_phase_simplex`** | 430 | 14 | [`by_template/plot_ternary_phase_simplex.md`](by_template/plot_ternary_phase_simplex.md) |
| **`plot_clustered_heatmap_annotated`** | 365 | 12 | [`by_template/plot_clustered_heatmap_annotated.md`](by_template/plot_clustered_heatmap_annotated.md) |
| **`plot_dumbbell_slope_paired`** | 354 | 15 | [`by_template/plot_dumbbell_slope_paired.md`](by_template/plot_dumbbell_slope_paired.md) |
| **`plot_forest_waterfall_attribution`** | 350 | 13 | [`by_template/plot_forest_waterfall_attribution.md`](by_template/plot_forest_waterfall_attribution.md) |
| **`plot_pareto_efficiency_frontier`** | 334 | 8 | [`by_template/plot_pareto_efficiency_frontier.md`](by_template/plot_pareto_efficiency_frontier.md) |
| **`plot_umap_embedding_density`** | 323 | 8 | [`by_template/plot_umap_embedding_density.md`](by_template/plot_umap_embedding_density.md) |
| **`plot_volcano_differential`** | 323 | 7 | [`by_template/plot_volcano_differential.md`](by_template/plot_volcano_differential.md) |
| **`plot_violin_beeswarm_compact`** | 282 | 8 | [`by_template/plot_violin_beeswarm_compact.md`](by_template/plot_violin_beeswarm_compact.md) |
| **`plot_sankey_alluvial_flow`** | 259 | 16 | [`by_template/plot_sankey_alluvial_flow.md`](by_template/plot_sankey_alluvial_flow.md) |
| **`plot_ecdf_qq_diagnostics`** | 235 | 8 | [`by_template/plot_ecdf_qq_diagnostics.md`](by_template/plot_ecdf_qq_diagnostics.md) |
| **`plot_roc_pr_calibration`** | 176 | 8 | [`by_template/plot_roc_pr_calibration.md`](by_template/plot_roc_pr_calibration.md) |
| **`plot_kaplan_meier_survival`** | 137 | 6 | [`by_template/plot_kaplan_meier_survival.md`](by_template/plot_kaplan_meier_survival.md) |
| **`plot_confusion_matrix_annotated`** | 124 | 8 | [`by_template/plot_confusion_matrix_annotated.md`](by_template/plot_confusion_matrix_annotated.md) |
| **`plot_radar_spider_comparison`** | 94 | 8 | [`by_template/plot_radar_spider_comparison.md`](by_template/plot_radar_spider_comparison.md) |
| **`plot_waterfall_shap_bridge`** | 71 | 6 | [`by_template/plot_waterfall_shap_bridge.md`](by_template/plot_waterfall_shap_bridge.md) |
| **`plot_bubble_ashby_quadrant`** | 52 | 7 | [`by_template/plot_bubble_ashby_quadrant.md`](by_template/plot_bubble_ashby_quadrant.md) |
| **`plot_phylogenetic_cladogram`** | 49 | 8 | [`by_template/plot_phylogenetic_cladogram.md`](by_template/plot_phylogenetic_cladogram.md) |
| **`plot_event_study_did`** | 34 | 3 | [`by_template/plot_event_study_did.md`](by_template/plot_event_study_did.md) |

## `31` Active Fine-Grained Archetypes (`by_fine_archetype/`)

| Fine Archetype | Figures | Fine ★ | Seed / SigLIP-Proto | Built-In Template | Catalog |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `pipeline_architecture_schematic` | 1240 | 8 | 953 / 258 | `plot_nature_stage_architecture` | [`by_fine_archetype/pipeline_architecture_schematic.md`](by_fine_archetype/pipeline_architecture_schematic.md) |
| `spectra_xrd_ftir_waveform` | 587 | 8 | 487 / 84 | `plot_spectra_peak_deconv` | [`by_fine_archetype/spectra_xrd_ftir_waveform.md`](by_fine_archetype/spectra_xrd_ftir_waveform.md) |
| `mechanism_pathway_diagram` | 524 | 8 | 418 / 104 | `plot_nature_stage_architecture` | [`by_fine_archetype/mechanism_pathway_diagram.md`](by_fine_archetype/mechanism_pathway_diagram.md) |
| `timeseries_ci_ribbon` | 474 | 8 | 367 / 96 | `plot_timeseries_ci_ribbon` | [`by_fine_archetype/timeseries_ci_ribbon.md`](by_fine_archetype/timeseries_ci_ribbon.md) |
| `heatmap_correlation_matrix` | 443 | 8 | 400 / 36 | `plot_split_triangle_dual_matrix` | [`by_fine_archetype/heatmap_correlation_matrix.md`](by_fine_archetype/heatmap_correlation_matrix.md) |
| `microscopy_histology_imaging` | 382 | 8 | 315 / 51 | `plot_raincloud_paired_delta` | [`by_fine_archetype/microscopy_histology_imaging.md`](by_fine_archetype/microscopy_histology_imaging.md) |
| `scatter_ols_marginal` | 334 | 8 | 256 / 58 | `plot_pareto_efficiency_frontier` | [`by_fine_archetype/scatter_ols_marginal.md`](by_fine_archetype/scatter_ols_marginal.md) |
| `geospatial_choropleth_map` | 325 | 7 | 132 / 188 | `plot_clustered_heatmap_annotated` | [`by_fine_archetype/geospatial_choropleth_map.md`](by_fine_archetype/geospatial_choropleth_map.md) |
| `umap_tsne_embedding` | 323 | 8 | 285 / 31 | `plot_umap_embedding_density` | [`by_fine_archetype/umap_tsne_embedding.md`](by_fine_archetype/umap_tsne_embedding.md) |
| `volcano_manhattan_differential` | 323 | 7 | 236 / 61 | `plot_volcano_differential` | [`by_fine_archetype/volcano_manhattan_differential.md`](by_fine_archetype/volcano_manhattan_differential.md) |
| `phase_diagram_3d_surface` | 295 | 7 | 119 / 174 | `plot_ternary_phase_simplex` | [`by_fine_archetype/phase_diagram_3d_surface.md`](by_fine_archetype/phase_diagram_3d_surface.md) |
| `grouped_stacked_benchmark_bar` | 287 | 8 | 248 / 24 | `plot_dumbbell_slope_paired` | [`by_fine_archetype/grouped_stacked_benchmark_bar.md`](by_fine_archetype/grouped_stacked_benchmark_bar.md) |
| `boxplot_jitter_swarm` | 282 | 8 | 220 / 38 | `plot_violin_beeswarm_compact` | [`by_fine_archetype/boxplot_jitter_swarm.md`](by_fine_archetype/boxplot_jitter_swarm.md) |
| `ridgeline_density_ecdf` | 235 | 8 | 177 / 49 | `plot_ecdf_qq_diagnostics` | [`by_fine_archetype/ridgeline_density_ecdf.md`](by_fine_archetype/ridgeline_density_ecdf.md) |
| `molecular_crystal_structure` | 212 | 7 | 123 / 88 | `plot_spectra_peak_deconv` | [`by_fine_archetype/molecular_crystal_structure.md`](by_fine_archetype/molecular_crystal_structure.md) |
| `ablation_sensitivity_grid` | 177 | 7 | 57 / 119 | `plot_forest_waterfall_attribution` | [`by_fine_archetype/ablation_sensitivity_grid.md`](by_fine_archetype/ablation_sensitivity_grid.md) |
| `roc_pr_calibration_curve` | 176 | 8 | 154 / 21 | `plot_roc_pr_calibration` | [`by_fine_archetype/roc_pr_calibration_curve.md`](by_fine_archetype/roc_pr_calibration_curve.md) |
| `forest_effect_size` | 173 | 6 | 132 / 36 | `plot_forest_waterfall_attribution` | [`by_fine_archetype/forest_effect_size.md`](by_fine_archetype/forest_effect_size.md) |
| `raincloud_violin_distribution` | 146 | 8 | 119 / 13 | `plot_raincloud_paired_delta` | [`by_fine_archetype/raincloud_violin_distribution.md`](by_fine_archetype/raincloud_violin_distribution.md) |
| `survival_kaplan_meier` | 137 | 6 | 105 / 28 | `plot_kaplan_meier_survival` | [`by_fine_archetype/survival_kaplan_meier.md`](by_fine_archetype/survival_kaplan_meier.md) |
| `sankey_alluvial_flow` | 135 | 8 | 78 / 39 | `plot_sankey_alluvial_flow` | [`by_fine_archetype/sankey_alluvial_flow.md`](by_fine_archetype/sankey_alluvial_flow.md) |
| `ternary_simplex_contour` | 135 | 7 | 100 / 32 | `plot_ternary_phase_simplex` | [`by_fine_archetype/ternary_simplex_contour.md`](by_fine_archetype/ternary_simplex_contour.md) |
| `confusion_table_matrix` | 124 | 8 | 78 / 44 | `plot_confusion_matrix_annotated` | [`by_fine_archetype/confusion_table_matrix.md`](by_fine_archetype/confusion_table_matrix.md) |
| `network_graph_chord` | 124 | 8 | 39 / 84 | `plot_sankey_alluvial_flow` | [`by_fine_archetype/network_graph_chord.md`](by_fine_archetype/network_graph_chord.md) |
| `polar_radar_circos` | 94 | 8 | 40 / 54 | `plot_radar_spider_comparison` | [`by_fine_archetype/polar_radar_circos.md`](by_fine_archetype/polar_radar_circos.md) |
| `waterfall_attribution_bridge` | 71 | 6 | 38 / 33 | `plot_waterfall_shap_bridge` | [`by_fine_archetype/waterfall_attribution_bridge.md`](by_fine_archetype/waterfall_attribution_bridge.md) |
| `lollipop_dumbbell_slope` | 67 | 7 | 49 / 14 | `plot_dumbbell_slope_paired` | [`by_fine_archetype/lollipop_dumbbell_slope.md`](by_fine_archetype/lollipop_dumbbell_slope.md) |
| `bubble_pareto_frontier` | 52 | 7 | 36 / 14 | `plot_bubble_ashby_quadrant` | [`by_fine_archetype/bubble_pareto_frontier.md`](by_fine_archetype/bubble_pareto_frontier.md) |
| `phylogenetic_hierarchical_tree` | 49 | 8 | 17 / 32 | `plot_phylogenetic_cladogram` | [`by_fine_archetype/phylogenetic_hierarchical_tree.md`](by_fine_archetype/phylogenetic_hierarchical_tree.md) |
| `clustermap_dendrogram` | 40 | 5 | 12 / 27 | `plot_clustered_heatmap_annotated` | [`by_fine_archetype/clustermap_dendrogram.md`](by_fine_archetype/clustermap_dendrogram.md) |
| `event_study_did_trajectory` | 34 | 3 | 6 / 26 | `plot_event_study_did` | [`by_fine_archetype/event_study_did_trajectory.md`](by_fine_archetype/event_study_did_trajectory.md) |

## Browse by Discipline (`by_discipline/`)

| Discipline | Figures | Fine Centroids ★ | Shard Size | Catalog |
| :--- | :---: | :---: | :---: | :--- |
| **`ai_cs`** | 1000 | 27 | 102.62 MB | [`by_discipline/ai_cs.md`](by_discipline/ai_cs.md) |
| **`chemistry_materials`** | 1000 | 25 | 99.19 MB | [`by_discipline/chemistry_materials.md`](by_discipline/chemistry_materials.md) |
| **`earth_climate`** | 1000 | 30 | 134.58 MB | [`by_discipline/earth_climate.md`](by_discipline/earth_climate.md) |
| **`econ_social`** | 1000 | 30 | 83.21 MB | [`by_discipline/econ_social.md`](by_discipline/econ_social.md) |
| **`engineering_agriculture`** | 1000 | 29 | 100.28 MB | [`by_discipline/engineering_agriculture.md`](by_discipline/engineering_agriculture.md) |
| **`life_medicine`** | 1000 | 30 | 144.91 MB | [`by_discipline/life_medicine.md`](by_discipline/life_medicine.md) |
| **`multidisciplinary`** | 1000 | 28 | 152.59 MB | [`by_discipline/multidisciplinary.md`](by_discipline/multidisciplinary.md) |
| **`physics_astronomy`** | 1000 | 27 | 100.22 MB | [`by_discipline/physics_astronomy.md`](by_discipline/physics_astronomy.md) |

## Rebuild Index & HTML Explorer

```bash
python -m corpus_library.build_fine_index --visual-index <path/to/visual_index_so400m_v0.4-corpus.npz>
python -m corpus_library.build_catalog
python -m corpus_library.build_explorer
```
