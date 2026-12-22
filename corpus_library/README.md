# Top-Journal Reference Template Library (`5,600` Verified Figures · `v0.3-corpus`)

Categorized browse & on-demand fetch index for **all `5,600` dual-layer audited CC-BY/CC0 top-journal figures** across **`8` disciplines × `16` `SigLIP-SO400M` visual archetypes** (`110` canonical centroids).

> **Zero-Bloat Git Design**: Raw `.webp` images (`639.51 MB`) stay on [GitHub Release `v0.3-corpus`](https://github.com/cjnlyr/topjournal-fig-workflow/releases/tag/v0.3-corpus) instead of Git history. Every Markdown/JSON index lives right here in Git (~7.5 MiB uncompressed text), and `fetch_library.py` downloads and sorts **only the category you ask for** into `<out>/<discipline>/<archetype>/<figure_id>.webp` plus a `manifest.json`.

## Quick Pull Commands

```bash
# 1. Inspect the full 8 x 16 category matrix (offline, instant)
python -m corpus_library.fetch_library --list

# 2. Pull ALL 700 figures for one discipline (auto-sorted by visual archetype)
python -m corpus_library.fetch_library --discipline ai_cs --out corpus_library/downloaded

# 3. Pull ONLY one visual archetype inside a discipline (e.g., 25 raincloud/violin figs)
python -m corpus_library.fetch_library --discipline econ_social --archetype violin_box_raincloud --limit 25 --out corpus_library/downloaded

# 4. Pull ALL 110 canonical centroid exemplars across all 8 disciplines
python -m corpus_library.fetch_library --canonical-only --out corpus_library/downloaded

# 5. Search by keyword (English or Chinese) and materialize actual WebP images
python -m corpus_library.fetch_library --query "survival forest plot clinical" --discipline life_medicine --limit 10 --out corpus_library/downloaded
```

## Browse by Discipline (`by_discipline/`)

| Discipline | Figures | Canonical ★ | Shard Size | Catalog |
| :--- | :---: | :---: | :---: | :--- |
| **`ai_cs`** | 700 | 15 | 73.77 MB | [`by_discipline/ai_cs.md`](by_discipline/ai_cs.md) |
| **`chemistry_materials`** | 700 | 14 | 71.67 MB | [`by_discipline/chemistry_materials.md`](by_discipline/chemistry_materials.md) |
| **`earth_climate`** | 700 | 13 | 89.54 MB | [`by_discipline/earth_climate.md`](by_discipline/earth_climate.md) |
| **`econ_social`** | 700 | 14 | 55.76 MB | [`by_discipline/econ_social.md`](by_discipline/econ_social.md) |
| **`engineering_agriculture`** | 700 | 15 | 77.58 MB | [`by_discipline/engineering_agriculture.md`](by_discipline/engineering_agriculture.md) |
| **`life_medicine`** | 700 | 11 | 99.62 MB | [`by_discipline/life_medicine.md`](by_discipline/life_medicine.md) |
| **`multidisciplinary`** | 700 | 14 | 105.04 MB | [`by_discipline/multidisciplinary.md`](by_discipline/multidisciplinary.md) |
| **`physics_astronomy`** | 700 | 14 | 66.53 MB | [`by_discipline/physics_astronomy.md`](by_discipline/physics_astronomy.md) |

## Browse by Visual Archetype (`by_archetype/`)

| Visual Archetype (`SigLIP-SO400M`) | Figures | Canonical ★ | Disciplines | Catalog |
| :--- | :---: | :---: | :---: | :--- |
| **`multi_panel_statistical`** | 3751 | 8 | 8 | [`by_archetype/multi_panel_statistical.md`](by_archetype/multi_panel_statistical.md) |
| **`architecture_workflow`** | 308 | 8 | 8 | [`by_archetype/architecture_workflow.md`](by_archetype/architecture_workflow.md) |
| **`geospatial_map`** | 223 | 6 | 7 | [`by_archetype/geospatial_map.md`](by_archetype/geospatial_map.md) |
| **`microscopy_imaging`** | 167 | 7 | 8 | [`by_archetype/microscopy_imaging.md`](by_archetype/microscopy_imaging.md) |
| **`bar_benchmark`** | 154 | 8 | 8 | [`by_archetype/bar_benchmark.md`](by_archetype/bar_benchmark.md) |
| **`heatmap_clustermap`** | 138 | 8 | 8 | [`by_archetype/heatmap_clustermap.md`](by_archetype/heatmap_clustermap.md) |
| **`violin_box_raincloud`** | 120 | 8 | 8 | [`by_archetype/violin_box_raincloud.md`](by_archetype/violin_box_raincloud.md) |
| **`spectra_phase_3d`** | 116 | 4 | 7 | [`by_archetype/spectra_phase_3d.md`](by_archetype/spectra_phase_3d.md) |
| **`timeseries_curve`** | 106 | 7 | 8 | [`by_archetype/timeseries_curve.md`](by_archetype/timeseries_curve.md) |
| **`omics_umap_volcano`** | 97 | 7 | 7 | [`by_archetype/omics_umap_volcano.md`](by_archetype/omics_umap_volcano.md) |
| **`survival_forest_roc`** | 92 | 8 | 8 | [`by_archetype/survival_forest_roc.md`](by_archetype/survival_forest_roc.md) |
| **`scatter_regression`** | 90 | 8 | 8 | [`by_archetype/scatter_regression.md`](by_archetype/scatter_regression.md) |
| **`table_matrix_visual`** | 84 | 5 | 8 | [`by_archetype/table_matrix_visual.md`](by_archetype/table_matrix_visual.md) |
| **`network_sankey_tree`** | 62 | 7 | 8 | [`by_archetype/network_sankey_tree.md`](by_archetype/network_sankey_tree.md) |
| **`molecular_crystal_structure`** | 54 | 5 | 7 | [`by_archetype/molecular_crystal_structure.md`](by_archetype/molecular_crystal_structure.md) |
| **`radar_polar_circos`** | 38 | 6 | 8 | [`by_archetype/radar_polar_circos.md`](by_archetype/radar_polar_circos.md) |

## Full `8 Disciplines × 16 Archetypes` Matrix

| Archetype \ Discipline | `ai` | `chemistry` | `earth` | `econ` | `engineering` | `life` | `multidisciplinary` | `physics` | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multi_panel_statistical` | 388 | 496 | 382 | 375 | 465 | 527 | 563 | 555 | **3751** |
| `architecture_workflow` | 107 | 42 | 20 | 60 | 43 | 11 | 10 | 15 | **308** |
| `geospatial_map` | 6 | 0 | 122 | 33 | 42 | 12 | 7 | 1 | **223** |
| `microscopy_imaging` | 6 | 24 | 7 | 1 | 26 | 41 | 41 | 21 | **167** |
| `bar_benchmark` | 50 | 8 | 21 | 35 | 14 | 15 | 6 | 5 | **154** |
| `heatmap_clustermap` | 16 | 12 | 23 | 34 | 15 | 12 | 17 | 9 | **138** |
| `violin_box_raincloud` | 18 | 9 | 26 | 41 | 9 | 7 | 5 | 5 | **120** |
| `spectra_phase_3d` | 1 | 36 | 2 | 3 | 23 | 0 | 1 | 50 | **116** |
| `timeseries_curve` | 5 | 5 | 38 | 30 | 13 | 1 | 4 | 10 | **106** |
| `omics_umap_volcano` | 16 | 9 | 21 | 6 | 9 | 20 | 16 | 0 | **97** |
| `survival_forest_roc` | 17 | 7 | 8 | 5 | 3 | 40 | 9 | 3 | **92** |
| `scatter_regression` | 6 | 12 | 17 | 22 | 14 | 4 | 5 | 10 | **90** |
| `table_matrix_visual` | 41 | 3 | 1 | 22 | 7 | 1 | 2 | 7 | **84** |
| `network_sankey_tree` | 6 | 3 | 8 | 23 | 11 | 2 | 6 | 3 | **62** |
| `molecular_crystal_structure` | 6 | 32 | 1 | 0 | 2 | 6 | 4 | 3 | **54** |
| `radar_polar_circos` | 11 | 2 | 3 | 10 | 4 | 1 | 4 | 3 | **38** |

## Rebuild Catalog After Future Corpus Expansions

```bash
python -m corpus_library.build_catalog
```
