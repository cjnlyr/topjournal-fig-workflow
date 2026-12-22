# Empirical Discipline Style Guide (Distilled from N = 8,000 Clean CC-BY/CC0 Top-Journal Figures)

Every benchmark below is measured directly on **`v0.4-clean` (`8,000` audited clean CC-BY/CC0 top-journal figures — `1,000` per discipline across `55` journals/collections, `3,559` unique DOIs, 2022–2026)** stored in `registry/figures_metadata.parquet`, with **`7,997/8,000` (99.96%) visual archetype indexing** via **`ViT-SO400M-14-SigLIP-384`** (`3` V5.2 clean refills caption-seeded).

---

## 1. Cross-Discipline Quantitative Benchmarks

| Discipline (`n=1,000` each) | Journals / Collections | Median AR (IQR) | White Canvas | Dark BG | Multi-Panel `(a–f)` | Median Saturation | Top Visual Archetypes (`SigLIP-SO400M-384`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`** (*Nature*, *Nat Commun*) | 2 | `1.10` (`0.88–1.46`) | `66.3%` | `0.3%` | `26.4%` | `0.143` | `multi_panel_statistical` (81%), `microscopy_imaging` (5%), `omics_umap_volcano` (2%), `heatmap_clustermap` (2%) |
| **`life_medicine`** (*Nat Methods/Med/Biotech/Genet/Neuro/Immunol*, *PLOS Biol/CompBio*, *Commun Biol*) | 9 | `1.04` (`0.82–1.46`) | `68.6%` | `0.5%` | **`51.0%`** | `0.137` | `multi_panel_statistical` (74%), `survival_forest_roc` (8%), `microscopy_imaging` (5%), `omics_umap_volcano` (3%) |
| **`ai_cs`** (*Nat Mach Intell*, *Nat Comput Sci*, *npj Digit Med*, *Sci Data*, arXiv CC-BY) | 7 | **`1.43`** (`1.00–1.95`) | `67.4%` | `0.3%` | `26.8%` | `0.133` | `multi_panel_statistical` (54%), **`architecture_workflow` (13%)**, `bar_benchmark` (8%), `survival_forest_roc` (5%) |
| **`physics_astronomy`** (*Nat Phys/Photon/Astron*, *Commun Phys*, *npj Quant Inf*, arXiv) | 8 | `1.39` (`1.04–1.88`) | `67.6%` | `0.3%` | `23.0%` | `0.158` | `multi_panel_statistical` (76%), `spectra_phase_3d` (6%), `heatmap_clustermap` (3%), `microscopy_imaging` (3%) |
| **`chemistry_materials`** (*Nat Chem/Mater/Catal/Synth*, *Commun Chem/Mater*, *npj Comput Mater*) | 8 | `1.37` (`1.04–1.84`) | `69.9%` | `0.2%` | `14.4%` | `0.151` | `multi_panel_statistical` (66%), `spectra_phase_3d` (6%), `architecture_workflow` (5%), `molecular_crystal_structure` (4%) |
| **`earth_climate`** (*Nat Clim Change/Geosci/Ecol Evol*, *Commun Earth Environ*, *npj Clim Atmos*, Copernicus *ACP/ESSD/HESS/GMD/BG*) | 11 | `1.35` (`1.01–1.79`) | `64.5%` | `0.3%` | `22.3%` | `0.165` | `multi_panel_statistical` (49%), **`geospatial_map` (14%)**, `timeseries_curve` (6%), `heatmap_clustermap` (6%) |
| **`engineering_agriculture`** (*Nat Energy/Sustain/Food/Electron/Water*, *Commun Eng*, *npj Clean Water/Sustain Agric*) | 9 | `1.36` (`1.04–1.90`) | `65.2%` | `0.4%` | `18.2%` | `0.167` | `multi_panel_statistical` (57%), `architecture_workflow` (8%), `heatmap_clustermap` (6%), `geospatial_map` (4%) |
| **`econ_social`** (*Nat Hum Behav/Cities*, *HSSC*, *Commun Psychol*, arXiv Econ/Social) | 7 | `1.40` (`1.05–1.87`) | **`74.7%`** | `0.0%` | `20.2%` | **`0.118`** | `multi_panel_statistical` (54%), `architecture_workflow` (7%), `violin_box_raincloud` (6%), `heatmap_clustermap` (6%) |

> Note: Every statistic in `registry/discipline_visual_dna.json` and `registry/enriched_metadata.parquet` covers all **8,000 / 8,000** `v0.4-clean` figures (zero unenriched rows), with **`118` coarse** and **`223` fine canonical centroid exemplars** (`0/223` low-WB fine centroids).

---

## 2. Five Empirical Laws Distilled from Top Journals

1. **Light/White Canvas Is Universal (`99.5%–100.0%`)**: Never put tinted background washes, dark UI themes, or decorative shadow cards behind statistical plots. Median whitespace is `64.5%–74.7%` of total area.
2. **Restrained Saturation (`0.117–0.167`) Beats Neon Defaults**: Dominant journal swatches cluster around muted slate-blues (`#B4CCE4`, `#9CCCE4`, `#9CB4CC`, `#CCE4FC`), warm sand/peach (`#FCE4CC`, `#FCCCB4`), and soft coral/rose (`#FCCCCC`, `#E4B4B4`) paired with dark charcoal typography (`#232B33`) and Okabe–Ito colorblind-safe accents (`#0072B2`, `#D55E00`, `#009E73`, `#7F7F7F`).
3. **Match Aspect Ratio to Discipline**:
   - **AI/CS**: wide (`AR ~1.43–1.95` IQR upper half) for left-to-right pipelines, qualitative grids, and Pareto/ablation rows.
   - **Multidisciplinary & Life/Medicine**: compact (`AR ~1.04–1.46`) for high-density 4–6 panel `(a)–(f)` syntheses.
   - **Earth/Climate & Engineering/Agri**: medium-wide (`AR ~1.35–1.90`) for maps + horizontal colorbar + companion trend/box panels.
   - **Econ/Social**: cleanest whitespace (`74.7%`), lowest saturation (`0.118`), crisp coefficient/forest/event-study and causal-flow layouts.
4. **Multi-Panel Narrative Synthesis Over Sparse Toy Charts**: Combine complementary views `(a)–(f)` (e.g., raw replicate dots + distribution summary + paired effect size / attribution) rather than delivering a sparse 3-bar chart.
5. **Strict `1:1` Equal-Aspect Schematic Geometry**: Always lock `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform dark charcoal outlines (`#232B33`, `0.95–1.25 pt`, never colored outlines), and flat semantic pastel fills with text strictly inside box borders.

---

## 3. Canonical Centroid Exemplars (`registry/canonical_exemplars.csv`)

`118` nearest-to-centroid real CC-BY exemplars across `discipline × chart_type` clusters were extracted via `ViT-SO400M-14-SigLIP-384` over the full `8,000`-figure `v0.4-clean` index. Query them directly offline (English or Chinese):
```bash
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<your query>" --discipline <discipline> --canonical-only --top-k 5
```
