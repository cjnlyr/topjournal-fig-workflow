# Empirical Discipline Style Guide (Distilled from N = 4,000 CC-BY Top-Journal Figures)

Every benchmark below is measured on **`v0.2-corpus` (`4,000` verified CC-BY/CC0 top-journal figures — `500` per discipline across `53` journals/collections, `1,530` unique DOIs, 2022–2026)** stored in `registry/figures_metadata.parquet`, with visual archetype distributions measured via **`ViT-SO400M-14-SigLIP-384`**.

---

## 1. Cross-Discipline Quantitative Benchmarks

| Discipline (`n=500` each) | Journals / Collections | Median AR (IQR) | White Canvas | Dark BG | Multi-Panel `(a–f)` | Median Saturation | Dominant Visual Archetypes (`SigLIP-SO400M-384`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`** (*Nature*, *Nat Commun*) | 2 | `1.15` (`0.94–1.48`) | `67.4%` | `0.2%` | **`44.0%`** | `0.143` | `multi_panel_statistical` (75%), `omics_umap_volcano` (5%), `heatmap_clustermap` (3%), `architecture_workflow` (3%) |
| **`life_medicine`** (*Nat Methods/Med/Biotech/Genet/Neuro/Immunol*, *PLOS Biol/CompBio*, *Commun Biol*) | 9 | `1.15` (`0.86–1.71`) | `68.5%` | `0.2%` | **`58.0%`** | `0.158` | `multi_panel_statistical` (70%), `omics_umap_volcano` (5%), `bar_benchmark` (5%), `survival_forest_roc` (3%) |
| **`ai_cs`** (*Nat Mach Intell*, *Nat Comput Sci*, *npj Digit Med*, arXiv CC-BY) | 5 | **`1.75`** (`1.17–2.16`) | `62.0%` | `0.0%` | `19.0%` | `0.149` | **`architecture_workflow` (24%)**, `table_matrix_visual` (23%), `multi_panel_statistical` (21%), `bar_benchmark` (8%), `heatmap/timeseries` (6% ea) |
| **`physics_astronomy`** (*Nat Phys/Photon/Astron*, *Commun Phys*, *npj Quant Inf*, arXiv) | 6 | `1.45` (`1.09–2.05`) | `69.3%` | `0.8%` | `42.8%` | `0.153` | `multi_panel_statistical` (65%), `spectra_phase_3d` (5%), `architecture_workflow` (4%), `timeseries/scatter` (4% ea) |
| **`chemistry_materials`** (*Nat Chem/Mater/Catal/Synth*, *Commun Chem/Mater*, *npj Comput Mater*) | 7 | `1.38` (`1.04–1.89`) | `72.2%` | `0.0%` | `30.2%` | `0.152` | `multi_panel_statistical` (49%), **`molecular_crystal_structure` (12%)**, `microscopy_imaging` (6%), `architecture_workflow` (6%), `scatter_regression` (5%) |
| **`earth_climate`** (*Nat Clim Change/Geosci/Ecol Evol*, *Commun Earth Environ*, *npj Clim Atmos*, Copernicus *ACP/ESSD/HESS/GMD/BG*) | 10 | `1.36` (`1.01–1.87`) | `67.6%` | `0.5%` | `28.7%` | `0.158` | **`geospatial_map` (35%)**, `multi_panel_statistical` (31%), `timeseries_curve` (12%), `bar_benchmark` (8%) |
| **`engineering_agriculture`** (*Nat Energy/Sustain/Food/Electron/Water*, *Commun Eng*, *npj Clean Water/Sustain Agric*) | 8 | `1.36` (`1.04–1.79`) | `64.5%` | `0.5%` | `32.5%` | `0.170` | `multi_panel_statistical` (51%), `geospatial_map` (10%), `microscopy_imaging` (6%), `network_sankey_tree` (6%), `bar_benchmark` (5%) |
| **`econ_social`** (*Nat Hum Behav/Cities*, *HSSC*, *Commun Psychol*, arXiv Econ/Social) | 6 | `1.48` (`1.11–1.93`) | **`76.1%`** | `0.0%` | `14.5%` | **`0.113`** | `multi_panel_statistical` (28%), **`network_sankey_tree` (11%)**, `timeseries_curve` (11%), `geospatial_map` (10%), `table_matrix_visual` (9%) |

> Note: Archetype percentage shares and IQR aspect/whitespace DNA statistics in `registry/discipline_visual_dna.json` reflect the `3,200`-figure `SigLIP-SO400M-384` indexed core, while `retrieve_exemplars.py` searches all **4,000** `v0.2-corpus` figures via left-join while preserving all `103` canonical centroid flags.

---

## 2. Five Empirical Laws Distilled from Top Journals

1. **Pure White Canvas Is Universal (`99.2%–100.0%`)**: Never put tinted background washes, dark UI themes, or decorative shadow cards behind statistical plots. Median whitespace is `62%–76%` of total area.
2. **Restrained Saturation (`0.113–0.170`) Beats Neon Defaults**: Dominant journal swatches cluster around muted slate-blues (`#B4CCE4`, `#84B4CC`, `#9CB4CC`, `#CCE4FC`), warm sand/peach (`#FCE4CC`, `#FCCCB4`), and soft coral/rose (`#FCCCCC`, `#E4B4B4`) paired with dark charcoal typography (`#232B33`) and Okabe–Ito colorblind-safe accents (`#0072B2`, `#D55E00`, `#009E73`, `#7F7F7F`).
3. **Match Aspect Ratio to Discipline**:
   - **AI/CS**: wide (`AR ~1.6–2.2`) for left-to-right pipelines, qualitative grids, and Pareto/ablation rows.
   - **Multidisciplinary & Life/Medicine**: compact (`AR ~1.0–1.4`) for high-density 4–6 panel `(a)–(f)` syntheses.
   - **Earth/Climate & Engineering/Agri**: medium-wide (`AR ~1.35–1.8`) for maps + horizontal colorbar + companion trend/box panels.
   - **Econ/Social**: cleanest whitespace (`76.1%`), lowest saturation (`0.113`), crisp coefficient/forest/event-study and causal-flow layouts.
4. **Multi-Panel Narrative Synthesis Over Sparse Toy Charts**: Combine complementary views `(a)–(f)` (e.g., raw replicate dots + distribution summary + paired effect size / attribution) rather than delivering a sparse 3-bar chart.
5. **Strict `1:1` Equal-Aspect Schematic Geometry**: Always lock `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform dark charcoal outlines (`#232B33`, `0.95–1.25 pt`, never colored outlines), and flat semantic pastel fills with text strictly inside box borders.

---

## 3. Canonical Centroid Exemplars (`registry/canonical_exemplars.csv`)

`103` nearest-to-centroid real CC-BY exemplars across `discipline × chart_type` clusters were extracted via `ViT-SO400M-14-SigLIP-384`. Query them directly offline (English or Chinese):
```bash
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<your query>" --discipline <discipline> --canonical-only --top-k 5
```
