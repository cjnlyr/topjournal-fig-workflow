# Empirical Discipline Style Guide (Distilled from N = 5,600 CC-BY Top-Journal Figures)

Every benchmark below is measured directly on **`v0.3-corpus` (`5,600` verified CC-BY/CC0 top-journal figures — `700` per discipline across `54` journals/collections, `2,212` unique DOIs, 2022–2026)** stored in `registry/figures_metadata.parquet`, with **100% (`5,600 / 5,600`) visual archetype indexing** via **`ViT-SO400M-14-SigLIP-384`**.

---

## 1. Cross-Discipline Quantitative Benchmarks

| Discipline (`n=700` each) | Journals / Collections | Median AR (IQR) | White Canvas | Dark BG | Multi-Panel `(a–f)` | Median Saturation | Top Visual Archetypes (`SigLIP-SO400M-384`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`multidisciplinary`** (*Nature*, *Nat Commun*) | 2 | `1.11` (`0.90–1.47`) | `65.5%` | `0.4%` | `31.0%` | `0.148` | `multi_panel_statistical` (80%), `microscopy_imaging` (6%), `heatmap_clustermap` (2%), `omics_umap_volcano` (2%) |
| **`life_medicine`** (*Nat Methods/Med/Biotech/Genet/Neuro/Immunol*, *PLOS Biol/CompBio*, *Commun Biol*) | 9 | `1.07` (`0.83–1.53`) | `67.7%` | `0.7%` | **`53.7%`** | `0.145` | `multi_panel_statistical` (75%), `microscopy_imaging` (6%), `survival_forest_roc` (6%), `omics_umap_volcano` (3%) |
| **`ai_cs`** (*Nat Mach Intell*, *Nat Comput Sci*, *npj Digit Med*, *Sci Data*, arXiv CC-BY) | 6 | **`1.50`** (`1.00–2.03`) | `66.2%` | `0.1%` | `28.7%` | `0.135` | `multi_panel_statistical` (55%), **`architecture_workflow` (15%)**, `bar_benchmark` (7%), `table_matrix_visual` (6%) |
| **`physics_astronomy`** (*Nat Phys/Photon/Astron*, *Commun Phys*, *npj Quant Inf*, arXiv) | 7 | `1.45` (`1.11–1.98`) | `68.0%` | `0.4%` | `24.9%` | `0.158` | `multi_panel_statistical` (79%), `spectra_phase_3d` (7%), `microscopy_imaging` (3%), `architecture_workflow` (2%) |
| **`chemistry_materials`** (*Nat Chem/Mater/Catal/Synth*, *Commun Chem/Mater*, *npj Comput Mater*) | 7 | `1.39` (`1.05–1.91`) | `69.5%` | `0.1%` | `17.6%` | `0.148` | `multi_panel_statistical` (71%), `architecture_workflow` (6%), `spectra_phase_3d` (5%), `molecular_crystal_structure` (5%) |
| **`earth_climate`** (*Nat Clim Change/Geosci/Ecol Evol*, *Commun Earth Environ*, *npj Clim Atmos*, Copernicus *ACP/ESSD/HESS/GMD/BG*) | 10 | `1.33` (`1.00–1.79`) | `65.6%` | `0.3%` | `18.3%` | `0.157` | `multi_panel_statistical` (55%), **`geospatial_map` (17%)**, `timeseries_curve` (5%), `violin_box_raincloud` (4%) |
| **`engineering_agriculture`** (*Nat Energy/Sustain/Food/Electron/Water*, *Commun Eng*, *npj Clean Water/Sustain Agric*) | 8 | `1.36` (`1.02–1.83`) | `64.7%` | `0.3%` | `22.4%` | `0.158` | `multi_panel_statistical` (66%), `architecture_workflow` (6%), `geospatial_map` (6%), `microscopy_imaging` (4%) |
| **`econ_social`** (*Nat Hum Behav/Cities*, *HSSC*, *Commun Psychol*, arXiv Econ/Social) | 6 | `1.40` (`1.05–1.88`) | **`75.5%`** | `0.0%` | `16.4%` | **`0.107`** | `multi_panel_statistical` (54%), `architecture_workflow` (9%), `violin_box_raincloud` (6%), `bar_benchmark` (5%) |

> Note: Every statistic in `registry/discipline_visual_dna.json` and `registry/enriched_metadata.parquet` covers all **5,600 / 5,600** `v0.3-corpus` figures (zero unenriched rows), with **`110` canonical centroid exemplars**.

---

## 2. Five Empirical Laws Distilled from Top Journals

1. **Light/White Canvas Is Universal (`99.3%–100.0%`)**: Never put tinted background washes, dark UI themes, or decorative shadow cards behind statistical plots. Median whitespace is `64.7%–75.5%` of total area.
2. **Restrained Saturation (`0.107–0.158`) Beats Neon Defaults**: Dominant journal swatches cluster around muted slate-blues (`#B4CCE4`, `#9CCCE4`, `#9CB4CC`, `#CCE4FC`), warm sand/peach (`#FCE4CC`, `#FCCCB4`), and soft coral/rose (`#FCCCCC`, `#E4B4B4`) paired with dark charcoal typography (`#232B33`) and Okabe–Ito colorblind-safe accents (`#0072B2`, `#D55E00`, `#009E73`, `#7F7F7F`).
3. **Match Aspect Ratio to Discipline**:
   - **AI/CS**: wide (`AR ~1.50–2.03` IQR upper half) for left-to-right pipelines, qualitative grids, and Pareto/ablation rows.
   - **Multidisciplinary & Life/Medicine**: compact (`AR ~1.07–1.53`) for high-density 4–6 panel `(a)–(f)` syntheses.
   - **Earth/Climate & Engineering/Agri**: medium-wide (`AR ~1.33–1.83`) for maps + horizontal colorbar + companion trend/box panels.
   - **Econ/Social**: cleanest whitespace (`75.5%`), lowest saturation (`0.107`), crisp coefficient/forest/event-study and causal-flow layouts.
4. **Multi-Panel Narrative Synthesis Over Sparse Toy Charts**: Combine complementary views `(a)–(f)` (e.g., raw replicate dots + distribution summary + paired effect size / attribution) rather than delivering a sparse 3-bar chart.
5. **Strict `1:1` Equal-Aspect Schematic Geometry**: Always lock `ax.set_aspect("equal")` with `figsize_w / x_span == figsize_h / y_span`, micro-rounded boxes (`FancyBboxPatch(..., boxstyle="round,pad=0.0,rounding_size=0.055~0.075", joinstyle="round")`), uniform dark charcoal outlines (`#232B33`, `0.95–1.25 pt`, never colored outlines), and flat semantic pastel fills with text strictly inside box borders.

---

## 3. Canonical Centroid Exemplars (`registry/canonical_exemplars.csv`)

`110` nearest-to-centroid real CC-BY exemplars across `discipline × chart_type` clusters were extracted via `ViT-SO400M-14-SigLIP-384` over the full `5,600`-figure index. Query them directly offline (English or Chinese):
```bash
python skill/topjournal-figure-workflow/scripts/retrieve_exemplars.py \
  "<your query>" --discipline <discipline> --canonical-only --top-k 5
```
