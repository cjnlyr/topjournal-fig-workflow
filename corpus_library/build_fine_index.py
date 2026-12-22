"""Build a 32-class fine-grained multi-modal index across all 5,600 figures using real SigLIP-SO400M embeddings.

Combines:
  1. High-precision caption/title + existing 16-class SigLIP + geometry seeds across 32 fine archetypes.
  2. Real 5,600 x 1,152 `ViT-SO400M-14-SigLIP-384` visual prototype propagation (cosine similarity in
     embedding space) to decompose the coarse `multi_panel_statistical` bucket into concrete,
     template-mapped sub-types (recording provenance transparently in `fine_archetype_source`).
  3. Per-(discipline, fine_archetype) canonical centroid selection + exact mapping to 18 built-in
     Python publication templates (`corpus_library/template_registry.json`).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENRICHED_PATH = ROOT / "registry" / "enriched_metadata.parquet"
CANON_PATH = ROOT / "registry" / "canonical_exemplars.csv"
LIB_DIR = ROOT / "corpus_library"
TEMPLATE_REG_PATH = LIB_DIR / "template_registry.json"

# 32 Fine-Grained Visual Archetypes -> (regex pattern, coarse SigLIP priors, template_fn, match_quality, description)
FINE_TAXONOMY: Dict[str, Tuple[str, List[str], str, str, str]] = {
    "survival_kaplan_meier": (
        r"\b(kaplan[- ]?meier|log[- ]?rank|overall survival|progression[- ]?free survival|disease[- ]?free|number at risk|survival probability|survival curve|cumul(?:ative)? incidence|time[- ]to[- ]event)\b",
        ["survival_forest_roc"],
        "plot_kaplan_meier_survival",
        "exact",
        "Kaplan-Meier step survival curves with 95% CI ribbon, censored ticks, and aligned at-risk table.",
    ),
    "forest_effect_size": (
        r"\b(forest plot|hazard ratio|odds ratio|risk ratio|effect size|meta[- ]?analysis|regression coefficient|standardized beta|coefficient plot|point estimate[s]? and 95%)\b",
        ["survival_forest_roc"],
        "plot_forest_waterfall_attribution",
        "exact",
        "Forest plot with aligned [95% CI] tabular readout paired with attribution waterfall.",
    ),
    "roc_pr_calibration_curve": (
        r"\b(roc curve|auroc|auc[- ]?roc|receiver operating|precision[- ]?recall|auprc|calibration curve|reliability diagram|brier score|decision curve)\b",
        ["survival_forest_roc"],
        "plot_roc_pr_calibration",
        "exact",
        "Three-panel clinical/ML benchmark: ROC + Precision-Recall + Calibration reliability curve.",
    ),
    "volcano_manhattan_differential": (
        r"\b(volcano plot|manhattan plot|log2\s*(?:fold|fc)|differential(?:ly)? express|deg[s]?|gwas|q[- ]?value|adjusted p[- ]?value|fdr)\b",
        ["omics_umap_volcano"],
        "plot_volcano_differential",
        "exact",
        "Volcano differential plot with threshold crosshairs, counts, and non-overlapping top hits.",
    ),
    "umap_tsne_embedding": (
        r"\b(umap|t[- ]?sne|tsne|latent space|embedding projection|cell type[s]? cluster|single[- ]?cell atlas|scrna|pca plot|principal component)\b",
        ["omics_umap_volcano"],
        "plot_umap_embedding_density",
        "exact",
        "2D embedding scatter with soft KDE contours, centroid labels, and cluster share strip.",
    ),
    "clustermap_dendrogram": (
        r"\b(clustermap|dendrogram|hierarchical cluster|z[- ]?score heatmap|clustered heatmap|bicluster|expression heatmap)\b",
        ["heatmap_clustermap"],
        "plot_clustered_heatmap_annotated",
        "exact",
        "Hierarchically clustered z-score heatmap with row/col dendrograms and group annotation strip.",
    ),
    "heatmap_correlation_matrix": (
        r"\b(correlation matrix|pearson|spearman|pairwise correlation|covariance matrix|heat ?map|matrix plot|cross[- ]?correlation)\b",
        ["heatmap_clustermap", "table_matrix_visual"],
        "plot_split_triangle_dual_matrix",
        "exact",
        "Split-triangle dual matrix: shaded lower values + |r|-scaled upper significance bubbles.",
    ),
    "confusion_table_matrix": (
        r"\b(confusion matrix|summary table|benchmark table|classification matrix|visual table|contingency table|error matrix|performance matrix)\b",
        ["table_matrix_visual"],
        "plot_confusion_matrix_annotated",
        "exact",
        "Normalized + raw-count confusion matrix with per-class precision & recall marginal bars.",
    ),
    "event_study_did_trajectory": (
        r"\b(event[- ]?study|difference[- ]in[- ]differences|did estimate|pre[- ]?trend|parallel trend|treatment effect over time|dynamic effect|policy shock|staggered adoption|leads? and lags?)\b",
        ["timeseries_curve", "survival_forest_roc"],
        "plot_event_study_did",
        "exact",
        "DID / event-study dynamic coefficient curve with pre-trend shading and 95% CI bars.",
    ),
    "waterfall_attribution_bridge": (
        r"\b(waterfall|shap value|feature attribution|variance decomposition|decomposition of|contribution analysis|cumulative gain|bridge chart|shapley|additive breakdown)\b",
        ["bar_benchmark"],
        "plot_waterfall_shap_bridge",
        "exact",
        "Standalone cumulative SHAP / variance-decomposition waterfall bridge with signed delta callouts.",
    ),
    "sankey_alluvial_flow": (
        r"\b(sankey|alluvial|riverplot|flow diagram|transition flow|mass flow|energy flow|material flow|carbon flow|budget flow|flux transfer)\b",
        ["network_sankey_tree"],
        "plot_sankey_alluvial_flow",
        "exact",
        "Pure-Matplotlib Bezier alluvial/Sankey multi-stage flow diagram with exact percentages.",
    ),
    "network_graph_chord": (
        r"\b(network graph|interaction network|co[- ]?occurrence network|chord diagram|knowledge graph|social network|protein[- ]?protein interaction|ppi network|graph topology|adjacency)\b",
        ["network_sankey_tree"],
        "plot_sankey_alluvial_flow",
        "companion_composite",
        "Relational flow / network topology (use Sankey/alluvial for staged flows).",
    ),
    "phylogenetic_hierarchical_tree": (
        r"\b(phylogen|cladogram|evolutionary tree|decision tree|hierarchical tree|lineage tree|taxonomy tree|gene tree|tree diagram)\b",
        ["network_sankey_tree"],
        "plot_phylogenetic_cladogram",
        "exact",
        "Rooted phylogenetic cladogram paired with an aligned z-score trait heatmap strip.",
    ),
    "ternary_simplex_contour": (
        r"\b(ternary|simplex|gibbs triangle|composition triangle|phase triangle|barycentric|ternary diagram|ternary plot)\b",
        ["spectra_phase_3d"],
        "plot_ternary_phase_simplex",
        "exact",
        "Equilateral ternary simplex scatter/contour diagram for 3-component compositions.",
    ),
    "spectra_xrd_ftir_waveform": (
        r"\b(spectrum|spectra|spectroscop|xrd|diffraction pattern|ftir|raman|xps|nmr|uv[- ]?vis|absorbance|transmittance|wavelength|intensity \(a\.?u\.?\)|voltammetry|nyquist|bode|waveform|peak fitting|deconvol)\b",
        ["spectra_phase_3d"],
        "plot_spectra_peak_deconv",
        "exact",
        "Materials/chem spectroscopy curve with stacked peak deconvolution + residual strip.",
    ),
    "phase_diagram_3d_surface": (
        r"\b(phase diagram|contour plot|contour map|3d surface|potential energy surface|free energy landscape|band structure|dispersion relation|bifurcation|state space|density of states|phase boundary)\b",
        ["spectra_phase_3d"],
        "plot_ternary_phase_simplex",
        "companion_composite",
        "Phase boundary / 2D contour landscape (companion to ternary/heatmap renderers).",
    ),
    "polar_radar_circos": (
        r"\b(polar plot|radar chart|spider chart|circos|circular plot|rose diagram|wind rose|radial chart|azimuthal|circular bar|radial profile)\b",
        ["radar_polar_circos"],
        "plot_radar_spider_comparison",
        "exact",
        "Multi-metric restrained radar comparison (pairs with novel Polar DNA IQR ring).",
    ),
    "raincloud_violin_distribution": (
        r"\b(raincloud|violin plot|violin|half[- ]violin|kernel density|kde|density distribution|gardner[- ]altman|paired effect|estimation plot)\b",
        ["violin_box_raincloud"],
        "plot_raincloud_paired_delta",
        "exact",
        "Half-violin raincloud + raw replicates + 800-bootstrap paired delta 95% CI.",
    ),
    "ridgeline_density_ecdf": (
        r"\b(ridgeline|joyplot|ecdf|empirical cumulative|cumulative distribution|cdf curve|stacked density|distribution shift|probability density|histogram[s]?)\b",
        ["violin_box_raincloud"],
        "plot_ecdf_qq_diagnostics",
        "exact",
        "Two-panel ECDF (KS-test badge) + Normal Q-Q diagnostics (companion: ridgeline joyplot).",
    ),
    "boxplot_jitter_swarm": (
        r"\b(box ?plot|box[- ]and[- ]whisker|whisker|interquartile|iqr|beeswarm|strip ?plot|jitter|sina plot|quartile)\b",
        ["violin_box_raincloud"],
        "plot_violin_beeswarm_compact",
        "exact",
        "Compact violin + median/IQR + jittered beeswarm with pairwise p-value bracket.",
    ),
    "bubble_pareto_frontier": (
        r"\b(pareto|efficiency frontier|trade[- ]?off|cost[- ]accuracy|accuracy[- ]latency|ashby|bubble plot|bubble chart|speed[- ]accuracy|compute[- ]optimal)\b",
        ["scatter_regression"],
        "plot_bubble_ashby_quadrant",
        "exact",
        "Ashby / quadrant trade-off bubble chart with optimal-zone highlight (companion: Pareto frontier).",
    ),
    "scatter_ols_marginal": (
        r"\b(scatter ?plot|regression|linear fit|ols|calibration plot|parity plot|observed vs|predicted vs|bland[- ]?altman|correlation between|r2 =|r\^2|pearson r)\b",
        ["scatter_regression"],
        "plot_pareto_efficiency_frontier",
        "companion_composite",
        "Scatter calibration / regression trade-off with direct non-overlapping labels.",
    ),
    "lollipop_dumbbell_slope": (
        r"\b(dumbbell|lollipop|slope ?graph|slope chart|paired comparison|before and after|pre[- ]?post|change from baseline|rank shift|dot[- ]plot)\b",
        ["bar_benchmark"],
        "plot_dumbbell_slope_paired",
        "exact",
        "Paired before/after dumbbell & sorted delta slope comparison with zero overlap.",
    ),
    "ablation_sensitivity_grid": (
        r"\b(ablation|sensitivity analysis|hyperparameter|grid search|parameter sweep|robustness check|component removal|leave[- ]one[- ]out|learning rate)\b",
        ["bar_benchmark", "table_matrix_visual"],
        "plot_forest_waterfall_attribution",
        "exact",
        "Factor impact forest + cumulative ablation waterfall synthesis.",
    ),
    "grouped_stacked_benchmark_bar": (
        r"\b(bar ?chart|bar ?plot|grouped bar|stacked bar|benchmark comparison|sota|baseline comparison|model comparison|f1 score|accuracy \(%\)|mean ± sd|error bars)\b",
        ["bar_benchmark"],
        "plot_dumbbell_slope_paired",
        "companion_composite",
        "Benchmark comparison chart (upgraded to paired lollipop/dumbbell + error bounds).",
    ),
    "timeseries_ci_ribbon": (
        r"\b(time[- ]?series|trajectory|longitudinal|temporal evolution|trend over|annual|monthly|daily|forecast|projection|seasonal|training curve|loss curve|epoch|shaded.*confidence|95% ci band)\b",
        ["timeseries_curve"],
        "plot_timeseries_ci_ribbon",
        "exact",
        "Multi-series temporal curve + shaded 95% CI ribbon + inset zoom + event window.",
    ),
    "geospatial_choropleth_map": (
        r"\b(choropleth|world map|global map|regional map|spatial distribution|latitude|longitude|geographic|geospatial|map showing|basin map|continental|satellite map|elevation map)\b",
        ["geospatial_map"],
        "plot_clustered_heatmap_annotated",
        "companion_composite",
        "Spatial grid / regional map (pair with matrix/trend companion panel; use cartopy/geopandas for polygons).",
    ),
    "molecular_crystal_structure": (
        r"\b(crystal structure|atomic lattice|unit cell|molecular structure|protein structure|docking|binding pocket|active site|ball[- ]and[- ]stick|ribbon representation|coordination environment|supercell|dft|crystal lattice)\b",
        ["molecular_crystal_structure"],
        "plot_spectra_peak_deconv",
        "companion_composite",
        "3D molecular/crystal structure (render 3D atoms in PyMOL/VESTA; use spectra/peak template for companion curves).",
    ),
    "microscopy_histology_imaging": (
        r"\b(microscop|fluorescence|confocal|histolog|sem image|tem image|afm|cryo[- ]em|immunofluorescen|scale bar|brightfield|stained|cell imag|mri|ct scan|ultrasound|radiograph|wsi)\b",
        ["microscopy_imaging"],
        "plot_raincloud_paired_delta",
        "companion_composite",
        "Experimental microscopy/clinical imaging (pair raw image panel with raincloud quantification).",
    ),
    "pipeline_architecture_schematic": (
        r"\b(workflow|pipeline|architecture|framework|flowchart|block diagram|system overview|neural network|encoder[- ]decoder|transformer|method overview|experimental setup|study design|consort|prisma|study protocol|overview of the)\b",
        ["architecture_workflow"],
        "plot_nature_stage_architecture",
        "exact",
        "Strict 1:1 equal-aspect multi-stage architecture with #232B33 micro-rounded boxes.",
    ),
    "mechanism_pathway_diagram": (
        r"\b(mechanism|schematic|signaling pathway|reaction pathway|catalytic cycle|metabolic pathway|conceptual diagram|working principle|circuit diagram|device schematic|synthesis route|proposed model)\b",
        ["architecture_workflow"],
        "plot_nature_stage_architecture",
        "exact",
        "Conceptual mechanism/pathway schematic using flat pastel nodes and crisp arrows.",
    ),
    "multi_panel_composite_dashboard": (
        r"a^",  # fallback only when neither high-precision seed nor strong SigLIP prototype matches
        ["multi_panel_statistical"],
        "plot_raincloud_paired_delta",
        "companion_composite",
        "Broad multi-panel synthesis combining complementary views (a)-(f).",
    ),
}

COMPILED_RE = {k: re.compile(v[0], re.IGNORECASE) for k, v in FINE_TAXONOMY.items() if k != "multi_panel_composite_dashboard"}
PRIOR_MAP: Dict[str, List[str]] = {}
for fk, (_, priors, _, _, _) in FINE_TAXONOMY.items():
    for pr in priors:
        PRIOR_MAP.setdefault(pr, []).append(fk)

# Priority ordering when multiple high-precision regexes hit the same caption
SPECIFICITY_ORDER = [
    "survival_kaplan_meier", "ternary_simplex_contour", "sankey_alluvial_flow",
    "volcano_manhattan_differential", "umap_tsne_embedding", "roc_pr_calibration_curve",
    "event_study_did_trajectory", "clustermap_dendrogram", "confusion_table_matrix",
    "spectra_xrd_ftir_waveform", "polar_radar_circos", "forest_effect_size",
    "waterfall_attribution_bridge", "bubble_pareto_frontier", "ridgeline_density_ecdf",
    "raincloud_violin_distribution", "lollipop_dumbbell_slope", "phylogenetic_hierarchical_tree",
    "network_graph_chord", "phase_diagram_3d_surface", "heatmap_correlation_matrix",
    "ablation_sensitivity_grid", "molecular_crystal_structure", "microscopy_histology_imaging",
    "geospatial_choropleth_map", "pipeline_architecture_schematic", "mechanism_pathway_diagram",
    "boxplot_jitter_swarm", "scatter_ols_marginal", "timeseries_ci_ribbon",
    "grouped_stacked_benchmark_bar",
]


def _seed_label(row: pd.Series) -> Tuple[Optional[str], Optional[str]]:
    text = f"{row.get('article_title', '')} {row.get('caption', '')}"
    hits: List[Tuple[int, str]] = []
    for key in SPECIFICITY_ORDER:
        m = COMPILED_RE[key].findall(text)
        if m:
            # Prefer keys with more distinct matched terms, tie-broken by specificity order
            n_uniq = len({s.lower() if isinstance(s, str) else s[0].lower() for s in m})
            hits.append((n_uniq * 10 - SPECIFICITY_ORDER.index(key) * 0.05, key))
    if not hits:
        return None, None
    hits.sort(reverse=True)
    primary = hits[0][1]
    secondary = hits[1][1] if len(hits) > 1 else None
    return primary, secondary


def _build_all_50_template_map() -> Dict[str, str]:
    import ast
    mods = [
        ("templates.topjournal_styles", ROOT / "templates" / "topjournal_styles.py"),
        ("templates.extended_templates", ROOT / "templates" / "extended_templates.py"),
        ("templates.extended_templates_v4b", ROOT / "templates" / "extended_templates_v4b.py"),
        ("templates.extended_templates_v5", ROOT / "templates" / "extended_templates_v5.py"),
    ]
    out: Dict[str, str] = {}
    for mod_name, p in mods:
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("plot_"):
                out[node.name] = mod_name
    return out


def build_fine_index(visual_index_path: Path) -> Dict[str, Any]:
    stats = json.loads((ROOT / "registry" / "dataset_stats.json").read_text(encoding="utf-8"))
    release_tag = str(stats["release_tag"])
    meta_df = pd.read_parquet(ROOT / "registry" / "figures_metadata.parquet").copy()
    enr_df = pd.read_parquet(ENRICHED_PATH).copy()
    # Keep only rows present in clean figures_metadata.parquet (purges all copyright-flagged IDs!)
    keep_cols = [c for c in ("figure_id", "chart_type_siglip", "chart_type_siglip_top2", "chart_type_conf", "is_canonical_exemplar") if c in enr_df.columns]
    enr_sub = enr_df[keep_cols].drop_duplicates(subset=["figure_id"])
    df = meta_df.merge(enr_sub, on="figure_id", how="left").reset_index(drop=True)
    # Fill coarse labels for freshly refilled clean figures via heuristic prior
    _heur_to_coarse = {
        "distribution_violin_box": "violin_box_raincloud",
        "heatmap_matrix": "heatmap_clustermap",
        "scatter_regression": "scatter_regression",
        "bar_grouped_stacked": "bar_benchmark",
        "timeseries_trajectory": "timeseries_curve",
        "omics_volcano_umap": "omics_umap_volcano",
        "survival_forest_clinical": "survival_forest_roc",
        "network_graph_sankey": "network_sankey_tree",
        "radar_polar_circos": "radar_polar_circos",
        "ternary_contour_phase": "spectra_phase_3d",
        "spectra_phase_3d": "spectra_phase_3d",
        "geospatial_map": "geospatial_map",
        "microscopy_imaging": "microscopy_imaging",
        "architecture_workflow": "architecture_workflow",
    }
    def _fallback_coarse(row):
        tags = row.get("chart_tags_heuristic")
        if tags is not None and len(list(tags)) > 0:
            for t in list(tags):
                if str(t) in _heur_to_coarse:
                    return _heur_to_coarse[str(t)]
        return "multi_panel_statistical"
    miss_ct = df["chart_type_siglip"].isna()
    if miss_ct.any():
        df.loc[miss_ct, "chart_type_siglip"] = df.loc[miss_ct].apply(_fallback_coarse, axis=1)
        df.loc[miss_ct, "chart_type_siglip_top2"] = "multi_panel_statistical"
        df.loc[miss_ct, "chart_type_conf"] = 0.72
        df.loc[miss_ct, "is_canonical_exemplar"] = False
    df["is_canonical_exemplar"] = df["is_canonical_exemplar"].astype("boolean").fillna(False).astype(bool)

    idx = np.load(visual_index_path)
    emb_ids = [str(x) for x in idx["figure_ids"].tolist()]
    E_raw = idx["embeddings"].astype(np.float32)
    norms = np.linalg.norm(E_raw, axis=1, keepdims=True) + 1e-9
    E = E_raw / norms
    id_to_row = {fid: i for i, fid in enumerate(emb_ids)}
    has_emb = np.array([fid in id_to_row for fid in df["figure_id"].tolist()], dtype=bool)
    d_emb = E.shape[1]
    E_aligned = np.zeros((len(df), d_emb), dtype=np.float32)
    for i, fid in enumerate(df["figure_id"].tolist()):
        if has_emb[i]:
            E_aligned[i] = E[id_to_row[fid]]
    print(f"[ALIGN] {int(has_emb.sum())}/{len(df)} rows matched 1,152-d SigLIP embeddings ({int((~has_emb).sum())} newly refilled clean rows).")

    # Stage A: High-precision text seeds
    prim_seeds: List[Optional[str]] = []
    sec_seeds: List[Optional[str]] = []
    for _, r in df.iterrows():
        p1, p2 = _seed_label(r)
        prim_seeds.append(p1)
        sec_seeds.append(p2)

    df["_seed1"] = prim_seeds
    df["_seed2"] = sec_seeds
    n_seeded = sum(1 for s in prim_seeds if s is not None)
    print(f"[STAGE A] High-precision caption/title seeds: {n_seeded}/{len(df)} ({n_seeded/len(df)*100:.1f}%)")

    # Stage B: Build real 1152-d SigLIP-SO400M visual prototypes for every fine class with >= 5 seeds
    proto_keys: List[str] = []
    proto_vecs: List[np.ndarray] = []
    # Statistical / pure-chart classes where unseeded low-WB photos (e.g. WB=0% AI images) must never land
    _CHART_NEED_WB_CLASSES = {
        "polar_radar_circos", "confusion_table_matrix", "grouped_stacked_benchmark_bar",
        "boxplot_jitter_swarm", "raincloud_violin_distribution", "survival_kaplan_meier",
        "forest_effect_size", "roc_pr_calibration_curve", "event_study_did_trajectory",
        "waterfall_attribution_bridge", "lollipop_dumbbell_slope", "ablation_sensitivity_grid",
        "ridgeline_density_ecdf", "scatter_ols_marginal", "bubble_pareto_frontier",
        "volcano_manhattan_differential", "heatmap_correlation_matrix", "clustermap_dendrogram",
        "timeseries_ci_ribbon", "sankey_alluvial_flow", "umap_tsne_embedding",
    }
    _DARK_OK_CENTROID_CLASSES = {
        "microscopy_histology_imaging", "geospatial_choropleth_map", "molecular_crystal_structure",
        "microscopy_imaging", "geospatial_map",
    }
    for fk in SPECIFICITY_ORDER:
        idxs = [i for i, s in enumerate(prim_seeds) if s == fk and has_emb[i]]
        if len(idxs) >= 5:
            c = E_aligned[idxs].mean(axis=0)
            c /= (np.linalg.norm(c) + 1e-9)
            proto_keys.append(fk)
            proto_vecs.append(c)
    P = np.vstack(proto_vecs)  # (K, 1152)
    sims = E_aligned @ P.T     # (N, K)

    # Also compute coarse-prior consistency bias (tiny +0.022 if coarse SigLIP matches fine family)
    key_to_col = {k: c for c, k in enumerate(proto_keys)}
    fine_prim: List[str] = []
    fine_sec: List[str] = []
    fine_conf: List[float] = []
    fine_src: List[str] = []

    for i in range(len(df)):
        s1 = prim_seeds[i]
        s2 = sec_seeds[i]
        coarse_ct = str(df.iloc[i]["chart_type_siglip"])
        wb_i = float(df.iloc[i].get("white_bg_ratio", 0.0) or 0.0)
        row_sim = sims[i].copy()
        for pr_key in PRIOR_MAP.get(coarse_ct, []):
            if pr_key in key_to_col:
                row_sim[key_to_col[pr_key]] += 0.022
        if s1 is None and wb_i < 0.25:
            # Block unseeded low-WB photos/dark renders from misclassifying into white-bg statistical charts
            for ck in _CHART_NEED_WB_CLASSES:
                if ck in key_to_col:
                    row_sim[key_to_col[ck]] -= 1.0
        top_ord = np.argsort(-row_sim)
        vis_best_k = proto_keys[int(top_ord[0])]
        vis_best_s = float(sims[i, int(top_ord[0])])
        vis_2nd_k = proto_keys[int(top_ord[1])]

        if s1 is not None:
            fine_prim.append(s1)
            fine_sec.append(s2 if s2 else (vis_best_k if (has_emb[i] and vis_best_k != s1) else vis_2nd_k))
            fine_conf.append(round(float(max(0.55, min(0.99, (vis_best_s + 0.15) if has_emb[i] else 0.78))), 4))
            fine_src.append("seed_caption_siglip" if has_emb[i] else "seed_caption_clean_refill")
        elif has_emb[i] and vis_best_s >= 0.36 and (wb_i >= 0.25 or vis_best_k not in _CHART_NEED_WB_CLASSES):
            fine_prim.append(vis_best_k)
            fine_sec.append(vis_2nd_k)
            fine_conf.append(round(float(max(0.35, min(0.95, vis_best_s))), 4))
            fine_src.append("siglip_prototype")
        else:
            # Map coarse fallback to a concrete statistical fine archetype (never polar/radar for low-WB unseeded images)
            fallback_fa = next(
                (k for k, v in FINE_TAXONOMY.items() if coarse_ct in v[1] and (wb_i >= 0.25 or k not in _CHART_NEED_WB_CLASSES)),
                "microscopy_histology_imaging" if wb_i < 0.25 else "multi_panel_composite_dashboard",
            )
            fine_prim.append(fallback_fa)
            fine_sec.append(vis_best_k if has_emb[i] else fallback_fa)
            fine_conf.append(round(float(max(0.20, vis_best_s if has_emb[i] else 0.60)), 4))
            fine_src.append("composite_dashboard" if has_emb[i] else "heuristic_clean_refill")

    df["fine_archetype"] = fine_prim
    df["fine_archetype_secondary"] = fine_sec
    df["fine_archetype_conf"] = fine_conf
    df["fine_archetype_source"] = fine_src
    df["recommended_template"] = [FINE_TAXONOMY[k][2] for k in fine_prim]
    df["template_match_quality"] = [FINE_TAXONOMY[k][3] for k in fine_prim]

    # Stage C: Recompute canonical centroid exemplar per (discipline, fine_archetype) in 1152-d SigLIP space
    # Guard against low-WB photos / unseeded outliers becoming top-ranked ★ centroids
    def _pick_best_centroid(idxs_all: List[int], label_key: str, require_seed_pref: bool = True) -> Optional[int]:
        if len(idxs_all) < 3:
            return None
        min_wb = 0.15 if label_key in _DARK_OK_CENTROID_CLASSES else 0.35
        cand = [ix for ix in idxs_all if float(df.iloc[ix].get("white_bg_ratio", 0.0) or 0.0) >= min_wb]
        if not cand:
            cand = idxs_all
        if require_seed_pref:
            seeded_c = [ix for ix in cand if df.iloc[ix]["fine_archetype_source"] == "seed_caption_siglip"]
            if len(seeded_c) >= 1:
                cand = seeded_c
        mat_all = E_aligned[idxs_all]
        cent = mat_all.mean(axis=0)
        cent /= (np.linalg.norm(cent) + 1e-9)
        scores = E_aligned[cand] @ cent
        return cand[int(np.argmax(scores))]

    fine_canon_set = set()
    for (disc_g, fa_g), grp in df.groupby(["discipline", "fine_archetype"]):
        idxs = [int(ix) for ix in grp.index.to_numpy() if has_emb[int(ix)]]
        best_ix = _pick_best_centroid(idxs, str(fa_g), require_seed_pref=True)
        if best_ix is not None:
            fine_canon_set.add(str(df.iloc[best_ix]["figure_id"]))
    df["is_fine_canonical"] = df["figure_id"].isin(fine_canon_set)

    # Also enforce WB guard on coarse centroids so no low-WB photo/non-chart stays flagged as coarse ★
    coarse_bad = df["is_canonical_exemplar"] & (df["white_bg_ratio"].fillna(0.0) < 0.35) & (~df["chart_type_siglip"].isin(_DARK_OK_CENTROID_CLASSES))
    if coarse_bad.any():
        bad_pairs = list(df.loc[coarse_bad, ["discipline", "chart_type_siglip", "figure_id"]].itertuples(index=False))
        for disc_g, ct_g, old_fid in bad_pairs:
            df.loc[df["figure_id"] == old_fid, "is_canonical_exemplar"] = False
            grp_c = df[(df["discipline"] == disc_g) & (df["chart_type_siglip"] == ct_g)]
            idxs_c = [int(ix) for ix in grp_c.index.to_numpy() if has_emb[int(ix)]]
            rep_ix = _pick_best_centroid(idxs_c, str(ct_g), require_seed_pref=False)
            if rep_ix is not None:
                df.iloc[rep_ix, df.columns.get_loc("is_canonical_exemplar")] = True
        print(f"[GUARD] Replaced {len(bad_pairs)} low-WB coarse centroid(s) with WB>=0.35 exemplars.")
    # Upgrade canonical flag union so existing 110 coarse centroids stay preserved in retrieve_exemplars if needed
    df.drop(columns=["_seed1", "_seed2"], inplace=True)
    df.to_parquet(ENRICHED_PATH, index=False)

    # Refresh canonical_exemplars.csv with fine centroids (plus preserve coarse flag)
    df[df["is_canonical_exemplar"] | df["is_fine_canonical"]].to_csv(CANON_PATH, index=False)

    # Build template_registry.json registering ALL 50 built-in templates across all 4 template modules
    tpl_mod_map = _build_all_50_template_map()
    src_counts = dict(Counter(fine_src))
    fa_counts = Counter(fine_prim)
    reg_entries: Dict[str, Any] = {}
    for fk, (_, _, tpl_fn, match_q, desc) in FINE_TAXONOMY.items():
        reg_entries[fk] = {
            "count": int(fa_counts.get(fk, 0)),
            "fine_canonical_count": int(((df["fine_archetype"] == fk) & df["is_fine_canonical"]).sum()),
            "recommended_template": tpl_fn,
            "match_quality": match_q,
            "module": tpl_mod_map.get(tpl_fn, "templates.extended_templates"),
            "description": desc,
        }

    unique_templates = sorted(tpl_mod_map.keys())
    tpl_payload = {
        "version": "V5.0",
        "release_tag": release_tag,
        "total_figures": int(len(df)),
        "n_fine_archetypes": int(len(FINE_TAXONOMY)),
        "n_active_fine_archetypes": int(sum(1 for c in fa_counts.values() if c > 0)),
        "n_builtin_templates": int(len(unique_templates)),
        "n_coarse_canonical_centroids": int(df["is_canonical_exemplar"].sum()),
        "n_fine_canonical_centroids": int(len(fine_canon_set)),
        "assignment_sources": src_counts,
        "builtin_templates": unique_templates,
        "builtin_template_modules": tpl_mod_map,
        "archetypes": reg_entries,
    }
    TEMPLATE_REG_PATH.write_text(json.dumps(tpl_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[STAGE B] Assignment sources: {src_counts}")
    print(f"[STAGE C] Fine canonical centroids: {len(fine_canon_set)} (coarse preserved: {int(df['is_canonical_exemplar'].sum())})")
    print(f"[DONE] Active fine archetypes: {tpl_payload['n_active_fine_archetypes']}/{len(FINE_TAXONOMY)} | Built-in templates: {len(unique_templates)}")
    print("Top 16 fine archetypes:")
    for k, v in fa_counts.most_common(16):
        print(f"  - {k:34s}: {v:4d}  -> {FINE_TAXONOMY[k][2]}")
    print("Bottom 16 fine archetypes:")
    for k, v in fa_counts.most_common()[16:]:
        print(f"  - {k:34s}: {v:4d}  -> {FINE_TAXONOMY[k][2]}")
    return tpl_payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual-index", type=str, required=True)
    args = ap.parse_args()
    build_fine_index(Path(args.visual_index))
