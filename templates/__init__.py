"""Unified index & lazy-export entry point for all 57 built-in publication figure templates.

Examples
--------
>>> from templates import list_templates, plot_kaplan_meier_survival, plot_radial_chord_microforms
>>> len(list_templates())
57
>>> list_templates(search="heatmap")
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional

_MODULE_TEMPLATES: Dict[str, List[str]] = {
    "topjournal_styles": [
        "plot_raincloud_paired_delta",
        "plot_pareto_efficiency_frontier",
        "plot_polar_dna_reference_ring",
        "plot_split_triangle_dual_matrix",
        "plot_nature_stage_architecture",
        "plot_forest_waterfall_attribution",
    ],
    "extended_templates": [
        "plot_kaplan_meier_survival",
        "plot_clustered_heatmap_annotated",
        "plot_volcano_differential",
        "plot_umap_embedding_density",
        "plot_event_study_did",
        "plot_roc_pr_calibration",
        "plot_sankey_alluvial_flow",
        "plot_ternary_phase_simplex",
        "plot_ridgeline_joyplot",
        "plot_timeseries_ci_ribbon",
        "plot_dumbbell_slope_paired",
        "plot_spectra_peak_deconv",
    ],
    "extended_templates_v4b": [
        "plot_confusion_matrix_annotated",
        "plot_radar_spider_comparison",
        "plot_stacked_area_composition",
        "plot_bubble_ashby_quadrant",
        "plot_upset_intersection",
        "plot_bland_altman_agreement",
        "plot_waterfall_shap_bridge",
        "plot_ecdf_qq_diagnostics",
        "plot_violin_beeswarm_compact",
        "plot_dual_axis_lag_ccf",
        "plot_phylogenetic_cladogram",
        "plot_taylor_diagram_skill",
    ],
    "extended_templates_v5": [
        "plot_enrichment_dotplot",
        "plot_manhattan_gwas",
        "plot_dose_response_4pl",
        "plot_cumulative_incidence",
        "plot_scrna_dotplot_matrix",
        "plot_spec_curve_coefplot",
        "plot_rdd_discontinuity",
        "plot_lorenz_gini",
        "plot_marginal_effects_hist",
        "plot_scaling_law_loglog",
        "plot_attention_token_map",
        "plot_loss_landscape_contour",
        "plot_hyperparam_sensitivity_grid",
        "plot_wind_rose_polar",
        "plot_stacked_spectra_waterfall",
        "plot_streamplot_vector_field",
        "plot_ternary_contour_filled",
        "plot_research_timeline_gantt",
        "plot_dual_dist_box_ecdf",
        "plot_subgroup_forest_interaction",
    ],
    "shape_for_box": [
        "plot_shape_for_box_architecture",
    ],
    "v12_paradigms": [
        "plot_2d_cross_error_envelope",
        "plot_top_bar_dual_heatmap",
        "plot_paired_bump_heatmaps",
    ],
    "notion_v70_templates": [
        "plot_radial_chord_microforms",
        "plot_zero_inflated_comparison",
        "plot_3d_tensor_architecture",
    ],
}

TEMPLATE_CATALOG: Dict[str, str] = {
    fn_name: mod_name
    for mod_name, fn_list in _MODULE_TEMPLATES.items()
    for fn_name in fn_list
}

__all__ = ["TEMPLATE_CATALOG", "list_templates", *TEMPLATE_CATALOG.keys()]


def list_templates(
    module: Optional[str] = None,
    search: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Return a filterable list of all 57 built-in publication figure templates."""
    q = (search or "").strip().lower()
    out: List[Dict[str, str]] = []
    for fn_name, mod_name in TEMPLATE_CATALOG.items():
        if module and mod_name != module:
            continue
        if q and (q not in fn_name.lower() and q not in mod_name.lower()):
            continue
        out.append({"name": fn_name, "module": f"templates.{mod_name}"})
    return out


def __getattr__(name: str) -> Any:
    mod_name = TEMPLATE_CATALOG.get(name)
    if mod_name is None:
        raise AttributeError(f"module 'templates' has no attribute {name!r}")
    mod = importlib.import_module(f".{mod_name}", __name__)
    return getattr(mod, name)
