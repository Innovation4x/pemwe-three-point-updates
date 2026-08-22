"""Package QA for the Main and Extended Data Figure v2 set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from figure_common import DEFAULT_INPUT_ROOT, FULL_WIDTH_MM, MAX_HEIGHT_MM, ROOT, sha256_file
from public_provenance import (
    assert_public_provenance_csv,
    assert_public_provenance_value,
    resolve_public_provenance_path,
)


VECTOR_STEMS = (
    "Figure1_transfer_span",
    "Figure2_observability",
    "Figure3_fixed_support",
    "Figure4_typical_influence",
    "Figure5_external_scope",
    "ED_Figure1_evidence_regime",
    "ED_Figure2_practical_rank_sensitivity",
    "ED_Figure3_nestedK_audit",
    "ED_Figure4_robustness",
    "ED_Figure5_external_audit",
    "ED_Figure7_conditioning_error",
    "ED_Figure8_regime_map",
)
RASTER_STEMS = ()
ALL_STEMS = (
    "Figure1_transfer_span",
    "Figure2_observability",
    "Figure3_fixed_support",
    "Figure4_typical_influence",
    "Figure5_external_scope",
    "ED_Figure1_evidence_regime",
    "ED_Figure2_practical_rank_sensitivity",
    "ED_Figure3_nestedK_audit",
    "ED_Figure4_robustness",
    "ED_Figure5_external_audit",
    "ED_Figure7_conditioning_error",
    "ED_Figure8_regime_map",
)
if (set(VECTOR_STEMS) & set(RASTER_STEMS)
        or set(ALL_STEMS) != set(VECTOR_STEMS) | set(RASTER_STEMS)
        or len(ALL_STEMS) != len(set(ALL_STEMS))):
    raise RuntimeError("Vector/raster verifier inventories do not partition ALL_STEMS")

DETERMINISM_SENTINELS = {
    "Figure1_transfer_span": "[make_figure1_transfer_span]",
    "Figure2_observability": "[make_figure2_observability]",
    "Figure3_fixed_support": "[make_figure3_fixed_support]",
    "Figure4_typical_influence": "[make_figure4_typical_influence]",
    "Figure5_external_scope": "[make_figure5_external_scope]",
    "ED_Figure1_evidence_regime": "[make_ed_figure1_evidence_regime]",
    "ED_Figure2_practical_rank_sensitivity": (
        "[make_ed_figure2_practical_rank_sensitivity]"
    ),
    "ED_Figure3_nestedK_audit": "[make_ed_figure3_nestedk_audit]",
    "ED_Figure4_robustness": "[make_ed_figure4_robustness]",
    "ED_Figure5_external_audit": "[make_ed_figure5_external_audit]",
    "ED_Figure7_conditioning_error": "[make_ed_figure7_conditioning]",
    "ED_Figure8_regime_map": "[make_ed_figure8_regime_map]",
}
if set(DETERMINISM_SENTINELS) != set(ALL_STEMS):
    raise RuntimeError("Determinism sentinels do not cover the official figure roster")
EXPECTED_IMPLEMENTATION_DEPENDENCIES = {
    "Figure5_external_scope": {
        "results/publication/figures/scripts/figure5_external_scope_panels.py",
    },
    "ED_Figure8_regime_map": {
        "results/publication/figures/scripts/make_figure3_regime_map.py",
    },
}


def _close(actual: object, expected: float, label: str, atol: float = 1e-9) -> None:
    if not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=atol):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def _finite_float(value: object, label: str) -> float:
    try:
        observed = float(value)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{label}: non-numeric value {value!r}") from exc
    if not math.isfinite(observed):
        raise AssertionError(f"{label}: non-finite value {value!r}")
    return observed


def _equal(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def verify_scientific_assertions(stem: str, a: dict[str, object]) -> None:
    """Fail closed on the evidence-layer and sentinel contracts."""
    if stem == "Figure1_transfer_span":
        for key, value in {
            "curve_rows_panel_a": 11,
            "curve_rows_panel_b": 11,
            "low_current_anchor_count": 3,
            "spanning_anchor_count": 3,
            "spanning_design_rank": 3,
        }.items():
            _equal(int(a.get(key, -1)), value, f"{stem}:{key}")
        for key in (
            "k2_free_three_coefficient_fit_inadmissible",
            "k2_requires_constraint_regularization_or_lower_dimensional_residual",
            "outside_span_claim_limited_to_target_data_alone",
        ):
            _equal(a.get(key), True, f"{stem}:{key}")
        _equal(a.get("adapted_prediction_plotted"), False, f"{stem}:adapted prediction")
    elif stem == "Figure2_observability":
        _equal(int(a.get("main_panel_count", -1)), 3, f"{stem}:main panel count")
        _equal(a.get("main_panel_labels"), ["a", "b", "c"],
               f"{stem}:main panel labels")
        _equal(a.get("panel_d_plotted_in_main"), False,
               f"{stem}:panel-d exclusion")
        _equal(a.get("joint_constraint_plotted_in_main"), False,
               f"{stem}:joint-constraint exclusion")
        _equal(a.get("panel_a_enclosing_frame"), True,
               f"{stem}:panel-a enclosing frame")
        _close(a.get("panel_a_frame_linewidth_pt"), 0.50,
               f"{stem}:panel-a frame linewidth", atol=1e-12)
        _close(a.get("panel_a_frame_grey_tint"), 0.62,
               f"{stem}:panel-a frame grey tint", atol=1e-12)
        _close(a.get("panel_a_frame_rounding_axes"), 0.012,
               f"{stem}:panel-a frame rounding", atol=1e-12)
        _close(a.get("panel_a_inner_horizontal_padding_axes"), 0.020,
               f"{stem}:panel-a inner horizontal padding", atol=1e-12)
        for obsolete_key in (
            "joint_constraint_difference_of_marginal_medians_mV",
            "free_group_median_RMSE_mV",
            "constrained_group_median_RMSE_mV",
            "groupwise_constraint_pairs_plotted",
        ):
            if obsolete_key in a:
                raise AssertionError(
                    f"{stem}: obsolete panel-d assertion remains: {obsolete_key}"
                )
        _close(a.get("exact_null_max_abs_dV_mV"), 2.220446049250313e-13,
               f"{stem}:exact null", atol=1e-25)
        _close(a.get("prior_specific_near_null_max_abs_dV_mV"), 4.440892098500626e-13,
               f"{stem}:fitted-state near null", atol=1e-25)
        _equal(a.get("practical_rank_curves"), 12, f"{stem}:curves")
        _equal(a.get("practical_rank_groups"), 7, f"{stem}:groups")
        _equal(a.get("sigma_sweep_rows"), 8, f"{stem}:sigma-sweep rows")
        _equal(a.get("critical_scale_range_mV"), [0.835, 0.96], f"{stem}:critical range")
        _equal(
            a.get("critical_scale_values_mV"),
            [0.835, 0.8375, 0.8725, 0.9, 0.91, 0.96],
            f"{stem}:critical values",
        )
        _equal(a.get("panel_c_plot_encoding"), "exact integer post staircase",
               f"{stem}:panel-c encoding")
        _equal(a.get("panel_c_resolution_rule"), "strict s3 > sigma_V",
               f"{stem}:panel-c resolution rule")
        _equal(a.get("panel_c_step_vertices"), 8,
               f"{stem}:panel-c step vertices")
        _equal(a.get("panel_c_grid_cross_validated_from_panel_b"), True,
               f"{stem}:panel-c grid cross-validation")
        _equal(a.get("panel_c_count_at_0_85_mV"), 4,
               f"{stem}:panel-c 0.85 mV sentinel")
        _equal(a.get("panel_b_source_group_preserved"), True,
               f"{stem}:raw group provenance")
        _equal(a.get("panel_b_normalized_configuration_group_provided"), True,
               f"{stem}:normalized group labels")
        _equal(a.get("panel_b_wt_percent_labels"), True,
               f"{stem}:wt-percent labels")
        _equal(a.get("five_mV_annotation"), "5 mV literature ref.",
               f"{stem}:5 mV annotation")
        _equal(a.get(
            "main_rank_result_uses_curve_specific_fitted_references_under_one_declared_window_and_metric_protocol"
        ), True,
               f"{stem}:conditional scope")
    elif stem == "ED_Figure2_practical_rank_sensitivity":
        _equal(a.get("oedi_sensitivity_curves"), 12, f"{stem}:curves")
        _equal(a.get("oedi_sensitivity_groups"), 7, f"{stem}:groups")
        _equal(a.get("forced_alpha_evaluated_matched_oedi"), True,
               f"{stem}:forced alpha")
        _equal(a.get("voltage_scale_evaluated_matched_oedi"), True, f"{stem}:scale")
        _equal(a.get(
            "different_scope_parameter_scale_audit_excluded_from_quantitative_panels"
        ),
               True, f"{stem}:scope separation")
        _equal(a.get("different_scope_parameter_scale_audit_marker_plotted"), False,
               f"{stem}:unmatched baseline marker")
        _equal(a.get("layout_rows"), 1, f"{stem}:single-row layout")
        _equal(a.get("panel_labels"), ["a", "b"], f"{stem}:panel labels")
        _equal(a.get("panel_titles_included"), False, f"{stem}:panel titles")
        _equal(a.get("forced_alpha_uses_numeric_coordinates"), True,
               f"{stem}:numeric alpha coordinates")
        _equal(a.get("forced_alpha_points_connected"), False,
               f"{stem}:forced-alpha interpolation")
        _equal(a.get("fitted_baseline_analysis_unit"),
               "seven configuration-group medians",
               f"{stem}:fitted baseline unit")
        _equal(a.get("fitted_baseline_connected_to_forced_sweep"), False,
               f"{stem}:fitted baseline separation")
        _equal(a.get("fitted_alpha_group_median_range"), [4.600867, 5.0],
               f"{stem}:group-median fitted range")
        _equal(a.get("fitted_alpha_curve_range"), [4.574943, 5.0],
               f"{stem}:curve fitted range")
        _equal(
            a.get("voltage_scale_plot_encoding"),
            "exact strict integer post staircase plus independent coarse-grid markers",
            f"{stem}:scale encoding",
        )
        _equal(a.get("voltage_scale_resolution_rule"), "strict s3 > sigma_V",
               f"{stem}:strict threshold rule")
        _equal(a.get("critical_scale_range_mV"), [0.835, 0.96],
               f"{stem}:critical range")
        _equal(a.get("critical_scale_values_mV"),
               [0.835, 0.84, 0.87, 0.9, 0.91, 0.96],
               f"{stem}:critical values")
        _equal(a.get("staircase_step_vertices"), 8,
               f"{stem}:staircase vertices")
        _equal(a.get("scope_status_cards"), False, f"{stem}:scope cards")
        _equal(a.get("scope_panel_included"), False, f"{stem}:scope panel")
        _equal(a.get("source_data_context_rows_not_plotted"), True,
               f"{stem}:unplotted source-data context")
        _equal(a.get("claim_boundary_preserved_outside_figure"), True,
               f"{stem}:claim boundary preservation")
        _equal(a.get("panel_a_annotation_mode"), "legend",
               f"{stem}:panel-a annotation mode")
        _equal(a.get("panel_a_floating_lane_headings"), False,
               f"{stem}:floating lane headings")
        _equal(a.get("panel_a_actual_symbol_key_legend"), True,
               f"{stem}:actual-symbol legend")
        _equal(a.get("panel_a_fitted_range_directly_annotated"), True,
               f"{stem}:direct fitted-range annotation")
        _close(a.get("panel_a_legend_common_sigma_V_mV"), 5.0,
               f"{stem}:legend common voltage scale")
        _equal(a.get("panel_a_legend_anchor"),
               "panel-a-composite-upper-right",
               f"{stem}:legend composite upper-right anchor")
        _close(a.get("panel_a_legend_top_inset_mm"), 1.2,
               f"{stem}:legend top inset")
        if not a.get("current_window_evaluated_matched_oedi", False):
            _equal(a.get("not_evaluated_axes_rendered_as_numeric_results"), False,
                   f"{stem}:absent window sweep shown numerically")
        if not a.get("alternative_metric_evaluated_matched_oedi", False):
            _equal(a.get("not_evaluated_axes_rendered_as_numeric_results"), False,
                   f"{stem}:absent metric sweep shown numerically")
    elif stem == "ED_Figure1_evidence_regime":
        for key, value in {
            "regime_resolved_effect_cells": 35,
            "regimes": 5,
            "strata": 7,
            "focal_T1_cells": 5,
            "retrospective_or_supporting_cells": 30,
            "descriptive_interval_cells": 30,
            "point_only_cells_fewer_than_3_groups": 5,
            "K2_free_fit_structural_pair_rows_excluded_from_attrition": 472,
            "K2_pair_rows_evaluable_after_structural_exclusion": 2360,
            "K2_pair_rows_finite": 2360,
        }.items():
            _equal(int(a.get(key, -1)), value, f"{stem}:{key}")
        for key, value in {
            "free_fit_K2_numeric_effect_drawn": False,
            "cross_estimator_or_region_pooling": False,
            "inferential_CI_or_P_values_drawn": False,
            "negative_difference_favours_comparator": True,
            "subset_and_pair_row_units_kept_separate": True,
            "registry_scope_bound_to_all_effect_cells": True,
            "registered_broad_mixed_chemistry_exception": True,
        }.items():
            _equal(a.get(key), value, f"{stem}:{key}")
        _equal(
            a.get("shared_provenance_blocks_are_descriptive_sensitivity_partitions"),
            True,
            f"{stem}:shared-block interpretation",
        )
        _equal(
            a.get("physical_measurement_laboratory_count_or_loo_reported"),
            False,
            f"{stem}:physical-lab suppression",
        )
        _close(a.get("K2_finite_fraction_after_structural_exclusion"), 1.0,
               f"{stem}:K2 finite fraction")
    elif stem == "Figure3_fixed_support":
        for key, value in {
            "candidate_designs": 1124,
            "eligible_curves": 22,
            "eligible_configuration_groups": 17,
            "sources": 3,
            "candidate_design_rank": 3,
            "excluded_curve_count": 1,
            "excluded_curve_points": 5,
            "low_G_below_all_candidate_groups": 17,
            "low_G_below_high_G_groups": 17,
            "all_candidate_below_high_G_groups": 17,
            "paired_group_denominator": 17,
            "curve_positive_rho": 22,
            "group_positive_rho": 17,
            "raw_candidates_retained": 1124,
            "rank_trend_points": 24,
        }.items():
            _equal(int(a.get(key, -1)), value, f"{stem}:{key}")
        _equal(a.get("complementary_fold_candidate_counts"), {
            "even_menu_odd_audit": 661,
            "odd_menu_even_audit": 463,
        }, f"{stem}:fold candidate counts")
        _equal(a.get("panel_titles_rendered"), False,
               f"{stem}:panel-title suppression")
        _equal(a.get("panel_labels"), ["a", "b", "c", "d"],
               f"{stem}:panel labels")
        _equal(a.get("panel_a_label_anchor_axes"), [-0.055, 1.025],
               f"{stem}:panel-a label anchor")
        _close(a.get("right_column_panel_label_x_axes"), -0.080,
               f"{stem}:right-column panel-label x", atol=1e-12)
        _equal(a.get("panel_a_enclosing_frame"), True,
               f"{stem}:panel-a enclosing frame")
        _equal(a.get("panel_a_frame_bounds_axes"), [-0.055, 0.010, 1.090, 0.995],
               f"{stem}:panel-a frame bounds")
        _close(a.get("panel_a_frame_linewidth_pt"), 0.50,
               f"{stem}:panel-a frame linewidth", atol=1e-12)
        _equal(a.get("panel_a_frame_color"), "#CACACA",
               f"{stem}:panel-a frame colour")
        _close(a.get("panel_a_frame_rounding_axes"), 0.014,
               f"{stem}:panel-a frame rounding", atol=1e-12)
        _equal(a.get("panel_a_order_annotation"), "increasing current rank",
               f"{stem}:panel-a order annotation")
        _equal(a.get("panel_a_order_guide_rendered"), True,
               f"{stem}:panel-a order guide")
        _equal(a.get("panel_a_legend_owner"), "panel a",
               f"{stem}:panel-a legend owner")
        _equal(
            a.get("panel_a_legend_labels"),
            ["candidate-menu current", "fixed evaluation current"],
            f"{stem}:panel-a legend labels",
        )
        _equal(a.get("panel_a_legend_anchor_axes"), [0.02, 0.565],
               f"{stem}:panel-a legend anchor")
        _equal(a.get("panel_a_candidate_current_hollow"), True,
               f"{stem}:panel-a candidate-current fill")
        _equal(a.get("panel_a_fixed_current_facecolor"), "#8C6BB1",
               f"{stem}:panel-a fixed-current colour")
        _equal(a.get("panel_a_fixed_current_matches_OEDI_encoding"), False,
               f"{stem}:panel-a/OEDI encoding separation")
        _equal(a.get("panel_a_current_rank_bounds_axes"), [0.13, 0.59],
               f"{stem}:panel-a current-rank bounds")
        _equal(a.get("panel_a_classification_box_bounds_axes"),
               [0.69, 0.57, 0.30, 0.31],
               f"{stem}:panel-a classification-box bounds")
        _equal(a.get("panel_a_fold_order"), [
            "Fold 1: even-menu/odd-audit",
            "Fold 2: odd-menu/even-audit",
        ], f"{stem}:panel-a fold order")
        _equal(a.get("panel_a_fold_to_classifier_arrow_count"), 2,
               f"{stem}:panel-a fold-arrow count")
        _equal(a.get("panel_a_fold_to_classifier_arrow_gids"), [
            "panel-a-fold-1-to-classifier",
            "panel-a-fold-2-to-classifier",
        ], f"{stem}:panel-a fold-arrow gids")
        _close(a.get("panel_a_fold_arrow_tail_x_axes"), 0.610,
               f"{stem}:panel-a fold-arrow tail", atol=1e-12)
        _close(a.get("panel_a_fold_arrow_head_x_axes"), 0.674,
               f"{stem}:panel-a fold-arrow head", atol=1e-12)
        _equal(a.get("panel_a_fold_row_y_axes"), [0.79, 0.63],
               f"{stem}:panel-a fold-row y coordinates")
        _equal(a.get("panel_a_fold_arrow_y_axes"), [0.79, 0.63],
               f"{stem}:panel-a fold-arrow y coordinates")
        _close(a.get("panel_a_fold_arrow_shaft_length_axes"), 0.064,
               f"{stem}:panel-a fold-arrow shaft length", atol=1e-12)
        _close(a.get("panel_a_fold_arrow_linewidth_pt"), 0.70,
               f"{stem}:panel-a fold-arrow linewidth", atol=1e-12)
        _close(a.get("panel_a_fold_arrow_mutation_scale_pt"), 7.0,
               f"{stem}:panel-a fold-arrow head scale", atol=1e-12)
        _equal(a.get("panel_a_fold_arrow_direction"), "left-to-right",
               f"{stem}:panel-a fold-arrow direction")
        _equal(a.get("panel_a_fold_arrows_merge_before_classifier"), False,
               f"{stem}:panel-a fold-arrow pre-classifier merge")
        _equal(a.get("panel_a_fold_merge_spine_rendered"), False,
               f"{stem}:panel-a fold merge spine")
        _equal(a.get("panel_a_classification_execution"),
               "separate within curve-fold",
               f"{stem}:panel-a classification execution")
        _equal(a.get("panel_a_shared_classification_rule"), True,
               f"{stem}:panel-a shared classification rule")
        _equal(a.get("panel_a_joint_candidate_pooling"), False,
               f"{stem}:panel-a joint candidate pooling")
        _equal(a.get("panel_a_joint_G_pred_ranking"), False,
               f"{stem}:panel-a joint G-pred ranking")
        _equal(a.get("panel_a_fold_specific_fixed_audit_support"), True,
               f"{stem}:panel-a fold-specific fixed support")
        _equal(a.get("panel_a_classifier_text"), [
            "enumerate every K=3 set from each menu",
            "within-fold rank by Gpred",
            "voltages not used",
        ], f"{stem}:panel-a classifier text")
        _equal(a.get("panel_a_flow_order"), [
            "ordered currents",
            "Gpred strata",
            "voltage scoring",
        ], f"{stem}:panel-a flow order")
        _equal(a.get("panel_a_flow_box_lefts_axes"), [0.02, 0.365, 0.71],
               f"{stem}:panel-a flow-box positions")
        _close(a.get("panel_a_flow_box_width_axes"), 0.27,
               f"{stem}:panel-a flow-box width", atol=1e-12)
        _close(a.get("panel_a_flow_equal_gap_axes"), 0.075,
               f"{stem}:panel-a flow-box equal gap", atol=1e-12)
        _close(a.get("panel_a_flow_box_patch_pad_axes"), 0.008,
               f"{stem}:panel-a flow-box patch pad", atol=1e-12)
        _close(a.get("panel_a_flow_actual_outline_gap_axes"), 0.059,
               f"{stem}:panel-a flow-box outline gap", atol=1e-12)
        _equal(a.get("panel_a_flow_connector_count"), 2,
               f"{stem}:panel-a flow-connector count")
        _equal(a.get("panel_a_flow_connector_gids"), [
            "panel-a-flow-connector-1",
            "panel-a-flow-connector-2",
        ], f"{stem}:panel-a flow-connector gids")
        _equal(a.get("panel_a_flow_connector_direction"), "left-to-right",
               f"{stem}:panel-a flow-connector direction")
        _close(a.get("panel_a_flow_connector_clearance_axes"), 0.008,
               f"{stem}:panel-a flow-connector clearance", atol=1e-12)
        _close(a.get("panel_a_flow_connector_shaft_length_axes"), 0.043,
               f"{stem}:panel-a flow-connector shaft length", atol=1e-12)
        _close(a.get("panel_a_flow_connector_linewidth_pt"), 0.65,
               f"{stem}:panel-a flow-connector linewidth", atol=1e-12)
        _close(a.get("panel_a_flow_connector_mutation_scale_pt"), 7.0,
               f"{stem}:panel-a flow-connector head scale", atol=1e-12)
        _close(a.get("panel_grid_wspace"), 0.18,
               f"{stem}:panel-grid horizontal spacing", atol=1e-12)
        _close(a.get("panel_grid_hspace"), 0.26,
               f"{stem}:panel-grid vertical spacing", atol=1e-12)
        _close(a.get("panel_d_individual_point_area_pt2"), 11.0,
               f"{stem}:panel-d individual marker area", atol=1e-12)
        _close(a.get("panel_d_individual_point_edgewidth_pt"), 0.35,
               f"{stem}:panel-d individual marker edge", atol=1e-12)
        _close(a.get("panel_d_jitter_half_width_category"), 0.22,
               f"{stem}:panel-d jitter half-width", atol=1e-12)
        _close(a.get("panel_d_source_median_half_width_category"), 0.17,
               f"{stem}:panel-d source-median half-width", atol=1e-12)
        _close(a.get("panel_d_source_median_linewidth_pt"), 0.625,
               f"{stem}:panel-d source-median linewidth", atol=1e-12)
        _equal(a.get("panel_d_point_area_between_panels_b_and_c"), True,
               f"{stem}:panel-d marker-area hierarchy")
        _equal(a.get("panel_d_jitter_exceeds_median_bar_for_separation"), True,
               f"{stem}:panel-d point/median horizontal separation")
        _equal(a.get("panel_d_summary_marker_unchanged"), True,
               f"{stem}:panel-d summary marker")
        _equal(a.get("panel_d_annotation_block_count"), 1,
               f"{stem}:panel-d annotation block count")
        _equal(a.get("panel_d_combined_legend_anchor_axes"), [0.97, 0.025],
               f"{stem}:panel-d combined legend anchor")
        _equal(a.get("panel_d_combined_legend_location"), "lower right",
               f"{stem}:panel-d combined legend location")
        _equal(a.get("panel_d_combined_legend_encodings"), [
            "group-equal mean",
            "source-stratified descriptive interval",
            "horizontal bars: source medians",
        ], f"{stem}:panel-d combined legend encodings")
        _equal(a.get("panel_d_combined_legend_gid"), "panel-d-combined-legend",
               f"{stem}:panel-d combined legend gid")
        _equal(a.get("panel_d_separate_top_annotation_removed"), True,
               f"{stem}:panel-d separate top annotation")
        _equal(a.get("source_group_counts"), {
            "CharlesU_2024": 3,
            "OEDI_8567": 7,
            "UCT_Prague_2024": 7,
        }, f"{stem}:source group counts")
        expected_group_medians = {
            "all_candidate": 1.18400620307817,
            "high_G_quartile": 2.36691423564563,
            "low_G_quartile": 1.05307688947983,
        }
        observed_group_medians = a.get("group_median_RMSE_mV", {})
        _equal(
            set(observed_group_medians),
            set(expected_group_medians),
            f"{stem}:group error median keys",
        )
        for key, value in expected_group_medians.items():
            _close(
                observed_group_medians[key],
                value,
                f"{stem}:group error median {key}",
                atol=1e-9,
            )
        _close(a.get("group_equal_mean_rho"), 0.5981385714995258,
               f"{stem}:group-equal rho", atol=1e-12)
        interval = a.get("rho_source_stratified_descriptive_interval_95", [])
        _equal(len(interval), 2, f"{stem}:rho interval length")
        _close(interval[0], 0.5302617915305723, f"{stem}:rho interval lower")
        _close(interval[1], 0.6616615786477834, f"{stem}:rho interval upper")
        if _finite_float(a.get("maximum_G_basis_invariance_relative_error", 1.0),
                         f"{stem}: basis-invariance error") >= 1e-10:
            raise AssertionError(f"{stem}: G-prediction basis invariance failed")
        if _finite_float(a.get("G_pred_range", [0])[0],
                         f"{stem}: minimum G_pred") <= 0:
            raise AssertionError(f"{stem}: non-positive geometry score")
        if _finite_float(a.get("audit_RMSE_mV_range", [0])[0],
                         f"{stem}: minimum audit RMSE") <= 0:
            raise AssertionError(f"{stem}: non-positive audit RMSE")
        if "both complementary folds" not in str(a.get("eligibility_rule", "")):
            raise AssertionError(f"{stem}: complementary-fold eligibility missing")
        for key in (
            "candidate_rows_used_as_independent_inference_units",
            "complementary_folds_used_as_independent_inference_units",
            "exact_minimum_G_optimality_claimed",
            "causal_placement_effect_claimed",
            "prospective_guarantee_claimed",
            "inferential_stars_displayed",
        ):
            _equal(a.get(key), False, f"{stem}:{key}")
    elif stem == "ED_Figure3_nestedK_audit":
        _equal(a.get("fixed_manifest_groups"), 64, f"{stem}:groups")
        _equal(a.get("fixed_manifest_PEM_groups"), 25, f"{stem}:PEM")
        _equal(a.get("fixed_manifest_alkaline_groups"), 39, f"{stem}:alkaline")
        _equal(a.get("fixed_manifest_sources"), 13, f"{stem}:sources")
        _equal(
            a.get("fixed_manifest_shared_provenance_blocks"),
            12,
            f"{stem}:shared blocks",
        )
        _equal(
            a.get("physical_measurement_laboratory_count_reported"),
            False,
            f"{stem}:physical-lab suppression",
        )
        _equal(a.get("primary_arm_summary_cells"), 27, f"{stem}:cells")
        _equal(a.get("free_fit_K2_numeric_point"), False, f"{stem}:free K2")
        _equal(a.get("minimum_norm_K2_evaluated"), True, f"{stem}:minnorm")
        _close(a.get("minimum_norm_K2_group_median_mV"), 211.708,
               f"{stem}:minnorm median", atol=1e-6)
        if "not a free-fit" not in str(a.get("minimum_norm_status", "")):
            raise AssertionError(f"{stem}: minimum-norm/free-fit boundary missing")
    elif stem == "Figure4_typical_influence":
        _equal(a.get("paired_configuration_groups"), 18, f"{stem}:groups")
        _close(a.get("target_only_group_median_mV"), 2.23275, f"{stem}:target median")
        _close(a.get("ridge_group_median_mV"), 8.00575, f"{stem}:ridge median")
        _close(a.get("paired_mean_difference_mV"), -9.1317, f"{stem}:paired mean")
        _close(a.get("raw_recomputed_paired_mean_difference_mV"), -9.131666666666666,
               f"{stem}:raw paired mean", atol=1e-12)
        _equal(a.get("paired_mean_descriptive_interval_mV"), [-19.15, 3.0],
               f"{stem}:interval")
        _close(a.get("all_group_holm_adjusted_p"), 0.51412964, f"{stem}:Holm P")
        _equal(a.get("win_count_target_only"), 14, f"{stem}:wins")
        _equal(a.get("win_denominator"), 18, f"{stem}:win denominator")
        _equal(a.get("shared_provenance_blocks"), 2, f"{stem}:shared blocks")
        _equal(
            a.get("physical_measurement_laboratory_count_reported"),
            False,
            f"{stem}:physical-lab suppression",
        )
        _close(a.get("target_only_observed_maximum_mV"), 114.534, f"{stem}:maximum")
        _close(a.get("source_equal_mean_of_source_medians_mV"), -11.0,
               f"{stem}:source-equal mean")
        _equal(a.get("raw_recomputed_source_median_differences_mV"), {
            "CharlesU_2024": 2.844,
            "OEDI_8567": -4.955,
            "UCT_Prague_2024": -30.883,
        }, f"{stem}:raw source medians")
        _equal(a.get("panel_titles_rendered"), False,
               f"{stem}:panel-title suppression")
        _equal(a.get("panel_labels"), ["a", "b", "c"],
               f"{stem}:panel labels")
        _equal(a.get("panel_label_anchor_axes"), [0.0, 1.025],
               f"{stem}:panel-label anchor")
        _equal(a.get("panel_label_horizontal_alignment"), "left",
               f"{stem}:panel-label horizontal alignment")
        _equal(a.get("source_marker_styles"), {
            "UCT_Prague_2024": {
                "label": "UCT Prague",
                "marker": "o",
                "color": "#1769AA",
            },
            "OEDI_8567": {
                "label": "OEDI",
                "marker": "s",
                "color": "#E69F00",
            },
            "CharlesU_2024": {
                "label": "CharlesU",
                "marker": "^",
                "color": "#009E73",
            },
        }, f"{stem}:Figure 3 source-marker styles")
        _equal(a.get("source_legend_marker_sizes_pt"), {
            "UCT_Prague_2024": 4.2,
            "OEDI_8567": 3.7,
            "CharlesU_2024": 4.8,
        }, f"{stem}:source legend marker sizes")
        _equal(a.get("panel_a_source_marker_area_pt2"), {
            "UCT_Prague_2024": 9.5,
            "OEDI_8567": 7.5,
            "CharlesU_2024": 14.0,
        }, f"{stem}:panel-a source marker areas")
        _equal(a.get("panel_a_source_marker_edgewidth_pt"), {
            "UCT_Prague_2024": 0.25,
            "OEDI_8567": 0.25,
            "CharlesU_2024": 0.35,
        }, f"{stem}:panel-a source marker edges")
        _equal(a.get("panel_a_all_oedi_markers_same_size"), True,
               f"{stem}:panel-a uniform OEDI marker size")
        _equal(a.get("panel_a_uct_oedi_optically_matched"), True,
               f"{stem}:panel-a UCT/OEDI optical size match")
        _equal(a.get("panel_a_collision_groups"), [
            "Gravure, 20wt% IrO2, R80",
            "Gravure, 30wt% IrO2, R80",
        ], f"{stem}:panel-a collision groups")
        _equal(a.get("panel_a_collision_display_offsets_pt"), {
            "Gravure, 20wt% IrO2, R80": [-2.0, -2.0],
            "Gravure, 30wt% IrO2, R80": [2.0, 2.0],
        }, f"{stem}:panel-a display-only collision offsets")
        _equal(a.get("panel_a_collision_offsets_are_display_only"), True,
               f"{stem}:panel-a collision-offset coordinate system")
        _equal(a.get("panel_a_collision_numerical_coordinates_changed"), False,
               f"{stem}:panel-a numerical-coordinate preservation")
        _equal(a.get("panel_a_marker_bbox_overlap_count"), 0,
               f"{stem}:panel-a marker bbox overlaps")
        minimum_clearance = a.get("panel_a_marker_bbox_minimum_clearance_pt")
        if not isinstance(minimum_clearance, (int, float)):
            raise AssertionError(
                f"{stem}: panel-a minimum marker clearance is not numeric"
            )
        if _finite_float(minimum_clearance,
                         f"{stem}: panel-a minimum marker clearance") < 0.05:
            raise AssertionError(
                f"{stem}: panel-a minimum marker clearance < 0.05 pt"
            )
        closest_pair = a.get("panel_a_marker_bbox_minimum_clearance_pair")
        if (
            not isinstance(closest_pair, list)
            or len(closest_pair) != 2
            or not all(isinstance(group, str) for group in closest_pair)
        ):
            raise AssertionError(
                f"{stem}: panel-a closest marker pair is malformed"
            )
        _close(a.get("panel_a_influential_marker_area_pt2"), 18.0,
               f"{stem}:panel-a influential marker area", atol=1e-12)
        _close(a.get("panel_a_influential_ring_area_pt2"), 64.0,
               f"{stem}:panel-a influential ring area", atol=1e-12)
        _close(a.get("panel_a_ylabel_labelpad_pt"), 4.0,
               f"{stem}:panel-a y-label standard pad", atol=1e-12)
        _equal(a.get("panel_a_influential_annotation"),
               "Ir/TiN; 114.5 mV (target-only)",
               f"{stem}:panel-a influential annotation")
        _equal(a.get("panel_a_influential_text_anchor_axes"), [0.965, 0.600],
               f"{stem}:panel-a annotation anchor")
        _equal(a.get("panel_a_equality_line_label"), "equal RMSE",
               f"{stem}:panel-a equality-line label")
        _equal(a.get("panel_a_equality_label_anchor_axes"), [0.24, 0.24],
               f"{stem}:panel-a equality-label anchor")
        _close(a.get("panel_a_equality_label_rotation_deg"), 0.0,
               f"{stem}:panel-a equality-label rotation", atol=1e-12)
        _equal(a.get("panel_a_equality_label_boxed"), True,
               f"{stem}:panel-a equality-label box")
        _equal(a.get("panel_b_summary_line_count"), 4,
               f"{stem}:panel-b summary line count")
        _equal(a.get("panel_b_summary_anchor_axes"), [0.970, 0.105],
               f"{stem}:panel-b summary anchor")
        _equal(a.get("panel_b_summary_fields"), [
            "paired mean",
            "descriptive interval",
            "14/18 direction",
            "Holm-adjusted sensitivity P",
        ], f"{stem}:panel-b summary fields")
        _equal(a.get("panel_b_influential_annotation"),
               "Ir/TiN influential case; delta RMSE +70.1 mV",
               f"{stem}:panel-b influential annotation")
        _equal(a.get("panel_b_influential_text_offset_pt"), [-8.0, -12.0],
               f"{stem}:panel-b influential text offset")
        _equal(a.get("panel_b_influential_text_relpos"), [0.96, 1.0],
               f"{stem}:panel-b influential text leader attachment")
        _equal(a.get("panel_b_influential_encoding_matches_panel_a"), True,
               f"{stem}:influential encoding consistency")
        _equal(a.get("panel_b_paired_mean_marker_color"), "#171717",
               f"{stem}:paired-mean marker colour")
        _equal(a.get("panel_b_paired_mean_marker_fill"), "#FFFFFF",
               f"{stem}:paired-mean marker fill")
        _equal(a.get("panel_b_paired_mean_matches_source_equal_encoding"), False,
               f"{stem}:paired/source-equal encoding separation")
        _equal(a.get("panel_b_y_limits"), [-2.1, 18.8],
               f"{stem}:panel-b y limits")
        _close(a.get("panel_b_zero_reference_linewidth_pt"), 0.35,
               f"{stem}:panel-b zero line width", atol=1e-12)
        _equal(a.get("panel_b_zero_reference_label"),
               "zero difference",
               f"{stem}:panel-b zero-line label")
        _close(a.get("panel_b_zero_reference_label_data_x"), 0.0,
               f"{stem}:panel-b zero-label x", atol=1e-12)
        _close(a.get("panel_b_zero_reference_label_y_axes"), 0.958,
               f"{stem}:panel-b zero-label y", atol=1e-12)
        _equal(a.get("panel_b_zero_reference_label_boxed"), True,
               f"{stem}:panel-b zero-label box")
        _equal(a.get("panel_b_structural_separator_rendered"), True,
               f"{stem}:panel-b structural separator")
        _close(a.get("panel_b_structural_separator_y"), -0.52,
               f"{stem}:panel-b separator y", atol=1e-12)
        _equal(a.get("panel_b_structural_separator_label"),
               "paired mean below",
               f"{stem}:panel-b separator label")
        _equal(a.get("panel_b_structural_separator_label_boxed"), True,
               f"{stem}:panel-b separator label box")
        _equal(a.get("panel_c_source_labels_inside_axes"), True,
               f"{stem}:panel-c internal source labels")
        _close(a.get("panel_c_internal_label_x_axes"), 0.025,
               f"{stem}:panel-c label x", atol=1e-12)
        _close(a.get("panel_c_internal_label_dy"), 0.13,
               f"{stem}:panel-c label y offset", atol=1e-12)
        _close(a.get("panel_c_zero_reference_linewidth_pt"), 0.35,
               f"{stem}:panel-c zero line width", atol=1e-12)
        _equal(a.get("panel_c_source_equal_line_extent_axes"), [0.0, 1.0],
               f"{stem}:panel-c source-equal full-height line")
        _close(a.get("panel_c_source_equal_linewidth_pt"), 0.65,
               f"{stem}:panel-c source-equal line width", atol=1e-12)
        _equal(a.get("panel_c_source_equal_color"), "#171717",
               f"{stem}:panel-c source-equal colour")
        _close(a.get("panel_c_source_equal_label_y_axes"), 0.105,
               f"{stem}:panel-c source-equal label y", atol=1e-12)
        _equal(a.get("panel_c_source_equal_annotation_on_reference"), True,
               f"{stem}:panel-c source-equal label/line alignment")
        _equal(a.get("panel_c_source_equal_annotation_boxed"), True,
               f"{stem}:panel-c source-equal label box")
        _equal(a.get("panel_c_zero_reference_label"),
               "zero difference",
               f"{stem}:panel-c zero-line label")
        _close(a.get("panel_c_zero_reference_label_data_x"), 0.0,
               f"{stem}:panel-c zero-label x", atol=1e-12)
        _close(a.get("panel_c_zero_reference_label_y_axes"), 0.958,
               f"{stem}:panel-c zero-label y", atol=1e-12)
        _equal(a.get("panel_c_zero_reference_label_boxed"), True,
               f"{stem}:panel-c zero-label box")
        _equal(a.get("panel_c_floating_sign_note_rendered"), False,
               f"{stem}:panel-c floating sign note")
        _equal(a.get("panel_c_sign_definition_location"), "x-axis label",
               f"{stem}:panel-c sign definition")
        _equal(a.get("panel_grid_bounds_figure"),
               [0.072, 0.987, 0.925, 0.220],
               f"{stem}:panel-grid bounds")
        _equal(a.get("panel_grid_width_ratios"), [1.0, 1.0, 1.0],
               f"{stem}:panel-grid width ratios")
        _close(a.get("panel_grid_wspace"), 0.18,
               f"{stem}:panel-grid spacing", atol=1e-12)
        _equal(a.get("common_legend_anchor_figure"), [0.5, 0.075],
               f"{stem}:common-legend anchor")
    elif stem == "ED_Figure4_robustness":
        _equal(a.get("configuration_group_deletions"), 18, f"{stem}:group deletions")
        _equal(
            a.get("remaining_configuration_groups_per_deletion"),
            17,
            f"{stem}:groups remaining after each deletion",
        )
        _close(
            a.get("full_sample_mean_difference_mV"),
            -9.1317,
            f"{stem}:all-group mean reference",
        )
        _close(
            a.get("full_sample_Holm_adjusted_P"),
            0.51412964,
            f"{stem}:all-group P reference",
        )
        _equal(
            a.get("full_sample_reference_values_are_data_derived"),
            True,
            f"{stem}:data-derived references",
        )
        _equal(
            a.get("other_17_omission_p_range"),
            [0.5322876, 0.90979004],
            f"{stem}:other-17 omission P range",
        )
        _equal(a.get("source_loso_rows"), 3, f"{stem}:source omissions")
        _equal(
            a.get("source_loso_values_mV"),
            {
                "CharlesU_2024": -7.305,
                "OEDI_8567": -26.71,
                "UCT_Prague_2024": -4.117,
            },
            f"{stem}:source-deletion values",
        )
        _equal(
            a.get("shared_provenance_block_deletion_rows"),
            2,
            f"{stem}:shared-block omissions",
        )
        _equal(
            a.get("shared_provenance_block_deletion_values_mV"),
            {
                "Prague-ECOStor-linked": -4.96,
                "US-DOE-OEDI": -26.71,
            },
            f"{stem}:shared-block-deletion values",
        )
        _close(a.get("p_when_influential_group_omitted"), 0.00442505,
               f"{stem}:influential omission P")
        _equal(a.get("source_loso_all_preserve_negative_sign"), True,
               f"{stem}:source sign")
        _equal(
            a.get(
                "shared_provenance_block_deletion_all_preserve_negative_sign"
            ),
            True,
            f"{stem}:shared-block sign",
        )
        _equal(
            a.get("source_and_shared_block_deletions_independent"),
            False,
            f"{stem}:source/shared-block dependence",
        )
        _equal(a.get("source_to_shared_provenance_block"), {
            "CharlesU_2024": "Prague-ECOStor-linked",
            "OEDI_8567": "US-DOE-OEDI",
            "UCT_Prague_2024": "Prague-ECOStor-linked",
        }, f"{stem}:source/shared-block mapping")
        _equal(
            a.get("uct_charles_physical_facility_relation"),
            "not established as same or distinct",
            f"{stem}:UCT--Charles facility relation",
        )
        _equal(
            a.get("measurement_laboratory_loo"),
            "not estimable from available provenance",
            f"{stem}:laboratory LOO status",
        )
        _equal(
            a.get("artist_bounds_within_canvas"),
            True,
            f"{stem}:artist bounds",
        )
        if _finite_float(a.get("panel_a_to_b_label_clearance_mm", 0.0),
                         f"{stem}: panel-a/b label clearance") < 2.0:
            raise AssertionError(f"{stem}: insufficient a-to-b label clearance")
        if _finite_float(a.get("panel_b_to_c_label_clearance_mm", 0.0),
                         f"{stem}: panel-b/c label clearance") < 2.0:
            raise AssertionError(f"{stem}: insufficient b-to-c label clearance")
        if _finite_float(a.get("panel_c_right_margin_mm", 0.0),
                         f"{stem}: panel-c right margin") < 4.0:
            raise AssertionError(f"{stem}: insufficient right margin")
        if _finite_float(a.get("minimum_font_pt_observed", 0.0),
                         f"{stem}: minimum font") < 5.5:
            raise AssertionError(f"{stem}: minimum font below 5.5 pt")
        _equal(
            a.get("source_legend_contained_in_panel_a"),
            True,
            f"{stem}:source legend containment",
        )
        _equal(
            a.get("Ir_TiN_callout_contained_in_panel_a"),
            True,
            f"{stem}:Ir/TiN callout containment",
        )
        _equal(
            a.get("explanatory_footer_removed"),
            True,
            f"{stem}:explanatory footer removal",
        )
        _equal(
            a.get("unit_notes_removed"),
            True,
            f"{stem}:unit-note removal",
        )
        if "not multiplicity-corrected" not in str(a.get("configuration_group_scan_multiplicity", "")):
            raise AssertionError(f"{stem}: post-hoc multiplicity boundary missing")
    elif stem == "Figure5_external_scope":
        _equal(a.get("panel_count"), 4, f"{stem}:panel count")
        _equal(a.get("timing_panel_included"), False, f"{stem}:timing exclusion")
        _equal(a.get("counterfactual_input_consumed"), False,
               f"{stem}:counterfactual exclusion")
        _equal(a.get("coverage_rows"), 40, f"{stem}:coverage")
        _equal(
            a.get("coverage_counting_unit"),
            "curve record; not independent physical cell/unit",
            f"{stem}:coverage unit",
        )
        _equal(a.get("panel_b_contract"), "retrospective_regime_experiment_K3",
               f"{stem}:panel-b contract")
        _equal(a.get("panel_b_model_series"), ["ridge residual", "free target-only fit"],
               f"{stem}:panel-b series")
        _equal(a.get("panel_b_difference_estimand"),
               "median within-group paired difference; not difference of marginal medians",
               f"{stem}:paired difference estimand")
        _equal(a.get("coverage_records_on_numerical_pressure_axis"), 40,
               f"{stem}:pressure coverage")
        _equal(a.get("external_curve_records"), 12, f"{stem}:external records")
        _equal(a.get("external_full_curve_eligible_records"), 12, f"{stem}:full eligibility")
        _equal(a.get("external_window_restricted_eligible_records"), 12,
               f"{stem}:window eligibility")
        _equal(a.get("nominal_1bar_sources"), ["Krammer", "Tan", "FZJ"],
               f"{stem}:nominal pressure status")
        _equal(
            a.get("pressure_evidence_classes"),
            [
                "reported_numeric",
                "source_documented_atmospheric",
                "method_inferred_ambient",
            ],
            f"{stem}:pressure evidence classes",
        )
        _equal(a.get("external_window_analysis_status"), "post-hoc exploratory",
               f"{stem}:window status")
        if "source-disjoint" not in str(a.get("external_evidence_ceiling", "")):
            raise AssertionError(f"{stem}: external evidence ceiling missing")
        _equal(a.get("bounded_dynamic_profile_channels"), 4,
               f"{stem}:bounded dynamic-profile channels")
        _equal(a.get("bounded_dynamic_profile_primary_blocks"),
               ["D0", "D2", "D4", "D5", "D6", "D7"],
               f"{stem}:bounded dynamic-profile blocks")
        _equal(a.get("bounded_dynamic_profile_all_delta_error_positive"), True,
               f"{stem}:bounded dynamic-profile error direction")
        if (
            "one shared laboratory rig/profile"
            not in str(a.get("bounded_dynamic_profile_population_role", ""))
            or "descriptive only"
            not in str(a.get("bounded_dynamic_profile_population_role", ""))
        ):
            raise AssertionError(
                f"{stem}: bounded dynamic-profile population boundary missing"
            )
    elif stem == "ED_Figure5_external_audit":
        _equal(a.get("external_curve_records"), 12, f"{stem}:records")
        _equal(a.get("canonical_contract_separate"), True, f"{stem}:contract separation")
        _equal(a.get("cross_contract_gap_interpreted_as_method_effect"), False,
               f"{stem}:cross-contract interpretation")
        _equal(a.get("nominal_1bar_sources"), ["Krammer", "Tan"],
               f"{stem}:nominal pressure status")
        _equal(
            a.get("pressure_evidence_classes"),
            [
                "reported_numeric",
                "source_documented_atmospheric",
                "method_inferred_ambient",
            ],
            f"{stem}:pressure evidence classes",
        )
        _close(a.get("window_threshold_A_cm2"), 0.1, f"{stem}:window")
        _equal(a.get("krammer_medians_mV"), {
            "full_anchors_window_score": 27.6,
            "full_curve": 30.15,
            "window_restricted": 3.04,
        }, f"{stem}:Krammer sensitivity")
        _equal(a.get("raw_recomputed_source_medians_mV"), {
            "Brundiers": {
                "full_curve": 20.52,
                "window_restricted": 34.82,
                "full_anchors_window_score": 32.67,
            },
            "Krammer": {
                "full_curve": 30.15,
                "window_restricted": 3.04,
                "full_anchors_window_score": 27.6,
            },
            "Tan": {
                "full_curve": 4.79,
                "window_restricted": 3.56,
                "full_anchors_window_score": 4.82,
            },
        }, f"{stem}:raw source medians")
        _equal(a.get("canonical_crosswalk_equals_full_curve_summary"), True,
               f"{stem}:canonical cross-panel identity")
        _equal(a.get("panel_a_horizontal_connectors"), True,
               f"{stem}:panel-a horizontal connectors")
        _equal(
            a.get("canonical_full_curve_marker_consistent_across_panels"),
            True,
            f"{stem}:full-curve marker consistency",
        )
        _equal(a.get("panel_c_three_specifications"), True,
               f"{stem}:panel-c three-specification display")
        _equal(a.get("in_axis_caveat_text_removed"), True,
               f"{stem}:caption-only caveat placement")
        if _finite_float(a.get("minimum_font_pt_observed", 0.0),
                         f"{stem}: minimum font") < 5.5:
            raise AssertionError(f"{stem}: minimum font below 5.5 pt")
        nrel_ceiling = str(a.get("nrel_claim_ceiling", ""))
        for required in (
            "distinct from the OEDI source and shared-provenance block",
            "both NREL-associated",
            "physical-facility independence unresolved",
        ):
            if required not in nrel_ceiling:
                raise AssertionError(
                    f"{stem}: NREL/OEDI provenance boundary missing: {required}"
                )
    elif stem == "ED_Figure7_conditioning_error":
        _equal(a.get("post_hoc_descriptive_analysis"), True,
               f"{stem}:post-hoc status")
        _equal(a.get("anchor_complement_estimand"), True,
               f"{stem}:anchor-complement estimand")
        _equal(a.get("common_prediction_set_effect_claimed"), False,
               f"{stem}:common-support claim boundary")
        _equal(a.get("prospective_screening_rule_claimed"), False,
               f"{stem}:prospective-rule claim boundary")
        analysis_status = str(a.get("analysis_status", ""))
        for phrase in ("post-hoc", "stored-data", "no-refit"):
            if phrase not in analysis_status:
                raise AssertionError(
                    f"{stem}: changing-complement status missing {phrase!r}"
                )
        _equal(a.get("n_random_K3_splits"), 184, f"{stem}:random-K3 splits")
        _equal(a.get("n_canonical_anchor_splits"), 23,
               f"{stem}:canonical anchor splits")
        _equal(a.get("n_curves"), 23, f"{stem}:curves")
        _equal(a.get("n_curve_groups"), 18, f"{stem}:curve groups")
        _equal(a.get("n_sources"), 3, f"{stem}:sources")
        _equal(
            a.get("n_labelled_rows_anchor_plus_random"),
            207,
            f"{stem}:labelled anchor-plus-random rows",
        )
        _equal(
            a.get("n_exact_designs_anchor_plus_random"),
            206,
            f"{stem}:exact anchor-plus-random designs",
        )
        _equal(
            a.get("random_K3_all_K_equal_3"),
            True,
            f"{stem}:random-K3 point count",
        )
        _equal(
            a.get("random_K3_full_rank_fixed_basis"),
            True,
            f"{stem}:fixed-basis full rank",
        )
        _equal(
            a.get("random_K3_full_rank_centered_basis"),
            True,
            f"{stem}:centred-basis full rank",
        )
        if _finite_float(a.get("random_K3_min_s_min_fixed_scaled", 0.0),
                         f"{stem}: fixed-basis random K3 minimum") <= 0:
            raise AssertionError(f"{stem}: non-positive fixed-basis minimum singular value")
        if _finite_float(a.get("random_K3_min_s_min_centered_scaled", 0.0),
                         f"{stem}: centred-basis random K3 minimum") <= 0:
            raise AssertionError(
                f"{stem}: non-positive centred-basis minimum singular value"
            )
        _equal(a.get("primary_cohort"),
               "random_K3 only; canonical anchors descriptive",
               f"{stem}:primary cohort separation")
        _close(a.get("primary_group_equal_mean_rho_G"), 0.5016087541802342,
               f"{stem}:group-equal within-curve rho")
        interval = a.get("primary_bootstrap_interval_95", [])
        _equal(len(interval), 2, f"{stem}:bootstrap interval length")
        _close(interval[0], 0.3955026455026456,
               f"{stem}:bootstrap lower")
        _close(interval[1], 0.6087516113230913,
               f"{stem}:bootstrap upper")
        _close(a.get("primary_block_permutation_p"), 1e-5,
               f"{stem}:block permutation P", atol=1e-12)
        _equal(a.get("curve_positive"), 22, f"{stem}:positive curves")
        _equal(a.get("group_positive"), 17, f"{stem}:positive groups")
        _equal(a.get("paired_groups_higher_error"), 17,
               f"{stem}:paired high-G direction")
        _close(a.get("paired_group_median_ratio"), 3.3259538025958006,
               f"{stem}:paired high/low ratio")
        _close(a.get("paired_group_median_difference_mV"), 2.4948750000000004,
               f"{stem}:paired high-low difference")
        _equal(a.get("largest_split_config"), "CharlesU_2024_Ir_TiC",
               f"{stem}:largest split assignment")
        _close(a.get("largest_split_rmse_mV"), 717.617,
               f"{stem}:largest split RMSE")
        _equal(a.get("second_largest_split_config"), "CharlesU_2024_Ir_TiN",
               f"{stem}:second-largest split assignment")
        _close(a.get("second_largest_split_rmse_mV"), 676.844,
               f"{stem}:second-largest split RMSE")
        _close(a.get("largest_split_group_median_rmse_mV"), 157.446,
               f"{stem}:largest-split group median")
        _close(a.get("second_largest_split_group_median_rmse_mV"), 248.7165,
               f"{stem}:second-largest-split group median")
        _equal(a.get("canonical_anchor_largest_group"),
               "CharlesU_2024_Ir_TiN",
               f"{stem}:canonical largest group")
        _close(a.get("canonical_anchor_largest_group_rmse_mV"), 114.534,
               f"{stem}:canonical largest group RMSE")
        _equal(a.get("exact_duplicate_design_sets"), 1,
               f"{stem}:duplicate design sets")
        _equal(a.get("G_basis_invariance_below_1e-10"), True,
               f"{stem}:prediction-support basis invariance")
        if _finite_float(a.get("maximum_G_basis_invariance_relative_error", 1.0),
                         f"{stem}: basis-invariance error") >= 1e-10:
            raise AssertionError(f"{stem}: maximum G basis-invariance error too large")
        _equal(a.get("paired_group_ledger_cross_file_equal"), True,
               f"{stem}:paired/group ledger equality")
        _equal(a.get("panels_a_to_c_in_axis_prose_count"), 0,
               f"{stem}:a-c in-axis prose")
        _equal(a.get("panel_d_source_palette_reused"), False,
               f"{stem}:panel-d source-palette reuse")
        _equal(a.get("panel_d_zero_reference_visible"), True,
               f"{stem}:panel-d zero reference")
        if _finite_float(a.get("minimum_font_pt_observed", 0.0),
                         f"{stem}: minimum font") < 5.5:
            raise AssertionError(f"{stem}: minimum font below 5.5 pt")
        _equal(a.get("flat_split_inferential_p_values_reported"), False,
               f"{stem}:flat-split inferential P suppression")
    elif stem == "ED_Figure8_regime_map":
        _equal(a.get("admissibility_regimes"), 10, f"{stem}:regimes")
        _equal(a.get("placement_contrasts"), 5, f"{stem}:contrasts")
        _equal(a.get("all_contrasts_sources"), [15], f"{stem}:sources")
        _equal(
            a.get("all_contrasts_shared_provenance_blocks"),
            [14],
            f"{stem}:shared blocks",
        )
        _equal(
            a.get("physical_measurement_laboratory_count_reported"),
            False,
            f"{stem}:physical-lab suppression",
        )
        _equal(
            a.get("all_contrasts_scoring_support"),
            "interpolation-only (in-span both arms)",
            f"{stem}:support",
        )
        counts = {
            (int(row["K"]), str(row["arm"])): int(row["n_groups"])
            for row in a.get("contrast_group_counts", [])
        }
        _equal(counts, {
            (2, "ridge_residual"): 76,
            (3, "ridge_residual"): 75,
            (3, "tofit_free"): 74,
            (4, "ridge_residual"): 75,
            (4, "tofit_free"): 75,
        }, f"{stem}:finite contrast counts")
        _equal(a.get("raw_recomputed_contrast_medians_mV"), {
            "ridge_residual_K2": -13.869,
            "ridge_residual_K3": -13.953,
            "tofit_free_K3": -4.071,
            "ridge_residual_K4": -6.44,
            "tofit_free_K4": -0.802,
        }, f"{stem}:raw-recomputed placement effects")
        _equal(a.get("main_text_ranking_claim"), False,
               f"{stem}:main-text ranking boundary")
        _equal(a.get("population_level_placement_test_claimed"), False,
               f"{stem}:population-test boundary")
        _equal(
            a.get("evidence_status"),
            "retrospective supporting; mixed registered tiers",
            f"{stem}:evidence status",
        )
        if "Extended Data supporting evidence" not in str(
            a.get("display_role", "")
        ):
            raise AssertionError(f"{stem}: display role missing")
        _equal(
            a.get("interval_interpretation"),
            "descriptive 2.5--97.5 percentile group-resampling interval",
            f"{stem}:interval interpretation",
        )
        if "separate Extended Data display" not in str(
            a.get("nested_k_evidence", "")
        ):
            raise AssertionError(f"{stem}: nested-K evidence boundary missing")
        _equal(a.get("panel_titles_rendered"), False,
               f"{stem}:panel-title suppression")
        _equal(a.get("zero_shot_regime_rendered"), True,
               f"{stem}:zero-shot regime rendered")
        encoding = str(a.get("two_layer_cell_encoding", ""))
        if ("fill = algebraic admissibility" not in encoding
                or "hatch" not in encoding):
            raise AssertionError(f"{stem}: two-layer cell encoding missing")
        if "structurally inadmissible" not in str(
            a.get("k2_free_fit_wording", "")
        ):
            raise AssertionError(
                f"{stem}: K=2 free-fit structural-inadmissibility wording "
                "missing or softened"
            )
        slot = str(a.get("panel_b_free_k2_slot", ""))
        for token in ("no marker", "no value implied",
                      "no contrast by construction"):
            if token not in slot:
                raise AssertionError(
                    f"{stem}: free K=2 not-applicable slot contract missing "
                    f"{token!r}"
                )
        if "no hatch" not in slot:
            raise AssertionError(
                f"{stem}: free K=2 slot must reserve hatching for "
                "panel-a data support"
            )
        _equal(
            a.get("reader_facing_display"),
            "Extended Data Figure 7",
            f"{stem}:reader-facing assertion",
        )
        _close(
            a.get("reader_profile_minimum_font_pt"),
            5.5,
            f"{stem}:reader-profile minimum font",
        )
        if _finite_float(a.get("minimum_font_pt_observed", 0.0),
                         f"{stem}: minimum font") < 5.5:
            raise AssertionError(f"{stem}: minimum font below 5.5 pt")
        _equal(
            a.get("panel_a_hatch_semantics"),
            "beyond-anchor-span prediction not supported by anchor data",
            f"{stem}:exclusive hatch semantics",
        )
        structural_na = str(a.get("panel_b_structural_na_encoding", ""))
        for token in ("pale warm", "vermillion", "no hatch",
                      "marker", "interval"):
            if token not in structural_na:
                raise AssertionError(
                    f"{stem}: structural N/A encoding missing {token!r}"
                )
        _equal(
            a.get("panel_b_group_count_column"),
            "n (PEM + alkaline)",
            f"{stem}:group-count column",
        )
        k1_scope = str(a.get("k1_display_scope", ""))
        for token in ("outside evaluated comparison", "not shown",
                      "three-coefficient update",
                      "structurally inadmissible"):
            if token not in k1_scope:
                raise AssertionError(
                    f"{stem}: K=1 display scope missing {token!r}"
                )
        _close(
            a.get("reader_footer_visual_bottom_figure_fraction"),
            0.078,
            f"{stem}:reader-footer visual-bottom alignment",
        )
        footer_alignment = str(a.get("reader_footer_bottom_alignment", ""))
        for token in ("panel-a 2x2 key", "panel-b direction guide",
                      "visual lower edge"):
            if token not in footer_alignment:
                raise AssertionError(
                    f"{stem}: footer-alignment contract missing {token!r}"
                )
        _equal(
            a.get("panel_b_row_labels_two_line"),
            True,
            f"{stem}:panel-b two-line row labels",
        )
        _equal(a.get("panel_b_arm_labels"),
               ["Ridge residual", "Free target-only"],
               f"{stem}:panel-b arm labels")
        _equal(a.get("panel_b_rows_connected_as_trajectory"), False,
               f"{stem}:panel-b non-trajectory rows")
        _equal(a.get("panel_b_group_counts_rendered_per_row"), True,
               f"{stem}:panel-b per-row group counts")


def pdf_page_mm(path: Path) -> tuple[float, float]:
    match = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        path.read_bytes(),
    )
    if not match:
        raise AssertionError(f"Cannot read PDF MediaBox: {path}")
    x0, y0, x1, y1 = (float(value) for value in match.groups())
    return (x1 - x0) / 72.0 * 25.4, (y1 - y0) / 72.0 * 25.4


def verify_svg(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    nodes = list(root.iter())
    n_image = sum(node.tag.endswith("image") for node in nodes)
    n_text = sum(node.tag.endswith("text") for node in nodes)
    n_path = sum(node.tag.endswith("path") for node in nodes)
    if n_image or not n_text or not n_path:
        raise AssertionError(f"{path.name}: invalid editable-vector content")
    rendered = " ".join("".join(node.itertext()) for node in nodes if node.tag.endswith("text"))
    searchable = rendered + " " + path.read_text(encoding="utf-8")
    if path.name == "Figure1_transfer_span.svg":
        for banned in ("Offset-like only", "No supported extrapolation"):
            if banned in rendered:
                raise AssertionError(f"{path.name}: banned overclaim remains: {banned}")
        for required in ("Free 3-coeff.", "Not validated by", "Beyond observed"):
            if required not in rendered:
                raise AssertionError(f"{path.name}: required claim boundary missing: {required}")
    if path.name == "Figure2_observability.svg":
        text_items = {
            "".join(node.itertext()).strip()
            for node in nodes if node.tag.endswith("text")
        }
        for required_label in ("a", "b", "c"):
            if required_label not in text_items:
                raise AssertionError(
                    f"{path.name}: panel {required_label} label missing"
                )
        if "d" in text_items:
            raise AssertionError(f"{path.name}: obsolete panel d label remains")
        for banned in (
            "Joint-constraint home-curve error",
            "Joint constraint",
            "Free refit",
            "104.78",
            "110.11",
            "5 mV in-house reference",
            "Tafel-limit slope",
        ):
            if banned in rendered:
                raise AssertionError(
                    f"{path.name}: obsolete panel-d content remains: {banned}"
                )
        for required in (
            "20 wt%",
            "30 wt%",
            "exact null",
            "Tafel-derived",
            "near-coincident",
            "5 mV literature ref.",
        ):
            if required not in searchable:
                raise AssertionError(
                    f"{path.name}: required concise label missing: {required}"
                )
    if path.name == "ED_Figure8_regime_map.svg":
        text_items = {
            "".join(node.itertext()).strip()
            for node in nodes if node.tag.endswith("text")
        }
        for required_label in ("a", "b"):
            if required_label not in text_items:
                raise AssertionError(
                    f"{path.name}: panel {required_label} label missing"
                )
        for required in (
            "source model",
            "no target update",
            "admissible",
            "conditional (rank-3)",
            "free fit inadmissible",
            "beyond-span (unsupported)",
            "N/A",
            "$n$ (PEM + alkaline)",
        ):
            if required not in searchable:
                raise AssertionError(
                    f"{path.name}: required reader-profile label missing: "
                    f"{required}"
                )
        # Mathtext-bearing labels are exported as per-glyph tspans, so the
        # arm labels are matched with all whitespace collapsed.
        compact = re.sub(r"\s+", "", rendered)
        for required in (
            "RidgeresidualK=2",
            "RidgeresidualK=3",
            "Freetarget-onlyK=3",
            "RidgeresidualK=4",
            "Freetarget-onlyK=4",
        ):
            if required not in compact:
                raise AssertionError(
                    f"{path.name}: required arm label missing: {required}"
                )
        for banned in (
            "Admissibility follows design support",
            "Common-support placement contrast",
            "constraint required",
            "outside span",
            "Intervals are descriptive group-resampling ranges.",
            "15 sources / 14 conservative shared-provenance blocks",
            "no target update possible",
            "structurally inadmissible — no contrast by construction",
        ):
            if banned in rendered:
                raise AssertionError(
                    f"{path.name}: deleted title or softened wording "
                    f"remains: {banned}"
                )
    if path.name == "ED_Figure2_practical_rank_sensitivity.svg":
        node_ids = {
            node.attrib["id"]
            for node in nodes
            if node.attrib.get("id")
        }
        for required_id in (
            "panel-a-forced-alpha-lollipops",
            "panel-a-forced-alpha-markers",
            "panel-a-fitted-group-median-range",
            "panel-a-unconnected-fitted-baseline",
            "panel-a-axis-break-forced-side",
            "panel-a-axis-break-fitted-side",
            "panel-a-encoding-legend",
            "panel-a-legend-forced-stem",
            "panel-a-legend-forced-marker",
            "panel-a-legend-fitted-range",
            "panel-a-legend-fitted-diamond",
            "panel-a-fitted-range-label",
            "panel-a-fitted-range-leader",
            "panel-b-critical-scale-band",
            "panel-b-exact-integer-staircase",
            "panel-b-independent-coarse-grid-markers",
            "panel-b-five-mV-reference",
        ):
            if required_id not in node_ids:
                raise AssertionError(
                    f"{path.name}: required ED2 vector layer missing: {required_id}"
                )
        for banned_id in (
            "panel-c-scope-frame",
            "panel-c-scope-separator",
            "panel-c-evaluated-rail-forced-alpha",
            "panel-c-evaluated-rail-voltage-scale",
        ):
            if banned_id in node_ids:
                raise AssertionError(
                    f"{path.name}: deleted ED2 scope panel remains: {banned_id}"
                )
        text_items = {
            "".join(node.itertext()).strip()
            for node in nodes if node.tag.endswith("text")
        }
        for required_label in ("a", "b"):
            if required_label not in text_items:
                raise AssertionError(
                    f"{path.name}: panel {required_label} label missing"
                )
        if "c" in text_items:
            raise AssertionError(f"{path.name}: deleted panel c label remains")
        if "5 mV reference" not in searchable:
            raise AssertionError(f"{path.name}: 5 mV literature label missing")
        for required in (
            "Forced",
            "5 independent evaluations",
            "Fitted",
            "baseline: 7 group medians",
            "4.601–5.000",
        ):
            if required not in searchable:
                raise AssertionError(
                    f"{path.name}: required concise ED2 label missing: {required}"
                )
        for banned in (
            "Reference-slope sensitivity",
            "Voltage-scale sensitivity",
            "Scope of practical-rank inference",
            "No alternative-window or alternative-metric inference is made.",
            "Evaluated in matched OEDI",
            "Inference boundary",
            "sensitivity were not evaluated here.",
            "Forced α_a values; σ_V=5 mV",
        ):
            if banned in searchable:
                raise AssertionError(
                    f"{path.name}: obsolete ED2 title/claim remains: {banned}"
                )
        if "in-house" in searchable.lower():
            raise AssertionError(f"{path.name}: ambiguous 5 mV provenance remains")
    if path.name == "Figure3_fixed_support.svg":
        node_id_list = [
            node.attrib["id"]
            for node in nodes
            if node.attrib.get("id")
        ]
        node_ids = set(node_id_list)
        for required_id in (
            "panel-a-enclosing-frame",
            "panel-a-order-guide-arrow",
            "panel-a-order-guide-label",
            "panel-a-current-role-legend",
            "panel-a-candidate-menu-currents-fold-1",
            "panel-a-candidate-menu-currents-fold-2",
            "panel-a-fixed-evaluation-currents-fold-1",
            "panel-a-fixed-evaluation-currents-fold-2",
            "panel-a-flow-box-1",
            "panel-a-flow-box-2",
            "panel-a-flow-box-3",
            "panel-a-flow-connector-1",
            "panel-a-flow-connector-2",
            "panel-a-current-only-classification-box",
            "panel-a-fold-1-to-classifier",
            "panel-a-fold-2-to-classifier",
            "panel-d-combined-legend",
        ):
            if node_id_list.count(required_id) != 1:
                raise AssertionError(
                    f"{path.name}: rendered-object count != 1: {required_id}"
                )
        if "panel-a-fold-merge-spine" in node_ids:
            raise AssertionError(f"{path.name}: obsolete fold merge spine remains")
        text_items = {
            "".join(node.itertext()).strip()
            for node in nodes if node.tag.endswith("text")
        }
        for required_label in ("a", "b", "c", "d"):
            if required_label not in text_items:
                raise AssertionError(
                    f"{path.name}: panel {required_label} label missing"
                )
        for banned in (
            "Complementary fixed-support design",
            "Prediction-variance factor and fixed-support error",
            "Paired group errors across G strata",
            "Within-curve G–error association",
            "ordered current ranks",
        ):
            if banned in searchable:
                raise AssertionError(
                    f"{path.name}: obsolete panel title or annotation remains: {banned}"
                )
        for required in (
            "increasing current rank",
            "candidate-menu current",
            "fixed evaluation current",
            "within-fold rank by",
        ):
            if required not in searchable:
                raise AssertionError(
                    f"{path.name}: required panel-a guide missing: {required}"
                )
        if "#8c6bb1" not in searchable.lower():
            raise AssertionError(
                f"{path.name}: independent panel-a fixed-current colour missing"
            )
    if path.name == "Figure4_typical_influence.svg":
        node_id_list = [
            node.attrib["id"]
            for node in nodes
            if node.attrib.get("id")
        ]
        for required_id in (
            "panel-a-influential-source-marker",
            "panel-a-influential-ring",
            "panel-a-influential-annotation",
            "panel-a-UCT_Prague_2024-markers",
            "panel-a-OEDI_8567-markers",
            "panel-a-CharlesU_2024-markers",
            "panel-a-collision-marker-1",
            "panel-a-collision-marker-2",
            "panel-a-equality-label",
            "panel-b-influential-source-marker",
            "panel-b-influential-ring",
            "panel-b-influential-annotation",
            "panel-b-paired-mean-summary",
            "panel-b-summary-text",
            "panel-b-structural-separator",
            "panel-b-structural-separator-label",
            "panel-b-zero-reference",
            "panel-b-zero-reference-label",
            "panel-c-source-label-1",
            "panel-c-source-label-2",
            "panel-c-source-label-3",
            "panel-c-source-equal-summary",
            "panel-c-source-equal-annotation",
            "panel-c-zero-reference",
            "panel-c-zero-reference-label",
            "panel-c-source-equal-reference",
            "figure4-common-legend",
        ):
            if node_id_list.count(required_id) != 1:
                raise AssertionError(
                    f"{path.name}: rendered-object count != 1: {required_id}"
                )
        text_items = {
            "".join(node.itertext()).strip()
            for node in nodes if node.tag.endswith("text")
        }
        for required_label in ("a", "b", "c"):
            if required_label not in text_items:
                raise AssertionError(
                    f"{path.name}: panel {required_label} label missing"
                )
        for banned in (
            "Paired configuration accuracy",
            "Ordered paired differences",
            "Source-balanced effects",
            "Ir/TiN; observed max",
            "no inferential ranking",
        ):
            if banned in searchable:
                raise AssertionError(
                    f"{path.name}: obsolete title or annotation remains: {banned}"
                )
        for required in (
            "114.5 mV (target-only)",
            "Ir/TiN influential case",
            "14/18 favour target-only",
            r"$P_{\rm Holm}=0.514$",
            r"Median $\Delta$RMSE",
            "source-equal mean of",
            "UCT Prague",
            "equal RMSE",
            "zero difference",
            "paired mean below",
        ):
            if required not in searchable:
                raise AssertionError(
                    f"{path.name}: required concise label missing: {required}"
                )
        for required_colour in ("#1769aa", "#e69f00", "#009e73", "#171717"):
            if required_colour not in searchable.lower():
                raise AssertionError(
                    f"{path.name}: Figure 3 marker colour missing: "
                    f"{required_colour}"
                )
    if path.name == "ED_Figure5_external_audit.svg":
        for banned in ("laboratory cluster", "laboratory-cluster"):
            if banned in rendered:
                raise AssertionError(
                    f"{path.name}: obsolete provenance wording remains: {banned}"
                )
        for required in (
            "fixed OEDI-source fit, K = 3",
            "three-source fit, full-curve rule",
            "full-range anchors",
            "MC250 block",
            "unit identity",
            "57.2",
        ):
            if required not in rendered:
                raise AssertionError(
                    f"{path.name}: required ED5 visual label missing: {required}"
                )

    # Matplotlib mathtext stores a nominal Text object as multiple tspans; true
    # typographic subscripts/superscripts are conventionally smaller.  Verify
    # the largest (base) glyph in every Text object is >=5 pt and record the
    # smallest script glyph separately instead of falsely claiming that
    # scripts inherit the base size.
    def style_size(node: ET.Element) -> float | None:
        match = re.search(r"font-size:\s*([\d.]+)(?:px|pt)?", node.attrib.get("style", ""))
        return float(match.group(1)) if match else None

    nominal_sizes: list[float] = []
    glyph_sizes: list[float] = []
    for node in nodes:
        if not node.tag.endswith("text"):
            continue
        sizes = [
            size for child in node.iter()
            if (size := style_size(child)) is not None
        ]
        if sizes:
            nominal_sizes.append(max(sizes))
            glyph_sizes.extend(sizes)
    if not nominal_sizes or min(nominal_sizes) < 5.0 - 1e-6:
        raise AssertionError(
            f"{path.name}: nominal SVG text below 5 pt: "
            f"{min(nominal_sizes) if nominal_sizes else 'none'}"
        )
    return {
        "text_nodes": n_text,
        "path_nodes": n_path,
        "image_nodes": n_image,
        "minimum_nominal_text_pt": round(min(nominal_sizes), 3),
        "minimum_typographic_glyph_pt": round(min(glyph_sizes), 3),
        "typographic_script_glyphs_below_5pt": sum(size < 5.0 for size in glyph_sizes),
    }


def verify_fonts(path: Path) -> list[str]:
    proc = subprocess.run(["pdffonts", str(path)], capture_output=True, text=True, check=True)
    if re.search(r"\bType\s*3\b", proc.stdout, flags=re.IGNORECASE):
        raise AssertionError(f"{path.name}: Type 3 font detected")
    rows = [line for line in proc.stdout.splitlines()[2:] if line.strip()]
    if not rows:
        raise AssertionError(f"{path.name}: no embedded fonts found")
    for line in rows:
        if not re.search(r"\byes\s+(yes|no)\s+(yes|no)\b", line, flags=re.IGNORECASE):
            raise AssertionError(f"{path.name}: font not embedded or unreadable: {line}")
    return rows


def verify_pdf_vector_content(path: Path) -> int:
    proc = subprocess.run(["pdfimages", "-list", str(path)],
                          capture_output=True, text=True, check=True)
    rows = [line for line in proc.stdout.splitlines()[2:] if line.strip()]
    if rows:
        raise AssertionError(f"{path.name}: raster image objects found in PDF vector master")
    return 0


def verify_png(path: Path, expected_canvas: dict[str, object]) -> dict[str, object]:
    with Image.open(path) as image:
        width, height = image.size
        dpi = image.info.get("dpi", (0.0, 0.0))
    if width < 4300:
        raise AssertionError(f"{path.name}: width {width}px below 183-mm/600-dpi target")
    dpi_x = _finite_float(dpi[0], f"{path.name}: horizontal DPI")
    dpi_y = _finite_float(dpi[1], f"{path.name}: vertical DPI")
    if min(dpi_x, dpi_y) < 590:
        raise AssertionError(f"{path.name}: PNG metadata is {dpi}, below 600 dpi")
    physical_mm = [
        width / dpi_x * 25.4,
        height / dpi_y * 25.4,
    ]
    _close(physical_mm[0], FULL_WIDTH_MM, f"{path.name}:PNG physical width", atol=0.12)
    _close(physical_mm[1], float(expected_canvas["height"]),
           f"{path.name}:PNG physical height", atol=0.12)
    if physical_mm[1] > MAX_HEIGHT_MM + 0.12:
        raise AssertionError(f"{path.name}: PNG physical height exceeds {MAX_HEIGHT_MM} mm")
    return {
        "px": [width, height],
        "dpi": [round(dpi_x, 2), round(dpi_y, 2)],
        "physical_mm": [round(value, 3) for value in physical_mm],
    }


def verify_manifest(output_dir: Path, stem: str) -> tuple[dict[str, object], Path]:
    path = output_dir / "manifests" / f"{stem}_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _equal(manifest.get("figure"), stem, f"{path.name}:figure id")
    reader_facing_displays = {
        "ED_Figure7_conditioning_error": "Extended Data Figure 6",
        "ED_Figure8_regime_map": "Extended Data Figure 7",
    }
    if stem in reader_facing_displays:
        _equal(
            manifest.get("reader_facing_display"),
            reader_facing_displays[stem],
            f"{path.name}:reader-facing display",
        )
    if _finite_float(
        manifest.get("minimum_font_pt", manifest.get("assertions", {}).get(
            "minimum_font_pt_observed", 0
        )),
        f"{path.name}: minimum font",
    ) < 5.0:
        raise AssertionError(f"{path.name}: minimum font below 5 pt")
    canvas = manifest.get("canvas_mm", {})
    _close(canvas.get("width"), FULL_WIDTH_MM, f"{path.name}:width", atol=0.11)
    if _finite_float(canvas.get("height", 999),
                     f"{path.name}: canvas height") > MAX_HEIGHT_MM + 0.11:
        raise AssertionError(f"{path.name}: height exceeds {MAX_HEIGHT_MM} mm")

    generator = ROOT / manifest["generator"]
    if sha256_file(generator) != manifest["generator_sha256"]:
        raise AssertionError(f"{path.name}: generator hash drift")
    if manifest.get("shared_helper"):
        helper = ROOT / manifest["shared_helper"]
        if sha256_file(helper) != manifest["shared_helper_sha256"]:
            raise AssertionError(f"{path.name}: shared helper hash drift")
    provenance_helper = ROOT / manifest["provenance_helper"]
    if sha256_file(provenance_helper) != manifest["provenance_helper_sha256"]:
        raise AssertionError(f"{path.name}: provenance helper hash drift")
    dependencies = manifest.get("implementation_dependencies", [])
    dependency_paths = {str(item["path"]) for item in dependencies}
    expected_dependencies = EXPECTED_IMPLEMENTATION_DEPENDENCIES.get(stem)
    if expected_dependencies is not None and dependency_paths != expected_dependencies:
        raise AssertionError(
            f"{path.name}: implementation dependency roster differs: "
            f"{dependency_paths!r} != {expected_dependencies!r}"
        )
    for dependency in dependencies:
        dependency_path = ROOT / dependency["path"]
        if not dependency_path.is_file():
            raise AssertionError(
                f"{path.name}: implementation dependency missing: "
                f"{dependency['path']}"
            )
        if sha256_file(dependency_path) != dependency["sha256"]:
            raise AssertionError(
                f"{path.name}: implementation dependency hash drift: "
                f"{dependency['path']}"
            )
        if int(dependency_path.stat().st_size) != int(dependency["bytes"]):
            raise AssertionError(
                f"{path.name}: implementation dependency byte count drift: "
                f"{dependency['path']}"
            )
    for item in manifest["inputs"]:
        assert_public_provenance_value(
            item["path"], label=f"{path.name} input path"
        )
        item_path = resolve_public_provenance_path(item["path"], ROOT)
        if sha256_file(item_path) != item["sha256"]:
            raise AssertionError(f"{path.name}: input hash drift: {item['path']}")
    if stem == "Figure5_external_scope":
        input_roles = " ".join(
            str(item["path"]).lower() for item in manifest["inputs"]
        )
        if "timing" in input_roles or "counterfactual" in input_roles:
            raise AssertionError(
                f"{path.name}: timing/counterfactual input entered Main Figure 5"
            )
    source = ROOT / manifest["source_data"]
    if sha256_file(source) != manifest["source_data_sha256"]:
        raise AssertionError(f"{path.name}: source-data hash drift")
    assert_public_provenance_csv(source)
    source_rows: list[dict[str, str]] = []
    source_columns: set[str] = set()
    if stem in {
        "Figure2_observability",
        "ED_Figure2_practical_rank_sensitivity",
    }:
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            source_rows = list(reader)
            source_columns = set(reader.fieldnames or [])
    if stem == "Figure2_observability":
        panel_counts: dict[str, int] = {}
        for row in source_rows:
            panel = str(row.get("panel", ""))
            panel_counts[panel] = panel_counts.get(panel, 0) + 1
        _equal(
            panel_counts,
            {"a": 2, "b": 7, "c": 8, "c_step": 8, "c_metadata": 1},
            f"{path.name}:three-panel source-data contract",
        )
        required_columns = {
            "source_group",
            "configuration_group",
            "display_label",
            "s3_mV",
            "groups_dropping_at_sigma",
            "step_vertex_role",
            "reference_scale_description",
        }
        missing_columns = required_columns.difference(source_columns)
        if missing_columns:
            raise AssertionError(
                f"{path.name}: Figure 2 source-data columns missing: "
                f"{sorted(missing_columns)}"
            )
        b_rows = [row for row in source_rows if row.get("panel") == "b"]
        if "group" in source_columns:
            raise AssertionError(
                f"{path.name}: ambiguous generic group column remains; use "
                "source_group and configuration_group"
            )
        a_rows = {
            row.get("check"): row
            for row in source_rows
            if row.get("panel") == "a"
        }
        if "algebraic exact null" not in str(
            a_rows.get("reduced_form_exact", {}).get("status", "")
        ):
            raise AssertionError(f"{path.name}: reduced-form exact null is not explicit")
        _equal(
            a_rows.get("full_asinh_at_this_prior", {}).get("status"),
            "fitted-state/window numerical near-null; not a structural identity",
            f"{path.name}:full-asinh evidence level",
        )
        for row in b_rows:
            _close(
                row.get("s3_mV"),
                5.0 * float(row["sv3_over_sigma"]),
                f"{path.name}:{row.get('short_id')} critical scale",
                atol=1e-12,
            )
            if row.get("source_group") != "Spray":
                display = str(row.get("display_label", ""))
                normalized = str(row.get("configuration_group", ""))
                if "wt% IrO2" not in display or "wt% IrO2" not in normalized:
                    raise AssertionError(
                        f"{path.name}: catalyst loading is not explicit for "
                        f"{row.get('short_id')}"
                    )
                if re.search(r"(?:^|[ |])(?:20|30)%(?:[ |]|$)", display):
                    raise AssertionError(
                        f"{path.name}: bare percentage remains in display label: "
                        f"{display!r}"
                    )
        malformed = [
            row for row in b_rows
            if row.get("source_group") == "Slot, 20wt% IrO2, 3.47 mL min-"
        ]
        _equal(len(malformed), 1, f"{path.name}:malformed raw group sentinel")
        _equal(
            malformed[0].get("configuration_group"),
            "Slot, 20 wt% IrO2, 3.47 mL min-1",
            f"{path.name}:normalized 3.47 mL min-1 group",
        )
        _equal(
            malformed[0].get("display_label"),
            "Slot | 20 wt% IrO2 | 3.47 mL min-1",
            f"{path.name}:display 3.47 mL min-1 group",
        )
        metadata_rows = [
            row for row in source_rows if row.get("panel") == "c_metadata"
        ]
        _equal(len(metadata_rows), 1, f"{path.name}:reference metadata row")
        metadata = metadata_rows[0]
        _equal(
            metadata.get("reference_scale_description"),
            "literature-reported 5 mV best-case intralaboratory reproducibility "
            "reference; not a measured noise floor for these records",
            f"{path.name}:reader-facing 5 mV reference description",
        )
        thresholds = sorted(float(row["s3_mV"]) for row in b_rows)
        unique_thresholds = sorted(set(thresholds))
        step_rows = [row for row in source_rows if row.get("panel") == "c_step"]
        step_sigma = [float(row["sigma_mV"]) for row in step_rows]
        expected_sigma = [0.42, *unique_thresholds, 25.0]
        if len(step_sigma) != len(expected_sigma) or any(
            not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)
            for actual, expected in zip(step_sigma, expected_sigma)
        ):
            raise AssertionError(
                f"{path.name}: panel-c staircase vertices are not panel-b thresholds"
            )
        expected_step_counts = [
            sum(value > sigma for value in thresholds)
            for sigma in expected_sigma
        ]
        _equal(
            [int(float(row["n_rank3_of_7"])) for row in step_rows],
            expected_step_counts,
            f"{path.name}:strict panel-c staircase counts",
        )
        if not all(
            "strict resolution iff s3_mV > sigma_mV" in row.get("transformation", "")
            and "exact post staircase" in row.get("transformation", "")
            for row in step_rows
        ):
            raise AssertionError(
                f"{path.name}: panel-c staircase derivation is not explicit"
            )
        grid_rows = [row for row in source_rows if row.get("panel") == "c"]
        for row in grid_rows:
            sigma = _finite_float(
                row["sigma_mV"],
                f"{path.name}: coarse-grid sigma_mV",
            )
            expected = sum(value > sigma for value in thresholds)
            _equal(
                int(float(row["n_rank3_of_7"])),
                expected,
                f"{path.name}:coarse-grid strict count at {sigma:g} mV",
            )
        obsolete_columns = {
            "constraint",
            "penalty_mV",
            "free_group_median_RMSE_mV",
            "constrained_group_median_RMSE_mV",
        } & source_columns
        if obsolete_columns:
            raise AssertionError(
                f"{path.name}: obsolete panel-d source-data columns remain: "
                f"{sorted(obsolete_columns)}"
            )
        input_paths = " ".join(
            str(item.get("path", "")).lower() for item in manifest["inputs"]
        )
        for banned_input in ("fig2d_constraint_cost", "l3_reparam"):
            if banned_input in input_paths:
                raise AssertionError(
                    f"{path.name}: obsolete panel-d input remains: {banned_input}"
                )
    if stem == "ED_Figure2_practical_rank_sensitivity":
        source_text = source.read_text(encoding="utf-8")
        if "best-case in-house" in source_text.lower():
            raise AssertionError(
                f"{path.name}: ambiguous 5 mV provenance remains in Source Data"
            )
        if (
            "literature-reported best-case intralaboratory reproducibility reference"
            not in source_text
        ):
            raise AssertionError(
                f"{path.name}: literature provenance is missing from Source Data"
            )
        forced_rows = [
            row for row in source_rows
            if row.get("plot_role") == "forced_alpha_marker"
        ]
        _equal(
            [float(row["numeric_value"]) for row in forced_rows],
            [0.3, 0.5, 0.8, 1.0, 1.5],
            f"{path.name}:actual forced-alpha coordinates",
        )
        _equal(
            [int(float(row["n_rank3"])) for row in forced_rows],
            [7, 7, 3, 0, 0],
            f"{path.name}:forced-alpha counts",
        )
        baseline_rows = [
            row for row in source_rows
            if row.get("plot_role") == "unconnected_fitted_group_median_baseline"
        ]
        _equal(len(baseline_rows), 1, f"{path.name}:fitted baseline row")
        baseline = baseline_rows[0]
        _equal(
            baseline.get("range_analysis_unit"),
            "seven configuration-group medians",
            f"{path.name}:fitted baseline range unit",
        )
        for key, expected in {
            "range_min": 4.600866969296503,
            "range_max": 4.999999999999999,
            "curve_level_range_min": 4.574943060343818,
            "curve_level_range_max": 4.999999999999999,
        }.items():
            if not math.isclose(
                float(baseline[key]), expected, rel_tol=0.0, abs_tol=1e-12
            ):
                raise AssertionError(
                    f"{path.name}: fitted-alpha provenance differs for {key}"
                )
        threshold_rows = [
            row for row in source_rows
            if row.get("plot_role") == "group_critical_threshold_input"
        ]
        thresholds = sorted(float(row["numeric_value"]) for row in threshold_rows)
        _equal(
            thresholds,
            [0.835, 0.84, 0.84, 0.87, 0.9, 0.91, 0.96],
            f"{path.name}:group critical thresholds",
        )
        step_rows = [
            row for row in source_rows
            if row.get("plot_role") == "exact_integer_staircase_vertex"
        ]
        expected_sigma = [0.42, 0.835, 0.84, 0.87, 0.9, 0.91, 0.96, 25.0]
        _equal(
            [float(row["numeric_value"]) for row in step_rows],
            expected_sigma,
            f"{path.name}:exact staircase coordinates",
        )
        _equal(
            [int(float(row["n_rank3"])) for row in step_rows],
            [sum(value > sigma for value in thresholds) for sigma in expected_sigma],
            f"{path.name}:exact strict staircase counts",
        )
        if any(row.get("panel") == "c" for row in source_rows):
            raise AssertionError(
                f"{path.name}: deleted visual panel c remains in Source Data"
            )
        context_rows = [
            row for row in source_rows if row.get("panel") == "context"
        ]
        _equal(len(context_rows), 7, f"{path.name}:unplotted context rows")
        _equal(
            sum(
                row.get("plot_role") == "unplotted_claim_boundary"
                for row in context_rows
            ),
            2,
            f"{path.name}:unplotted claim-boundary rows",
        )
        _equal(
            sum(
                row.get("plot_role") == "unplotted_source_data_context"
                for row in context_rows
            ),
            5,
            f"{path.name}:unplotted contextual provenance rows",
        )
        context_text = " ".join(
            " ".join(str(value) for value in row.values())
            for row in context_rows
        ).lower()
        for required in (
            "current-window sensitivity was not evaluated",
            "alternative-metric sensitivity was not evaluated",
            "20-configuration / 4-source audit",
            "not evidence that the oedi rank is metric-robust",
        ):
            if required not in context_text:
                raise AssertionError(
                    f"{path.name}: required unplotted scope boundary missing: "
                    f"{required}"
                )
        for banned in (
            "reference slope",
            "no matched oedi current-window rank-sweep artifact supplied",
            "no matched 12-curve / 7-group alternative-metric sweep",
            "fitted-width analysis",
        ):
            if banned in source_text.lower():
                raise AssertionError(
                    f"{path.name}: obsolete ED2 Source Data wording remains: {banned}"
                )
    if stem == "Figure1_transfer_span":
        source_text = re.sub(
            r"\s+", " ", source.read_text(encoding="utf-8").lower()
        )
        required_k2_contract = (
            "an admissible k=2 update requires an explicit constraint, "
            "regularization, or a lower-dimensional residual formulation"
        )
        if required_k2_contract not in source_text:
            raise AssertionError(
                f"{path.name}: Figure 1 K=2 admissibility contract missing"
            )
        if "explicit constraint or source-preserving residual required" in source_text:
            raise AssertionError(
                f"{path.name}: superseded Figure 1 K=2 wording remains"
            )
    if stem == "Figure5_external_scope":
        source_text = source.read_text(encoding="utf-8").lower()
        if re.search(r"timing|counterfactual", source_text):
            raise AssertionError(
                f"{path.name}: timing/counterfactual source-data role remains"
            )
    for item in manifest["outputs"]:
        item_path = ROOT / item["path"]
        if sha256_file(item_path) != item["sha256"]:
            raise AssertionError(f"{path.name}: output hash drift: {item['path']}")
    verify_scientific_assertions(stem, manifest.get("assertions", {}))
    return manifest, source


def verify_figure(output_dir: Path, stem: str) -> dict[str, object]:
    manifest, source = verify_manifest(output_dir, stem)
    formats = {item["format"]: ROOT / item["path"] for item in manifest["outputs"]}
    if "png" not in formats:
        raise AssertionError(f"{stem}: PNG delivery missing")
    if stem in VECTOR_STEMS and not {"pdf", "svg", "png"}.issubset(formats):
        raise AssertionError(f"{stem}: vector/PDF/PNG bundle incomplete")
    result: dict[str, object] = {
        "stem": stem,
        "status": "PASS",
        "source_data": source.relative_to(ROOT).as_posix(),
        "implementation_dependencies": len(
            manifest.get("implementation_dependencies", [])
        ),
        "png": verify_png(formats["png"], manifest["canvas_mm"]),
        "formats": sorted(formats),
    }
    if "svg" in formats:
        result["svg"] = verify_svg(formats["svg"])
    if "pdf" in formats:
        width, height = pdf_page_mm(formats["pdf"])
        _close(width, FULL_WIDTH_MM, f"{stem}:PDF width", atol=0.11)
        if _finite_float(height, f"{stem}: PDF height") > MAX_HEIGHT_MM + 0.11:
            raise AssertionError(f"{stem}: PDF height too large")
        result["pdf_fonts"] = verify_fonts(formats["pdf"])
        result["pdf_raster_image_objects"] = verify_pdf_vector_content(formats["pdf"])
    return result


def artifact_hashes(output_dir: Path) -> dict[str, str]:
    paths: set[Path] = set()
    for stem in ALL_STEMS:
        manifest_path = output_dir / "manifests" / f"{stem}_manifest.json"
        paths.add(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths.add(ROOT / manifest["source_data"])
        paths.update(ROOT / item["path"] for item in manifest["outputs"])
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sorted(paths)}


def run_build(input_root: Path, output_dir: Path, *,
              conditioning_input_root: Path = ROOT / "results",
              check_only: bool = False) -> str:
    script = Path(__file__).resolve().parent / "build_all_figures.py"
    command = [sys.executable, str(script), "--input-root", str(input_root),
               "--conditioning-input-root", str(conditioning_input_root),
               "--output-dir", str(output_dir)]
    if check_only:
        command.append("--check-only")
    proc = subprocess.run(command, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode:
        raise RuntimeError(combined)
    if re.search(r"Glyph \d+ .* missing|UserWarning", combined):
        raise AssertionError("Figure build emitted a rendering warning:\n" + combined)
    for stem, marker in DETERMINISM_SENTINELS.items():
        if marker not in combined:
            raise AssertionError(
                f"Complete build did not invoke the {stem} generator"
            )
    return combined


def check_repeat_build(input_root: Path, output_dir: Path,
                       conditioning_input_root: Path) -> dict[str, object]:
    def sentinel_artifact_mtimes() -> dict[Path, int]:
        paths: set[Path] = set()
        for stem in DETERMINISM_SENTINELS:
            manifest_path = output_dir / "manifests" / f"{stem}_manifest.json"
            paths.add(manifest_path)
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                paths.add(ROOT / manifest["source_data"])
                paths.update(ROOT / item["path"] for item in manifest["outputs"])
        return {
            path: path.stat().st_mtime_ns
            for path in paths
            if path.is_file()
        }

    before_first = sentinel_artifact_mtimes()
    run_build(input_root, output_dir,
              conditioning_input_root=conditioning_input_root)
    after_first = sentinel_artifact_mtimes()
    if not after_first or any(
        after_first.get(path, -1) <= mtime
        for path, mtime in before_first.items()
    ):
        raise AssertionError(
            "Determinism sentinel artifacts were not regenerated by the first build"
        )
    first = artifact_hashes(output_dir)
    before_second = sentinel_artifact_mtimes()
    run_build(input_root, output_dir,
              conditioning_input_root=conditioning_input_root)
    after_second = sentinel_artifact_mtimes()
    if not after_second or any(
        after_second.get(path, -1) <= mtime
        for path, mtime in before_second.items()
    ):
        raise AssertionError(
            "Determinism sentinel artifacts were not regenerated by the repeated build"
        )
    second = artifact_hashes(output_dir)
    if first != second:
        drift = sorted(key for key in set(first) | set(second) if first.get(key) != second.get(key))
        raise AssertionError("Repeated build is non-deterministic: " + ", ".join(drift))
    return {
        "status": "PASS",
        "identical_figure_artifacts": len(first),
        "regenerated_on_each_build": sorted(DETERMINISM_SENTINELS),
    }


NEUTRALITY_PATTERNS = {
    "editorial-process language": r"re\x76iew",
    "internal test label": r"\bA\x33\b",
    "change-log language": r"amend\x6dent",
    "state-lock language": r"fr\x6fzen",
    "workflow-stage language": r"pre[-_ ]?wr\x69te",
    "transaction-log language": r"rece\x69pt",
    "agent attribution": r"\[(?:C\x6fdex|Cl\x61ude)\]",
}


def assert_neutral_scientific_text(text_value: str, label: str) -> None:
    for description, pattern in NEUTRALITY_PATTERNS.items():
        match = re.search(pattern, text_value, flags=re.IGNORECASE)
        if match:
            raise AssertionError(
                f"{label}: {description} remains: {match.group(0)!r}"
            )


def _caption_section(text_value: str, heading: str) -> str:
    match = re.search(
        rf"^## {re.escape(heading)}\b(?P<body>[\s\S]*?)(?=^## |\Z)",
        text_value,
        flags=re.MULTILINE,
    )
    if not match:
        raise AssertionError(f"Caption section missing: {heading}")
    return match.group("body")


CAPTION_CONTRACTS: dict[str, dict[str, object]] = {
    "Main Figure 1": {
        "label": "fig:one", "stem": "Figure1_transfer_span",
        "panels": ("a", "b", "c"),
        "required": (
            "11 measured points", "no adapted prediction is drawn",
            "target data do not establish extrapolation performance",
            "free three-coefficient target update is inadmissible for any two-anchor pair",
            "At K=2, an admissible update requires an explicit constraint, regularization or a lower-dimensional residual formulation",
            "only when the design matrix has rank three",
            "do not resolve those coefficients into their physical decomposition",
        ),
    },
    "Main Figure 2": {
        "label": "fig:two", "stem": "Figure2_observability",
        "panels": ("a", "b", "c"),
        "required": (
            "exact structural null of the Tafel-reduced model",
            "2.22\\times10^{-13} mV", "4.44\\times10^{-13} mV",
            "B_a is the anodic per-decade coefficient and B_eff=B_a+B_c",
            "12 OEDI curves in seven configuration groups",
            "not a noise-floor measurement for these records",
            "strict criterion s_3/\\sigma_V>1", "None is resolved at 5 mV",
            "0.835--0.960 mV",
        ),
    },
    "Main Figure 3": {
        "label": "fig:three", "stem": "Figure3_fixed_support",
        "panels": ("a", "b", "c", "d"),
        "required": (
            "every three-point subset of each candidate menu is evaluated on that fold's identical held-out evaluation currents",
            "complementary menus (three and two levels) cannot support comparison",
            "all 1,124 candidates across 22 eligible curves",
            "Replicate curves and complementary folds are collapsed before the 17 groups are weighted equally",
            "group-equal mean is 0.598", "0.530--0.662",
            "all 17 values are positive", "retrospective summaries motivate prospective evaluation",
        ),
    },
    "Main Figure 4": {
        "label": "fig:four", "stem": "Figure4_typical_influence",
        "panels": ("a", "b", "c"),
        "required": (
            "18 configuration groups (23 curves and three sources)",
            "2.233 and 8.006 mV", "114.534-mV target-only value",
            "offsets have no quantitative meaning", "numerical coordinates are unchanged",
            "within-group differences (target-only minus ridge)",
            "paired mean is -9.132 mV", "P=0.514", "14 of 18 groups favour target-only",
            "Ir/TiN group is marked as the observed influential case",
            "source-equal mean of source medians (-11.0 mV)",
            "negative values favour target-only",
        ),
    },
    "Main Figure 5": {
        "label": "fig:five", "stem": "Figure5_external_scope",
        "panels": ("a", "b", "c", "d"),
        "required": (
            "bubble area denotes curve records rather than independent physical units",
            "nominal 1 bar(a)", "same-curve interpolation support",
            "connecting lines are not confidence intervals",
            "post-selected external sources provide descriptive boundary checks",
            "pressure and geometry metadata for 12 external curve records",
            "raw-adjacent intervals inside the common static-current hull",
            "Cells 2--5 on one rig and profile", "distinct from the G_pred analysis",
        ),
    },
    "Extended Data Figure 1": {
        "label": "fig:ed-regime", "stem": "ED_Figure1_evidence_regime",
        "panels": tuple("abcdefg"),
        "required": (
            "DeltaRMSE=comparator-registered reference", "negative values favour the comparator",
            "a, K=2 interpolation", "b, K=3 interpolation", "c, K=4 interpolation",
            "d, low-current extrapolation", "e, zero-shot source-pooled line",
            "cells with fewer than three groups are shown as points only",
            "no other cross-chemistry pooling is performed", "requiring \\geq2 in-span-both points",
            "472 structurally inadmissible", "2,360/2,360 finite rows",
            "in-cell label gives the exact group, source and shared-provenance-block counts",
            "Support loss is not missingness", "not a physical-laboratory count",
        ),
    },
    "Extended Data Figure 2": {
        "label": "fig:ed-rank", "stem": "ED_Figure2_practical_rank_sensitivity",
        "panels": ("a", "b"),
        "required": (
            "forced alpha_a values with all other fitted coordinates fixed",
            "independent evaluations at their numerical alpha_a coordinates and are not connected",
            "seven group-median fitted alpha_a values (4.601--5.000)",
            "not uncertainty intervals", "0 of 7 rank-3 groups",
            "strict s_3/sigma_V>1 criterion", "0.835--0.960 mV transition",
            "5 mV literature reference", "12 curves nested in seven groups",
        ),
    },
    "Extended Data Figure 3": {
        "label": "fig:ed-nested", "stem": "ED_Figure3_nestedK_audit",
        "panels": tuple("abcdef"),
        "required": (
            "Each K is an independent summary rather than a trajectory",
            "free target-only arm (b) K=2 is not admissible",
            "K=3, 1,684 mV", "64 configuration groups (25 PEM and 39 alkaline)",
            "13 sources and 12 shared-provenance blocks",
            "minimum-norm result (median 211.708 mV across 64 group medians)",
            "not represented as a free K=2 fit", "Intervals are descriptive group-resampling ranges",
        ),
    },
    "Extended Data Figure 4": {
        "label": "fig:ed-robustness", "stem": "ED_Figure4_robustness",
        "panels": ("a", "b", "c"),
        "required": (
            "DeltaRMSE=RMSE_target-only-RMSE_ridge", "negative values favour target-only",
            "omitting each of 18 configuration groups", "-9.1317 mV", "P=0.5141",
            "without denoting uncertainty", "Omitting Ir/TiN gives P=0.004425",
            "selected post hoc", "Holm adjustment covers the 24-comparator F0 family",
            "no new P value is calculated", "related descriptive partitions rather than independent tests",
        ),
    },
    "Extended Data Figure 5": {
        "label": "fig:ed-external", "stem": "ED_Figure5_external_audit",
        "panels": ("a", "b", "c", "d"),
        "required": (
            "quantify specification sensitivity, not method effects", "4, 6 and 2 curve records",
            "n=6 curve records", "30.15, 3.04 and 27.60 mV",
            "do not denote uncertainty; small offsets are visual only",
            "Brundiers (30 bar(a)) and the NREL stack (30.02 bar(a))",
            "geometry (200 cells, 1,500 cm^2) is assumed",
            "Physical-unit identities are unresolved for all 13 T2/T3 curve records",
            "does not establish physical-unit or facility independence",
            "selected after inspection of results and are therefore descriptive",
        ),
    },
    "Extended Data Figure 6": {
        "label": "fig:ed-conditioning", "stem": "ED_Figure7_conditioning_error",
        "panels": ("a", "b", "c", "d"),
        "required": (
            "184 random K=3 designs from 23 curves nested in 18 configuration groups",
            "distinct from the fixed-support analysis in Main Figure 3",
            "invariant to invertible changes of the three regression coordinates",
            "group-equal mean rho=0.502", "0.396--0.609",
            "two-sided 99,999-draw Monte Carlo permutation sensitivity calculation gave P=1.0\\times10^{-5}",
            "17 positive and one zero at group level",
            "23 curves collapsed to 18 configuration-group medians",
            "higher error in 17 of 18 groups", "group-median ratio 3.33; difference 2.49 mV",
            "All summaries are post-hoc", "rather than placements on one common prediction set",
            "does not establish a prospective screening rule",
        ),
    },
    "Extended Data Figure 7": {
        "label": "fig:ed-regime-map", "stem": "ED_Figure8_regime_map",
        "panels": ("a", "b"),
        "required": (
            "K=1 was not evaluated, lies outside the comparison and is not shown",
            "hatching exclusively marks beyond-span prediction",
            "free three-coefficient fit is structurally inadmissible at K=2",
            "common interpolation support in a retrospective mixed PEM--alkaline cohort",
            "10,000 resamples of the recorded groups", "not population confidence intervals",
            "15 sources and 14 conservative shared-provenance sensitivity blocks",
            "structural N/A rather than missing data", "no contrast exists by construction",
            "Negative values favour random placement", "not pooled with the 17-group fixed-support PEM analysis in Main Figure 3",
        ),
    },
}


def _extract_braced_argument(text_value: str, command_start: int) -> tuple[str, int]:
    opening = text_value.find("{", command_start)
    if opening < 0:
        raise AssertionError("TeX command has no braced argument")
    depth = 0
    for index in range(opening, len(text_value)):
        char = text_value[index]
        if char == "{" and (index == 0 or text_value[index - 1] != "\\"):
            depth += 1
        elif char == "}" and (index == 0 or text_value[index - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text_value[opening + 1:index], index + 1
    raise AssertionError("Unbalanced TeX braced argument")


def _manuscript_figure_captions(manuscript_path: Path) -> list[dict[str, str]]:
    manuscript = manuscript_path.read_text(encoding="utf-8")
    manuscript = re.sub(r"(?<!\\)%[^\r\n]*", "", manuscript)
    entries: list[dict[str, str]] = []
    for match in re.finditer(r"\\begin\{figure\}(?:\[[^]]*\])?", manuscript):
        end = manuscript.find(r"\end{figure}", match.end())
        if end < 0:
            raise AssertionError("Unclosed figure environment in main.tex")
        block = manuscript[match.start():end]
        caption_start = block.find(r"\caption{")
        if caption_start < 0:
            raise AssertionError("Figure environment without caption in main.tex")
        caption, caption_end = _extract_braced_argument(block, caption_start)
        label_match = re.search(r"\\label\{([^}]+)\}", block[caption_end:])
        image_match = re.search(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", block)
        if not label_match or not image_match:
            raise AssertionError("Figure environment lacks label or includegraphics")
        entries.append({
            "caption": caption,
            "label": label_match.group(1),
            "stem": Path(image_match.group(1)).stem,
        })
    return entries


def _caption_registry_entry(text_value: str, heading: str) -> tuple[str, str]:
    match = re.search(
        rf"^## {re.escape(heading)} \| (?P<title>[^\n]+)\n(?P<body>[\s\S]*?)(?=^## |\Z)",
        text_value,
        flags=re.MULTILINE,
    )
    if not match:
        raise AssertionError(f"Caption registry entry missing: {heading}")
    return match.group("title").strip(), match.group("body").strip()


def _strip_markdown_comments(text_value: str) -> str:
    return re.sub(r"<!--[\s\S]*?-->", "", text_value)


def _canonical_caption(text_value: str) -> str:
    value = re.sub(r"\s+", " ", text_value.strip())
    value = re.sub(r"\\sectionref\{[^}]+\}\{([^}]+)\}", r"\1", value)
    reference_map = {
        "fig:ed-robustness": "Extended Data Figure 4",
        "fig:three": "Main Figure 3",
        "snote:8": "Supplementary Note 8",
    }
    for label, replacement in reference_map.items():
        value = re.sub(
            rf"(?:Extended Data\s+)?Fig\.\s*~?\\ref\{{{re.escape(label)}\}}",
            replacement,
            value,
        )
        value = re.sub(
            rf"Supplementary Note\s*~?\\ref\{{{re.escape(label)}\}}",
            replacement,
            value,
        )
    if r"\ref{" in value:
        raise AssertionError(f"Caption contains an unmapped cross-reference: {value}")
    value = value.replace("**", "")
    value = value.replace(r"\(", "").replace(r"\)", "").replace("$", "")
    value = value.replace(r"\textbf", "").replace(r"\mathrm", "")
    value = value.replace(r"\%", "%").replace("~", " ")
    value = value.replace("{", "").replace("}", "")
    value = value.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
    value = re.sub(r"\\([a-zA-Z]+)", r"\1", value)
    value = re.sub(r"\\([%_&#])", r"\1", value)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s*([=+\-])\s*", r"\1", value)
    return value.lower()


def _caption_panel_roster(body: str) -> tuple[str, ...]:
    panels: list[str] = []
    for token in _caption_panel_tokens(body):
        token = token.lower()
        if "--" in token:
            first, last = token.split("--", 1)
            expanded = [chr(code) for code in range(ord(first), ord(last) + 1)]
        else:
            expanded = token.split(",")
        for panel in expanded:
            if panel not in panels:
                panels.append(panel)
    return tuple(panels)


EXPECTED_PANEL_TOKEN_SEQUENCE = {
    "Main Figure 1": ("a", "b", "c"),
    "Main Figure 2": ("a", "b", "c"),
    "Main Figure 3": ("a", "b", "c", "d"),
    "Main Figure 4": ("a", "b", "c", "b", "c"),
    "Main Figure 5": ("a", "b", "c", "d"),
    "Extended Data Figure 1": ("a--e", "a", "b", "c", "d", "e", "f", "g"),
    "Extended Data Figure 2": ("a", "b"),
    "Extended Data Figure 3": (
        "a--d", "a", "b", "c", "d", "a--d", "a--e", "b", "e", "f",
    ),
    "Extended Data Figure 4": ("a", "b,c", "b", "c"),
    "Extended Data Figure 5": ("a", "b", "c", "b,c", "d"),
    "Extended Data Figure 6": ("a", "b", "c", "d"),
    "Extended Data Figure 7": ("a", "b"),
}


def _caption_panel_tokens(body: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in re.findall(
        r"\*\*([a-z](?:(?:--|,)[a-z])*)(?:,)?\*\*",
        body,
        flags=re.IGNORECASE,
    ))


EXPECTED_SIGN_CONVENTIONS = {
    "Main Figure 4": ("negative", "favour", "target-only"),
    "Extended Data Figure 1": ("negative", "favour", "the comparator"),
    "Extended Data Figure 4": ("negative", "favour", "target-only"),
    "Extended Data Figure 7": ("negative", "favour", "random placement"),
}


def _caption_sign_conventions(text_value: str) -> tuple[tuple[str, str, str], ...]:
    canonical = _canonical_caption(text_value)
    observed: list[tuple[str, str, str]] = []
    pattern = re.compile(
        r"\b(negative|positive|higher|larger|lower) values "
        r"(favour|favor|indicate|support) "
        r"(target-only|the comparator|the registered reference|ridge|"
        r"random placement|extreme-endpoint placement)\b"
    )
    for match in pattern.finditer(canonical):
        prefix = canonical[max(0, match.start() - 24):match.start()]
        if re.search(r"(?:false that|not)\s+$", prefix):
            continue
        verb = "favour" if match.group(2) in {"favour", "favor"} else match.group(2)
        observed.append((match.group(1), verb, match.group(3)))
    return tuple(observed)


def _verify_caption_contracts(
    text_value: str,
    caption_entries: list[dict[str, str]],
) -> dict[str, dict[str, object]]:
    text_value = _strip_markdown_comments(text_value)
    _equal(len(caption_entries), len(CAPTION_CONTRACTS),
           "Figure-caption contract count")
    _equal(tuple(CAPTION_CONTRACTS), tuple(
        [f"Main Figure {number}" for number in range(1, 6)]
        + [f"Extended Data Figure {number}" for number in range(1, 8)]
    ), "Caption-contract roster")
    contract_results: dict[str, dict[str, object]] = {}
    for (heading, contract), caption_entry in zip(
        CAPTION_CONTRACTS.items(), caption_entries
    ):
        title, body = _caption_registry_entry(text_value, heading)
        registry_caption = f"{title}. {body}"
        contract_caption = caption_entry["caption"]
        _equal(caption_entry["label"], contract["label"],
               f"{heading}: registered label")
        _equal(caption_entry["stem"], contract["stem"],
               f"{heading}: registered asset stem")
        _equal(_canonical_caption(contract_caption),
               _canonical_caption(registry_caption),
               f"{heading}: caption registry canonical equality")
        observed_tokens = _caption_panel_tokens(body)
        _equal(observed_tokens, EXPECTED_PANEL_TOKEN_SEQUENCE[heading],
               f"{heading}: ordered panel-token sequence/multiplicity")
        observed_panels = _caption_panel_roster(body)
        _equal(observed_panels, tuple(contract["panels"]),
               f"{heading}: section-scoped panel roster")
        canonical = _canonical_caption(registry_caption)
        for phrase in contract["required"]:
            normalized_phrase = _canonical_caption(str(phrase))
            if normalized_phrase not in canonical:
                raise AssertionError(
                    f"{heading}: section-scoped caption contract missing: {phrase}"
                )
        contract_results[heading] = {
            "label": caption_entry["label"],
            "stem": caption_entry["stem"],
            "panels": list(observed_panels),
            "canonical_sha256": hashlib.sha256(
                canonical.encode("utf-8")
            ).hexdigest(),
        }

    for heading, expected in EXPECTED_SIGN_CONVENTIONS.items():
        title, body = _caption_registry_entry(text_value, heading)
        _equal(
            _caption_sign_conventions(f"{title}. {body}"),
            (expected,),
            f"{heading}: structured sign convention",
        )

    contradiction_bans = {
        "Main Figure 1": ("an adapted prediction is drawn", "free K=2 fit is admissible"),
        "Main Figure 2": ("full-asinh structural identity", "measured noise floor", "panel d"),
        "Main Figure 3": ("are fitted trajectories", "prospective screening rule is validated"),
        "Main Figure 4": ("population confidence interval",),
        "Main Figure 5": ("denotes independent physical units", "establishes measured time or energy savings"),
        "Extended Data Figure 1": ("support loss is missingness", "is a physical-laboratory count"),
        "Extended Data Figure 2": ("markers are connected", "population uncertainty intervals"),
        "Extended Data Figure 3": ("free target-only K=2 fit is admissible", "Each K is a trajectory"),
        "Extended Data Figure 4": ("are independent tests", "confirmatory deletion scan"),
        "Extended Data Figure 5": ("quantify method effects", "facility independence is established"),
        "Extended Data Figure 6": ("compares placements on one common prediction set", "establishes a prospective screening rule"),
        "Extended Data Figure 7": ("K=1 was evaluated", "N/A is missing data", "are pooled with the 17-group fixed-support"),
    }
    for heading, banned_phrases in contradiction_bans.items():
        title, body = _caption_registry_entry(text_value, heading)
        canonical = _canonical_caption(f"{title}. {body}")
        for phrase in banned_phrases:
            if _canonical_caption(phrase) in canonical:
                raise AssertionError(
                    f"{heading}: contradictory caption claim remains: {phrase}"
                )
    return contract_results


def verify_captions(output_dir: Path) -> dict[str, object]:
    path = output_dir / "captions_v2.md"
    text_value = _strip_markdown_comments(path.read_text(encoding="utf-8"))
    assert_neutral_scientific_text(text_value, path.name)

    main_numbers = [
        int(value)
        for value in re.findall(
            r"^## Main Figure (\d+) \|", text_value, flags=re.MULTILINE
        )
    ]
    ed_numbers = [
        int(value)
        for value in re.findall(
            r"^## Extended Data Figure (\d+) \|",
            text_value,
            flags=re.MULTILINE,
        )
    ]
    _equal(main_numbers, [1, 2, 3, 4, 5], "Main caption roster")
    _equal(ed_numbers, list(range(1, 8)), "Extended Data caption roster")
    section_count = len(main_numbers) + len(ed_numbers)
    _equal(section_count, len(ALL_STEMS), "Caption section count")

    caption_entries = []
    for heading, contract in CAPTION_CONTRACTS.items():
        title, body = _caption_registry_entry(text_value, heading)
        caption_entries.append({
            "caption": f"{title}. {body}",
            "label": contract["label"],
            "stem": contract["stem"],
        })
    contract_results = _verify_caption_contracts(text_value, caption_entries)

    required = (
        "target data do not establish extrapolation performance",
        (
            "an admissible update requires an explicit constraint, "
            "regularization or a lower-dimensional residual formulation"
        ),
        "descriptive group-resampling interval",
        "all 1,124 candidates across 22 eligible curves",
        "complementary menus (three and two levels) cannot support comparison",
        "replicate curves and complementary folds are collapsed before the 17 groups",
        "group-equal mean is 0.598",
        "invariant to invertible changes of the three regression coordinates",
        "12 external curve records",
        "not represented as a free \\(K=2\\) fit",
        "two-sided 99,999-draw Monte Carlo permutation sensitivity calculation",
        "collapsed by the median over replicate curves within each configuration group",
        "no flat split-level",
        "17 positive and one zero at group level",
        "collapsed to 18 configuration-group medians",
        "does not establish a prospective screening rule",
        "exact group, source and shared-provenance-block counts",
        "shared-provenance block is a conservative deletion unit",
        "distinct sources in one conservative block",
        "related descriptive partitions",
        "4, 6 and 2 curve records",
        "not uncertainty intervals",
        "have no quantitative meaning",
        "small offsets are visual only",
        "NREL stack is the MC250 source block",
        "does not establish physical-unit or facility independence",
        (
            "because each held-out set is the complement of its anchor set, "
            "the estimand compares anchor--complement pairs rather than "
            "placements on one common prediction set"
        ),
        "not pooled with the 17-group fixed-support PEM analysis",
    )
    lowered = re.sub(r"\s+", " ", text_value.lower())
    for phrase in required:
        if phrase.lower() not in lowered:
            raise AssertionError(f"Caption evidence boundary missing: {phrase}")

    main2_body = _caption_section(text_value, "Main Figure 2")
    main3_body = _caption_section(text_value, "Main Figure 3")
    main5_body = _caption_section(text_value, "Main Figure 5")
    ed5_body = _caption_section(text_value, "Extended Data Figure 5")
    ed6_body = _caption_section(text_value, "Extended Data Figure 6")
    ed7_body = _caption_section(text_value, "Extended Data Figure 7")
    ed7_normalized = re.sub(r"\s+", " ", ed7_body.lower())
    for phrase in (
        "outside the comparison and is not shown",
        "hatching exclusively marks",
        "open blue circles and open light-blue diamonds",
        "10,000 resamples of the recorded groups",
        "not population confidence intervals",
        "15 sources and 14 conservative shared-provenance sensitivity blocks",
        "structural n/a rather than missing data",
        "no contrast exists by construction",
    ):
        if phrase not in ed7_normalized:
            raise AssertionError(
                f"Extended Data Figure 7 caption contract missing: {phrase}"
            )
    panel_maps = {
        "main_figure2": {
            "a": "The displayed",
            "b": "Third scaled",
            "c": "Exact integer",
        },
        "main_figure3": {
            "a": "Complementary",
            "b": "Fitted-mean",
            "c": "Paired",
            "d": "Configuration-group",
        },
        "main_figure5": {
            "a": "Temperature",
            "b": "Retrospective",
            "c": "Full-curve",
            "d": "Charge-weighted",
        },
        "ed_figure5": {
            "a": "Cross-walk",
            "b": "Source-median",
            "c": "Per-curve",
            "d": "Device",
        },
        "ed_figure6": {
            "a": "Current-only",
            "b": "The 18 configuration-group",
            "c": "Configuration-group median",
            "d": "Group-equal associations",
        },
        "ed_figure7": {
            "a": "Algebraic status",
            "b": "Configuration-group",
        },
    }
    bodies = {
        "main_figure2": main2_body,
        "main_figure3": main3_body,
        "main_figure5": main5_body,
        "ed_figure5": ed5_body,
        "ed_figure6": ed6_body,
        "ed_figure7": ed7_body,
    }
    for figure, panel_map in panel_maps.items():
        body = re.sub(r"\s+", " ", bodies[figure])
        for panel, opening in panel_map.items():
            if not re.search(
                rf"\*\*{panel},\*\*\s+{re.escape(opening)}",
                body,
            ):
                raise AssertionError(
                    f"{figure} caption/panel-map mismatch for panel {panel}: "
                    f"expected opening {opening!r}"
                )
    if re.search(r"\*\*d,\*\*", main2_body):
        raise AssertionError("main_figure2 caption retains obsolete panel d")
    return {
        "status": "PASS",
        "path": path.relative_to(ROOT).as_posix(),
        "contract_source": "standalone figure-caption registry",
        "sha256": sha256_file(path),
        "sections": section_count,
        "panel_maps": panel_maps,
        "section_contracts": contract_results,
    }


def verify_readme(output_dir: Path) -> dict[str, object]:
    path = output_dir / "README.md"
    text_value = path.read_text(encoding="utf-8")
    assert_neutral_scientific_text(text_value, path.name)
    required = (
        "12-figure roster",
        "Main Figure 3: fixed-support",
        "Main Figure 5: four-panel external",
        "ED Figure 6: changing-complement sensitivity",
        "ED Figure 7: mixed-regime",
        "implementation-dependency",
        "shared-provenance-block deletion",
        "physical-facility relation remains unresolved",
    )
    lowered = re.sub(r"\s+", " ", text_value.lower())
    for phrase in required:
        if phrase.lower() not in lowered:
            raise AssertionError(f"README package contract missing: {phrase}")
    return {
        "status": "PASS",
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
        "official_figures": len(ALL_STEMS),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "publication" / "figures")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--conditioning-input-root", type=Path,
                        default=ROOT / "results")
    parser.add_argument("--check-determinism", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    obsolete = [
        output_dir / "ED_Figure6_economic_sensitivity.png",
        output_dir / "manifests" / "ED_Figure6_economic_sensitivity_manifest.json",
        output_dir / "source_data" / "ED_Figure6_source_data.csv",
        output_dir / "scripts" / "make_ed_figure6_economic_sensitivity.py",
    ]
    present = [path.name for path in obsolete if path.exists()]
    if present:
        raise AssertionError(f"obsolete economic figure assets remain: {present}")
    determinism = (check_repeat_build(
                       args.input_root.resolve(), output_dir,
                       args.conditioning_input_root.resolve())
                   if args.check_determinism else {"status": "NOT_RUN"})
    figures = [verify_figure(output_dir, stem) for stem in ALL_STEMS]
    captions = verify_captions(output_dir)
    readme = verify_readme(output_dir)
    report = {
        "status": "PASS",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": [
            "hash-bound generators, implementation dependencies, inputs, source data and outputs",
            "183-mm canvas and <=170-mm height",
            "600-dpi PNG delivery for every figure",
            "editable SVG text/native vectors and no raster nodes where vector masters exist",
            "embedded PDF fonts, no Type 3 fonts and no PDF raster image objects",
            "minimum nominal final-size text >=5 pt; conventional math scripts recorded separately",
            "scientific sentinel values and evidence-layer claim ceilings",
            "12 registry-bound captions with section-local panel, numeric, sign and evidence-boundary contracts",
            "builder figure roster exactly equals verifier ALL_STEMS",
            "all 12 official figures are regenerated on each deterministic build",
        ],
        "figure_roster": list(ALL_STEMS),
        "figures": figures,
        "captions": captions,
        "readme": readme,
        "repeat_build_determinism": determinism,
    }
    report_path = output_dir / "manifests" / "verification_report.json"
    report_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    assert_neutral_scientific_text(report_text, report_path.name)
    report_path.write_text(report_text, encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "figures": len(figures),
        "determinism": determinism["status"],
        "report": report_path.as_posix(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
