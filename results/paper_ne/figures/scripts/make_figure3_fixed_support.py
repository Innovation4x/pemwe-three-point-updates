#!/usr/bin/env python3
"""Build Main Figure 3: finite-support prediction variance and reconstruction error.

The display separates candidate classification from voltage-based scoring.
Complementary current folds define candidate menus and fixed audit sets;
all eligible K=3 candidate designs are then related to their audit error.
Configuration-group summaries retain the registered group-equal estimand.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from figure_common import (
    C,
    DEFAULT_OUTPUT_DIR,
    ROOT,
    clean_axis,
    make_figure,
    observed_min_font,
    panel_label,
    require_columns,
    require_finite,
    save_bundle,
    sha256_file,
    write_source_data,
)


STEM = "Figure3_fixed_support"
SOURCE_DATA_NAME = f"{STEM}_source_data.csv"
SOURCE_ORDER = (
    "UCT_Prague_2024",
    "OEDI_8567",
    "CharlesU_2024",
)
SOURCE_STYLE = {
    "UCT_Prague_2024": {
        "label": "UCT Prague",
        "marker": "o",
        "color": C["blue"],
    },
    "OEDI_8567": {
        "label": "OEDI",
        "marker": "s",
        "color": C["orange"],
    },
    "CharlesU_2024": {
        "label": "CharlesU",
        "marker": "^",
        "color": C["teal"],
    },
}
FOLD_ORDER = (
    "even_menu_odd_audit",
    "odd_menu_even_audit",
)
GROUP_ERROR_COLUMNS = (
    "low_G_quartile_median_rmse_mV",
    "all_candidate_median_rmse_mV",
    "high_G_quartile_median_rmse_mV",
)
PANEL_A_FRAME_BOUNDS = (-0.055, 0.010, 1.090, 0.995)
PANEL_A_FRAME_LINEWIDTH_PT = 0.50
PANEL_A_FRAME_COLOR = "#CACACA"
PANEL_A_FRAME_ROUNDING = 0.014
PANEL_A_LABEL_ANCHOR = (-0.055, 1.025)
RIGHT_COLUMN_PANEL_LABEL_X = -0.080
PANEL_A_LEGEND_ANCHOR = (0.02, 0.565)
PANEL_A_ORDER_LABEL = "increasing current rank"
PANEL_A_FIXED_CURRENT_COLOR = C["purple"]
PANEL_A_CURRENT_X_BOUNDS = (0.13, 0.59)
PANEL_A_FOLD_Y_AXES = (0.790, 0.630)
PANEL_A_CLASSIFICATION_BOX_BOUNDS = (0.69, 0.57, 0.30, 0.31)
PANEL_A_CLASSIFICATION_TEXT_X = 0.84
PANEL_A_CLASSIFICATION_TEXT_YS = (0.834, 0.724, 0.634)
PANEL_A_FOLD_ARROW_TAIL_X = 0.610
PANEL_A_FOLD_ARROW_HEAD_X = 0.674
PANEL_A_FOLD_ARROW_LINEWIDTH_PT = 0.70
PANEL_A_FOLD_ARROW_MUTATION_SCALE = 7.0
PANEL_A_FOLD_ARROW_GIDS = (
    "panel-a-fold-1-to-classifier",
    "panel-a-fold-2-to-classifier",
)
PANEL_A_FLOW_BOX_LEFTS = (0.02, 0.365, 0.71)
PANEL_A_FLOW_BOX_WIDTH = 0.27
PANEL_A_FLOW_BOX_HEIGHT = 0.15
PANEL_A_FLOW_BOX_PATCH_PAD = 0.008
PANEL_A_FLOW_CONNECTOR_CLEARANCE = 0.008
PANEL_A_FLOW_CONNECTOR_LINEWIDTH_PT = 0.65
PANEL_A_FLOW_CONNECTOR_MUTATION_SCALE = 7.0
PANEL_GRID_WSPACE = 0.18
PANEL_GRID_HSPACE = 0.26
PANEL_D_POINT_AREA_PT2 = 11.0
PANEL_D_POINT_EDGEWIDTH_PT = 0.35
PANEL_D_JITTER_HALF_WIDTH = 0.22
PANEL_D_MEDIAN_HALF_WIDTH = 0.17
PANEL_D_MEDIAN_LINEWIDTH_PT = 0.625
PANEL_D_LEGEND_ANCHOR = (0.97, 0.025)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _load_inputs(
    design_path: Path,
    candidate_path: Path,
    curve_path: Path,
    group_path: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in (candidate_path, curve_path, group_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    design = _read_json(design_path)
    candidate = pd.read_csv(candidate_path)
    curve = pd.read_csv(curve_path)
    group = pd.read_csv(group_path)

    require_columns(
        candidate,
        (
            "analysis",
            "fold",
            "source",
            "group",
            "config",
            "n_curve_points",
            "n_menu_points",
            "n_audit_points",
            "anchor_idx",
            "audit_idx",
            "J_anchor_Acm2",
            "J_audit_Acm2",
            "design_id",
            "design_rank",
            "G_pred",
            "G_pred_centered_check",
            "G_invariance_relative_error",
            "rmse_TOfit_mV",
            "n_candidates_in_fold",
            "G_order",
            "G_fractional_rank",
            "G_screening_stratum",
            "quartile_candidate_count",
        ),
        label=candidate_path.name,
    )
    require_columns(
        curve,
        (
            "source",
            "group",
            "config",
            "n_curve_points",
            "rho_G_rmse",
            *GROUP_ERROR_COLUMNS,
            "n_complementary_folds",
            "n_candidates_total",
            "n_candidates_even_menu",
            "n_candidates_odd_menu",
            "even_menu_odd_audit__menu_idx",
            "even_menu_odd_audit__audit_idx",
            "odd_menu_even_audit__menu_idx",
            "odd_menu_even_audit__audit_idx",
            "eligible",
            "eligibility_reason",
        ),
        label=curve_path.name,
    )
    require_columns(
        group,
        (
            "source",
            "group",
            "n_curves_total",
            "n_curves_eligible",
            "rho_G_rmse",
            *GROUP_ERROR_COLUMNS,
            "eligible",
            "eligibility_reason",
        ),
        label=group_path.name,
    )
    return design, candidate, curve, group


def _validate_provenance(
    design: dict,
    candidate_path: Path,
    curve_path: Path,
    group_path: Path,
) -> None:
    expected = design.get("provenance", {}).get("outputs", {})
    bindings = {
        "results/fixed_support_design_per_candidate.csv": candidate_path,
        "results/fixed_support_design_per_curve.csv": curve_path,
        "results/fixed_support_design_per_group.csv": group_path,
    }
    if set(bindings).difference(expected):
        raise AssertionError("Design summary lacks the three output hash bindings")
    for key, path in bindings.items():
        actual = sha256_file(path)
        if actual != expected[key]:
            raise AssertionError(
                f"{path.name}: SHA-256 {actual} differs from design contract"
            )


def _validate_candidate_cells(candidate: pd.DataFrame) -> None:
    cell_keys = ["source", "group", "config", "fold"]
    for keys, rows in candidate.groupby(cell_keys, sort=False):
        n_menu_values = rows["n_menu_points"].drop_duplicates()
        n_candidate_values = rows["n_candidates_in_fold"].drop_duplicates()
        quartile_values = rows["quartile_candidate_count"].drop_duplicates()
        if len(n_menu_values) != 1 or len(n_candidate_values) != 1:
            raise AssertionError(f"{keys}: menu/candidate count is not fixed")
        n_menu = int(n_menu_values.item())
        n_candidates = int(n_candidate_values.item())
        if n_menu < 4:
            raise AssertionError(f"{keys}: candidate menu has fewer than four currents")
        if n_candidates != math.comb(n_menu, 3) or len(rows) != n_candidates:
            raise AssertionError(f"{keys}: exhaustive K=3 enumeration identity failed")
        expected_order = np.arange(1, n_candidates + 1)
        ordered = rows.sort_values("G_order")
        if not np.array_equal(ordered["G_order"].to_numpy(int), expected_order):
            raise AssertionError(f"{keys}: G-order is not a complete permutation")
        expected_rank = (expected_order - 0.5) / n_candidates
        if not np.allclose(
            ordered["G_fractional_rank"], expected_rank, atol=1e-12, rtol=0
        ):
            raise AssertionError(f"{keys}: fractional G-rank identity failed")
        quartile_n = math.ceil(0.25 * n_candidates)
        if len(quartile_values) != 1 or int(quartile_values.item()) != quartile_n:
            raise AssertionError(f"{keys}: quartile candidate count changed")
        expected_stratum = np.full(n_candidates, "middle", dtype=object)
        expected_stratum[:quartile_n] = "low_G_quartile"
        expected_stratum[-quartile_n:] = "high_G_quartile"
        if not np.array_equal(
            ordered["G_screening_stratum"].to_numpy(), expected_stratum
        ):
            raise AssertionError(f"{keys}: G-screening strata changed")


def _validate_group_collapse(
    curve: pd.DataFrame,
    group: pd.DataFrame,
) -> None:
    eligible_curve = curve.loc[curve["eligible"]].copy()
    eligible_group = group.loc[group["eligible"]].copy()
    columns = ("rho_G_rmse", *GROUP_ERROR_COLUMNS)
    collapsed = (
        eligible_curve.groupby(["source", "group"], sort=True)[list(columns)]
        .median()
        .reset_index()
    )
    observed = eligible_group[["source", "group", *columns]].sort_values(
        ["source", "group"]
    )
    merged = collapsed.merge(
        observed,
        on=["source", "group"],
        suffixes=("_curve_median", "_reported"),
        validate="one_to_one",
    )
    if len(merged) != len(eligible_group):
        raise AssertionError("Eligible curve-to-group collapse lost a group")
    for column in columns:
        if not np.allclose(
            merged[f"{column}_curve_median"],
            merged[f"{column}_reported"],
            atol=1e-12,
            rtol=0,
        ):
            raise AssertionError(f"Curve-to-group median identity failed for {column}")


def _validate(
    design: dict,
    candidate: pd.DataFrame,
    curve: pd.DataFrame,
    group: pd.DataFrame,
    candidate_path: Path,
    curve_path: Path,
    group_path: Path,
) -> dict[str, object]:
    _validate_provenance(design, candidate_path, curve_path, group_path)

    if len(candidate) != 1124:
        raise AssertionError(f"Expected 1,124 candidate designs, found {len(candidate)}")
    if candidate["design_id"].duplicated().any():
        raise AssertionError("Candidate design IDs are not unique")
    if set(candidate["fold"]) != set(FOLD_ORDER):
        raise AssertionError(f"Unexpected complementary folds: {set(candidate['fold'])}")
    fold_counts = candidate.groupby("fold").size().to_dict()
    if fold_counts != {
        "even_menu_odd_audit": 661,
        "odd_menu_even_audit": 463,
    }:
        raise AssertionError(f"Complementary-fold candidate counts changed: {fold_counts}")
    if candidate.groupby(["source", "group", "config"]).ngroups != 22:
        raise AssertionError("Candidate rows no longer contain 22 eligible curves")
    if candidate.groupby(["source", "group"]).ngroups != 17:
        raise AssertionError("Candidate rows no longer contain 17 eligible groups")
    if candidate["source"].nunique() != 3 or set(candidate["source"]) != set(SOURCE_STYLE):
        raise AssertionError("Candidate rows no longer contain the three expected sources")
    if set(candidate["analysis"]) != {"primary_complementary_parity"}:
        raise AssertionError("Candidate rows contain an unexpected analysis contract")

    require_finite(
        candidate,
        (
            "n_curve_points",
            "n_menu_points",
            "n_audit_points",
            "design_rank",
            "G_pred",
            "G_pred_centered_check",
            "G_invariance_relative_error",
            "rmse_TOfit_mV",
            "n_candidates_in_fold",
            "G_order",
            "G_fractional_rank",
            "quartile_candidate_count",
        ),
        label=candidate_path.name,
    )
    if not candidate["design_rank"].eq(3).all():
        raise AssertionError("Not every candidate design has rank three")
    if not (candidate[["G_pred", "rmse_TOfit_mV"]] > 0).all().all():
        raise AssertionError("G_pred and audit RMSE must be strictly positive")
    if not (candidate["n_audit_points"] > 0).all():
        raise AssertionError("Every candidate design requires a non-empty audit set")
    if not np.allclose(
        candidate["G_pred"],
        candidate["G_pred_centered_check"],
        atol=1e-11,
        rtol=1e-10,
    ):
        raise AssertionError("G_pred basis-invariance cross-check failed")
    observed_basis_error = float(candidate["G_invariance_relative_error"].max())
    if observed_basis_error >= 1e-10:
        raise AssertionError("G_pred basis-invariance error exceeds 1e-10")
    _validate_candidate_cells(candidate)

    if len(curve) != 23 or int(curve["eligible"].sum()) != 22:
        raise AssertionError("Curve roster must contain 22 eligible of 23 curves")
    excluded_curve = curve.loc[~curve["eligible"]]
    if len(excluded_curve) != 1 or int(excluded_curve.iloc[0]["n_curve_points"]) != 5:
        raise AssertionError("The single excluded curve is no longer the n=5 curve")
    eligible_curve = curve.loc[curve["eligible"]].copy()
    require_finite(
        eligible_curve,
        (
            "rho_G_rmse",
            *GROUP_ERROR_COLUMNS,
            "n_complementary_folds",
            "n_candidates_total",
            "n_candidates_even_menu",
            "n_candidates_odd_menu",
        ),
        label=f"{curve_path.name} eligible rows",
    )
    if not eligible_curve["n_complementary_folds"].eq(2).all():
        raise AssertionError("Every eligible curve must retain both complementary folds")
    if not (eligible_curve[["rho_G_rmse", *GROUP_ERROR_COLUMNS]] > 0).all().all():
        raise AssertionError("Eligible curve correlations and errors must be positive")
    curve_candidate_counts = (
        candidate.groupby(["source", "group", "config"]).size().rename("raw_count")
    )
    curve_contract = eligible_curve.set_index(["source", "group", "config"])
    if not curve_candidate_counts.index.equals(curve_contract.index):
        curve_candidate_counts = curve_candidate_counts.sort_index()
        curve_contract = curve_contract.sort_index()
    if not np.array_equal(
        curve_candidate_counts.to_numpy(int),
        curve_contract["n_candidates_total"].to_numpy(int),
    ):
        raise AssertionError("Per-curve candidate totals do not reproduce 1,124 rows")

    if len(group) != 18 or int(group["eligible"].sum()) != 17:
        raise AssertionError("Group roster must contain 17 eligible of 18 groups")
    excluded_group = group.loc[~group["eligible"]]
    if len(excluded_group) != 1 or int(excluded_group.iloc[0]["n_curves_eligible"]) != 0:
        raise AssertionError("The ineligible configuration group contract changed")
    eligible_group = group.loc[group["eligible"]].copy()
    require_finite(
        eligible_group,
        ("rho_G_rmse", *GROUP_ERROR_COLUMNS),
        label=f"{group_path.name} eligible rows",
    )
    if not (eligible_group[["rho_G_rmse", *GROUP_ERROR_COLUMNS]] > 0).all().all():
        raise AssertionError("Eligible group correlations and errors must be positive")
    source_group_counts = eligible_group.groupby("source").size().to_dict()
    if source_group_counts != {
        "CharlesU_2024": 3,
        "OEDI_8567": 7,
        "UCT_Prague_2024": 7,
    }:
        raise AssertionError(f"Eligible source-group counts changed: {source_group_counts}")
    _validate_group_collapse(curve, group)

    low = eligible_group[GROUP_ERROR_COLUMNS[0]].to_numpy(float)
    all_candidate = eligible_group[GROUP_ERROR_COLUMNS[1]].to_numpy(float)
    high = eligible_group[GROUP_ERROR_COLUMNS[2]].to_numpy(float)
    low_below_all = int(np.sum(low < all_candidate))
    low_below_high = int(np.sum(low < high))
    all_below_high = int(np.sum(all_candidate < high))
    if (low_below_all, low_below_high, all_below_high) != (17, 17, 17):
        raise AssertionError(
            "Expected all 17 groups to retain low-G < all-candidate < high-G errors"
        )

    primary = design["primary_results"]
    association = primary["geometry_error_association"]
    rho_mean = float(eligible_group["rho_G_rmse"].mean())
    if not np.isclose(
        rho_mean, association["group_equal_mean_rho"], atol=1e-12, rtol=0
    ):
        raise AssertionError("Group-equal mean rho changed")
    if int((eligible_curve["rho_G_rmse"] > 0).sum()) != 22:
        raise AssertionError("Expected positive G-error association in 22/22 curves")
    if int((eligible_group["rho_G_rmse"] > 0).sum()) != 17:
        raise AssertionError("Expected positive G-error association in 17/17 groups")

    interval = association["source_stratified_group_bootstrap"]["interval_95"]
    interval = [float(interval[0]), float(interval[1])]
    if not np.allclose(
        interval,
        [0.5302617915305723, 0.6616615786477834],
        atol=1e-12,
        rtol=0,
    ):
        raise AssertionError("Source-stratified descriptive rho interval changed")
    interval_method = association["source_stratified_group_bootstrap"]["method"]
    if "descriptive" not in interval_method or "not a new-source guarantee" not in interval_method:
        raise AssertionError("Rho interval interpretation is not explicit")

    group_medians = {
        "low_G_quartile": float(np.median(low)),
        "all_candidate": float(np.median(all_candidate)),
        "high_G_quartile": float(np.median(high)),
    }
    expected_medians = {
        "low_G_quartile": primary["low_G_screening_vs_all_candidates"][
            "low_G_quartile_group_median_mV"
        ],
        "all_candidate": primary["low_G_screening_vs_all_candidates"][
            "all_candidate_group_median_mV"
        ],
        "high_G_quartile": primary["low_G_screening_vs_high_G"][
            "high_G_quartile_group_median_mV"
        ],
    }
    for key, value in expected_medians.items():
        if not np.isclose(group_medians[key], value, atol=1e-12, rtol=0):
            raise AssertionError(f"Group median changed for {key}")

    for source, block in primary["by_source"].items():
        source_rho = float(
            eligible_group.loc[eligible_group["source"].eq(source), "rho_G_rmse"].mean()
        )
        if not np.isclose(
            source_rho, block["group_equal_mean_rho"], atol=1e-12, rtol=0
        ):
            raise AssertionError(f"{source}: source-specific mean rho changed")

    numerical = design["numerical_contracts"]
    if not numerical["all_primary_designs_rank_three"]:
        raise AssertionError("Design contract no longer certifies rank-three candidates")
    if not numerical["all_G_basis_invariance_relative_error_below_1e-10"]:
        raise AssertionError("Design contract no longer certifies basis invariance")
    if not np.isclose(
        observed_basis_error,
        numerical["maximum_G_basis_invariance_relative_error"],
        atol=1e-18,
        rtol=0,
    ):
        raise AssertionError("Observed and reported maximum basis errors differ")
    if numerical["candidate_rows_used_as_independent_inference_units"]:
        raise AssertionError("Candidate rows cannot be independent inference units")
    if numerical["folds_used_as_independent_inference_units"]:
        raise AssertionError("Complementary folds cannot be independent inference units")

    population = design["population"]["primary_eligible"]
    expected_population = {
        "candidate_designs": 1124,
        "curves": 22,
        "configuration_groups": 17,
        "sources": 3,
    }
    for key, value in expected_population.items():
        if int(population[key]) != value:
            raise AssertionError(f"Design summary {key} changed")
    eligibility = design["design"]["eligibility"]
    if "both complementary folds" not in eligibility or "at least four" not in eligibility:
        raise AssertionError("Eligibility rule is not explicit")

    return {
        "candidate_designs": 1124,
        "eligible_curves": 22,
        "eligible_configuration_groups": 17,
        "sources": 3,
        "complementary_fold_candidate_counts": fold_counts,
        "candidate_design_rank": 3,
        "candidate_metric": "G_pred; strictly positive",
        "audit_metric": "TO-Fit RMSE on the fixed complementary audit set; strictly positive",
        "G_pred_range": [
            float(candidate["G_pred"].min()),
            float(candidate["G_pred"].max()),
        ],
        "audit_RMSE_mV_range": [
            float(candidate["rmse_TOfit_mV"].min()),
            float(candidate["rmse_TOfit_mV"].max()),
        ],
        "maximum_G_basis_invariance_relative_error": observed_basis_error,
        "basis_invariance_threshold": 1e-10,
        "eligibility_rule": eligibility,
        "excluded_curve_count": 1,
        "excluded_curve_points": 5,
        "source_group_counts": source_group_counts,
        "low_G_below_all_candidate_groups": low_below_all,
        "low_G_below_high_G_groups": low_below_high,
        "all_candidate_below_high_G_groups": all_below_high,
        "paired_group_denominator": 17,
        "group_median_RMSE_mV": group_medians,
        "group_equal_mean_rho": rho_mean,
        "rho_source_stratified_descriptive_interval_95": interval,
        "rho_interval_interpretation": interval_method,
        "curve_positive_rho": 22,
        "group_positive_rho": 17,
        "candidate_rows_used_as_independent_inference_units": False,
        "complementary_folds_used_as_independent_inference_units": False,
        "exact_minimum_G_optimality_claimed": False,
        "causal_placement_effect_claimed": False,
        "prospective_guarantee_claimed": False,
        "inferential_stars_displayed": False,
        "raw_candidates_retained": 1124,
        "raw_outlier_display": "all retained; logarithmic axes and low-opacity marks",
        "rank_trend_aggregation": (
            "median within curve-fold fractional-G-rank bin, then median across "
            "curve-fold cells within source"
        ),
        "panel_titles_rendered": False,
        "panel_labels": ["a", "b", "c", "d"],
        "panel_a_label_anchor_axes": list(PANEL_A_LABEL_ANCHOR),
        "right_column_panel_label_x_axes": RIGHT_COLUMN_PANEL_LABEL_X,
        "panel_a_enclosing_frame": True,
        "panel_a_frame_bounds_axes": list(PANEL_A_FRAME_BOUNDS),
        "panel_a_frame_linewidth_pt": PANEL_A_FRAME_LINEWIDTH_PT,
        "panel_a_frame_color": PANEL_A_FRAME_COLOR,
        "panel_a_frame_rounding_axes": PANEL_A_FRAME_ROUNDING,
        "panel_a_order_annotation": PANEL_A_ORDER_LABEL,
        "panel_a_order_guide_rendered": True,
        "panel_a_legend_owner": "panel a",
        "panel_a_legend_labels": [
            "candidate-menu current",
            "fixed evaluation current",
        ],
        "panel_a_legend_anchor_axes": list(PANEL_A_LEGEND_ANCHOR),
        "panel_a_candidate_current_hollow": True,
        "panel_a_fixed_current_facecolor": PANEL_A_FIXED_CURRENT_COLOR,
        "panel_a_fixed_current_matches_OEDI_encoding": False,
        "panel_a_current_rank_bounds_axes": list(PANEL_A_CURRENT_X_BOUNDS),
        "panel_a_classification_box_bounds_axes": list(
            PANEL_A_CLASSIFICATION_BOX_BOUNDS
        ),
        "panel_a_fold_order": [
            "Fold 1: even-menu/odd-audit",
            "Fold 2: odd-menu/even-audit",
        ],
        "panel_a_fold_to_classifier_arrow_count": 2,
        "panel_a_fold_to_classifier_arrow_gids": list(PANEL_A_FOLD_ARROW_GIDS),
        "panel_a_fold_arrow_tail_x_axes": PANEL_A_FOLD_ARROW_TAIL_X,
        "panel_a_fold_arrow_head_x_axes": PANEL_A_FOLD_ARROW_HEAD_X,
        "panel_a_fold_row_y_axes": list(PANEL_A_FOLD_Y_AXES),
        "panel_a_fold_arrow_y_axes": list(PANEL_A_FOLD_Y_AXES),
        "panel_a_fold_arrow_shaft_length_axes": (
            PANEL_A_FOLD_ARROW_HEAD_X - PANEL_A_FOLD_ARROW_TAIL_X
        ),
        "panel_a_fold_arrow_linewidth_pt": PANEL_A_FOLD_ARROW_LINEWIDTH_PT,
        "panel_a_fold_arrow_mutation_scale_pt": (
            PANEL_A_FOLD_ARROW_MUTATION_SCALE
        ),
        "panel_a_fold_arrow_direction": "left-to-right",
        "panel_a_fold_arrows_merge_before_classifier": False,
        "panel_a_fold_merge_spine_rendered": False,
        "panel_a_classification_execution": "separate within curve-fold",
        "panel_a_shared_classification_rule": True,
        "panel_a_joint_candidate_pooling": False,
        "panel_a_joint_G_pred_ranking": False,
        "panel_a_fold_specific_fixed_audit_support": True,
        "panel_a_classifier_text": [
            "enumerate every K=3 set from each menu",
            "within-fold rank by Gpred",
            "voltages not used",
        ],
        "panel_a_flow_order": [
            "ordered currents",
            "Gpred strata",
            "voltage scoring",
        ],
        "panel_a_flow_box_lefts_axes": list(PANEL_A_FLOW_BOX_LEFTS),
        "panel_a_flow_box_width_axes": PANEL_A_FLOW_BOX_WIDTH,
        "panel_a_flow_equal_gap_axes": (
            PANEL_A_FLOW_BOX_LEFTS[1]
            - PANEL_A_FLOW_BOX_LEFTS[0]
            - PANEL_A_FLOW_BOX_WIDTH
        ),
        "panel_a_flow_box_patch_pad_axes": PANEL_A_FLOW_BOX_PATCH_PAD,
        "panel_a_flow_actual_outline_gap_axes": (
            PANEL_A_FLOW_BOX_LEFTS[1]
            - PANEL_A_FLOW_BOX_LEFTS[0]
            - PANEL_A_FLOW_BOX_WIDTH
            - 2 * PANEL_A_FLOW_BOX_PATCH_PAD
        ),
        "panel_a_flow_connector_count": 2,
        "panel_a_flow_connector_gids": [
            "panel-a-flow-connector-1",
            "panel-a-flow-connector-2",
        ],
        "panel_a_flow_connector_direction": "left-to-right",
        "panel_a_flow_connector_clearance_axes": (
            PANEL_A_FLOW_CONNECTOR_CLEARANCE
        ),
        "panel_a_flow_connector_shaft_length_axes": (
            PANEL_A_FLOW_BOX_LEFTS[1]
            - PANEL_A_FLOW_BOX_PATCH_PAD
            - PANEL_A_FLOW_CONNECTOR_CLEARANCE
            - (
                PANEL_A_FLOW_BOX_LEFTS[0]
                + PANEL_A_FLOW_BOX_WIDTH
                + PANEL_A_FLOW_BOX_PATCH_PAD
                + PANEL_A_FLOW_CONNECTOR_CLEARANCE
            )
        ),
        "panel_a_flow_connector_linewidth_pt": PANEL_A_FLOW_CONNECTOR_LINEWIDTH_PT,
        "panel_a_flow_connector_mutation_scale_pt": (
            PANEL_A_FLOW_CONNECTOR_MUTATION_SCALE
        ),
        "panel_grid_wspace": PANEL_GRID_WSPACE,
        "panel_grid_hspace": PANEL_GRID_HSPACE,
        "panel_d_individual_point_area_pt2": PANEL_D_POINT_AREA_PT2,
        "panel_d_individual_point_edgewidth_pt": PANEL_D_POINT_EDGEWIDTH_PT,
        "panel_d_jitter_half_width_category": PANEL_D_JITTER_HALF_WIDTH,
        "panel_d_source_median_half_width_category": PANEL_D_MEDIAN_HALF_WIDTH,
        "panel_d_source_median_linewidth_pt": PANEL_D_MEDIAN_LINEWIDTH_PT,
        "panel_d_point_area_between_panels_b_and_c": (
            7.5 < PANEL_D_POINT_AREA_PT2 < 15.0
        ),
        "panel_d_jitter_exceeds_median_bar_for_separation": (
            PANEL_D_JITTER_HALF_WIDTH > PANEL_D_MEDIAN_HALF_WIDTH
        ),
        "panel_d_summary_marker_unchanged": True,
        "panel_d_annotation_block_count": 1,
        "panel_d_combined_legend_anchor_axes": list(PANEL_D_LEGEND_ANCHOR),
        "panel_d_combined_legend_location": "lower right",
        "panel_d_combined_legend_encodings": [
            "group-equal mean",
            "source-stratified descriptive interval",
            "horizontal bars: source medians",
        ],
        "panel_d_combined_legend_gid": "panel-d-combined-legend",
        "panel_d_separate_top_annotation_removed": True,
    }


def _rank_trend(candidate: pd.DataFrame) -> pd.DataFrame:
    work = candidate.copy()
    work["rank_bin"] = np.minimum(
        np.floor(work["G_fractional_rank"].to_numpy(float) * 8).astype(int),
        7,
    )
    if not work["rank_bin"].between(0, 7).all():
        raise AssertionError("Within-curve rank bins fall outside 0--7")
    unit = (
        work.groupby(
            ["source", "group", "config", "fold", "rank_bin"],
            sort=True,
            observed=True,
        )
        .agg(
            median_G_pred=("G_pred", "median"),
            median_audit_RMSE_mV=("rmse_TOfit_mV", "median"),
            n_candidate_designs=("design_id", "size"),
        )
        .reset_index()
    )
    trend = (
        unit.groupby(["source", "rank_bin"], sort=True, observed=True)
        .agg(
            median_G_pred=("median_G_pred", "median"),
            median_audit_RMSE_mV=("median_audit_RMSE_mV", "median"),
            q25_audit_RMSE_mV=("median_audit_RMSE_mV", lambda x: x.quantile(0.25)),
            q75_audit_RMSE_mV=("median_audit_RMSE_mV", lambda x: x.quantile(0.75)),
            n_curve_fold_cells=("median_audit_RMSE_mV", "size"),
        )
        .reset_index()
    )
    raw_counts = (
        work.groupby(["source", "rank_bin"], sort=True, observed=True)
        .size()
        .rename("n_candidate_designs")
        .reset_index()
    )
    trend = trend.merge(
        raw_counts, on=["source", "rank_bin"], validate="one_to_one"
    )
    trend["fractional_rank_lower"] = trend["rank_bin"] / 8
    trend["fractional_rank_upper"] = (trend["rank_bin"] + 1) / 8
    trend["aggregation"] = (
        "median within curve-fold rank bin; median across curve-fold cells"
    )
    if len(trend) != 24 or not (trend[["median_G_pred", "median_audit_RMSE_mV"]] > 0).all().all():
        raise AssertionError("Expected eight positive rank-trend points per source")
    return trend


def _rounded_box(
    ax,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.7,
    radius: float = 0.018,
    pad: float = 0.008,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        clip_on=True,
    )
    ax.add_patch(patch)
    return patch


def _draw_panel_a(ax) -> None:
    ax.set_axis_off()
    panel_label(ax, "a", x=PANEL_A_LABEL_ANCHOR[0], y=PANEL_A_LABEL_ANCHOR[1])
    frame_x, frame_y, frame_w, frame_h = PANEL_A_FRAME_BOUNDS
    frame = FancyBboxPatch(
        (frame_x, frame_y),
        frame_w,
        frame_h,
        boxstyle=f"round,pad=0,rounding_size={PANEL_A_FRAME_ROUNDING}",
        transform=ax.transAxes,
        facecolor="none",
        edgecolor=PANEL_A_FRAME_COLOR,
        linewidth=PANEL_A_FRAME_LINEWIDTH_PT,
        clip_on=False,
        zorder=-5,
        gid="panel-a-enclosing-frame",
    )
    ax.add_patch(frame)

    x = np.linspace(
        PANEL_A_CURRENT_X_BOUNDS[0],
        PANEL_A_CURRENT_X_BOUNDS[1],
        10,
    )
    rows = (
        ("Fold 1", PANEL_A_FOLD_Y_AXES[0], np.arange(10) % 2 == 0),
        ("Fold 2", PANEL_A_FOLD_Y_AXES[1], np.arange(10) % 2 == 1),
    )
    # One directional guide applies to both complementary rows and makes the
    # shared left-to-right rank ordering explicit without a panel title.
    order_arrow = ax.annotate(
        "",
        xy=(PANEL_A_CURRENT_X_BOUNDS[1], 0.905),
        xytext=(PANEL_A_CURRENT_X_BOUNDS[0], 0.905),
        xycoords=ax.transAxes,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.60,
            "color": C["grey"],
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )
    order_arrow.arrow_patch.set_gid("panel-a-order-guide-arrow")
    order_label = ax.text(
        sum(PANEL_A_CURRENT_X_BOUNDS) / 2,
        0.935,
        PANEL_A_ORDER_LABEL,
        transform=ax.transAxes,
        fontsize=5.2,
        color=C["grey"],
        ha="center",
        va="center",
    )
    order_label.set_gid("panel-a-order-guide-label")
    for fold_index, (label, y, menu_mask) in enumerate(rows, start=1):
        ax.plot(
            [x.min(), x.max()],
            [y, y],
            transform=ax.transAxes,
            color=C["light_grey"],
            linewidth=0.8,
            zorder=0,
        )
        ax.text(
            0.02,
            y,
            label,
            transform=ax.transAxes,
            fontsize=5.8,
            fontweight="bold",
            color=C["ink"],
            ha="left",
            va="center",
        )
        candidate_marks = ax.scatter(
            x[menu_mask],
            np.full(menu_mask.sum(), y),
            transform=ax.transAxes,
            s=24,
            marker="o",
            facecolor=C["white"],
            edgecolor=C["blue"],
            linewidth=1.0,
            zorder=3,
        )
        candidate_marks.set_gid(
            f"panel-a-candidate-menu-currents-fold-{fold_index}"
        )
        fixed_marks = ax.scatter(
            x[~menu_mask],
            np.full((~menu_mask).sum(), y),
            transform=ax.transAxes,
            s=18,
            marker="s",
            facecolor=PANEL_A_FIXED_CURRENT_COLOR,
            edgecolor=C["white"],
            linewidth=0.45,
            zorder=3,
        )
        fixed_marks.set_gid(
            f"panel-a-fixed-evaluation-currents-fold-{fold_index}"
        )

    class_x, class_y, class_w, class_h = PANEL_A_CLASSIFICATION_BOX_BOUNDS
    classification_box = _rounded_box(
        ax,
        (class_x, class_y),
        class_w,
        class_h,
        facecolor="#F5F9FC",
        edgecolor=C["blue"],
    )
    classification_box.set_gid("panel-a-current-only-classification-box")
    ax.text(
        PANEL_A_CLASSIFICATION_TEXT_X,
        PANEL_A_CLASSIFICATION_TEXT_YS[0],
        "current-only\ndesign ranking",
        transform=ax.transAxes,
        fontsize=5.4,
        fontweight="bold",
        color=C["blue"],
        ha="center",
        va="center",
        linespacing=0.95,
    )
    ax.text(
        PANEL_A_CLASSIFICATION_TEXT_X,
        PANEL_A_CLASSIFICATION_TEXT_YS[1],
        "enumerate every K=3 set\nfrom each menu",
        transform=ax.transAxes,
        fontsize=5.2,
        color=C["ink"],
        ha="center",
        va="center",
        linespacing=1.1,
    )
    ax.text(
        PANEL_A_CLASSIFICATION_TEXT_X,
        PANEL_A_CLASSIFICATION_TEXT_YS[2],
        "within-fold rank by $G_{\\rm pred}$\nvoltages not used",
        transform=ax.transAxes,
        fontsize=5.0,
        color=C["ink"],
        ha="center",
        va="center",
        linespacing=1.0,
    )
    # Each complementary fold enters the shared rule separately.  Parallel
    # arrows avoid implying a pooled candidate menu or a joint G_pred ranking.
    for fold_index, (_, y, _) in enumerate(rows, start=1):
        fold_arrow = ax.annotate(
            "",
            xy=(PANEL_A_FOLD_ARROW_HEAD_X, y),
            xytext=(PANEL_A_FOLD_ARROW_TAIL_X, y),
            xycoords=ax.transAxes,
            arrowprops={
                "arrowstyle": "-|>",
                "lw": PANEL_A_FOLD_ARROW_LINEWIDTH_PT,
                "color": C["grey"],
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": PANEL_A_FOLD_ARROW_MUTATION_SCALE,
                "connectionstyle": "arc3,rad=0",
            },
            annotation_clip=True,
            zorder=2,
        )
        fold_arrow.set_gid(PANEL_A_FOLD_ARROW_GIDS[fold_index - 1])
        fold_arrow.arrow_patch.set_gid(PANEL_A_FOLD_ARROW_GIDS[fold_index - 1])

    candidate_handle = Line2D(
        [], [], marker="o", ls="none", ms=4.2, mfc=C["white"],
        mec=C["blue"], mew=0.9, label="candidate-menu current"
    )
    audit_handle = Line2D(
        [], [], marker="s", ls="none", ms=3.8, mfc=PANEL_A_FIXED_CURRENT_COLOR,
        mec=C["white"], mew=0.45, label="fixed evaluation current"
    )
    role_legend = ax.legend(
        handles=[candidate_handle, audit_handle],
        loc="upper left",
        bbox_to_anchor=PANEL_A_LEGEND_ANCHOR,
        ncol=2,
        fontsize=5.0,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0,
    )
    role_legend.set_gid("panel-a-current-role-legend")

    flow_y = 0.20
    box_w = PANEL_A_FLOW_BOX_WIDTH
    box_h = PANEL_A_FLOW_BOX_HEIGHT
    # Two-line details keep every string inside its box (the single-line versions
    # overflowed into the neighbouring gaps and the connector arrows).
    flow = (
        (
            PANEL_A_FLOW_BOX_LEFTS[0],
            "#F5F9FC",
            C["blue"],
            "ordered currents",
            "candidate menu /\nfixed evaluation",
        ),
        (
            PANEL_A_FLOW_BOX_LEFTS[1],
            C["pale_grey"],
            C["grey"],
            r"$G_{\rm pred}$ strata",
            "low / all / high",
        ),
        (PANEL_A_FLOW_BOX_LEFTS[2], "#FFF8E8", C["orange"], "voltage scoring",
         "target-only RMSE on\nheld-out set"),
    )
    for index, (left, face, edge, heading, detail) in enumerate(flow, start=1):
        flow_box = _rounded_box(
            ax, (left, flow_y), box_w, box_h,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.65,
            pad=PANEL_A_FLOW_BOX_PATCH_PAD,
        )
        flow_box.set_gid(f"panel-a-flow-box-{index}")
        ax.text(
            left + box_w / 2,
            flow_y + 0.108,
            heading,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color=C["ink"],
        )
        ax.text(
            left + box_w / 2,
            flow_y + 0.048,
            detail,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5.0,
            color=C["grey"],
            linespacing=1.05,
        )
    for index, (source_left, target_left) in enumerate(zip(
        PANEL_A_FLOW_BOX_LEFTS[:-1],
        PANEL_A_FLOW_BOX_LEFTS[1:],
    ), start=1):
        connector = ax.annotate(
            "",
            xy=(
                target_left
                - PANEL_A_FLOW_BOX_PATCH_PAD
                - PANEL_A_FLOW_CONNECTOR_CLEARANCE,
                flow_y + box_h / 2,
            ),
            xytext=(
                source_left
                + box_w
                + PANEL_A_FLOW_BOX_PATCH_PAD
                + PANEL_A_FLOW_CONNECTOR_CLEARANCE,
                flow_y + box_h / 2,
            ),
            xycoords=ax.transAxes,
            arrowprops={
                "arrowstyle": "-|>",
                "lw": PANEL_A_FLOW_CONNECTOR_LINEWIDTH_PT,
                "color": C["grey"],
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": PANEL_A_FLOW_CONNECTOR_MUTATION_SCALE,
                "connectionstyle": "arc3,rad=0",
            },
            annotation_clip=True,
            zorder=2,
        )
        connector.set_gid(f"panel-a-flow-connector-{index}")
        connector.arrow_patch.set_gid(f"panel-a-flow-connector-{index}")

    ax.text(
        0.02,
        0.08,
        "22 eligible curves  |  44 curve–fold cells  |  1,124 K=3 designs",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=C["ink"],
    )


def _draw_panel_b(
    ax,
    candidate: pd.DataFrame,
    trend: pd.DataFrame,
) -> None:
    clean_axis(ax)
    panel_label(ax, "b", x=RIGHT_COLUMN_PANEL_LABEL_X, y=1.025)

    for source in SOURCE_ORDER:
        style = SOURCE_STYLE[source]
        rows = candidate.loc[candidate["source"].eq(source)]
        ax.scatter(
            rows["G_pred"],
            rows["rmse_TOfit_mV"],
            s=7.5,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="none",
            alpha=0.15,
            rasterized=False,
            zorder=2,
        )
        source_trend = trend.loc[trend["source"].eq(source)].sort_values("rank_bin")
        ax.plot(
            source_trend["median_G_pred"],
            source_trend["median_audit_RMSE_mV"],
            color=style["color"],
            marker=style["marker"],
            markerfacecolor=style["color"],
            markeredgecolor=C["white"],
            markeredgewidth=0.4,
            markersize=3.5,
            linewidth=1.45,
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 80)
    ax.set_ylim(0.13, 1000)
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 50, 100, 500])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "50", "100", "500"])
    ax.grid(which="major", color=C["pale_grey"], linewidth=0.45, zorder=0)
    ax.set_xlabel(r"Prediction-variance factor, $G_{\rm pred}$")
    ax.set_ylabel("Held-out RMSE (mV)")
    ax.text(
        0.03,
        0.97,
        "1,124 designs retained\nfaint marks: candidates\nlines: within-curve-rank trend",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.0,
        color=C["grey"],
        linespacing=1.08,
    )
    ax.annotate(
        "increasing fractional $G_{\\rm pred}$ rank",
        xy=(0.93, 0.075),
        xytext=(0.39, 0.075),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.0,
        color=C["grey"],
        arrowprops={"arrowstyle": "-|>", "lw": 0.65, "color": C["grey"]},
    )


def _draw_panel_c(ax, eligible_group: pd.DataFrame) -> None:
    clean_axis(ax)
    panel_label(ax, "c", x=-0.105, y=1.025)

    columns = list(GROUP_ERROR_COLUMNS)
    ordered = eligible_group.sort_values(["source", "group"]).reset_index(drop=True)
    offsets = np.linspace(-0.075, 0.075, len(ordered))
    for offset, (_, row) in zip(offsets, ordered.iterrows()):
        style = SOURCE_STYLE[row["source"]]
        values = row[columns].to_numpy(dtype=float)
        x = np.arange(3, dtype=float) + offset
        ax.plot(
            x,
            values,
            color=style["color"],
            linewidth=0.62,
            alpha=0.42,
            zorder=2,
        )
        ax.scatter(
            x,
            values,
            s=15,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor=C["white"],
            linewidth=0.35,
            alpha=0.88,
            zorder=3,
        )

    medians = eligible_group[columns].median().to_numpy(float)
    ax.plot(
        np.arange(3),
        medians,
        color=C["ink"],
        linewidth=1.15,
        zorder=4,
    )
    ax.scatter(
        np.arange(3),
        medians,
        s=31,
        marker="D",
        facecolor=C["ink"],
        edgecolor=C["white"],
        linewidth=0.5,
        zorder=5,
    )
    for x, value in enumerate(medians):
        ax.annotate(
            f"{value:.2f}",
            xy=(x, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.1,
            fontweight="bold",
            color=C["ink"],
        )

    ax.set_yscale("log")
    ax.set_ylim(0.25, 260)
    ax.set_yticks([0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlim(-0.28, 2.28)
    ax.set_xticks(
        [0, 1, 2],
        ["Low-G\nquartile", "All\ncandidates", "High-G\nquartile"],
    )
    ax.tick_params(axis="x", length=0, pad=3)
    ax.grid(axis="y", which="major", color=C["pale_grey"], linewidth=0.45)
    ax.set_ylabel("Group-median held-out RMSE (mV)")
    ax.text(
        0.03,
        0.97,
        "connected marks: 17 paired groups\n"
        "low < all < high in 17/17 groups\n"
        "diamonds: group medians",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.0,
        color=C["grey"],
        linespacing=1.08,
    )


def _draw_panel_d(
    ax,
    eligible_group: pd.DataFrame,
    mean_rho: float,
    interval: tuple[float, float],
) -> None:
    clean_axis(ax)
    panel_label(ax, "d", x=RIGHT_COLUMN_PANEL_LABEL_X, y=1.025)

    lo, hi = interval
    ax.axhspan(lo, hi, color=C["pale_grey"], zorder=0)
    ax.axhline(mean_rho, color=C["ink"], linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    for x, source in enumerate(SOURCE_ORDER):
        style = SOURCE_STYLE[source]
        rows = (
            eligible_group.loc[eligible_group["source"].eq(source)]
            .sort_values("group")
            .reset_index(drop=True)
        )
        # Individual values use an intermediate area between panel-b raw marks
        # and panel-c group marks.  The deterministic categorical spread extends
        # modestly beyond the median bar so the closest OEDI squares retain a
        # visible white gap at final publication size.
        jitter = np.linspace(
            -PANEL_D_JITTER_HALF_WIDTH,
            PANEL_D_JITTER_HALF_WIDTH,
            len(rows),
        )
        ax.scatter(
            x + jitter,
            rows["rho_G_rmse"],
            s=PANEL_D_POINT_AREA_PT2,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor=C["white"],
            linewidth=PANEL_D_POINT_EDGEWIDTH_PT,
            zorder=3,
        )
        source_median = float(rows["rho_G_rmse"].median())
        ax.hlines(
            source_median,
            x - PANEL_D_MEDIAN_HALF_WIDTH,
            x + PANEL_D_MEDIAN_HALF_WIDTH,
            color=style["color"],
            linewidth=PANEL_D_MEDIAN_LINEWIDTH_PT,
            zorder=4,
        )

    ax.errorbar(
        3,
        mean_rho,
        yerr=np.asarray([[mean_rho - lo], [hi - mean_rho]]),
        fmt="D",
        markersize=4.8,
        markerfacecolor=C["ink"],
        markeredgecolor=C["white"],
        markeredgewidth=0.5,
        color=C["ink"],
        ecolor=C["ink"],
        elinewidth=1.0,
        capsize=2.4,
        zorder=5,
    )
    ax.set_xlim(-0.42, 3.38)
    ax.set_ylim(0.22, 0.87)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xticks(
        [0, 1, 2, 3],
        [
            "UCT Prague\n$n$=7",
            "OEDI\n$n$=7",
            "CharlesU\n$n$=3",
            "Group-equal\nsummary",
        ],
    )
    ax.tick_params(axis="x", length=0, pad=3, labelsize=5.2)
    ax.grid(axis="y", color=C["pale_grey"], linewidth=0.45)
    ax.set_ylabel(r"Spearman $\rho(G_{\rm pred},\,{\rm RMSE})$")
    ax.text(
        *PANEL_D_LEGEND_ANCHOR,
        r"group-equal mean $\rho$ = 0.598" "\n"
        "descriptive source-stratified interval 0.530\u20130.662\n"
        "horizontal bars: source medians",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        multialignment="right",
        fontsize=5.0,
        color=C["grey"],
        linespacing=1.08,
        gid="panel-d-combined-legend",
        bbox={
            "facecolor": C["white"],
            "edgecolor": "none",
            "alpha": 0.96,
            "pad": 0.55,
        },
    )


def _build_figure(
    candidate: pd.DataFrame,
    eligible_group: pd.DataFrame,
    trend: pd.DataFrame,
    assertions: dict[str, object],
):
    fig = make_figure(151.0)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.068,
        right=0.985,
        top=0.955,
        bottom=0.105,
        wspace=PANEL_GRID_WSPACE,
        hspace=PANEL_GRID_HSPACE,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    _draw_panel_a(ax_a)
    _draw_panel_b(ax_b, candidate, trend)
    _draw_panel_c(ax_c, eligible_group)
    _draw_panel_d(
        ax_d,
        eligible_group,
        float(assertions["group_equal_mean_rho"]),
        tuple(assertions["rho_source_stratified_descriptive_interval_95"]),
    )

    handles = [
        Line2D(
            [],
            [],
            marker=SOURCE_STYLE[source]["marker"],
            linestyle="-",
            linewidth=1.1,
            markersize=4.4,
            color=SOURCE_STYLE[source]["color"],
            markerfacecolor=SOURCE_STYLE[source]["color"],
            markeredgecolor=C["white"],
            markeredgewidth=0.45,
            label=SOURCE_STYLE[source]["label"],
        )
        for source in SOURCE_ORDER
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="D",
            linestyle="-",
            linewidth=1.0,
            markersize=4.2,
            color=C["ink"],
            markerfacecolor=C["ink"],
            markeredgecolor=C["white"],
            markeredgewidth=0.45,
            label="group-equal summary",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.023),
        ncol=4,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.3,
        handletextpad=0.45,
    )
    return fig


def _write_exact_source_data(
    output_path: Path,
    candidate: pd.DataFrame,
    curve: pd.DataFrame,
    group: pd.DataFrame,
    trend: pd.DataFrame,
    design: dict,
    candidate_path: Path,
    curve_path: Path,
    group_path: Path,
    design_path: Path,
) -> None:
    panel_a = curve[
        [
            "source",
            "group",
            "config",
            "n_curve_points",
            "even_menu_odd_audit__menu_idx",
            "even_menu_odd_audit__audit_idx",
            "odd_menu_even_audit__menu_idx",
            "odd_menu_even_audit__audit_idx",
            "eligible",
            "eligibility_reason",
        ]
    ].copy()
    panel_a.insert(0, "layer", "curve eligibility and complementary indices")

    panel_b_raw = candidate[
        [
            "source",
            "group",
            "config",
            "fold",
            "design_id",
            "G_pred",
            "rmse_TOfit_mV",
            "G_fractional_rank",
            "G_screening_stratum",
        ]
    ].copy()
    panel_b_raw.insert(0, "layer", "raw candidate design")
    panel_b_trend = trend.copy()
    panel_b_trend.insert(0, "layer", "within-curve-rank trend")

    eligible_group = group.loc[group["eligible"]].copy()
    panel_c = eligible_group[
        ["source", "group", *GROUP_ERROR_COLUMNS]
    ].copy()
    panel_c.insert(0, "layer", "paired configuration-group errors")
    panel_d = eligible_group[["source", "group", "rho_G_rmse"]].copy()
    panel_d.insert(0, "layer", "configuration-group rho")

    association = design["primary_results"]["geometry_error_association"]
    interval = association["source_stratified_group_bootstrap"]["interval_95"]
    panel_d_summary = pd.DataFrame(
        [
            {
                "layer": "group-equal rho summary",
                "rho_G_rmse": association["group_equal_mean_rho"],
                "interval_95_lower": interval[0],
                "interval_95_upper": interval[1],
                "interval_method": association[
                    "source_stratified_group_bootstrap"
                ]["method"],
                "n_configuration_groups": 17,
            }
        ]
    )

    write_source_data(
        (
            ("a", curve_path, panel_a),
            ("b candidate designs", candidate_path, panel_b_raw),
            ("b rank trend", candidate_path, panel_b_trend),
            ("c", group_path, panel_c),
            ("d group values", group_path, panel_d),
            ("d summary", design_path, panel_d_summary),
        ),
        output_path,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design-json",
        type=Path,
        default=ROOT / "results" / "fixed_support_design.json",
    )
    parser.add_argument(
        "--candidate-csv",
        type=Path,
        default=ROOT / "results" / "fixed_support_design_per_candidate.csv",
    )
    parser.add_argument(
        "--curve-csv",
        type=Path,
        default=ROOT / "results" / "fixed_support_design_per_curve.csv",
    )
    parser.add_argument(
        "--group-csv",
        type=Path,
        default=ROOT / "results" / "fixed_support_design_per_group.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and numerical contracts without writing outputs",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    design_path = args.design_json.resolve()
    candidate_path = args.candidate_csv.resolve()
    curve_path = args.curve_csv.resolve()
    group_path = args.group_csv.resolve()
    output_dir = args.output_dir.resolve()

    design, candidate, curve, group = _load_inputs(
        design_path, candidate_path, curve_path, group_path
    )
    assertions = _validate(
        design,
        candidate,
        curve,
        group,
        candidate_path,
        curve_path,
        group_path,
    )
    trend = _rank_trend(candidate)
    assertions["rank_trend_points"] = int(len(trend))
    assertions["minimum_font_pt_observed"] = 5.0

    if args.check_only:
        print(
            json.dumps(
                {
                    "figure": STEM,
                    "status": "fixed-support numerical contracts verified",
                    "candidate_designs": assertions["candidate_designs"],
                    "eligible_curves": assertions["eligible_curves"],
                    "eligible_configuration_groups": assertions[
                        "eligible_configuration_groups"
                    ],
                    "sources": assertions["sources"],
                    "low_G_below_high_G_groups": assertions[
                        "low_G_below_high_G_groups"
                    ],
                    "group_equal_mean_rho": round(
                        float(assertions["group_equal_mean_rho"]), 6
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    source_data_path = output_dir / "source_data" / SOURCE_DATA_NAME
    _write_exact_source_data(
        source_data_path,
        candidate,
        curve,
        group,
        trend,
        design,
        candidate_path,
        curve_path,
        group_path,
        design_path,
    )
    fig = _build_figure(
        candidate,
        group.loc[group["eligible"]].copy(),
        trend,
        assertions,
    )
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=(design_path, candidate_path, curve_path, group_path),
        source_data_path=source_data_path,
        script_path=Path(__file__),
        assertions=assertions,
    )
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
