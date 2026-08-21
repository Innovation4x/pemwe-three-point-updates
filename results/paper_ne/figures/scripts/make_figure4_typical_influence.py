"""Build Main Figure 4: paired accuracy, differences and source balance.

The Main figure reports the fixed primary contrast and its source-equal
descriptive view. Configuration-group deletion, source LOSO and
shared-provenance-block deletion are generated separately as Extended Data so
their units cannot be conflated.
"""
from __future__ import annotations

import re
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib import transforms as mtransforms
import numpy as np
import pandas as pd

from figure_common import (
    C,
    FULL_WIDTH_MM,
    MM_PER_INCH,
    ROOT,
    clean_axis,
    common_parser,
    make_figure,
    observed_min_font,
    read_csv,
    require_finite,
    save_bundle,
    write_source_data,
)


STEM = "Figure4_typical_influence"
INFLUENTIAL = "CharlesU_2024_Ir_TiN"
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
PANEL_LABEL_ANCHOR = (0.0, 1.025)
PANEL_LABEL_HORIZONTAL_ALIGNMENT = "left"
PANEL_A_INFLUENTIAL_TEXT_AXES = (0.965, 0.600)
PANEL_A_SOURCE_MARKER_AREA_PT2 = {
    "UCT_Prague_2024": 9.5,
    "OEDI_8567": 7.5,
    "CharlesU_2024": 14.0,
}
PANEL_A_SOURCE_MARKER_EDGEWIDTH_PT = {
    "UCT_Prague_2024": 0.25,
    "OEDI_8567": 0.25,
    "CharlesU_2024": 0.35,
}
PANEL_A_COLLISION_GROUPS = (
    "Gravure, 20wt% IrO2, R80",
    "Gravure, 30wt% IrO2, R80",
)
PANEL_A_COLLISION_DISPLAY_OFFSETS_PT = {
    "Gravure, 20wt% IrO2, R80": (-2.0, -2.0),
    "Gravure, 30wt% IrO2, R80": (2.0, 2.0),
}
PANEL_A_INFLUENTIAL_MARKER_AREA_PT2 = 18.0
PANEL_A_INFLUENTIAL_RING_AREA_PT2 = 64.0
PANEL_A_YLABEL_PAD_PT = 4.0
PANEL_A_LIMITS = (0.28, 180.0)
PANEL_A_EQUALITY_LABEL_AXES = (0.24, 0.24)
PANEL_B_INFLUENTIAL_TEXT_OFFSET_PT = (-8.0, -12.0)
PANEL_B_INFLUENTIAL_TEXT_RELPOS = (0.96, 1.0)
PANEL_B_SUMMARY_ANCHOR = (0.970, 0.105)
PANEL_B_Y_LIMITS = (-2.1, 18.8)
PANEL_B_SEPARATOR_Y = -0.52
PANEL_B_SEPARATOR_LABEL_AXES_X = 0.745
PANEL_C_INTERNAL_LABEL_X_AXES = 0.025
PANEL_C_INTERNAL_LABEL_DY = 0.13
PANEL_C_SOURCE_EQUAL_LABEL_Y_AXES = 0.105
REFERENCE_LINE_WIDTH_PT = 0.35
SOURCE_EQUAL_LINE_WIDTH_PT = 0.65
SOURCE_LEGEND_MARKER_SIZE_PT = {
    "UCT_Prague_2024": 4.2,
    "OEDI_8567": 3.7,
    "CharlesU_2024": 4.8,
}
ZERO_REFERENCE_LABEL = "zero difference"
PANEL_B_ZERO_LABEL_Y_AXES = 0.958
PANEL_C_ZERO_LABEL_Y_AXES = 0.958
PANEL_GRID_BOUNDS = (0.072, 0.987, 0.925, 0.220)
PANEL_GRID_WIDTH_RATIOS = (1.0, 1.0, 1.0)
PANEL_GRID_WSPACE = 0.18
COMMON_LEGEND_ANCHOR = (0.5, 0.075)
FIGURE_HEIGHT_MM = 108.0


def _line_label_bbox() -> dict[str, object]:
    return {
        "boxstyle": "round,pad=0.18",
        "facecolor": C["white"],
        "edgecolor": "#AEB3B7",
        "linewidth": 0.35,
        "alpha": 0.89,
    }


def _panel_index(ax, label: str) -> None:
    ax.text(
        PANEL_LABEL_ANCHOR[0],
        PANEL_LABEL_ANCHOR[1],
        label,
        transform=ax.transAxes,
        ha=PANEL_LABEL_HORIZONTAL_ALIGNMENT,
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=C["ink"],
        clip_on=False,
    )


def _add_zero_reference_label(
    ax,
    *,
    y_axes: float,
    gid: str,
) -> None:
    label = ax.text(
        0.0,
        y_axes,
        ZERO_REFERENCE_LABEL,
        transform=mtransforms.blended_transform_factory(
            ax.transData,
            ax.transAxes,
        ),
        ha="center",
        va="center",
        fontsize=5.0,
        color=C["grey"],
        bbox=_line_label_bbox(),
        zorder=6,
        gid=gid,
    )


def _parse_interval(value: str) -> tuple[float, float]:
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", str(value))
    if len(numbers) != 2:
        raise ValueError(f"Cannot parse interval: {value!r}")
    return float(numbers[0]), float(numbers[1])


def _panel_a_bbox_audit(paired: pd.DataFrame) -> dict[str, object]:
    """Conservatively require disjoint outer marker boxes at final size."""
    left, right, top, bottom = PANEL_GRID_BOUNDS
    ratios = np.asarray(PANEL_GRID_WIDTH_RATIOS, dtype=float)
    n_panels = len(ratios)
    total_grid_width_pt = (
        FULL_WIDTH_MM / MM_PER_INCH * 72.0 * (right - left)
    )
    ratio_unit_pt = total_grid_width_pt / (
        ratios.sum()
        * (1.0 + (n_panels - 1) * PANEL_GRID_WSPACE / n_panels)
    )
    panel_width_pt = ratio_unit_pt * ratios[0]
    panel_height_pt = (
        FIGURE_HEIGHT_MM / MM_PER_INCH * 72.0 * (top - bottom)
    )
    lower, upper = PANEL_A_LIMITS
    log_span = np.log10(upper) - np.log10(lower)

    markers: list[dict[str, object]] = []
    for _, row in paired.iterrows():
        group = str(row["curve_group"])
        source = str(row["source"])
        if group == INFLUENTIAL:
            outer_width_pt = (
                np.sqrt(PANEL_A_INFLUENTIAL_RING_AREA_PT2) + 1.0
            )
        else:
            outer_width_pt = (
                np.sqrt(PANEL_A_SOURCE_MARKER_AREA_PT2[source])
                + PANEL_A_SOURCE_MARKER_EDGEWIDTH_PT[source]
            )
        display_dx, display_dy = PANEL_A_COLLISION_DISPLAY_OFFSETS_PT.get(
            group,
            (0.0, 0.0),
        )
        x_value = float(row["Free Tafel-ohmic fit"])
        y_value = float(row["Ridge residual"])
        markers.append({
            "group": group,
            "x_pt": (
                panel_width_pt
                * (np.log10(x_value) - np.log10(lower))
                / log_span
                + display_dx
            ),
            "y_pt": (
                panel_height_pt
                * (np.log10(y_value) - np.log10(lower))
                / log_span
                + display_dy
            ),
            "outer_width_pt": float(outer_width_pt),
        })

    overlaps: list[tuple[str, str]] = []
    clearances: list[tuple[float, str, str]] = []
    for first_index, first in enumerate(markers):
        for second in markers[first_index + 1:]:
            half_sum = (
                float(first["outer_width_pt"])
                + float(second["outer_width_pt"])
            ) / 2.0
            gap_x = abs(float(first["x_pt"]) - float(second["x_pt"])) - half_sum
            gap_y = abs(float(first["y_pt"]) - float(second["y_pt"])) - half_sum
            if gap_x < 0.0 and gap_y < 0.0:
                overlaps.append((str(first["group"]), str(second["group"])))
            clearances.append((
                max(gap_x, gap_y),
                str(first["group"]),
                str(second["group"]),
            ))
    if overlaps:
        raise AssertionError(
            f"Panel-a outer marker boxes overlap at final size: {overlaps}"
        )
    minimum, first_group, second_group = min(clearances)
    if minimum < 0.05:
        raise AssertionError(
            "Panel-a minimum outer-box clearance is below 0.05 pt: "
            f"{minimum:.6f} pt for {first_group!r} and {second_group!r}"
        )
    return {
        "overlap_count": 0,
        "minimum_clearance_pt": float(minimum),
        "minimum_clearance_pair": [first_group, second_group],
    }


def _load_registry(path: Path, group_ids: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    registry = pd.read_csv(path)
    required = (
        "curve_group", "source_id", "physical_unit_status", "cohort",
        "shared_provenance_block_id", "physical_measurement_facility_id",
        "facility_evidence_status", "evidence_tier",
    )
    missing = sorted(set(required).difference(registry.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    subset = registry.loc[registry["curve_group"].isin(group_ids),
                          list(required)].copy()
    for col in required[1:]:
        if (subset.groupby("curve_group")[col].nunique(dropna=False) > 1).any():
            raise AssertionError(f"Registry {col} differs within a configuration group")
    subset = subset.drop_duplicates("curve_group")
    if set(subset["curve_group"]) != group_ids:
        raise AssertionError("Registry does not cover every Figure 4 group")
    return subset


def _load_inputs(input_root: Path, registry_path: Path,
                 main_contract_path: Path, weighting_path: Path):
    paired, paired_path = read_csv(input_root, "fig4a_primary_distribution.csv", (
        "curve_group", "Ridge residual", "Free Tafel-ohmic fit",
        "TOfit_group_median_mV", "TOfit_observed_maximum_mV",
        "tested_estimand_note",
    ))
    difference, difference_path = read_csv(input_root, "fig4b_paired_diff.csv", (
        "curve_group", "TOFit_minus_ridge_mV", "mean_gap_mV", "p_holm_F0",
        "most_influential_group", "p_holm_without_most_influential_group",
        "loo_other17_min", "loo_other17_max", "loo_status",
    ))
    per_source, per_source_path = read_csv(input_root, "fig4c_per_source.csv", (
        "source", "n_groups", "ridge_median", "comp_median", "diff_median",
        "aggregation",
    ))
    registry = _load_registry(registry_path, set(paired["curve_group"]))
    if not main_contract_path.is_file():
        raise FileNotFoundError(main_contract_path)
    contract = pd.read_csv(main_contract_path)
    required_contract = {
        "contrast_block", "estimator_arm", "group_median_RMSE_mV",
        "paired_mean_effect_vs_ridge_mV",
        "descriptive_group_resampling_interval_mV", "p_holm_F0",
        "win_fraction_vs_ridge", "largest_group_error_mV", "evidence_tier",
        "heldout_support", "analysis_unit", "interval_definition",
    }
    missing = sorted(required_contract.difference(contract.columns))
    if missing:
        raise ValueError(f"{main_contract_path.name}: missing columns: {missing}")
    focal = contract.loc[contract["estimator_arm"].str.startswith("TO-Fit")].copy()
    if len(focal) != 1:
        raise AssertionError("Expected one TO-Fit row in Main Table 1B contract")
    if not weighting_path.is_file():
        raise FileNotFoundError(weighting_path)
    weighting = pd.read_csv(weighting_path)
    required_weighting = {
        "stratum", "regime", "n_groups", "n_sources",
        "group_weighted_diff_median_mV", "mean_of_source_medians_mV",
        "median_of_source_medians_mV", "family_id", "label",
    }
    missing = sorted(required_weighting.difference(weighting.columns))
    if missing:
        raise ValueError(f"{weighting_path.name}: missing columns: {missing}")
    source_equal = weighting.loc[
        weighting["stratum"].eq("T1_primary_dev_PEM")
        & weighting["regime"].eq("fewshot_K3")
    ].copy()
    if len(source_equal) != 1:
        raise AssertionError("Expected one T1/fewshot-K3 source-weighting row")
    return paired, difference, per_source, registry, focal, source_equal, (
        paired_path, difference_path, per_source_path, registry_path,
        main_contract_path, weighting_path,
    )


def _validate(paired: pd.DataFrame, difference: pd.DataFrame,
              per_source: pd.DataFrame, registry: pd.DataFrame,
              focal: pd.DataFrame, source_equal: pd.DataFrame) -> dict[str, object]:
    if len(paired) != 18 or paired["curve_group"].duplicated().any():
        raise AssertionError("Figure 4 requires 18 unique configuration groups")
    if set(paired["curve_group"]) != set(difference["curve_group"]):
        raise AssertionError("Figure 4a and 4b configuration-group sets differ")
    if set(paired["curve_group"]) != set(registry["curve_group"]):
        raise AssertionError("Figure 4 registry group set differs")
    if set(registry["source_id"]) != set(SOURCE_STYLE):
        raise AssertionError(
            f"Unexpected source mapping: {set(registry['source_id'])}"
        )
    require_finite(paired, (
        "Ridge residual", "Free Tafel-ohmic fit", "TOfit_group_median_mV",
        "TOfit_observed_maximum_mV"), label="fig4a_primary_distribution.csv")
    require_finite(difference, (
        "TOFit_minus_ridge_mV", "mean_gap_mV", "p_holm_F0",
        "p_holm_without_most_influential_group", "loo_other17_min",
        "loo_other17_max"), label="fig4b_paired_diff.csv")
    require_finite(per_source, (
        "n_groups", "ridge_median", "comp_median", "diff_median"),
        label="fig4c_per_source.csv")

    merged = paired.merge(difference[["curve_group", "TOFit_minus_ridge_mV"]],
                          on="curve_group", validate="one_to_one")
    identity = merged["Free Tafel-ohmic fit"] - merged["Ridge residual"]
    if not np.allclose(identity, merged["TOFit_minus_ridge_mV"], atol=1e-12, rtol=0):
        raise AssertionError("Paired difference identity failed")

    ridge_median = float(paired["Ridge residual"].median())
    target_median = float(paired["Free Tafel-ohmic fit"].median())
    target_max = float(paired["Free Tafel-ohmic fit"].max())
    mean_effect = float(difference["mean_gap_mV"].drop_duplicates().item())
    raw_mean_effect = float(identity.mean())
    p_holm = float(difference["p_holm_F0"].drop_duplicates().item())
    win_count = int((difference["TOFit_minus_ridge_mV"] < 0).sum())
    if not np.isclose(ridge_median, 8.00575, atol=5e-5, rtol=0):
        raise AssertionError("Locked ridge median changed")
    if not np.isclose(target_median, 2.23275, atol=5e-5, rtol=0):
        raise AssertionError("Locked target-only median changed")
    if not np.isclose(target_max, 114.534, atol=1e-12, rtol=0):
        raise AssertionError("Locked target-only maximum changed")
    if paired.loc[paired["Free Tafel-ohmic fit"].idxmax(), "curve_group"] != INFLUENTIAL:
        raise AssertionError("Target-only maximum is no longer the Ir/TiN group")
    if not set(PANEL_A_COLLISION_GROUPS).issubset(set(paired["curve_group"])):
        raise AssertionError("Registered panel-a collision groups changed")
    if not np.isclose(mean_effect, -9.1317, atol=1e-12, rtol=0):
        raise AssertionError("Locked paired mean effect changed")
    if not np.isclose(raw_mean_effect, mean_effect, atol=5e-5, rtol=0):
        raise AssertionError(
            f"Raw paired mean {raw_mean_effect} != reported mean {mean_effect}"
        )
    if not np.isclose(p_holm, 0.51412964, atol=1e-12, rtol=0):
        raise AssertionError("Holm-adjusted sign-flip sensitivity value changed")
    if win_count != 14:
        raise AssertionError(f"Expected 14/18 groups to favour target-only, got {win_count}/18")

    row = focal.iloc[0]
    interval_lo, interval_hi = _parse_interval(
        row["descriptive_group_resampling_interval_mV"])
    contract_values = {
        "median": float(row["group_median_RMSE_mV"]),
        "mean": float(row["paired_mean_effect_vs_ridge_mV"]),
        "p": float(row["p_holm_F0"]),
        "win": float(row["win_fraction_vs_ridge"]),
        "largest": float(row["largest_group_error_mV"]),
    }
    expected = {
        "median": 2.233, "mean": -9.1317, "p": 0.51412964,
        "win": 0.778, "largest": 114.534,
    }
    for key, value in expected.items():
        if not np.isclose(contract_values[key], value, atol=5e-4, rtol=0):
            raise AssertionError(f"Main Table 1B {key} changed: {contract_values[key]}")
    if not np.allclose([interval_lo, interval_hi], [-19.15, 3.00],
                       atol=1e-12, rtol=0):
        raise AssertionError("Main Table 1B paired-mean interval changed")
    if round(contract_values["win"] * 18) != win_count:
        raise AssertionError("Win fraction is not bound to the 14/18 raw count")

    source_counts = registry.groupby("source_id").size().to_dict()
    panel_counts = dict(zip(per_source["source"], per_source["n_groups"].astype(int)))
    if source_counts != panel_counts:
        raise AssertionError(f"Source counts differ: {source_counts} vs {panel_counts}")
    group_sources = (
        registry[["curve_group", "source_id"]]
        .drop_duplicates()
        .rename(columns={"source_id": "source"})
    )
    if group_sources["curve_group"].duplicated().any():
        raise AssertionError("Registry source is not unique within configuration group")
    raw_source = (
        merged[["curve_group", "Ridge residual", "Free Tafel-ohmic fit",
                "TOFit_minus_ridge_mV"]]
        .merge(group_sources, on="curve_group", validate="one_to_one")
        .groupby("source")[["Ridge residual", "Free Tafel-ohmic fit",
                            "TOFit_minus_ridge_mV"]]
        .median()
    )
    panel_source = per_source.set_index("source")
    for source in sorted(source_counts):
        raw_values = raw_source.loc[source].to_numpy(dtype=float)
        panel_values = panel_source.loc[source, [
            "ridge_median", "comp_median", "diff_median"
        ]].to_numpy(dtype=float)
        if not np.allclose(raw_values, panel_values, atol=5e-4, rtol=0):
            raise AssertionError(
                f"{source} raw source medians {raw_values} != panel {panel_values}"
            )
    source_mean = float(per_source["diff_median"].mean())
    source_median = float(per_source["diff_median"].median())
    weighted = source_equal.iloc[0]
    if not np.isclose(source_mean, float(weighted["mean_of_source_medians_mV"]),
                      atol=0.005, rtol=0):
        raise AssertionError("Source-equal mean does not reproduce per-source medians")
    if not np.isclose(source_median, float(weighted["median_of_source_medians_mV"]),
                      atol=0.005, rtol=0):
        raise AssertionError("Median of source medians does not reproduce")
    if int(weighted["n_groups"]) != 18 or int(weighted["n_sources"]) != 3:
        raise AssertionError("Source-equal cohort size changed")
    panel_a_bbox_audit = _panel_a_bbox_audit(
        paired.merge(group_sources, on="curve_group", validate="one_to_one")
    )

    return {
        "paired_configuration_groups": 18,
        "source_group_counts": source_counts,
        "shared_provenance_blocks": int(
            registry["shared_provenance_block_id"].nunique()
        ),
        "physical_measurement_laboratory_count_reported": False,
        "ridge_group_median_mV": ridge_median,
        "target_only_group_median_mV": target_median,
        "target_only_observed_maximum_mV": target_max,
        "paired_mean_difference_mV": mean_effect,
        "raw_recomputed_paired_mean_difference_mV": raw_mean_effect,
        "paired_mean_descriptive_interval_mV": [interval_lo, interval_hi],
        "win_count_target_only": win_count,
        "win_denominator": 18,
        "all_group_holm_adjusted_p": p_holm,
        "source_equal_mean_of_source_medians_mV": float(
            weighted["mean_of_source_medians_mV"]),
        "raw_recomputed_source_median_differences_mV": {
            source: round(float(raw_source.loc[source, "TOFit_minus_ridge_mV"]), 3)
            for source in sorted(raw_source.index)
        },
        "median_of_source_medians_mV": float(
            weighted["median_of_source_medians_mV"]),
        "robustness_location": (
            "Extended Data: configuration-group deletion, source LOSO and "
            "shared-provenance-block deletion; physical measurement-laboratory "
            "LOO is not estimable"),
        "interval_interpretation": row["interval_definition"],
        "evidence_tier": row["evidence_tier"],
        "scoring_support": row["heldout_support"],
        "panel_titles_rendered": False,
        "panel_labels": ["a", "b", "c"],
        "panel_label_anchor_axes": list(PANEL_LABEL_ANCHOR),
        "panel_label_horizontal_alignment": PANEL_LABEL_HORIZONTAL_ALIGNMENT,
        "source_marker_styles": SOURCE_STYLE,
        "source_legend_marker_sizes_pt": SOURCE_LEGEND_MARKER_SIZE_PT,
        "panel_a_source_marker_area_pt2": PANEL_A_SOURCE_MARKER_AREA_PT2,
        "panel_a_source_marker_edgewidth_pt": (
            PANEL_A_SOURCE_MARKER_EDGEWIDTH_PT
        ),
        "panel_a_all_oedi_markers_same_size": True,
        "panel_a_uct_oedi_optically_matched": True,
        "panel_a_collision_groups": list(PANEL_A_COLLISION_GROUPS),
        "panel_a_collision_display_offsets_pt": (
            PANEL_A_COLLISION_DISPLAY_OFFSETS_PT
        ),
        "panel_a_collision_offsets_are_display_only": True,
        "panel_a_collision_numerical_coordinates_changed": False,
        "panel_a_marker_bbox_overlap_count": (
            panel_a_bbox_audit["overlap_count"]
        ),
        "panel_a_marker_bbox_minimum_clearance_pt": (
            panel_a_bbox_audit["minimum_clearance_pt"]
        ),
        "panel_a_marker_bbox_minimum_clearance_pair": (
            panel_a_bbox_audit["minimum_clearance_pair"]
        ),
        "panel_a_influential_marker_area_pt2": (
            PANEL_A_INFLUENTIAL_MARKER_AREA_PT2
        ),
        "panel_a_influential_ring_area_pt2": (
            PANEL_A_INFLUENTIAL_RING_AREA_PT2
        ),
        "panel_a_ylabel_labelpad_pt": PANEL_A_YLABEL_PAD_PT,
        "panel_a_equality_line_label": "equal RMSE",
        "panel_a_equality_label_anchor_axes": list(
            PANEL_A_EQUALITY_LABEL_AXES
        ),
        "panel_a_equality_label_rotation_deg": 0.0,
        "panel_a_equality_label_boxed": True,
        "panel_a_influential_annotation": (
            "Ir/TiN; 114.5 mV (target-only)"
        ),
        "panel_a_influential_text_anchor_axes": list(
            PANEL_A_INFLUENTIAL_TEXT_AXES
        ),
        "panel_b_summary_line_count": 4,
        "panel_b_summary_anchor_axes": list(PANEL_B_SUMMARY_ANCHOR),
        "panel_b_summary_fields": [
            "paired mean",
            "descriptive interval",
            "14/18 direction",
            "Holm-adjusted sensitivity P",
        ],
        "panel_b_influential_annotation": (
            "Ir/TiN influential case; delta RMSE +70.1 mV"
        ),
        "panel_b_influential_text_offset_pt": list(
            PANEL_B_INFLUENTIAL_TEXT_OFFSET_PT
        ),
        "panel_b_influential_text_relpos": list(
            PANEL_B_INFLUENTIAL_TEXT_RELPOS
        ),
        "panel_b_influential_encoding_matches_panel_a": True,
        "panel_b_paired_mean_marker_color": C["ink"],
        "panel_b_paired_mean_marker_fill": C["white"],
        "panel_b_paired_mean_matches_source_equal_encoding": False,
        "panel_b_y_limits": list(PANEL_B_Y_LIMITS),
        "panel_b_zero_reference_linewidth_pt": REFERENCE_LINE_WIDTH_PT,
        "panel_b_zero_reference_label": ZERO_REFERENCE_LABEL,
        "panel_b_zero_reference_label_data_x": 0.0,
        "panel_b_zero_reference_label_y_axes": PANEL_B_ZERO_LABEL_Y_AXES,
        "panel_b_zero_reference_label_boxed": True,
        "panel_b_structural_separator_rendered": True,
        "panel_b_structural_separator_y": PANEL_B_SEPARATOR_Y,
        "panel_b_structural_separator_label": "paired mean below",
        "panel_b_structural_separator_label_boxed": True,
        "panel_c_source_labels_inside_axes": True,
        "panel_c_internal_label_x_axes": PANEL_C_INTERNAL_LABEL_X_AXES,
        "panel_c_internal_label_dy": PANEL_C_INTERNAL_LABEL_DY,
        "panel_c_zero_reference_linewidth_pt": REFERENCE_LINE_WIDTH_PT,
        "panel_c_source_equal_line_extent_axes": [0.0, 1.0],
        "panel_c_source_equal_linewidth_pt": SOURCE_EQUAL_LINE_WIDTH_PT,
        "panel_c_source_equal_color": C["ink"],
        "panel_c_source_equal_label_y_axes": (
            PANEL_C_SOURCE_EQUAL_LABEL_Y_AXES
        ),
        "panel_c_source_equal_annotation_on_reference": True,
        "panel_c_source_equal_annotation_boxed": True,
        "panel_c_zero_reference_label": ZERO_REFERENCE_LABEL,
        "panel_c_zero_reference_label_data_x": 0.0,
        "panel_c_zero_reference_label_y_axes": PANEL_C_ZERO_LABEL_Y_AXES,
        "panel_c_zero_reference_label_boxed": True,
        "panel_c_floating_sign_note_rendered": False,
        "panel_c_sign_definition_location": "x-axis label",
        "panel_grid_bounds_figure": list(PANEL_GRID_BOUNDS),
        "panel_grid_width_ratios": list(PANEL_GRID_WIDTH_RATIOS),
        "panel_grid_wspace": PANEL_GRID_WSPACE,
        "common_legend_anchor_figure": list(COMMON_LEGEND_ANCHOR),
    }


def _source_map(paired: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    source_map = registry[["curve_group", "source_id"]].rename(
        columns={"source_id": "source"}
    )
    return paired.merge(source_map, on="curve_group", validate="one_to_one")


def _draw_paired(ax, paired: pd.DataFrame) -> None:
    clean_axis(ax)
    _panel_index(ax, "a")
    limits = PANEL_A_LIMITS
    ax.plot(limits, limits, color="#9DA3A8", lw=0.75, ls=(0, (4, 3)), zorder=0)
    for source in SOURCE_ORDER:
        style = SOURCE_STYLE[source]
        rows = paired.loc[(paired["source"] == source)
                          & (paired["curve_group"] != INFLUENTIAL)]
        collision = rows["curve_group"].isin(PANEL_A_COLLISION_GROUPS)
        regular_rows = rows.loc[~collision]
        source_marks = ax.scatter(
            regular_rows["Free Tafel-ohmic fit"],
            regular_rows["Ridge residual"],
            s=PANEL_A_SOURCE_MARKER_AREA_PT2[source],
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor=C["white"],
            linewidths=PANEL_A_SOURCE_MARKER_EDGEWIDTH_PT[source],
            zorder=3,
        )
        source_marks.set_gid(f"panel-a-{source}-markers")
        collision_rows = rows.loc[collision].set_index("curve_group")
        for collision_index, group in enumerate(
            PANEL_A_COLLISION_GROUPS,
            start=1,
        ):
            if group not in collision_rows.index:
                continue
            collision_row = collision_rows.loc[group]
            collision_mark = ax.scatter(
                collision_row["Free Tafel-ohmic fit"],
                collision_row["Ridge residual"],
                s=PANEL_A_SOURCE_MARKER_AREA_PT2[source],
                marker=style["marker"],
                facecolor=style["color"],
                edgecolor=C["white"],
                linewidths=PANEL_A_SOURCE_MARKER_EDGEWIDTH_PT[source],
                zorder=4,
            )
            display_x_offset, display_y_offset = (
                PANEL_A_COLLISION_DISPLAY_OFFSETS_PT[group]
            )
            collision_mark.set_offset_transform(
                ax.transData
                + mtransforms.ScaledTranslation(
                    display_x_offset / 72.0,
                    display_y_offset / 72.0,
                    ax.figure.dpi_scale_trans,
                )
            )
            collision_mark.set_gid(
                f"panel-a-collision-marker-{collision_index}"
            )
    row = paired.set_index("curve_group").loc[INFLUENTIAL]
    style = SOURCE_STYLE[row["source"]]
    influential_mark = ax.scatter(
        row["Free Tafel-ohmic fit"],
        row["Ridge residual"],
        s=PANEL_A_INFLUENTIAL_MARKER_AREA_PT2,
        marker=style["marker"],
        facecolor=style["color"],
        edgecolor=C["white"],
        linewidth=0.4,
        zorder=4,
    )
    influential_mark.set_gid("panel-a-influential-source-marker")
    influential_ring = ax.scatter(
        row["Free Tafel-ohmic fit"],
        row["Ridge residual"],
        s=PANEL_A_INFLUENTIAL_RING_AREA_PT2,
        marker="o",
        facecolor="none",
        edgecolor=C["vermillion"],
        linewidth=1.0,
        zorder=5,
    )
    influential_ring.set_gid("panel-a-influential-ring")
    influential_note = ax.annotate(
        "Ir/TiN\n114.5 mV (target-only)",
        xy=(row["Free Tafel-ohmic fit"], row["Ridge residual"]),
        xytext=PANEL_A_INFLUENTIAL_TEXT_AXES,
        textcoords=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.0,
        color=C["vermillion"],
        linespacing=1.05,
        bbox={
            "facecolor": C["white"],
            "edgecolor": "none",
            "alpha": 0.96,
            "pad": 0.45,
        },
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.55,
            "color": C["vermillion"],
            "shrinkA": 1.5,
            "shrinkB": 5.0,
            "relpos": (0.92, 1.0),
        },
    )
    influential_note.set_gid("panel-a-influential-annotation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xticks([0.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_yticks([0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("Target-only RMSE (mV)")
    ax.set_ylabel(
        "Ridge-residual RMSE (mV)",
        labelpad=PANEL_A_YLABEL_PAD_PT,
    )
    ax.text(0.05, 0.95, "medians: target-only 2.233 mV\nridge 8.006 mV",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.1,
            color=C["grey"])
    equality_label = ax.text(
        *PANEL_A_EQUALITY_LABEL_AXES,
        "equal RMSE",
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=0,
        fontsize=5.0,
        color=C["grey"],
        bbox=_line_label_bbox(),
        zorder=6,
        gid="panel-a-equality-label",
    )


def _ordered_data(difference: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    source_map = registry[["curve_group", "source_id"]].rename(
        columns={"source_id": "source"}
    )
    return difference.merge(
        source_map, on="curve_group", validate="one_to_one"
    ).sort_values("TOFit_minus_ridge_mV").reset_index(drop=True)


def _draw_differences(ax, ordered: pd.DataFrame,
                      interval: tuple[float, float]) -> None:
    clean_axis(ax)
    _panel_index(ax, "b")
    y = np.arange(len(ordered))
    values = ordered["TOFit_minus_ridge_mV"].to_numpy(float)
    ax.hlines(y, 0, values, color="#C7CBCF", lw=0.6, zorder=0)
    for source in SOURCE_ORDER:
        style = SOURCE_STYLE[source]
        rows = ordered.loc[(ordered["source"] == source)
                           & (ordered["curve_group"] != INFLUENTIAL)]
        ax.scatter(
            rows["TOFit_minus_ridge_mV"],
            rows.index,
            s=15,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor=C["white"],
            linewidth=0.4,
            zorder=3,
        )
    inf_i = int(ordered.index[ordered["curve_group"] == INFLUENTIAL][0])
    inf_x = float(ordered.loc[inf_i, "TOFit_minus_ridge_mV"])
    influential_mark = ax.scatter(
        inf_x,
        inf_i,
        s=18,
        marker=SOURCE_STYLE["CharlesU_2024"]["marker"],
        facecolor=SOURCE_STYLE["CharlesU_2024"]["color"],
        edgecolor=C["white"],
        linewidth=0.45,
        zorder=4,
    )
    influential_mark.set_gid("panel-b-influential-source-marker")
    influential_ring = ax.scatter(
        inf_x,
        inf_i,
        s=55,
        marker="o",
        facecolor="none",
        edgecolor=C["vermillion"],
        linewidth=1.0,
        zorder=5,
    )
    influential_ring.set_gid("panel-b-influential-ring")
    influential_note = ax.annotate(
        "Ir/TiN influential case\n$\\Delta$RMSE +70.1 mV",
        xy=(inf_x, inf_i),
        xytext=PANEL_B_INFLUENTIAL_TEXT_OFFSET_PT,
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=5.0,
        color=C["vermillion"],
        linespacing=1.05,
        bbox={
            "facecolor": C["white"],
            "edgecolor": "none",
            "alpha": 0.96,
            "pad": 0.35,
        },
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.5,
            "color": C["vermillion"],
            "shrinkA": 1.5,
            "shrinkB": 4.0,
            "relpos": PANEL_B_INFLUENTIAL_TEXT_RELPOS,
        },
    )
    influential_note.set_gid("panel-b-influential-annotation")
    mean = float(ordered["mean_gap_mV"].iloc[0])
    lo, hi = interval
    summary_y = -1.45
    paired_summary = ax.errorbar(
        mean,
        summary_y,
        xerr=np.asarray([[mean - lo], [hi - mean]]),
        fmt="D",
        ms=4.4,
        mfc=C["white"],
        mec=C["ink"],
        mew=0.8,
        ecolor=C["ink"],
        elinewidth=0.9,
        capsize=2.2,
        zorder=4,
    )
    paired_summary.lines[0].set_gid("panel-b-paired-mean-summary")
    summary_note = ax.text(
        *PANEL_B_SUMMARY_ANCHOR,
        r"mean $\Delta=-9.13$ mV" "\n"
        r"interval [$-19.15$, $3.00$] mV" "\n"
        r"14/18 favour target-only" "\n"
        r"$P_{\rm Holm}=0.514$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.0,
        color=C["grey"],
        linespacing=0.94,
        gid="panel-b-summary-text",
        bbox={
            "facecolor": C["white"],
            "edgecolor": "none",
            "alpha": 0.96,
            "pad": 0.15,
        },
    )
    structural_separator = ax.axhline(
        PANEL_B_SEPARATOR_Y,
        color="#AEB3B7",
        lw=0.55,
        ls=(0, (1.6, 2.0)),
        zorder=0,
    )
    structural_separator.set_gid("panel-b-structural-separator")
    separator_label = ax.text(
        PANEL_B_SEPARATOR_LABEL_AXES_X,
        PANEL_B_SEPARATOR_Y,
        "paired mean below",
        transform=mtransforms.blended_transform_factory(
            ax.transAxes,
            ax.transData,
        ),
        ha="center",
        va="center",
        fontsize=5.0,
        color=C["grey"],
        bbox=_line_label_bbox(),
        zorder=5,
        gid="panel-b-structural-separator-label",
    )
    zero_reference = ax.axvline(
        0,
        color=C["ink"],
        lw=REFERENCE_LINE_WIDTH_PT,
        alpha=0.82,
        zorder=1,
    )
    zero_reference.set_gid("panel-b-zero-reference")
    ax.set_xlim(-48, 78)
    ax.set_ylim(*PANEL_B_Y_LIMITS)
    ax.set_yticks([])
    ax.set_xlabel(r"$\Delta$RMSE: target-only $-$ ridge (mV)")
    _add_zero_reference_label(
        ax,
        y_axes=PANEL_B_ZERO_LABEL_Y_AXES,
        gid="panel-b-zero-reference-label",
    )


def _draw_sources(ax, per_source: pd.DataFrame, source_equal: float) -> None:
    clean_axis(ax)
    _panel_index(ax, "c")
    ordered_names = ("UCT_Prague_2024", "OEDI_8567", "CharlesU_2024")
    rows = per_source.set_index("source").loc[list(ordered_names)].reset_index()
    y = np.asarray([2, 1, 0], dtype=float)
    for yi, (_, row) in zip(y, rows.iterrows()):
        style = SOURCE_STYLE[row["source"]]
        ax.hlines(yi, 0, float(row["diff_median"]), color="#C7CBCF", lw=0.65)
        ax.scatter(float(row["diff_median"]), yi, s=24, marker=style["marker"],
                   facecolor=style["color"], edgecolor=C["white"], linewidth=0.45,
                   zorder=3)
    zero_reference = ax.axvline(
        0,
        color=C["ink"],
        lw=REFERENCE_LINE_WIDTH_PT,
        alpha=0.82,
    )
    zero_reference.set_gid("panel-c-zero-reference")
    source_equal_reference = ax.axvline(
        source_equal,
        ymin=0.0,
        ymax=1.0,
        color=C["ink"],
        lw=SOURCE_EQUAL_LINE_WIDTH_PT,
        ls=(0, (4, 3)),
        zorder=1,
    )
    source_equal_reference.set_gid("panel-c-source-equal-reference")
    source_equal_mark = ax.scatter(
        source_equal,
        -0.75,
        marker="D",
        s=29,
        facecolor=C["ink"],
        edgecolor=C["white"],
        linewidth=0.5,
        zorder=4,
    )
    source_equal_mark.set_gid("panel-c-source-equal-summary")
    labels = [
        f"{SOURCE_STYLE[row['source']]['label']} ($n$={int(row['n_groups'])})"
        for _, row in rows.iterrows()
    ]
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0)
    for index, (yi, label) in enumerate(zip(y, labels), start=1):
        source_label = ax.text(
            PANEL_C_INTERNAL_LABEL_X_AXES,
            yi + PANEL_C_INTERNAL_LABEL_DY,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=5.2,
            color=C["ink"],
            gid=f"panel-c-source-label-{index}",
        )
    source_equal_note = ax.text(
        source_equal,
        PANEL_C_SOURCE_EQUAL_LABEL_Y_AXES,
        "source-equal mean of\nsource medians: $-11.0$ mV",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=5.0,
        color=C["ink"],
        linespacing=0.95,
        bbox=_line_label_bbox(),
        zorder=5,
        gid="panel-c-source-equal-annotation",
    )
    ax.set_xlim(-36, 8)
    ax.set_ylim(-1.65, 2.55)
    ax.set_xlabel(
        r"Median $\Delta$RMSE: target-only $-$ ridge (mV)"
    )
    _add_zero_reference_label(
        ax,
        y_axes=PANEL_C_ZERO_LABEL_Y_AXES,
        gid="panel-c-zero-reference-label",
    )


def _build_figure(paired: pd.DataFrame, difference: pd.DataFrame,
                  registry: pd.DataFrame, per_source: pd.DataFrame,
                  interval: tuple[float, float], source_equal: float):
    fig = make_figure(FIGURE_HEIGHT_MM)
    left, right, top, bottom = PANEL_GRID_BOUNDS
    gs = fig.add_gridspec(
        1,
        3,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        width_ratios=PANEL_GRID_WIDTH_RATIOS,
        wspace=PANEL_GRID_WSPACE,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    paired_source = _source_map(paired, registry)
    ordered = _ordered_data(difference, registry)
    _draw_paired(ax_a, paired_source)
    _draw_differences(ax_b, ordered, interval)
    _draw_sources(ax_c, per_source, source_equal)
    handles = [
        Line2D(
            [],
            [],
            marker=SOURCE_STYLE[source]["marker"],
            ls="none",
            ms=SOURCE_LEGEND_MARKER_SIZE_PT[source],
            mfc=SOURCE_STYLE[source]["color"],
            mec=C["white"],
            mew=0.45,
            label=SOURCE_STYLE[source]["label"],
        )
        for source in SOURCE_ORDER
    ]
    handles.extend([
        Line2D([], [], marker="o", ls="none", ms=6.6, mfc="none",
               mec=C["vermillion"], mew=1.0, label="influential configuration"),
        Line2D([], [], marker="D", ls="none", ms=4.3, mfc=C["ink"],
               mec=C["white"], mew=0.45, label="source-equal summary"),
    ])
    common_legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=COMMON_LEGEND_ANCHOR,
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    common_legend.set_gid("figure4-common-legend")
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build Main Figure 4")
    parser.add_argument(
        "--registry", type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv",
        help="Experimental-unit registry used for source and provenance mapping",
    )
    parser.add_argument(
        "--main-contract", type=Path,
        default=ROOT / "analysis" / "tables"
        / "main_table_1B_confirmatory.csv",
        help="Fixed Main Table 1B contract for median/interval/win/max binding",
    )
    parser.add_argument(
        "--source-weighting", type=Path,
        default=ROOT / "analysis" / "tables"
        / "SI_table_S4_source_weighted.csv",
        help="Registered source-equal summary",
    )
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    registry_path = args.registry.resolve()
    contract_path = args.main_contract.resolve()
    weighting_path = args.source_weighting.resolve()
    paired, difference, per_source, registry, focal, source_equal, paths = _load_inputs(
        input_root, registry_path, contract_path, weighting_path)
    assertions = _validate(
        paired, difference, per_source, registry, focal, source_equal)
    if args.check_only:
        print(f"{STEM}: 18 paired groups, 14/18 wins and three source medians "
              "verified; robustness reserved for Extended Data; no files written")
        return

    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    sensitivity_status = (
        "complete-enumeration sensitivity calculation under hypothetical "
        "group-level sign invariance; not exact inference and no inferential ranking"
    )
    paired_out = paired.loc[:, [
        "curve_group", "Ridge residual", "Free Tafel-ohmic fit",
        "panel_a_statistic_class", "TOfit_group_median_mV",
        "TOfit_observed_maximum_mV",
    ]].copy()
    paired_out["estimand_note"] = (
        "the sign-flip sensitivity value attaches to the MEAN of the 18 paired "
        "group-median differences, not to this median or observed maximum"
    )
    paired_out["statistical_status"] = sensitivity_status
    difference_out = difference.loc[:, [
        "curve_group", "TOFit_minus_ridge_mV", "mean_gap_mV", "p_holm_F0",
        "most_influential_group", "p_holm_without_most_influential_group",
        "loo_other17_min", "loo_other17_max", "loo_status",
    ]].copy()
    difference_out["family_status"] = (
        "F0 complete-enumeration sensitivity; Holm over 24 comparators"
    )
    difference_out["sensitivity_note"] = sensitivity_status
    difference_out["deletion_status"] = (
        "post-hoc exploratory influence scan; uncorrected across 18 deletions; "
        "not evidence of a difference"
    )
    focal_out = focal.loc[:, [
        "estimator_arm", "group_median_RMSE_mV",
        "paired_mean_effect_vs_ridge_mV",
        "descriptive_group_resampling_interval_mV", "p_holm_F0",
        "win_fraction_vs_ridge", "largest_group_error_mV", "evidence_tier",
        "anchor_rule", "heldout_support", "analysis_unit",
        "interval_definition",
    ]].copy()
    focal_out["contrast_block"] = "primary canonical three-anchor comparison"
    focal_out["sensitivity_status"] = sensitivity_status
    focal_out["single_group_influence_status"] = (
        "14/18 groups favour target-only; selected deletion is post-hoc and "
        "uncorrected; no inferential ranking or equivalence claim"
    )
    focal_out["estimand_note"] = (
        "medians and largest observed group error are descriptive; p_holm_F0 "
        "attaches only to the paired mean as a sensitivity value"
    )
    focal_out["interpretation"] = (
        "retrospective benchmark values; no confirmatory or exact-inferential status"
    )
    write_source_data([
        ("a", paths[0], paired_out),
        ("b", paths[1], difference_out),
        ("c", paths[2], per_source),
        ("source mapping", paths[3], registry),
        ("primary contrast contract", paths[4], focal_out),
        ("source-equal contract", paths[5], source_equal),
    ], source_data_path)
    focal_row = focal.iloc[0]
    interval = _parse_interval(focal_row["descriptive_group_resampling_interval_mV"])
    source_equal_value = float(source_equal.iloc[0]["mean_of_source_medians_mV"])
    fig = _build_figure(paired, difference, registry, per_source,
                        interval, source_equal_value)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig, stem=STEM, output_dir=output_dir, source_inputs=paths,
        source_data_path=source_data_path, script_path=Path(__file__),
        assertions=assertions,
    )
    print("\n".join(f"{key}: {value}" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
