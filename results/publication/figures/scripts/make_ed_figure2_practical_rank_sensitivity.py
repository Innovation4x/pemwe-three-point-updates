"""Build a vector-first Extended Data audit of practical-rank sensitivity.

The figure distinguishes genuinely evaluated axes from conditions for which no
matched OEDI sensitivity artifact exists.  It never converts an absent sweep
into a numerical result.  Quantitative panels consume only repository JSON
artifacts; unplotted scope boundaries remain explicit in the caption and
Source Data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from figure_common import (
    C,
    ROOT,
    clean_axis,
    make_figure,
    observed_min_font,
    save_bundle,
)
from public_provenance import (
    assert_public_provenance,
    neutralize_public_provenance,
    public_provenance_path,
)


STEM = "ED_Figure2_practical_rank_sensitivity"
SOURCE_DATA_NAME = f"{STEM}_source_data.csv"
SCRIPT_PATH = Path(__file__).resolve()

DEFAULT_SLOPE = ROOT / "results" / "calibration" / "alpha_bound_rank_sweep.json"
DEFAULT_SCALE = ROOT / "results" / "noise_sensitivity_sweep.json"
DEFAULT_THEORY = ROOT / "results" / "calibration" / "identifiability_theory.json"
DEFAULT_COORDINATE = ROOT / "results" / "l3_reparam.json"
DEFAULT_METRIC_AUDIT = ROOT / "results" / "calibration" / "audit_independent.json"
DEFAULT_OUTPUT = ROOT / "results" / "publication" / "figures"
SCALE_PLOT_MIN_MV = 0.42
SCALE_PLOT_MAX_MV = 25.0
CANVAS_HEIGHT_MM = 86.0


class _ForcedEvaluationLegendKey:
    """Semantic token for the forced-alpha composite legend glyph."""


class _FittedRangeLegendKey:
    """Semantic token for the fitted-baseline composite legend glyph."""


class _ForcedEvaluationLegendHandler(HandlerBase):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        x = xdescent + 0.50 * width
        y0 = ydescent + 0.08 * height
        y1 = ydescent + 0.76 * height
        stem = Line2D(
            [x, x],
            [y0, y1],
            color=C["light_grey"],
            lw=0.75,
            transform=trans,
            solid_capstyle="round",
        )
        stem.set_gid("panel-a-legend-forced-stem")
        marker = Line2D(
            [x],
            [y1],
            linestyle="none",
            marker="o",
            ms=4.2,
            mfc=C["blue"],
            mec=C["white"],
            mew=0.45,
            transform=trans,
        )
        marker.set_gid("panel-a-legend-forced-marker")
        return [stem, marker]


class _FittedRangeLegendHandler(HandlerBase):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        x0 = xdescent + 0.10 * width
        x1 = xdescent + 0.88 * width
        y = ydescent + 0.50 * height
        line = Line2D(
            [x0, x1],
            [y, y],
            color=C["grey"],
            lw=0.75,
            transform=trans,
            solid_capstyle="round",
        )
        line.set_gid("panel-a-legend-fitted-range")
        caps = Line2D(
            [x0, x0, np.nan, x1, x1],
            [y - 0.17 * height, y + 0.17 * height, np.nan,
             y - 0.17 * height, y + 0.17 * height],
            color=C["grey"],
            lw=0.65,
            transform=trans,
        )
        caps.set_gid("panel-a-legend-fitted-caps")
        diamond = Line2D(
            [x1],
            [y],
            linestyle="none",
            marker="D",
            ms=4.4,
            mfc=C["white"],
            mec=C["grey"],
            mew=0.8,
            transform=trans,
        )
        diamond.set_gid("panel-a-legend-fitted-diamond")
        return [line, caps, diamond]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _relative(path: Path) -> str:
    return public_provenance_path(path.resolve().relative_to(ROOT))


def _integer_map(mapping: dict, *, label: str) -> dict[float, int]:
    out = {float(key): int(value) for key, value in mapping.items()}
    if not out or any(value < 0 for value in out.values()):
        raise AssertionError(f"{label}: invalid count mapping")
    return dict(sorted(out.items()))


def _derive_scale_staircase(thresholds: np.ndarray) -> pd.DataFrame:
    """Construct the exact strict-threshold integer staircase."""
    thresholds = np.sort(np.asarray(thresholds, dtype=float))
    unique_thresholds = np.unique(thresholds)
    if len(thresholds) != 7:
        raise AssertionError("Expected seven group-level critical scales")
    if not (
        SCALE_PLOT_MIN_MV < unique_thresholds[0]
        and unique_thresholds[-1] < SCALE_PLOT_MAX_MV
    ):
        raise AssertionError("Scale display domain does not bracket every critical scale")
    sigma = np.concatenate(
        (
            np.array([SCALE_PLOT_MIN_MV]),
            unique_thresholds,
            np.array([SCALE_PLOT_MAX_MV]),
        )
    )
    # The criterion is strict: a group drops at its exact s3 threshold.
    counts = np.array(
        [np.count_nonzero(thresholds > value) for value in sigma], dtype=int
    )
    dropped = np.array(
        [
            np.count_nonzero(
                np.isclose(thresholds, value, rtol=0.0, atol=1e-12)
            )
            for value in sigma
        ],
        dtype=int,
    )
    roles = (
        ["display-domain start"]
        + ["critical scale"] * len(unique_thresholds)
        + ["display-domain end"]
    )
    return pd.DataFrame(
        {
            "sigma_mV": sigma,
            "n_rank3_of_7": counts,
            "groups_dropping_at_sigma": dropped,
            "step_vertex_role": roles,
        }
    )


def _load_and_validate(args: argparse.Namespace):
    paths = {
        "slope": args.slope_artifact.resolve(),
        "scale": args.scale_artifact.resolve(),
        "theory": args.theory_artifact.resolve(),
        "coordinate": args.coordinate_artifact.resolve(),
        "metric": args.metric_audit_artifact.resolve(),
    }
    slope = _read_json(paths["slope"])
    scale = _read_json(paths["scale"])
    theory = _read_json(paths["theory"])
    coordinate = _read_json(paths["coordinate"])
    metric = _read_json(paths["metric"])

    n_curves = int(slope["n_curves"])
    n_groups = int(slope["n_configuration_groups"])
    sigma_slope = float(slope["sigma_V_mV"])
    if (n_curves, n_groups, sigma_slope) != (12, 7, 5.0):
        raise AssertionError("Unexpected forced-alpha sensitivity scope")
    slope_counts = _integer_map(
        slope["rank3_group_count_by_forced_alpha"], label="forced-alpha rank counts"
    )
    slope_sv3 = {float(key): float(value) for key, value in
                 slope["group_median_sv3_mV_by_forced_alpha"].items()}
    if set(slope_counts) != set(slope_sv3):
        raise AssertionError("Forced-alpha count and singular-value grids differ")
    if any(value > n_groups for value in slope_counts.values()):
        raise AssertionError("Forced-alpha rank-3 count exceeds seven groups")
    slope_rank2_counts: dict[float, int] = {}
    slope_groups = slope["per_group"]
    if len(slope_groups) != n_groups:
        raise AssertionError("Forced-alpha artifact must contain seven group rows")
    for alpha in slope_counts:
        group_ranks = []
        for group in slope_groups:
            by_alpha = {float(key): value for key, value in group["by_forced_alpha"].items()}
            if alpha not in by_alpha:
                raise AssertionError(f"Group is missing forced alpha_a={alpha:g}")
            group_ranks.append(int(by_alpha[alpha]["eff_rank"]))
        rank3 = sum(rank == 3 for rank in group_ranks)
        rank2 = sum(rank == 2 for rank in group_ranks)
        if rank3 != slope_counts[alpha] or rank2 + rank3 != n_groups:
            raise AssertionError("Forced-alpha aggregate counts disagree with per-group ranks")
        slope_rank2_counts[alpha] = rank2
    fitted = slope["fitted_alpha_a"]
    reported_fitted_median = float(fitted["median"])
    reported_fitted_min = float(fitted["min"])
    reported_fitted_max = float(fitted["max"])
    curve_fitted_alpha = np.asarray(
        [float(row["fitted_alpha_a"]) for row in slope["per_curve"]], dtype=float
    )
    group_fitted_alpha = np.asarray(
        [float(row["fitted_alpha_a_group_median"]) for row in slope_groups],
        dtype=float,
    )
    if len(curve_fitted_alpha) != n_curves or len(group_fitted_alpha) != n_groups:
        raise AssertionError("Unexpected fitted-alpha curve/group inventory")
    fitted_alpha_curve_min = float(np.min(curve_fitted_alpha))
    fitted_alpha_curve_max = float(np.max(curve_fitted_alpha))
    fitted_alpha_group_min = float(np.min(group_fitted_alpha))
    fitted_alpha_group_median = float(np.median(group_fitted_alpha))
    fitted_alpha_group_max = float(np.max(group_fitted_alpha))
    if not (
        fitted_alpha_curve_min
        <= fitted_alpha_group_min
        <= fitted_alpha_group_median
        <= fitted_alpha_group_max
        <= fitted_alpha_curve_max + 1e-12
    ):
        raise AssertionError("Invalid fitted-alpha curve/group ranges")
    # The compact summary stored upstream is rounded to three decimals and
    # describes the seven group medians, not the 12 individual curves.
    if (
        round(fitted_alpha_group_min, 3) != reported_fitted_min
        or round(fitted_alpha_group_median, 3) != reported_fitted_median
        or round(fitted_alpha_group_max, 3) != reported_fitted_max
    ):
        raise AssertionError(
            "Reported fitted-alpha summary is not the rounded group-median range"
        )
    theory_aggregate = theory["aggregate"]
    theory_groups = theory["per_group"]
    if (int(theory_aggregate["n_curves"]),
            int(theory_aggregate["n_configuration_groups"])) != (12, 7):
        raise AssertionError("Unexpected fitted-reference theory scope")
    if len(theory_groups) != 7:
        raise AssertionError("Fitted-reference theory artifact must contain seven group rows")
    fitted_rank3_count = sum(int(row["median_eff_rank"]) == 3 for row in theory_groups)
    fitted_rank2_count = sum(int(row["median_eff_rank"]) == 2 for row in theory_groups)
    if fitted_rank3_count != 0 or fitted_rank2_count != 7:
        raise AssertionError("Expected no rank-3 OEDI group at the fitted reference and 5 mV")

    if (int(scale["n_curves"]), int(scale["n_configuration_groups"])) != (12, 7):
        raise AssertionError("Unexpected voltage-scale sensitivity scope")
    sigma_grid = [float(value) for value in scale["sigma_grid_mV"]]
    if any(np.diff(sigma_grid) <= 0):
        raise AssertionError("Voltage-scale grid must be strictly increasing")
    scale_counts: dict[float, int] = {}
    scale_rank2_counts: dict[float, int] = {}
    for sigma in sigma_grid:
        key = f"{sigma:g}"
        entry = scale["aggregate_rank_by_sigma"][key]
        scale_counts[sigma] = int(entry["n_rank3"])
        scale_rank2_counts[sigma] = int(entry["n_rank2"])
        if set(map(int, entry["ranks_present"])).difference({2, 3}):
            raise AssertionError("Voltage-scale artifact contains an unexpected group rank")
    if any(value < 0 or value > 7 for value in scale_counts.values()):
        raise AssertionError("Voltage-scale rank-3 count is outside 0--7")
    if any(scale_counts[sigma] + scale_rank2_counts[sigma] != 7 for sigma in sigma_grid):
        raise AssertionError("Voltage-scale rank counts do not total seven groups")
    scale_groups = scale["per_group"]
    if len(scale_groups) != n_groups:
        raise AssertionError("Voltage-scale artifact must contain seven group rows")
    scale_threshold_rows: list[dict[str, object]] = []
    for row in scale_groups:
        threshold = float(row["sigma_crit_rank3_mV"])
        spectrum = np.asarray(row["sv_scaled_mV_group_median"], dtype=float)
        if len(spectrum) < 3 or not np.isclose(
            threshold, spectrum[2], rtol=0.0, atol=1e-12
        ):
            raise AssertionError("Group critical scale differs from its third singular value")
        scale_threshold_rows.append(
            {
                "curve_group": str(row["curve_group"]),
                "n_replicate_curves": int(row["n_replicate_curves"]),
                "sigma_crit_rank3_mV": threshold,
            }
        )
    scale_thresholds = np.asarray(
        [float(row["sigma_crit_rank3_mV"]) for row in scale_threshold_rows],
        dtype=float,
    )
    critical_range = tuple(
        float(value) for value in scale["sigma_crit_rank3_range_mV"]
    )
    if len(critical_range) != 2 or not np.allclose(
        [np.min(scale_thresholds), np.max(scale_thresholds)],
        critical_range,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("Critical-scale range is not derived from group thresholds")
    for sigma in sigma_grid:
        strict_count = int(np.count_nonzero(scale_thresholds > sigma))
        if strict_count != scale_counts[sigma]:
            raise AssertionError(
                f"Strict group-threshold count disagrees at sigma_V={sigma:g} mV"
            )
    scale_step = _derive_scale_staircase(scale_thresholds)
    if int(np.count_nonzero(scale_thresholds > 0.85)) != 4:
        raise AssertionError("Exact staircase failed its 0.85 mV sentinel")

    inv = coordinate["A_reparam_invariance"]
    original = inv["original_coords"]
    natural = inv["natural_coords"]
    if original["eff_rank_dist"] != natural["eff_rank_dist"]:
        raise AssertionError("Same-metric coordinate check is not invariant in the artifact")
    if int(original["n_configuration_groups"]) != 18 or int(original["n_curves"]) != 23:
        raise AssertionError("Unexpected coordinate-check scope")
    if "not invariance to an arbitrary prior metric" not in str(inv["note"]):
        raise AssertionError("Coordinate artifact lost its alternative-metric limitation")

    robustness = metric["robustness"]
    metric_rows = {}
    for scale_name in ("ones", "default", "2x"):
        key = f"scale={scale_name},sigma=5mV"
        if key not in robustness:
            raise AssertionError(f"Independent metric audit is missing {key}")
        dist = {int(rank): int(count) for rank, count in robustness[key]["dist"].items()}
        metric_rows[scale_name] = dist
    metric_n = {sum(dist.values()) for dist in metric_rows.values()}
    n_metric_sources = len(metric["by_source"])
    if metric_n != {20} or n_metric_sources != 4:
        raise AssertionError("Unexpected different-scope perturbation-width audit population")

    assertions = {
        "forced_alpha_evaluated_matched_oedi": True,
        "voltage_scale_evaluated_matched_oedi": True,
        "current_window_evaluated_matched_oedi": False,
        "alternative_metric_evaluated_matched_oedi": False,
        "same_metric_coordinate_check_only": True,
        "different_scope_parameter_scale_audit_configs": 20,
        "different_scope_parameter_scale_audit_sources": 4,
        "different_scope_parameter_scale_audit_excluded_from_quantitative_panels": True,
        "different_scope_parameter_scale_audit_marker_plotted": False,
        "not_evaluated_axes_rendered_as_numeric_results": False,
        "not_evaluated_axes_rendered_as_status_cards": False,
        "unmatched_window_or_metric_visual_contract": (
            "caption and Source Data boundary only; no visual panel or inferred result"
        ),
        "oedi_sensitivity_curves": n_curves,
        "oedi_sensitivity_groups": n_groups,
        "layout_rows": 1,
        "panel_labels": ["a", "b"],
        "panel_titles_included": False,
        "forced_alpha_uses_numeric_coordinates": True,
        "forced_alpha_points_connected": False,
        "fitted_baseline_analysis_unit": "seven configuration-group medians",
        "fitted_baseline_connected_to_forced_sweep": False,
        "fitted_alpha_group_median_range": [
            round(fitted_alpha_group_min, 6),
            round(fitted_alpha_group_max, 6),
        ],
        "fitted_alpha_curve_range": [
            round(fitted_alpha_curve_min, 6),
            round(fitted_alpha_curve_max, 6),
        ],
        "voltage_scale_plot_encoding": (
            "exact strict integer post staircase plus independent coarse-grid markers"
        ),
        "voltage_scale_resolution_rule": "strict s3 > sigma_V",
        "critical_scale_range_mV": list(critical_range),
        "critical_scale_values_mV": [
            round(float(value), 6) for value in np.unique(scale_thresholds)
        ],
        "staircase_step_vertices": int(len(scale_step)),
        "scope_status_cards": False,
        "scope_panel_included": False,
        "source_data_context_rows_not_plotted": True,
        "claim_boundary_preserved_outside_figure": True,
        "panel_a_annotation_mode": args.panel_a_annotation_mode,
        "panel_a_floating_lane_headings": False,
        "panel_a_actual_symbol_key_legend": (
            args.panel_a_annotation_mode == "legend"
        ),
        "panel_a_fitted_range_directly_annotated": True,
        "panel_a_legend_common_sigma_V_mV": (
            5.0 if args.panel_a_annotation_mode == "legend" else None
        ),
        "panel_a_legend_anchor": (
            args.panel_a_legend_position
            if args.panel_a_annotation_mode == "legend"
            else None
        ),
        "panel_a_legend_top_inset_mm": (
            1.2 if args.panel_a_annotation_mode == "legend" else None
        ),
    }
    data = {
        "slope_counts": slope_counts,
        "slope_rank2_counts": slope_rank2_counts,
        "slope_sv3": slope_sv3,
        "fitted_alpha_group_median": fitted_alpha_group_median,
        "fitted_alpha_group_min": fitted_alpha_group_min,
        "fitted_alpha_group_max": fitted_alpha_group_max,
        "fitted_alpha_curve_min": fitted_alpha_curve_min,
        "fitted_alpha_curve_max": fitted_alpha_curve_max,
        "fitted_rank3_count": fitted_rank3_count,
        "fitted_rank2_count": fitted_rank2_count,
        "scale_counts": scale_counts,
        "scale_rank2_counts": scale_rank2_counts,
        "scale_threshold_rows": scale_threshold_rows,
        "scale_thresholds": scale_thresholds,
        "scale_step": scale_step,
        "critical_range": critical_range,
        "coordinate": inv,
        "metric_rows": metric_rows,
    }
    return data, paths, assertions


def _source_rows(data: dict, paths: dict[str, Path]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for alpha, n_rank3 in data["slope_counts"].items():
        rows.append({
            "panel": "a",
            "plot_role": "forced_alpha_marker",
            "dimension": "forced anodic transfer coefficient",
            "condition": f"forced alpha_a={alpha:g}",
            "numeric_value": alpha, "numeric_unit": "alpha_a", "n_rank3": n_rank3,
            "n_rank2": data["slope_rank2_counts"][alpha], "n_rank1": 0, "n_total": 7,
            "third_sv_group_median_mV": data["slope_sv3"][alpha],
            "status": "evaluated_matched_OEDI_local_sensitivity",
            "scope": "12 curves / 7 OEDI configuration groups; sigma_V=5 mV",
            "analysis_unit": "configuration-group median singular spectrum",
            "source_file": _relative(paths["slope"]),
            "interpretation": (
                "independent forced-alpha evaluation encoded by a pale stem "
                "and filled blue circle; no connecting line; other fitted "
                "coordinates held fixed"
            ),
            "claim_boundary": (
                "local forced-alpha sensitivity; not a constrained refit and "
                "not true-kinetics validation"
            ),
        })
    rows.append({
        "panel": "a",
        "plot_role": "unconnected_fitted_group_median_baseline",
        "dimension": "fitted anodic transfer coefficient",
        "condition": "fitted-reference baseline",
        "numeric_value": data["fitted_alpha_group_median"],
        "numeric_unit": "median of seven group-median fitted alpha_a values",
        "range_min": data["fitted_alpha_group_min"],
        "range_max": data["fitted_alpha_group_max"],
        "range_analysis_unit": "seven configuration-group medians",
        "curve_level_range_min": data["fitted_alpha_curve_min"],
        "curve_level_range_max": data["fitted_alpha_curve_max"],
        "curve_level_range_role": "verified context; not plotted",
        "n_rank3": data["fitted_rank3_count"], "n_rank2": data["fitted_rank2_count"],
        "n_rank1": 0, "n_total": 7,
        "third_sv_group_median_mV": np.nan,
        "status": "evaluated_main_rank_baseline",
        "scope": "12 curves / 7 OEDI configuration groups; sigma_V=5 mV",
        "analysis_unit": "seven configuration-group medians",
        "source_file": _relative(paths["slope"]),
        "secondary_source_file": _relative(paths["theory"]),
        "interpretation": (
            "grey line is the observed seven-group-median range and the open "
            "diamond is their median; neither is an uncertainty interval; "
            "group-median fitted alpha_a range "
            f"{data['fitted_alpha_group_min']:.3f}--"
            f"{data['fitted_alpha_group_max']:.3f}; "
            "curve-level range "
            f"{data['fitted_alpha_curve_min']:.3f}--"
            f"{data['fitted_alpha_curve_max']:.3f} is verified but not plotted; "
            "all seven groups rank 2 in the fitted-reference Main artifact"
        ),
        "claim_boundary": "baseline point is not connected to the forced-alpha sweep",
    })
    for sigma, n_rank3 in data["scale_counts"].items():
        rows.append({
            "panel": "b",
            "plot_role": "independent_coarse_grid_marker",
            "dimension": "voltage scale",
            "condition": f"sigma_V={sigma:g} mV",
            "numeric_value": sigma, "numeric_unit": "mV", "n_rank3": n_rank3,
            "n_rank2": data["scale_rank2_counts"][sigma], "n_rank1": 0, "n_total": 7,
            "third_sv_group_median_mV": np.nan,
            "status": "evaluated_matched_OEDI_postprocessing",
            "scope": (
                "12 curves / 7 OEDI configuration groups; corresponding "
                "curve-specific fitted references and fixed window/metric"
            ),
            "analysis_unit": "configuration-group median singular spectrum",
            "source_file": _relative(paths["scale"]),
            "interpretation": "group-median spectra re-thresholded at each supplied sigma_V",
            "claim_boundary": (
                "scale is benchmarked against a literature-reported best-case "
                "intralaboratory reproducibility reference, "
                "not a cross-laboratory value or measured source-specific noise floor"
            ),
        })
    for row in data["scale_threshold_rows"]:
        rows.append({
            "panel": "b",
            "plot_role": "group_critical_threshold_input",
            "dimension": "voltage-scale critical threshold",
            "condition": str(row["curve_group"]),
            "numeric_value": float(row["sigma_crit_rank3_mV"]),
            "numeric_unit": "mV",
            "n_rank3": np.nan,
            "n_rank2": np.nan,
            "n_rank1": np.nan,
            "n_total": 7,
            "third_sv_group_median_mV": float(row["sigma_crit_rank3_mV"]),
            "status": "evaluated_group_threshold",
            "scope": "matched OEDI; exact strict-threshold staircase input",
            "analysis_unit": "configuration-group median singular spectrum",
            "source_file": _relative(paths["scale"]),
            "interpretation": (
                "group drops from rank 3 at this exact sigma_V under strict s3 > sigma_V"
            ),
            "claim_boundary": "not an interpolated fractional group count",
        })
    for row in data["scale_step"].itertuples(index=False):
        rows.append({
            "panel": "b",
            "plot_role": "exact_integer_staircase_vertex",
            "dimension": "voltage-scale rank staircase",
            "condition": str(row.step_vertex_role),
            "numeric_value": float(row.sigma_mV),
            "numeric_unit": "mV",
            "n_rank3": int(row.n_rank3_of_7),
            "n_rank2": 7 - int(row.n_rank3_of_7),
            "n_rank1": 0,
            "n_total": 7,
            "third_sv_group_median_mV": np.nan,
            "groups_dropping_at_sigma": int(row.groups_dropping_at_sigma),
            "status": "derived_exact_strict_threshold_staircase",
            "scope": "matched OEDI; exact integer count over the display domain",
            "analysis_unit": "configuration-group count",
            "source_file": _relative(paths["scale"]),
            "interpretation": "post-step vertex derived from seven group thresholds",
            "claim_boundary": "strict deterministic count; no linear interpolation",
        })
    for coords in ("original_coords", "natural_coords"):
        item = data["coordinate"][coords]
        rows.append({
            "panel": "context",
            "plot_role": "unplotted_source_data_context",
            "dimension": "same-metric coordinate implementation",
            "condition": coords,
            "numeric_value": np.nan, "numeric_unit": "same pushed-forward physical metric",
            "n_rank3": int(item["eff_rank_dist"].get("3", 0)),
            "n_rank2": int(item["eff_rank_dist"].get("2", 0)), "n_rank1": 0,
            "n_total": int(item["n_configuration_groups"]), "third_sv_group_median_mV": np.nan,
            "status": "evaluated_same_metric_coordinate_check",
            "scope": "23 primary curves / 18 configuration groups",
            "analysis_unit": "configuration-group count",
            "source_file": _relative(paths["coordinate"]),
            "interpretation": "coordinate implementation agrees when the same physical metric is pushed forward",
            "claim_boundary": "not sensitivity to an alternative perturbation metric",
        })
    rows.extend([
        {
            "panel": "context",
            "plot_role": "unplotted_claim_boundary",
            "dimension": "current window",
            "condition": "matched OEDI sensitivity analysis",
            "numeric_value": np.nan, "numeric_unit": "not evaluated", "n_rank3": np.nan,
            "n_rank2": np.nan, "n_rank1": np.nan, "n_total": np.nan,
            "third_sv_group_median_mV": np.nan, "status": "not_evaluated",
            "scope": "current-window sensitivity was not evaluated in this matched analysis",
            "analysis_unit": "none; no numeric result",
            "source_file": "none", "interpretation": "no numeric result shown",
            "claim_boundary": "Main rank statement remains conditional on the observed OEDI current window",
        },
        {
            "panel": "context",
            "plot_role": "unplotted_claim_boundary",
            "dimension": "alternative perturbation metric",
            "condition": "matched OEDI sensitivity analysis",
            "numeric_value": np.nan, "numeric_unit": "not evaluated", "n_rank3": np.nan,
            "n_rank2": np.nan, "n_rank1": np.nan, "n_total": np.nan,
            "third_sv_group_median_mV": np.nan, "status": "not_evaluated",
            "scope": "alternative-metric sensitivity was not evaluated in this matched analysis",
            "analysis_unit": "none; no numeric result",
            "source_file": "none", "interpretation": "no numeric result shown",
            "claim_boundary": "coordinate consistency cannot be called arbitrary-metric robustness",
        },
    ])
    for width_name, dist in data["metric_rows"].items():
        rows.append({
            "panel": "context",
            "plot_role": "unplotted_source_data_context",
            "dimension": "parameter-scale (perturbation-width) audit",
            "condition": f"{width_name}; sigma_V=5 mV", "numeric_value": np.nan,
            "numeric_unit": "different-scope independent audit", "n_rank3": dist.get(3, 0),
            "n_rank2": dist.get(2, 0), "n_rank1": dist.get(1, 0), "n_total": sum(dist.values()),
            "third_sv_group_median_mV": np.nan,
            "status": "context_only_different_scope_not_in_quantitative_panels",
            "scope": "20-configuration / 4-source audit; not the matched OEDI 7-group set",
            "analysis_unit": "configuration count in a different-scope audit",
            "source_file": _relative(paths["metric"]),
            "interpretation": "independent audit changes the declared parameter-scale vector",
            "claim_boundary": "excluded from quantitative panels; not evidence that the OEDI rank is metric-robust",
        })
    return pd.DataFrame(rows)


def _panel_index(ax, label: str, *, x: float = 0.0, y: float = 1.045) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=C["ink"],
        clip_on=False,
    )


def _style_count_axis(ax) -> None:
    ax.set_ylim(-0.35, 7.75)
    ax.set_yticks([0, 2, 4, 6, 7])
    clean_axis(ax)


def _add_panel_a_legend(
    fig: plt.Figure,
    ax_forced,
    ax_fitted,
    *,
    fitted_min: float,
    fitted_max: float,
    legend_position: str,
) -> None:
    composite_bbox = Bbox.union(
        [ax_forced.get_position(), ax_fitted.get_position()]
    )
    top_inset_fraction = (1.2 / 25.4) / fig.get_figheight()
    if legend_position == "panel-a-composite-upper-right":
        legend_loc = "upper right"
        legend_x = composite_bbox.x1
    elif legend_position == "panel-a-composite-upper-center":
        legend_loc = "upper center"
        legend_x = 0.5 * (composite_bbox.x0 + composite_bbox.x1)
    else:
        raise AssertionError(f"Unknown panel-a legend position: {legend_position}")
    legend = fig.legend(
        [_ForcedEvaluationLegendKey(), _FittedRangeLegendKey()],
        [
            r"Forced $\alpha_a$: 5 independent evaluations",
            r"Fitted $\alpha_a$ baseline: 7 group medians",
        ],
        handler_map={
            _ForcedEvaluationLegendKey: _ForcedEvaluationLegendHandler(),
            _FittedRangeLegendKey: _FittedRangeLegendHandler(),
        },
        title=r"$\sigma_V=5$ mV",
        title_fontsize=5.0,
        fontsize=5.0,
        loc=legend_loc,
        bbox_to_anchor=(
            legend_x,
            composite_bbox.y1 - top_inset_fraction,
        ),
        bbox_transform=fig.transFigure,
        borderaxespad=0.0,
        frameon=True,
        fancybox=True,
        framealpha=0.98,
        handlelength=2.0,
        handleheight=1.05,
        handletextpad=0.55,
        labelspacing=0.50,
        borderpad=0.42,
    )
    legend.set_gid("panel-a-encoding-legend")
    legend._legend_box.align = "left"
    legend.get_frame().set_facecolor("#FCFCFC")
    legend.get_frame().set_edgecolor(C["light_grey"])
    legend.get_frame().set_linewidth(0.5)
    legend.get_title().set_color(C["grey"])
    for text in legend.get_texts():
        text.set_color(C["ink"])

    midpoint = 0.5 * (fitted_min + fitted_max)
    annotation = ax_fitted.annotate(
        "4.601–5.000",
        xy=(midpoint, 0.06),
        xytext=(midpoint, 0.82),
        textcoords="data",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=C["grey"],
        arrowprops=dict(
            arrowstyle="-",
            lw=0.45,
            color=C["grey"],
            shrinkA=1.5,
            shrinkB=1.5,
        ),
    )
    annotation.set_gid("panel-a-fitted-range-label")
    if annotation.arrow_patch is not None:
        annotation.arrow_patch.set_gid("panel-a-fitted-range-leader")


def _add_panel_a_direct_annotations(
    ax_forced,
    ax_fitted,
    alpha: np.ndarray,
    *,
    fitted_min: float,
    fitted_max: float,
) -> None:
    bracket_y = 7.36
    bracket = ax_forced.hlines(
        bracket_y,
        float(np.min(alpha)),
        float(np.max(alpha)),
        color=C["grey"],
        lw=0.45,
        ls=(0, (1, 1.8)),
        zorder=2,
    )
    bracket.set_gid("panel-a-direct-forced-bracket")
    rug = ax_forced.vlines(
        alpha,
        bracket_y - 0.08,
        bracket_y + 0.08,
        color=C["grey"],
        lw=0.65,
        zorder=2,
    )
    rug.set_gid("panel-a-direct-forced-rug")
    label = ax_forced.text(
        float(np.mean(alpha)),
        7.56,
        r"Forced $\alpha_a$: 5 evaluated values",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=C["grey"],
    )
    label.set_gid("panel-a-direct-forced-label")

    midpoint = 0.5 * (fitted_min + fitted_max)
    annotation = ax_fitted.annotate(
        "Fitted $\\alpha_a$ baseline\n"
        "7 group medians; 4.601–5.000",
        xy=(midpoint, 0.06),
        xytext=(0.50, 0.17),
        textcoords=ax_fitted.transAxes,
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=C["grey"],
        linespacing=1.10,
        arrowprops=dict(
            arrowstyle="-",
            lw=0.45,
            color=C["grey"],
            shrinkA=1.5,
            shrinkB=1.5,
        ),
    )
    annotation.set_gid("panel-a-direct-fitted-label")
    if annotation.arrow_patch is not None:
        annotation.arrow_patch.set_gid("panel-a-direct-fitted-leader")


def _draw_forced_alpha_panel(
    fig: plt.Figure,
    subplot_spec,
    data: dict,
    annotation_mode: str,
    legend_position: str,
):
    inner = subplot_spec.subgridspec(
        1, 2, width_ratios=[4.7, 1.5], wspace=0.075
    )
    ax_forced = fig.add_subplot(inner[0, 0])
    ax_fitted = fig.add_subplot(inner[0, 1], sharey=ax_forced)

    alpha = np.asarray(list(data["slope_counts"]), dtype=float)
    counts = np.asarray(list(data["slope_counts"].values()), dtype=float)
    stems = ax_forced.vlines(
        alpha, 0.0, counts, color=C["light_grey"], lw=0.75, zorder=1
    )
    stems.set_gid("panel-a-forced-alpha-lollipops")
    markers = ax_forced.plot(
        alpha,
        counts,
        linestyle="none",
        marker="o",
        ms=4.2,
        mfc=C["blue"],
        mec=C["white"],
        mew=0.45,
        zorder=3,
    )[0]
    markers.set_gid("panel-a-forced-alpha-markers")
    for xv, yv in zip(alpha, counts):
        if int(yv) != 3:
            continue
        ax_forced.text(
            xv,
            yv + 0.25,
            str(int(yv)),
            ha="center",
            va="bottom",
            fontsize=5.0,
            color=C["blue"],
        )
    ax_forced.set_xlim(0.22, 1.58)
    ax_forced.set_xticks(alpha)
    ax_forced.set_xticklabels([f"{value:g}" for value in alpha])
    ax_forced.set_ylabel("Rank-3 groups (of 7)")
    _style_count_axis(ax_forced)
    ax_forced.spines["right"].set_visible(False)
    _panel_index(ax_forced, "a")

    fitted_min = float(data["fitted_alpha_group_min"])
    fitted_median = float(data["fitted_alpha_group_median"])
    fitted_max = float(data["fitted_alpha_group_max"])
    whisker = ax_fitted.hlines(
        0.0, fitted_min, fitted_max, color=C["grey"], lw=0.75, zorder=2
    )
    whisker.set_gid("panel-a-fitted-group-median-range")
    caps = ax_fitted.vlines(
        [fitted_min, fitted_max],
        [-0.10, -0.10],
        [0.10, 0.10],
        color=C["grey"],
        lw=0.65,
        zorder=2,
    )
    caps.set_gid("panel-a-fitted-range-caps")
    baseline = ax_fitted.plot(
        fitted_median,
        float(data["fitted_rank3_count"]),
        linestyle="none",
        marker="D",
        ms=4.4,
        mfc=C["white"],
        mec=C["grey"],
        mew=0.8,
        zorder=3,
    )[0]
    baseline.set_gid("panel-a-unconnected-fitted-baseline")
    ax_fitted.text(
        fitted_median,
        0.28,
        "0 / 7",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=C["grey"],
    )
    ax_fitted.set_xlim(4.56, 5.04)
    ax_fitted.set_xticks([4.6, 5.0])
    ax_fitted.set_xticklabels(["4.6", "5.0"])
    _style_count_axis(ax_fitted)
    ax_fitted.spines["left"].set_visible(False)
    ax_fitted.tick_params(axis="y", left=False, labelleft=False)
    if annotation_mode == "legend":
        _add_panel_a_legend(
            fig,
            ax_forced,
            ax_fitted,
            fitted_min=fitted_min,
            fitted_max=fitted_max,
            legend_position=legend_position,
        )
    elif annotation_mode == "direct":
        _add_panel_a_direct_annotations(
            ax_forced,
            ax_fitted,
            alpha,
            fitted_min=fitted_min,
            fitted_max=fitted_max,
        )
    else:
        raise AssertionError(f"Unknown panel-a annotation mode: {annotation_mode}")

    # A restrained paired slash marks the omitted alpha interval. The two axes
    # remain independent and no line joins the forced grid to the fitted lane.
    break_left = ax_forced.plot(
        [0.988, 1.012],
        [-0.018, 0.018],
        transform=ax_forced.transAxes,
        color=C["ink"],
        lw=0.65,
        clip_on=False,
        solid_capstyle="round",
    )[0]
    break_left.set_gid("panel-a-axis-break-forced-side")
    break_right = ax_fitted.plot(
        [-0.012, 0.012],
        [-0.018, 0.018],
        transform=ax_fitted.transAxes,
        color=C["ink"],
        lw=0.65,
        clip_on=False,
        solid_capstyle="round",
    )[0]
    break_right.set_gid("panel-a-axis-break-fitted-side")

    pos = subplot_spec.get_position(fig)
    fig.text(
        (pos.x0 + pos.x1) / 2,
        pos.y0 - 0.058,
        r"Anodic transfer coefficient, $\alpha_a$",
        ha="center",
        va="top",
        fontsize=6.5,
        color=C["ink"],
    )
    return ax_forced, ax_fitted


def _draw_voltage_scale_panel(ax, data: dict) -> None:
    sigma = np.asarray(list(data["scale_counts"]), dtype=float)
    counts = np.asarray(list(data["scale_counts"].values()), dtype=float)
    step = data["scale_step"]
    critical_min, critical_max = data["critical_range"]

    band = ax.axvspan(
        critical_min,
        critical_max,
        color=C["sky"],
        alpha=0.12,
        lw=0,
        zorder=0,
    )
    band.set_gid("panel-b-critical-scale-band")
    for index, boundary in enumerate((critical_min, critical_max), start=1):
        line = ax.axvline(
            boundary,
            color=C["grey"],
            lw=0.5,
            ls=(0, (1, 1.6)),
            zorder=1,
        )
        line.set_gid(f"panel-b-critical-boundary-{index}")
    staircase = ax.step(
        step["sigma_mV"].to_numpy(float),
        step["n_rank3_of_7"].to_numpy(int),
        where="post",
        color=C["blue"],
        lw=1.0,
        zorder=2,
    )[0]
    staircase.set_gid("panel-b-exact-integer-staircase")
    coarse = ax.plot(
        sigma,
        counts,
        linestyle="none",
        marker="o",
        ms=4.1,
        mfc=C["blue"],
        mec=C["white"],
        mew=0.45,
        zorder=3,
    )[0]
    coarse.set_gid("panel-b-independent-coarse-grid-markers")
    reference = ax.axvline(
        5.0, color=C["grey"], lw=0.55, ls=(0, (3, 2)), zorder=1
    )
    reference.set_gid("panel-b-five-mV-reference")
    ax.text(
        5.25,
        6.65,
        "5 mV reference",
        fontsize=5.0,
        color=C["grey"],
        ha="left",
        va="center",
    )
    ax.annotate(
        f"transition\n{critical_min:.3f}–{critical_max:.3f} mV",
        xy=(np.sqrt(critical_min * critical_max), 4.0),
        xytext=(1.16, 4.85),
        fontsize=5.0,
        color=C["ink"],
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", lw=0.5, color=C["grey"]),
    )
    ax.set_xscale("log")
    ax.set_xlim(SCALE_PLOT_MIN_MV, SCALE_PLOT_MAX_MV)
    ax.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel(r"Assumed voltage scale, $\sigma_V$ (mV)")
    _style_count_axis(ax)
    _panel_index(ax, "b")


def _build_figure(
    data: dict,
    annotation_mode: str,
    legend_position: str,
) -> plt.Figure:
    fig = make_figure(CANVAS_HEIGHT_MM)
    panels = fig.add_gridspec(
        1,
        2,
        left=0.070,
        right=0.985,
        top=0.910,
        bottom=0.170,
        width_ratios=[1.0, 1.0],
        wspace=0.20,
    )
    ax_forced, _ = _draw_forced_alpha_panel(
        fig, panels[0, 0], data, annotation_mode, legend_position
    )
    ax_scale = fig.add_subplot(panels[0, 1], sharey=ax_forced)
    _draw_voltage_scale_panel(ax_scale, data)
    return fig


def _write_outputs(fig: plt.Figure, source_data: pd.DataFrame, paths: dict[str, Path],
                   assertions: dict, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_dir = output_dir / "source_data"
    manifest_dir = output_dir / "manifests"
    source_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    source_path = source_dir / SOURCE_DATA_NAME
    public_source_data = neutralize_public_provenance(source_data)
    assert_public_provenance(public_source_data, label=source_path.name)
    public_source_data.to_csv(source_path, index=False, lineterminator="\n")
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    if float(assertions["minimum_font_pt_observed"]) < 5.0:
        raise AssertionError("ED practical-rank audit contains text below 5 pt")
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=paths.values(),
        source_data_path=source_path,
        script_path=SCRIPT_PATH,
        assertions=assertions,
    )
    return {**outputs, "source_data": source_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slope-artifact", type=Path, default=DEFAULT_SLOPE)
    parser.add_argument("--scale-artifact", type=Path, default=DEFAULT_SCALE)
    parser.add_argument("--theory-artifact", type=Path, default=DEFAULT_THEORY)
    parser.add_argument("--coordinate-artifact", type=Path, default=DEFAULT_COORDINATE)
    parser.add_argument("--metric-audit-artifact", type=Path, default=DEFAULT_METRIC_AUDIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--panel-a-annotation-mode",
        choices=("legend", "direct"),
        default="legend",
        help="Use actual-symbol legend keys or the comparison direct-annotation design.",
    )
    parser.add_argument(
        "--panel-a-legend-position",
        choices=(
            "panel-a-composite-upper-right",
            "panel-a-composite-upper-center",
        ),
        default="panel-a-composite-upper-right",
        help="Anchor the legend against the full forced-plus-fitted panel-a box.",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data, paths, assertions = _load_and_validate(args)
    source_data = _source_rows(data, paths)
    if args.check_only:
        print(json.dumps({"figure": STEM, "status": "inputs valid", **assertions}, indent=2))
        return
    fig = _build_figure(
        data,
        args.panel_a_annotation_mode,
        args.panel_a_legend_position,
    )
    outputs = _write_outputs(fig, source_data, paths, assertions, args.output_dir.resolve())
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
