"""Extended Data Fig. 6 -- hierarchy-aware anchor geometry and error.

The estimand is the equal-group-weight mean of within-curve Spearman
associations across the fixed random_K3 designs. Canonical anchors are kept
as a separate descriptive cohort. This is a post-hoc descriptive sensitivity
analysis. The figure consumes the analysis masters and performs no
fitting or split-level inferential test.  Each prediction set is the complement
of its anchor set, so the estimand is an anchor--complement association rather
than a common-prediction-set placement effect or prospective screening rule.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_common import (
    C,
    ROOT,
    clean_axis,
    common_parser,
    make_figure,
    observed_min_font,
    panel_label,
    require_columns,
    require_finite,
    save_bundle,
    write_source_data,
)

STEM = "ED_Figure7_conditioning_error"
SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_INPUT_ROOT = ROOT / "results"

SRC_ORDER = ["CharlesU_2024", "OEDI_8567", "UCT_Prague_2024"]
SRC_COLOR = {
    "CharlesU_2024": C["teal"],
    "OEDI_8567": C["blue"],
    "UCT_Prague_2024": C["vermillion"],
}
SRC_LABEL = {
    "CharlesU_2024": "CharlesU",
    "OEDI_8567": "OEDI",
    "UCT_Prague_2024": "UCT",
}
SRC_MARKER = {
    "CharlesU_2024": "o",
    "OEDI_8567": "s",
    "UCT_Prague_2024": "^",
}


def _add_source_legend(ax, *, loc: str):
    handles = [
        ax.scatter(
            [],
            [],
            s=16,
            marker=SRC_MARKER[source],
            facecolor=SRC_COLOR[source],
            edgecolor=C["white"],
            linewidth=0.2,
            label=SRC_LABEL[source],
        )
        for source in SRC_ORDER
    ]
    legend = ax.legend(
        handles=handles,
        loc=loc,
        fontsize=5.5,
        frameon=True,
        handletextpad=0.35,
        labelspacing=0.2,
        borderpad=0.35,
        markerscale=1.15,
        scatterpoints=1,
        ncol=1,
    )
    legend.get_frame().set_facecolor(C["white"])
    legend.get_frame().set_edgecolor(C["grey"])
    legend.get_frame().set_linewidth(0.45)
    legend.get_frame().set_alpha(0.94)
    return legend


def _load(input_root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    paths = [
        input_root / "conditioning_error_binding.json",
        input_root / "conditioning_error_binding_per_split.csv",
        input_root / "conditioning_error_binding_per_curve.csv",
        input_root / "conditioning_error_binding_per_group.csv",
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = json.loads(paths[0].read_text(encoding="utf-8"))
    splits = pd.read_csv(paths[1])
    curves = pd.read_csv(paths[2])
    groups = pd.read_csv(paths[3])

    require_columns(
        splits,
        [
            "manifest_index",
            "split_id",
            "regime",
            "rep",
            "train_idx",
            "test_idx",
            "config",
            "source",
            "group",
            "K",
            "exact_design_id",
            "J_anchor_min",
            "J_anchor_max",
            "exact_design_multiplicity",
            "unique_design_weight",
            "duplicate_across_regimes",
            "G_pred",
            "G_invariance_relative_error",
            "kappa_fixed_scaled",
            "s_min_fixed_scaled",
            "kappa_centered_scaled",
            "s_min_centered_scaled",
            "span_decades",
            "rmse_TOfit_mV",
        ],
        label=paths[1].name,
    )
    require_columns(
        curves,
        [
            "source",
            "group",
            "config",
            "n_random_K3",
            "rho_G_pred",
            "rho_kappa_fixed_scaled",
            "rho_kappa_centered_scaled",
            "low_G_two_median_rmse_mV",
            "high_G_two_median_rmse_mV",
        ],
        label=paths[2].name,
    )
    require_columns(
        groups,
        [
            "source",
            "group",
            "n_curves",
            "n_random_K3",
            "rho_G_pred",
            "rho_kappa_fixed_scaled",
            "rho_kappa_centered_scaled",
            "low_G_two_median_rmse_mV",
            "high_G_two_median_rmse_mV",
            "high_over_low_rmse_ratio",
            "random_K3_group_median_rmse_mV",
            "random_K3_group_max_rmse_mV",
            "canonical_anchor_group_median_rmse_mV",
        ],
        label=paths[3].name,
    )
    require_finite(
        splits,
        [
            "G_pred",
            "G_invariance_relative_error",
            "kappa_fixed_scaled",
            "s_min_fixed_scaled",
            "kappa_centered_scaled",
            "s_min_centered_scaled",
            "span_decades",
            "rmse_TOfit_mV",
        ],
        label=paths[1].name,
    )
    require_finite(
        curves,
        [
            "rho_G_pred",
            "rho_kappa_fixed_scaled",
            "rho_kappa_centered_scaled",
        ],
        label=paths[2].name,
    )
    require_finite(
        groups,
        [
            "rho_G_pred",
            "rho_kappa_fixed_scaled",
            "rho_kappa_centered_scaled",
            "random_K3_group_median_rmse_mV",
            "random_K3_group_max_rmse_mV",
        ],
        label=paths[3].name,
    )
    return summary, splits, curves, groups, paths


def _validate(
    summary: dict, splits: pd.DataFrame, curves: pd.DataFrame, groups: pd.DataFrame
) -> dict[str, object]:
    accounting = summary["sample_accounting"]
    primary = summary["primary_random_K3_hierarchical_result"]
    paired = summary["within_curve_low_vs_high_G"]
    contracts = summary["numerical_contracts"]
    extremes = summary["extreme_error_accounting"]
    canonical = summary["canonical_anchor_descriptive"]
    interval = primary["group_bootstrap"]["interval_95"]
    design = summary["analysis_design"]

    random = splits.loc[splits["regime"] == "random_K3"].copy()
    anchor = splits.loc[splits["regime"] == "anchor"].copy()
    labelled = splits.loc[splits["regime"].isin(["random_K3", "anchor"])].copy()
    if len(random) != 184 or random["exact_design_id"].nunique() != 184:
        raise AssertionError("random_K3 must contain 184 unique within-regime designs")
    if not random["K"].eq(3).all():
        raise AssertionError("every random_K3 row must have K=3")
    if (
        (random["s_min_fixed_scaled"] <= 0).any()
        or (random["s_min_centered_scaled"] <= 0).any()
    ):
        raise AssertionError("every random_K3 design must be full rank in both bases")
    if len(anchor) != 23:
        raise AssertionError("canonical anchor cohort must contain 23 rows")
    if len(labelled) != 207 or labelled["exact_design_id"].nunique() != 206:
        raise AssertionError(
            "anchor plus random cohorts must contain 207 rows and 206 exact designs"
        )
    if (
        len(labelled) != int(accounting["free_fit_rows_preserved"])
        or labelled["exact_design_id"].nunique()
        != int(accounting["unique_exact_designs_across_free_fit_rows"])
    ):
        raise AssertionError("free-fit labelled-row accounting does not reproduce")
    if len(curves) != 23 or len(groups) != 18:
        raise AssertionError("hierarchy must be 23 curves collapsed to 18 groups")
    if int((curves["rho_G_pred"] > 0).sum()) != 22:
        raise AssertionError("unexpected curve-level directional consistency")
    if int((groups["rho_G_pred"] > 0).sum()) != 17:
        raise AssertionError("unexpected group-level directional consistency")
    if not np.isclose(groups["rho_G_pred"].mean(), primary["group_equal_mean_rho"]):
        raise AssertionError("group-equal G association does not reproduce")
    observed_higher = int(
        (
            groups["high_G_two_median_rmse_mV"]
            > groups["low_G_two_median_rmse_mV"]
        ).sum()
    )
    observed_ratio = float(np.median(groups["high_over_low_rmse_ratio"]))
    observed_difference = float(
        np.median(
            groups["high_G_two_median_rmse_mV"]
            - groups["low_G_two_median_rmse_mV"]
        )
    )
    if (
        observed_higher != int(paired["groups_high_G_higher_error"])
        or not np.isclose(
            observed_ratio, paired["group_median_high_over_low_rmse_ratio"]
        )
        or not np.isclose(
            observed_difference, paired["group_median_high_minus_low_rmse_mV"]
        )
    ):
        raise AssertionError("paired group ledger does not reproduce summary")
    if not bool(contracts["all_G_basis_invariance_relative_error_below_1e-10"]):
        raise AssertionError("G basis-invariance contract failed")
    if contracts["flat_split_inferential_p_values_reported"] is not False:
        raise AssertionError("flat split-level inference must remain disabled")

    duplicate_rows = splits.loc[splits["exact_design_multiplicity"] > 1]
    duplicate_designs = int(duplicate_rows["exact_design_id"].nunique())
    if duplicate_designs != int(
        accounting["exact_duplicate_design_sets_across_regimes"]
    ):
        raise AssertionError("exact-design duplicate count does not reproduce")
    if len(duplicate_rows) != int(accounting["duplicate_rows_preserved"]):
        raise AssertionError("preserved duplicate-row count does not reproduce")
    for _, frame in duplicate_rows.groupby("exact_design_id", sort=False):
        if set(frame["regime"]) != {"anchor", "random_K3"}:
            raise AssertionError("duplicate design must be cross-regime only")
        if not np.allclose(
            frame["unique_design_weight"].to_numpy(dtype=float),
            1.0 / len(frame),
        ):
            raise AssertionError("duplicate-design weights do not sum by multiplicity")

    ranked_random = random.sort_values(
        ["rmse_TOfit_mV", "split_id"], ascending=[False, True]
    ).reset_index(drop=True)
    largest_split = ranked_random.iloc[0]
    second_largest_split = ranked_random.iloc[1]
    reported_largest = extremes["largest_random_K3_split"]
    reported_second = extremes["second_largest_random_K3_split"]
    for observed, reported, label in (
        (largest_split, reported_largest, "largest"),
        (second_largest_split, reported_second, "second-largest"),
    ):
        if observed["split_id"] != reported["split_id"] or not np.isclose(
            float(observed["rmse_TOfit_mV"]),
            float(reported["rmse_TOfit_mV"]),
        ):
            raise AssertionError(f"{label} random-K=3 split does not reproduce")

    canonical_largest_row = groups.loc[
        groups["canonical_anchor_group_median_rmse_mV"].idxmax()
    ]
    canonical_largest = canonical["largest_group_by_group_median_rmse"]
    if (
        canonical_largest_row["group"] != canonical_largest["group"]
        or not np.isclose(
            float(canonical_largest_row["canonical_anchor_group_median_rmse_mV"]),
            float(canonical_largest["group_median_rmse_mV"]),
        )
    ):
        raise AssertionError("largest canonical-anchor group does not reproduce")

    source_group_counts = {
        str(source): int(count)
        for source, count in groups.groupby("source", sort=False).size().items()
    }
    if source_group_counts != {
        str(source): int(count)
        for source, count in primary["group_bootstrap"][
            "source_group_counts"
        ].items()
    }:
        raise AssertionError("source-stratified group counts do not reproduce")

    permutation_method = str(primary["block_permutation"]["method"])
    if not all(
        phrase in permutation_method
        for phrase in (
            "RMSE labels within curves",
            "same replicate-label permutation",
            "curve rho values collapsed by their median",
            "groups equally weighted",
        )
    ):
        raise AssertionError("permutation method lacks hierarchy-preserving detail")
    bootstrap_method = str(primary["group_bootstrap"]["method"])
    if "source-stratified nonparametric bootstrap" not in bootstrap_method:
        raise AssertionError("bootstrap method lacks source-stratified detail")
    if (
        design["post_hoc_descriptive"] is not True
        or design["confirmatory"] is not False
        or design["new_model_fitting"] is not False
        or design["common_prediction_set_effect_claimed"] is not False
        or design["prospective_screening_rule_claimed"] is not False
        or "complement" not in design["prediction_set_rule"]
    ):
        raise AssertionError("post-hoc descriptive analysis boundary is missing")

    largest_group_row = groups.loc[groups["group"] == largest_split["group"]]
    second_group_row = groups.loc[groups["group"] == second_largest_split["group"]]
    if len(largest_group_row) != 1 or len(second_group_row) != 1:
        raise AssertionError("extreme split group must resolve to one group summary")

    return {
        "reader_facing_figure": "Extended Data Fig. 6",
        "reader_facing_display": "Extended Data Figure 6",
        "reader_facing_figure_number": 6,
        "internal_stem": STEM,
        "analysis_status": summary["analysis_status"],
        "post_hoc_descriptive_analysis": True,
        "anchor_complement_estimand": True,
        "common_prediction_set_effect_claimed": False,
        "prospective_screening_rule_claimed": False,
        "primary_cohort": "random_K3 only; canonical anchors descriptive",
        "n_random_K3_splits": int(accounting["random_K3_rows_primary"]),
        "n_canonical_anchor_splits": int(
            accounting["canonical_anchor_rows_descriptive_only"]
        ),
        "n_labelled_rows_anchor_plus_random": int(len(labelled)),
        "n_exact_designs_anchor_plus_random": int(
            labelled["exact_design_id"].nunique()
        ),
        "random_K3_all_K_equal_3": True,
        "random_K3_full_rank_fixed_basis": True,
        "random_K3_full_rank_centered_basis": True,
        "random_K3_min_s_min_fixed_scaled": float(
            random["s_min_fixed_scaled"].min()
        ),
        "random_K3_min_s_min_centered_scaled": float(
            random["s_min_centered_scaled"].min()
        ),
        "n_curves": int(accounting["curves_primary"]),
        "n_curve_groups": int(accounting["curve_groups_primary"]),
        "n_sources": int(accounting["sources_primary"]),
        "primary_group_equal_mean_rho_G": float(primary["group_equal_mean_rho"]),
        "primary_bootstrap_interval_95": [float(interval[0]), float(interval[1])],
        "primary_bootstrap_draws": int(
            primary["group_bootstrap"]["n_bootstraps"]
        ),
        "primary_bootstrap_seed": int(primary["group_bootstrap"]["seed"]),
        "primary_bootstrap_method": bootstrap_method,
        "primary_block_permutation_p": float(
            primary["block_permutation"]["p_value"]
        ),
        "primary_block_permutation_draws": int(
            primary["block_permutation"]["n_permutations"]
        ),
        "primary_block_permutation_seed": int(
            primary["block_permutation"]["seed"]
        ),
        "primary_block_permutation_method": permutation_method,
        "source_group_counts": source_group_counts,
        "curve_positive": int(primary["curve_positive_consistency"]["positive"]),
        "group_positive": int(primary["group_positive_consistency"]["positive"]),
        "paired_groups_higher_error": int(paired["groups_high_G_higher_error"]),
        "paired_group_median_ratio": float(
            paired["group_median_high_over_low_rmse_ratio"]
        ),
        "paired_group_median_difference_mV": float(
            paired["group_median_high_minus_low_rmse_mV"]
        ),
        "paired_group_ledger_cross_file_equal": True,
        "largest_split_id": str(largest_split["split_id"]),
        "largest_split_config": str(largest_split["config"]),
        "largest_split_group": str(largest_split["group"]),
        "largest_split_rmse_mV": float(largest_split["rmse_TOfit_mV"]),
        "largest_split_group_median_rmse_mV": float(
            largest_group_row.iloc[0]["random_K3_group_median_rmse_mV"]
        ),
        "second_largest_split_id": str(second_largest_split["split_id"]),
        "second_largest_split_config": str(second_largest_split["config"]),
        "second_largest_split_group": str(second_largest_split["group"]),
        "second_largest_split_rmse_mV": float(
            second_largest_split["rmse_TOfit_mV"]
        ),
        "second_largest_split_group_median_rmse_mV": float(
            second_group_row.iloc[0]["random_K3_group_median_rmse_mV"]
        ),
        "canonical_anchor_largest_group": canonical_largest["group"],
        "canonical_anchor_largest_group_rmse_mV": float(
            canonical_largest["group_median_rmse_mV"]
        ),
        "exact_duplicate_design_sets": int(
            accounting["exact_duplicate_design_sets_across_regimes"]
        ),
        "duplicate_rows_preserved": int(accounting["duplicate_rows_preserved"]),
        "duplicate_handling": str(accounting["duplicate_handling"]),
        "panel_c_marker_semantics": (
            "filled source symbols=random K=3; open source symbols=canonical; "
            "deterministic horizontal offsets are visual only"
        ),
        "panel_d_marker_semantics": (
            "filled circle=G_pred; open square=kappa fixed; "
            "open diamond=kappa centred"
        ),
        "panel_d_zero_reference_visible": True,
        "G_basis_invariance_below_1e-10": bool(
            contracts["all_G_basis_invariance_relative_error_below_1e-10"]
        ),
        "maximum_G_basis_invariance_relative_error": float(
            random["G_invariance_relative_error"].max()
        ),
        "flat_split_inferential_p_values_reported": bool(
            contracts["flat_split_inferential_p_values_reported"]
        ),
    }


def _metric_table(summary: dict) -> pd.DataFrame:
    rows = []
    for metric in ("G_pred", "kappa_fixed_scaled", "kappa_centered_scaled"):
        item = summary["metric_sensitivity"][metric]
        interval = item["group_bootstrap"]["interval_95"]
        rows.append(
            {
                "metric": metric,
                "group_equal_mean_rho": item["group_equal_mean_rho"],
                "bootstrap_95_low": interval[0],
                "bootstrap_95_high": interval[1],
                "bootstrap_draws": item["group_bootstrap"]["n_bootstraps"],
                "bootstrap_seed": item["group_bootstrap"]["seed"],
                "block_permutation_p": item["block_permutation"]["p_value"],
                "block_permutation_draws": item["block_permutation"][
                    "n_permutations"
                ],
                "block_permutation_seed": item["block_permutation"]["seed"],
                "curve_positive": item["curve_positive_consistency"]["positive"],
                "curve_total": item["curve_positive_consistency"]["total"],
                "group_positive": item["group_positive_consistency"]["positive"],
                "group_total": item["group_positive_consistency"]["total"],
            }
        )
    return pd.DataFrame(rows)


def _traceability_table(assertions: dict[str, object]) -> pd.DataFrame:
    common = {
        "reader_facing_figure": assertions["reader_facing_figure"],
        "reader_facing_display": assertions["reader_facing_display"],
        "internal_stem": assertions["internal_stem"],
        "analysis_status": assertions["analysis_status"],
        "primary_cohort": assertions["primary_cohort"],
        "n_random_K3_splits": assertions["n_random_K3_splits"],
        "n_canonical_anchor_splits": assertions["n_canonical_anchor_splits"],
        "n_labelled_rows_anchor_plus_random": assertions[
            "n_labelled_rows_anchor_plus_random"
        ],
        "n_exact_designs_anchor_plus_random": assertions[
            "n_exact_designs_anchor_plus_random"
        ],
        "n_curves": assertions["n_curves"],
        "n_curve_groups": assertions["n_curve_groups"],
        "n_sources": assertions["n_sources"],
        "exact_duplicate_design_sets": assertions["exact_duplicate_design_sets"],
        "duplicate_rows_preserved": assertions["duplicate_rows_preserved"],
        "duplicate_handling": assertions["duplicate_handling"],
        "random_K3_all_K_equal_3": assertions["random_K3_all_K_equal_3"],
        "random_K3_full_rank_fixed_basis": assertions[
            "random_K3_full_rank_fixed_basis"
        ],
        "random_K3_full_rank_centered_basis": assertions[
            "random_K3_full_rank_centered_basis"
        ],
        "random_K3_min_s_min_fixed_scaled": assertions[
            "random_K3_min_s_min_fixed_scaled"
        ],
        "random_K3_min_s_min_centered_scaled": assertions[
            "random_K3_min_s_min_centered_scaled"
        ],
        "maximum_G_basis_invariance_relative_error": assertions[
            "maximum_G_basis_invariance_relative_error"
        ],
        "paired_group_ledger_cross_file_equal": assertions[
            "paired_group_ledger_cross_file_equal"
        ],
        "panels_a_to_c_in_axis_prose_count": assertions[
            "panels_a_to_c_in_axis_prose_count"
        ],
        "panel_d_source_palette_reused": assertions[
            "panel_d_source_palette_reused"
        ],
    }
    records = [
        {
            **common,
            "record_type": "primary_hierarchical_result",
            "group_equal_mean_rho": assertions["primary_group_equal_mean_rho_G"],
            "bootstrap_95_low": assertions["primary_bootstrap_interval_95"][0],
            "bootstrap_95_high": assertions["primary_bootstrap_interval_95"][1],
            "bootstrap_draws": assertions["primary_bootstrap_draws"],
            "bootstrap_seed": assertions["primary_bootstrap_seed"],
            "block_permutation_p": assertions["primary_block_permutation_p"],
            "block_permutation_draws": assertions[
                "primary_block_permutation_draws"
            ],
            "block_permutation_seed": assertions[
                "primary_block_permutation_seed"
            ],
            "method_detail": assertions["primary_block_permutation_method"],
        },
        {
            **common,
            "record_type": "largest_random_split",
            "split_id": assertions["largest_split_id"],
            "config": assertions["largest_split_config"],
            "group": assertions["largest_split_group"],
            "rmse_TOfit_mV": assertions["largest_split_rmse_mV"],
            "random_K3_group_median_rmse_mV": assertions[
                "largest_split_group_median_rmse_mV"
            ],
        },
        {
            **common,
            "record_type": "second_largest_random_split",
            "split_id": assertions["second_largest_split_id"],
            "config": assertions["second_largest_split_config"],
            "group": assertions["second_largest_split_group"],
            "rmse_TOfit_mV": assertions["second_largest_split_rmse_mV"],
            "random_K3_group_median_rmse_mV": assertions[
                "second_largest_split_group_median_rmse_mV"
            ],
        },
        {
            **common,
            "record_type": "largest_canonical_group",
            "group": assertions["canonical_anchor_largest_group"],
            "canonical_anchor_group_median_rmse_mV": assertions[
                "canonical_anchor_largest_group_rmse_mV"
            ],
            "method_detail": (
                "canonical spanning anchors are a separate descriptive cohort"
            ),
        },
    ]
    return pd.DataFrame(records)


def _make(
    summary: dict, splits: pd.DataFrame, curves: pd.DataFrame, groups: pd.DataFrame
) -> tuple[plt.Figure, pd.DataFrame]:
    primary = summary["primary_random_K3_hierarchical_result"]
    metric_table = _metric_table(summary)
    interval = primary["group_bootstrap"]["interval_95"]

    fig = make_figure(116.0)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.985,
        top=0.965,
        bottom=0.09,
        hspace=0.34,
        wspace=0.26,
    )

    # a -- raw random-K3 values shown descriptively; aggregation remains hierarchical
    ax = fig.add_subplot(grid[0, 0])
    ax_a = ax
    panel_label(ax, "a", x=-0.13, y=1.02)
    random = splits.loc[splits["regime"] == "random_K3"]
    for source in SRC_ORDER:
        frame = random.loc[random["source"] == source]
        ax.scatter(
            frame["G_pred"],
            frame["rmse_TOfit_mV"],
            s=12,
            marker=SRC_MARKER[source],
            facecolor=SRC_COLOR[source],
            edgecolor=C["white"],
            linewidth=0.18,
            alpha=0.76,
            label=SRC_LABEL[source],
            zorder=3,
        )
    estimate = float(primary["group_equal_mean_rho"])
    lower, upper = float(interval[0]), float(interval[1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"prediction-variance factor $G_{\mathrm{pred}}$")
    ax.set_ylabel("held-out RMSE (mV)")
    clean_axis(ax)
    _add_source_legend(ax, loc="lower right")

    # b -- direction consistency at the independent hierarchy levels
    ax = fig.add_subplot(grid[0, 1])
    ax_b = ax
    panel_label(ax, "b", x=-0.11, y=1.02)
    for x_position, source in enumerate(SRC_ORDER):
        frame = groups.loc[groups["source"] == source].sort_values("rho_G_pred")
        jitter = np.linspace(-0.12, 0.12, len(frame))
        ax.scatter(
            x_position + jitter,
            frame["rho_G_pred"],
            s=19,
            marker=SRC_MARKER[source],
            facecolor=SRC_COLOR[source],
            edgecolor=C["ink"],
            linewidth=0.35,
            zorder=3,
        )
    ax.errorbar(
        [3],
        [estimate],
        yerr=[[estimate - lower], [upper - estimate]],
        fmt="D",
        markersize=4.5,
        color=C["ink"],
        ecolor=C["ink"],
        elinewidth=0.85,
        capsize=2.2,
        zorder=4,
    )
    ax.axhline(0, color=C["light_grey"], linewidth=0.5, zorder=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["CharlesU", "OEDI", "UCT", "18 groups"])
    ax.set_xlim(-0.28, 3.22)
    ax.set_ylim(-0.25, 1.06)
    ax.set_ylabel(r"Spearman $\rho(G_{\mathrm{pred}},\mathrm{RMSE})$")
    clean_axis(ax)

    # c -- paired low/high random designs; canonical anchors separate
    ax = fig.add_subplot(grid[1, 0])
    ax_c = ax
    panel_label(ax, "c", x=-0.13, y=1.02)
    source_offsets = {
        "CharlesU_2024": -0.05,
        "OEDI_8567": 0.0,
        "UCT_Prague_2024": 0.05,
    }
    for source in SRC_ORDER:
        source_groups = groups.loc[groups["source"] == source].sort_values("group")
        within_source_offsets = np.linspace(
            -0.018, 0.018, len(source_groups)
        )
        for (_, row), within_offset in zip(
            source_groups.iterrows(), within_source_offsets
        ):
            visual_offset = source_offsets[source] + float(within_offset)
            pair_x = [visual_offset, 1.0 + visual_offset]
            pair_y = [
                row["low_G_two_median_rmse_mV"],
                row["high_G_two_median_rmse_mV"],
            ]
            ax.plot(
                pair_x,
                pair_y,
                color=SRC_COLOR[source],
                alpha=0.52,
                linewidth=0.72,
                zorder=1,
            )
            ax.scatter(
                pair_x,
                pair_y,
                s=16,
                marker=SRC_MARKER[source],
                facecolor=SRC_COLOR[source],
                edgecolor=C["white"],
                linewidth=0.2,
                zorder=2,
            )
            ax.scatter(
                [2.0 + visual_offset],
                [row["canonical_anchor_group_median_rmse_mV"]],
                s=20,
                marker=SRC_MARKER[source],
                facecolor=C["white"],
                edgecolor=SRC_COLOR[source],
                linewidth=0.8,
                zorder=3,
            )
    ax.set_yscale("log")
    ax.set_xlim(-0.25, 2.25)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        [
            "two lowest-$G_{\\mathrm{pred}}$\nrandom designs",
            "two highest-$G_{\\mathrm{pred}}$\nrandom designs",
            "canonical\ngroup medians",
        ]
    )
    ax.set_ylabel("held-out RMSE (mV)")
    clean_axis(ax)
    _add_source_legend(ax, loc="upper right")

    # d -- parameterization sensitivity; direct labels make hue unnecessary
    ax = fig.add_subplot(grid[1, 1])
    panel_label(ax, "d", x=-0.11, y=1.02)
    plot_rows = metric_table.iloc[::-1].reset_index(drop=True)
    labels = [
        r"$\kappa$ (centred basis)",
        r"$\kappa$ (fixed basis)",
        r"$G_{\mathrm{pred}}$",
    ]
    metric_styles = [
        {"marker": "D", "face": C["white"], "edge": C["grey"]},
        {"marker": "s", "face": C["white"], "edge": C["ink"]},
        {"marker": "o", "face": C["ink"], "edge": C["ink"]},
    ]
    panel_d_colours = {style["edge"] for style in metric_styles}
    if panel_d_colours.intersection(SRC_COLOR.values()):
        raise AssertionError("panel d must not reuse the source-colour semantics")
    ax.axvline(0, color=C["light_grey"], linewidth=0.5, zorder=0)
    for y_position, (_, row), style in zip(
        range(len(plot_rows)), plot_rows.iterrows(), metric_styles
    ):
        estimate_metric = float(row["group_equal_mean_rho"])
        ax.errorbar(
            estimate_metric,
            y_position,
            xerr=[
                [estimate_metric - float(row["bootstrap_95_low"])],
                [float(row["bootstrap_95_high"]) - estimate_metric],
            ],
            fmt=style["marker"],
            markersize=4.3,
            markerfacecolor=style["face"],
            markeredgecolor=style["edge"],
            markeredgewidth=0.75,
            color=style["edge"],
            ecolor=C["grey"],
            elinewidth=0.85,
            capsize=2.2,
            zorder=2,
        )
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.05, 0.75)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel(
        r"group-equal mean Spearman $\rho$ (95% descriptive interval)"
    )
    clean_axis(ax)

    if not (ax.get_xlim()[0] <= 0 <= ax.get_xlim()[1]):
        raise AssertionError("panel d must display the zero-association reference")
    for panel_ax, panel_index in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        non_index_text = [
            text.get_text()
            for text in panel_ax.texts
            if text.get_text() != panel_index
        ]
        if non_index_text:
            raise AssertionError(
                f"panel {panel_index} contains in-axis prose: {non_index_text}"
            )
    return fig, metric_table


def _write_reader_facing_manifest_contract(output_dir: Path) -> None:
    manifest_path = output_dir / "manifests" / f"{STEM}_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "reader_facing_display": "Extended Data Figure 6",
        "reader_facing_figure_number": 6,
    }
    for key, value in expected.items():
        existing = payload.get(key)
        if existing is not None and existing != value:
            raise AssertionError(
                f"{manifest_path.name}: conflicting {key}={existing!r}"
            )
        payload[key] = value
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    reproduced = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if reproduced.get(key) != value:
            raise AssertionError(f"{manifest_path.name}: missing {key}")


def main() -> int:
    parser = common_parser(__doc__)
    parser.set_defaults(input_root=DEFAULT_INPUT_ROOT)
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()

    summary, splits, curves, groups, inputs = _load(input_root)
    assertions = _validate(summary, splits, curves, groups)
    fig, metric_table = _make(summary, splits, curves, groups)
    prose_count = sum(
        1
        for panel_index, panel_ax in zip(("a", "b", "c"), fig.axes[:3])
        for text in panel_ax.texts
        if text.get_text() != panel_index
    )
    if prose_count != 0:
        raise AssertionError("panels a--c must contain no in-axis prose")
    assertions["panels_a_to_c_in_axis_prose_count"] = prose_count
    assertions["panel_d_source_palette_reused"] = False
    minimum_font = observed_min_font(fig)
    if minimum_font < 5.5 - 1e-6:
        raise AssertionError(
            f"{STEM}: minimum font {minimum_font:.2f} pt is below 5.5 pt"
        )
    assertions["minimum_font_pt_requirement"] = 5.5
    assertions["minimum_font_pt_observed"] = minimum_font
    traceability_table = _traceability_table(assertions)

    if args.check_only:
        fig.canvas.draw()
        plt.close(fig)
        print(
            f"{STEM} check passed: "
            f"rho_G={assertions['primary_group_equal_mean_rho_G']:.4f}, "
            f"{assertions['group_positive']}/{assertions['n_curve_groups']} "
            "groups positive; no outputs written"
        )
        return 0

    source_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    split_columns = [
        "manifest_index",
        "split_id",
        "regime",
        "rep",
        "train_idx",
        "test_idx",
        "config",
        "source",
        "group",
        "K",
        "exact_design_id",
        "J_anchor_min",
        "J_anchor_max",
        "exact_design_multiplicity",
        "unique_design_weight",
        "duplicate_across_regimes",
        "G_pred",
        "G_invariance_relative_error",
        "G_sigma_ref_mV",
        "future_observation_sd_ref_mV",
        "kappa_fixed_scaled",
        "s_min_fixed_scaled",
        "kappa_centered_scaled",
        "s_min_centered_scaled",
        "span_decades",
        "rmse_TOfit_mV",
    ]
    write_source_data(
        [
            ("all_split_audit_rows", inputs[1], splits[split_columns]),
            ("curve_level_estimands", inputs[2], curves),
            ("group_level_estimands", inputs[3], groups),
            ("metric_sensitivity", inputs[0], metric_table),
            ("figure_traceability", inputs[0], traceability_table),
        ],
        source_path,
    )
    save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=inputs,
        source_data_path=source_path,
        script_path=SCRIPT_PATH,
        assertions=assertions,
    )
    _write_reader_facing_manifest_contract(output_dir)
    print(
        f"{STEM} done: "
        f"rho_G={assertions['primary_group_equal_mean_rho_G']:.4f}, "
        f"{assertions['curve_positive']}/{assertions['n_curves']} curves and "
        f"{assertions['group_positive']}/{assertions['n_curve_groups']} groups "
        "positive"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
