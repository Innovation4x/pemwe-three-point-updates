"""Build Extended Data Figure 4: robustness across nested deletion resolutions.

Configuration-group deletion, source LOSO and shared-provenance-block deletion
are displayed separately. Source and shared-block omissions are related
descriptive sensitivities, not independent evidence. Physical
measurement-laboratory LOO is not estimable from the available provenance.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.lines import Line2D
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
    require_finite,
    save_bundle,
    write_source_data,
)


STEM = "ED_Figure4_robustness"
INFLUENTIAL = "CharlesU_2024_Ir_TiN"
SOURCE_STYLE = {
    "UCT_Prague_2024": ("UCT", "o"),
    "OEDI_8567": ("OEDI", "s"),
    "CharlesU_2024": ("CharlesU", "^"),
}
FIGURE_HEIGHT_MM = 94.0
FIGURE_WIDTH_MM = 183.0


def _read(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    return frame


def _load_inputs(influence_path: Path, loso_path: Path, block_path: Path,
                 registry_path: Path, facility_relation_path: Path):
    if not influence_path.is_file():
        raise FileNotFoundError(influence_path)
    payload = json.loads(influence_path.read_text(encoding="utf-8"))
    part_a = payload["partA_reaggregation"]
    diagnostic = part_a["influence_diagnostic_F0_focal"]
    exact = part_a["exact_inference"]["TOFit_vs_ridge"]
    full_reference = {
        "full_sample_mean_difference_mV": float(exact["mean_gap_mV"]),
        "full_sample_Holm_adjusted_P": float(diagnostic["full_p_holm"]),
        "exact_inference_Holm_adjusted_P": float(exact["p_holm_repro"]),
    }
    group_rows = pd.DataFrame([
        {
            "omitted_configuration_group": group,
            "leave_one_configuration_group_out_mean_difference_mV":
                values["TOFit_mean_gap_mV"],
            "leave_one_configuration_group_out_Holm_adjusted_P":
                values["TOFit_p_holm"],
            "deletion_scan_status": diagnostic["evidential_status"],
        }
        for group, values in diagnostic["per_dropped_group"].items()
    ])
    loso_all = _read(loso_path, {
        "stratum", "regime", "omitted_source", "diff_median_mV",
    })
    loso = loso_all.loc[
        loso_all["stratum"].eq("T1_primary_dev_PEM")
        & loso_all["regime"].eq("fewshot_K3")
    ].copy()
    block_all = _read(block_path, {
        "stratum", "regime", "omitted_shared_provenance_block_id",
        "diff_median_mV", "evidential_status",
    })
    block = block_all.loc[
        block_all["stratum"].eq("T1_primary_dev_PEM")
        & block_all["regime"].eq("fewshot_K3")
    ].copy()
    registry = _read(registry_path, {
        "curve_group", "source_id", "shared_provenance_block_id",
        "physical_measurement_facility_id", "facility_evidence_status",
        "evidence_tier",
    })
    group_ids = set(group_rows["omitted_configuration_group"])
    mapping = registry.loc[registry["curve_group"].isin(group_ids),
                           ["curve_group", "source_id",
                            "shared_provenance_block_id",
                            "physical_measurement_facility_id",
                            "facility_evidence_status",
                            "evidence_tier"]].drop_duplicates("curve_group")
    if set(mapping["curve_group"]) != group_ids:
        raise AssertionError("Registry does not cover every group-deletion row")
    group_rows = group_rows.merge(
        mapping, left_on="omitted_configuration_group", right_on="curve_group",
        validate="one_to_one").drop(columns="curve_group")
    facility_relation = _read(facility_relation_path, {
        "source_id_a", "source_id_b",
        "physical_measurement_facility_relation", "evidence_status",
    })
    return (
        group_rows, loso, block, mapping, facility_relation, diagnostic,
        full_reference,
        (influence_path, loso_path, block_path, registry_path,
         facility_relation_path),
    )


def _validate(group_rows: pd.DataFrame, loso: pd.DataFrame,
              block: pd.DataFrame, facility_relation: pd.DataFrame,
              diagnostic: dict,
              full_reference: dict[str, float]) -> dict[str, object]:
    if len(group_rows) != 18 or group_rows["omitted_configuration_group"].duplicated().any():
        raise AssertionError("Configuration-group deletion scan must contain 18 rows")
    require_finite(group_rows, (
        "leave_one_configuration_group_out_mean_difference_mV",
        "leave_one_configuration_group_out_Holm_adjusted_P"),
        label="configuration-group deletion scan")
    require_finite(loso, ("diff_median_mV",), label="source LOSO")
    require_finite(
        block, ("diff_median_mV",),
        label="shared-provenance-block deletion",
    )
    if len(loso) != 3 or set(loso["omitted_source"]) != set(SOURCE_STYLE):
        raise AssertionError("Primary source LOSO must contain the three registered sources")
    expected_source_to_block = {
        "OEDI_8567": "US-DOE-OEDI",
        "UCT_Prague_2024": "Prague-ECOStor-linked",
        "CharlesU_2024": "Prague-ECOStor-linked",
    }
    observed_source_to_block = (
        group_rows[["source_id", "shared_provenance_block_id"]]
        .drop_duplicates()
        .set_index("source_id")["shared_provenance_block_id"]
        .to_dict()
    )
    if observed_source_to_block != expected_source_to_block:
        raise AssertionError(
            "Primary source-to-shared-provenance-block mapping drift: "
            f"{observed_source_to_block!r}"
        )
    expected_blocks = set(expected_source_to_block.values())
    if (
        len(block) != 2
        or set(block["omitted_shared_provenance_block_id"]) != expected_blocks
    ):
        raise AssertionError(
            "Primary shared-provenance deletion must contain the two "
            "conservative blocks"
        )
    prague = group_rows.loc[
        group_rows["source_id"].isin(["UCT_Prague_2024", "CharlesU_2024"])
    ]
    if (
        not prague["physical_measurement_facility_id"].isna().all()
        or not prague["facility_evidence_status"].eq("unresolved").all()
    ):
        raise AssertionError("Prague physical facilities must remain NULL/unresolved")
    relation = facility_relation.loc[
        facility_relation["source_id_a"].eq("UCT_Prague_2024")
        & facility_relation["source_id_b"].eq("CharlesU_2024")
    ]
    if (
        len(relation) != 1
        or relation["physical_measurement_facility_relation"].iloc[0]
        != "not established as same or distinct"
    ):
        raise AssertionError("UCT--Charles physical-facility relation drift")

    inf = group_rows.set_index("omitted_configuration_group").loc[INFLUENTIAL]
    if not np.isclose(
            inf["leave_one_configuration_group_out_mean_difference_mV"],
            -13.7932, atol=1e-12, rtol=0):
        raise AssertionError("Influential-group deletion mean changed")
    if not np.isclose(
            inf["leave_one_configuration_group_out_Holm_adjusted_P"],
            0.00442505, atol=1e-12, rtol=0):
        raise AssertionError("Influential-group deletion P changed")
    other_p = group_rows.loc[
        ~group_rows["omitted_configuration_group"].eq(INFLUENTIAL),
        "leave_one_configuration_group_out_Holm_adjusted_P"]
    if not np.allclose([other_p.min(), other_p.max()],
                       [0.5322876, 0.90979004], atol=1e-12, rtol=0):
        raise AssertionError("Other-17 group-deletion P range changed")
    if not np.isclose(
            full_reference["full_sample_mean_difference_mV"], -9.1317,
            atol=1e-12, rtol=0):
        raise AssertionError("Full-sample paired mean changed")
    if not np.isclose(
            full_reference["full_sample_Holm_adjusted_P"], 0.51412964,
            atol=1e-12, rtol=0):
        raise AssertionError("Full-sample Holm-adjusted P changed")
    if not np.isclose(
            full_reference["exact_inference_Holm_adjusted_P"],
            full_reference["full_sample_Holm_adjusted_P"],
                      atol=1e-12, rtol=0):
        raise AssertionError(
            "Influence diagnostic and exact-inference full-sample P disagree"
        )
    if not (pd.to_numeric(loso["diff_median_mV"]) < 0).all():
        raise AssertionError("Source LOSO no longer preserves the negative sign")
    if not (pd.to_numeric(block["diff_median_mV"]) < 0).all():
        raise AssertionError(
            "Shared-provenance-block deletion no longer preserves the negative sign"
        )
    expected_source_loso_values = {
        "CharlesU_2024": -7.305,
        "OEDI_8567": -26.71,
        "UCT_Prague_2024": -4.117,
    }
    observed_source_loso_values = (
        loso.set_index("omitted_source")["diff_median_mV"]
        .astype(float)
        .to_dict()
    )
    for source_id, expected_value in expected_source_loso_values.items():
        if not np.isclose(
                observed_source_loso_values[source_id], expected_value,
                atol=1e-12, rtol=0):
            raise AssertionError(
                f"Source-deletion value drift for {source_id}: "
                f"{observed_source_loso_values[source_id]!r}"
            )
    expected_shared_block_values = {
        "Prague-ECOStor-linked": -4.96,
        "US-DOE-OEDI": -26.71,
    }
    observed_shared_block_values = (
        block.set_index("omitted_shared_provenance_block_id")["diff_median_mV"]
        .astype(float)
        .to_dict()
    )
    for block_id, expected_value in expected_shared_block_values.items():
        if not np.isclose(
                observed_shared_block_values[block_id], expected_value,
                atol=1e-12, rtol=0):
            raise AssertionError(
                f"Shared-block-deletion value drift for {block_id}: "
                f"{observed_shared_block_values[block_id]!r}"
            )
    return {
        "configuration_group_deletions": 18,
        "remaining_configuration_groups_per_deletion": 17,
        "full_sample_mean_difference_mV":
            full_reference["full_sample_mean_difference_mV"],
        "full_sample_Holm_adjusted_P":
            full_reference["full_sample_Holm_adjusted_P"],
        "full_sample_reference_values_are_data_derived": True,
        "reference_line_contract": (
            "dashed lines show the all-18-group paired mean and Holm-adjusted P"
        ),
        "stem_contract": (
            "grey stems connect each deletion estimate to its corresponding "
            "all-group reference; they are not uncertainty intervals"
        ),
        "source_marker_mapping": {
            "circle": "UCT", "square": "OEDI", "triangle": "CharlesU",
        },
        "configuration_group_statistic": (
            "paired MEAN difference and within-deletion sign-flip sensitivity P "
            "(Holm-adjusted under hypothetical group-level sign invariance)"),
        "configuration_group_scan_multiplicity": (
            "post-hoc 18-deletion scan not multiplicity-corrected"),
        "influential_configuration_group": INFLUENTIAL,
        "p_when_influential_group_omitted": 0.00442505,
        "other_17_omission_p_range": [0.5322876, 0.90979004],
        "source_loso_rows": 3,
        "source_loso_statistic": "median paired difference after omitting one source",
        "source_loso_all_preserve_negative_sign": True,
        "source_loso_values_mV": expected_source_loso_values,
        "source_loso_new_p_value_calculated": False,
        "shared_provenance_block_deletion_rows": 2,
        "shared_provenance_block_deletion_statistic": (
            "median paired difference after omitting one conservative "
            "shared-provenance block"),
        "shared_provenance_block_deletion_all_preserve_negative_sign": True,
        "shared_provenance_block_deletion_values_mV":
            expected_shared_block_values,
        "shared_block_new_p_value_calculated": False,
        "descriptive_deletion_stem_contract": (
            "panels b-c: grey stems connect zero to each deletion estimate; "
            "they are not uncertainty intervals"
        ),
        "source_to_shared_provenance_block": expected_source_to_block,
        "source_and_shared_block_deletions_independent": False,
        "source_shared_block_relation": (
            "three source omissions versus two shared-provenance-block "
            "omissions; UCT_Prague_2024 and CharlesU_2024 share "
            "Prague-ECOStor-linked"
        ),
        "uct_charles_physical_facility_relation":
            "not established as same or distinct",
        "measurement_laboratory_loo": "not estimable from available provenance",
        "evidence_status": "descriptive sensitivity; no additional test",
    }


def _draw_group_deletion(
        ax_mean, ax_p, group_rows: pd.DataFrame,
        full_reference: dict[str, float]):
    """Draw panel a and return its source-membership legend."""
    non_influential = group_rows.loc[
        ~group_rows["omitted_configuration_group"].eq(INFLUENTIAL)
    ].sort_values("leave_one_configuration_group_out_mean_difference_mV")
    influential = group_rows.loc[
        group_rows["omitted_configuration_group"].eq(INFLUENTIAL)
    ]
    # Keep the influential group on the top row so its direct callout remains
    # visually separate from the dense omission cloud.
    ordered = pd.concat(
        [non_influential, influential], ignore_index=True
    )
    y = np.arange(len(ordered))
    inf = ordered["omitted_configuration_group"].eq(INFLUENTIAL)
    normal = ~inf
    clean_axis(ax_mean)
    clean_axis(ax_p)
    panel_label(ax_mean, "a", x=-0.095, y=1.115)
    ax_mean.set_title(
        "Configuration-group deletion", loc="left", pad=7.0,
        fontsize=7.0, fontweight="bold",
    )
    full_mean = full_reference["full_sample_mean_difference_mV"]
    full_p = full_reference["full_sample_Holm_adjusted_P"]
    ax_mean.hlines(
        y, full_mean,
        ordered["leave_one_configuration_group_out_mean_difference_mV"],
        color="#CDD1D4", lw=0.55, zorder=0)
    for source, (_, marker) in SOURCE_STYLE.items():
        rows = ordered.loc[normal & ordered["source_id"].eq(source)]
        ax_mean.scatter(
            rows["leave_one_configuration_group_out_mean_difference_mV"],
            rows.index, s=16, marker=marker, facecolor=C["blue"],
            edgecolor=C["white"], linewidth=0.35, zorder=3)
    row = ordered.loc[inf].iloc[0]
    yi = int(ordered.index[inf][0])
    ax_mean.scatter(
        row["leave_one_configuration_group_out_mean_difference_mV"], yi,
        s=25, marker="^", facecolor=C["vermillion"], edgecolor=C["white"],
        linewidth=0.4, zorder=4)
    ax_mean.axvline(full_mean, color=C["grey"], lw=0.48, ls=(0, (2, 2)))
    ax_mean.set_xlim(-15.2, -6.2)
    ax_mean.set_ylim(-0.7, 18.15)
    ax_mean.set_yticks([])
    ax_mean.set_xlabel(r"Paired mean $\Delta$RMSE (mV)", labelpad=3.0)
    ax_mean.text(
        full_mean, 17.55, "All 18", ha="center", va="bottom",
        fontsize=5.5, color=C["grey"],
        bbox={"facecolor": C["white"], "edgecolor": "none", "pad": 0.7},
        zorder=5,
    )

    for source, (_, marker) in SOURCE_STYLE.items():
        rows = ordered.loc[normal & ordered["source_id"].eq(source)]
        ax_p.hlines(
            rows.index, full_p,
            rows["leave_one_configuration_group_out_Holm_adjusted_P"],
            color="#CDD1D4", lw=0.55, zorder=0,
        )
        ax_p.scatter(
            rows["leave_one_configuration_group_out_Holm_adjusted_P"],
            rows.index, s=16, marker=marker, facecolor=C["blue"],
            edgecolor=C["white"], linewidth=0.35, zorder=3)
    ax_p.hlines(
        yi, full_p,
        row["leave_one_configuration_group_out_Holm_adjusted_P"],
        color="#CDD1D4", lw=0.55, zorder=0,
    )
    ax_p.scatter(
        row["leave_one_configuration_group_out_Holm_adjusted_P"], yi,
        s=25, marker="^", facecolor=C["vermillion"], edgecolor=C["white"],
        linewidth=0.4, zorder=4)
    ax_p.axvline(full_p, color=C["grey"], lw=0.48, ls=(0, (2, 2)))
    ax_p.set_xscale("log")
    ax_p.set_xlim(0.0025, 1.05)
    ax_p.xaxis.set_minor_locator(
        mpl.ticker.LogLocator(base=10.0, subs=(2.0, 5.0))
    )
    ax_p.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_p.tick_params(axis="x", which="minor", length=1.8, width=0.5)
    ax_p.set_ylim(-0.7, 18.15)
    ax_p.set_yticks([])
    ax_p.set_xlabel("Within-deletion\n$P$ (Holm)", labelpad=3.0)
    ax_p.text(
        full_p, 17.55, "All 18", ha="center", va="bottom",
        fontsize=5.5, color=C["grey"],
        bbox={"facecolor": C["white"], "edgecolor": "none", "pad": 0.7},
        zorder=5,
    )
    callout = ax_p.annotate(
        "Ir/TiN omitted\n$P=0.00443$\n(post hoc)",
        xy=(float(row["leave_one_configuration_group_out_Holm_adjusted_P"]), yi),
        xytext=(0.0072, 15.25), textcoords="data",
        ha="left", va="top", fontsize=5.5, color=C["vermillion"],
        linespacing=1.05,
        arrowprops={
            "arrowstyle": "-", "color": C["vermillion"], "lw": 0.45,
            "shrinkA": 2.0, "shrinkB": 2.0,
        },
        bbox={
            "boxstyle": "round,pad=0.22", "facecolor": C["white"],
            "edgecolor": C["vermillion"], "linewidth": 0.45, "alpha": 0.94,
        },
        zorder=6,
    )
    legend_handles = [
        Line2D(
            [], [], linestyle="none", marker=marker, markersize=3.5,
            markerfacecolor=C["blue"], markeredgecolor=C["white"],
            markeredgewidth=0.35,
        )
        for _, marker in SOURCE_STYLE.values()
    ]
    legend_labels = [label for label, _ in SOURCE_STYLE.values()]
    source_legend = ax_mean.legend(
        legend_handles, legend_labels, loc="center left",
        bbox_to_anchor=(0.02, 0.58), borderaxespad=0.0,
        handlelength=1.0, handletextpad=0.35, labelspacing=0.32,
        fontsize=5.5, frameon=True, fancybox=True, framealpha=0.92,
        facecolor=C["white"], edgecolor=C["light_grey"],
    )
    source_legend.get_frame().set_linewidth(0.45)
    return source_legend, callout


def _draw_deletion(ax, frame: pd.DataFrame, *, key: str,
                   letter: str, title: str) -> None:
    clean_axis(ax)
    panel_label(ax, letter, x=-0.10, y=1.115)
    ax.set_title(
        title, loc="left", pad=7.0, fontsize=7.0, fontweight="bold",
    )
    ordered = frame.sort_values("diff_median_mV").reset_index(drop=True)
    y = np.arange(len(ordered))[::-1]
    values = pd.to_numeric(ordered["diff_median_mV"]).to_numpy(float)
    ax.hlines(y, 0, values, color="#CDD1D4", lw=0.65, zorder=0)
    ax.scatter(values, y, s=25, facecolor=C["blue"], edgecolor=C["white"],
               linewidth=0.45, zorder=3)
    ax.axvline(0, color=C["grey"], lw=0.48)
    source_labels = {
        "OEDI_8567": "OEDI", "CharlesU_2024": "CharlesU",
        "UCT_Prague_2024": "UCT",
    }
    deletion_labels = {
        "Prague-ECOStor-linked": "Prague ECO&Stor-\nlinked",
        "US-DOE-OEDI": "US-DOE-OEDI",
    }
    labels = [
        source_labels.get(
            str(value),
            deletion_labels.get(str(value), str(value).replace("Prague-", "Prague ")),
        )
              for value in ordered[key]]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=2.5, labelsize=5.5)
    ax.set_xlim(-30, 5)
    ax.set_xticks([-30, -20, -10, 0])
    ax.set_ylim(-0.7, max(0.7, len(ordered) - 0.3))
    ax.set_xlabel(r"Median $\Delta$RMSE (mV)", labelpad=3.0)


def _build_figure(group_rows: pd.DataFrame, loso: pd.DataFrame,
                  block: pd.DataFrame,
                  full_reference: dict[str, float]):
    fig = make_figure(FIGURE_HEIGHT_MM)

    def add_axes_mm(left: float, bottom: float, width: float, height: float):
        return fig.add_axes([
            left / FIGURE_WIDTH_MM,
            bottom / FIGURE_HEIGHT_MM,
            width / FIGURE_WIDTH_MM,
            height / FIGURE_HEIGHT_MM,
        ])

    # Explicit millimetre geometry keeps labels within the 183-mm canvas and
    # provides a measurable clearance corridor between panels.
    ax_a1 = add_axes_mm(11.0, 16.0, 40.0, 64.0)
    ax_a2 = add_axes_mm(56.0, 16.0, 23.0, 64.0)
    ax_b = add_axes_mm(91.0, 16.0, 35.0, 64.0)
    ax_c = add_axes_mm(146.0, 16.0, 33.0, 64.0)
    source_legend, callout = _draw_group_deletion(
        ax_a1, ax_a2, group_rows, full_reference
    )
    _draw_deletion(
        ax_b, loso, key="omitted_source", letter="b",
        title="Source deletion")
    _draw_deletion(
        ax_c, block, key="omitted_shared_provenance_block_id", letter="c",
        title="Shared-block deletion")
    axes = {
        "a_mean": ax_a1, "a_p": ax_a2, "b": ax_b, "c": ax_c,
    }
    layout_metrics = _assert_ed4_layout(
        fig, axes=axes, source_legend=source_legend, callout=callout,
    )
    return fig, layout_metrics


def _bbox_gap_mm(left_box, right_box, fig) -> float:
    pixels_per_mm = fig.dpi / 25.4
    return float((right_box.x0 - left_box.x1) / pixels_per_mm)


def _assert_ed4_layout(
        fig, *, axes: dict[str, mpl.axes.Axes],
        source_legend: mpl.legend.Legend,
        callout: mpl.text.Annotation) -> dict[str, float | bool]:
    """ED4-local guard for clipping and cross-panel label collisions."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    tolerance_px = fig.dpi / 25.4 * 0.20
    offenders: list[str] = []
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if (
            box.x0 < canvas.x0 - tolerance_px
            or box.x1 > canvas.x1 + tolerance_px
            or box.y0 < canvas.y0 - tolerance_px
            or box.y1 > canvas.y1 + tolerance_px
        ):
            offenders.append(
                f"{text.get_text().replace(chr(10), ' ')[:55]!r}"
                f"@({box.x0:.1f},{box.y0:.1f},{box.x1:.1f},{box.y1:.1f})"
            )
    if offenders:
        raise AssertionError(
            "ED4 text outside 183 x 94 mm canvas: " + "; ".join(offenders[:8])
        )

    a_right = axes["a_p"].get_window_extent(renderer)
    b_axis = axes["b"].get_window_extent(renderer)
    c_axis = axes["c"].get_window_extent(renderer)
    b_tick_boxes = [
        label.get_window_extent(renderer)
        for label in axes["b"].get_yticklabels() if label.get_visible()
    ]
    c_tick_boxes = [
        label.get_window_extent(renderer)
        for label in axes["c"].get_yticklabels() if label.get_visible()
    ]
    b_labels = mpl.transforms.Bbox.union(b_tick_boxes)
    c_labels = mpl.transforms.Bbox.union(c_tick_boxes)
    gap_a_to_b_labels = _bbox_gap_mm(a_right, b_labels, fig)
    gap_b_to_c_labels = _bbox_gap_mm(b_axis, c_labels, fig)
    pixels_per_mm = fig.dpi / 25.4
    c_right_margin_mm = float((canvas.x1 - c_axis.x1) / pixels_per_mm)
    if gap_a_to_b_labels < 2.0:
        raise AssertionError(
            f"ED4 panel-a to panel-b-label clearance is "
            f"{gap_a_to_b_labels:.2f} mm"
        )
    if gap_b_to_c_labels < 2.0:
        raise AssertionError(
            f"ED4 panel-b to panel-c-label clearance is "
            f"{gap_b_to_c_labels:.2f} mm"
        )
    if c_right_margin_mm < 4.0 - 1e-6:
        raise AssertionError(
            f"ED4 panel-c right margin is {c_right_margin_mm:.2f} mm"
        )

    legend_box = source_legend.get_window_extent(renderer)
    a_mean_box = axes["a_mean"].get_window_extent(renderer)
    if (
        legend_box.x0 < a_mean_box.x0
        or legend_box.x1 > a_mean_box.x1
        or legend_box.y0 < a_mean_box.y0
        or legend_box.y1 > a_mean_box.y1
    ):
        raise AssertionError("ED4 source legend is not contained in panel a")
    callout_box = callout.get_window_extent(renderer)
    if not (
        a_right.x0 <= callout_box.x0
        and callout_box.x1 <= a_right.x1
        and a_right.y0 <= callout_box.y0
        and callout_box.y1 <= a_right.y1
    ):
        raise AssertionError(
            "ED4 Ir/TiN callout is not contained in panel a: "
            f"callout={callout_box.bounds!r}; axis={a_right.bounds!r}"
        )

    rendered_text = " ".join(
        text.get_text() for text in fig.findobj(mpl.text.Text)
    )
    forbidden = (
        "unit: source", "descriptive block deletion",
        "Panel a reports the paired MEAN",
    )
    leaked = [value for value in forbidden if value in rendered_text]
    if leaked:
        raise AssertionError(f"ED4 explanatory footer/unit note leaked: {leaked}")
    return {
        "artist_bounds_within_canvas": True,
        "panel_a_to_b_label_clearance_mm": round(gap_a_to_b_labels, 3),
        "panel_b_to_c_label_clearance_mm": round(gap_b_to_c_labels, 3),
        "panel_c_right_margin_mm": round(c_right_margin_mm, 3),
        "source_legend_contained_in_panel_a": True,
        "Ir_TiN_callout_contained_in_panel_a": True,
        "explanatory_footer_removed": True,
        "unit_notes_removed": True,
    }


def main() -> None:
    parser = common_parser(__doc__ or "Build Extended Data robustness figure")
    parser.add_argument(
        "--influence-json", type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate11_primary_reproduction.json")
    parser.add_argument(
        "--loso", type=Path,
        default=ROOT / "analysis" / "tables"
        / "ED_table3b_leave_one_source_out.csv")
    parser.add_argument(
        "--shared-block-loo", type=Path,
        default=ROOT / "analysis" / "tables"
        / "ED_table3c_leave_one_shared_provenance_block_out.csv")
    parser.add_argument(
        "--registry", type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv")
    parser.add_argument(
        "--facility-relations", type=Path,
        default=ROOT / "analysis" / "registries"
        / "facility_relation_registry.csv")
    args = parser.parse_args()
    input_paths = tuple(path.resolve() for path in (
        args.influence_json, args.loso, args.shared_block_loo, args.registry,
        args.facility_relations))
    (
        group_rows, loso, block, mapping, facility_relation, diagnostic,
        full_reference, paths,
    ) = _load_inputs(*input_paths)
    assertions = _validate(
        group_rows, loso, block, facility_relation, diagnostic,
        full_reference,
    )
    if args.check_only:
        print(f"{STEM}: 18 configuration-group, 3 source and 2 conservative "
              "shared-provenance-block omissions verified; physical-facility "
              "uncertainty retained; no files written")
        return
    output_dir = args.output_dir.resolve()
    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    group_rows_out = group_rows.copy()
    if "note" in group_rows_out.columns:
        group_rows_out["note"] = (
            "Post-hoc configuration-group deletion diagnostic; the 18-deletion "
            "scan is not multiplicity-corrected. The selected minimum quantifies "
            "the influence of Ir/TiN and is not evidence of a method difference."
        )
    group_rows_out["statistical_status"] = (
        "within-deletion complete-enumeration sensitivity calculation under "
        "hypothetical group-level sign invariance; post-hoc scan; no inferential ranking"
    )
    group_rows_out["remaining_equally_weighted_configuration_groups"] = 17
    group_rows_out["source_marker_shape"] = group_rows_out["source_id"].map({
        "UCT_Prague_2024": "circle",
        "OEDI_8567": "square",
        "CharlesU_2024": "triangle",
    })
    group_rows_out["marker_colour_role"] = np.where(
        group_rows_out["omitted_configuration_group"].eq(INFLUENTIAL),
        "orange direct-callout group", "blue source-membership marker",
    )
    full_reference_out = pd.DataFrame([{
        "full_sample_mean_difference_mV":
            full_reference["full_sample_mean_difference_mV"],
        "full_sample_Holm_adjusted_P":
            full_reference["full_sample_Holm_adjusted_P"],
        "reference_population": "all 18 configuration groups",
        "reference_line_style": "grey dashed vertical line",
        "stem_interpretation": (
            "grey stem connects each deletion estimate to the corresponding "
            "all-group reference; not an uncertainty interval"
        ),
        "delta_RMSE_definition": "RMSE_target-only minus RMSE_ridge",
        "negative_value_interpretation":
            "lower reconstruction error for target-only",
    }])
    loso_out = loso.copy()
    block_out = block.copy()
    for descriptive in (loso_out, block_out):
        descriptive["delta_RMSE_definition"] = (
            "RMSE_target-only minus RMSE_ridge"
        )
        descriptive["zero_line_interpretation"] = "equal RMSE"
        descriptive["stem_interpretation"] = (
            "grey stem connects zero to the deletion estimate; "
            "not an uncertainty interval"
        )
        descriptive["new_P_value_calculated"] = False
    write_source_data([
        ("a full-18-group reference", paths[0], full_reference_out),
        ("a configuration-group deletion", paths[0], group_rows_out),
        ("b source LOSO", paths[1], loso_out),
        ("c shared-provenance-block deletion", paths[2], block_out),
        ("a registry mapping", paths[3], mapping),
        ("facility relation registry", paths[4], facility_relation),
    ], source_data_path)
    fig, layout_metrics = _build_figure(
        group_rows, loso, block, full_reference
    )
    assertions.update(layout_metrics)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig, stem=STEM, output_dir=output_dir, source_inputs=paths,
        source_data_path=source_data_path, script_path=Path(__file__),
        assertions=assertions,
    )
    print("\n".join(f"{key}: {value}" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
