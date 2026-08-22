#!/usr/bin/env python3
"""Build Main Figure 5: external scope and bounded dynamic-profile evidence.

Panels a--c show operating-space coverage, a retrospective same-contract
comparison on source-disjoint but outcome-inspected records, and the metadata
and scoring-support boundary of those records. Panel d reports the bounded
static-to-dynamic calculation on four channels from one shared laboratory rig
and profile. Timing and economic counterfactuals are outside this display.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figure5_external_scope_panels as plot_core
from figure_common import (
    C,
    ROOT,
    clean_axis,
    common_parser,
    make_figure,
    observed_min_font,
    panel_label,
    read_csv,
    save_bundle,
    sha256_file,
    write_source_data,
)


STEM = "Figure5_external_scope"
SOURCE_DATA_NAME = f"{STEM}_source_data.csv"
RETROSPECTIVE_CONTRACT = "retrospective_regime_experiment_K3"
SOURCE_LABELS = {
    "Brundiers_LUH_2025": "Brundiers",
    "Krammer_AIT_2026": "Krammer",
    "Tan_NatComm_2025": "Tan",
}
PLOT_CORE_SCRIPT = Path(plot_core.__file__).resolve()


def _expect_close(
    actual: float,
    expected: float,
    *,
    label: str,
    atol: float = 1e-9,
) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_scope_data(input_root: Path) -> dict[str, object]:
    """Load and validate only the inputs consumed by panels a--c."""
    coverage, coverage_path = read_csv(
        input_root,
        "fig5a_coverage.csv",
        [
            "evidence_tier",
            "source",
            "curve_id",
            "T_K",
            "P_bar",
            "p_status",
            "P_display_bar",
            "counting_unit",
            "physical_unit_status",
        ],
    )
    external, external_path = read_csv(
        input_root,
        "fig5b_external_per_source.csv",
        [
            "source",
            "n_groups",
            "ridge_median",
            "comp_median",
            "diff_median",
            "contract_id",
            "estimand",
            "source_artifact",
        ],
    )
    evidence_path = (
        input_root.parents[1] / "tables" / "ED_table5_external_ledger.csv"
    )
    window_path = (
        ROOT / "results" / "calibration" / "external_window_sensitivity.json"
    )
    fz_summary_path = (
        ROOT / "results" / "publication" / "endpoint"
        / "fzj_bounded_application" / "summary.json"
    )
    if not evidence_path.is_file():
        raise FileNotFoundError(evidence_path)
    evidence = pd.read_csv(evidence_path)
    window = _load_json(window_path)
    fz_summary = _load_json(fz_summary_path)

    if len(coverage) != 40:
        raise AssertionError(f"coverage row count: {len(coverage)} != 40")
    if set(coverage["p_status"]) != {
        "reported",
        "source-documented nominal",
        "method-inferred nominal",
    }:
        raise AssertionError("Unexpected pressure-status vocabulary")
    if not coverage["counting_unit"].str.contains(
        "NOT a physical cell/unit",
        regex=False,
    ).all():
        raise AssertionError(
            "Coverage counts are not uniformly labelled as curve records"
        )
    expected_coverage = {
        ("reported", "T1", "CharlesU_2024"): 4,
        ("reported", "T1", "OEDI_8567"): 12,
        ("reported", "T1", "UCT_Prague_2024"): 7,
        ("reported", "T2", "NREL_MC250"): 1,
        ("reported", "T3", "Brundiers_LUH_2025"): 4,
        (
            "method-inferred nominal",
            "T3",
            "Krammer_AIT_2026",
        ): 6,
        ("source-documented nominal", "T3", "Tan_NatComm_2025"): 2,
        ("source-documented nominal", "T4", "FZJ_wind"): 4,
    }
    observed_coverage = coverage.groupby(
        ["p_status", "evidence_tier", "source"],
        observed=True,
    ).size().to_dict()
    if observed_coverage != expected_coverage:
        raise AssertionError(
            f"Coverage composition changed: {observed_coverage}"
        )

    external = (
        external.set_index("source", drop=False)
        .loc[list(SOURCE_LABELS)]
        .reset_index(drop=True)
    )
    expected_retrospective = {
        "Brundiers_LUH_2025": (4, 18.948, 14.364, -5.038),
        "Krammer_AIT_2026": (6, 36.253, 5.890, -30.069),
        "Tan_NatComm_2025": (2, 8.989, 8.103, -0.886),
    }
    for source, expected in expected_retrospective.items():
        row = external.loc[external["source"].eq(source)].iloc[0]
        if int(row["n_groups"]) != expected[0]:
            raise AssertionError(f"{source}: retrospective group count changed")
        for column, value in zip(
            ("ridge_median", "comp_median", "diff_median"),
            expected[1:],
        ):
            _expect_close(row[column], value, label=f"{source} {column}")
        if row["contract_id"] != RETROSPECTIVE_CONTRACT:
            raise AssertionError(f"{source}: retrospective contract changed")

    if float(window.get("window_J_Acm2", -1)) != 0.1:
        raise AssertionError("External window threshold changed")
    if not str(
        window.get("analysis_status", {}).get("window_restricted", "")
    ).startswith("post-hoc"):
        raise AssertionError(
            "Window-restricted analysis is no longer marked post-hoc"
        )
    expected_window_medians = {
        "Brundiers_LUH_2025": (4, 20.52, 34.82, 32.67),
        "Krammer_AIT_2026": (6, 30.15, 3.04, 27.60),
        "Tan_NatComm_2025": (2, 4.79, 3.56, 4.82),
    }
    eligibility_rows: list[dict[str, object]] = []
    for source, expected in expected_window_medians.items():
        block = window["per_source"][source]
        n_curves = int(block["n_curves"])
        if n_curves != expected[0] or len(block["per_curve"]) != n_curves:
            raise AssertionError(f"{source}: external curve count changed")
        for key, target in zip(
            (
                "median_full_curve_mV",
                "median_within_window_mV",
                "median_full_anchors_on_window_test_mV",
            ),
            expected[1:],
        ):
            _expect_close(
                block[key],
                target,
                label=f"{source} {key}",
                atol=0.005,
            )
        eligible_window = sum(
            item.get("skip_window") is None
            and int(item["n_points_in_window"]) >= 4
            for item in block["per_curve"].values()
        )
        eligible_full = sum(
            item.get("skip_full") is None
            and int(item["n_test_full_curve"]) > 0
            for item in block["per_curve"].values()
        )
        eligible_full_anchor_window_test = sum(
            item.get("skip_full") is None
            and item.get("skip_window") is None
            and np.isfinite(
                float(item["ridge_full_anchors_on_window_test_mV"])
            )
            for item in block["per_curve"].values()
        )
        ledger = evidence.loc[evidence["source"].eq(source)]
        if len(ledger) != n_curves:
            raise AssertionError(
                f"{source}: metadata-ledger curve count changed"
            )
        pressure_reported = bool(
            ledger["pressure_status"].eq("as reported by source").all()
        )
        pressure_classes = set(
            ledger["pressure_evidence_status"].astype(str)
        )
        if pressure_classes == {"reported_numeric"}:
            pressure_basis = "direct"
        elif pressure_classes == {"source_documented_atmospheric"}:
            pressure_basis = "source"
        elif pressure_classes == {"method_inferred_ambient"}:
            pressure_basis = "inferred"
        else:
            raise AssertionError(
                f"{source}: mixed pressure-evidence classes "
                f"{pressure_classes}"
            )
        geometry_reported = bool(
            ledger["area_geometry_assumption"]
            .eq("as reported by source")
            .all()
        )
        eligibility_rows.append({
            "source": source,
            "source_label": SOURCE_LABELS[source],
            "n_curve_records": n_curves,
            "eligible_full_curve": eligible_full,
            "eligible_window_restricted": eligible_window,
            "eligible_full_anchor_window_test": (
                eligible_full_anchor_window_test
            ),
            "pressure_reported": pressure_reported,
            "pressure_basis": pressure_basis,
            "geometry_as_reported": geometry_reported,
            "window_threshold_A_cm2": window["window_J_Acm2"],
            "window_analysis_status": (
                window["analysis_status"]["window_restricted"]
            ),
        })
    external_eligibility = pd.DataFrame(eligibility_rows)
    if int(external_eligibility["n_curve_records"].sum()) != 12:
        raise AssertionError("External eligibility total changed")

    relevant_sources = set(SOURCE_LABELS)
    evidence_external = evidence.loc[
        evidence["source"].isin(relevant_sources)
    ].copy()
    if set(evidence_external["source"]) != relevant_sources:
        raise AssertionError(
            "External evidence ledger does not cover all displayed sources"
        )
    if not evidence_external["prior_exposure"].str.contains(
        "post-selection",
        case=False,
    ).all():
        raise AssertionError(
            "Post-selection evidence ceiling missing from external ledger"
        )
    if not evidence_external["prior_exposure"].str.contains(
        "outcome inspected",
        case=False,
    ).all():
        raise AssertionError(
            "Outcome-inspected qualifier missing from external ledger"
        )

    coverage_export = coverage.copy()
    coverage_export["T_C_derived"] = coverage_export["T_K"] - 273.15
    coverage_export["plot_pressure_role"] = (
        "numerical pressure axis (P_display_bar); source-specific evidence "
        "class retained in the external-evidence ledger"
    )
    external_export = external.loc[
        :,
        [
            "source",
            "n_groups",
            "ridge_median",
            "comp_median",
            "diff_median",
            "contract_id",
            "estimand",
            "source_artifact",
        ],
    ].copy()
    external_export["estimand"] = external_export["estimand"].astype(str).str.replace(
        "frozen all-OEDI regime prior",
        "fixed all-OEDI source fit",
        regex=False,
    )
    external_export["figure_role"] = (
        "panel b retrospective same-contract source medians"
    )
    external_export["difference_estimand"] = (
        "median of within-group paired differences "
        "(free target-only minus ridge); not the difference between "
        "the two marginal source medians"
    )
    eligibility_export = external_eligibility.copy()
    eligibility_export["figure_role"] = (
        "panel c record-level scoring-support and metadata boundaries"
    )
    evidence_export = evidence_external.copy()
    evidence_export["figure_role"] = (
        "validation of source-disjoint, post-selection and "
        "outcome-inspected evidence ceiling"
    )

    if fz_summary.get("analysis_status") != "technically_completed":
        raise AssertionError("FZ-Juelich bounded calculation is not complete")
    fz_primary = fz_summary["primary_direct_handoff_charge_pooled"]
    if fz_primary.get("status") != "technically_completed":
        raise AssertionError("FZ-Juelich primary direct-handoff block is incomplete")
    expected_fz = {
        2: (7.653611132490263, 12.152116824558011, 4.4985056920677485),
        3: (6.047407551935875, 9.203472220255998, 3.1560646683201233),
        4: (6.840074795297606, 11.199548967672989, 4.3594741723753825),
        5: (15.068793808900948, 30.467843484022667, 15.399049675121719),
    }
    fz_rows: list[dict[str, object]] = []
    fz_support = fz_summary["primary_direct_handoff_support_attrition"]["per_cell"]
    for cell in (2, 3, 4, 5):
        row = fz_primary["per_cell"][str(cell)]
        support = fz_support[str(cell)]
        dense_mV = 1e3 * float(row["eV_dense_V"])
        sparse_mV = 1e3 * float(row["eV_K3_V"])
        delta_mV = 1e3 * float(row["delta_eV_K3_minus_dense_V"])
        for observed, expected, label in zip(
            (dense_mV, sparse_mV, delta_mV),
            expected_fz[cell],
            ("dense", "K3", "delta"),
        ):
            _expect_close(
                observed,
                expected,
                label=f"FZ cell {cell} {label}",
                atol=1e-10,
            )
        if delta_mV <= 0:
            raise AssertionError("Every FZ channel must retain its observed positive delta")
        fz_rows.append({
            "cell_channel": cell,
            "dense_error_mV": dense_mV,
            "K3_error_mV": sparse_mV,
            "delta_error_mV": delta_mV,
            "K3_dense_displacement_mV": 1e3 * float(row["dV_K3_dense_V"]),
            "delta_energy_bias_percentage_point": (
                100 * float(row["delta_bE_K3_minus_dense_fraction"])
            ),
            "qc_valid_time_percent": 100 * float(support["qc_valid_time_fraction"]),
            "common_support_charge_percent_of_QC": (
                100 * float(support["support_charge_fraction_of_U_QC"])
            ),
            "primary_dynamic_blocks": ";".join(row["blocks"]),
            "population_role": (
                "channel on one shared laboratory rig/profile; "
                "not an independent population replicate"
            ),
        })
    fz = pd.DataFrame(fz_rows)
    fz_export = fz.copy()
    fz_export["figure_role"] = (
        "panel d paired dense versus K3 static-to-dynamic absolute voltage error"
    )

    return {
        "coverage": coverage,
        "external": external,
        "external_eligibility": external_eligibility,
        "coverage_export": coverage_export,
        "external_export": external_export,
        "eligibility_export": eligibility_export,
        "evidence_export": evidence_export,
        "fz": fz,
        "fz_export": fz_export,
        "paths": {
            "coverage": coverage_path,
            "external": external_path,
            "window": window_path,
            "evidence": evidence_path,
            "fz_summary": fz_summary_path,
        },
    }


def draw_panel_d(ax, fz: pd.DataFrame) -> None:
    """Paired per-channel bounded static-to-dynamic errors."""
    panel_label(ax, "d", x=-0.12, y=1.04)
    clean_axis(ax)
    cells = fz["cell_channel"].astype(int).to_numpy()
    y = np.arange(len(cells), dtype=float)
    dense = fz["dense_error_mV"].to_numpy(float)
    sparse = fz["K3_error_mV"].to_numpy(float)
    delta = fz["delta_error_mV"].to_numpy(float)

    for yi, x0, x1 in zip(y, dense, sparse):
        ax.plot([x0, x1], [yi, yi], color=C["pale_grey"], linewidth=1.2, zorder=1)
    ax.scatter(
        dense, y, s=30, marker="o", facecolor=C["blue"], edgecolor=C["blue"],
        linewidth=0.7, zorder=3, label="dense static",
    )
    ax.scatter(
        sparse, y, s=32, marker="s", facecolor=C["orange"], edgecolor=C["orange"],
        linewidth=0.7, zorder=3, label="three-anchor static",
    )
    for yi, x1, change in zip(y, sparse, delta):
        ax.text(
            x1 + 0.8, yi, rf"$\Delta$ {change:.1f}",
            ha="left", va="center", fontsize=5.4, color=C["ink"],
        )
    ax.set_yticks(y, [f"Cell {cell}" for cell in cells])
    ax.invert_yaxis()
    ax.set_xlim(0, 35)
    ax.set_xticks(np.arange(0, 36, 10))
    ax.set_xlabel("Charge-weighted absolute voltage error (mV)")
    ax.grid(axis="x", color=C["pale_grey"], linewidth=0.55, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
                   markerfacecolor=C["blue"], markeredgecolor=C["blue"],
                   label="dense static"),
            Line2D([0], [0], marker="s", linestyle="none", markersize=4.2,
                   markerfacecolor=C["orange"], markeredgecolor=C["orange"],
                   label="three-anchor static"),
        ],
        loc="upper right", frameon=False, ncol=1, fontsize=5.3,
        handletextpad=0.4, borderaxespad=0.3,
    )


def build_figure(data: dict[str, object]):
    """Lay out external evidence and one bounded dynamic-profile panel."""
    fig = make_figure(134.0)
    outer = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.982,
        bottom=0.080,
        top=0.955,
        width_ratios=[1.03, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.24,
        hspace=0.26,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, 0])
    ax_d = fig.add_subplot(outer[1, 1])

    plot_core.draw_panel_a(ax_a, data["coverage"])
    plot_core.draw_panel_b(ax_b, data["external"])
    plot_core.draw_panel_c(ax_c, data["external_eligibility"])
    draw_panel_d(ax_d, data["fz"])
    return fig


def _record_implementation_dependency(manifest_path: Path) -> None:
    """Bind the imported panel drawing implementation to the manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["implementation_dependencies"] = [{
        "path": PLOT_CORE_SCRIPT.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(PLOT_CORE_SCRIPT),
        "bytes": PLOT_CORE_SCRIPT.stat().st_size,
        "role": "vector drawing primitives for external-scope panels a--c",
    }]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = common_parser(__doc__ or "Build Main Figure 5")
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    data = load_scope_data(input_root)

    if args.check_only:
        print(json.dumps(
            {
                "figure": STEM,
                "status": "panels a-d inputs and contracts verified",
                "coverage_curve_records": len(data["coverage"]),
                "external_curve_records": int(
                    data["external_eligibility"][
                        "n_curve_records"
                    ].sum()
                ),
                "panel_count": 4,
                "timing_or_counterfactual_panel": False,
                "bounded_dynamic_profile_channels": 4,
            },
            indent=2,
            sort_keys=True,
        ))
        return 0

    source_data_path = (
        output_dir / "source_data" / SOURCE_DATA_NAME
    )
    paths = data["paths"]
    write_source_data(
        [
            ("a: operating-space coverage", paths["coverage"], data["coverage_export"]),
            (
                "b: retrospective same-contract comparison",
                paths["external"],
                data["external_export"],
            ),
            (
                "c: scoring-support and metadata boundaries",
                paths["window"],
                data["eligibility_export"],
            ),
            (
                "a-c: external evidence ceiling",
                paths["evidence"],
                data["evidence_export"],
            ),
            (
                "d: bounded laboratory dynamic-profile calculation",
                paths["fz_summary"],
                data["fz_export"],
            ),
        ],
        source_data_path,
    )

    fig = build_figure(data)
    minimum_font = observed_min_font(fig)
    input_paths = [
        paths["coverage"],
        paths["external"],
        paths["window"],
        paths["evidence"],
        paths["fz_summary"],
    ]
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=input_paths,
        source_data_path=source_data_path,
        script_path=Path(__file__),
        assertions={
            "minimum_font_pt_observed": round(minimum_font, 3),
            "panel_count": 4,
            "timing_panel_included": False,
            "counterfactual_input_consumed": False,
            "coverage_rows": 40,
            "coverage_counting_unit": (
                "curve record; not independent physical cell/unit"
            ),
            "coverage_records_on_numerical_pressure_axis": 40,
            "panel_b_contract": RETROSPECTIVE_CONTRACT,
            "panel_b_model_series": [
                "ridge residual",
                "free target-only fit",
            ],
            "panel_b_difference_estimand": (
                "median within-group paired difference; "
                "not difference of marginal medians"
            ),
            "external_curve_records": 12,
            "external_full_curve_eligible_records": 12,
            "external_window_restricted_eligible_records": 12,
            "external_window_analysis_status": "post-hoc exploratory",
            "nominal_1bar_sources": ["Krammer", "Tan", "FZJ"],
            "pressure_evidence_classes": [
                "reported_numeric",
                "source_documented_atmospheric",
                "method_inferred_ambient",
            ],
            "external_evidence_ceiling": (
                "source-disjoint but post-selection and outcome-inspected; "
                "descriptive only"
            ),
            "bounded_dynamic_profile_channels": 4,
            "bounded_dynamic_profile_primary_blocks": [
                "D0", "D2", "D4", "D5", "D6", "D7",
            ],
            "bounded_dynamic_profile_all_delta_error_positive": True,
            "bounded_dynamic_profile_population_role": (
                "four channels on one shared laboratory rig/profile; "
                "descriptive only"
            ),
        },
    )
    _record_implementation_dependency(outputs["manifest"])
    print(json.dumps(
        {key: path.as_posix() for key, path in outputs.items()},
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
