#!/usr/bin/env python3
"""Build Extended Data Figure 5: external estimand and metadata audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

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
    write_source_data,
)


STEM = "ED_Figure5_external_audit"
SOURCE_DATA_NAME = "ED_Figure5_source_data.csv"
SOURCE_LABELS = {
    "Brundiers_LUH_2025": "Brundiers",
    "Krammer_AIT_2026": "Krammer",
    "Tan_NatComm_2025": "Tan",
}
METADATA_SOURCES = {
    "NREL_MC250": "NREL stack",
    **SOURCE_LABELS,
}
METADATA_ROLES = {
    "NREL_MC250": "timing (T2)",
    "Brundiers_LUH_2025": "external (T3)",
    "Krammer_AIT_2026": "external (T3)",
    "Tan_NatComm_2025": "external (T3)",
}


def _expect(actual: float, expected: float, label: str, atol: float = 0.005) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def load_data(input_root: Path) -> dict[str, object]:
    crosswalk, crosswalk_path = read_csv(
        input_root,
        "fig5b_external_per_source.csv",
        [
            "source", "n_groups", "ridge_median", "comp_median", "diff_median",
            "contract_id", "estimand", "canonical_ridge_mV",
            "canonical_contract_id", "canonical_estimand",
        ],
    )
    crosswalk = crosswalk.set_index("source", drop=False).loc[list(SOURCE_LABELS)].reset_index(drop=True)
    crosswalk["estimand"] = crosswalk["estimand"].astype(str).str.replace(
        "frozen all-OEDI regime prior",
        "fixed all-OEDI source fit",
        regex=False,
    )
    crosswalk["canonical_estimand"] = (
        crosswalk["canonical_estimand"]
        .astype(str)
        .str.replace("three-source prior", "three-source fit", regex=False)
        .str.replace("full anchor rule", "full-range anchor rule", regex=False)
        .str.replace(
            "different prior/anchor/support",
            "different source fit/anchor rule/support",
            regex=False,
        )
    )
    if crosswalk["contract_id"].nunique() != 1 or crosswalk["contract_id"].iloc[0] != "retrospective_regime_experiment_K3":
        raise AssertionError("Retrospective external contract changed")
    if not crosswalk["canonical_contract_id"].str.startswith("canonical_external_transfer").all():
        raise AssertionError("Three-source-prior full-anchor external contract changed")
    if (crosswalk["contract_id"] == crosswalk["canonical_contract_id"]).any():
        raise AssertionError("Distinct external estimands were collapsed")

    window_path = ROOT / "results" / "calibration" / "external_window_sensitivity.json"
    window = json.loads(window_path.read_text(encoding="utf-8"))
    if float(window["window_J_Acm2"]) != 0.1:
        raise AssertionError("Window threshold changed")
    if not window["analysis_status"]["window_restricted"].startswith("post-hoc"):
        raise AssertionError("Window analysis status changed")

    source_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    expected = {
        "Brundiers_LUH_2025": (4, 20.52, 34.82, 32.67),
        "Krammer_AIT_2026": (6, 30.15, 3.04, 27.60),
        "Tan_NatComm_2025": (2, 4.79, 3.56, 4.82),
    }
    for source, values in expected.items():
        block = window["per_source"][source]
        if int(block["n_curves"]) != values[0]:
            raise AssertionError(f"{source}: curve count changed")
        _expect(block["median_full_curve_mV"], values[1], f"{source} full")
        _expect(block["median_within_window_mV"], values[2], f"{source} window")
        _expect(block["median_full_anchors_on_window_test_mV"], values[3], f"{source} transfer")
        source_rows.append({
            "source": source,
            "source_label": SOURCE_LABELS[source],
            "n_curve_records": values[0],
            "full_curve_median_mV": block["median_full_curve_mV"],
            "window_anchor_window_score_median_mV": block["median_within_window_mV"],
            "full_anchor_window_score_median_mV": block["median_full_anchors_on_window_test_mV"],
            "window_threshold_A_cm2": window["window_J_Acm2"],
            "analysis_status": window["analysis_status"]["window_restricted"],
        })
        for curve_id, row in block["per_curve"].items():
            curve_rows.append({
                "source": source,
                "source_label": SOURCE_LABELS[source],
                "curve_id": curve_id,
                "ridge_full_curve_mV": row["ridge_full_curve_mV"],
                "ridge_window_restricted_mV": row["ridge_within_window_mV"],
                "ridge_full_anchors_scored_in_window_mV": row["ridge_full_anchors_on_window_test_mV"],
                "n_points": row["n_points"],
                "n_points_in_window": row["n_points_in_window"],
                "full_anchor_currents_A_cm2": " | ".join(str(v) for v in row["adaptation_currents_full_curve_Acm2"]),
                "window_anchor_currents_A_cm2": " | ".join(str(v) for v in row["adaptation_currents_within_window_Acm2"]),
            })
    source_summary = pd.DataFrame(source_rows)
    per_curve = pd.DataFrame(curve_rows)
    if len(per_curve) != 12:
        raise AssertionError("External curve-record count changed")
    recomputed_source_medians: dict[str, dict[str, float]] = {}
    crosswalk_index = crosswalk.set_index("source")
    summary_index = source_summary.set_index("source")
    for source in SOURCE_LABELS:
        raw = per_curve.loc[per_curve["source"].eq(source)]
        summary = summary_index.loc[source]
        cross = crosswalk_index.loc[source]
        if len(raw) != int(summary["n_curve_records"]):
            raise AssertionError(f"{source}: per-curve/source-summary count mismatch")
        if len(raw) != int(cross["n_groups"]):
            raise AssertionError(f"{source}: crosswalk groups/per-curve records mismatch")
        medians = {
            "full_curve": float(raw["ridge_full_curve_mV"].median()),
            "window_restricted": float(raw["ridge_window_restricted_mV"].median()),
            "full_anchors_window_score": float(
                raw["ridge_full_anchors_scored_in_window_mV"].median()
            ),
        }
        _expect(medians["full_curve"], summary["full_curve_median_mV"],
                f"{source} raw/summary full")
        _expect(medians["window_restricted"],
                summary["window_anchor_window_score_median_mV"],
                f"{source} raw/summary window")
        _expect(medians["full_anchors_window_score"],
                summary["full_anchor_window_score_median_mV"],
                f"{source} raw/summary transfer")
        _expect(cross["canonical_ridge_mV"], summary["full_curve_median_mV"],
                f"{source} canonical cross-panel identity")
        recomputed_source_medians[SOURCE_LABELS[source]] = {
            key: round(value, 2) for key, value in medians.items()
        }

    ledger_path = input_root.parents[1] / "tables" / "ED_table5_external_ledger.csv"
    registry_path = input_root.parents[1] / "registries" / "experimental_unit_registry.csv"
    ledger_all = pd.read_csv(ledger_path)
    ledger = ledger_all.loc[ledger_all["source"].isin(SOURCE_LABELS)].copy()
    if len(ledger) != 12:
        raise AssertionError("External metadata-ledger rows changed")
    if not ledger["prior_exposure"].str.contains("outcome inspected", case=False).all():
        raise AssertionError("Outcome-inspected ceiling missing")

    metadata_ledger = ledger_all.loc[ledger_all["source"].isin(METADATA_SOURCES)].copy()
    registry_all = pd.read_csv(registry_path)
    registry = registry_all.loc[registry_all["source"].isin(METADATA_SOURCES)].copy()
    if len(metadata_ledger) != 13 or len(registry) != 13:
        raise AssertionError("T2/T3 metadata rows changed")
    required_pressure_evidence = {
        "pressure_evidence_status",
        "pressure_evidence_source",
        "pressure_evidence_locator",
        "pressure_value_basis",
    }
    if not required_pressure_evidence.issubset(metadata_ledger.columns):
        raise AssertionError("Pressure-evidence provenance fields are missing")
    joined = metadata_ledger.merge(
        registry[[
            "source", "curve_id", "device_stack", "physical_unit_status",
            "pressure_status", "area_geometry_assumption", "manuscript_role",
        ]],
        on=["source", "curve_id"], how="left", validate="one_to_one",
        suffixes=("_ledger", "_registry"),
    )
    if joined["device_stack"].isna().any():
        raise AssertionError("Experimental-unit registry join failed")
    if not joined["physical_unit_status"].str.contains("unresolved", case=False).all():
        raise AssertionError("Physical-unit uncertainty was lost")
    if set(joined["device_stack"].str.lower()) != {"electrolyzer"}:
        raise AssertionError("Device class changed")
    if not joined["pressure_status_ledger"].eq(joined["pressure_status_registry"]).all():
        raise AssertionError("Pressure status differs between ledgers")
    if not joined["area_geometry_assumption_ledger"].eq(
        joined["area_geometry_assumption_registry"]
    ).all():
        raise AssertionError("Geometry status differs between ledgers")

    metadata_rows = []
    for source, source_label in METADATA_SOURCES.items():
        block = joined.loc[joined["source"].eq(source)]
        statuses = sorted(set(block["pressure_status_ledger"].astype(str)))
        evidence_classes = sorted(
            set(block["pressure_evidence_status"].astype(str))
        )
        geometry = sorted(set(block["area_geometry_assumption_ledger"].astype(str)))
        if evidence_classes == ["reported_numeric"]:
            pressure_basis = "direct"
        elif evidence_classes == ["source_documented_atmospheric"]:
            pressure_basis = "source"
        elif evidence_classes == ["method_inferred_ambient"]:
            pressure_basis = "inferred"
        else:
            raise AssertionError(
                f"{source}: mixed pressure-evidence classes {evidence_classes}"
            )
        metadata_rows.append({
            "source": source,
            "source_label": source_label,
            "analysis_role": METADATA_ROLES[source],
            "n_curve_records": len(block),
            "temperature_C": round(float(block["T_K"].iloc[0]) - 273.15, 1),
            "pressure_bar_abs": float(block["P_bar"].iloc[0]),
            "pressure_status": pressure_basis,
            "pressure_status_detail": "; ".join(statuses),
            "pressure_evidence_locator": "; ".join(
                sorted(set(block["pressure_evidence_locator"].astype(str)))
            ),
            "geometry_status": "reported" if geometry == ["as reported by source"] else "assumed*",
            "geometry_detail": "; ".join(geometry),
            "device_stack": "; ".join(sorted(set(block["device_stack"].astype(str)))),
            "physical_unit_status": "unresolved",
            "chemistry": "; ".join(sorted(set(block["chemistry"].astype(str)))),
            "evidence_tier": "; ".join(sorted(set(block["evidence_tier"].astype(str)))),
            "prior_exposure": "; ".join(sorted(set(block["prior_exposure"].astype(str)))),
            "claim_ceiling": "; ".join(sorted(set(block["permitted_claim"].astype(str)))),
        })
    metadata = pd.DataFrame(metadata_rows)
    metadata["metadata_source_files"] = (
        f"{ledger_path.relative_to(ROOT).as_posix()} | "
        f"{registry_path.relative_to(ROOT).as_posix()}"
    )
    nrel = metadata.loc[metadata["source"].eq("NREL_MC250")].iloc[0]
    if nrel["geometry_detail"] != "assumed N_cells=200, A_cell=1500 cm2 (stack telemetry)":
        raise AssertionError("NREL geometry assumption changed")

    return {
        "crosswalk": crosswalk,
        "source_summary": source_summary,
        "per_curve": per_curve,
        "recomputed_source_medians": recomputed_source_medians,
        "metadata": metadata,
        "paths": {
            "crosswalk": crosswalk_path,
            "window": window_path,
            "ledger": ledger_path,
            "registry": registry_path,
        },
    }


def panel_a(ax, frame: pd.DataFrame) -> None:
    panel_label(ax, "a")
    order = list(SOURCE_LABELS)
    ypos = np.arange(len(order))[::-1]
    for y, source in zip(ypos, order):
        row = frame.loc[frame["source"].eq(source)].iloc[0]
        retrospective = float(row["ridge_median"])
        canonical = float(row["canonical_ridge_mV"])
        ax.plot([retrospective, canonical], [y, y], color=C["light_grey"],
                linewidth=0.75, linestyle=(0, (2, 2)),
                solid_capstyle="round", zorder=1)
        ax.scatter(retrospective, y, marker="D", s=32,
                   facecolor=C["white"], edgecolor=C["purple"],
                   linewidth=1.0, zorder=3)
        ax.scatter(canonical, y, marker="o", s=32, color=C["blue"],
                   zorder=3)
    clean_axis(ax)
    ax.set_xlim(0, 43)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("Ridge RMSE (mV)")
    ax.set_yticks(ypos)
    ax.set_yticklabels([SOURCE_LABELS[source] for source in order])
    ax.tick_params(axis="y", length=0)
    legend = ax.legend(handles=[
        Line2D([], [], linestyle="none", marker="D", markersize=4.3,
               markerfacecolor=C["white"], markeredgecolor=C["purple"],
               label="fixed OEDI-source fit, K = 3"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.3,
               markerfacecolor=C["blue"], markeredgecolor=C["blue"],
               label="three-source fit, full-curve rule"),
    ], loc="lower right", handletextpad=0.4, labelspacing=0.35,
        borderaxespad=0.4, frameon=True, fancybox=True, framealpha=0.96,
        facecolor=C["white"], edgecolor=C["light_grey"])
    legend.get_frame().set_linewidth(0.45)


def panel_b(ax, frame: pd.DataFrame) -> None:
    panel_label(ax, "b")
    x = np.arange(3)
    labels = ["Full curve", "Window anchors\n+ window score", "Full-range anchors\n+ window score"]
    colours = [C["blue"], C["teal"], C["orange"]]
    markers = ["o", "s", "D"]
    # Markers stay coloured by analysis specification (blue/teal/orange = the
    # three columns).  Source identity is carried by a faint per-source line
    # tint plus a label at BOTH ends, and by a small constant horizontal dodge
    # that separates coincident markers.  The dodge is categorical (spec
    # columns) and never moves a marker in y, so no value is distorted.
    source_tint = {
        "Brundiers": ("#AEBFCB", "#4E6576"),
        "Krammer": ("#D2C2A2", "#7A6640"),
        "Tan": ("#A7C7BA", "#4B7A69"),
    }
    source_dodge = {"Brundiers": -0.07, "Krammer": 0.0, "Tan": 0.07}
    for row in frame.itertuples(index=False):
        label = row.source_label
        dodge = source_dodge[label]
        line_tint, label_tint = source_tint[label]
        values = [row.full_curve_median_mV, row.window_anchor_window_score_median_mV,
                  row.full_anchor_window_score_median_mV]
        ax.plot(x + dodge, values, color=line_tint, linewidth=0.8, zorder=1,
                solid_capstyle="round")
        for xpos, value, colour, marker in zip(x, values, colours, markers):
            ax.scatter(xpos + dodge, value, s=36, marker=marker, facecolor=colour,
                       edgecolor=C["white"], linewidth=0.7, zorder=3)
        ax.text(-0.15 + dodge, values[0], label, fontsize=5.5, ha="right",
                va="center", color=label_tint, fontweight="bold")
        ax.text(2.13 + dodge, values[2], label, fontsize=5.5, ha="left",
                va="center", color=label_tint, fontweight="bold")
    clean_axis(ax)
    ax.set_xlim(-0.82, 2.74)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Source-median ridge RMSE (mV)")


def panel_c(ax, frame: pd.DataFrame) -> None:
    panel_label(ax, "c")
    data = frame.loc[frame["source"].eq("Krammer_AIT_2026")].copy()
    data["short_id"] = data["curve_id"].str.replace("Krammer_MEA_", "", regex=False)
    x = np.arange(len(data))
    full = data["ridge_full_curve_mV"].to_numpy(dtype=float)
    window = data["ridge_window_restricted_mV"].to_numpy(dtype=float)
    full_anchor_window = data[
        "ridge_full_anchors_scored_in_window_mV"
    ].to_numpy(dtype=float)
    dodge = 0.12
    for xpos, a, b, c in zip(x, full, window, full_anchor_window):
        ax.plot([xpos - dodge, xpos, xpos + dodge], [a, b, c],
                color=C["light_grey"], linewidth=0.75,
                solid_capstyle="round", zorder=1)
    ax.scatter(x - dodge, full, s=32, marker="o", color=C["blue"],
               zorder=3, label="full curve")
    ax.scatter(x, window, s=30, marker="s", color=C["teal"],
               zorder=3, label="window anchors")
    ax.scatter(x + dodge, full_anchor_window, s=31, marker="D",
               color=C["orange"], edgecolor=C["white"], linewidth=0.55,
               zorder=3, label="full-range anchors")
    clean_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(data["short_id"], rotation=0)
    ax.set_xlabel("MEA curve record")
    ax.set_ylabel("Ridge RMSE (mV)")
    maximum = float(np.nanmax(np.concatenate(
        [full, window, full_anchor_window]
    )))
    ax.set_ylim(0, max(47.0, maximum + 5.5))
    legend = ax.legend(
        loc="upper center", ncol=3, columnspacing=0.65,
        handletextpad=0.28, borderaxespad=0.35, fontsize=5.5,
        frameon=True, fancybox=True, framealpha=0.96,
        facecolor=C["white"], edgecolor=C["light_grey"],
    )
    legend.get_frame().set_linewidth(0.45)


_CHIP_STYLES = {
    # face, edge, text colour, bold, dashed
    "neutral": ("#FFFFFF", C["light_grey"], C["grey"], False, False),
    "assumed": ("#FBEDE4", C["vermillion"], C["vermillion"], True, False),
    "inferred": ("#FBF1D8", C["orange"], "#8A5D00", True, False),
    "unresolved": ("#EBEEF1", C["grey"], C["grey"], False, True),
    "role_t2": ("#E7EEF4", "#9FB6C9", C["ink"], False, False),
    "role_t3": ("#F0F2F4", C["light_grey"], C["grey"], False, False),
}


def _chip(ax, cx, cy, text, *, style, fontsize=5.5, ha="center"):
    """Rounded status chip: shape (chip) + colour + explicit text (triple-encoded).

    Flagged states (assumed*, inf., unresolved) are drawn as coloured/dashed
    chips so the caveat is never colour-only; neutral states recede in white.
    """
    face, edge, tc, bold, dashed = _CHIP_STYLES[style]
    ax.text(cx, cy, text, transform=ax.transAxes, ha=ha, va="center",
            fontsize=fontsize, color=tc, fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.55",
                      facecolor=face, edgecolor=edge, linewidth=0.55,
                      linestyle=(0, (2.2, 1.6)) if dashed else "solid"))


def panel_d(ax, frame: pd.DataFrame) -> None:
    panel_label(ax, "d")
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch(
        (-0.008, 0.015), 1.016, 0.960,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        transform=ax.transAxes, facecolor="none",
        edgecolor=C["light_grey"], linewidth=0.7, zorder=0.5,
        clip_on=False))
    basis_code = {"direct": "dir.", "source": "src.", "inferred": "inf."}

    x_temp, x_pval, x_pchip = 0.385, 0.525, 0.550
    x_geo, x_unit = 0.710, 0.875
    ax.text(x_temp, 0.920, "T (°C)", transform=ax.transAxes, ha="center",
            va="center", fontsize=5.6, color=C["grey"])
    ax.text((x_pval + x_pchip) / 2, 0.920, "P (bar(a)) / basis",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=5.6, color=C["grey"])
    ax.text(x_geo, 0.920, "geometry", transform=ax.transAxes, ha="center",
            va="center", fontsize=5.6, color=C["grey"])
    ax.text(x_unit, 0.920, "unit identity", transform=ax.transAxes,
            ha="center", va="center", fontsize=5.6, color=C["grey"])

    card_h = 0.170
    top = 0.880
    gap = 0.025
    for i, row in enumerate(frame.itertuples(index=False)):
        yc = top - card_h / 2 - i * (card_h + gap)
        ax.add_patch(FancyBboxPatch(
            (0.030, yc - card_h / 2), 0.940, card_h,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            transform=ax.transAxes, facecolor="#F7F8FA",
            edgecolor=C["light_grey"], linewidth=0.55, zorder=1))
        word, tier = row.analysis_role.split(" (")
        tier = tier.rstrip(")")
        accent = C["blue"] if tier == "T2" else C["grey"]
        ax.add_patch(FancyBboxPatch(
            (0.038, yc - card_h / 2 + 0.012), 0.010, card_h - 0.024,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            transform=ax.transAxes, facecolor=accent, edgecolor="none",
            zorder=2))
        ax.text(0.062, yc + 0.032, row.source_label, transform=ax.transAxes,
                ha="left", va="center", fontsize=6.2, fontweight="bold",
                color=C["ink"], zorder=3)
        role_text = (
            "MC250 block · T2"
            if row.source == "NREL_MC250"
            else f"{word} · {tier}"
        )
        ax.text(0.062, yc - 0.034, role_text, transform=ax.transAxes,
                ha="left", va="center", fontsize=5.5, color=C["grey"],
                zorder=3)
        ax.text(x_temp, yc, f"{row.temperature_C:g}",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=5.8, color=C["ink"], zorder=3)
        ax.text(x_pval, yc, f"{row.pressure_bar_abs:g}", transform=ax.transAxes,
                ha="right", va="center", fontsize=5.8,
                color=C["ink"], zorder=3)
        if row.pressure_status == "inferred":
            _chip(ax, x_pchip, yc, basis_code[row.pressure_status],
                  style="inferred", fontsize=5.5, ha="left")
        else:
            ax.text(x_pchip, yc, basis_code[row.pressure_status],
                    transform=ax.transAxes, ha="left", va="center",
                    fontsize=5.5, color=C["grey"], zorder=3)
        if row.geometry_status == "assumed*":
            _chip(ax, x_geo, yc, "assumed",
                  style="assumed", fontsize=5.5)
        else:
            ax.text(x_geo, yc, "reported", transform=ax.transAxes,
                    ha="center", va="center", fontsize=5.5,
                    color=C["grey"], zorder=3)
        _chip(ax, x_unit, yc, row.physical_unit_status, style="unresolved",
              fontsize=5.5)

def build_figure(data: dict[str, object]):
    fig = make_figure(145.0)
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.982, bottom=0.075, top=0.955,
                            wspace=0.25, hspace=0.34)
    panel_a(fig.add_subplot(grid[0, 0]), data["crosswalk"])
    panel_b(fig.add_subplot(grid[0, 1]), data["source_summary"])
    panel_c(fig.add_subplot(grid[1, 0]), data["per_curve"])
    panel_d(fig.add_subplot(grid[1, 1]), data["metadata"])
    return fig


def main() -> None:
    parser = common_parser(__doc__)
    args = parser.parse_args()
    data = load_data(args.input_root.resolve())
    if args.check_only:
        print(json.dumps({
            "figure": STEM,
            "status": "inputs and contracts verified",
            "external_curve_records": len(data["per_curve"]),
            "contract_ids": sorted(set(data["crosswalk"]["contract_id"]) | set(data["crosswalk"]["canonical_contract_id"])),
        }, indent=2))
        return

    output_dir = args.output_dir.resolve()
    source_data_path = output_dir / "source_data" / SOURCE_DATA_NAME
    write_source_data([
        ("a: estimand cross-walk", data["paths"]["crosswalk"], data["crosswalk"]),
        ("b: source window sensitivity", data["paths"]["window"], data["source_summary"]),
        ("c: per-curve window sensitivity", data["paths"]["window"], data["per_curve"]),
        ("d: metadata ledger", data["paths"]["ledger"], data["metadata"]),
    ], source_data_path)
    fig = build_figure(data)
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=list(data["paths"].values()),
        source_data_path=source_data_path,
        script_path=Path(__file__),
        assertions={
            "minimum_font_pt_observed": round(observed_min_font(fig), 3),
            "external_curve_records": 12,
            "retrospective_contract": "retrospective_regime_experiment_K3",
            "canonical_contract_separate": True,
            "cross_contract_gap_interpreted_as_method_effect": False,
            "window_threshold_A_cm2": 0.1,
            "window_analysis_status": "post-hoc exploratory",
            "krammer_medians_mV": {"full_curve": 30.15, "window_restricted": 3.04, "full_anchors_window_score": 27.60},
            "raw_recomputed_source_medians_mV": data["recomputed_source_medians"],
            "canonical_crosswalk_equals_full_curve_summary": True,
            "panel_a_horizontal_connectors": True,
            "canonical_full_curve_marker_consistent_across_panels": True,
            "panel_c_three_specifications": True,
            "in_axis_caveat_text_removed": True,
            "nominal_1bar_sources": ["Krammer", "Tan"],
            "pressure_evidence_classes": [
                "reported_numeric",
                "source_documented_atmospheric",
                "method_inferred_ambient",
            ],
            "metadata_sources": ["NREL stack", "Brundiers", "Krammer", "Tan"],
            "device_class": "electrolyzer",
            "physical_unit_identification": "unresolved for all 13 T2/T3 curve records",
            "nrel_geometry_assumption": "N_cells=200; A_cell=1500 cm2",
            "nrel_claim_ceiling": (
                "geometry-conditional stack/cross-condition; distinct from the "
                "OEDI source and shared-provenance block; both NREL-associated; "
                "physical-facility independence unresolved"
            ),
            "external_claim_ceiling": "source-disjoint, outcome-inspected; descriptive only",
        },
    )
    print(json.dumps({key: value.as_posix() for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
