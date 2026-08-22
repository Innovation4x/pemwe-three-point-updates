"""Build hash-bound Main and Extended Data tables for the manuscript.

The script does not fit estimators. It transfers stored numerical tables,
constructs explicit presentation subsets, and derives declared aggregate
ledgers directly from saved numerical artefacts. CSV is the numerical master;
compact LaTeX fragments are generated only where a table is short enough to be
typeset legibly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import runpy
import shutil
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
PREWRITE = ROOT / "analysis"
FROZEN_TABLES = PREWRITE / "tables"
PANEL_DATA = PREWRITE / "figures" / "panel_csv"
DEFAULT_OUTPUT = ROOT / "results" / "publication" / "tables"
FIGURE_SCRIPTS = ROOT / "results" / "publication" / "figures" / "scripts"
sys.path.insert(0, str(FIGURE_SCRIPTS))
from public_provenance import (  # noqa: E402
    assert_public_provenance_value,
    public_provenance_path,
    resolve_public_provenance_path,
)

SHARED_PROVENANCE_BLOCK_BY_SYSTEM = {
    "CharlesU_2024": "Prague-ECOStor-linked",
    "OEDI_8567": "US-DOE-OEDI",
    "UCT_Prague_2024": "Prague-ECOStor-linked",
}
EXPECTED_UNADAPTED_RIDGE_MEDIANS_MV = {
    ("source", "CharlesU_2024"): 88.611,
    ("source", "OEDI_8567"): 10.993,
    ("source", "UCT_Prague_2024"): 299.088,
    ("shared provenance block", "Prague-ECOStor-linked"): 281.217,
    ("shared provenance block", "US-DOE-OEDI"): 10.993,
}
EXPECTED_UNADAPTED_RIDGE_GROUP_COUNTS = {
    ("source", "CharlesU_2024"): 4,
    ("source", "OEDI_8567"): 7,
    ("source", "UCT_Prague_2024"): 7,
    ("shared provenance block", "Prague-ECOStor-linked"): 11,
    ("shared provenance block", "US-DOE-OEDI"): 7,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(path: Path) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path


def read_csv(path: Path, required: Iterable[str] = ()) -> pd.DataFrame:
    require(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    return frame


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _escape_tex(value: object) -> str:
    text = str(value)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
        ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
        ("}", r"\}"), ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def write_latex(
    frame: pd.DataFrame,
    path: Path,
    *,
    caption: str,
    label: str,
    notes: list[str],
    column_spec: str | None = None,
) -> None:
    """Write a self-contained, editable table* fragment without hidden rounding.

    Publication-facing tables use explicit wrapping widths rather than a global
    resize operation.  This keeps the nominal 7-pt ``scriptsize`` type legible
    at final page width; long audit columns remain available in the companion
    CSV masters instead of forcing the displayed table below 5 pt.
    """
    columns = list(frame.columns)
    align = column_spec or ("l" * len(columns))
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(r"\textbf{" + _escape_tex(col) + "}" for col in columns) + r" \\",
        r"\midrule",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(_escape_tex(value) for value in row) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{_escape_tex(caption)}}}",
        rf"\label{{{_escape_tex(label)}}}",
    ])
    if notes:
        note_text = " ".join(_escape_tex(note) for note in notes)
        lines.append(rf"\par\vspace{{2pt}}\raggedright\footnotesize {note_text}")
    lines.append(r"\end{table*}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


WRAP = r">{\raggedright\arraybackslash}p"
SOURCE_LABELS = {
    "Brundiers_LUH_2025": "Brundiers et al.",
    "Krammer_AIT_2026": "Krammer et al.",
    "Tan_NatComm_2025": "Tan et al.",
}


def wrapped_columns(*widths_mm: float) -> str:
    """Return a fixed-width, left-aligned column specification."""
    return "".join(f"{WRAP}{{{width:.1f}mm}}" for width in widths_mm)


BENCHMARK_MODEL_IDS = {
    "Frozen model (zero-shot)": ("EPB",),
    "Recalibrated model": ("EPB-recal",),
    "Ridge residual (reference)": ("PIML-R(Ridge)",),
    "Neural residual": ("PIML-R(NN)",),
    "Bayesian-ridge residual": ("PIML-R(Bayes)",),
    "Gaussian-process residual (centred)": ("PIML-R(RGPR)",),
    "Physics-mean Gaussian-process residual": ("PIML-R(PhysGPR)",),
    "Physics-loss (consistency)": ("PIML-L(EPB-consistency)",),
    "Physics-loss (governing-relation residual)": ("PIML-L(PDE-residual)",),
    "Feature reuse (neural network)": ("NN+Vbase",),
    "Feature reuse (Gaussian process)": ("GPR+Vbase",),
    "Feature reuse (kernel ridge)": ("KRR+Vbase",),
    "Feature reuse (random forest)": ("RF+Vbase",),
    "Feature reuse (boosted trees)": ("XGB+Vbase",),
    "Data-only Gaussian process": ("GPR(J)",),
    "Data-only extra-trees": ("ExtraTrees",),
    "Data-only linear": ("Linear(J)",),
    "Data-only neural network": ("NN(J)",),
    "Empirical Tafel--ohmic fit": ("TO-Fit",),
    "Piecewise-linear / monotone / cubic interpolation": (
        "PiecewiseLinear", "PCHIP", "CubicSpline",
    ),
    "Backbone-free linear ridge": ("Ridge(linear)",),
    "Transformer (with / without synthetic pretraining)": (
        "Transformer-nopt", "Transformer-pre",
    ),
}


def build_benchmark_definition_master(output_dir: Path) -> tuple[Path, Path]:
    """Export exact implementation definitions for all 25 benchmark models.

    The authoritative settings registry is manually audited executable
    documentation with code-line provenance.  This builder reads that registry
    and expands its two explicitly grouped rows (interpolators and Transformer
    variants) to the exact model-id roster used by the capacity-control table;
    it does not claim that every stored numerical row was independently
    re-executed.
    """
    source = require(ROOT / "src" / "calibration" / "table_model_settings.py")
    namespace = runpy.run_path(str(source))
    settings_rows = namespace.get("ROWS_BENCH")
    if not isinstance(settings_rows, list):
        raise AssertionError("table_model_settings.py does not export ROWS_BENCH")
    extracted = {row[0]: row for row in settings_rows}
    if set(extracted) != set(BENCHMARK_MODEL_IDS):
        missing = sorted(set(BENCHMARK_MODEL_IDS).difference(extracted))
        extra = sorted(set(extracted).difference(BENCHMARK_MODEL_IDS))
        raise AssertionError(
            f"benchmark settings registry changed: missing={missing}, extra={extra}"
        )

    rows: list[dict[str, object]] = []
    prior_models = {
        "EPB", "EPB-recal",
        "PIML-R(Ridge)", "PIML-R(NN)", "PIML-R(Bayes)",
        "PIML-R(RGPR)", "PIML-R(PhysGPR)",
        "PIML-L(EPB-consistency)", "PIML-L(PDE-residual)",
        "NN+Vbase", "GPR+Vbase", "KRR+Vbase", "RF+Vbase", "XGB+Vbase",
    }
    physics_loss_models = {
        "PIML-L(EPB-consistency)", "PIML-L(PDE-residual)",
    }
    common_regime = (
        "23 spanning-anchor focal splits + 184 random-K3 + 21 low-current "
        "splits; F0 statistics use the 23 focal splits only"
    )
    for label, model_ids in BENCHMARK_MODEL_IDS.items():
        _, family, settings, seeds, provenance = extracted[label]
        for model_id in model_ids:
            if model_id == "EPB":
                target_training_data = (
                    "none at deployment; unadapted source-model prediction"
                )
            elif model_id == "Transformer-pre":
                target_training_data = (
                    "3,000-row synthetic augmented pool for pretraining; K target "
                    "anchor voltages for fine-tuning"
                )
            elif model_id in physics_loss_models:
                target_training_data = (
                    "K target anchor voltages; unlabelled/counterfactual "
                    "collocation inputs enter only the stated physics-loss term"
                )
            else:
                target_training_data = "K target anchor voltages only"

            if model_id in prior_models:
                prior_exposure = (
                    "target-specific fixed OEDI backbone: UCT/Charles use "
                    "OEDI-only direct rows; OEDI uses direct-row group-LOCO but "
                    "the all-OEDI initialization/L2 centre includes the target group"
                )
                test_exclusion = (
                    "held-out target voltages excluded from estimator fitting; "
                    "UCT/Charles are source-disjoint, whereas OEDI is not strictly "
                    "upstream-independent because of all-OEDI centre exposure"
                )
            elif model_id == "Transformer-pre":
                prior_exposure = (
                    "synthetic matlab/nrel/python_bv augmented pool only; no "
                    "measured development source and no target configuration in "
                    "pretraining; source-model input unused"
                )
                test_exclusion = (
                    "held-out target voltages excluded from fine-tuning and target "
                    "configuration absent from synthetic pretraining"
                )
            else:
                prior_exposure = (
                    "none beyond the K target anchors; source-model input "
                    "unused"
                )
                test_exclusion = (
                    "held-out target voltages excluded from fitting; no measured "
                    "source rows enter the estimator"
                )

            if model_id == "Transformer-pre":
                reproduction_scope = (
                    "implementation and seed rules are specified in the cited "
                    "code; numerical values are taken from the fixed benchmark "
                    "result table"
                )
            else:
                reproduction_scope = (
                    "anchor-regime values are reported to 0.001 mV from the "
                    "fixed benchmark result table; random-K3 and low-current "
                    "values use the corresponding fixed result rows"
                )
            rows.append({
                "model_id": model_id,
                "strategy_family": family,
                "implementation_definition": settings,
                "seed_or_ensemble_rule": seeds,
                "code_provenance": provenance,
                "target_training_data": target_training_data,
                "prior_or_source_exposure": prior_exposure,
                "target_test_exclusion": test_exclusion,
                "evaluation_regime": common_regime,
                "numerical_reproduction_scope": reproduction_scope,
            })
    frame = neutralize_public_text(pd.DataFrame(rows))
    if len(frame) != 25 or frame["model_id"].nunique() != 25:
        raise AssertionError("benchmark definition master must contain 25 unique models")
    capacity = read_csv(output_dir / "SI_Table_model_capacity_control.csv")
    expected_models = set(capacity["model"]).union({"PIML-R(Ridge)"})
    if set(frame["model_id"]) != expected_models:
        raise AssertionError(
            "definition roster does not match 24 comparators plus ridge reference"
        )
    target = output_dir / "SI_Table_benchmark_comparator_definitions.csv"
    write_csv(frame, target)
    return source, target


def write_external_crosswalk_latex(frame: pd.DataFrame, path: Path) -> None:
    """Write the external cross-contract table without conflating estimands."""
    columns = [
        "Source", "Groups", "Retrospective ridge (mV)",
        "Retrospective free fit (mV)", "Paired median delta (mV)",
        "Three-source-fit ridge, full-range anchors (mV)",
    ]
    display = frame.loc[:, [
        "source", "n_groups", "retrospective_ridge_median_mV",
        "retrospective_free_fit_median_mV", "retrospective_free_minus_ridge_mV",
        "canonical_ridge_mV",
    ]].copy()
    display["source"] = display["source"].replace(SOURCE_LABELS)
    display.columns = columns
    notes = [
        "Retrospective estimand: group-median held-out RMSE from within-curve K=3 updates under the fixed all-OEDI source fit; delta is the median of paired group differences, not the difference of the displayed marginal medians.",
        "The three-source-fit external ridge calculation with full-range anchors is a ridge-only transfer under the three-source fit and per-source held-out-support contract. Values across the two contracts are not treatment-effect contrasts.",
        "Sources: the retrospective external comparison and the separate three-source-fit/full-range-anchor external ridge calculation.",
        "External outcomes were inspected; all entries are descriptive.",
    ]
    write_latex(
        display,
        path,
        caption="External estimand cross-walk by source.",
        label="tab:ed-external-crosswalk",
        notes=notes,
        column_spec=wrapped_columns(28, 11, 28, 28, 28, 28),
    )


PUBLIC_TEXT_REPLACEMENTS = (
    ("T4_field_PEM", "T4_laboratory_profile_PEM"),
    (
        "post-selection external target (outcome inspected in prior rounds)",
        "post-selection external target selected and analysed after outcome inspection",
    ),
    (
        "broad/SI population (outcome inspected in prior rounds)",
        "broad/SI population analysed after outcome inspection",
    ),
    (
        "yes - analyzed in prior study rounds (all new subset analyses are retrospective)",
        "yes - outcomes were inspected before the reported subset analyses; "
        "all such analyses are retrospective",
    ),
    (" (contract amendment A1)", ""),
    ("laboratory-cluster", "shared-provenance-block"),
    ("laboratory cluster", "shared-provenance block"),
    ("focal A3 sensitivity block", "canonical three-anchor sensitivity block"),
    (
        "reproduced frozen/canonical primary benchmark "
        "(A3 assumption-sensitivity augmentation; retrospective; no confirmatory status)",
        "canonical benchmark; complete-enumeration sign-flip sensitivity under "
        "hypothetical group-level sign invariance; retrospective; no confirmatory status",
    ),
    (
        "anchor-K3 complete-enumeration A3 sensitivity (p_holm)",
        "canonical three-anchor complete-enumeration sign-flip sensitivity (p_holm)",
    ),
    ("A3 sensitivity at anchor only", "sign-flip sensitivity at canonical anchors only"),
    ("Frozen source model", "Unadapted source model"),
    ("zero-shot frozen source-prior prediction", "unadapted source-model prediction"),
    ("unadapted source-prior prediction", "unadapted source-model prediction"),
    ("target-specific frozen OEDI backbone", "target-specific fixed OEDI backbone"),
    ("frozen all-OEDI regime prior", "fixed all-OEDI source fit"),
    ("frozen OEDI prior", "fixed OEDI source fit"),
    ("prior-specific near-null", "fitted-state-specific near-null"),
    ("fixed-source-prior analysis", "fixed-source-model analysis"),
    ("physics-prior argument unused", "source-model input unused"),
    (
        "implicit minimum-norm prior (underdetermined at K=2)",
        "minimum-norm solution rule (underdetermined at K=2)",
    ),
    ("zero-mean residual prior", "zero GP prior mean for the residual"),
    ("frozen target-specific OEDI-prior pathway", "fixed target-specific OEDI source-fit pathway"),
    ("fixed target-specific OEDI-prior pathway", "fixed target-specific OEDI source-fit pathway"),
    (
        "frozen canonical reference arm (no new confirmatory status)",
        "unadapted reference arm",
    ),
    (
        "canonical primary-benchmark arm (K>=3 only; no new confirmatory status)",
        "primary benchmark arm (K>=3 only)",
    ),
    (
        "canonical primary-benchmark arm (no new confirmatory status)",
        "primary benchmark arm",
    ),
    ("on frozen backbone", "on the fixed backbone"),
    ("B_eff frozen at", "B_eff held fixed at"),
    (
        "fixed-alpha=0.5 two-point fit",
        "reduced fixed-slope two-point fit",
    ),
    (
        "leakage/LOSO/weighting rules must be frozen first",
        "leakage, LOSO and weighting rules must be specified before evaluation",
    ),
)


def neutralize_public_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove workflow labels without changing numerical cells or estimands."""
    result = frame.copy()
    for column in result.columns:
        if result[column].dtype != object:
            continue
        values = result[column].astype(str)
        for old, new in PUBLIC_TEXT_REPLACEMENTS:
            values = values.str.replace(old, new, regex=False)
        result[column] = values
    return result


def copy_source_table(name: str, output_name: str, output_dir: Path) -> tuple[Path, Path]:
    source = require(FROZEN_TABLES / name)
    target = output_dir / output_name
    target.parent.mkdir(parents=True, exist_ok=True)
    source_frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    if name == "SI_table_S7_estimators.csv":
        # Publication methods contain only estimators that were evaluated.
        # Unevaluated design proposals are not manuscript methods.
        source_frame = source_frame.loc[
            ~source_frame["arm_id"].eq("source_slope_2coef")
        ].reset_index(drop=True)
    if name == "ED_table7_timing_layers.csv":
        source_frame = source_frame.loc[
            ~source_frame["layer"].eq("modelled sensitivity")
        ].reset_index(drop=True)
        source_frame.loc[
            source_frame["layer"].eq("calculated counterfactual"), "layer"
        ] = "calculated dwell arithmetic"
        source_frame.loc[
            source_frame["quantity"].eq("3-step protocol"), "quantity"
        ] = "three-step dwell arithmetic"
    write_csv(neutralize_public_text(source_frame), target)
    return source, target


def build_unadapted_vs_ridge_source_provenance(
    output_dir: Path,
) -> tuple[Path, Path]:
    """Aggregate the anchor contrast at source and shared-provenance levels.

    Each model is first reduced to one median RMSE within
    ``system + curve_group``. The paired EPB-minus-ridge difference is then
    formed within that group, and the reported source/block value is the
    median of those paired group differences. No split-level or curve-level
    pseudo-replication enters the five-row ledger.
    """
    source = require(ROOT / "results" / "v5_category_benchmark_rows.json")
    records = pd.read_json(source)
    required_columns = {
        "regime", "system", "curve_group", "model", "rmse_mV",
    }
    missing = sorted(required_columns.difference(records.columns))
    if missing:
        raise ValueError(
            f"{source.name}: missing required columns {missing}"
        )

    anchor = records.loc[
        records["regime"].eq("anchor")
        & records["model"].isin(["EPB", "PIML-R(Ridge)"]),
        ["system", "curve_group", "model", "rmse_mV"],
    ].copy()
    if anchor["rmse_mV"].isna().any():
        raise AssertionError("anchor EPB/ridge ledger contains non-finite RMSE")
    unknown_systems = sorted(
        set(anchor["system"]).difference(SHARED_PROVENANCE_BLOCK_BY_SYSTEM)
    )
    if unknown_systems:
        raise AssertionError(
            f"anchor EPB/ridge ledger contains unmapped systems: {unknown_systems}"
        )

    per_group_model = (
        anchor.groupby(
            ["system", "curve_group", "model"],
            as_index=False,
            sort=True,
        )["rmse_mV"]
        .median()
    )
    per_group = per_group_model.pivot(
        index=["system", "curve_group"],
        columns="model",
        values="rmse_mV",
    ).reset_index()
    if len(per_group) != 18 or per_group[
        ["EPB", "PIML-R(Ridge)"]
    ].isna().any().any():
        raise AssertionError(
            "anchor EPB/ridge ledger must resolve to 18 paired "
            "configuration groups"
        )
    per_group["paired_difference_mV"] = (
        per_group["EPB"] - per_group["PIML-R(Ridge)"]
    )
    per_group["shared_provenance_block_id"] = per_group["system"].map(
        SHARED_PROVENANCE_BLOCK_BY_SYSTEM
    )

    summaries: dict[tuple[str, str], tuple[int, int, float]] = {}
    for system, frame in per_group.groupby("system", sort=True):
        summaries[("source", str(system))] = (
            int(frame["curve_group"].nunique()),
            1,
            float(frame["paired_difference_mV"].median()),
        )
    for block_id, frame in per_group.groupby(
        "shared_provenance_block_id", sort=True
    ):
        summaries[("shared provenance block", str(block_id))] = (
            int(frame["curve_group"].nunique()),
            int(frame["system"].nunique()),
            float(frame["paired_difference_mV"].median()),
        )

    if set(summaries) != set(EXPECTED_UNADAPTED_RIDGE_MEDIANS_MV):
        raise AssertionError(
            "source/shared-provenance-block roster changed for the anchor EPB-minus-ridge "
            "ledger"
        )
    rows: list[dict[str, object]] = []
    for key, expected_median in EXPECTED_UNADAPTED_RIDGE_MEDIANS_MV.items():
        n_groups, n_sources, observed_median = summaries[key]
        if n_groups != EXPECTED_UNADAPTED_RIDGE_GROUP_COUNTS[key]:
            raise AssertionError(
                f"{key}: {n_groups} groups != "
                f"{EXPECTED_UNADAPTED_RIDGE_GROUP_COUNTS[key]}"
            )
        if not math.isclose(
            observed_median, expected_median, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError(
                f"{key}: {observed_median} mV != {expected_median} mV"
            )
        rows.append({
            "analysis_level": key[0],
            "analysis_unit": (
                "data source"
                if key[0] == "source"
                else "conservative shared-provenance sensitivity block"
            ),
            "unit_id": key[1],
            "n_sources": n_sources,
            "n_configuration_groups": n_groups,
            "comparator": (
                "Unadapted source model (EPB) minus ridge residual "
                "(PIML-R(Ridge))"
            ),
            "statistic": (
                "median of paired configuration-group RMSE differences "
                "after within-group model medians"
            ),
            "median_paired_difference_mV": round(observed_median, 3),
            "direction": (
                "positive values indicate higher held-out RMSE for the "
                "unadapted source model"
            ),
            "statistical_status": (
                "descriptive sign-consistency diagnostic; no exact "
                "source- or shared-block-level inference; related deletion "
                "sensitivities are not independent replications"
            ),
        })

    target = (
        output_dir
        / "ED_Table3D_unadapted_vs_ridge_source_shared_provenance.csv"
    )
    write_csv(pd.DataFrame(rows), target)
    return source, target


def build_external_window_tables(output_dir: Path) -> tuple[list[Path], list[Path]]:
    source = require(ROOT / "results" / "calibration" / "external_window_sensitivity.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if float(payload["window_J_Acm2"]) != 0.1:
        raise AssertionError("external window threshold changed")
    if payload["analysis_status"]["window_restricted"].split(",", 1)[0] != "post-hoc":
        raise AssertionError("window-restricted analysis must remain post-hoc")

    source_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    total_curves = 0
    for source_name, source_data in payload["per_source"].items():
        n_curves = int(source_data["n_curves"])
        total_curves += n_curves
        source_rows.append({
            "source": source_name,
            "n_curves": n_curves,
            "window_threshold_A_cm2": payload["window_J_Acm2"],
            "ridge_median_full_curve_mV": source_data["median_full_curve_mV"],
            "ridge_median_window_restricted_mV": source_data["median_within_window_mV"],
            "ridge_median_full_anchors_scored_in_window_mV": source_data["median_full_anchors_on_window_test_mV"],
            "curves_with_low_anchor_below_window": source_data["curves_with_low_point_below_window"],
            "status": payload["analysis_status"]["window_restricted"],
        })
        if len(source_data["per_curve"]) != n_curves:
            raise AssertionError(f"{source_name}: curve-count mismatch")
        for curve_id, row in source_data["per_curve"].items():
            full_anchor = row["adaptation_currents_full_curve_Acm2"]
            window_anchor = row["adaptation_currents_within_window_Acm2"]
            curve_rows.append({
                "source": source_name,
                "curve_id": curve_id,
                "n_points": row["n_points"],
                "n_points_in_window": row["n_points_in_window"],
                "full_anchor_currents_A_cm2": " | ".join(str(v) for v in full_anchor),
                "window_anchor_currents_A_cm2": " | ".join(str(v) for v in window_anchor),
                "ridge_full_curve_mV": row["ridge_full_curve_mV"],
                "ridge_window_restricted_mV": row["ridge_within_window_mV"],
                "ridge_full_anchors_scored_in_window_mV": row["ridge_full_anchors_on_window_test_mV"],
                "n_low_anchors_below_window": row["n_low_points_below_window"],
            })
    if total_curves != 12:
        raise AssertionError(f"external sensitivity curve count changed: {total_curves}")

    summary = pd.DataFrame(source_rows)
    per_curve = pd.DataFrame(curve_rows)
    summary_path = output_dir / "ED_Table6B_anchor_window_source_summary.csv"
    curve_path = output_dir / "ED_Table6C_anchor_window_per_curve.csv"
    write_csv(summary, summary_path)
    write_csv(per_curve, curve_path)

    summary_display = summary.loc[:, [
        "source", "n_curves", "ridge_median_full_curve_mV",
        "ridge_median_window_restricted_mV",
        "ridge_median_full_anchors_scored_in_window_mV",
        "curves_with_low_anchor_below_window",
    ]].copy()
    summary_display["source"] = summary_display["source"].replace(SOURCE_LABELS)
    summary_display.columns = [
        "Source", "Curves", "Full-range anchors (mV)",
        "Window-matched anchors (mV)", "Full-range anchors scored in window (mV)",
        "Curves with low anchor below window",
    ]
    summary_display_path = output_dir / "ED_Table6B_anchor_window_display.csv"
    write_csv(summary_display, summary_display_path)
    write_latex(
        summary_display,
        output_dir / "ED_Table6B_anchor_window_source_summary.tex",
        caption="External anchor-window sensitivity by source.",
        label="tab:ed-anchor-window",
        notes=[
            "The window is J >= 0.1 A cm-2. The full-curve rule is prespecified; the uniformly applied window-restricted analysis is post-hoc and exploratory.",
            "Values are descriptive medians across curve records, not independent physical units.",
        ],
        column_spec=wrapped_columns(27, 10, 27, 31, 34, 30),
    )
    return [source], [
        summary_path, summary_display_path, curve_path,
        output_dir / "ED_Table6B_anchor_window_source_summary.tex",
    ]


def build(output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)
    for retired_name in (
        "ED_Table3C_leave_one_lab_cluster_out.csv",
        "ED_Table3D_unadapted_vs_ridge_source_cluster.csv",
    ):
        (output_dir / retired_name).unlink(missing_ok=True)
    inputs: list[Path] = []
    outputs: list[Path] = []

    copies = [
        ("main_table_1A_admissibility.csv", "Main_Table1A_algebraic_admissibility.csv"),
        ("main_table_1B_confirmatory.csv", "Main_Table1B_confirmatory_performance.csv"),
        ("main_table_1B_retrospective.csv", "ED_Table1B_retrospective_strata.csv"),
        ("ED_table1_regime_resolved.csv", "ED_Table1_regime_resolved.csv"),
        ("ED_table2_identifiability_conditions.csv", "ED_Table2_identifiability_conditions.csv"),
        ("ED_table3a_per_source.csv", "ED_Table3A_per_source.csv"),
        ("ED_table3b_leave_one_source_out.csv", "ED_Table3B_leave_one_source_out.csv"),
        (
            "ED_table3c_leave_one_shared_provenance_block_out.csv",
            "ED_Table3C_leave_one_shared_provenance_block_out.csv",
        ),
        ("ED_table4_nestedK_audit.csv", "ED_Table4_nested_K_audit.csv"),
        ("ED_table5_external_ledger.csv", "ED_Table5_external_evidence_ledger.csv"),
        ("ED_table7_timing_layers.csv", "ED_Table7_timing_layers.csv"),
        ("ED_table6_capacity_control.csv", "SI_Table_model_capacity_control.csv"),
        ("SI_table_S7_estimators.csv", "SI_Table_estimator_definitions.csv"),
        ("SI_table_S2_hierarchy.csv", "SI_Table_S2_provenance_hierarchy.csv"),
        (
            "SI_table_S2B_facility_relations.csv",
            "SI_Table_S2B_facility_relations.csv",
        ),
    ]
    for source_name, output_name in copies:
        source, target = copy_source_table(source_name, output_name, output_dir)
        inputs.append(source)
        outputs.append(target)
    comparator_source, comparator_target = build_benchmark_definition_master(
        output_dir
    )
    inputs.append(comparator_source)
    outputs.append(comparator_target)
    robustness_source, robustness_target = (
        build_unadapted_vs_ridge_source_provenance(output_dir)
    )
    inputs.append(robustness_source)
    outputs.append(robustness_target)

    attrition_source = require(PREWRITE / "gate1" / "gate13_attrition_flow.csv")
    attrition_target = output_dir / "ED_Table1C_attrition_flow.csv"
    shutil.copyfile(attrition_source, attrition_target)
    if sha256(attrition_source) != sha256(attrition_target):
        raise AssertionError("byte-copy mismatch for gate13_attrition_flow.csv")
    inputs.append(attrition_source)
    outputs.append(attrition_target)

    # Main Table 1: retain the exact audit master and create a genuinely
    # publication-readable six-row display.  Random-placement rows stay in the
    # full audit CSV because they are supporting rather than algebraic spine.
    admissibility = read_csv(output_dir / "Main_Table1A_algebraic_admissibility.csv")
    required_regimes = {
        "zeroshot", "fewshot_K2_span", "fewshot_K3_span", "fewshot_K4_span",
        "extrap_low2", "extrap_low3", "extrap_low4",
    }
    if not required_regimes.issubset(set(admissibility["regime"])):
        raise AssertionError("Main Table 1 source regimes changed")
    display_a = pd.DataFrame([
        {
            "Measurements (K; placement)": "0; none",
            "Scored region": "Whole curve",
            "Free update": "No target update",
            "Constraint or check": "None",
            "Evidence boundary": "No target evidence for adaptation",
        },
        {
            "Measurements (K; placement)": "2; spanning",
            "Scored region": "Within anchor span",
            "Free update": "Three-coefficient fit inadmissible",
            "Constraint or check": "An explicit constraint is required",
            "Evidence boundary": "Target data alone do not validate beyond-span prediction",
        },
        {
            "Measurements (K; placement)": "3; spanning",
            "Scored region": "Within anchor span",
            "Free update": (
                "Three reduced coefficients (A, B_eff, R_eff) "
                "if design rank = 3"
            ),
            "Constraint or check": "Three distinct informative current levels",
            "Evidence boundary": "Algebraic identification is not empirical accuracy",
        },
        {
            "Measurements (K; placement)": "4; spanning",
            "Scored region": "Within anchor span",
            "Free update": "Three reduced coefficients; overdetermined",
            "Constraint or check": "First internal consistency check",
            "Evidence boundary": "Same rank-3 condition; no universal extrapolation claim",
        },
        {
            "Measurements (K; placement)": "2; low-current",
            "Scored region": "High-current extrapolation",
            "Free update": "Three-coefficient fit inadmissible",
            "Constraint or check": "Injected slope is not supported at high current",
            "Evidence boundary": "High-current direction is unidentified from two low-current points",
        },
        {
            "Measurements (K; placement)": "3-4; low-current",
            "Scored region": "Fit in low-J window; score at high J",
            "Free update": "Rank-3 update within low-J window only",
            "Constraint or check": "Extra point checks in-window consistency",
            "Evidence boundary": "Beyond-window direction remains unsupported by target data",
        },
    ])
    display_a_path = output_dir / "Main_Table1A_display.csv"
    write_csv(display_a, display_a_path)
    write_latex(
        display_a,
        output_dir / "Main_Table1A_display.tex",
        caption="Algebraic admissibility of sparse target updates.",
        label="tab:main-admissibility",
        notes=[
            "Rank-3 of the design matrix [1, log10(J/J_ref), J], with "
            "J_ref = 1 A cm^-2, identifies only the three reduced regression "
            "coefficients (composite intercept A, effective slope B_eff and "
            "effective resistance R_eff); it does not resolve their physical "
            "decomposition into reversible potential, exchange current, "
            "electrode-specific slopes or individual resistance components.",
            "Predictions beyond the observed target-current span are not validated by target data alone.",
            "Random-placement K=2-4 rows are retained in the complete regime analysis and Extended Data evidence ledger.",
        ],
        column_spec=wrapped_columns(31, 27, 37, 39, 38),
    )
    outputs.extend([display_a_path, output_dir / "Main_Table1A_display.tex"])

    # Main Table 2: the canonical sensitivity block remains separate from
    # retrospective strata.
    primary = read_csv(output_dir / "Main_Table1B_confirmatory_performance.csv")
    if len(primary) != 3:
        raise AssertionError("Main Table 2 primary-arm count changed")
    display_b = primary.loc[:, [
        "estimator_arm", "group_median_RMSE_mV",
        "paired_mean_effect_vs_ridge_mV",
        "descriptive_group_resampling_interval_mV", "p_holm_F0",
        "win_fraction_vs_ridge", "largest_group_error_mV",
    ]].copy()
    display_b.columns = [
        "Estimator", "Median RMSE (mV)", "Paired mean delta vs ridge (mV)",
        "Descriptive 2.5-97.5% interval (mV)", "Holm-adjusted sensitivity P",
        "Wins vs ridge", "Largest group error (mV)",
    ]
    reference = display_b["Estimator"].str.contains("Ridge")
    display_b.loc[reference, [
        "Paired mean delta vs ridge (mV)",
        "Descriptive 2.5-97.5% interval (mV)", "Holm-adjusted sensitivity P",
        "Wins vs ridge",
    ]] = "--"
    display_b["Holm-adjusted sensitivity P"] = display_b[
        "Holm-adjusted sensitivity P"
    ].map(lambda value: value if value == "--" else f"{float(value):.3g}")
    display_b["Wins vs ridge"] = display_b["Wins vs ridge"].map(
        lambda value: value if value == "--" else f"{round(float(value) * 18):d}/18"
    )
    display_b["Estimator"] = display_b["Estimator"].replace({
        "PIML-R(Ridge) residual  [reference arm]": "Ridge residual (reference)",
        "TO-Fit (free target-only Tafel-ohmic)": "Free target-only fit",
        "Frozen source model (EPB, no target update)": "Unadapted source model",
    })
    display_b_path = output_dir / "Main_Table1B_display.csv"
    write_csv(display_b, display_b_path)
    write_latex(
        display_b,
        output_dir / "Main_Table1B_display.tex",
        caption="Performance of sparse target updates on canonical three-anchor splits.",
        label="tab:main-performance",
        notes=[
            "The displayed focal estimates use the 23 spanning-anchor splits "
            "(one per curve; 23 curves nested in 18 configuration groups from "
            "3 sources and 2 conservative shared-provenance sensitivity blocks). "
            "The shared blocks are descriptive deletion partitions, not physical-"
            "laboratory counts or independent replications. These 23 focal splits are "
            "the fixed canonical subset of the 228-split manifest "
            "(23 spanning, 184 random-K3 and 21 low-current splits).",
            "The complete-enumeration value concerns the paired mean effect and is a sensitivity calculation under hypothetical group-level sign invariance, not exact inference; medians, intervals, win fraction and maxima are descriptive summaries.",
            "No inferential ranking is assigned to the two adapted estimators; extrapolation and broader retrospective strata are not merged into this focal block.",
        ],
        column_spec=wrapped_columns(31, 20, 28, 32, 20, 19, 25),
    )
    outputs.extend([display_b_path, output_dir / "Main_Table1B_display.tex"])

    # Matched OEDI practical-rank sensitivities: only evaluated axes receive
    # numeric rows. Fixed-but-unswept dimensions are retained as claim limits.
    slope_path = require(ROOT / "results" / "calibration" / "alpha_bound_rank_sweep.json")
    slope = json.loads(slope_path.read_text(encoding="utf-8"))
    if (int(slope["n_curves"]), int(slope["n_configuration_groups"])) != (12, 7):
        raise AssertionError("forced-alpha scope changed")
    slope_rows = []
    for alpha_text, n_rank3 in slope["rank3_group_count_by_forced_alpha"].items():
        slope_rows.append({
            "forced_alpha_a": float(alpha_text),
            "rank3_groups_of_7": int(n_rank3),
            "rank2_groups_of_7": 7 - int(n_rank3),
            "group_median_third_singular_value_mV": slope["group_median_sv3_mV_by_forced_alpha"][alpha_text],
            "sigma_V_mV": slope["sigma_V_mV"],
            "scope": "OEDI 12 curves nested in 7 configuration groups",
            "status": "evaluated local sensitivity; other fitted coordinates fixed; not a constrained refit",
        })
    slope_frame = pd.DataFrame(slope_rows).sort_values("forced_alpha_a")
    slope_output = output_dir / "ED_Table2B_reference_slope_sensitivity.csv"
    write_csv(slope_frame, slope_output)
    slope_display = slope_frame.loc[:, [
        "forced_alpha_a", "rank3_groups_of_7",
        "group_median_third_singular_value_mV",
    ]].copy()
    slope_display.columns = [
        "Forced anodic transfer coefficient",
        "Rank-3 groups (of 7)",
        "Median third singular value (mV)",
    ]
    slope_display_path = output_dir / "ED_Table2B_reference_slope_sensitivity_display.csv"
    write_csv(slope_display, slope_display_path)
    write_latex(
        slope_display,
        output_dir / "ED_Table2B_reference_slope_sensitivity.tex",
        caption=(
            "Local forced anodic transfer-coefficient sensitivity of the "
            "OEDI practical rank."
        ),
        label="tab:ed-rank-slope",
        notes=[
            "Scope: 12 OEDI curves nested in 7 configuration groups. The 5-mV "
            "voltage scale is a literature-reported best-case intralaboratory "
            "reproducibility reference, not a noise estimate for these records.",
            "The forced transfer-coefficient calculation evaluates the local "
            "Jacobian with all other fitted coordinates held fixed; it is not "
            "a constrained refit or a statement about true IrOx kinetics.",
        ],
        column_spec=wrapped_columns(43, 49, 48),
    )
    rank_scope = pd.DataFrame([
        {"dimension": "anodic transfer coefficient", "matched_OEDI_status": "evaluated", "public_boundary": "forced-alpha local sensitivity only"},
        {"dimension": "voltage scale", "matched_OEDI_status": "evaluated", "public_boundary": "0.5-20 mV re-thresholding; the 5-mV scale is a literature-reported best-case intralaboratory reproducibility reference, not a noise estimate for these records"},
        {"dimension": "current window", "matched_OEDI_status": "not evaluated in the matched sensitivity analysis", "public_boundary": "rank claim is conditional on the observed window"},
        {"dimension": "perturbation metric", "matched_OEDI_status": "not evaluated in the matched sensitivity analysis", "public_boundary": "same-metric coordinate check is not arbitrary-metric robustness"},
    ])
    rank_scope_output = output_dir / "ED_Table2C_practical_rank_scope.csv"
    write_csv(rank_scope, rank_scope_output)
    inputs.append(slope_path)
    outputs.extend([
        slope_output,
        slope_display_path,
        output_dir / "ED_Table2B_reference_slope_sensitivity.tex",
        rank_scope_output,
    ])

    # Explicit canonical-versus-retrospective external-estimand crosswalk.
    crosswalk_source = PANEL_DATA / "fig5b_external_per_source.csv"
    crosswalk = read_csv(crosswalk_source, required=[
        "source", "n_groups", "ridge_median", "comp_median", "diff_median",
        "contract_id", "estimand", "canonical_ridge_mV", "canonical_contract_id",
        "canonical_estimand",
    ])
    crosswalk_display = crosswalk.loc[:, [
        "source", "n_groups", "ridge_median", "comp_median", "diff_median",
        "contract_id", "estimand", "source_artifact", "canonical_ridge_mV",
        "canonical_contract_id", "canonical_estimand", "canonical_source_artifact",
    ]].rename(columns={
        "ridge_median": "retrospective_ridge_median_mV",
        "comp_median": "retrospective_free_fit_median_mV",
        "diff_median": "retrospective_free_minus_ridge_mV",
    })
    crosswalk_display = neutralize_public_text(crosswalk_display)
    crosswalk_display["contract_id"] = (
        "oedi_prior_three_anchor_same_curve"
    )
    crosswalk_display["estimand"] = (
        "group-median held-out RMSE from within-curve K=3 updates under "
        "the fixed all-OEDI source fit"
    )
    crosswalk_display["source_artifact"] = (
        "Supplementary Data 6: OEDI-fit K=3 external comparison ledger"
    )
    crosswalk_display["canonical_contract_id"] = (
        "three_source_prior_full_anchor_external_ridge"
    )
    crosswalk_display["canonical_estimand"] = (
        "three-source-fit external ridge calculation with full-range anchors; "
        "different source fit, anchor rule and prediction support"
    )
    crosswalk_display["canonical_source_artifact"] = (
        "Supplementary Data 6: three-source-fit/full-range-anchor external "
        "ridge ledger"
    )
    crosswalk_path = output_dir / "ED_Table6A_external_estimand_crosswalk.csv"
    write_csv(crosswalk_display, crosswalk_path)
    write_external_crosswalk_latex(
        crosswalk_display,
        output_dir / "ED_Table6A_external_estimand_crosswalk.tex",
    )
    inputs.append(crosswalk_source)
    outputs.extend([crosswalk_path, output_dir / "ED_Table6A_external_estimand_crosswalk.tex"])

    ext_inputs, ext_outputs = build_external_window_tables(output_dir)
    inputs.extend(ext_inputs)
    outputs.extend(ext_outputs)

    # A terse, publication-facing contract index defines evidence ceilings.
    contract_rows = pd.DataFrame([
        {"asset": "Main Table 1", "role": "algebraic admissibility", "evidence_ceiling": "mathematical/structural", "public_statistical_status": "none"},
        {"asset": "Main Table 2", "role": "canonical three-anchor contrast", "evidence_ceiling": "retrospective sensitivity; no confirmatory status", "public_statistical_status": "complete-enumeration sign-flip sensitivity under hypothetical group sign invariance; no exact inference or ranking"},
        {"asset": "ED Tables 1, 3, 4", "role": "regime and robustness analyses", "evidence_ceiling": "retrospective/descriptive where labelled", "public_statistical_status": "descriptive or sensitivity evidence only"},
        {"asset": "ED Table 2", "role": "practical-rank conditions", "evidence_ceiling": "matched OEDI slope/scale sensitivity only", "public_statistical_status": "window and perturbation metric remain fixed"},
        {"asset": "ED Tables 5, 6", "role": "external ledger and sensitivity", "evidence_ceiling": "source-disjoint but outcome-inspected", "public_statistical_status": "descriptive only"},
    ])
    contract_path = output_dir / "Table_contract_index.csv"
    write_csv(contract_rows, contract_path)
    outputs.append(contract_path)

    manifest = {
        "status": "PASS",
        "generator": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "generator_sha256": sha256(Path(__file__).resolve()),
        "provenance_helper": (
            FIGURE_SCRIPTS / "public_provenance.py"
        ).relative_to(ROOT).as_posix(),
        "provenance_helper_sha256": sha256(
            FIGURE_SCRIPTS / "public_provenance.py"
        ),
        "contracts": {
            "csv_numerical_masters": (
                "no hidden rounding; copied masters are transferred without "
                "numerical changes and declared aggregate ledgers are derived "
                "from the listed saved inputs"
            ),
            "main_statistical_status": "canonical three-anchor values carry a complete-enumeration sign-flip sensitivity and remain separate from broader retrospective estimands; no exact inference, ranking or confirmatory status",
            "external_statistical_status": "outcome-inspected; descriptive only",
            "timing_status": (
                "sample-count-equivalent full-record dwell calculated from "
                "N/fs remains distinct from three-anchor dwell arithmetic"
            ),
        },
        "inputs": [
            {
                "path": public_provenance_path(
                    p.resolve().relative_to(ROOT)
                ),
                "sha256": sha256(p),
                "bytes": p.stat().st_size,
            }
            for p in sorted(set(inputs), key=lambda item: item.as_posix().lower())
        ],
        "outputs": [
            {"path": p.resolve().relative_to(ROOT).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size,
             "rows": len(pd.read_csv(p, dtype=str, keep_default_na=False)) if p.suffix == ".csv" else None}
            for p in sorted(set(outputs), key=lambda item: item.as_posix().lower())
        ],
    }
    manifest_path = output_dir / "manifests" / "tables_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify(output_dir: Path) -> dict[str, object]:
    obsolete = [
        output_dir / "ED_Table8_modelled_economic_sensitivity.csv",
        output_dir / "ED_Table8_modelled_economic_sensitivity_display.csv",
        output_dir / "ED_Table8_modelled_economic_sensitivity.tex",
    ]
    present = [path.name for path in obsolete if path.exists()]
    if present:
        raise AssertionError(f"obsolete economic table assets remain: {present}")
    manifest_path = require(output_dir / "manifests" / "tables_v2_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generator = ROOT / manifest["generator"]
    if sha256(generator) != manifest["generator_sha256"]:
        raise AssertionError("table generator hash drift")
    provenance_helper = ROOT / manifest["provenance_helper"]
    if sha256(provenance_helper) != manifest["provenance_helper_sha256"]:
        raise AssertionError("public provenance helper hash drift")
    for item in manifest["inputs"]:
        assert_public_provenance_value(
            item["path"], label="tables manifest input path"
        )
        path = resolve_public_provenance_path(item["path"], ROOT)
        if sha256(path) != item["sha256"]:
            raise AssertionError(f"input hash drift: {item['path']}")
    for item in manifest["outputs"]:
        path = ROOT / item["path"]
        if sha256(path) != item["sha256"]:
            raise AssertionError(f"output hash drift: {item['path']}")
        if path.suffix == ".csv" and len(pd.read_csv(path, dtype=str, keep_default_na=False)) != item["rows"]:
            raise AssertionError(f"row-count drift: {item['path']}")

    exact_pairs = {
        "Main_Table1A_algebraic_admissibility.csv": "main_table_1A_admissibility.csv",
        "Main_Table1B_confirmatory_performance.csv": "main_table_1B_confirmatory.csv",
        "ED_Table1B_retrospective_strata.csv": "main_table_1B_retrospective.csv",
        "ED_Table1_regime_resolved.csv": "ED_table1_regime_resolved.csv",
        "ED_Table2_identifiability_conditions.csv": "ED_table2_identifiability_conditions.csv",
        "ED_Table3A_per_source.csv": "ED_table3a_per_source.csv",
        "ED_Table3B_leave_one_source_out.csv":
            "ED_table3b_leave_one_source_out.csv",
        "ED_Table3C_leave_one_shared_provenance_block_out.csv":
            "ED_table3c_leave_one_shared_provenance_block_out.csv",
        "ED_Table4_nested_K_audit.csv": "ED_table4_nestedK_audit.csv",
        "ED_Table5_external_evidence_ledger.csv": "ED_table5_external_ledger.csv",
        "ED_Table7_timing_layers.csv": "ED_table7_timing_layers.csv",
        "SI_Table_model_capacity_control.csv": "ED_table6_capacity_control.csv",
        "SI_Table_estimator_definitions.csv": "SI_table_S7_estimators.csv",
        "SI_Table_S2_provenance_hierarchy.csv": "SI_table_S2_hierarchy.csv",
        "SI_Table_S2B_facility_relations.csv":
            "SI_table_S2B_facility_relations.csv",
    }
    for target, source in exact_pairs.items():
        observed = pd.read_csv(
            output_dir / target, dtype=str, keep_default_na=False
        )
        expected_source = pd.read_csv(
            FROZEN_TABLES / source, dtype=str, keep_default_na=False
        )
        if source == "SI_table_S7_estimators.csv":
            expected_source = expected_source.loc[
                ~expected_source["arm_id"].eq("source_slope_2coef")
            ].reset_index(drop=True)
        if source == "ED_table7_timing_layers.csv":
            expected_source = expected_source.loc[
                ~expected_source["layer"].eq("modelled sensitivity")
            ].reset_index(drop=True)
        expected = neutralize_public_text(expected_source)
        pd.testing.assert_frame_equal(
            observed, expected, check_dtype=False, obj=f"source transfer: {target}"
        )

    hierarchy = read_csv(
        output_dir / "SI_Table_S2_provenance_hierarchy.csv",
        required=[
            "source_id", "shared_provenance_block_id",
            "physical_measurement_facility_id", "facility_evidence_status",
            "evidence_tier",
        ],
    )
    if "lab_cluster" in hierarchy.columns:
        raise AssertionError("ambiguous lab_cluster field remains in hierarchy")
    t1_hierarchy = hierarchy.loc[hierarchy["evidence_tier"].eq("T1")]
    t1_mapping = (
        t1_hierarchy[["source_id", "shared_provenance_block_id"]]
        .drop_duplicates()
        .set_index("source_id")["shared_provenance_block_id"]
        .to_dict()
    )
    if t1_mapping != {
        "CharlesU_2024": "Prague-ECOStor-linked",
        "OEDI_8567": "US-DOE-OEDI",
        "UCT_Prague_2024": "Prague-ECOStor-linked",
    }:
        raise AssertionError(f"T1 provenance hierarchy drift: {t1_mapping!r}")
    prague = t1_hierarchy.loc[
        t1_hierarchy["source_id"].isin(
            ["UCT_Prague_2024", "CharlesU_2024"]
        )
    ]
    if (
        not prague["physical_measurement_facility_id"].eq("").all()
        or not prague["facility_evidence_status"].eq("unresolved").all()
    ):
        raise AssertionError(
            "UCT/Charles facility IDs must remain NULL with unresolved status"
        )
    facility_relations = read_csv(
        output_dir / "SI_Table_S2B_facility_relations.csv",
        required=[
            "source_id_a", "source_id_b",
            "physical_measurement_facility_relation", "evidence_status",
        ],
    )
    uct_charles = facility_relations.loc[
        facility_relations["source_id_a"].eq("UCT_Prague_2024")
        & facility_relations["source_id_b"].eq("CharlesU_2024")
    ]
    if (
        len(uct_charles) != 1
        or uct_charles[
            "physical_measurement_facility_relation"
        ].iloc[0] != "not established as same or distinct"
    ):
        raise AssertionError("UCT--Charles physical-facility relation drift")

    source_deletion = read_csv(
        output_dir / "ED_Table3B_leave_one_source_out.csv",
        required=[
            "stratum", "regime", "omitted_source", "diff_median_mV",
        ],
    )
    block_deletion = read_csv(
        output_dir
        / "ED_Table3C_leave_one_shared_provenance_block_out.csv",
        required=[
            "stratum", "regime",
            "omitted_shared_provenance_block_id", "diff_median_mV",
            "evidential_status",
        ],
    )
    t1_source_k3 = source_deletion.loc[
        source_deletion["stratum"].eq("T1_primary_dev_PEM")
        & source_deletion["regime"].eq("fewshot_K3")
    ]
    t1_block_k3 = block_deletion.loc[
        block_deletion["stratum"].eq("T1_primary_dev_PEM")
        & block_deletion["regime"].eq("fewshot_K3")
    ]
    if (
        set(t1_source_k3["omitted_source"])
        != {"OEDI_8567", "UCT_Prague_2024", "CharlesU_2024"}
        or set(t1_block_k3["omitted_shared_provenance_block_id"])
        != {"US-DOE-OEDI", "Prague-ECOStor-linked"}
        or not t1_block_k3["evidential_status"].str.contains(
            "not an independent replication", regex=False
        ).all()
    ):
        raise AssertionError("T1 source/shared-block deletion contract drift")
    if sha256(output_dir / "ED_Table1C_attrition_flow.csv") != sha256(
        PREWRITE / "gate1" / "gate13_attrition_flow.csv"
    ):
        raise AssertionError("frozen-copy drift: ED_Table1C_attrition_flow.csv")

    display_a = read_csv(output_dir / "Main_Table1A_display.csv")
    if len(display_a) != 6 or "3-4; low-current" not in set(
        display_a["Measurements (K; placement)"]
    ):
        raise AssertionError("Main Table 1 compact six-row contract drift")
    comparator_definitions = read_csv(
        output_dir / "SI_Table_benchmark_comparator_definitions.csv"
    )
    capacity_roster = read_csv(output_dir / "SI_Table_model_capacity_control.csv")
    if (
        len(comparator_definitions) != 25
        or comparator_definitions["model_id"].nunique() != 25
        or set(comparator_definitions["model_id"])
        != set(capacity_roster["model"]).union({"PIML-R(Ridge)"})
    ):
        raise AssertionError("25-model benchmark definition roster drift")
    tofit_definition = comparator_definitions.loc[
        comparator_definitions["model_id"].eq("TO-Fit"),
        "implementation_definition",
    ].item()
    for token in ("A", "B_{\\mathrm{eff}}", "R_{\\mathrm{eff}}", "J_{\\mathrm{ref}}"):
        if token not in tofit_definition:
            raise AssertionError(f"TO-Fit reduced notation missing {token}")
    estimator_definitions = read_csv(output_dir / "SI_Table_estimator_definitions.csv")
    fixed_definition = estimator_definitions.loc[
        estimator_definitions["arm_id"].eq("frozen_epb"), "definition"
    ].item()
    for token in (
        "target-specific OEDI source-fit pathway",
        "UCT/Charles: OEDI-only",
        "OEDI: direct-row group-LOCO with all-OEDI centre",
    ):
        if token not in fixed_definition:
            raise AssertionError(
                f"fixed source-fit contract missing {token}"
            )

    crosswalk = read_csv(output_dir / "ED_Table6A_external_estimand_crosswalk.csv")
    provenance_columns = [
        "estimand", "source_artifact", "canonical_estimand",
        "canonical_source_artifact",
    ]
    for column in provenance_columns:
        if column not in crosswalk.columns or crosswalk[column].str.strip().eq("").any():
            raise AssertionError(f"ED Table 6A missing provenance: {column}")
    crosswalk_text = "\n".join(
        crosswalk.astype(str).fillna("").to_numpy().ravel().tolist()
    )
    for forbidden in (
        "prewrite_gate", "gate1/", "canonical ridge-only",
    ):
        if forbidden.lower() in crosswalk_text.lower():
            raise AssertionError(
                f"ED Table 6A exposes an internal/workflow label: {forbidden}"
            )
    if (
        not crosswalk["canonical_contract_id"].eq(
            "three_source_prior_full_anchor_external_ridge"
        ).all()
        or not crosswalk["canonical_estimand"].str.contains(
            "three-source-fit external ridge calculation with full-range anchors",
            regex=False,
        ).all()
    ):
        raise AssertionError(
            "ED Table 6A external ridge contract wording drift"
        )

    unadapted_ledger = read_csv(
        output_dir
        / "ED_Table3D_unadapted_vs_ridge_source_shared_provenance.csv",
        required=[
            "analysis_level", "analysis_unit", "unit_id",
            "n_sources", "n_configuration_groups", "comparator",
            "statistic", "median_paired_difference_mV", "direction",
            "statistical_status",
        ],
    )
    if (
        len(unadapted_ledger) != 5
        or unadapted_ledger["analysis_level"].value_counts().to_dict()
        != {"source": 3, "shared provenance block": 2}
        or not unadapted_ledger["comparator"].eq(
            "Unadapted source model (EPB) minus ridge residual "
            "(PIML-R(Ridge))"
        ).all()
        or not unadapted_ledger["statistic"].eq(
            "median of paired configuration-group RMSE differences "
            "after within-group model medians"
        ).all()
    ):
        raise AssertionError(
            "ED Table 3D comparator, statistic or hierarchy roster drift"
        )
    for key, expected_median in EXPECTED_UNADAPTED_RIDGE_MEDIANS_MV.items():
        row = unadapted_ledger.loc[
            unadapted_ledger["analysis_level"].eq(key[0])
            & unadapted_ledger["unit_id"].eq(key[1])
        ]
        if len(row) != 1:
            raise AssertionError(f"ED Table 3D missing unique row {key}")
        observed_median = float(row["median_paired_difference_mV"].item())
        observed_groups = int(row["n_configuration_groups"].item())
        if (
            not math.isclose(
                observed_median,
                expected_median,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or observed_groups
            != EXPECTED_UNADAPTED_RIDGE_GROUP_COUNTS[key]
        ):
            raise AssertionError(
                f"ED Table 3D {key}: median={observed_median}, "
                f"groups={observed_groups}"
            )

    tex_fragments = [
        "Main_Table1A_display.tex", "Main_Table1B_display.tex",
        "ED_Table2B_reference_slope_sensitivity.tex",
        "ED_Table6A_external_estimand_crosswalk.tex",
        "ED_Table6B_anchor_window_source_summary.tex",
    ]
    for name in tex_fragments:
        tex = require(output_dir / name).read_text(encoding="utf-8")
        if "adjustbox" in tex or r"\scriptsize" not in tex:
            raise AssertionError(f"{name}: publication-size wrapping contract drift")
    slope_tex = (
        output_dir / "ED_Table2B_reference_slope_sensitivity.tex"
    ).read_text(encoding="utf-8")
    for phrase in (
        "literature-reported best-case intralaboratory reproducibility reference",
        "not a noise estimate for these records",
    ):
        if phrase not in slope_tex:
            raise AssertionError(
                f"ED Table 2B missing voltage-reference boundary: {phrase}"
            )
    crosswalk_tex = (
        output_dir / "ED_Table6A_external_estimand_crosswalk.tex"
    ).read_text(encoding="utf-8")
    for phrase in (
        "Three-source-fit ridge, full-range anchors (mV)",
        "three-source-fit external ridge calculation with full-range anchors",
    ):
        if phrase not in crosswalk_tex:
            raise AssertionError(
                f"ED Table 6A missing external-contract wording: {phrase}"
            )
    primary_tex = (output_dir / "Main_Table1B_display.tex").read_text(encoding="utf-8")
    for phrase in ("Holm-adjusted sensitivity P",
                   "hypothetical group-level sign invariance",
                   "not exact inference", "No inferential ranking"):
        if phrase not in primary_tex:
            raise AssertionError(
                f"Main Table 2 missing statistical boundary: {phrase}"
            )

    primary = pd.read_csv(output_dir / "Main_Table1B_confirmatory_performance.csv")
    if not primary["evidence_tier"].astype(str).str.contains(
        "3 sources/2 conservative shared-provenance sensitivity blocks",
        regex=False,
    ).all():
        raise AssertionError(
            "Main Table 2 must report three data sources and two conservative "
            "shared-provenance sensitivity blocks"
        )
    workflow_labels = (
        "anchor-K3 inference",
        "exact sign-flip",
        "post-core inferential augmentation",
        "focal inferential block",
        "A3",
        "amendment",
        "reviewer",
    )
    primary_text = "\n".join(
        primary.astype(str).fillna("").to_numpy().ravel().tolist()
    )
    for phrase in workflow_labels:
        if phrase.lower() in primary_text.lower():
            raise AssertionError(
                f"Main Table 2 retains legacy reader-facing label: {phrase}"
            )
    if (
        not primary["contrast_block"].astype(str).str.contains(
            "canonical three-anchor sensitivity block", regex=False
        ).all()
        or not primary["anchor_rule"].astype(str).eq(
            "23 canonical spanning-anchor splits (one per curve), drawn from "
            "the 228-split manifest"
        ).all()
        or not primary["p_conditionality"].astype(str).str.contains(
            "hypothetical group-level sign invariance", regex=False
        ).all()
        or not primary["p_conditionality"].astype(str).str.contains(
            "not exact inference", regex=False
        ).all()
    ):
        raise AssertionError(
            "Main Table 2 complete-enumeration sensitivity contract drift"
        )
    capacity = pd.read_csv(output_dir / "SI_Table_model_capacity_control.csv")
    capacity_text = "\n".join(
        capacity.astype(str).fillna("").to_numpy().ravel().tolist()
    )
    for phrase in ("anchor-K3 inference", "exact sign-flip"):
        if phrase.lower() in capacity_text.lower():
            raise AssertionError(
                f"capacity control retains legacy reader-facing label: {phrase}"
            )
    required_capacity = (
        "canonical three-anchor complete-enumeration sign-flip sensitivity "
        "(p_holm) under "
        "hypothetical group-level sign invariance"
    )
    if (
        "within_benchmark_conclusion" not in capacity.columns
        or not capacity["within_benchmark_conclusion"].astype(str).str.contains(
            required_capacity, regex=False
        ).all()
        or not capacity["within_benchmark_conclusion"].astype(str).str.contains(
            "not exact inference", regex=False
        ).all()
    ):
        raise AssertionError(
            "capacity-control sign-flip sensitivity boundary drift"
        )
    fit = primary.loc[primary["estimator_arm"].str.contains("TO-Fit")].iloc[0]
    checks = {
        "primary_rows": len(primary),
        "primary_fit_median_mV": float(fit["group_median_RMSE_mV"]),
        "primary_p_holm_F0": float(fit["p_holm_F0"]),
        "external_window_source_rows": len(pd.read_csv(output_dir / "ED_Table6B_anchor_window_source_summary.csv")),
        "external_window_curve_rows": len(pd.read_csv(output_dir / "ED_Table6C_anchor_window_per_curve.csv")),
        "timing_rows": len(pd.read_csv(output_dir / "ED_Table7_timing_layers.csv")),
        "reference_slope_rows": len(pd.read_csv(output_dir / "ED_Table2B_reference_slope_sensitivity.csv")),
        "unadapted_source_provenance_rows": len(unadapted_ledger),
        "main_table_1A_display_rows": len(display_a),
        "external_crosswalk_provenance_columns": len(provenance_columns),
        "latex_fragments_wrapped_without_resize": len(tex_fragments),
        "benchmark_definition_rows": len(comparator_definitions),
    }
    expected = {
        "primary_rows": 3,
        "primary_fit_median_mV": 2.233,
        "primary_p_holm_F0": 0.51412964,
        "external_window_source_rows": 3,
        "external_window_curve_rows": 12,
        "timing_rows": 2,
        "reference_slope_rows": 5,
        "unadapted_source_provenance_rows": 5,
        "main_table_1A_display_rows": 6,
        "external_crosswalk_provenance_columns": 4,
        "latex_fragments_wrapped_without_resize": 5,
        "benchmark_definition_rows": 25,
    }
    for key, value in expected.items():
        observed = checks[key]
        if isinstance(value, float):
            if not math.isclose(float(observed), value, rel_tol=0.0, abs_tol=1e-10):
                raise AssertionError(f"{key}: {observed} != {value}")
        elif observed != value:
            raise AssertionError(f"{key}: {observed} != {value}")
    return {"status": "PASS", "manifest": manifest_path.as_posix(), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not args.verify_only:
        build(output_dir)
    print(json.dumps(verify(output_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
