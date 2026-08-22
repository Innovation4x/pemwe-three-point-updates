"""MC250 fixed-command-current, within-record timing illustration.

This module implements the frozen holdout-fidelity contract. It uses
the authoritative raw NREL ARIES MC250 record directly and keeps the predictor
coordinate fixed at commanded stack current for every extraction.  Exactly
three commands (300, 600 and 3,000 A) anchor the reduced Tafel--ohmic fit; the
same seven commands (900--2,700 A) form the audit support in every analysis.

The canonical extraction is the arithmetic mean of the inclusive central
window obtained after trimming 60 s from both ends of each command hold.  The
complete post-hoc extraction sensitivity is the Cartesian product of two
windows (central trim and final 300 raw rows) and two voltage statistics
(mean and median).  This outcome-inspected analysis is not prospective or
response-blind.  It neither estimates measurement repeatability nor tests a
shortened schedule, elapsed-time saving, stabilization path or K-frontier.

Model in native stack coordinates:

    V_stack = A + B_eff log10(I_command / 1 A) + R_eff I_command.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "external" / "aries_nrel_mc250" / "characterization_200.csv"

OUT_JSON = ROOT / "results" / "mc250_holdout_fidelity.json"
OUT_PLATEAUS = ROOT / "results" / "mc250_holdout_fidelity_plateaus.csv"
OUT_GRID = ROOT / "results" / "mc250_holdout_extraction_grid.csv"
OUT_RESIDUALS = ROOT / "results" / "mc250_holdout_extraction_residuals.csv"
OUT_DISPOSITION = ROOT / "results" / "publication" / "endpoint" / "mc250_timing_disposition.json"
OUT_VALIDATION = ROOT / "results" / "publication" / "endpoint" / "mc250_timing_validation.json"
OUT_SI_SOURCE = (
    ROOT
    / "results"
    / "publication"
    / "supplementary"
    / "source_data"
    / "SI_Table_S14_mc250_holdout_display.csv"
)
OUT_SI_TABLE = (
    ROOT
    / "results"
    / "publication"
    / "supplementary"
    / "tables"
    / "Supplementary_Table_S14.tex"
)
RETIRED_FRONTIER = ROOT / "results" / "mc250_holdout_fidelity_frontier.csv"

SOURCE_SHA256 = "615eb1eae1b9ae0f2175781bde25f0179ffa695a31c8ef45bad386a3edac866f"
CURRENT_CMD_COL = "H2E_f_NLR_CurrentCmd (A)"
MEASURED_CURRENT_COL = "H2E_f_PSU_A_Current"
VOLTAGE_COL = "Power Supply Average Voltage (Vdc)"
I_REF_A = 1.0
HOLD_MINUTES = 30.0

COMMANDS_A = tuple(float(x) for x in range(300, 3001, 300))
ANCHOR_COMMANDS_A = (300.0, 600.0, 3000.0)
AUDIT_COMMANDS_A = tuple(float(x) for x in range(900, 2701, 300))

EXPECTED_CANONICAL_RMSE_VDC = 0.09687794286095759
EXPECTED_LEGACY_MIXED_RMSE_VDC = 0.28583410227072814


@dataclass(frozen=True)
class Extraction:
    extraction_id: str
    window_id: str
    statistic: str
    selector: Callable[[pd.DataFrame], pd.DataFrame]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def jsonable(value):
    """Convert pandas/numpy scalars without pandas' default 10-digit truncation."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def _central_trim60(group: pd.DataFrame) -> pd.DataFrame:
    start = group["_timestamp"].iloc[0] + pd.Timedelta(seconds=60)
    end = group["_timestamp"].iloc[-1] - pd.Timedelta(seconds=60)
    return group.loc[
        (group["_timestamp"] >= start) & (group["_timestamp"] <= end)
    ].copy()


def _terminal_last300(group: pd.DataFrame) -> pd.DataFrame:
    return group.tail(300).copy()


EXTRACTIONS = (
    Extraction(
        "central_trim60_mean", "central_trim60", "arithmetic_mean", _central_trim60
    ),
    Extraction(
        "central_trim60_median", "central_trim60", "median", _central_trim60
    ),
    Extraction(
        "terminal_last300_mean",
        "terminal_last300_raw_rows",
        "arithmetic_mean",
        _terminal_last300,
    ),
    Extraction(
        "terminal_last300_median",
        "terminal_last300_raw_rows",
        "median",
        _terminal_last300,
    ),
)


def _design(command_a: np.ndarray) -> np.ndarray:
    command_a = np.asarray(command_a, dtype=float)
    if np.any(~np.isfinite(command_a)) or np.any(command_a <= 0):
        raise AssertionError("command-current design contains invalid values")
    return np.column_stack(
        [np.ones_like(command_a), np.log10(command_a / I_REF_A), command_a]
    )


def _load_raw() -> pd.DataFrame:
    if sha256_file(SOURCE) != SOURCE_SHA256:
        raise AssertionError("authoritative MC250 raw-file hash changed")
    frame = pd.read_csv(SOURCE)
    if len(frame.columns) == 0:
        raise AssertionError("MC250 raw file has no columns")
    timestamp_col = frame.columns[0]
    required = {CURRENT_CMD_COL, MEASURED_CURRENT_COL, VOLTAGE_COL}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise AssertionError(f"MC250 raw file is missing required columns: {missing}")

    frame["_timestamp"] = pd.to_datetime(frame[timestamp_col], errors="raise")
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise AssertionError(f"{column} contains a non-finite value")

    frame = frame.sort_values("_timestamp", kind="mergesort").reset_index(drop=True)
    if frame["_timestamp"].duplicated().any():
        raise AssertionError("MC250 raw timestamps are not unique")
    commands = tuple(sorted(frame[CURRENT_CMD_COL].unique().astype(float)))
    if commands != COMMANDS_A:
        raise AssertionError(f"unexpected command grid: {commands}")
    if int(frame[CURRENT_CMD_COL].ne(frame[CURRENT_CMD_COL].shift()).sum()) != 10:
        raise AssertionError("each command must occur in one contiguous hold")
    if len(frame) != 18_000:
        raise AssertionError(f"unexpected MC250 raw row count: {len(frame)}")
    return frame


def _statistic(values: pd.Series, name: str) -> float:
    raw = values.to_numpy(dtype=float)
    if name == "arithmetic_mean":
        value = float(np.mean(raw))
    elif name == "median":
        value = float(np.median(raw))
    else:
        raise AssertionError(f"unknown voltage statistic: {name}")
    if not np.isfinite(value):
        raise AssertionError("non-finite plateau statistic")
    return value


def _fit_fixed_command(
    plateaus: pd.DataFrame, extraction_id: str
) -> tuple[dict, list[dict], pd.DataFrame]:
    anchors = plateaus.loc[
        plateaus["command_A"].isin(ANCHOR_COMMANDS_A)
    ].sort_values("command_A")
    held = plateaus.loc[
        plateaus["command_A"].isin(AUDIT_COMMANDS_A)
    ].sort_values("command_A")
    if tuple(anchors["command_A"]) != ANCHOR_COMMANDS_A:
        raise AssertionError(f"{extraction_id}: anchor support changed")
    if tuple(held["command_A"]) != AUDIT_COMMANDS_A:
        raise AssertionError(f"{extraction_id}: audit support changed")

    x_anchor = _design(anchors["command_A"].to_numpy())
    if np.linalg.matrix_rank(x_anchor) != 3:
        raise AssertionError(f"{extraction_id}: K=3 design is not full rank")
    coefficients = np.linalg.solve(
        x_anchor, anchors["voltage_Vdc"].to_numpy(dtype=float)
    )
    predicted = _design(held["command_A"].to_numpy()) @ coefficients
    residual = predicted - held["voltage_Vdc"].to_numpy(dtype=float)
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    maximum = float(np.max(np.abs(residual)))

    residual_rows: list[dict] = []
    for command, observed, estimate, error in zip(
        held["command_A"].to_numpy(dtype=float),
        held["voltage_Vdc"].to_numpy(dtype=float),
        predicted,
        residual,
        strict=True,
    ):
        residual_rows.append(
            {
                "extraction_id": extraction_id,
                "predictor_coordinate": "command_current_A",
                "command_A": float(command),
                "observed_voltage_Vdc": float(observed),
                "predicted_voltage_Vdc": float(estimate),
                "residual_predicted_minus_observed_Vdc": float(error),
                "absolute_residual_Vdc": float(abs(error)),
            }
        )

    annotated = plateaus.copy()
    annotated["set"] = np.where(
        annotated["command_A"].isin(ANCHOR_COMMANDS_A), "anchor", "held_out"
    )
    annotated["predicted_voltage_Vdc"] = ""
    annotated["residual_predicted_minus_observed_Vdc"] = ""
    pred_by_command = {row["command_A"]: row for row in residual_rows}
    for index, row in annotated.iterrows():
        diagnostic = pred_by_command.get(float(row["command_A"]))
        if diagnostic is not None:
            annotated.at[index, "predicted_voltage_Vdc"] = diagnostic[
                "predicted_voltage_Vdc"
            ]
            annotated.at[index, "residual_predicted_minus_observed_Vdc"] = diagnostic[
                "residual_predicted_minus_observed_Vdc"
            ]

    summary = {
        "extraction_id": extraction_id,
        "predictor_coordinate": "command_current_A",
        "anchor_commands_A": list(ANCHOR_COMMANDS_A),
        "audit_commands_A": list(AUDIT_COMMANDS_A),
        "n_held_out": len(AUDIT_COMMANDS_A),
        "coefficients_A_Beff_Reff": [float(value) for value in coefficients],
        "held_out_voltage_rmse_Vdc": rmse,
        "held_out_voltage_max_absolute_error_Vdc": maximum,
    }
    return summary, residual_rows, annotated


def _extract_all(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    plateau_frames: list[pd.DataFrame] = []
    grid_rows: list[dict] = []
    residual_rows: list[dict] = []

    for extraction in EXTRACTIONS:
        plateau_rows: list[dict] = []
        for command in COMMANDS_A:
            hold = frame.loc[frame[CURRENT_CMD_COL] == command].copy()
            if hold.empty:
                raise AssertionError(f"{extraction.extraction_id}: empty hold {command}")
            selected = extraction.selector(hold)
            if selected.empty:
                raise AssertionError(
                    f"{extraction.extraction_id}: empty retained window {command}"
                )
            if extraction.window_id == "terminal_last300_raw_rows" and len(selected) != 300:
                raise AssertionError(
                    f"{extraction.extraction_id}: terminal window is not 300 rows"
                )
            plateau_rows.append(
                {
                    "extraction_id": extraction.extraction_id,
                    "window_id": extraction.window_id,
                    "voltage_statistic": extraction.statistic,
                    "predictor_coordinate": "command_current_A",
                    "command_A": command,
                    "hold_n_rows": int(len(hold)),
                    "retained_n_rows": int(len(selected)),
                    "hold_start_timestamp": hold["_timestamp"].iloc[0].isoformat(),
                    "hold_end_timestamp": hold["_timestamp"].iloc[-1].isoformat(),
                    "window_start_timestamp": selected["_timestamp"].iloc[0].isoformat(),
                    "window_end_timestamp": selected["_timestamp"].iloc[-1].isoformat(),
                    "voltage_Vdc": _statistic(selected[VOLTAGE_COL], extraction.statistic),
                    "raw_sample_voltage_sd_Vdc": float(
                        np.std(selected[VOLTAGE_COL].to_numpy(dtype=float), ddof=1)
                    ),
                    "measured_current_mean_A_not_predictor": float(
                        np.mean(selected[MEASURED_CURRENT_COL].to_numpy(dtype=float))
                    ),
                    "measured_current_median_A_not_predictor": float(
                        np.median(selected[MEASURED_CURRENT_COL].to_numpy(dtype=float))
                    ),
                }
            )
        extracted = pd.DataFrame(plateau_rows).sort_values("command_A")
        summary, residual, annotated = _fit_fixed_command(
            extracted, extraction.extraction_id
        )
        summary.update(
            {
                "window_id": extraction.window_id,
                "voltage_statistic": extraction.statistic,
                "post_hoc_status": "fully_enumerated_post_hoc",
            }
        )
        grid_rows.append(summary)
        residual_rows.extend(residual)
        plateau_frames.append(annotated)

    plateaus = pd.concat(plateau_frames, ignore_index=True)
    grid = pd.DataFrame(grid_rows)
    residuals = pd.DataFrame(residual_rows)
    return plateaus, grid, residuals


def _legacy_mixed_coordinate_diagnostic(frame: pd.DataFrame) -> dict:
    """Reproduce the historical 0.285834-Vdc result without treating it as a grid cell."""
    rows: list[dict] = []
    for command in COMMANDS_A:
        hold = frame.loc[frame[CURRENT_CMD_COL] == command].tail(300)
        rows.append(
            {
                "command_A": command,
                "measured_current_median_A": float(
                    np.median(hold[MEASURED_CURRENT_COL].to_numpy(dtype=float))
                ),
                "voltage_median_Vdc": float(
                    np.median(hold[VOLTAGE_COL].to_numpy(dtype=float))
                ),
            }
        )
    diagnostic = pd.DataFrame(rows).sort_values("command_A")
    anchors = diagnostic.loc[
        diagnostic["command_A"].isin(ANCHOR_COMMANDS_A)
    ].sort_values("command_A")
    held = diagnostic.loc[
        diagnostic["command_A"].isin(AUDIT_COMMANDS_A)
    ].sort_values("command_A")
    coefficient, *_ = np.linalg.lstsq(
        _design(anchors["measured_current_median_A"].to_numpy()),
        anchors["voltage_median_Vdc"].to_numpy(),
        rcond=None,
    )
    predicted = _design(held["measured_current_median_A"].to_numpy()) @ coefficient
    residual = predicted - held["voltage_median_Vdc"].to_numpy()
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    maximum = float(np.max(np.abs(residual)))
    if not np.isclose(rmse, EXPECTED_LEGACY_MIXED_RMSE_VDC, atol=1e-12, rtol=0):
        raise AssertionError(f"legacy mixed-coordinate diagnostic changed: {rmse}")
    return {
        "status": "legacy_mixed_coordinate_diagnostic_not_a_grid_cell",
        "window": "terminal_last300_raw_rows",
        "voltage_statistic": "median",
        "fit_and_prediction_coordinate": "terminal_measured_current_median_A",
        "anchor_command_labels_A": list(ANCHOR_COMMANDS_A),
        "audit_command_labels_A": list(AUDIT_COMMANDS_A),
        "held_out_voltage_rmse_Vdc": rmse,
        "held_out_voltage_max_absolute_error_Vdc": maximum,
        "interpretation": (
            "The predictor definition differs from the fixed command-current "
            "coordinate used by the complete 2-by-2 extraction grid. The ten "
            "terminal measured-current medians happen to equal their command "
            "labels in this record, so the numerical result is nearly identical "
            "to the fixed-coordinate terminal-median cell, but it is not treated "
            "as a separately selected window/statistic sensitivity."
        ),
    }


def _write_disposition_lock() -> dict:
    payload = {
        "schema_version": "mc250-timing-disposition-v1",
        "route": "A",
        "decision_basis": (
            "The active manuscript retains the 1.5-h scheduled-dwell illustration; "
            "Route A is therefore required independently of the corrected outcome."
        ),
        "analysis_status": "post_hoc_outcome_inspected",
        "route_selection_uses_corrected_outcome": False,
        "authoritative_input": {
            "path": relative(SOURCE),
            "sha256": SOURCE_SHA256,
        },
        "fixed_primary_extraction": "central_trim60_mean",
        "fixed_sensitivity_grid": [
            extraction.extraction_id for extraction in EXTRACTIONS
        ],
        "fixed_predictor_coordinate": "command_current_A",
        "fixed_anchor_commands_A": list(ANCHOR_COMMANDS_A),
        "fixed_audit_commands_A": list(AUDIT_COMMANDS_A),
        "affected_artifacts": [
            "src/calibration/mc250_holdout_fidelity.py",
            "results/mc250_holdout_fidelity.json",
            "results/mc250_holdout_fidelity_plateaus.csv",
            "results/mc250_holdout_extraction_grid.csv",
            "results/mc250_holdout_extraction_residuals.csv",
            "results/publication/endpoint/mc250_timing_validation.json",
            "src/calibration/verify_mc250_timing.py",
            "results/publication/endpoint/mc250_timing_adversarial_validation.json",
            "results/publication/main.tex",
            "results/publication/supplementary/content.tex",
            "results/publication/supplementary/scripts/build_si_tables.py",
            "results/publication/supplementary/tables/Supplementary_Table_S14.tex",
            "results/publication/supplementary/source_data/SI_Table_S14_mc250_holdout_display.csv",
            "results/publication/supplementary/si_inclusion_registry.csv",
            "results/publication/supplementary/source_data_index.csv",
            "results/publication/supplementary/main_si_traceability.csv",
        ],
        "retired_artifacts": [
            "results/mc250_holdout_fidelity_frontier.csv",
        ],
        "required_claim_ceiling": [
            "1.5 h is scheduled-dwell arithmetic for three 30-min holds",
            "no three-hold schedule or altered stabilization path was executed",
            "no elapsed-time saving was measured",
            "no measurement-repeatability or pass/fail gate is estimated",
            "no K-frontier or K=2 physical interpretation is reported",
        ],
    }
    locked = dict(payload)
    locked["lock_hash_scope"] = (
        "sha256 of canonical UTF-8 JSON for every field except "
        "lock_payload_sha256 and lock_hash_scope"
    )
    locked["lock_payload_sha256"] = canonical_json_sha256(payload)
    OUT_DISPOSITION.parent.mkdir(parents=True, exist_ok=True)
    OUT_DISPOSITION.write_text(
        json.dumps(locked, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return locked


def _write_si_outputs(
    plateaus: pd.DataFrame, grid: pd.DataFrame, residuals: pd.DataFrame
) -> None:
    canonical = grid.loc[grid["extraction_id"] == "central_trim60_mean"].iloc[0]
    canonical_residuals = residuals.loc[
        residuals["extraction_id"] == "central_trim60_mean"
    ].sort_values("command_A")
    canonical_plateaus = plateaus.loc[
        plateaus["extraction_id"] == "central_trim60_mean"
    ].set_index("command_A")

    display_rows: list[dict] = []
    for _, row in canonical_residuals.iterrows():
        plateau = canonical_plateaus.loc[row["command_A"]]
        display_rows.append(
            {
                "record_type": "canonical_held_out_step",
                "extraction_id": "central_trim60_mean",
                "command_A": row["command_A"],
                "set": "held_out",
                "observed_voltage_Vdc": row["observed_voltage_Vdc"],
                "predicted_voltage_Vdc": row["predicted_voltage_Vdc"],
                "residual_predicted_minus_observed_Vdc": row[
                    "residual_predicted_minus_observed_Vdc"
                ],
                "absolute_residual_Vdc": row["absolute_residual_Vdc"],
                "retained_n_rows": plateau["retained_n_rows"],
                "window_start_timestamp": plateau["window_start_timestamp"],
                "window_end_timestamp": plateau["window_end_timestamp"],
                "voltage_statistic": "arithmetic_mean",
                "held_out_rmse_Vdc": "",
                "held_out_max_absolute_error_Vdc": "",
            }
        )
    for _, row in grid.iterrows():
        display_rows.append(
            {
                "record_type": "fully_enumerated_post_hoc_sensitivity_summary",
                "extraction_id": row["extraction_id"],
                "command_A": "",
                "set": "",
                "observed_voltage_Vdc": "",
                "predicted_voltage_Vdc": "",
                "residual_predicted_minus_observed_Vdc": "",
                "absolute_residual_Vdc": "",
                "retained_n_rows": "",
                "window_start_timestamp": "",
                "window_end_timestamp": "",
                "voltage_statistic": row["voltage_statistic"],
                "held_out_rmse_Vdc": row["held_out_voltage_rmse_Vdc"],
                "held_out_max_absolute_error_Vdc": row[
                    "held_out_voltage_max_absolute_error_Vdc"
                ],
            }
        )
    OUT_SI_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(display_rows).to_csv(
        OUT_SI_SOURCE, index=False, lineterminator="\n"
    )

    held_rows = []
    for _, row in canonical_residuals.iterrows():
        held_rows.append(
            f"{int(row['command_A']):,} & "
            f"{row['observed_voltage_Vdc']:.3f} & "
            f"{row['predicted_voltage_Vdc']:.3f} & "
            f"{row['residual_predicted_minus_observed_Vdc']:+.3f} & "
            f"{row['absolute_residual_Vdc']:.3f} \\\\"
        )
    sensitivity_rows = []
    friendly = {
        "central_trim60_mean": "Central trim 60 s & Mean",
        "central_trim60_median": "Central trim 60 s & Median",
        "terminal_last300_mean": "Final 300 rows & Mean",
        "terminal_last300_median": "Final 300 rows & Median",
    }
    for _, row in grid.iterrows():
        window, statistic = friendly[row["extraction_id"]].split(" & ")
        sensitivity_rows.append(
            f"{window} & {statistic} & "
            f"{row['held_out_voltage_rmse_Vdc']:.3f} & "
            f"{row['held_out_voltage_max_absolute_error_Vdc']:.3f} \\\\"
        )

    caption = (
        "Post-hoc MC250 within-record reconstruction at fixed command-current "
        "coordinates. The authoritative native-stack record contains ten "
        "30-min command holds. The canonical extraction is the arithmetic mean "
        "of the inclusive central window after 60 s is removed from both ends "
        "of each hold. A three-coefficient reduced Tafel--ohmic model fitted at "
        "300, 600 and 3,000 A gives "
        f"{canonical['held_out_voltage_rmse_Vdc']:.3f} Vdc RMSE over the same "
        "seven omitted command levels in panel a. Panel b reports the complete "
        "two-window by two-statistic post-hoc sensitivity grid; command current "
        "is the predictor in every cell. Three 30-min holds correspond "
        "arithmetically to 1.5 h of scheduled load-step dwell within the recorded "
        "5.0-h sequence. No three-hold schedule, elapsed-time saving or altered "
        "stabilization path was tested. Raw-sample variation within a hold is "
        "not an estimate of protocol repeatability and is not used as a gate."
    )
    table = "\n".join(
        [
            r"\begin{table}[!p]",
            r"\centering",
            r"\fontsize{6.2}{7.4}\selectfont",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\textbf{a\quad Canonical fixed-command-current $K=3$ reconstruction}"
            r"\par\vspace{2pt}",
            r"\begin{tabular}{rrrrr}",
            r"\toprule",
            r"\textbf{Command (A)} & \textbf{Observed (Vdc)} & "
            r"\textbf{Predicted (Vdc)} & \textbf{Residual (Vdc)} & "
            r"\textbf{$|$Residual$|$ (Vdc)} \\",
            r"\midrule",
            *held_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\vspace{7pt}",
            r"\textbf{b\quad Fully enumerated extraction sensitivity}"
            r"\par\vspace{2pt}",
            r"\begin{tabular}{llrr}",
            r"\toprule",
            r"\textbf{Window} & \textbf{Statistic} & "
            r"\textbf{RMSE (Vdc)} & \textbf{Maximum $|$error$|$ (Vdc)} \\",
            r"\midrule",
            *sensitivity_rows,
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            r"\label{tab:si-mc250holdout}",
            r"\end{table}",
            "",
        ]
    )
    OUT_SI_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SI_TABLE.write_text(table, encoding="utf-8")


def _build_summary(
    frame: pd.DataFrame,
    plateaus: pd.DataFrame,
    grid: pd.DataFrame,
    residuals: pd.DataFrame,
    disposition: dict,
) -> dict:
    canonical = grid.loc[grid["extraction_id"] == "central_trim60_mean"].iloc[0]
    if not np.isclose(
        canonical["held_out_voltage_rmse_Vdc"],
        EXPECTED_CANONICAL_RMSE_VDC,
        atol=1e-12,
        rtol=0,
    ):
        raise AssertionError(
            "canonical raw-native fixed-command-current RMSE changed: "
            f"{canonical['held_out_voltage_rmse_Vdc']}"
        )

    terminal = plateaus.loc[
        plateaus["extraction_id"] == "terminal_last300_mean"
    ]
    raw_sd = terminal["raw_sample_voltage_sd_Vdc"].to_numpy(dtype=float)
    legacy = _legacy_mixed_coordinate_diagnostic(frame)
    grid_records = jsonable(grid.to_dict(orient="records"))
    canonical_residual_records = jsonable(
        residuals.loc[
            residuals["extraction_id"] == "central_trim60_mean"
        ]
        .sort_values("command_A")
        .to_dict(orient="records")
    )

    return {
        "schema_version": "mc250-fixed-command-k3-v2",
        "analysis_status": (
            "fully enumerated post-hoc within-record diagnostic; native stack "
            "voltage; fixed command-current predictor; single record and protocol"
        ),
        "route": "A",
        "route_lock": {
            "path": relative(OUT_DISPOSITION),
            "lock_payload_sha256": disposition["lock_payload_sha256"],
        },
        "record": {
            "source": "NREL ARIES MC250 1.25-MW PEM stack characterization",
            "file": relative(SOURCE),
            "input_sha256": SOURCE_SHA256,
            "n_raw_rows": int(len(frame)),
            "n_command_holds": 10,
            "command_grid_A": list(COMMANDS_A),
            "scheduled_dwell_per_hold_min": HOLD_MINUTES,
            "logged_command_hold_dwell_arithmetic_h": 5.0,
        },
        "analysis_contract": {
            "model": "V_stack = A + B_eff*log10(I_command/1 A) + R_eff*I_command",
            "predictor_coordinate": "command_current_A",
            "anchor_commands_A": list(ANCHOR_COMMANDS_A),
            "audit_commands_A": list(AUDIT_COMMANDS_A),
            "canonical_extraction": "central_trim60_mean",
            "sensitivity_grid_status": "fully_enumerated_post_hoc",
            "sensitivity_grid": [
                extraction.extraction_id for extraction in EXTRACTIONS
            ],
            "cell_or_area_conversion": "none",
            "prediction_clipping": "none",
            "audit_weighting": "equal weight over the same seven command levels",
        },
        "canonical_K3": {
            **jsonable(canonical.to_dict()),
            "held_out_step_residuals": canonical_residual_records,
            "reader_facing_rounding": {
                "held_out_voltage_rmse_Vdc": 0.097,
            },
        },
        "extraction_sensitivity_grid": grid_records,
        "within_hold_terminal_window_raw_sample_variability": {
            "window": "final 300 raw rows per hold",
            "voltage_sample_sd_median_Vdc": float(np.median(raw_sd)),
            "voltage_sample_sd_max_Vdc": float(np.max(raw_sd)),
            "interpretation": (
                "Descriptive raw-sample variation mixing serial correlation, "
                "drift, sensor noise and process fluctuation; not protocol "
                "repeatability, not plateau-estimator uncertainty and not a "
                "pass/fail reference."
            ),
        },
        "legacy_mixed_coordinate_diagnostic": legacy,
        "timing_arithmetic": {
            "ten_30_min_holds_h": 5.0,
            "three_30_min_holds_h": 1.5,
            "status": "scheduled_load_step_dwell_arithmetic_only",
            "not_tested": [
                "a three-hold schedule",
                "an altered stabilization path",
                "elapsed-time saving",
                "operational or energy saving",
            ],
        },
        "claim_ceiling": {
            "permitted": (
                "In the recorded ten-hold sequence, a post-hoc fixed-command "
                "three-anchor model reconstructed the seven omitted plateau "
                "summaries; three scheduled 30-min holds equal 1.5 h of dwell "
                "arithmetically."
            ),
            "prohibited": [
                "measurement-repeatability gate",
                "K=2 physical interpretation",
                "K-frontier or no-improvement claim",
                "validated shortened schedule",
                "realized elapsed-time or energy saving",
            ],
        },
        "provenance": {
            "generator": relative(Path(__file__).resolve()),
            "outputs": {
                "summary_json": relative(OUT_JSON),
                "plateau_audit_csv": relative(OUT_PLATEAUS),
                "grid_summary_csv": relative(OUT_GRID),
                "residuals_csv": relative(OUT_RESIDUALS),
                "route_lock_json": relative(OUT_DISPOSITION),
                "internal_validation_json": relative(OUT_VALIDATION),
                "independent_validation_json": (
                    "results/publication/endpoint/"
                    "mc250_timing_adversarial_validation.json"
                ),
                "si_table_tex": relative(OUT_SI_TABLE),
                "si_source_data_csv": relative(OUT_SI_SOURCE),
            },
            "retired_output": relative(RETIRED_FRONTIER),
        },
    }


def _validate(
    summary: dict, plateaus: pd.DataFrame, grid: pd.DataFrame, residuals: pd.DataFrame
) -> dict:
    si_text = OUT_SI_TABLE.read_text(encoding="utf-8")
    checks = {
        "authoritative_input_hash": sha256_file(SOURCE) == SOURCE_SHA256,
        "ten_holds": summary["record"]["n_command_holds"] == 10,
        "four_grid_cells": len(grid) == 4,
        "forty_plateau_records": len(plateaus) == 40,
        "twenty_eight_fixed_support_residuals": len(residuals) == 28,
        "same_anchors_in_every_grid_cell": all(
            tuple(value) == ANCHOR_COMMANDS_A for value in grid["anchor_commands_A"]
        ),
        "same_audit_support_in_every_grid_cell": all(
            tuple(value) == AUDIT_COMMANDS_A for value in grid["audit_commands_A"]
        ),
        "canonical_raw_native_rmse": np.isclose(
            summary["canonical_K3"]["held_out_voltage_rmse_Vdc"],
            EXPECTED_CANONICAL_RMSE_VDC,
            atol=1e-12,
            rtol=0,
        ),
        "legacy_diagnostic_separately_labelled": (
            summary["legacy_mixed_coordinate_diagnostic"]["status"]
            == "legacy_mixed_coordinate_diagnostic_not_a_grid_cell"
        ),
        "legacy_value_not_in_si_table": "0.285834" not in si_text,
        "no_repeatability_comparison_in_si_table": (
            "below the within-hold measurement repeatability" not in si_text.lower()
        ),
        "no_gate_pass_in_si_table": "gate pass" not in si_text.lower(),
        "no_k_frontier_in_si_table": "frontier" not in si_text.lower(),
        "no_k2_physical_interpretation_in_si_table": (
            "activation curvature" not in si_text.lower()
        ),
        "no_shortened_schedule_validation_in_si_table": (
            "validated shortened schedule" not in si_text.lower()
            and "fidelity is preserved by shortening" not in si_text.lower()
        ),
        "s14_generated_unconditionally": OUT_SI_TABLE.is_file()
        and OUT_SI_SOURCE.is_file(),
        "retired_frontier_absent": not RETIRED_FRONTIER.exists(),
    }
    failed = [name for name, passed in checks.items() if not bool(passed)]
    report = {
        "schema_version": "mc250-timing-validation-v1",
        "status": "PASS" if not failed else "FAIL",
        "checks": {name: bool(value) for name, value in checks.items()},
        "failed_checks": failed,
        "numerical_receipt": {
            "canonical_raw_native_fixed_command_rmse_Vdc": summary["canonical_K3"][
                "held_out_voltage_rmse_Vdc"
            ],
            "legacy_terminal_median_measured_current_rmse_Vdc": summary[
                "legacy_mixed_coordinate_diagnostic"
            ]["held_out_voltage_rmse_Vdc"],
            "sensitivity_grid_rmse_Vdc": {
                row["extraction_id"]: row["held_out_voltage_rmse_Vdc"]
                for row in summary["extraction_sensitivity_grid"]
            },
        },
        "artifact_sha256": {
            relative(path): sha256_file(path)
            for path in (
                OUT_DISPOSITION,
                OUT_JSON,
                OUT_PLATEAUS,
                OUT_GRID,
                OUT_RESIDUALS,
            )
            if path.exists()
        },
        "publication_artifact_binding": (
            "The final formatted Supplementary Table S14 and its released Source "
            "Data are byte-bound by the independent adversarial validation after "
            "the publication-table builder runs."
        ),
    }
    OUT_VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    OUT_VALIDATION.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if failed:
        raise AssertionError(f"MC250 validation failed: {failed}")
    return report


def build() -> dict:
    # The route decision is materialized before any corrected response summary is
    # calculated.  It is fixed by the retained reader-facing timing illustration,
    # not by whether the corrected result is favourable.
    disposition = _write_disposition_lock()
    frame = _load_raw()
    plateaus, grid, residuals = _extract_all(frame)

    OUT_PLATEAUS.parent.mkdir(parents=True, exist_ok=True)
    plateaus.to_csv(OUT_PLATEAUS, index=False, lineterminator="\n")
    grid.to_csv(OUT_GRID, index=False, lineterminator="\n")
    residuals.to_csv(OUT_RESIDUALS, index=False, lineterminator="\n")
    _write_si_outputs(plateaus, grid, residuals)

    summary = _build_summary(frame, plateaus, grid, residuals, disposition)
    OUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    validation = _validate(summary, plateaus, grid, residuals)
    summary["validation_status"] = validation["status"]
    return summary


if __name__ == "__main__":
    result = build()
    canonical = result["canonical_K3"]
    print(
        "MC250 Route A: canonical fixed-command-current K=3 "
        f"RMSE={canonical['held_out_voltage_rmse_Vdc']:.12f} Vdc "
        f"(reader-facing 0.097 Vdc)"
    )
    for cell in result["extraction_sensitivity_grid"]:
        print(
            f"{cell['extraction_id']}: "
            f"RMSE={cell['held_out_voltage_rmse_Vdc']:.12f} Vdc, "
            f"max={cell['held_out_voltage_max_absolute_error_Vdc']:.12f} Vdc"
        )
    print(f"validation={result['validation_status']}")
