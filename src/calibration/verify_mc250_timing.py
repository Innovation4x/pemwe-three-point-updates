"""Independent adversarial verifier for the MC250 Route-A timing diagnostic.

The verifier intentionally does not import ``mc250_holdout_fidelity``.  It
parses the raw CSV with the Python standard library, performs the four
fixed-command-current fits with high-precision ``mpmath`` arithmetic, and
then checks every numerical and reader-facing MC250 artifact.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import mpmath as mp


mp.mp.dps = 60

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "external" / "aries_nrel_mc250" / "characterization_200.csv"
MASTER = ROOT / "results" / "mc250_holdout_fidelity.json"
PLATEAUS = ROOT / "results" / "mc250_holdout_fidelity_plateaus.csv"
GRID = ROOT / "results" / "mc250_holdout_extraction_grid.csv"
RESIDUALS = ROOT / "results" / "mc250_holdout_extraction_residuals.csv"
LOCK = ROOT / "results" / "publication" / "endpoint" / "mc250_timing_disposition.json"
INTERNAL_VALIDATION = (
    ROOT / "results" / "publication" / "endpoint" / "mc250_timing_validation.json"
)
REPORT = (
    ROOT
    / "results"
    / "publication"
    / "endpoint"
    / "mc250_timing_adversarial_validation.json"
)
SI_TABLE = (
    ROOT
    / "results"
    / "publication"
    / "supplementary"
    / "tables"
    / "Supplementary_Table_S14.tex"
)
SI_SOURCE = (
    ROOT
    / "results"
    / "publication"
    / "supplementary"
    / "source_data"
    / "SI_Table_S14_mc250_holdout_display.csv"
)
RETIRED_FRONTIER = ROOT / "results" / "mc250_holdout_fidelity_frontier.csv"

SOURCE_SHA256 = "615eb1eae1b9ae0f2175781bde25f0179ffa695a31c8ef45bad386a3edac866f"
COMMANDS = tuple(range(300, 3001, 300))
ANCHORS = (300, 600, 3000)
AUDIT = tuple(range(900, 2701, 300))
EXPECTED_CANONICAL = mp.mpf("0.09687794286095759")
TOLERANCE = mp.mpf("5e-12")

EXTRACTIONS = {
    "central_trim60_mean": ("central_trim60", "mean"),
    "central_trim60_median": ("central_trim60", "median"),
    "terminal_last300_mean": ("terminal_last300", "mean"),
    "terminal_last300_median": ("terminal_last300", "median"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _median(values: list[mp.mpf]) -> mp.mpf:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _read_raw() -> dict[int, list[tuple[datetime, mp.mpf, mp.mpf]]]:
    groups: dict[int, list[tuple[datetime, mp.mpf, mp.mpf]]] = {}
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise AssertionError("raw MC250 header is empty")
        timestamp_column = reader.fieldnames[0]
        for row in reader:
            command = int(mp.mpf(row["H2E_f_NLR_CurrentCmd (A)"]))
            groups.setdefault(command, []).append(
                (
                    datetime.fromisoformat(row[timestamp_column]),
                    mp.mpf(row["Power Supply Average Voltage (Vdc)"]),
                    mp.mpf(row["H2E_f_PSU_A_Current"]),
                )
            )
    for command in groups:
        groups[command] = sorted(groups[command], key=lambda value: value[0])
    return groups


def _window(
    rows: list[tuple[datetime, mp.mpf, mp.mpf]], window: str
) -> list[tuple[datetime, mp.mpf, mp.mpf]]:
    if window == "central_trim60":
        lower = rows[0][0] + timedelta(seconds=60)
        upper = rows[-1][0] - timedelta(seconds=60)
        return [row for row in rows if lower <= row[0] <= upper]
    if window == "terminal_last300":
        return rows[-300:]
    raise AssertionError(f"unknown window: {window}")


def _design(command: int) -> list[mp.mpf]:
    value = mp.mpf(command)
    return [mp.mpf(1), mp.log10(value), value]


def _calculate() -> tuple[dict, dict]:
    raw = _read_raw()
    if tuple(sorted(raw)) != COMMANDS:
        raise AssertionError("raw command grid changed")
    plateaus: dict[tuple[str, int], dict] = {}
    results: dict[str, dict] = {}

    for extraction_id, (window, statistic) in EXTRACTIONS.items():
        voltages: dict[int, mp.mpf] = {}
        for command in COMMANDS:
            selected = _window(raw[command], window)
            values = [row[1] for row in selected]
            voltage = mp.fsum(values) / len(values) if statistic == "mean" else _median(values)
            measured_currents = [row[2] for row in selected]
            plateaus[(extraction_id, command)] = {
                "n": len(selected),
                "start": selected[0][0].isoformat(),
                "end": selected[-1][0].isoformat(),
                "voltage": voltage,
                "measured_current_median": _median(measured_currents),
            }
            voltages[command] = voltage

        design = mp.matrix([_design(command) for command in ANCHORS])
        response = mp.matrix([voltages[command] for command in ANCHORS])
        coefficient = mp.lu_solve(design, response)
        residual = {
            command: mp.fdot(_design(command), coefficient) - voltages[command]
            for command in AUDIT
        }
        rmse = mp.sqrt(mp.fsum(value * value for value in residual.values()) / len(AUDIT))
        results[extraction_id] = {
            "coefficients": list(coefficient),
            "residuals": residual,
            "rmse": rmse,
            "maximum": max(abs(value) for value in residual.values()),
        }
    return plateaus, results


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(value, expected, tolerance: mp.mpf = TOLERANCE) -> bool:
    return abs(mp.mpf(str(value)) - mp.mpf(expected)) <= tolerance


def verify() -> dict:
    plateaus, computed = _calculate()
    master = json.loads(MASTER.read_text(encoding="utf-8"))
    grid_rows = _load_csv(GRID)
    plateau_rows = _load_csv(PLATEAUS)
    residual_rows = _load_csv(RESIDUALS)
    si_rows = _load_csv(SI_SOURCE)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    internal = json.loads(INTERNAL_VALIDATION.read_text(encoding="utf-8"))
    table_text = SI_TABLE.read_text(encoding="utf-8")
    master_text = MASTER.read_text(encoding="utf-8")

    grid_by_id = {row["extraction_id"]: row for row in grid_rows}
    plateau_by_key = {
        (row["extraction_id"], int(float(row["command_A"]))): row
        for row in plateau_rows
    }
    residual_by_key = {
        (row["extraction_id"], int(float(row["command_A"]))): row
        for row in residual_rows
    }
    master_grid = {
        row["extraction_id"]: row for row in master["extraction_sensitivity_grid"]
    }

    numerical_cells = {}
    numerical_match = True
    support_match = True
    plateau_match = True
    residual_match = True
    measured_terminal_medians_equal_commands = True
    for extraction_id, calculated in computed.items():
        numerical_cells[extraction_id] = {
            "high_precision_rmse_Vdc": mp.nstr(calculated["rmse"], 40),
            "high_precision_max_absolute_error_Vdc": mp.nstr(
                calculated["maximum"], 40
            ),
        }
        output = grid_by_id[extraction_id]
        master_output = master_grid[extraction_id]
        numerical_match &= _close(
            output["held_out_voltage_rmse_Vdc"], calculated["rmse"]
        )
        numerical_match &= _close(
            output["held_out_voltage_max_absolute_error_Vdc"],
            calculated["maximum"],
        )
        numerical_match &= _close(
            master_output["held_out_voltage_rmse_Vdc"], calculated["rmse"]
        )
        numerical_match &= _close(
            master_output["held_out_voltage_max_absolute_error_Vdc"],
            calculated["maximum"],
        )
        support_match &= tuple(ast.literal_eval(output["anchor_commands_A"])) == tuple(
            float(value) for value in ANCHORS
        )
        support_match &= tuple(ast.literal_eval(output["audit_commands_A"])) == tuple(
            float(value) for value in AUDIT
        )

        for command in COMMANDS:
            calculated_plateau = plateaus[(extraction_id, command)]
            output_plateau = plateau_by_key[(extraction_id, command)]
            plateau_match &= int(output_plateau["retained_n_rows"]) == calculated_plateau["n"]
            plateau_match &= (
                output_plateau["window_start_timestamp"]
                == calculated_plateau["start"]
            )
            plateau_match &= (
                output_plateau["window_end_timestamp"] == calculated_plateau["end"]
            )
            plateau_match &= _close(
                output_plateau["voltage_Vdc"], calculated_plateau["voltage"]
            )
            if extraction_id == "terminal_last300_median":
                measured_terminal_medians_equal_commands &= _close(
                    calculated_plateau["measured_current_median"], command
                )
        for command in AUDIT:
            output_residual = residual_by_key[(extraction_id, command)]
            residual_match &= _close(
                output_residual["residual_predicted_minus_observed_Vdc"],
                calculated["residuals"][command],
            )

    lock_payload = {
        key: value
        for key, value in lock.items()
        if key not in {"lock_hash_scope", "lock_payload_sha256"}
    }
    lock_hash = hashlib.sha256(
        json.dumps(
            lock_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    canonical_mp = computed["central_trim60_mean"]["rmse"]
    canonical_master = master["canonical_K3"]["held_out_voltage_rmse_Vdc"]
    si_canonical = [
        row for row in si_rows if row["record_type"] == "canonical_held_out_step"
    ]
    si_grid = [
        row
        for row in si_rows
        if row["record_type"]
        == "fully_enumerated_post_hoc_sensitivity_summary"
    ]
    legacy = master["legacy_mixed_coordinate_diagnostic"]

    checks = {
        "raw_sha256_locked": sha256(SOURCE) == SOURCE_SHA256,
        "canonical_matches_review_contract": _close(
            canonical_mp, EXPECTED_CANONICAL, mp.mpf("1e-13")
        ),
        "canonical_master_matches_high_precision": _close(
            canonical_master, canonical_mp
        ),
        "all_four_grid_cells_match_high_precision": numerical_match,
        "all_grid_cells_use_same_fixed_support": support_match,
        "all_forty_plateau_records_match": plateau_match
        and len(plateau_rows) == 40,
        "all_twenty_eight_residuals_match": residual_match
        and len(residual_rows) == 28,
        "terminal_measured_current_medians_equal_command_in_this_record": (
            measured_terminal_medians_equal_commands
        ),
        "legacy_mixed_coordinate_explicitly_separate": (
            legacy["status"]
            == "legacy_mixed_coordinate_diagnostic_not_a_grid_cell"
            and _close(
                legacy["held_out_voltage_rmse_Vdc"],
                mp.mpf("0.28583410227072814"),
            )
        ),
        "route_a_lock_valid": lock["route"] == "A"
        and lock["route_selection_uses_corrected_outcome"] is False
        and lock_hash == lock["lock_payload_sha256"],
        "internal_validation_passed": internal["status"] == "PASS"
        and not internal["failed_checks"],
        "internal_validation_does_not_claim_downstream_publication_hashes": all(
            rel(path) not in internal.get("artifact_sha256", {})
            for path in (SI_TABLE, SI_SOURCE)
        ),
        "old_gate_schema_removed": all(
            f'"{key}"' not in master_text
            for key in (
                "measurement_repeatability",
                "held_out_gate",
                "held_out_IV_power_rmse_kW",
                "held_out_IV_power_rel_pct",
            )
        ),
        "retired_changing_complement_frontier_absent": not RETIRED_FRONTIER.exists(),
        "si_has_seven_canonical_steps_and_four_grid_cells": len(si_canonical) == 7
        and len(si_grid) == 4
        and len(si_rows) == 11,
        "si_table_reports_canonical_rounding": "0.097~Vdc RMSE" in table_text,
        "si_table_labels_post_hoc": "Post-hoc MC250" in table_text,
        "si_table_disclaims_schedule_and_saving": (
            "No three-hold schedule or elapsed-time saving was tested."
            in table_text
            and "no separate transition or stabilization allowance or "
            "criterion was defined or quantified."
            in table_text
        ),
        "si_table_does_not_compare_to_repeatability": (
            "below the within-hold measurement repeatability"
            not in table_text.lower()
        ),
        "si_table_has_no_gate_frontier_or_k2_claim": all(
            phrase not in table_text.lower()
            for phrase in (
                "gate pass",
                "dwell--fidelity frontier",
                "four or more holds do not improve",
                "activation curvature",
                "validated shortened schedule",
            )
        ),
        "si_table_excludes_legacy_power_metrics": all(
            phrase not in table_text
            for phrase in ("0.589669", "0.59~kW", "0.0868", "0.09\\%")
        ),
    }
    failed = [name for name, passed in checks.items() if not bool(passed)]
    report = {
        "schema_version": "mc250-independent-adversarial-validation-v1",
        "status": "PASS" if not failed else "FAIL",
        "implementation_independence": (
            "raw CSV parsed with csv/datetime; high-precision fits use mpmath; "
            "the production analysis module is not imported"
        ),
        "numeric_tolerance_Vdc": str(TOLERANCE),
        "checks": {name: bool(value) for name, value in checks.items()},
        "failed_checks": failed,
        "high_precision_receipt": {
            "canonical_rmse_Vdc": mp.nstr(canonical_mp, 40),
            "review_contract_rmse_Vdc": mp.nstr(EXPECTED_CANONICAL, 40),
            "canonical_absolute_difference_Vdc": mp.nstr(
                abs(canonical_mp - EXPECTED_CANONICAL), 20
            ),
            "grid": numerical_cells,
            "central_window_retained_rows_by_command": {
                str(command): plateaus[("central_trim60_mean", command)]["n"]
                for command in COMMANDS
            },
        },
        "artifact_sha256": {
            rel(path): sha256(path)
            for path in (
                SOURCE,
                MASTER,
                PLATEAUS,
                GRID,
                RESIDUALS,
                LOCK,
                INTERNAL_VALIDATION,
                SI_TABLE,
                SI_SOURCE,
            )
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if failed:
        raise AssertionError(f"independent MC250 validation failed: {failed}")
    return report


if __name__ == "__main__":
    receipt = verify()
    print(
        f"MC250 independent adversarial validation={receipt['status']}; "
        f"checks={len(receipt['checks'])}; failed={len(receipt['failed_checks'])}"
    )
