"""FZ-Jülich laboratory semi-synthetic wind-profile bounded application.

This module implements the frozen post-hoc contract in
the frozen prospective-analysis contract. It does not
estimate an operational saving or validate a prospective sparse protocol.  It
asks a narrower question: on the recorded dynamic current support, how do a
session-specific dense static model and its fixed three-anchor reduction differ
in voltage reconstruction and calculated DC-energy bias?

The execution is deliberately two-stage:

1. ``--lock`` writes the response-independent contract only.
2. ``--run`` requires an unchanged contract and then generates all results.

The model is fitted independently for each Cell 2--5 and each conventional
static session.  A dynamic block can use only its most recent preceding static
session.  Dynamic integration uses original adjacent rows; rejected rows are
never bridged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "external_realworld_wind"
OUTPUT_DIR = ROOT / "results" / "publication" / "endpoint" / "fzj_bounded_application"

STATIC_PATH = DATA_DIR / "PEM_recorded_data.csv"
DYNAMIC_PATH = DATA_DIR / "PEM_dyn_wind_data.csv"
AUTHOR_CODE_PATH = DATA_DIR / "DynEx.py"

EXPECTED_HASHES = {
    "static": "45643d274947331a8ff3e7ec61fdc468fdff44acbe34305de24866b266727621",
    "dynamic": "17e857a130c1674092e19966c81abafd6feea39deeff40d66a9da1cbf0ebd4bc",
    "author_code": "d50aae5cd563ef756171c626d573ac710c84c6119386321a29331190b9af0364",
}

TIMESTAMP_COLUMN = "Unix Timestamp / s"
CELLS = (2, 3, 4, 5)
ACTIVE_AREA_CM2 = 17.64
EXPECTED_COMMAND_V = (
    1.30,
    1.35,
    1.40,
    1.45,
    1.48,
    1.50,
    1.53,
    1.55,
    1.60,
    1.65,
    1.70,
    1.75,
    1.80,
    1.85,
    1.90,
    1.95,
    2.00,
)
STATIC_TO_DYNAMIC = {
    "D0": "S0",
    "D1": "S1",
    "D2": "S2",
    "D3": "S3",
    "D4": "S4",
    "D5": "S5",
    "D6": "S6",
    "D7": "S7",
    "D8": "S7",
    "D9": "S8",
}
DIRECT_BLOCKS = ("D0", "D2", "D4", "D5", "D6", "D7")
DELAYED_BLOCKS = ("D1", "D3", "D8", "D9")
EXPECTED_HANDOFF_GAPS_S = {
    "D0": 25.0,
    "D1": 103809.0,
    "D2": 25.0,
    "D3": 36452.0,
    "D4": 25.0,
    "D5": 25.0,
    "D6": 25.0,
    "D7": 25.0,
    "D8": 69923.0,
    "D9": 14754.0,
}

NOMINAL_SAMPLING_S = 5.0
GAP_THRESHOLD_S = 50.0
STATIC_MODEL_MIN_TARGET_V = 1.45
STATIC_MODEL_MAX_TARGET_V = 2.00
MIN_CURRENT_DENSITY_A_CM2 = 0.10
VOLTAGE_QC_V = (0.5, 3.5)
TEMPERATURE_QC_C = (75.0, 85.0)

CONTRACT_PATH = OUTPUT_DIR / "contract.json"
SESSION_MAP_PATH = OUTPUT_DIR / "session_map.csv"
PLATEAU_AUDIT_PATH = OUTPUT_DIR / "static_plateau_audit.csv"
METRICS_PATH = OUTPUT_DIR / "cell_session_metrics.csv"
ATTRITION_PATH = OUTPUT_DIR / "support_attrition.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"


class ContractError(RuntimeError):
    """Raised when an immutable protocol condition is not satisfied."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(json_ready(value), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def build_contract_payload() -> dict[str, Any]:
    return {
        "schema_version": "fzj-bounded-application-v1",
        "analysis_id": "FZJ_PEMWE_static_to_dynamic_K3",
        "lock_status": "locked_before_metric_calculation",
        "design_status": "post_hoc_outcome_inspected_predictor_only_rule",
        "scientific_scope": (
            "bounded forward calculation on laboratory dynamic operation under "
            "a semi-synthetic wind-derived profile"
        ),
        "claim_ceiling": [
            "not a field deployment",
            "not a measured energy saving",
            "not a hydrogen-production estimate",
            "not a controller replay",
            "not a plant intervention",
            "not a prospective validation of a universal three-point protocol",
        ],
        "inputs": {
            "static": {
                "path": relpath(STATIC_PATH),
                "sha256": EXPECTED_HASHES["static"],
            },
            "dynamic": {
                "path": relpath(DYNAMIC_PATH),
                "sha256": EXPECTED_HASHES["dynamic"],
            },
            "author_code_provenance_only": {
                "path": relpath(AUTHOR_CODE_PATH),
                "sha256": EXPECTED_HASHES["author_code"],
                "global_edge_extraction_used": False,
            },
        },
        "channels": list(CELLS),
        "active_area_cm2": ACTIVE_AREA_CM2,
        "timestamp_column": TIMESTAMP_COLUMN,
        "segmentation": {
            "sort": "ascending timestamp, stable mergesort",
            "nominal_sampling_interval_s": NOMINAL_SAMPLING_S,
            "gap_rule": "raw adjacent timestamp gap > 50 s",
            "gap_threshold_s": GAP_THRESHOLD_S,
            "expected_static_sessions": 9,
            "expected_static_rows_per_session": 1859,
            "expected_dynamic_blocks": 10,
        },
        "static_plateau_extraction": {
            "command": "Target Voltage Cell c / V",
            "target_current_constant_A": 74.088,
            "branch": "first ascending 1.30-to-2.00 V branch only",
            "expected_command_sequence_V": list(EXPECTED_COMMAND_V),
            "tail_rule": (
                "arithmetic mean of the final 10 time-ordered raw rows, "
                "including the row immediately before the command transition"
            ),
            "tail_rows": 10,
            "candidate_qc_scope": "target-voltage plateaux from 1.45 to 2.00 V",
            "candidate_qc": {
                "minimum_raw_rows": 10,
                "finite_timestamp_current_voltage_temperature": True,
                "duplicate_tail_timestamps": 0,
                "mean_voltage_V": list(VOLTAGE_QC_V),
                "mean_current_A": ">0",
                "mean_temperature_C": list(TEMPERATURE_QC_C),
            },
            "model_eligibility": {
                "target_voltage_V": [
                    STATIC_MODEL_MIN_TARGET_V,
                    STATIC_MODEL_MAX_TARGET_V,
                ],
                "minimum_current_density_A_cm2": MIN_CURRENT_DENSITY_A_CM2,
                "minimum_plateaux": 4,
                "strictly_increasing_distinct_actual_current_means": True,
                "basis": ["1", "log10(I / 1 A)", "I"],
                "full_column_rank": True,
            },
        },
        "models": {
            "dense": "unweighted OLS on every eligible plateau",
            "sparse_K": 3,
            "sparse_anchor_rule": (
                "two lowest and highest ascending-branch actual-current "
                "plateau means; ties by command index then raw acquisition index"
            ),
            "prediction_clipping": False,
            "session_pooling": False,
            "future_static_information": False,
            "dynamic_response_used_for_selection": False,
        },
        "static_to_dynamic_map": STATIC_TO_DYNAMIC,
        "handoff": {
            "definition": "first timestamp(D) - last timestamp(mapped S)",
            "primary_eligibility": "0 < gap <= 50 s",
            "primary_blocks": list(DIRECT_BLOCKS),
            "mandatory_delayed_blocks": list(DELAYED_BLOCKS),
            "expected_gap_s": EXPECTED_HANDOFF_GAPS_S,
        },
        "dynamic_interval_contract": {
            "source": "raw actual current, voltage, temperature and timestamp",
            "resampling": False,
            "interpolation": False,
            "bridging_rejected_rows": False,
            "adjacency": "original adjacent rows within each pre-QC block",
            "U_time": "0 < dt <= 50 s",
            "U_QC": (
                "U_time with finite endpoints, I>0 A, 0.5<=V<=3.5 V, "
                "75<=T<=85 degC"
            ),
            "U_support": (
                "U_QC with both endpoint currents inside the mapped dense/K3 "
                "common eligible static-current hull"
            ),
            "quadrature": "raw-adjacent trapezoidal",
        },
        "metrics": {
            "e_V": "charge-weighted absolute measured-reference voltage error",
            "delta_e_V": "e_V(K3)-e_V(dense), signed",
            "d_V": "charge-weighted absolute K3-dense voltage displacement",
            "b_E": "signed measured-energy-normalized voltage-model energy bias",
            "delta_b_E": "signed measured-energy-normalized K3-dense difference",
            "support_attrition_denominator": "U_QC",
            "qc_valid_time_denominator": "U_time",
            "qc_invalid_charge_energy": (
                "undefined because required measurement is invalid"
            ),
        },
        "aggregation": {
            "primary_blocks": list(DIRECT_BLOCKS),
            "per_cell_primary": (
                "sum numerators and denominators across all six required blocks, "
                "then form ratios; abstain if any required block is undefined"
            ),
            "cross_cell": (
                "display Cell 2-5 separately; descriptive median and full range "
                "only when all four shared-rig channels are valid"
            ),
            "duration_dominance_sensitivity": (
                "within-cell equal-block median across the six direct blocks"
            ),
            "gap_sensitivity": (
                "all-ten, direct-six and delayed-four charge-pooled and "
                "equal-block summaries; no available-case pooling"
            ),
            "population_inference": False,
            "row_level_p_values": False,
            "pass_threshold": None,
        },
    }


def build_contract() -> dict[str, Any]:
    payload = build_contract_payload()
    return {**payload, "contract_payload_sha256": canonical_hash(payload)}


def validate_input_hashes() -> dict[str, str]:
    paths = {
        "static": STATIC_PATH,
        "dynamic": DYNAMIC_PATH,
        "author_code": AUTHOR_CODE_PATH,
    }
    observed: dict[str, str] = {}
    for key, path in paths.items():
        if not path.is_file():
            raise ContractError(f"Missing authoritative input: {relpath(path)}")
        observed[key] = sha256_file(path)
        if observed[key] != EXPECTED_HASHES[key]:
            raise ContractError(
                f"Hash mismatch for {key}: {observed[key]} != {EXPECTED_HASHES[key]}"
            )
    return observed


def lock_contract() -> str:
    validate_input_hashes()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected = build_contract()
    if CONTRACT_PATH.exists():
        observed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        if observed != expected:
            raise ContractError(
                "Existing contract differs from the frozen contract; refusing overwrite"
            )
    else:
        write_json(CONTRACT_PATH, expected)
    return expected["contract_payload_sha256"]


def require_contract() -> dict[str, Any]:
    if not CONTRACT_PATH.is_file():
        raise ContractError("contract.json is absent; run --lock before --run")
    observed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    expected = build_contract()
    if observed != expected:
        raise ContractError("contract.json does not match the executable contract")
    stored_hash = observed.pop("contract_payload_sha256")
    if canonical_hash(observed) != stored_hash:
        raise ContractError("contract payload hash is invalid")
    observed["contract_payload_sha256"] = stored_hash
    validate_input_hashes()
    return observed


def unique_column(columns: Iterable[str], prefix: str) -> str:
    matches = [column for column in columns if column.startswith(prefix)]
    if len(matches) != 1:
        raise ContractError(f"Expected one column starting {prefix!r}; found {matches}")
    return matches[0]


def cell_columns(columns: Iterable[str], cell: int) -> dict[str, str]:
    columns = list(columns)
    return {
        "target_current": unique_column(
            columns, f"Target Current Cell {cell} / A"
        ),
        "actual_current": unique_column(
            columns, f"Actual Current Cell {cell} / A"
        ),
        "target_voltage": unique_column(
            columns, f"Target Voltage Cell {cell} / V"
        ),
        "actual_voltage": unique_column(
            columns, f"Actual Voltage Cell {cell} / V"
        ),
        "actual_temperature": unique_column(
            columns, f"Actual Temperature Cell {cell} / "
        ),
    }


def actual_cell_columns(columns: Iterable[str], cell: int) -> dict[str, str]:
    """Resolve only the measured channels required from the dynamic file."""
    columns = list(columns)
    return {
        "actual_current": unique_column(
            columns, f"Actual Current Cell {cell} / A"
        ),
        "actual_voltage": unique_column(
            columns, f"Actual Voltage Cell {cell} / V"
        ),
        "actual_temperature": unique_column(
            columns, f"Actual Temperature Cell {cell} / "
        ),
    }


def sort_and_split(
    frame: pd.DataFrame, prefix: str
) -> tuple[pd.DataFrame, list[pd.DataFrame], float, np.ndarray]:
    frame = frame.copy()
    frame["_raw_row"] = np.arange(len(frame), dtype=np.int64)
    frame[TIMESTAMP_COLUMN] = pd.to_numeric(
        frame[TIMESTAMP_COLUMN], errors="coerce"
    )
    if not np.isfinite(frame[TIMESTAMP_COLUMN].to_numpy(float)).all():
        raise ContractError(f"{prefix} contains a non-finite timestamp")
    frame = frame.sort_values(
        [TIMESTAMP_COLUMN, "_raw_row"], kind="mergesort"
    ).reset_index(drop=True)
    timestamp = frame[TIMESTAMP_COLUMN].to_numpy(float)
    dt = np.diff(timestamp)
    positive = dt[dt > 0]
    if positive.size == 0:
        raise ContractError(f"{prefix} has no positive adjacent timestamp interval")
    median_positive = float(np.median(positive))
    threshold = 10.0 * median_positive
    if not math.isclose(
        median_positive, NOMINAL_SAMPLING_S, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError(
            f"{prefix} median positive dt is {median_positive}, expected 5 s"
        )
    if not math.isclose(
        threshold, GAP_THRESHOLD_S, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError(f"{prefix} computed gap threshold is not 50 s")
    cut = np.flatnonzero(dt > threshold) + 1
    bounds = np.r_[0, cut, len(frame)]
    blocks = [
        frame.iloc[bounds[index] : bounds[index + 1]].copy()
        for index in range(len(bounds) - 1)
    ]
    return frame, blocks, median_positive, dt


def load_inputs() -> tuple[
    pd.DataFrame,
    list[pd.DataFrame],
    pd.DataFrame,
    list[pd.DataFrame],
    dict[str, Any],
]:
    static = pd.read_csv(STATIC_PATH)
    dynamic_usecols = [TIMESTAMP_COLUMN]
    for cell in CELLS:
        cols = cell_columns(static.columns, cell)
        dynamic_usecols.extend(
            [
                cols["actual_current"],
                cols["actual_voltage"],
                cols["actual_temperature"],
            ]
        )
    dynamic = pd.read_csv(DYNAMIC_PATH, usecols=dynamic_usecols)
    static_sorted, static_blocks, static_median, static_dt = sort_and_split(
        static, "static"
    )
    dynamic_sorted, dynamic_blocks, dynamic_median, dynamic_dt = sort_and_split(
        dynamic, "dynamic"
    )
    if len(static_blocks) != 9:
        raise ContractError(f"Expected 9 static sessions; observed {len(static_blocks)}")
    if [len(block) for block in static_blocks] != [1859] * 9:
        raise ContractError(
            f"Static session row counts differ: {[len(block) for block in static_blocks]}"
        )
    if len(dynamic_blocks) != 10:
        raise ContractError(
            f"Expected 10 dynamic blocks; observed {len(dynamic_blocks)}"
        )
    gap_dt = dynamic_dt[dynamic_dt > GAP_THRESHOLD_S]
    segmentation = {
        "static_rows": len(static_sorted),
        "dynamic_rows": len(dynamic_sorted),
        "static_median_positive_dt_s": static_median,
        "dynamic_median_positive_dt_s": dynamic_median,
        "static_session_rows": [len(block) for block in static_blocks],
        "dynamic_block_rows": [len(block) for block in dynamic_blocks],
        "dynamic_duplicate_timestamp_intervals": int(np.sum(dynamic_dt == 0)),
        "dynamic_inter_block_gap_count": int(gap_dt.size),
        "dynamic_inter_block_gap_duration_s": float(np.sum(gap_dt)),
        "dynamic_observed_block_duration_s": float(
            sum(
                block[TIMESTAMP_COLUMN].iloc[-1]
                - block[TIMESTAMP_COLUMN].iloc[0]
                for block in dynamic_blocks
            )
        ),
    }
    return (
        static_sorted,
        static_blocks,
        dynamic_sorted,
        dynamic_blocks,
        segmentation,
    )


def fit_ols(current_A: np.ndarray, voltage_V: np.ndarray) -> np.ndarray:
    current_A = np.asarray(current_A, dtype=float)
    voltage_V = np.asarray(voltage_V, dtype=float)
    if (
        current_A.size < 3
        or not np.isfinite(current_A).all()
        or not np.isfinite(voltage_V).all()
        or np.any(current_A <= 0)
    ):
        raise ContractError("OLS received invalid inputs")
    design = np.column_stack(
        [np.ones(current_A.size), np.log10(current_A), current_A]
    )
    if np.linalg.matrix_rank(design) != 3:
        raise ContractError("OLS design is not full column rank")
    coefficient, _, _, _ = np.linalg.lstsq(design, voltage_V, rcond=None)
    if not np.isfinite(coefficient).all():
        raise ContractError("OLS returned a non-finite coefficient")
    return coefficient


def predict(coefficient: np.ndarray, current_A: np.ndarray) -> np.ndarray:
    current_A = np.asarray(current_A, dtype=float)
    result = np.full(current_A.shape, np.nan, dtype=float)
    valid = np.isfinite(current_A) & (current_A > 0)
    result[valid] = (
        coefficient[0]
        + coefficient[1] * np.log10(current_A[valid])
        + coefficient[2] * current_A[valid]
    )
    return result


def extract_static_models(
    static_blocks: list[pd.DataFrame],
) -> tuple[dict[tuple[str, int], dict[str, Any]], pd.DataFrame]:
    models: dict[tuple[str, int], dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []

    for session_index, block in enumerate(static_blocks):
        session = f"S{session_index}"
        for cell in CELLS:
            cols = cell_columns(block.columns, cell)
            target_current = pd.to_numeric(
                block[cols["target_current"]], errors="coerce"
            ).to_numpy(float)
            if (
                not np.isfinite(target_current).all()
                or not np.allclose(target_current, 74.088, rtol=0, atol=1e-12)
            ):
                raise ContractError(
                    f"{session} Cell {cell}: target current is not constant 74.088 A"
                )

            target_voltage = pd.to_numeric(
                block[cols["target_voltage"]], errors="coerce"
            ).to_numpy(float)
            if not np.isfinite(target_voltage).all():
                raise ContractError(
                    f"{session} Cell {cell}: non-finite target voltage"
                )
            starts = np.r_[0, np.flatnonzero(np.diff(target_voltage) != 0) + 1]
            ends = np.r_[starts[1:], len(block)]
            commands = target_voltage[starts]
            first_candidates = np.flatnonzero(
                np.isclose(commands, EXPECTED_COMMAND_V[0], rtol=0, atol=1e-12)
            )
            if first_candidates.size == 0:
                raise ContractError(
                    f"{session} Cell {cell}: ascending 1.30 V run is absent"
                )
            first = int(first_candidates[0])
            negative_edge = np.flatnonzero(np.diff(commands[first:]) < 0)
            if negative_edge.size == 0:
                raise ContractError(
                    f"{session} Cell {cell}: descending edge is absent"
                )
            ascending_run_count = int(negative_edge[0] + 1)
            command_slice = commands[first : first + ascending_run_count]
            if len(command_slice) != len(EXPECTED_COMMAND_V) or not np.allclose(
                command_slice,
                np.asarray(EXPECTED_COMMAND_V),
                rtol=0,
                atol=1e-12,
            ):
                raise ContractError(
                    f"{session} Cell {cell}: unexpected ascending sequence "
                    f"{command_slice.tolist()}"
                )

            cell_audit: list[dict[str, Any]] = []
            for command_index in range(len(EXPECTED_COMMAND_V)):
                run_index = first + command_index
                run_start = int(starts[run_index])
                run_end_exclusive = int(ends[run_index])
                run = block.iloc[run_start:run_end_exclusive]
                tail = run.tail(10)
                raw_rows = tail["_raw_row"].to_numpy(np.int64)
                timestamp = pd.to_numeric(
                    tail[TIMESTAMP_COLUMN], errors="coerce"
                ).to_numpy(float)
                current = pd.to_numeric(
                    tail[cols["actual_current"]], errors="coerce"
                ).to_numpy(float)
                voltage = pd.to_numeric(
                    tail[cols["actual_voltage"]], errors="coerce"
                ).to_numpy(float)
                temperature = pd.to_numeric(
                    tail[cols["actual_temperature"]], errors="coerce"
                ).to_numpy(float)
                extraction_valid = (
                    len(run) >= 10
                    and len(tail) == 10
                    and np.isfinite(timestamp).all()
                    and np.isfinite(current).all()
                    and np.isfinite(voltage).all()
                    and np.isfinite(temperature).all()
                    and len(np.unique(timestamp)) == len(timestamp)
                )
                mean_current = (
                    float(np.mean(current)) if extraction_valid else float("nan")
                )
                mean_voltage = (
                    float(np.mean(voltage)) if extraction_valid else float("nan")
                )
                mean_temperature = (
                    float(np.mean(temperature))
                    if extraction_valid
                    else float("nan")
                )
                in_model_window = (
                    STATIC_MODEL_MIN_TARGET_V - 1e-12
                    <= EXPECTED_COMMAND_V[command_index]
                    <= STATIC_MODEL_MAX_TARGET_V + 1e-12
                )
                candidate_qc_valid = bool(
                    extraction_valid
                    and VOLTAGE_QC_V[0] <= mean_voltage <= VOLTAGE_QC_V[1]
                    and mean_current > 0
                    and TEMPERATURE_QC_C[0]
                    <= mean_temperature
                    <= TEMPERATURE_QC_C[1]
                )
                density = mean_current / ACTIVE_AREA_CM2
                model_eligible = bool(
                    in_model_window
                    and candidate_qc_valid
                    and density >= MIN_CURRENT_DENSITY_A_CM2
                )
                record = {
                    "static_session": session,
                    "cell": cell,
                    "command_index": command_index,
                    "target_voltage_V": EXPECTED_COMMAND_V[command_index],
                    "raw_run_rows": len(run),
                    "tail_first_raw_row": int(raw_rows[0]) if len(raw_rows) else None,
                    "tail_last_raw_row": int(raw_rows[-1]) if len(raw_rows) else None,
                    "tail_first_timestamp_s": (
                        float(timestamp[0]) if len(timestamp) else None
                    ),
                    "tail_last_timestamp_s": (
                        float(timestamp[-1]) if len(timestamp) else None
                    ),
                    "tail_duplicate_timestamp_count": (
                        int(len(timestamp) - len(np.unique(timestamp)))
                        if len(timestamp)
                        else None
                    ),
                    "mean_actual_current_A": mean_current,
                    "mean_current_density_A_cm2": density,
                    "mean_actual_voltage_V": mean_voltage,
                    "mean_actual_temperature_C": mean_temperature,
                    "tail_extraction_valid": extraction_valid,
                    "in_model_voltage_window": in_model_window,
                    "candidate_qc_valid": candidate_qc_valid,
                    "model_eligible": model_eligible,
                    "anchor_role": "",
                }
                cell_audit.append(record)

            candidates = [
                row for row in cell_audit if row["in_model_voltage_window"]
            ]
            if not all(row["candidate_qc_valid"] for row in candidates):
                models[(session, cell)] = {
                    "status": "abstain_static_candidate_qc_failure",
                    "failure_reason": (
                        "at least one 1.45--2.00 V ascending plateau failed "
                        "the locked tail QC"
                    ),
                }
                audit_rows.extend(cell_audit)
                continue
            eligible = [row for row in cell_audit if row["model_eligible"]]
            eligible_sorted = sorted(
                eligible,
                key=lambda row: (
                    row["mean_actual_current_A"],
                    row["command_index"],
                    row["tail_first_raw_row"],
                ),
            )
            currents = np.asarray(
                [row["mean_actual_current_A"] for row in eligible_sorted],
                dtype=float,
            )
            voltages = np.asarray(
                [row["mean_actual_voltage_V"] for row in eligible_sorted],
                dtype=float,
            )
            if (
                len(eligible_sorted) < 4
                or np.any(np.diff(currents) <= 0)
                or np.linalg.matrix_rank(
                    np.column_stack(
                        [np.ones(len(currents)), np.log10(currents), currents]
                    )
                )
                != 3
            ):
                models[(session, cell)] = {
                    "status": "abstain_static_support_failure",
                    "failure_reason": (
                        "eligible static support failed count, monotonicity, "
                        "distinctness or full-rank requirement"
                    ),
                }
                audit_rows.extend(cell_audit)
                continue
            anchor_rows = [
                eligible_sorted[0],
                eligible_sorted[1],
                eligible_sorted[-1],
            ]
            anchor_ids = {
                (row["static_session"], row["cell"], row["command_index"]): role
                for row, role in zip(
                    anchor_rows, ("low_1", "low_2", "high"), strict=True
                )
            }
            for row in cell_audit:
                row["anchor_role"] = anchor_ids.get(
                    (row["static_session"], row["cell"], row["command_index"]), ""
                )
            dense_coefficient = fit_ols(currents, voltages)
            anchor_currents = np.asarray(
                [row["mean_actual_current_A"] for row in anchor_rows], dtype=float
            )
            anchor_voltages = np.asarray(
                [row["mean_actual_voltage_V"] for row in anchor_rows], dtype=float
            )
            k3_coefficient = fit_ols(anchor_currents, anchor_voltages)
            dense_static_residual = predict(dense_coefficient, currents) - voltages
            k3_static_residual = predict(k3_coefficient, currents) - voltages
            models[(session, cell)] = {
                "status": "valid",
                "failure_reason": "",
                "n_eligible_plateaux": len(eligible_sorted),
                "hull_min_A": float(currents[0]),
                "hull_max_A": float(currents[-1]),
                "dense_coefficient": dense_coefficient,
                "k3_coefficient": k3_coefficient,
                "anchor_currents_A": anchor_currents,
                "anchor_target_voltage_V": np.asarray(
                    [row["target_voltage_V"] for row in anchor_rows], dtype=float
                ),
                "dense_static_rmse_V": float(
                    np.sqrt(np.mean(dense_static_residual**2))
                ),
                "k3_static_rmse_all_eligible_V": float(
                    np.sqrt(np.mean(k3_static_residual**2))
                ),
            }
            audit_rows.extend(cell_audit)

    return models, pd.DataFrame(audit_rows)


def make_session_map(
    static_blocks: list[pd.DataFrame], dynamic_blocks: list[pd.DataFrame]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    previous_dynamic_end: float | None = None
    for dynamic_index, dynamic in enumerate(dynamic_blocks):
        dynamic_id = f"D{dynamic_index}"
        static_id = STATIC_TO_DYNAMIC[dynamic_id]
        static_index = int(static_id[1:])
        static = static_blocks[static_index]
        static_start = float(static[TIMESTAMP_COLUMN].iloc[0])
        static_end = float(static[TIMESTAMP_COLUMN].iloc[-1])
        dynamic_start = float(dynamic[TIMESTAMP_COLUMN].iloc[0])
        dynamic_end = float(dynamic[TIMESTAMP_COLUMN].iloc[-1])
        handoff_gap = dynamic_start - static_end
        if not math.isclose(
            handoff_gap,
            EXPECTED_HANDOFF_GAPS_S[dynamic_id],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ContractError(
                f"{dynamic_id}: handoff {handoff_gap} differs from locked value"
            )
        direct = 0 < handoff_gap <= GAP_THRESHOLD_S
        if direct != (dynamic_id in DIRECT_BLOCKS):
            raise ContractError(f"{dynamic_id}: direct/delayed stratum mismatch")
        if static_end >= dynamic_start:
            raise ContractError(f"{dynamic_id}: mapped static is not preceding")
        rows.append(
            {
                "dynamic_block": dynamic_id,
                "mapped_static_session": static_id,
                "static_start_timestamp_s": static_start,
                "static_end_timestamp_s": static_end,
                "dynamic_start_timestamp_s": dynamic_start,
                "dynamic_end_timestamp_s": dynamic_end,
                "static_rows": len(static),
                "dynamic_rows": len(dynamic),
                "dynamic_duration_s": dynamic_end - dynamic_start,
                "handoff_gap_s": handoff_gap,
                "handoff_stratum": "direct" if direct else "delayed",
                "primary_direct_handoff": direct,
                "gap_from_previous_dynamic_end_s": (
                    None
                    if previous_dynamic_end is None
                    else dynamic_start - previous_dynamic_end
                ),
                "mapped_static_precedes_dynamic": True,
                "future_static_used": False,
                "session_pooling_used": False,
            }
        )
        previous_dynamic_end = dynamic_end
    return pd.DataFrame(rows)


def trapezoid(dt: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(0.5 * dt * (left + right)))


def block_calculation(
    dynamic: pd.DataFrame,
    dynamic_id: str,
    static_id: str,
    cell: int,
    model: dict[str, Any],
    segmentation: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cols = actual_cell_columns(dynamic.columns, cell)
    timestamp = pd.to_numeric(
        dynamic[TIMESTAMP_COLUMN], errors="coerce"
    ).to_numpy(float)
    current = pd.to_numeric(
        dynamic[cols["actual_current"]], errors="coerce"
    ).to_numpy(float)
    voltage = pd.to_numeric(
        dynamic[cols["actual_voltage"]], errors="coerce"
    ).to_numpy(float)
    temperature = pd.to_numeric(
        dynamic[cols["actual_temperature"]], errors="coerce"
    ).to_numpy(float)
    dt = np.diff(timestamp)
    raw_intervals = len(dt)
    u_time = np.isfinite(dt) & (dt > 0) & (dt <= GAP_THRESHOLD_S)
    endpoint_qc = (
        np.isfinite(current)
        & np.isfinite(voltage)
        & np.isfinite(temperature)
        & (current > 0)
        & (voltage >= VOLTAGE_QC_V[0])
        & (voltage <= VOLTAGE_QC_V[1])
        & (temperature >= TEMPERATURE_QC_C[0])
        & (temperature <= TEMPERATURE_QC_C[1])
    )
    u_qc = u_time & endpoint_qc[:-1] & endpoint_qc[1:]

    time_time = float(np.sum(dt[u_time]))
    time_qc = float(np.sum(dt[u_qc]))
    q_qc = (
        trapezoid(dt[u_qc], current[:-1][u_qc], current[1:][u_qc])
        if np.any(u_qc)
        else 0.0
    )
    e_qc = (
        trapezoid(
            dt[u_qc],
            current[:-1][u_qc] * voltage[:-1][u_qc],
            current[1:][u_qc] * voltage[1:][u_qc],
        )
        if np.any(u_qc)
        else 0.0
    )

    metric_base = {
        "cell": cell,
        "dynamic_block": dynamic_id,
        "mapped_static_session": static_id,
        "handoff_stratum": (
            "direct" if dynamic_id in DIRECT_BLOCKS else "delayed"
        ),
        "primary_direct_handoff": dynamic_id in DIRECT_BLOCKS,
        "static_model_status": model["status"],
        "static_failure_reason": model.get("failure_reason", ""),
        "raw_rows": len(dynamic),
        "raw_intervals": raw_intervals,
    }
    attrition = {
        **metric_base,
        "n_U_time": int(np.sum(u_time)),
        "n_U_QC": int(np.sum(u_qc)),
        "n_U_support": 0,
        "U_time_duration_s": time_time,
        "U_QC_duration_s": time_qc,
        "U_support_duration_s": 0.0,
        "qc_valid_time_fraction": (
            time_qc / time_time if time_time > 0 else None
        ),
        "U_QC_charge_C": q_qc,
        "U_support_charge_C": 0.0,
        "support_charge_fraction_of_U_QC": None,
        "U_QC_measured_energy_J": e_qc,
        "U_support_measured_energy_J": 0.0,
        "support_measured_energy_fraction_of_U_QC": None,
        "support_time_fraction_of_U_QC": None,
        "nonpositive_or_nonfinite_dt_intervals": int(np.sum(~u_time)),
        "qc_invalid_U_time_intervals": int(np.sum(u_time & ~u_qc)),
        "outside_support_U_QC_intervals": None,
        "qc_invalid_charge_energy_status": (
            "undefined because required measurement is invalid"
            if np.any(u_time & ~u_qc)
            else "not applicable; every U_time interval passed endpoint QC"
        ),
        "global_dynamic_inter_block_gap_count": segmentation[
            "dynamic_inter_block_gap_count"
        ],
        "global_dynamic_inter_block_gap_duration_s": segmentation[
            "dynamic_inter_block_gap_duration_s"
        ],
        "bridging_rejected_rows": False,
    }

    if model["status"] != "valid":
        metric_base.update(
            {
                "status": "abstain_static_model_invalid",
                "failure_reason": model.get("failure_reason", ""),
            }
        )
        return metric_base, attrition

    hull_min = float(model["hull_min_A"])
    hull_max = float(model["hull_max_A"])
    in_support_endpoint = (
        np.isfinite(current) & (current >= hull_min) & (current <= hull_max)
    )
    u_support = u_qc & in_support_endpoint[:-1] & in_support_endpoint[1:]
    time_support = float(np.sum(dt[u_support]))
    q_support = (
        trapezoid(
            dt[u_support], current[:-1][u_support], current[1:][u_support]
        )
        if np.any(u_support)
        else 0.0
    )
    e_support = (
        trapezoid(
            dt[u_support],
            current[:-1][u_support] * voltage[:-1][u_support],
            current[1:][u_support] * voltage[1:][u_support],
        )
        if np.any(u_support)
        else 0.0
    )
    attrition.update(
        {
            "n_U_support": int(np.sum(u_support)),
            "U_support_duration_s": time_support,
            "U_support_charge_C": q_support,
            "U_support_measured_energy_J": e_support,
            "support_time_fraction_of_U_QC": (
                time_support / time_qc if time_qc > 0 else None
            ),
            "support_charge_fraction_of_U_QC": (
                q_support / q_qc if q_qc > 0 else None
            ),
            "support_measured_energy_fraction_of_U_QC": (
                e_support / e_qc if e_qc > 0 else None
            ),
            "outside_support_U_QC_intervals": int(np.sum(u_qc & ~u_support)),
        }
    )

    metric_base.update(
        {
            "n_static_eligible_plateaux": model["n_eligible_plateaux"],
            "static_current_hull_min_A": hull_min,
            "static_current_hull_max_A": hull_max,
            "anchor_currents_A": ";".join(
                f"{value:.12g}" for value in model["anchor_currents_A"]
            ),
            "anchor_target_voltage_V": ";".join(
                f"{value:.12g}" for value in model["anchor_target_voltage_V"]
            ),
            "dense_coef_intercept_V": model["dense_coefficient"][0],
            "dense_coef_log10I_V": model["dense_coefficient"][1],
            "dense_coef_I_V_per_A": model["dense_coefficient"][2],
            "K3_coef_intercept_V": model["k3_coefficient"][0],
            "K3_coef_log10I_V": model["k3_coefficient"][1],
            "K3_coef_I_V_per_A": model["k3_coefficient"][2],
            "dense_static_rmse_V": model["dense_static_rmse_V"],
            "K3_static_rmse_all_eligible_V": model[
                "k3_static_rmse_all_eligible_V"
            ],
            "n_U_support_intervals": int(np.sum(u_support)),
            "Q_support_C": q_support,
            "E_measured_support_J": e_support,
        }
    )
    if not np.any(u_support) or q_support <= 0 or e_support <= 0:
        metric_base.update(
            {
                "status": "abstain_no_positive_common_support_denominator",
                "failure_reason": (
                    "no eligible raw-adjacent interval with positive Q and E"
                ),
            }
        )
        return metric_base, attrition

    dense_prediction = predict(model["dense_coefficient"], current)
    k3_prediction = predict(model["k3_coefficient"], current)
    if not (
        np.isfinite(dense_prediction[:-1][u_support]).all()
        and np.isfinite(dense_prediction[1:][u_support]).all()
        and np.isfinite(k3_prediction[:-1][u_support]).all()
        and np.isfinite(k3_prediction[1:][u_support]).all()
    ):
        metric_base.update(
            {
                "status": "abstain_nonfinite_prediction",
                "failure_reason": "a mapped model prediction is non-finite",
            }
        )
        return metric_base, attrition

    dense_residual = dense_prediction - voltage
    k3_residual = k3_prediction - voltage
    sparse_dense = k3_prediction - dense_prediction
    interval_dt = dt[u_support]
    current_left = current[:-1][u_support]
    current_right = current[1:][u_support]

    dense_abs_num = trapezoid(
        interval_dt,
        current_left * np.abs(dense_residual[:-1][u_support]),
        current_right * np.abs(dense_residual[1:][u_support]),
    )
    k3_abs_num = trapezoid(
        interval_dt,
        current_left * np.abs(k3_residual[:-1][u_support]),
        current_right * np.abs(k3_residual[1:][u_support]),
    )
    displacement_num = trapezoid(
        interval_dt,
        current_left * np.abs(sparse_dense[:-1][u_support]),
        current_right * np.abs(sparse_dense[1:][u_support]),
    )
    dense_bias_num = trapezoid(
        interval_dt,
        current_left * dense_residual[:-1][u_support],
        current_right * dense_residual[1:][u_support],
    )
    k3_bias_num = trapezoid(
        interval_dt,
        current_left * k3_residual[:-1][u_support],
        current_right * k3_residual[1:][u_support],
    )
    sparse_dense_signed_num = trapezoid(
        interval_dt,
        current_left * sparse_dense[:-1][u_support],
        current_right * sparse_dense[1:][u_support],
    )
    dense_ev = dense_abs_num / q_support
    k3_ev = k3_abs_num / q_support
    dense_be = dense_bias_num / e_support
    k3_be = k3_bias_num / e_support
    metric_base.update(
        {
            "status": "technically_completed",
            "failure_reason": "",
            "dense_abs_error_numerator_VC": dense_abs_num,
            "K3_abs_error_numerator_VC": k3_abs_num,
            "K3_dense_abs_displacement_numerator_VC": displacement_num,
            "dense_signed_bias_numerator_J": dense_bias_num,
            "K3_signed_bias_numerator_J": k3_bias_num,
            "K3_dense_signed_difference_numerator_J": sparse_dense_signed_num,
            "eV_dense_V": dense_ev,
            "eV_K3_V": k3_ev,
            "delta_eV_K3_minus_dense_V": k3_ev - dense_ev,
            "dV_K3_dense_V": displacement_num / q_support,
            "bE_dense_fraction": dense_be,
            "bE_K3_fraction": k3_be,
            "delta_bE_K3_minus_dense_fraction": (
                sparse_dense_signed_num / e_support
            ),
        }
    )
    if not math.isclose(
        metric_base["delta_bE_K3_minus_dense_fraction"],
        k3_be - dense_be,
        rel_tol=1e-10,
        abs_tol=1e-12,
    ):
        raise ContractError(
            f"{dynamic_id} Cell {cell}: signed energy identity failed"
        )
    if metric_base["dV_K3_dense_V"] < -1e-15:
        raise ContractError(
            f"{dynamic_id} Cell {cell}: non-negative displacement is negative"
        )
    return metric_base, attrition


RATIO_FIELDS = (
    "eV_dense_V",
    "eV_K3_V",
    "delta_eV_K3_minus_dense_V",
    "dV_K3_dense_V",
    "bE_dense_fraction",
    "bE_K3_fraction",
    "delta_bE_K3_minus_dense_fraction",
)


def pooled_metrics(
    rows: list[dict[str, Any]], required_blocks: tuple[str, ...]
) -> dict[str, Any]:
    by_block = {row["dynamic_block"]: row for row in rows}
    if set(required_blocks) - set(by_block):
        return {
            "status": "abstain_missing_required_block",
            "required_blocks": list(required_blocks),
        }
    selected = [by_block[block] for block in required_blocks]
    invalid = [
        {
            "block": row["dynamic_block"],
            "status": row["status"],
            "reason": row.get("failure_reason", ""),
        }
        for row in selected
        if row["status"] != "technically_completed"
    ]
    if invalid:
        return {
            "status": "abstain_required_block_undefined",
            "required_blocks": list(required_blocks),
            "invalid_blocks": invalid,
        }
    sums = {
        field: float(sum(row[field] for row in selected))
        for field in (
            "Q_support_C",
            "E_measured_support_J",
            "dense_abs_error_numerator_VC",
            "K3_abs_error_numerator_VC",
            "K3_dense_abs_displacement_numerator_VC",
            "dense_signed_bias_numerator_J",
            "K3_signed_bias_numerator_J",
            "K3_dense_signed_difference_numerator_J",
        )
    }
    q = sums["Q_support_C"]
    energy = sums["E_measured_support_J"]
    if q <= 0 or energy <= 0:
        return {
            "status": "abstain_nonpositive_pooled_denominator",
            "required_blocks": list(required_blocks),
        }
    dense_ev = sums["dense_abs_error_numerator_VC"] / q
    k3_ev = sums["K3_abs_error_numerator_VC"] / q
    dense_be = sums["dense_signed_bias_numerator_J"] / energy
    k3_be = sums["K3_signed_bias_numerator_J"] / energy
    return {
        "status": "technically_completed",
        "blocks": list(required_blocks),
        "aggregation": "sum numerators and denominators, then form ratio",
        **sums,
        "eV_dense_V": dense_ev,
        "eV_K3_V": k3_ev,
        "delta_eV_K3_minus_dense_V": k3_ev - dense_ev,
        "dV_K3_dense_V": (
            sums["K3_dense_abs_displacement_numerator_VC"] / q
        ),
        "bE_dense_fraction": dense_be,
        "bE_K3_fraction": k3_be,
        "delta_bE_K3_minus_dense_fraction": (
            sums["K3_dense_signed_difference_numerator_J"] / energy
        ),
    }


def equal_block_metrics(
    rows: list[dict[str, Any]], required_blocks: tuple[str, ...]
) -> dict[str, Any]:
    by_block = {row["dynamic_block"]: row for row in rows}
    if set(required_blocks) - set(by_block):
        return {
            "status": "abstain_missing_required_block",
            "required_blocks": list(required_blocks),
        }
    selected = [by_block[block] for block in required_blocks]
    invalid = [
        {
            "block": row["dynamic_block"],
            "status": row["status"],
            "reason": row.get("failure_reason", ""),
        }
        for row in selected
        if row["status"] != "technically_completed"
    ]
    if invalid:
        return {
            "status": "abstain_required_block_undefined",
            "required_blocks": list(required_blocks),
            "invalid_blocks": invalid,
        }
    return {
        "status": "technically_completed",
        "blocks": list(required_blocks),
        "aggregation": "median of equally weighted block-level ratios",
        **{
            field: float(np.median([row[field] for row in selected]))
            for field in RATIO_FIELDS
        },
    }


def cross_cell_summary(per_cell: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(per_cell) != {str(cell) for cell in CELLS}:
        return {
            "status": "abstain_not_all_four_cells_present",
            "per_cell": per_cell,
        }
    invalid = {
        cell: value
        for cell, value in per_cell.items()
        if value["status"] != "technically_completed"
    }
    if invalid:
        return {
            "status": "abstain_at_least_one_cell_invalid",
            "invalid_cells": invalid,
            "per_cell": per_cell,
            "four_cell_descriptive_summary": None,
        }
    summary: dict[str, Any] = {}
    for field in RATIO_FIELDS:
        values = [per_cell[str(cell)][field] for cell in CELLS]
        summary[field] = {
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return {
        "status": "technically_completed",
        "per_cell": per_cell,
        "four_cell_descriptive_summary": summary,
        "inference": (
            "descriptive median and full range only; no population interval "
            "or row-level P value because the channels share a rig and profile"
        ),
    }


ATTRITION_RATIO_FIELDS = (
    "qc_valid_time_fraction",
    "support_time_fraction_of_U_QC",
    "support_charge_fraction_of_U_QC",
    "support_measured_energy_fraction_of_U_QC",
)


def pooled_attrition(
    rows: list[dict[str, Any]], required_blocks: tuple[str, ...]
) -> dict[str, Any]:
    by_block = {row["dynamic_block"]: row for row in rows}
    if set(required_blocks) - set(by_block):
        return {
            "status": "abstain_missing_required_block",
            "required_blocks": list(required_blocks),
        }
    selected = [by_block[block] for block in required_blocks]
    sums = {
        field: float(sum(row[field] for row in selected))
        for field in (
            "U_time_duration_s",
            "U_QC_duration_s",
            "U_support_duration_s",
            "U_QC_charge_C",
            "U_support_charge_C",
            "U_QC_measured_energy_J",
            "U_support_measured_energy_J",
        )
    }
    if (
        sums["U_time_duration_s"] <= 0
        or sums["U_QC_duration_s"] <= 0
        or sums["U_QC_charge_C"] <= 0
        or sums["U_QC_measured_energy_J"] <= 0
    ):
        return {
            "status": "abstain_nonpositive_attrition_denominator",
            "required_blocks": list(required_blocks),
        }
    return {
        "status": "technically_completed",
        "blocks": list(required_blocks),
        "aggregation": "sum nested-set numerators and denominators, then form ratio",
        **sums,
        "qc_valid_time_fraction": (
            sums["U_QC_duration_s"] / sums["U_time_duration_s"]
        ),
        "support_time_fraction_of_U_QC": (
            sums["U_support_duration_s"] / sums["U_QC_duration_s"]
        ),
        "support_charge_fraction_of_U_QC": (
            sums["U_support_charge_C"] / sums["U_QC_charge_C"]
        ),
        "support_measured_energy_fraction_of_U_QC": (
            sums["U_support_measured_energy_J"]
            / sums["U_QC_measured_energy_J"]
        ),
        "qc_invalid_charge_energy_status": (
            "undefined because required measurement is invalid; only U_QC "
            "charge and measured energy enter support denominators"
        ),
    }


def cross_cell_attrition_summary(
    per_cell: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    invalid = {
        cell: value
        for cell, value in per_cell.items()
        if value["status"] != "technically_completed"
    }
    if set(per_cell) != {str(cell) for cell in CELLS} or invalid:
        return {
            "status": "abstain_not_all_four_cells_valid",
            "invalid_cells": invalid,
            "per_cell": per_cell,
            "four_cell_descriptive_summary": None,
        }
    summary: dict[str, Any] = {}
    for field in ATTRITION_RATIO_FIELDS:
        values = [per_cell[str(cell)][field] for cell in CELLS]
        summary[field] = {
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return {
        "status": "technically_completed",
        "per_cell": per_cell,
        "four_cell_descriptive_summary": summary,
        "inference": (
            "descriptive median and full range only; the four channels share "
            "a rig and recorded profile"
        ),
    }


def assemble_summary(
    metrics_rows: list[dict[str, Any]],
    attrition_rows: list[dict[str, Any]],
    segmentation: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    by_cell = {
        cell: [row for row in metrics_rows if row["cell"] == cell]
        for cell in CELLS
    }
    attrition_by_cell = {
        cell: [row for row in attrition_rows if row["cell"] == cell]
        for cell in CELLS
    }

    def aggregate(
        blocks: tuple[str, ...], method: str
    ) -> dict[str, dict[str, Any]]:
        function = pooled_metrics if method == "charge_pooled" else equal_block_metrics
        return {
            str(cell): function(by_cell[cell], blocks)
            for cell in CELLS
        }

    direct_pooled = aggregate(DIRECT_BLOCKS, "charge_pooled")
    direct_equal = aggregate(DIRECT_BLOCKS, "equal_block")
    delayed_pooled = aggregate(DELAYED_BLOCKS, "charge_pooled")
    delayed_equal = aggregate(DELAYED_BLOCKS, "equal_block")
    all_blocks = tuple(f"D{index}" for index in range(10))
    all_pooled = aggregate(all_blocks, "charge_pooled")
    all_equal = aggregate(all_blocks, "equal_block")
    direct_attrition = {
        str(cell): pooled_attrition(attrition_by_cell[cell], DIRECT_BLOCKS)
        for cell in CELLS
    }
    delayed_attrition = {
        str(cell): pooled_attrition(attrition_by_cell[cell], DELAYED_BLOCKS)
        for cell in CELLS
    }
    all_attrition = {
        str(cell): pooled_attrition(attrition_by_cell[cell], all_blocks)
        for cell in CELLS
    }
    technical_counts = pd.Series(
        [row["status"] for row in metrics_rows]
    ).value_counts()
    return {
        "schema_version": "fzj-bounded-application-summary-v1",
        "contract_payload_sha256": contract["contract_payload_sha256"],
        "analysis_status": (
            "technically_completed"
            if all(
                row["status"] == "technically_completed"
                for row in metrics_rows
            )
            else "completed_with_abstention"
        ),
        "scientific_scope": contract["scientific_scope"],
        "interpretation": (
            "Continuous recorded-support errors and calculated DC-energy biases "
            "are reported without a preservation/pass threshold. The four "
            "channels are not treated as independent population units."
        ),
        "metric_status_counts": {
            str(key): int(value) for key, value in technical_counts.items()
        },
        "segmentation": segmentation,
        "primary_direct_handoff_charge_pooled": cross_cell_summary(direct_pooled),
        "primary_direct_handoff_support_attrition": (
            cross_cell_attrition_summary(direct_attrition)
        ),
        "duration_dominance_equal_direct_block_sensitivity": cross_cell_summary(
            direct_equal
        ),
        "gap_sensitivity": {
            "direct_six_charge_pooled": cross_cell_summary(direct_pooled),
            "direct_six_equal_block": cross_cell_summary(direct_equal),
            "delayed_four_charge_pooled": cross_cell_summary(delayed_pooled),
            "delayed_four_equal_block": cross_cell_summary(delayed_equal),
            "all_ten_charge_pooled": cross_cell_summary(all_pooled),
            "all_ten_equal_block": cross_cell_summary(all_equal),
            "delayed_four_support_attrition": cross_cell_attrition_summary(
                delayed_attrition
            ),
            "all_ten_support_attrition": cross_cell_attrition_summary(
                all_attrition
            ),
        },
        "claim_ceiling": contract["claim_ceiling"],
        "sample_size_statement": (
            "Four PEMWE measurement channels (Cells 2-5) on one shared "
            "laboratory rig/profile; timestamp rows and blocks are not "
            "independent population replicates."
        ),
    }


def internal_verification(
    session_map: pd.DataFrame,
    plateau_audit: pd.DataFrame,
    metrics: pd.DataFrame,
    attrition: pd.DataFrame,
    summary: dict[str, Any],
) -> list[str]:
    checks: list[str] = []
    if session_map["dynamic_block"].tolist() != [f"D{i}" for i in range(10)]:
        raise ContractError("Session map dynamic block order is invalid")
    checks.append("session_map_has_exact_D0_to_D9_order")
    if session_map["mapped_static_session"].tolist() != [
        STATIC_TO_DYNAMIC[f"D{i}"] for i in range(10)
    ]:
        raise ContractError("Static-to-dynamic mapping differs from contract")
    checks.append("latest_preceding_static_map_exact")
    observed_direct = tuple(
        session_map.loc[
            session_map["primary_direct_handoff"], "dynamic_block"
        ].tolist()
    )
    if observed_direct != DIRECT_BLOCKS:
        raise ContractError(f"Direct block set differs: {observed_direct}")
    checks.append("six_direct_handoff_blocks_exact")
    if session_map["future_static_used"].any() or session_map[
        "session_pooling_used"
    ].any():
        raise ContractError("Session leakage flag is present")
    checks.append("no_future_static_or_session_pooling")
    if len(plateau_audit) != 9 * 4 * 17:
        raise ContractError("Static plateau audit does not contain 612 rows")
    checks.append("all_612_static_plateaux_audited")
    if len(metrics) != 4 * 10 or len(attrition) != 4 * 10:
        raise ContractError("Cell-by-block output does not contain 40 rows")
    checks.append("all_40_cell_block_results_present")
    if attrition["bridging_rejected_rows"].any():
        raise ContractError("A row-bridging flag is true")
    checks.append("raw_adjacency_no_bridging")
    if not (
        (attrition["n_U_support"] <= attrition["n_U_QC"]).all()
        and (attrition["n_U_QC"] <= attrition["n_U_time"]).all()
        and (attrition["n_U_time"] <= attrition["raw_intervals"]).all()
    ):
        raise ContractError("Nested interval counts are inconsistent")
    checks.append("nested_U_time_U_QC_U_support_counts")
    complete = metrics["status"] == "technically_completed"
    if (metrics.loc[complete, "dV_K3_dense_V"] < -1e-15).any():
        raise ContractError("A non-negative displacement is negative")
    checks.append("nonnegative_sparse_dense_displacement")
    delta_ev = (
        metrics.loc[complete, "eV_K3_V"]
        - metrics.loc[complete, "eV_dense_V"]
    )
    if not np.allclose(
        delta_ev,
        metrics.loc[complete, "delta_eV_K3_minus_dense_V"],
        rtol=1e-11,
        atol=1e-13,
    ):
        raise ContractError("Signed voltage-error difference identity failed")
    checks.append("signed_delta_eV_identity")
    delta_be = (
        metrics.loc[complete, "bE_K3_fraction"]
        - metrics.loc[complete, "bE_dense_fraction"]
    )
    if not np.allclose(
        delta_be,
        metrics.loc[complete, "delta_bE_K3_minus_dense_fraction"],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ContractError("Signed energy-bias difference identity failed")
    checks.append("signed_delta_bE_identity")
    if summary["primary_direct_handoff_charge_pooled"]["status"] not in {
        "technically_completed",
        "abstain_at_least_one_cell_invalid",
    }:
        raise ContractError("Primary summary has an unexpected state")
    checks.append("primary_summary_has_machine_readable_terminal_state")
    return checks


def run_analysis() -> dict[str, Any]:
    contract = require_contract()
    (
        _static_sorted,
        static_blocks,
        _dynamic_sorted,
        dynamic_blocks,
        segmentation,
    ) = load_inputs()
    models, plateau_audit = extract_static_models(static_blocks)
    session_map = make_session_map(static_blocks, dynamic_blocks)

    metric_rows: list[dict[str, Any]] = []
    attrition_rows: list[dict[str, Any]] = []
    for dynamic_index, dynamic in enumerate(dynamic_blocks):
        dynamic_id = f"D{dynamic_index}"
        static_id = STATIC_TO_DYNAMIC[dynamic_id]
        for cell in CELLS:
            metrics, attrition = block_calculation(
                dynamic,
                dynamic_id,
                static_id,
                cell,
                models[(static_id, cell)],
                segmentation,
            )
            metric_rows.append(metrics)
            attrition_rows.append(attrition)

    metrics_frame = pd.DataFrame(metric_rows)
    attrition_frame = pd.DataFrame(attrition_rows)
    summary = assemble_summary(
        metric_rows, attrition_rows, segmentation, contract
    )
    checks = internal_verification(
        session_map, plateau_audit, metrics_frame, attrition_frame, summary
    )
    summary["internal_verification"] = {
        "status": "pass",
        "checks": checks,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session_map.to_csv(SESSION_MAP_PATH, index=False, float_format="%.12g")
    plateau_audit.to_csv(PLATEAU_AUDIT_PATH, index=False, float_format="%.12g")
    metrics_frame.to_csv(METRICS_PATH, index=False, float_format="%.12g")
    attrition_frame.to_csv(ATTRITION_PATH, index=False, float_format="%.12g")
    write_json(SUMMARY_PATH, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--lock",
        action="store_true",
        help="write or verify the frozen contract without calculating metrics",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="require the frozen contract and generate all bounded results",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.lock:
        lock_hash = lock_contract()
        print(f"locked: {relpath(CONTRACT_PATH)}")
        print(f"contract_payload_sha256={lock_hash}")
        return 0
    summary = run_analysis()
    print(f"analysis_status={summary['analysis_status']}")
    print(f"metric_status_counts={summary['metric_status_counts']}")
    primary = summary["primary_direct_handoff_charge_pooled"]
    print(f"primary_status={primary['status']}")
    if primary["status"] == "technically_completed":
        for cell in CELLS:
            row = primary["per_cell"][str(cell)]
            print(
                f"Cell {cell}: eV_dense={row['eV_dense_V']:.9f} V, "
                f"eV_K3={row['eV_K3_V']:.9f} V, "
                f"delta_eV={row['delta_eV_K3_minus_dense_V']:.9f} V, "
                f"dV={row['dV_K3_dense_V']:.9f} V"
            )
    print(f"saved: {relpath(SUMMARY_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
