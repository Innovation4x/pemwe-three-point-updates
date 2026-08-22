"""Independent adversarial verifier for the FZ-Jülich bounded application.

The verifier re-reads the authoritative CSV files, reconstructs sessions and
static plateau models, and recalculates every Cell x dynamic-block interval
metric.  It intentionally does not import the analysis module.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "external_realworld_wind"
OUT = ROOT / "results" / "publication" / "endpoint" / "fzj_bounded_application"
STATIC = DATA / "PEM_recorded_data.csv"
DYNAMIC = DATA / "PEM_dyn_wind_data.csv"
AUTHOR_CODE = DATA / "DynEx.py"
CONTRACT = OUT / "contract.json"
SESSION_MAP = OUT / "session_map.csv"
PLATEAUX = OUT / "static_plateau_audit.csv"
METRICS = OUT / "cell_session_metrics.csv"
ATTRITION = OUT / "support_attrition.csv"
SUMMARY = OUT / "summary.json"
REPORT = OUT / "verification.json"

EXPECTED_HASHES = {
    STATIC: "45643d274947331a8ff3e7ec61fdc468fdff44acbe34305de24866b266727621",
    DYNAMIC: "17e857a130c1674092e19966c81abafd6feea39deeff40d66a9da1cbf0ebd4bc",
    AUTHOR_CODE: "d50aae5cd563ef756171c626d573ac710c84c6119386321a29331190b9af0364",
}
TS = "Unix Timestamp / s"
CELLS = (2, 3, 4, 5)
AREA = 17.64
COMMANDS = np.asarray(
    [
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
    ],
    dtype=float,
)
MAP = {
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
GAPS = {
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
DIRECT = {"D0", "D2", "D4", "D5", "D6", "D7"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def one_column(columns: list[str], prefix: str) -> str:
    found = [column for column in columns if column.startswith(prefix)]
    if len(found) != 1:
        raise AssertionError(f"column resolution failed: {prefix!r} -> {found}")
    return found[0]


def columns(frame: pd.DataFrame, cell: int) -> dict[str, str]:
    names = list(frame.columns)
    return {
        "target_current": one_column(
            names, f"Target Current Cell {cell} / A"
        ),
        "target_voltage": one_column(
            names, f"Target Voltage Cell {cell} / V"
        ),
        "current": one_column(names, f"Actual Current Cell {cell} / A"),
        "voltage": one_column(names, f"Actual Voltage Cell {cell} / V"),
        "temperature": one_column(
            names, f"Actual Temperature Cell {cell} / "
        ),
    }


def measured_columns(frame: pd.DataFrame, cell: int) -> dict[str, str]:
    names = list(frame.columns)
    return {
        "current": one_column(names, f"Actual Current Cell {cell} / A"),
        "voltage": one_column(names, f"Actual Voltage Cell {cell} / V"),
        "temperature": one_column(
            names, f"Actual Temperature Cell {cell} / "
        ),
    }


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    frame = frame.copy()
    frame["_raw_row"] = np.arange(len(frame), dtype=np.int64)
    frame[TS] = pd.to_numeric(frame[TS], errors="coerce")
    assert np.isfinite(frame[TS].to_numpy(float)).all()
    frame = frame.sort_values([TS, "_raw_row"], kind="mergesort").reset_index(
        drop=True
    )
    timestamp = frame[TS].to_numpy(float)
    dt = np.diff(timestamp)
    assert math.isclose(float(np.median(dt[dt > 0])), 5.0, abs_tol=1e-12)
    cuts = np.flatnonzero(dt > 50.0) + 1
    bounds = np.r_[0, cuts, len(frame)]
    return frame, [
        frame.iloc[bounds[index] : bounds[index + 1]].copy()
        for index in range(len(bounds) - 1)
    ]


def fit(current: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    design = np.column_stack(
        [np.ones(len(current)), np.log10(current), current]
    )
    assert np.linalg.matrix_rank(design) == 3
    return np.linalg.lstsq(design, voltage, rcond=None)[0]


def predict(coefficient: np.ndarray, current: np.ndarray) -> np.ndarray:
    result = np.full(current.shape, np.nan)
    valid = np.isfinite(current) & (current > 0)
    result[valid] = (
        coefficient[0]
        + coefficient[1] * np.log10(current[valid])
        + coefficient[2] * current[valid]
    )
    return result


def static_models(
    blocks: list[pd.DataFrame],
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[str]]:
    models: dict[tuple[str, int], dict[str, Any]] = {}
    checks: list[str] = []
    for session_index, block in enumerate(blocks):
        session = f"S{session_index}"
        for cell in CELLS:
            col = columns(block, cell)
            target_current = pd.to_numeric(
                block[col["target_current"]], errors="coerce"
            ).to_numpy(float)
            assert np.allclose(target_current, 74.088, rtol=0, atol=1e-12)
            target = pd.to_numeric(
                block[col["target_voltage"]], errors="coerce"
            ).to_numpy(float)
            starts = np.r_[0, np.flatnonzero(np.diff(target) != 0) + 1]
            ends = np.r_[starts[1:], len(block)]
            command = target[starts]
            first = int(np.flatnonzero(np.isclose(command, 1.30))[0])
            first_down = int(np.flatnonzero(np.diff(command[first:]) < 0)[0])
            observed = command[first : first + first_down + 1]
            assert np.allclose(observed, COMMANDS, rtol=0, atol=1e-12)
            candidates: list[dict[str, float]] = []
            for command_index, target_v in enumerate(COMMANDS):
                run_index = first + command_index
                run = block.iloc[starts[run_index] : ends[run_index]]
                tail = run.tail(10)
                timestamp = pd.to_numeric(tail[TS], errors="coerce").to_numpy(
                    float
                )
                current = pd.to_numeric(
                    tail[col["current"]], errors="coerce"
                ).to_numpy(float)
                voltage = pd.to_numeric(
                    tail[col["voltage"]], errors="coerce"
                ).to_numpy(float)
                temperature = pd.to_numeric(
                    tail[col["temperature"]], errors="coerce"
                ).to_numpy(float)
                assert len(run) >= 10 and len(tail) == 10
                assert (
                    np.isfinite(timestamp).all()
                    and np.isfinite(current).all()
                    and np.isfinite(voltage).all()
                    and np.isfinite(temperature).all()
                )
                assert len(np.unique(timestamp)) == 10
                mean_i = float(np.mean(current))
                mean_v = float(np.mean(voltage))
                mean_t = float(np.mean(temperature))
                if 1.45 <= target_v <= 2.00:
                    assert (
                        mean_i > 0
                        and 0.5 <= mean_v <= 3.5
                        and 75.0 <= mean_t <= 85.0
                    )
                    if mean_i / AREA >= 0.10:
                        candidates.append(
                            {
                                "current": mean_i,
                                "voltage": mean_v,
                                "command_index": command_index,
                                "raw_index": int(tail["_raw_row"].iloc[0]),
                                "target_v": float(target_v),
                            }
                        )
            candidates.sort(
                key=lambda row: (
                    row["current"],
                    row["command_index"],
                    row["raw_index"],
                )
            )
            current = np.asarray([row["current"] for row in candidates])
            voltage = np.asarray([row["voltage"] for row in candidates])
            assert len(current) >= 4 and np.all(np.diff(current) > 0)
            anchors = [candidates[0], candidates[1], candidates[-1]]
            anchor_i = np.asarray([row["current"] for row in anchors])
            anchor_v = np.asarray([row["voltage"] for row in anchors])
            models[(session, cell)] = {
                "dense": fit(current, voltage),
                "k3": fit(anchor_i, anchor_v),
                "hull": (float(current[0]), float(current[-1])),
                "anchors": anchor_i,
            }
    checks.append("independent_static_sequence_tail_QC_and_model_reconstruction")
    return models, checks


def trap(dt: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(0.5 * dt * (left + right)))


def close(observed: Any, expected: float, name: str) -> None:
    observed_value = float(observed)
    if not math.isclose(
        observed_value, float(expected), rel_tol=2e-9, abs_tol=5e-10
    ):
        raise AssertionError(f"{name}: {observed_value} != {expected}")


def verify_cell_block(
    block: pd.DataFrame,
    output: pd.Series,
    attrition: pd.Series,
    model: dict[str, Any],
) -> None:
    cell = int(output["cell"])
    col = measured_columns(block, cell)
    timestamp = pd.to_numeric(block[TS], errors="coerce").to_numpy(float)
    current = pd.to_numeric(block[col["current"]], errors="coerce").to_numpy(
        float
    )
    voltage = pd.to_numeric(block[col["voltage"]], errors="coerce").to_numpy(
        float
    )
    temperature = pd.to_numeric(
        block[col["temperature"]], errors="coerce"
    ).to_numpy(float)
    dt = np.diff(timestamp)
    u_time = np.isfinite(dt) & (dt > 0) & (dt <= 50)
    endpoint_qc = (
        np.isfinite(current)
        & np.isfinite(voltage)
        & np.isfinite(temperature)
        & (current > 0)
        & (voltage >= 0.5)
        & (voltage <= 3.5)
        & (temperature >= 75)
        & (temperature <= 85)
    )
    u_qc = u_time & endpoint_qc[:-1] & endpoint_qc[1:]
    lo, hi = model["hull"]
    in_hull = np.isfinite(current) & (current >= lo) & (current <= hi)
    u_support = u_qc & in_hull[:-1] & in_hull[1:]
    assert int(attrition["n_U_time"]) == int(np.sum(u_time))
    assert int(attrition["n_U_QC"]) == int(np.sum(u_qc))
    assert int(attrition["n_U_support"]) == int(np.sum(u_support))
    close(attrition["U_time_duration_s"], np.sum(dt[u_time]), "U_time")
    close(attrition["U_QC_duration_s"], np.sum(dt[u_qc]), "U_QC")
    close(
        attrition["U_support_duration_s"],
        np.sum(dt[u_support]),
        "U_support",
    )
    q_qc = trap(dt[u_qc], current[:-1][u_qc], current[1:][u_qc])
    e_qc = trap(
        dt[u_qc],
        current[:-1][u_qc] * voltage[:-1][u_qc],
        current[1:][u_qc] * voltage[1:][u_qc],
    )
    q = trap(
        dt[u_support],
        current[:-1][u_support],
        current[1:][u_support],
    )
    energy = trap(
        dt[u_support],
        current[:-1][u_support] * voltage[:-1][u_support],
        current[1:][u_support] * voltage[1:][u_support],
    )
    close(attrition["U_QC_charge_C"], q_qc, "U_QC charge")
    close(attrition["U_QC_measured_energy_J"], e_qc, "U_QC energy")
    close(attrition["U_support_charge_C"], q, "support charge")
    close(attrition["U_support_measured_energy_J"], energy, "support energy")
    close(output["Q_support_C"], q, "metric Q")
    close(output["E_measured_support_J"], energy, "metric E")

    for key, index in (
        ("dense_coef_intercept_V", 0),
        ("dense_coef_log10I_V", 1),
        ("dense_coef_I_V_per_A", 2),
    ):
        close(output[key], model["dense"][index], key)
    for key, index in (
        ("K3_coef_intercept_V", 0),
        ("K3_coef_log10I_V", 1),
        ("K3_coef_I_V_per_A", 2),
    ):
        close(output[key], model["k3"][index], key)
    observed_anchors = np.asarray(
        [float(value) for value in str(output["anchor_currents_A"]).split(";")]
    )
    assert np.allclose(observed_anchors, model["anchors"], rtol=2e-9, atol=5e-10)

    dense = predict(model["dense"], current)
    k3 = predict(model["k3"], current)
    dense_residual = dense - voltage
    k3_residual = k3 - voltage
    difference = k3 - dense
    dts = dt[u_support]
    il = current[:-1][u_support]
    ir = current[1:][u_support]
    dense_abs = trap(
        dts,
        il * np.abs(dense_residual[:-1][u_support]),
        ir * np.abs(dense_residual[1:][u_support]),
    )
    k3_abs = trap(
        dts,
        il * np.abs(k3_residual[:-1][u_support]),
        ir * np.abs(k3_residual[1:][u_support]),
    )
    displacement = trap(
        dts,
        il * np.abs(difference[:-1][u_support]),
        ir * np.abs(difference[1:][u_support]),
    )
    dense_bias = trap(
        dts,
        il * dense_residual[:-1][u_support],
        ir * dense_residual[1:][u_support],
    )
    k3_bias = trap(
        dts,
        il * k3_residual[:-1][u_support],
        ir * k3_residual[1:][u_support],
    )
    difference_bias = trap(
        dts,
        il * difference[:-1][u_support],
        ir * difference[1:][u_support],
    )
    values = {
        "dense_abs_error_numerator_VC": dense_abs,
        "K3_abs_error_numerator_VC": k3_abs,
        "K3_dense_abs_displacement_numerator_VC": displacement,
        "dense_signed_bias_numerator_J": dense_bias,
        "K3_signed_bias_numerator_J": k3_bias,
        "K3_dense_signed_difference_numerator_J": difference_bias,
        "eV_dense_V": dense_abs / q,
        "eV_K3_V": k3_abs / q,
        "delta_eV_K3_minus_dense_V": (k3_abs - dense_abs) / q,
        "dV_K3_dense_V": displacement / q,
        "bE_dense_fraction": dense_bias / energy,
        "bE_K3_fraction": k3_bias / energy,
        "delta_bE_K3_minus_dense_fraction": difference_bias / energy,
    }
    for key, expected in values.items():
        close(output[key], expected, key)
    assert values["dV_K3_dense_V"] >= 0
    close(
        values["delta_eV_K3_minus_dense_V"],
        values["eV_K3_V"] - values["eV_dense_V"],
        "delta eV identity",
    )
    close(
        values["delta_bE_K3_minus_dense_fraction"],
        values["bE_K3_fraction"] - values["bE_dense_fraction"],
        "delta bE identity",
    )


def main() -> int:
    checks: list[str] = []
    for path, expected in EXPECTED_HASHES.items():
        assert sha256(path) == expected
    checks.append("three_authoritative_input_hashes_exact")

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    stored_contract_hash = contract.pop("contract_payload_sha256")
    assert canonical_hash(contract) == stored_contract_hash
    checks.append("contract_payload_hash_valid")

    static = pd.read_csv(STATIC)
    usecols = [TS]
    for cell in CELLS:
        col = columns(static, cell)
        usecols.extend([col["current"], col["voltage"], col["temperature"]])
    dynamic = pd.read_csv(DYNAMIC, usecols=usecols)
    _, static_blocks = split(static)
    dynamic_sorted, dynamic_blocks = split(dynamic)
    assert len(static_blocks) == 9
    assert [len(block) for block in static_blocks] == [1859] * 9
    assert len(dynamic_blocks) == 10
    assert sum(len(block) for block in dynamic_blocks) == 649822
    checks.append("independent_9_static_10_dynamic_segmentation")

    models, static_checks = static_models(static_blocks)
    checks.extend(static_checks)

    session_map = pd.read_csv(SESSION_MAP)
    assert session_map["dynamic_block"].tolist() == [f"D{i}" for i in range(10)]
    for index, row in session_map.iterrows():
        dynamic_id = f"D{index}"
        static_id = MAP[dynamic_id]
        assert row["mapped_static_session"] == static_id
        static_end = float(static_blocks[int(static_id[1:])][TS].iloc[-1])
        dynamic_start = float(dynamic_blocks[index][TS].iloc[0])
        close(row["handoff_gap_s"], dynamic_start - static_end, "handoff")
        close(row["handoff_gap_s"], GAPS[dynamic_id], "locked handoff")
        assert bool(row["primary_direct_handoff"]) == (dynamic_id in DIRECT)
        assert static_end < dynamic_start
    checks.append("independent_map_handoff_and_no_future_static")

    plateaux = pd.read_csv(PLATEAUX)
    assert len(plateaux) == 612
    assert plateaux.groupby(["static_session", "cell"]).size().eq(17).all()
    assert (
        plateaux.groupby(["static_session", "cell"])["model_eligible"]
        .sum()
        .ge(4)
        .all()
    )
    checks.append("plateau_audit_complete_and_model_support_nonempty")

    metrics = pd.read_csv(METRICS)
    attrition = pd.read_csv(ATTRITION)
    assert len(metrics) == 40 and len(attrition) == 40
    assert (metrics["status"] == "technically_completed").all()
    assert not attrition["bridging_rejected_rows"].astype(bool).any()
    metrics = metrics.set_index(["dynamic_block", "cell"], drop=False)
    attrition = attrition.set_index(["dynamic_block", "cell"], drop=False)
    for dynamic_index, block in enumerate(dynamic_blocks):
        dynamic_id = f"D{dynamic_index}"
        static_id = MAP[dynamic_id]
        for cell in CELLS:
            key = (dynamic_id, cell)
            verify_cell_block(
                block,
                metrics.loc[key],
                attrition.loc[key],
                models[(static_id, cell)],
            )
    checks.append("all_40_cell_block_metrics_recomputed_from_raw_rows")
    checks.append("raw_adjacency_nested_support_and_no_bridging_reverified")
    checks.append("signed_error_and_energy_identities_reverified")

    dt = np.diff(dynamic_sorted[TS].to_numpy(float))
    large_gap = dt[dt > 50]
    assert len(large_gap) == 9
    close(np.sum(large_gap), 238040.0, "global inter-block gaps")
    checks.append("nine_interblock_gaps_excluded_from_denominators")

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["analysis_status"] == "technically_completed"
    assert summary["metric_status_counts"] == {"technically_completed": 40}
    primary = summary["primary_direct_handoff_charge_pooled"]
    assert primary["status"] == "technically_completed"
    assert set(primary["per_cell"]) == {"2", "3", "4", "5"}
    assert primary["four_cell_descriptive_summary"] is not None
    primary_attrition = summary["primary_direct_handoff_support_attrition"]
    assert primary_attrition["status"] == "technically_completed"
    for cell in CELLS:
        selected_metrics = metrics.loc[
            [(dynamic_id, cell) for dynamic_id in sorted(DIRECT)]
        ]
        selected_attrition = attrition.loc[
            [(dynamic_id, cell) for dynamic_id in sorted(DIRECT)]
        ]
        q = float(selected_metrics["Q_support_C"].sum())
        energy = float(selected_metrics["E_measured_support_J"].sum())
        expected_primary = {
            "eV_dense_V": (
                selected_metrics["dense_abs_error_numerator_VC"].sum() / q
            ),
            "eV_K3_V": (
                selected_metrics["K3_abs_error_numerator_VC"].sum() / q
            ),
            "dV_K3_dense_V": (
                selected_metrics[
                    "K3_dense_abs_displacement_numerator_VC"
                ].sum()
                / q
            ),
            "bE_dense_fraction": (
                selected_metrics["dense_signed_bias_numerator_J"].sum()
                / energy
            ),
            "bE_K3_fraction": (
                selected_metrics["K3_signed_bias_numerator_J"].sum()
                / energy
            ),
            "delta_bE_K3_minus_dense_fraction": (
                selected_metrics[
                    "K3_dense_signed_difference_numerator_J"
                ].sum()
                / energy
            ),
        }
        expected_primary["delta_eV_K3_minus_dense_V"] = (
            expected_primary["eV_K3_V"] - expected_primary["eV_dense_V"]
        )
        for key, value in expected_primary.items():
            close(primary["per_cell"][str(cell)][key], value, f"primary {key}")
        time_time = float(selected_attrition["U_time_duration_s"].sum())
        time_qc = float(selected_attrition["U_QC_duration_s"].sum())
        time_support = float(
            selected_attrition["U_support_duration_s"].sum()
        )
        charge_qc = float(selected_attrition["U_QC_charge_C"].sum())
        charge_support = float(
            selected_attrition["U_support_charge_C"].sum()
        )
        measured_qc = float(
            selected_attrition["U_QC_measured_energy_J"].sum()
        )
        measured_support = float(
            selected_attrition["U_support_measured_energy_J"].sum()
        )
        expected_attrition = {
            "qc_valid_time_fraction": time_qc / time_time,
            "support_time_fraction_of_U_QC": time_support / time_qc,
            "support_charge_fraction_of_U_QC": charge_support / charge_qc,
            "support_measured_energy_fraction_of_U_QC": (
                measured_support / measured_qc
            ),
        }
        for key, value in expected_attrition.items():
            close(
                primary_attrition["per_cell"][str(cell)][key],
                value,
                f"primary attrition {key}",
            )
    assert (
        "no population interval" in primary["inference"]
        and "preservation/pass threshold" in summary["interpretation"]
    )
    checks.append("primary_pooled_ratios_and_attrition_recomputed")
    checks.append("four_channel_terminal_summary_without_population_inference")

    artifacts = [
        CONTRACT,
        SESSION_MAP,
        PLATEAUX,
        METRICS,
        ATTRITION,
        SUMMARY,
    ]
    report = {
        "schema_version": "fzj-bounded-application-verification-v1",
        "status": "pass",
        "independent_of_analysis_module_import": True,
        "checks": checks,
        "artifact_sha256": {
            path.relative_to(ROOT).as_posix(): sha256(path) for path in artifacts
        },
        "verified_cell_block_count": 40,
        "verified_primary_blocks": ["D0", "D2", "D4", "D5", "D6", "D7"],
        "verified_cells": list(CELLS),
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"verification_status={report['status']}")
    print(f"checks={len(checks)}")
    print(f"verified_cell_block_count={report['verified_cell_block_count']}")
    print(f"saved={REPORT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
