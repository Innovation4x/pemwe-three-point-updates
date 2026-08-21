"""Response-blind T23 fixed-support one-shot protocol.

The production interface has two explicit phases:

* ``--current-only`` decodes only the locked current coordinates, verifies
  response-cell structure without reading response text, freezes the complete
  parity-fold design, and writes either a final response-outcome lock or a
  deterministic pre-response terminal record.
* ``--response`` is unavailable until a separately created authorization
  receipt hash-binds the final response-outcome lock.  It then decodes the
  locked response coordinates once and publishes the continuous results
  irrespective of direction.

No path, sheet, coordinate, estimator, metric, retry, or output override is
accepted by the production CLI.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET
import zipfile

import numpy as np


HERE = Path(os.path.abspath(Path(__file__).parent))
NEW_VALIDATION = HERE.parent
PHASE1 = NEW_VALIDATION / "tertiary_t23_niwirox_strict_confirmation_20260714_v3"
PHASE1_STATE = PHASE1 / "official_phase1_state"
ARTIFACT = PHASE1_STATE / "artifacts" / "T23_HIT_SZU_NIWIR_OX_54987.xlsx"
STRUCTURE_SCAN = PHASE1 / "structure_scan.py"
OPAQUE_ACQUIRE = PHASE1 / "opaque_acquire.py"
STRUCTURE_DISCOVERY = PHASE1_STATE / "RESPONSE_FREE_STRUCTURE_DISCOVERY.json"

PRECODE_LOCK = HERE / "PRE_CODE_COORDINATE_MAP_LOCK.json"
CURRENT_GLOBAL_CLAIM = HERE / "OFFICIAL_T23_CURRENT_GLOBAL_CLAIM.json"
CURRENT_STATE = HERE / "official_current_state"
CURRENT_RECEIPT = CURRENT_STATE / "CURRENT_ONLY_TERMINAL_RECEIPT.json"
CURRENT_FAILURE = CURRENT_STATE / "CURRENT_STAGE_FAILURE.json"
DESIGN_AUDIT = CURRENT_STATE / "DECODED_DESIGN_AUDIT_MANIFEST.json"
STRUCTURAL_ABORT = CURRENT_STATE / "STRUCTURAL_ABORT_MANIFEST.json"
FINAL_LOCK = CURRENT_STATE / "FINAL_RESPONSE_OUTCOME_LOCK.json"

AUTHORIZATION = HERE / "RESPONSE_AUTHORIZATION.json"
RESPONSE_GLOBAL_CLAIM = HERE / "OFFICIAL_T23_RESPONSE_GLOBAL_CLAIM.json"
RESPONSE_STATE = HERE / "official_response_state"
RESPONSE_RESULT = RESPONSE_STATE / "T23_RESPONSE_TERMINAL_RESULT.json"
RESPONSE_SOURCE_DATA = RESPONSE_STATE / "T23_CANDIDATE_SOURCE_DATA.csv"

SOURCE_ID = "T23"
CURVE_ID = "T23_PTC_NIWIROX"
SHEET_ORDINAL = 64
CURRENT_COLUMN = "A"
RESPONSE_COLUMN = "B"
FIRST_DATA_ROW = 3
LAST_DATA_ROW = 28
ROWS = tuple(range(FIRST_DATA_ROW, LAST_DATA_ROW + 1))
CURRENT_COORDINATES = tuple(f"{CURRENT_COLUMN}{row}" for row in ROWS)
RESPONSE_COORDINATES = tuple(f"{RESPONSE_COLUMN}{row}" for row in ROWS)
WORKBOOK_SHA256 = "4ce43430293d3d9bf93dc45195cf6c06f4cff34e80f16dab94a875e6162ce893"
I_REF = 1.0
PINV_RCOND = 1.0e-12
PREDICTION_CLIP = (0.5, 3.5)
CURRENT_ATTEMPT_MAXIMUM = 1
RESPONSE_ATTEMPT_MAXIMUM = 1
DECIMAL_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")


class ProtocolError(RuntimeError):
    """Machine-classifiable contract or data-integrity error."""


class StructuralFailure(ProtocolError):
    """Decoded design cannot support the locked estimator/metric."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ProtocolError(f"immutable output already exists: {path.name}")
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise ProtocolError(f"stale temporary output exists: {temporary.name}")
    temporary.write_text(raw, encoding="utf-8")
    os.replace(temporary, path)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_cell_ref(reference: str) -> tuple[str, int]:
    match = re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", reference)
    if match is None:
        raise ProtocolError("non-canonical worksheet coordinate")
    return match.group(1), int(match.group(2))


def load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"cannot read contract JSON: {path.name}") from exc
    if not isinstance(payload, dict):
        raise ProtocolError(f"contract JSON is not an object: {path.name}")
    return payload


def load_bound_structure_scan(lock: Mapping[str, Any]) -> Any:
    expected_scan = str(lock["structure_scan_sha256"])
    expected_acquire = str(lock["opaque_acquire_sha256"])
    if sha256_file(STRUCTURE_SCAN) != expected_scan:
        raise ProtocolError("bound structure scanner hash differs")
    if sha256_file(OPAQUE_ACQUIRE) != expected_acquire:
        raise ProtocolError("bound opaque-acquisition module hash differs")

    import types

    previous = sys.modules.get("opaque_acquire")
    acquire = types.ModuleType("opaque_acquire")
    acquire.__file__ = str(OPAQUE_ACQUIRE)
    exec(compile(OPAQUE_ACQUIRE.read_bytes(), str(OPAQUE_ACQUIRE), "exec"), acquire.__dict__)
    sys.modules["opaque_acquire"] = acquire
    try:
        scanner = types.ModuleType("_t23_bound_structure_scan")
        scanner.__file__ = str(STRUCTURE_SCAN)
        exec(
            compile(STRUCTURE_SCAN.read_bytes(), str(STRUCTURE_SCAN), "exec"),
            scanner.__dict__,
        )
    finally:
        if previous is None:
            sys.modules.pop("opaque_acquire", None)
        else:
            sys.modules["opaque_acquire"] = previous
    return scanner


def validate_precode_lock() -> Mapping[str, Any]:
    lock = load_json(PRECODE_LOCK)
    required = {
        "schema": "t23-fixed-support-precode-lock-v1",
        "status": "FROZEN_BEFORE_T23_CURRENT_DECODE",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "workbook_sha256": WORKBOOK_SHA256,
        "sheet_ordinal": SHEET_ORDINAL,
        "current_coordinates": list(CURRENT_COORDINATES),
        "response_coordinates": list(RESPONSE_COORDINATES),
        "current_attempt_maximum": CURRENT_ATTEMPT_MAXIMUM,
        "response_attempt_maximum": RESPONSE_ATTEMPT_MAXIMUM,
        "retry_authorized": False,
        "basis": ["1", "log10(I/I_ref)", "I"],
        "I_ref_decoded_current_unit": I_REF,
        "pseudoinverse_rcond": PINV_RCOND,
        "prediction_clip_response_units": list(PREDICTION_CLIP),
        "candidate_size": 3,
        "parity_fold_rule": "sorted unique-current index even/odd role reversal",
        "ties": "average rank",
        "quartile_size": "ceil(n_candidate/4)",
        "p_value_generated": False,
    }
    for key, value in required.items():
        if lock.get(key) != value:
            raise ProtocolError(f"pre-code lock field differs: {key}")
    if lock.get("implementation_sha256") != sha256_file(Path(__file__).resolve()):
        raise ProtocolError("implementation hash differs from pre-code lock")
    if lock.get("structure_discovery_sha256") != sha256_file(STRUCTURE_DISCOVERY):
        raise ProtocolError("response-free structure-discovery hash differs")
    return lock


def verify_lineage(lock: Mapping[str, Any]) -> None:
    if sha256_file(ARTIFACT) != WORKBOOK_SHA256:
        raise ProtocolError("official workbook hash differs")
    discovery = load_json(STRUCTURE_DISCOVERY)
    source = discovery.get("source", {})
    if not isinstance(source, dict):
        raise ProtocolError("structure-discovery source object is missing")
    if (
        discovery.get("numeric_response_decoded") is not False
        or discovery.get("numeric_response_exposed") is not False
        or discovery.get("numeric_response_retained") is not False
        or source.get("artifact_sha256") != WORKBOOK_SHA256
    ):
        raise ProtocolError("response-unopened lineage differs")
    if lock.get("response_unopened_at_freeze") is not True:
        raise ProtocolError("pre-code lock does not attest response-unopened status")


def worksheet_part(archive: zipfile.ZipFile, scanner: Any) -> str:
    members = scanner.audit_archive(archive)
    scanner.rolling_xml_guard(archive, members)
    sheets, _shared = scanner.workbook_index(archive, members)
    ordered = list(sheets.values())
    if len(ordered) != 79 or not (1 <= SHEET_ORDINAL <= len(ordered)):
        raise ProtocolError("workbook sheet closure differs")
    return ordered[SHEET_ORDINAL - 1]


def decode_current_cells(
    archive: zipfile.ZipFile, part: str, scanner: Any
) -> tuple[dict[int, Decimal], set[int]]:
    """Read A3:A28 only; inspect B3:B28 structure without reading B text."""

    scanner.guard_xml_member(archive, part)
    currents: dict[int, Decimal] = {}
    response_structure: set[int] = set()
    seen: set[tuple[str, int]] = set()
    with archive.open(part) as handle:
        try:
            iterator = ET.iterparse(handle, events=("end",))
            for _event, cell in iterator:
                if local(cell.tag) != "c":
                    continue
                reference = cell.attrib.get("r")
                if reference is None:
                    raise ProtocolError("worksheet cell lacks coordinate")
                column, row = parse_cell_ref(reference)
                if column not in {CURRENT_COLUMN, RESPONSE_COLUMN} or row not in ROWS:
                    cell.clear()
                    continue
                coordinate = (column, row)
                if coordinate in seen:
                    raise ProtocolError("duplicate locked worksheet coordinate")
                seen.add(coordinate)
                if any(local(child.tag) == "f" for child in cell):
                    raise ProtocolError("formula in locked worksheet coordinate")
                if cell.attrib.get("t", "n") not in {"", "n"}:
                    raise ProtocolError("locked worksheet coordinate is not numeric-typed")
                values = [child for child in cell if local(child.tag) == "v"]
                if len(values) != 1:
                    raise ProtocolError("locked worksheet coordinate lacks one value element")
                if column == CURRENT_COLUMN:
                    token = values[0].text
                    if token in (None, "") or DECIMAL_TOKEN.fullmatch(token) is None:
                        raise ProtocolError("current token is not canonical decimal text")
                    try:
                        value = Decimal(token)
                    except InvalidOperation as exc:
                        raise ProtocolError("current token cannot be decoded") from exc
                    if not value.is_finite() or value <= 0:
                        raise ProtocolError("current must be finite and positive")
                    currents[row] = value
                else:
                    # Deliberately do not access values[0].text in current-only phase.
                    response_structure.add(row)
                cell.clear()
        except ET.ParseError as exc:
            raise ProtocolError("locked worksheet XML is malformed") from exc
    if set(currents) != set(ROWS) or response_structure != set(ROWS):
        raise ProtocolError("locked current/response coordinate closure differs")
    return currents, response_structure


def basis(current: np.ndarray) -> np.ndarray:
    current = np.asarray(current, dtype=float)
    if current.ndim != 1 or not np.all(np.isfinite(current)) or np.any(current <= 0):
        raise StructuralFailure("basis current is not finite and positive")
    return np.column_stack(
        [np.ones(current.size), np.log10(current / I_REF), current]
    )


def g_pred(anchor: np.ndarray, audit: np.ndarray) -> tuple[float, int]:
    x_anchor = basis(anchor)
    rank = int(np.linalg.matrix_rank(x_anchor))
    if rank != 3:
        raise StructuralFailure("candidate anchor design is not rank three")
    pinv = np.linalg.pinv(x_anchor, rcond=PINV_RCOND)
    leverages = np.sum((basis(audit) @ pinv) ** 2, axis=1)
    score = float(np.sqrt(np.mean(leverages)))
    if not math.isfinite(score):
        raise StructuralFailure("candidate prediction-variance score is non-finite")
    return score, rank


def build_design(currents_by_row: Mapping[int, Decimal]) -> Mapping[str, Any]:
    rows_by_decimal: dict[Decimal, list[int]] = defaultdict(list)
    for row in ROWS:
        rows_by_decimal[currents_by_row[row]].append(row)
    unique_decimal = sorted(rows_by_decimal)
    unique = np.asarray([float(value) for value in unique_decimal], dtype=float)
    if (
        unique.size < 8
        or not np.all(np.isfinite(unique))
        or np.any(unique <= 0)
        or np.any(np.diff(unique) <= 0)
    ):
        raise StructuralFailure("decoded unique-current grid cannot support parity folds")

    folds = []
    all_scores = []
    for fold_id, candidate_parity in ((1, 0), (2, 1)):
        candidate_indices = tuple(
            index for index in range(unique.size) if index % 2 == candidate_parity
        )
        audit_indices = tuple(
            index for index in range(unique.size) if index % 2 != candidate_parity
        )
        if len(candidate_indices) < 4 or len(audit_indices) == 0:
            raise StructuralFailure("parity fold lacks candidate or audit support")
        audit = unique[list(audit_indices)]
        candidates = []
        for anchors in itertools.combinations(candidate_indices, 3):
            score, rank = g_pred(unique[list(anchors)], audit)
            candidates.append(
                {
                    "anchor_unique_indices": list(anchors),
                    "anchor_currents_decoded_unit": unique[list(anchors)].tolist(),
                    "G_pred": score,
                    "rank": rank,
                }
            )
            all_scores.append(score)
        scores = np.asarray([row["G_pred"] for row in candidates], dtype=float)
        if scores.size == 0 or float(np.ptp(scores)) == 0.0:
            raise StructuralFailure("G_pred is constant or absent within parity fold")
        folds.append(
            {
                "fold": fold_id,
                "candidate_parity": candidate_parity,
                "candidate_unique_indices": list(candidate_indices),
                "audit_unique_indices": list(audit_indices),
                "audit_currents_decoded_unit": audit.tolist(),
                "candidate_count": len(candidates),
                "audit_level_count": len(audit_indices),
                "candidates": candidates,
            }
        )

    current_array = np.asarray(unique, dtype="<f8", order="C")
    design = {
        "schema": "t23-decoded-design-audit-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "current_unit_status": "decoded workbook unit retained; physical unit unresolved",
        "eligible_current_rule": "all locked coordinates with finite decoded current > 0",
        "unique_currents_decoded_unit": unique.tolist(),
        "unique_current_decimal_keys": [str(value) for value in unique_decimal],
        "source_rows_by_unique_current": [
            rows_by_decimal[value] for value in unique_decimal
        ],
        "unique_current_float64_sha256": hashlib.sha256(
            current_array.tobytes(order="C")
        ).hexdigest(),
        "basis": ["1", "log10(I/I_ref)", "I"],
        "I_ref_decoded_current_unit": I_REF,
        "pseudoinverse_rcond": PINV_RCOND,
        "folds": folds,
        "response_value_decoded": False,
        "response_value_exposed": False,
        "response_value_retained": False,
    }
    design["design_canonical_sha256"] = canonical_sha256(design)
    return design


def current_terminal_payload(
    status: str, phase: str, **extra: Any
) -> Mapping[str, Any]:
    return {
        "schema": "t23-current-only-terminal-receipt-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "termination_phase": phase,
        "status": status,
        "implementation_protocol_closed": True,
        "T23_scientific_evidence_complete": False,
        "current_attempt_maximum": CURRENT_ATTEMPT_MAXIMUM,
        "current_attempts_used": 1,
        "retry_authorized": False,
        "response_access_authorized": False,
        "response_value_decoded": False,
        "response_value_exposed": False,
        "response_value_retained": False,
        **extra,
    }


def current_preflight() -> None:
    targets = [
        CURRENT_GLOBAL_CLAIM,
        CURRENT_RECEIPT,
        CURRENT_FAILURE,
        DESIGN_AUDIT,
        STRUCTURAL_ABORT,
        FINAL_LOCK,
    ]
    if any(path.exists() for path in targets):
        raise ProtocolError("current-only attempt already claimed or terminalized")


def run_current_only() -> Mapping[str, Any]:
    lock = validate_precode_lock()
    current_preflight()
    claim = {
        "schema": "t23-current-only-global-claim-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "precode_lock_raw_sha256": sha256_file(PRECODE_LOCK),
        "precode_lock_canonical_sha256": canonical_sha256(lock),
        "workbook_sha256": WORKBOOK_SHA256,
        "current_attempt_maximum": 1,
        "retry_authorized": False,
        "response_text_access_authorized": False,
    }
    atomic_json(CURRENT_GLOBAL_CLAIM, claim)
    CURRENT_STATE.mkdir(parents=True, exist_ok=True)
    try:
        verify_lineage(lock)
        scanner = load_bound_structure_scan(lock)
        with zipfile.ZipFile(ARTIFACT) as archive:
            part = worksheet_part(archive, scanner)
            currents, _response_structure = decode_current_cells(archive, part, scanner)
        receipt = current_terminal_payload(
            "current-decode-completed",
            "current-stage",
            current_coordinate_count=len(currents),
            workbook_sha256=WORKBOOK_SHA256,
        )
        atomic_json(CURRENT_RECEIPT, receipt)
    except Exception as exc:
        failure = current_terminal_payload(
            "current-data-invalid"
            if isinstance(exc, ProtocolError)
            else "contract-integrity-failure",
            "current-stage",
            failure_type=type(exc).__name__,
            failure_message=str(exc),
        )
        atomic_json(CURRENT_FAILURE, failure)
        if not CURRENT_RECEIPT.exists():
            atomic_json(CURRENT_RECEIPT, failure)
        raise

    try:
        design = build_design(currents)
        atomic_json(DESIGN_AUDIT, design)
    except StructuralFailure as exc:
        abort = current_terminal_payload(
            "estimator-structural-failure",
            "decoded-design-stage",
            failure_type=type(exc).__name__,
            failure_message=str(exc),
            decoded_current_grid_sha256=hashlib.sha256(
                canonical_bytes(
                    {
                        "rows": list(ROWS),
                        "currents": [str(currents[row]) for row in ROWS],
                    }
                )
            ).hexdigest(),
        )
        atomic_json(STRUCTURAL_ABORT, abort)
        return abort

    final_lock = {
        "schema": "t23-final-response-outcome-lock-v1",
        "status": "FROZEN_AFTER_CURRENT_DECODE_BEFORE_RESPONSE_AUTHORIZATION",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "workbook_sha256": WORKBOOK_SHA256,
        "precode_lock_raw_sha256": sha256_file(PRECODE_LOCK),
        "current_terminal_receipt_raw_sha256": sha256_file(CURRENT_RECEIPT),
        "decoded_design_audit_raw_sha256": sha256_file(DESIGN_AUDIT),
        "decoded_design_canonical_sha256": canonical_sha256(design),
        "response_coordinates": list(RESPONSE_COORDINATES),
        "duplicate_current_response_rule": (
            "arithmetic mean over all locked responses at an exact current level "
            "only when every response is finite; otherwise response-data-invalid"
        ),
        "primary_estimator": (
            "rank-3 target-only least squares in [1, log10(I/I_ref), I]"
        ),
        "prediction_clip_response_units": list(PREDICTION_CLIP),
        "metric": "held-out RMSE on the fold-identical common audit currents",
        "association": "within-fold Spearman rho; average ranks; no P value",
        "candidate_order": "(G_pred, lexicographic anchor-index tuple)",
        "quartile_size": "ceil(n_candidate/4)",
        "contrasts": [
            "median(RMSE_all)-median(RMSE_low_G_pred)",
            "median(RMSE_high_G_pred)-median(RMSE_low_G_pred)",
        ],
        "fold_collapse": (
            "median of the two fold values; rho only when both fold rho are "
            "finite, otherwise curve rho NA with fold statuses preserved"
        ),
        "constant_finite_RMSE_rule": (
            "response-stage completed; rho NA; both within-fold contrasts zero"
        ),
        "secondary_ridge_status": (
            "not evaluated because the decoded-current physical unit is unresolved"
        ),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
        "p_value_generated": False,
        "result_direction_category_generated": False,
        "response_value_decoded": False,
    }
    final_lock["final_contract_canonical_sha256"] = canonical_sha256(final_lock)
    atomic_json(FINAL_LOCK, final_lock)
    return {
        **receipt,
        "termination_phase": "decoded-design-stage",
        "status": "decoded-design-locked",
        "decoded_design_audit_raw_sha256": sha256_file(DESIGN_AUDIT),
        "final_response_outcome_lock_raw_sha256": sha256_file(FINAL_LOCK),
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return ranks


def spearman_no_p(x: np.ndarray, y: np.ndarray) -> tuple[float | None, str]:
    if float(np.ptp(y)) == 0.0:
        return None, "undefined_constant_finite_RMSE"
    rx = average_ranks(x)
    ry = average_ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if not math.isfinite(rho):
        raise ProtocolError("Spearman rho is non-finite for non-constant inputs")
    return rho, "finite"


def decode_response_cells(
    archive: zipfile.ZipFile, part: str, scanner: Any
) -> tuple[dict[int, Decimal], dict[int, float]]:
    scanner.guard_xml_member(archive, part)
    currents: dict[int, Decimal] = {}
    responses: dict[int, float] = {}
    seen: set[tuple[str, int]] = set()
    with archive.open(part) as handle:
        try:
            for _event, cell in ET.iterparse(handle, events=("end",)):
                if local(cell.tag) != "c":
                    continue
                reference = cell.attrib.get("r")
                if reference is None:
                    raise ProtocolError("worksheet cell lacks coordinate")
                column, row = parse_cell_ref(reference)
                if column not in {CURRENT_COLUMN, RESPONSE_COLUMN} or row not in ROWS:
                    cell.clear()
                    continue
                coordinate = (column, row)
                if coordinate in seen:
                    raise ProtocolError("duplicate locked worksheet coordinate")
                seen.add(coordinate)
                if any(local(child.tag) == "f" for child in cell):
                    raise ProtocolError("formula in locked worksheet coordinate")
                if cell.attrib.get("t", "n") not in {"", "n"}:
                    raise ProtocolError("locked worksheet coordinate is not numeric-typed")
                values = [child for child in cell if local(child.tag) == "v"]
                if len(values) != 1:
                    raise ProtocolError("locked worksheet coordinate lacks one value element")
                token = values[0].text
                if token in (None, "") or DECIMAL_TOKEN.fullmatch(token) is None:
                    raise ProtocolError("locked numeric token is invalid")
                if column == CURRENT_COLUMN:
                    value = Decimal(token)
                    if not value.is_finite() or value <= 0:
                        raise ProtocolError("current must be finite and positive")
                    currents[row] = value
                else:
                    value = float(token)
                    if not math.isfinite(value):
                        raise ProtocolError("response is missing or non-finite")
                    responses[row] = value
                cell.clear()
        except (ET.ParseError, InvalidOperation, ValueError) as exc:
            raise ProtocolError("response-stage worksheet decode failed") from exc
    if set(currents) != set(ROWS) or set(responses) != set(ROWS):
        raise ProtocolError("response-stage coordinate closure differs")
    return currents, responses


def fit_predict_rmse(
    currents: np.ndarray,
    responses: np.ndarray,
    anchor_indices: Sequence[int],
    audit_indices: Sequence[int],
) -> float:
    x_anchor = basis(currents[np.asarray(anchor_indices, dtype=int)])
    if int(np.linalg.matrix_rank(x_anchor)) != 3:
        raise ProtocolError("locked rank-three candidate became singular")
    coefficients = np.linalg.lstsq(
        x_anchor, responses[np.asarray(anchor_indices, dtype=int)], rcond=PINV_RCOND
    )[0]
    prediction = basis(currents[np.asarray(audit_indices, dtype=int)]) @ coefficients
    prediction = np.clip(prediction, *PREDICTION_CLIP)
    residual = prediction - responses[np.asarray(audit_indices, dtype=int)]
    value = float(np.sqrt(np.mean(residual**2)))
    if not math.isfinite(value):
        raise ProtocolError("held-out RMSE is non-finite")
    return value


def evaluate_response(
    design: Mapping[str, Any],
    currents_by_row: Mapping[int, Decimal],
    responses_by_row: Mapping[int, float],
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    decimal_keys = [Decimal(value) for value in design["unique_current_decimal_keys"]]
    current = np.asarray([float(value) for value in decimal_keys], dtype=float)
    response = []
    for value, rows in zip(decimal_keys, design["source_rows_by_unique_current"]):
        observed_rows = [row for row in ROWS if currents_by_row[row] == value]
        if observed_rows != rows:
            raise ProtocolError("response-stage current grouping differs from design lock")
        observed = [responses_by_row[row] for row in rows]
        if len(observed) == 0 or not all(math.isfinite(item) for item in observed):
            raise ProtocolError("response-data-invalid")
        response.append(float(np.mean(observed)))
    response_array = np.asarray(response, dtype=float)

    fold_summaries = []
    source_rows: list[Mapping[str, Any]] = []
    for fold in design["folds"]:
        audit_indices = list(fold["audit_unique_indices"])
        candidate_rows = []
        for candidate in fold["candidates"]:
            anchors = list(candidate["anchor_unique_indices"])
            rmse = fit_predict_rmse(
                current, response_array, anchors, audit_indices
            )
            row = {
                "fold": int(fold["fold"]),
                "anchor_unique_indices": anchors,
                "anchor_currents_decoded_unit": candidate[
                    "anchor_currents_decoded_unit"
                ],
                "G_pred": float(candidate["G_pred"]),
                "heldout_RMSE_response_unit": rmse,
                "audit_unique_indices": audit_indices,
            }
            candidate_rows.append(row)
            source_rows.append(row)

        ordered = sorted(
            candidate_rows,
            key=lambda row: (
                row["G_pred"],
                tuple(row["anchor_unique_indices"]),
            ),
        )
        q = int(math.ceil(len(ordered) / 4))
        low = ordered[:q]
        high = ordered[-q:]
        g_values = np.asarray([row["G_pred"] for row in candidate_rows], dtype=float)
        rmse_values = np.asarray(
            [row["heldout_RMSE_response_unit"] for row in candidate_rows], dtype=float
        )
        rho, rho_status = spearman_no_p(g_values, rmse_values)
        median_all = float(np.median(rmse_values))
        median_low = float(
            np.median([row["heldout_RMSE_response_unit"] for row in low])
        )
        median_high = float(
            np.median([row["heldout_RMSE_response_unit"] for row in high])
        )
        delta_all_low = median_all - median_low
        delta_high_low = median_high - median_low
        if rho_status == "undefined_constant_finite_RMSE":
            delta_all_low = 0.0
            delta_high_low = 0.0
        fold_summaries.append(
            {
                "fold": int(fold["fold"]),
                "candidate_count": len(candidate_rows),
                "audit_level_count": len(audit_indices),
                "quartile_size": q,
                "rho": rho,
                "rho_status": rho_status,
                "median_RMSE_all_response_unit": median_all,
                "median_RMSE_low_G_response_unit": median_low,
                "median_RMSE_high_G_response_unit": median_high,
                "delta_all_minus_low_response_unit": delta_all_low,
                "delta_high_minus_low_response_unit": delta_high_low,
            }
        )

    finite_rho = [
        row["rho"] for row in fold_summaries if row["rho"] is not None
    ]
    if len(finite_rho) == 2:
        curve_rho: float | None = float(np.median(finite_rho))
        curve_rho_status = "finite_two_fold_median"
    else:
        curve_rho = None
        curve_rho_status = "NA_mixed_or_constant_fold"
    collapse_fields = [
        "median_RMSE_all_response_unit",
        "median_RMSE_low_G_response_unit",
        "median_RMSE_high_G_response_unit",
        "delta_all_minus_low_response_unit",
        "delta_high_minus_low_response_unit",
    ]
    collapsed = {
        key: float(np.median([row[key] for row in fold_summaries]))
        for key in collapse_fields
    }
    result = {
        "folds": fold_summaries,
        "curve_summary": {
            "rho": curve_rho,
            "rho_status": curve_rho_status,
            "n_finite_rho_folds": len(finite_rho),
            **collapsed,
        },
        "unique_current_level_count": len(current),
        "response_level_count": len(response_array),
    }
    return result, source_rows


def response_preflight(final_lock: Mapping[str, Any]) -> Mapping[str, Any]:
    if RESPONSE_GLOBAL_CLAIM.exists() or RESPONSE_RESULT.exists():
        raise ProtocolError("response attempt already claimed or terminalized")
    if STRUCTURAL_ABORT.exists() or CURRENT_FAILURE.exists():
        raise ProtocolError("pre-response terminal branch forbids response access")
    authorization = load_json(AUTHORIZATION)
    required = {
        "schema": "t23-one-way-response-authorization-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "final_response_outcome_lock_raw_sha256": sha256_file(FINAL_LOCK),
        "final_response_outcome_lock_canonical_sha256": canonical_sha256(final_lock),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
        "numeric_response_access_authorized": True,
    }
    for key, value in required.items():
        if authorization.get(key) != value:
            raise ProtocolError(f"response authorization field differs: {key}")
    if authorization.get("user_authorization_status") != "explicitly_authorized":
        raise ProtocolError("explicit user authorization is absent")
    return authorization


def write_candidate_csv(rows: Iterable[Mapping[str, Any]]) -> None:
    import csv

    if RESPONSE_SOURCE_DATA.exists():
        raise ProtocolError("candidate source-data output already exists")
    RESPONSE_STATE.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "fold",
        "anchor_unique_indices",
        "anchor_currents_decoded_unit",
        "G_pred",
        "heldout_RMSE_response_unit",
        "audit_unique_indices",
    ]
    with RESPONSE_SOURCE_DATA.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "anchor_unique_indices": json.dumps(
                        row["anchor_unique_indices"], separators=(",", ":")
                    ),
                    "anchor_currents_decoded_unit": json.dumps(
                        row["anchor_currents_decoded_unit"], separators=(",", ":")
                    ),
                    "audit_unique_indices": json.dumps(
                        row["audit_unique_indices"], separators=(",", ":")
                    ),
                }
            )


def run_response() -> Mapping[str, Any]:
    lock = validate_precode_lock()
    verify_lineage(lock)
    final_lock = load_json(FINAL_LOCK)
    design = load_json(DESIGN_AUDIT)
    authorization = response_preflight(final_lock)
    claim = {
        "schema": "t23-response-global-claim-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "final_response_outcome_lock_raw_sha256": sha256_file(FINAL_LOCK),
        "authorization_raw_sha256": sha256_file(AUTHORIZATION),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
    }
    atomic_json(RESPONSE_GLOBAL_CLAIM, claim)
    RESPONSE_STATE.mkdir(parents=True, exist_ok=True)
    status = "completed"
    result: Mapping[str, Any] | None = None
    source_rows: list[Mapping[str, Any]] = []
    try:
        scanner = load_bound_structure_scan(lock)
        with zipfile.ZipFile(ARTIFACT) as archive:
            part = worksheet_part(archive, scanner)
            currents, responses = decode_response_cells(archive, part, scanner)
        result, source_rows = evaluate_response(design, currents, responses)
    except ProtocolError as exc:
        status = (
            "response-data-invalid"
            if "response" in str(exc).lower() or "numeric token" in str(exc).lower()
            else "contract-integrity-failure"
        )
        result = {
            "failure_type": type(exc).__name__,
            "failure_message": str(exc),
        }

    terminal = {
        "schema": "t23-response-terminal-result-v1",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "termination_phase": "response-stage",
        "status": status,
        "implementation_protocol_closed": True,
        "T23_scientific_evidence_complete": status == "completed",
        "final_response_outcome_lock_raw_sha256": sha256_file(FINAL_LOCK),
        "authorization_raw_sha256": sha256_file(AUTHORIZATION),
        "authorization_canonical_sha256": canonical_sha256(authorization),
        "response_attempt_maximum": 1,
        "response_attempts_used": 1,
        "retry_authorized": False,
        "population_p_value_generated": False,
        "result": result,
    }
    atomic_json(RESPONSE_RESULT, terminal)
    if status == "completed":
        write_candidate_csv(source_rows)
    return terminal


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--current-only", action="store_true")
    mode.add_argument("--response", action="store_true")
    args = parser.parse_args(argv)
    result = run_current_only() if args.current_only else run_response()
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
