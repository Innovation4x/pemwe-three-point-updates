"""Integrity-gated, one-shot T23 response execution.

This is the only active response entrypoint.  It preserves the already frozen
current-only artifacts, requires the independent lineage-check receipt and an
exact coordinate-bound v2 user authorization, writes the global attempt claim
before workbook access, and hash-binds the atomic candidate ledger before a
completed terminal result can be recorded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import zipfile


HERE = Path(os.path.abspath(Path(__file__).parent))
LEGACY_IMPLEMENTATION = HERE / "t23_fixed_support_one_shot.py"
LINEAGE_CHECKER = HERE / "t23_pre_response_lineage_checker.py"
ADDENDUM = HERE / "PRE_RESPONSE_INTEGRITY_ADDENDUM_LOCK.json"
LINEAGE_RECEIPT = (
    HERE / "official_current_state" / "PRE_RESPONSE_LINEAGE_CHECK_RECEIPT.json"
)
FINAL_LOCK = HERE / "official_current_state" / "FINAL_RESPONSE_OUTCOME_LOCK.json"
DESIGN_AUDIT = HERE / "official_current_state" / "DECODED_DESIGN_AUDIT_MANIFEST.json"
AUTHORIZATION = HERE / "RESPONSE_AUTHORIZATION.json"
RESPONSE_GLOBAL_CLAIM = HERE / "OFFICIAL_T23_RESPONSE_GLOBAL_CLAIM.json"
RESPONSE_STATE = HERE / "official_response_state"
RESPONSE_RESULT = RESPONSE_STATE / "T23_RESPONSE_TERMINAL_RESULT.json"
RESPONSE_SOURCE_DATA = RESPONSE_STATE / "T23_CANDIDATE_SOURCE_DATA.csv"

SOURCE_ID = "T23"
CURVE_ID = "T23_PTC_NIWIROX"
LEGACY_IMPLEMENTATION_SHA256 = (
    "c2d500d48d2b4dacd15b4ffe47e164fa46e1c53b9ba1583676f1af38e8a9e7f8"
)
FINAL_LOCK_RAW_SHA256 = (
    "6d50ebd8f12ebb1c5ff3181cd8a75bdeb70e2feb0edc7a7e3ac7d89031afc4bb"
)
FINAL_LOCK_CANONICAL_SHA256 = (
    "a5f773d7ac3c7a45a5cadfcc3110a18dc913a561bd33154fbcdb015f74452220"
)
ROWS = tuple(range(3, 29))
RESPONSE_COORDINATES = tuple(f"B{row}" for row in ROWS)


class GuardError(RuntimeError):
    """Response execution is not authorized by the frozen integrity chain."""


class ResponseDataInvalid(GuardError):
    """The locked response coordinates cannot yield the prespecified result."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise GuardError(f"required response-contract file unavailable: {path.name}") from exc
    return digest.hexdigest()


def canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _reject_constant(value: str) -> None:
    raise GuardError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise GuardError(f"duplicate JSON key is forbidden: {key}")
        output[key] = value
    return output


def load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GuardError(f"cannot read strict JSON: {path.name}") from exc
    if not isinstance(value, dict):
        raise GuardError(f"JSON object required: {path.name}")
    return value


def atomic_json(path: Path, value: Mapping[str, Any]) -> str:
    raw = json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) + "\n"
    return atomic_bytes(path, raw.encode("utf-8"))


def atomic_bytes(path: Path, raw: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise GuardError(f"immutable response output already exists: {path.name}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise GuardError(f"stale response temporary exists: {temporary.name}")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return hashlib.sha256(raw).hexdigest()


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise GuardError(f"cannot load frozen module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_lineage_checker() -> Any:
    addendum = load_json(ADDENDUM)
    if (
        addendum.get("schema") != "t23-pre-response-integrity-addendum-v1"
        or addendum.get("status")
        != "FROZEN_AFTER_CURRENT_ONLY_BEFORE_RESPONSE_AUTHORIZATION"
        or addendum.get("source_id") != SOURCE_ID
        or addendum.get("curve_id") != CURVE_ID
        or addendum.get("scientific_design_changed") is not False
        or addendum.get("current_stage_rerun") is not False
        or addendum.get("numeric_response_accessed") is not False
        or addendum.get("legacy_implementation_sha256")
        != LEGACY_IMPLEMENTATION_SHA256
        or addendum.get("response_guard_sha256")
        != sha256_file(Path(__file__).resolve())
        or addendum.get("lineage_checker_sha256") != sha256_file(LINEAGE_CHECKER)
        or addendum.get("final_response_outcome_lock_raw_sha256")
        != FINAL_LOCK_RAW_SHA256
        or addendum.get("final_response_outcome_lock_canonical_sha256")
        != FINAL_LOCK_CANONICAL_SHA256
        or addendum.get("allowed_response_coordinates")
        != list(RESPONSE_COORDINATES)
        or addendum.get("required_authorization_schema")
        != "t23-one-way-response-authorization-v2"
        or addendum.get("response_attempt_maximum") != 1
        or addendum.get("retry_authorized") is not False
    ):
        raise GuardError("pre-response integrity addendum differs")
    return _load_module(LINEAGE_CHECKER, "_t23_frozen_lineage_checker")


def validate_authorization(
    authorization: Mapping[str, Any],
    *,
    addendum_raw_sha256: str,
    lineage_receipt_raw_sha256: str,
) -> None:
    expected = {
        "schema": "t23-one-way-response-authorization-v2",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "final_response_outcome_lock_raw_sha256": FINAL_LOCK_RAW_SHA256,
        "final_response_outcome_lock_canonical_sha256": FINAL_LOCK_CANONICAL_SHA256,
        "pre_response_integrity_addendum_raw_sha256": addendum_raw_sha256,
        "pre_response_lineage_receipt_raw_sha256": lineage_receipt_raw_sha256,
        "allowed_response_coordinates": list(RESPONSE_COORDINATES),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
        "numeric_response_access_authorized": True,
        "user_authorization_status": "explicitly_authorized",
        "legacy_response_entrypoint_authorized": False,
        "active_response_entrypoint_sha256": sha256_file(Path(__file__).resolve()),
        "authorization_scope": "one terminal response execution only",
    }
    if set(authorization) != set(expected):
        raise GuardError("response authorization key closure differs")
    for key, value in expected.items():
        if authorization.get(key) != value:
            raise GuardError(f"response authorization field differs: {key}")


def response_preflight() -> Mapping[str, Any]:
    if (
        RESPONSE_GLOBAL_CLAIM.exists()
        or RESPONSE_STATE.exists()
        or RESPONSE_RESULT.exists()
        or RESPONSE_SOURCE_DATA.exists()
    ):
        raise GuardError("response attempt already claimed or terminalized")
    if sha256_file(LEGACY_IMPLEMENTATION) != LEGACY_IMPLEMENTATION_SHA256:
        raise GuardError("frozen current-stage implementation hash differs")
    if sha256_file(FINAL_LOCK) != FINAL_LOCK_RAW_SHA256:
        raise GuardError("frozen final response-outcome lock raw hash differs")
    final_lock = load_json(FINAL_LOCK)
    if canonical_sha256(final_lock) != FINAL_LOCK_CANONICAL_SHA256:
        raise GuardError("frozen final response-outcome lock canonical hash differs")

    checker = load_lineage_checker()
    evidence = checker.verify_existing_receipt()
    addendum_raw = sha256_file(ADDENDUM)
    receipt_raw = sha256_file(LINEAGE_RECEIPT)
    if (
        evidence.get("addendum_raw_sha256") != addendum_raw
        or evidence.get("lineage_receipt_raw_sha256") != receipt_raw
        or evidence.get("allowed_response_coordinates")
        != list(RESPONSE_COORDINATES)
    ):
        raise GuardError("independent lineage evidence differs")
    authorization = load_json(AUTHORIZATION)
    validate_authorization(
        authorization,
        addendum_raw_sha256=addendum_raw,
        lineage_receipt_raw_sha256=receipt_raw,
    )
    return {
        "authorization": authorization,
        "authorization_raw_sha256": sha256_file(AUTHORIZATION),
        "authorization_canonical_sha256": canonical_sha256(authorization),
        "addendum_raw_sha256": addendum_raw,
        "lineage_receipt_raw_sha256": receipt_raw,
        "lineage_receipt_canonical_sha256": evidence[
            "lineage_receipt_canonical_sha256"
        ],
    }


def load_frozen_implementation() -> Any:
    if sha256_file(LEGACY_IMPLEMENTATION) != LEGACY_IMPLEMENTATION_SHA256:
        raise GuardError("frozen evaluation implementation hash differs")
    return _load_module(LEGACY_IMPLEMENTATION, "_t23_frozen_evaluation")


def execute_locked_evaluation() -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    frozen = load_frozen_implementation()
    lock = frozen.validate_precode_lock()
    frozen.verify_lineage(lock)
    design = load_json(DESIGN_AUDIT)
    try:
        scanner = frozen.load_bound_structure_scan(lock)
        with zipfile.ZipFile(frozen.ARTIFACT) as archive:
            part = frozen.worksheet_part(archive, scanner)
            currents, responses = frozen.decode_response_cells(
                archive, part, scanner
            )
    except frozen.ProtocolError as exc:
        raise ResponseDataInvalid(str(exc)) from exc
    try:
        result, rows = frozen.evaluate_response(design, currents, responses)
    except frozen.ProtocolError as exc:
        if str(exc) == "response-data-invalid":
            raise ResponseDataInvalid(str(exc)) from exc
        raise GuardError(str(exc)) from exc
    return result, rows


def candidate_csv_bytes(rows: Iterable[Mapping[str, Any]]) -> tuple[bytes, int]:
    fieldnames = [
        "fold",
        "anchor_unique_indices",
        "anchor_currents_decoded_unit",
        "G_pred",
        "heldout_RMSE_response_unit",
        "audit_unique_indices",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    count = 0
    for row in rows:
        g_value = float(row["G_pred"])
        rmse = float(row["heldout_RMSE_response_unit"])
        if not math.isfinite(g_value) or not math.isfinite(rmse):
            raise GuardError("candidate ledger contains a non-finite value")
        writer.writerow(
            {
                "fold": int(row["fold"]),
                "anchor_unique_indices": json.dumps(
                    row["anchor_unique_indices"], separators=(",", ":")
                ),
                "anchor_currents_decoded_unit": json.dumps(
                    row["anchor_currents_decoded_unit"], separators=(",", ":")
                ),
                "G_pred": g_value,
                "heldout_RMSE_response_unit": rmse,
                "audit_unique_indices": json.dumps(
                    row["audit_unique_indices"], separators=(",", ":")
                ),
            }
        )
        count += 1
    if count != 572:
        raise GuardError("candidate ledger row count differs from frozen design")
    return buffer.getvalue().encode("utf-8"), count


def _safe_failure(exc: BaseException) -> Mapping[str, Any]:
    message = str(exc)
    if len(message) > 500:
        message = message[:500]
    return {
        "failure_type": type(exc).__name__,
        "failure_message": message,
    }


def run_response() -> Mapping[str, Any]:
    context = response_preflight()
    claim = {
        "schema": "t23-integrity-gated-response-global-claim-v2",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "response_guard_sha256": sha256_file(Path(__file__).resolve()),
        "legacy_implementation_sha256": LEGACY_IMPLEMENTATION_SHA256,
        "final_response_outcome_lock_raw_sha256": FINAL_LOCK_RAW_SHA256,
        "pre_response_integrity_addendum_raw_sha256": context[
            "addendum_raw_sha256"
        ],
        "pre_response_lineage_receipt_raw_sha256": context[
            "lineage_receipt_raw_sha256"
        ],
        "authorization_raw_sha256": context["authorization_raw_sha256"],
        "allowed_response_coordinates": list(RESPONSE_COORDINATES),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
    }
    atomic_json(RESPONSE_GLOBAL_CLAIM, claim)

    status = "completed"
    result: Mapping[str, Any]
    ledger_raw_sha256: str | None = None
    ledger_byte_count = 0
    ledger_row_count = 0
    try:
        result, rows = execute_locked_evaluation()
        ledger, ledger_row_count = candidate_csv_bytes(rows)
        ledger_byte_count = len(ledger)
        ledger_raw_sha256 = atomic_bytes(RESPONSE_SOURCE_DATA, ledger)
    except BaseException as exc:
        status = (
            "response-data-invalid"
            if isinstance(exc, ResponseDataInvalid)
            else "contract-integrity-failure"
        )
        result = _safe_failure(exc)

    terminal = {
        "schema": "t23-integrity-gated-response-terminal-result-v2",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "termination_phase": "response-stage",
        "status": status,
        "implementation_protocol_closed": True,
        "T23_scientific_evidence_complete": (
            status == "completed" and ledger_raw_sha256 is not None
        ),
        "response_guard_sha256": sha256_file(Path(__file__).resolve()),
        "legacy_implementation_sha256": LEGACY_IMPLEMENTATION_SHA256,
        "final_response_outcome_lock_raw_sha256": FINAL_LOCK_RAW_SHA256,
        "pre_response_integrity_addendum_raw_sha256": context[
            "addendum_raw_sha256"
        ],
        "pre_response_lineage_receipt_raw_sha256": context[
            "lineage_receipt_raw_sha256"
        ],
        "pre_response_lineage_receipt_canonical_sha256": context[
            "lineage_receipt_canonical_sha256"
        ],
        "authorization_raw_sha256": context["authorization_raw_sha256"],
        "authorization_canonical_sha256": context[
            "authorization_canonical_sha256"
        ],
        "allowed_response_coordinates": list(RESPONSE_COORDINATES),
        "response_attempt_maximum": 1,
        "response_attempts_used": 1,
        "retry_authorized": False,
        "population_p_value_generated": False,
        "candidate_source_data_raw_sha256": ledger_raw_sha256,
        "candidate_source_data_byte_count": ledger_byte_count,
        "candidate_source_data_row_count": ledger_row_count,
        "result": result,
    }
    atomic_json(RESPONSE_RESULT, terminal)
    return terminal


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response", action="store_true", required=True)
    args = parser.parse_args(argv)
    if not args.response:
        raise GuardError("only the locked response operation is available")
    value = run_response()
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
