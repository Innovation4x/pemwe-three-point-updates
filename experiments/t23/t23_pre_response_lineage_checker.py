"""Independent response-blind checker for the frozen T23 current-only state.

This checker never opens the XLSX workbook.  It verifies the immutable files
that were produced by the one current-only attempt, independently reconstructs
the parity-fold candidate geometry from the decoded-current manifest, and
freezes one pre-authorization receipt.  The active response guard imports this
module only after verifying its SHA-256 against the integrity addendum.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np


HERE = Path(os.path.abspath(Path(__file__).parent))
LEGACY_IMPLEMENTATION = HERE / "t23_fixed_support_one_shot.py"
RESPONSE_GUARD = HERE / "t23_response_guard.py"
PRECODE_LOCK = HERE / "PRE_CODE_COORDINATE_MAP_LOCK.json"
CURRENT_GLOBAL_CLAIM = HERE / "OFFICIAL_T23_CURRENT_GLOBAL_CLAIM.json"
CURRENT_STATE = HERE / "official_current_state"
CURRENT_RECEIPT = CURRENT_STATE / "CURRENT_ONLY_TERMINAL_RECEIPT.json"
DESIGN_AUDIT = CURRENT_STATE / "DECODED_DESIGN_AUDIT_MANIFEST.json"
FINAL_LOCK = CURRENT_STATE / "FINAL_RESPONSE_OUTCOME_LOCK.json"
CURRENT_FAILURE = CURRENT_STATE / "CURRENT_STAGE_FAILURE.json"
STRUCTURAL_ABORT = CURRENT_STATE / "STRUCTURAL_ABORT_MANIFEST.json"
ADDENDUM = HERE / "PRE_RESPONSE_INTEGRITY_ADDENDUM_LOCK.json"
CHECK_RECEIPT = CURRENT_STATE / "PRE_RESPONSE_LINEAGE_CHECK_RECEIPT.json"

AUTHORIZATION = HERE / "RESPONSE_AUTHORIZATION.json"
RESPONSE_GLOBAL_CLAIM = HERE / "OFFICIAL_T23_RESPONSE_GLOBAL_CLAIM.json"
RESPONSE_STATE = HERE / "official_response_state"
RESPONSE_RESULT = RESPONSE_STATE / "T23_RESPONSE_TERMINAL_RESULT.json"
RESPONSE_SOURCE_DATA = RESPONSE_STATE / "T23_CANDIDATE_SOURCE_DATA.csv"

SOURCE_ID = "T23"
CURVE_ID = "T23_PTC_NIWIROX"
WORKBOOK_SHA256 = "4ce43430293d3d9bf93dc45195cf6c06f4cff34e80f16dab94a875e6162ce893"
LEGACY_IMPLEMENTATION_SHA256 = (
    "c2d500d48d2b4dacd15b4ffe47e164fa46e1c53b9ba1583676f1af38e8a9e7f8"
)
PRECODE_RAW_SHA256 = (
    "958c99eb0a183a9ea6d55aa41b0707cffa8f05bd97a5578ecf5775a48a1a474a"
)
CURRENT_GLOBAL_CLAIM_RAW_SHA256 = (
    "8869e5bff1bb8187892c081b300c1b52566587c315a43c968d2d39dee9ef9057"
)
CURRENT_RECEIPT_RAW_SHA256 = (
    "f951493497e6fb30012545d52f49f1cb83aa3ff3502d96ba90ee0cf4994be1e8"
)
DESIGN_AUDIT_RAW_SHA256 = (
    "6e8344ed1318b3ca5a126ffda60b87892236029a617640fa92454b447ce5d2d9"
)
DESIGN_AUDIT_CANONICAL_SHA256 = (
    "665ca65eee3900d07e1215db6a8b0f95738df6186e09a3441ab7286738f1ea10"
)
FINAL_LOCK_RAW_SHA256 = (
    "6d50ebd8f12ebb1c5ff3181cd8a75bdeb70e2feb0edc7a7e3ac7d89031afc4bb"
)
FINAL_LOCK_CANONICAL_SHA256 = (
    "a5f773d7ac3c7a45a5cadfcc3110a18dc913a561bd33154fbcdb015f74452220"
)
ROWS = tuple(range(3, 29))
RESPONSE_COORDINATES = tuple(f"B{row}" for row in ROWS)
PINV_RCOND = 1.0e-12


class IntegrityError(RuntimeError):
    """The frozen pre-response lineage is incomplete or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise IntegrityError(f"required lineage file is unavailable: {path.name}") from exc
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
    raise IntegrityError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise IntegrityError(f"duplicate JSON key is forbidden: {key}")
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
        raise IntegrityError(f"cannot read strict JSON: {path.name}") from exc
    if not isinstance(value, dict):
        raise IntegrityError(f"JSON object required: {path.name}")
    return value


def atomic_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise IntegrityError(f"immutable checker output already exists: {path.name}")
    raw = json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise IntegrityError(f"stale checker temporary exists: {temporary.name}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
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
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _require_exact(value: Mapping[str, Any], expected: Mapping[str, Any], role: str) -> None:
    if set(value) != set(expected):
        missing = sorted(set(expected).difference(value))
        extra = sorted(set(value).difference(expected))
        raise IntegrityError(f"{role} keys differ; missing={missing}, extra={extra}")
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise IntegrityError(f"{role} field differs: {key}")


def validate_addendum() -> Mapping[str, Any]:
    value = load_json(ADDENDUM)
    expected_keys = {
        "schema",
        "status",
        "source_id",
        "curve_id",
        "scientific_design_changed",
        "current_stage_rerun",
        "numeric_response_accessed",
        "amendment_scope",
        "legacy_response_entrypoint_status",
        "active_response_entrypoint",
        "legacy_implementation_sha256",
        "response_guard_sha256",
        "lineage_checker_sha256",
        "precode_lock_raw_sha256",
        "current_global_claim_raw_sha256",
        "current_terminal_receipt_raw_sha256",
        "decoded_design_audit_raw_sha256",
        "decoded_design_audit_canonical_sha256",
        "final_response_outcome_lock_raw_sha256",
        "final_response_outcome_lock_canonical_sha256",
        "allowed_response_coordinates",
        "response_attempt_maximum",
        "retry_authorized",
        "required_authorization_schema",
        "required_lineage_receipt",
    }
    if set(value) != expected_keys:
        raise IntegrityError("integrity-addendum key closure differs")
    expected = {
        "schema": "t23-pre-response-integrity-addendum-v1",
        "status": "FROZEN_AFTER_CURRENT_ONLY_BEFORE_RESPONSE_AUTHORIZATION",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "scientific_design_changed": False,
        "current_stage_rerun": False,
        "numeric_response_accessed": False,
        "amendment_scope": (
            "response-blind lineage enforcement, explicit coordinate-bound "
            "authorization, and exception-safe terminalization only"
        ),
        "legacy_response_entrypoint_status": (
            "superseded; not authorized for response execution"
        ),
        "active_response_entrypoint": "t23_response_guard.py --response",
        "legacy_implementation_sha256": LEGACY_IMPLEMENTATION_SHA256,
        "response_guard_sha256": sha256_file(RESPONSE_GUARD),
        "lineage_checker_sha256": sha256_file(Path(__file__).resolve()),
        "precode_lock_raw_sha256": PRECODE_RAW_SHA256,
        "current_global_claim_raw_sha256": CURRENT_GLOBAL_CLAIM_RAW_SHA256,
        "current_terminal_receipt_raw_sha256": CURRENT_RECEIPT_RAW_SHA256,
        "decoded_design_audit_raw_sha256": DESIGN_AUDIT_RAW_SHA256,
        "decoded_design_audit_canonical_sha256": DESIGN_AUDIT_CANONICAL_SHA256,
        "final_response_outcome_lock_raw_sha256": FINAL_LOCK_RAW_SHA256,
        "final_response_outcome_lock_canonical_sha256": FINAL_LOCK_CANONICAL_SHA256,
        "allowed_response_coordinates": list(RESPONSE_COORDINATES),
        "response_attempt_maximum": 1,
        "retry_authorized": False,
        "required_authorization_schema": "t23-one-way-response-authorization-v2",
        "required_lineage_receipt": (
            "official_current_state/PRE_RESPONSE_LINEAGE_CHECK_RECEIPT.json"
        ),
    }
    _require_exact(value, expected, "integrity addendum")
    return value


def _basis(current: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones(current.size), np.log10(current), current]
    )


def _verify_design(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if value.get("schema") != "t23-decoded-design-audit-v1":
        raise IntegrityError("decoded-design schema differs")
    if value.get("source_id") != SOURCE_ID or value.get("curve_id") != CURVE_ID:
        raise IntegrityError("decoded-design identity differs")
    for key in (
        "response_value_decoded",
        "response_value_exposed",
        "response_value_retained",
    ):
        if value.get(key) is not False:
            raise IntegrityError(f"decoded-design response firewall differs: {key}")
    if value.get("basis") != ["1", "log10(I/I_ref)", "I"]:
        raise IntegrityError("decoded-design basis differs")
    if value.get("I_ref_decoded_current_unit") != 1.0:
        raise IntegrityError("decoded-design I_ref differs")
    if value.get("pseudoinverse_rcond") != PINV_RCOND:
        raise IntegrityError("decoded-design pseudoinverse tolerance differs")

    stored_self_hash = value.get("design_canonical_sha256")
    if not isinstance(stored_self_hash, str):
        raise IntegrityError("decoded-design internal content hash is absent")
    without_self = dict(value)
    without_self.pop("design_canonical_sha256")
    if canonical_sha256(without_self) != stored_self_hash:
        raise IntegrityError("decoded-design internal content hash differs")
    if canonical_sha256(value) != DESIGN_AUDIT_CANONICAL_SHA256:
        raise IntegrityError("decoded-design full canonical hash differs")

    decimal_tokens = value.get("unique_current_decimal_keys")
    row_groups = value.get("source_rows_by_unique_current")
    floats = value.get("unique_currents_decoded_unit")
    if not isinstance(decimal_tokens, list) or not isinstance(row_groups, list):
        raise IntegrityError("decoded-current key/row arrays are absent")
    if not isinstance(floats, list) or len(decimal_tokens) != 26:
        raise IntegrityError("decoded-current level count differs")
    try:
        decimals = [Decimal(str(token)) for token in decimal_tokens]
    except InvalidOperation as exc:
        raise IntegrityError("decoded-current exact decimal is invalid") from exc
    if (
        any(not item.is_finite() or item <= 0 for item in decimals)
        or decimals != sorted(decimals)
        or len(set(decimals)) != len(decimals)
    ):
        raise IntegrityError("decoded-current exact-level ordering differs")
    current = np.asarray([float(item) for item in decimals], dtype=float)
    if not np.array_equal(current, np.asarray(floats, dtype=float)):
        raise IntegrityError("decoded-current float representation differs")
    packed = b"".join(struct.pack("<d", float(item)) for item in current)
    if hashlib.sha256(packed).hexdigest() != value.get(
        "unique_current_float64_sha256"
    ):
        raise IntegrityError("decoded-current float64 hash differs")
    if row_groups != [[row] for row in ROWS]:
        raise IntegrityError("decoded-current coordinate grouping differs")

    folds = value.get("folds")
    if not isinstance(folds, list) or len(folds) != 2:
        raise IntegrityError("decoded-design fold count differs")
    verified_candidates = 0
    for fold_id, parity, fold in zip((1, 2), (0, 1), folds):
        if not isinstance(fold, dict):
            raise IntegrityError("decoded-design fold record is invalid")
        candidate_indices = [index for index in range(26) if index % 2 == parity]
        audit_indices = [index for index in range(26) if index % 2 != parity]
        expected_combinations = list(itertools.combinations(candidate_indices, 3))
        if (
            fold.get("fold") != fold_id
            or fold.get("candidate_parity") != parity
            or fold.get("candidate_unique_indices") != candidate_indices
            or fold.get("audit_unique_indices") != audit_indices
            or fold.get("candidate_count") != len(expected_combinations)
            or fold.get("audit_level_count") != len(audit_indices)
            or fold.get("audit_currents_decoded_unit")
            != current[audit_indices].tolist()
        ):
            raise IntegrityError(f"decoded-design fold-{fold_id} support differs")
        candidates = fold.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 286:
            raise IntegrityError(f"decoded-design fold-{fold_id} menu differs")
        scores: list[float] = []
        audit_basis = _basis(current[audit_indices])
        for anchors, record in zip(expected_combinations, candidates):
            if not isinstance(record, dict):
                raise IntegrityError("decoded-design candidate is invalid")
            anchor_list = list(anchors)
            if (
                record.get("anchor_unique_indices") != anchor_list
                or record.get("anchor_currents_decoded_unit")
                != current[anchor_list].tolist()
                or record.get("rank") != 3
            ):
                raise IntegrityError("decoded-design candidate identity differs")
            anchor_basis = _basis(current[anchor_list])
            singular = np.linalg.svd(anchor_basis, compute_uv=False)
            if singular[-1] / singular[0] <= PINV_RCOND:
                raise IntegrityError("decoded-design candidate violates locked rank tolerance")
            pinv = np.linalg.pinv(anchor_basis, rcond=PINV_RCOND)
            leverage = np.sum((audit_basis @ pinv) ** 2, axis=1)
            score = float(np.sqrt(np.mean(leverage)))
            recorded_score = record.get("G_pred")
            if (
                not isinstance(recorded_score, (int, float))
                or not math.isfinite(float(recorded_score))
                or not math.isclose(
                    score, float(recorded_score), rel_tol=1.0e-13, abs_tol=1.0e-13
                )
            ):
                raise IntegrityError("decoded-design G_pred differs")
            scores.append(float(recorded_score))
        if float(np.ptp(np.asarray(scores, dtype=float))) <= 0:
            raise IntegrityError(f"decoded-design fold-{fold_id} G_pred is constant")
        verified_candidates += len(candidates)
    return {
        "unique_current_level_count": len(decimals),
        "current_min_decoded_unit": float(current[0]),
        "current_max_decoded_unit": float(current[-1]),
        "fold_count": 2,
        "candidate_count_per_fold": [286, 286],
        "audit_level_count_per_fold": [13, 13],
        "verified_candidate_count": verified_candidates,
    }


def verify_lineage(*, require_pre_authorization_absence: bool) -> Mapping[str, Any]:
    addendum = validate_addendum()
    expected_hashes = {
        LEGACY_IMPLEMENTATION: LEGACY_IMPLEMENTATION_SHA256,
        PRECODE_LOCK: PRECODE_RAW_SHA256,
        CURRENT_GLOBAL_CLAIM: CURRENT_GLOBAL_CLAIM_RAW_SHA256,
        CURRENT_RECEIPT: CURRENT_RECEIPT_RAW_SHA256,
        DESIGN_AUDIT: DESIGN_AUDIT_RAW_SHA256,
        FINAL_LOCK: FINAL_LOCK_RAW_SHA256,
    }
    for path, expected in expected_hashes.items():
        if sha256_file(path) != expected:
            raise IntegrityError(f"frozen raw hash differs: {path.name}")

    precode = load_json(PRECODE_LOCK)
    if (
        precode.get("schema") != "t23-fixed-support-precode-lock-v1"
        or precode.get("status") != "FROZEN_BEFORE_T23_CURRENT_DECODE"
        or precode.get("source_id") != SOURCE_ID
        or precode.get("curve_id") != CURVE_ID
        or precode.get("workbook_sha256") != WORKBOOK_SHA256
        or precode.get("implementation_sha256") != LEGACY_IMPLEMENTATION_SHA256
        or precode.get("response_coordinates") != list(RESPONSE_COORDINATES)
        or precode.get("current_attempt_maximum") != 1
        or precode.get("response_attempt_maximum") != 1
        or precode.get("retry_authorized") is not False
        or precode.get("response_unopened_at_freeze") is not True
    ):
        raise IntegrityError("pre-code lock contract differs")

    claim = load_json(CURRENT_GLOBAL_CLAIM)
    if (
        claim.get("schema") != "t23-current-only-global-claim-v1"
        or claim.get("source_id") != SOURCE_ID
        or claim.get("curve_id") != CURVE_ID
        or claim.get("workbook_sha256") != WORKBOOK_SHA256
        or claim.get("precode_lock_raw_sha256") != PRECODE_RAW_SHA256
        or claim.get("current_attempt_maximum") != 1
        or claim.get("retry_authorized") is not False
        or claim.get("response_text_access_authorized") is not False
    ):
        raise IntegrityError("current-only global claim differs")

    receipt = load_json(CURRENT_RECEIPT)
    if (
        receipt.get("schema") != "t23-current-only-terminal-receipt-v1"
        or receipt.get("source_id") != SOURCE_ID
        or receipt.get("curve_id") != CURVE_ID
        or receipt.get("termination_phase") != "current-stage"
        or receipt.get("status") != "current-decode-completed"
        or receipt.get("implementation_protocol_closed") is not True
        or receipt.get("T23_scientific_evidence_complete") is not False
        or receipt.get("current_attempt_maximum") != 1
        or receipt.get("current_attempts_used") != 1
        or receipt.get("retry_authorized") is not False
        or receipt.get("response_access_authorized") is not False
        or receipt.get("response_value_decoded") is not False
        or receipt.get("response_value_exposed") is not False
        or receipt.get("response_value_retained") is not False
        or receipt.get("current_coordinate_count") != 26
        or receipt.get("workbook_sha256") != WORKBOOK_SHA256
    ):
        raise IntegrityError("current-only terminal receipt differs")

    design = load_json(DESIGN_AUDIT)
    design_summary = _verify_design(design)

    final_lock = load_json(FINAL_LOCK)
    stored_final_content_hash = final_lock.get("final_contract_canonical_sha256")
    final_without_self = dict(final_lock)
    final_without_self.pop("final_contract_canonical_sha256", None)
    if (
        final_lock.get("schema") != "t23-final-response-outcome-lock-v1"
        or final_lock.get("status")
        != "FROZEN_AFTER_CURRENT_DECODE_BEFORE_RESPONSE_AUTHORIZATION"
        or final_lock.get("source_id") != SOURCE_ID
        or final_lock.get("curve_id") != CURVE_ID
        or final_lock.get("workbook_sha256") != WORKBOOK_SHA256
        or final_lock.get("precode_lock_raw_sha256") != PRECODE_RAW_SHA256
        or final_lock.get("current_terminal_receipt_raw_sha256")
        != CURRENT_RECEIPT_RAW_SHA256
        or final_lock.get("decoded_design_audit_raw_sha256")
        != DESIGN_AUDIT_RAW_SHA256
        or final_lock.get("decoded_design_canonical_sha256")
        != DESIGN_AUDIT_CANONICAL_SHA256
        or final_lock.get("response_coordinates") != list(RESPONSE_COORDINATES)
        or final_lock.get("response_attempt_maximum") != 1
        or final_lock.get("retry_authorized") is not False
        or final_lock.get("response_value_decoded") is not False
        or canonical_sha256(final_lock) != FINAL_LOCK_CANONICAL_SHA256
        or canonical_sha256(final_without_self) != stored_final_content_hash
    ):
        raise IntegrityError("final response-outcome lock differs")

    if CURRENT_FAILURE.exists() or STRUCTURAL_ABORT.exists():
        raise IntegrityError("successful-design lineage coexists with a failure branch")
    if require_pre_authorization_absence:
        forbidden = (
            AUTHORIZATION,
            RESPONSE_GLOBAL_CLAIM,
            RESPONSE_STATE,
            RESPONSE_RESULT,
            RESPONSE_SOURCE_DATA,
        )
        if any(path.exists() for path in forbidden):
            raise IntegrityError("response/authorization state predates checker receipt")

    return {
        "addendum_raw_sha256": sha256_file(ADDENDUM),
        "addendum_canonical_sha256": canonical_sha256(addendum),
        "legacy_implementation_sha256": LEGACY_IMPLEMENTATION_SHA256,
        "precode_lock_raw_sha256": PRECODE_RAW_SHA256,
        "current_global_claim_raw_sha256": CURRENT_GLOBAL_CLAIM_RAW_SHA256,
        "current_terminal_receipt_raw_sha256": CURRENT_RECEIPT_RAW_SHA256,
        "decoded_design_audit_raw_sha256": DESIGN_AUDIT_RAW_SHA256,
        "decoded_design_audit_canonical_sha256": DESIGN_AUDIT_CANONICAL_SHA256,
        "final_response_outcome_lock_raw_sha256": FINAL_LOCK_RAW_SHA256,
        "final_response_outcome_lock_canonical_sha256": FINAL_LOCK_CANONICAL_SHA256,
        "allowed_response_coordinates": list(RESPONSE_COORDINATES),
        **design_summary,
    }


def expected_receipt(evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        "schema": "t23-pre-response-lineage-check-receipt-v1",
        "status": "PASS_FROZEN_LINEAGE_RESPONSE_UNAUTHORIZED",
        "source_id": SOURCE_ID,
        "curve_id": CURVE_ID,
        "lineage_checker_sha256": sha256_file(Path(__file__).resolve()),
        **evidence,
        "authorization_present_at_check": False,
        "numeric_response_accessed": False,
        "response_value_decoded": False,
        "response_value_exposed": False,
        "response_value_retained": False,
        "T23_scientific_evidence_complete": False,
    }


def freeze_receipt() -> Mapping[str, Any]:
    evidence = verify_lineage(require_pre_authorization_absence=True)
    receipt = expected_receipt(evidence)
    atomic_json(CHECK_RECEIPT, receipt)
    return receipt


def verify_existing_receipt() -> Mapping[str, Any]:
    evidence = verify_lineage(require_pre_authorization_absence=False)
    observed = load_json(CHECK_RECEIPT)
    expected = expected_receipt(evidence)
    _require_exact(observed, expected, "pre-response lineage receipt")
    return {
        **evidence,
        "lineage_receipt_raw_sha256": sha256_file(CHECK_RECEIPT),
        "lineage_receipt_canonical_sha256": canonical_sha256(observed),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-receipt", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    value = freeze_receipt() if args.freeze_receipt else verify_existing_receipt()
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
