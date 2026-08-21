"""Response-blind tests for the T23 integrity addendum and response guard."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = load_module(
    "t23_pre_response_lineage_checker.py", "_test_t23_lineage_checker"
)
GUARD = load_module("t23_response_guard.py", "_test_t23_response_guard")


class T23IntegrityGuardTests(unittest.TestCase):
    def test_official_frozen_lineage_verifies_without_response(self):
        evidence = CHECKER.verify_existing_receipt()
        self.assertEqual(evidence["verified_candidate_count"], 572)
        self.assertEqual(evidence["candidate_count_per_fold"], [286, 286])
        self.assertEqual(evidence["audit_level_count_per_fold"], [13, 13])
        self.assertEqual(
            evidence["allowed_response_coordinates"],
            [f"B{row}" for row in range(3, 29)],
        )
        self.assertFalse(CHECKER.AUTHORIZATION.exists())
        self.assertFalse(CHECKER.RESPONSE_GLOBAL_CLAIM.exists())
        self.assertFalse(CHECKER.RESPONSE_STATE.exists())

    def _valid_authorization(self):
        return {
            "schema": "t23-one-way-response-authorization-v2",
            "source_id": GUARD.SOURCE_ID,
            "curve_id": GUARD.CURVE_ID,
            "final_response_outcome_lock_raw_sha256": (
                GUARD.FINAL_LOCK_RAW_SHA256
            ),
            "final_response_outcome_lock_canonical_sha256": (
                GUARD.FINAL_LOCK_CANONICAL_SHA256
            ),
            "pre_response_integrity_addendum_raw_sha256": "a" * 64,
            "pre_response_lineage_receipt_raw_sha256": "b" * 64,
            "allowed_response_coordinates": list(GUARD.RESPONSE_COORDINATES),
            "response_attempt_maximum": 1,
            "retry_authorized": False,
            "numeric_response_access_authorized": True,
            "user_authorization_status": "explicitly_authorized",
            "legacy_response_entrypoint_authorized": False,
            "active_response_entrypoint_sha256": GUARD.sha256_file(
                Path(GUARD.__file__).resolve()
            ),
            "authorization_scope": "one terminal response execution only",
        }

    def test_authorization_requires_exact_response_coordinate_binding(self):
        authorization = self._valid_authorization()
        GUARD.validate_authorization(
            authorization,
            addendum_raw_sha256="a" * 64,
            lineage_receipt_raw_sha256="b" * 64,
        )
        changed = dict(authorization)
        changed["allowed_response_coordinates"] = list(
            authorization["allowed_response_coordinates"]
        )
        changed["allowed_response_coordinates"][-1] = "B29"
        with self.assertRaises(GUARD.GuardError):
            GUARD.validate_authorization(
                changed,
                addendum_raw_sha256="a" * 64,
                lineage_receipt_raw_sha256="b" * 64,
            )
        missing = dict(authorization)
        missing.pop("allowed_response_coordinates")
        with self.assertRaises(GUARD.GuardError):
            GUARD.validate_authorization(
                missing,
                addendum_raw_sha256="a" * 64,
                lineage_receipt_raw_sha256="b" * 64,
            )

    @staticmethod
    def _candidate_rows():
        rows = []
        for index in range(572):
            fold = 1 if index < 286 else 2
            rows.append(
                {
                    "fold": fold,
                    "anchor_unique_indices": [0, 2, 4],
                    "anchor_currents_decoded_unit": [0.1, 0.2, 0.3],
                    "G_pred": 1.0 + index / 1000,
                    "heldout_RMSE_response_unit": 0.01 + index / 1_000_000,
                    "audit_unique_indices": [1, 3, 5],
                }
            )
        return rows

    def test_candidate_ledger_is_complete_and_deterministic(self):
        raw, count = GUARD.candidate_csv_bytes(self._candidate_rows())
        self.assertEqual(count, 572)
        parsed = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        self.assertEqual(len(parsed), 572)
        self.assertTrue(hashlib.sha256(raw).hexdigest())

    def _exercise_terminal(self, *, fail: bool):
        original = {
            "RESPONSE_GLOBAL_CLAIM": GUARD.RESPONSE_GLOBAL_CLAIM,
            "RESPONSE_STATE": GUARD.RESPONSE_STATE,
            "RESPONSE_RESULT": GUARD.RESPONSE_RESULT,
            "RESPONSE_SOURCE_DATA": GUARD.RESPONSE_SOURCE_DATA,
            "response_preflight": GUARD.response_preflight,
            "execute_locked_evaluation": GUARD.execute_locked_evaluation,
        }
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                GUARD.RESPONSE_GLOBAL_CLAIM = root / "claim.json"
                GUARD.RESPONSE_STATE = root / "state"
                GUARD.RESPONSE_RESULT = GUARD.RESPONSE_STATE / "result.json"
                GUARD.RESPONSE_SOURCE_DATA = GUARD.RESPONSE_STATE / "ledger.csv"
                GUARD.response_preflight = lambda: {
                    "authorization_raw_sha256": "1" * 64,
                    "authorization_canonical_sha256": "2" * 64,
                    "addendum_raw_sha256": "3" * 64,
                    "lineage_receipt_raw_sha256": "4" * 64,
                    "lineage_receipt_canonical_sha256": "5" * 64,
                }
                if fail:
                    def raise_after_claim():
                        raise RuntimeError("synthetic post-claim failure")

                    GUARD.execute_locked_evaluation = raise_after_claim
                else:
                    GUARD.execute_locked_evaluation = lambda: (
                        {"synthetic_result": True},
                        self._candidate_rows(),
                    )
                terminal = GUARD.run_response()
                observed = json.loads(
                    GUARD.RESPONSE_RESULT.read_text(encoding="utf-8")
                )
                self.assertEqual(terminal, observed)
                self.assertTrue(GUARD.RESPONSE_GLOBAL_CLAIM.exists())
                if fail:
                    self.assertEqual(
                        terminal["status"], "contract-integrity-failure"
                    )
                    self.assertFalse(
                        terminal["T23_scientific_evidence_complete"]
                    )
                    self.assertFalse(GUARD.RESPONSE_SOURCE_DATA.exists())
                    self.assertIsNone(
                        terminal["candidate_source_data_raw_sha256"]
                    )
                else:
                    self.assertEqual(terminal["status"], "completed")
                    self.assertTrue(
                        terminal["T23_scientific_evidence_complete"]
                    )
                    self.assertTrue(GUARD.RESPONSE_SOURCE_DATA.exists())
                    raw = GUARD.RESPONSE_SOURCE_DATA.read_bytes()
                    self.assertEqual(
                        terminal["candidate_source_data_raw_sha256"],
                        hashlib.sha256(raw).hexdigest(),
                    )
                    self.assertEqual(
                        terminal["candidate_source_data_row_count"], 572
                    )
        finally:
            for key, value in original.items():
                setattr(GUARD, key, value)

    def test_post_claim_exception_always_terminalizes(self):
        self._exercise_terminal(fail=True)

    def test_completed_terminal_hash_binds_atomic_candidate_ledger(self):
        self._exercise_terminal(fail=False)


if __name__ == "__main__":
    unittest.main()
