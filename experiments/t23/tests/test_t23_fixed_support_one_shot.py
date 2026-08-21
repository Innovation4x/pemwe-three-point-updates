"""Response-free unit tests for the T23 fixed-support contract."""

from __future__ import annotations

from decimal import Decimal
import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "t23_fixed_support_one_shot", ROOT / "t23_fixed_support_one_shot.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def synthetic_currents(n: int = 26):
    return {
        row: Decimal(str(10 + 5 * index))
        for index, row in enumerate(MODULE.ROWS[:n])
    }


def test_two_parity_folds_and_all_triples():
    design = MODULE.build_design(synthetic_currents())
    assert len(design["folds"]) == 2
    assert [fold["candidate_count"] for fold in design["folds"]] == [286, 286]
    assert [fold["audit_level_count"] for fold in design["folds"]] == [13, 13]
    assert all(
        candidate["rank"] == 3
        for fold in design["folds"]
        for candidate in fold["candidates"]
    )


def test_geometry_is_response_independent_and_nonconstant():
    design = MODULE.build_design(synthetic_currents())
    for fold in design["folds"]:
        scores = np.asarray(
            [candidate["G_pred"] for candidate in fold["candidates"]], dtype=float
        )
        assert np.all(np.isfinite(scores))
        assert np.ptp(scores) > 0


def test_average_rank_ties_and_constant_response_rule():
    ranks = MODULE.average_ranks(np.asarray([2.0, 1.0, 2.0, 4.0]))
    np.testing.assert_allclose(ranks, [2.5, 1.0, 2.5, 4.0])
    rho, status = MODULE.spearman_no_p(
        np.asarray([1.0, 2.0, 3.0]), np.asarray([4.0, 4.0, 4.0])
    )
    assert rho is None
    assert status == "undefined_constant_finite_RMSE"


def test_response_evaluation_preserves_fold_denominator():
    currents = synthetic_currents()
    design = MODULE.build_design(currents)
    responses = {
        row: 1.45 + 0.002 * index + 0.03 * np.log10(float(currents[row]))
        for index, row in enumerate(MODULE.ROWS)
    }
    result, rows = MODULE.evaluate_response(design, currents, responses)
    assert len(rows) == 572
    assert result["unique_current_level_count"] == 26
    assert result["response_level_count"] == 26
    assert result["curve_summary"]["n_finite_rho_folds"] in {0, 2}


def test_duplicate_current_uses_one_level():
    currents = synthetic_currents()
    currents[MODULE.ROWS[1]] = currents[MODULE.ROWS[0]]
    design = MODULE.build_design(currents)
    assert len(design["unique_currents_decoded_unit"]) == 25
    assert design["source_rows_by_unique_current"][0] == [
        MODULE.ROWS[0],
        MODULE.ROWS[1],
    ]
