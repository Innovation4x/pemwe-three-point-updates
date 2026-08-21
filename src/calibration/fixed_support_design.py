"""Fixed-support screening analysis for three-point polarization reconstruction.

The analysis asks a deliberately narrow question: when the prediction currents
are fixed before voltages are inspected, can the current-only leverage metric
``G_pred`` screen three-current anchor designs for reconstruction stability?

For every grid-eligible curve, two complementary folds are formed from the
ordered current grid:

* even current ranks are the candidate-anchor menu and odd ranks are the fixed
  audit set; and
* odd current ranks are the candidate-anchor menu and even ranks are the fixed
  audit set.

All three-anchor combinations in each menu are enumerated.  ``G_pred`` and the
low/high quartile labels use current locations and the fixed audit locations
only.  Voltages enter only after those labels are fixed, when the canonical
Tafel--ohmic model is fitted on the three anchors and scored on the common
audit set.  Complementary folds are median-collapsed within curves, replicate
curves are median-collapsed within configuration groups, and the 17 eligible
groups are equally weighted.

The estimand is retrospective candidate-screening utility on the measured
current menus.  It is not an estimate of a causal placement effect, a guarantee
for a new source, or evidence that the exact minimum-G design minimizes model
error.  ``G_pred`` quantifies anchor-noise amplification for the fitted mean;
model discrepancy remains outside that metric.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.loso_test import load_all_sources  # noqa: E402
from calibration.v5_comparison_models import to_fit  # noqa: E402

SPLITS = ROOT / "results" / "splits_manifest.json"
OUT_JSON = ROOT / "results" / "fixed_support_design.json"
OUT_CANDIDATE = ROOT / "results" / "fixed_support_design_per_candidate.csv"
OUT_CURVE = ROOT / "results" / "fixed_support_design_per_curve.csv"
OUT_GROUP = ROOT / "results" / "fixed_support_design_per_group.csv"

OEDI_WORKBOOK = ROOT / "data" / "experimental" / "oedi_8567" / "BOT_Data.xlsx"
UCT_JSON = ROOT / "data" / "external" / "uct_prague_wse2_polarization.json"
CHARLES_JSON = ROOT / "data" / "external" / "charlesu_ti_iro2_polarization.json"

K_ANCHOR = 3
J_REF_A_CM2 = 1.0
VOLTAGE_CLIP_V = (0.5, 3.5)
LOW_HIGH_FRACTION = 0.25
MIN_MENU_SIZE = K_ANCHOR + 1
BOOTSTRAP_SEED = 2026072401
N_BOOTSTRAPS = 50_000

PRIMARY_FOLDS = {
    "even_menu_odd_audit": 0,
    "odd_menu_even_audit": 1,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _stable_list(values: Iterable[int | float]) -> str:
    converted: list[int | float] = []
    for value in values:
        if isinstance(value, (int, np.integer)):
            converted.append(int(value))
        else:
            converted.append(float(value))
    return json.dumps(converted, separators=(",", ":"))


def _design_id(
    config: str, fold: str, anchor_idx: Iterable[int], audit_idx: Iterable[int]
) -> str:
    payload = json.dumps(
        {
            "config": config,
            "fold": fold,
            "anchor_idx": [int(value) for value in anchor_idx],
            "audit_idx": [int(value) for value in audit_idx],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _design_matrices(
    J_anchor: np.ndarray, J_audit: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log_anchor = np.log10(J_anchor / J_REF_A_CM2)
    log_audit = np.log10(J_audit / J_REF_A_CM2)
    X = np.column_stack([np.ones_like(J_anchor), log_anchor, J_anchor])
    X_audit = np.column_stack([np.ones_like(J_audit), log_audit, J_audit])

    log_origin = float(log_anchor.mean())
    current_origin = float(J_anchor.mean())
    X_centered = np.column_stack(
        [
            np.ones_like(J_anchor),
            log_anchor - log_origin,
            J_anchor - current_origin,
        ]
    )
    X_audit_centered = np.column_stack(
        [
            np.ones_like(J_audit),
            log_audit - log_origin,
            J_audit - current_origin,
        ]
    )
    return X, X_audit, X_centered, X_audit_centered


def _geometry(J_anchor: np.ndarray, J_audit: np.ndarray) -> dict[str, float | int]:
    X, X_audit, X_centered, X_audit_centered = _design_matrices(
        J_anchor, J_audit
    )
    rank = int(np.linalg.matrix_rank(X))
    weights = X_audit @ np.linalg.pinv(X, rcond=1e-14)
    weights_centered = X_audit_centered @ np.linalg.pinv(
        X_centered, rcond=1e-14
    )
    G = float(np.sqrt(np.mean(np.sum(weights**2, axis=1))))
    G_centered = float(
        np.sqrt(np.mean(np.sum(weights_centered**2, axis=1)))
    )
    relerr = abs(G - G_centered) / max(abs(G), 1e-15)
    return {
        "design_rank": rank,
        "G_pred": G,
        "G_pred_centered_check": G_centered,
        "G_invariance_relative_error": float(relerr),
    }


def _curve_frame(frame: pd.DataFrame, indices: Iterable[int]) -> pd.DataFrame:
    return frame.iloc[list(indices)].reset_index(drop=True)


def _score_tofit(
    frame: pd.DataFrame, anchor_idx: tuple[int, int, int], audit_idx: list[int]
) -> dict[str, float]:
    train = _curve_frame(frame, anchor_idx)
    audit = _curve_frame(frame, audit_idx)
    prediction = np.clip(
        np.asarray(to_fit(train, audit), dtype=float), *VOLTAGE_CLIP_V
    )
    truth = audit["V_cell_V"].to_numpy(float)
    residual = prediction - truth
    rmse_mV = float(np.sqrt(np.mean(residual**2)) * 1e3)
    max_abs_mV = float(np.max(np.abs(residual)) * 1e3)
    return {
        "rmse_TOfit_mV": rmse_mV,
        "max_abs_error_TOfit_mV": max_abs_mV,
        "mean_error_TOfit_mV": float(np.mean(residual) * 1e3),
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    value = spearmanr(x, y).statistic
    if not np.isfinite(value):
        raise AssertionError("undefined within-curve candidate correlation")
    return float(value)


def _candidate_rows_for_support(
    frame: pd.DataFrame,
    *,
    source: str,
    group: str,
    config: str,
    analysis: str,
    fold: str,
    menu_idx: list[int],
    audit_idx: list[int],
) -> pd.DataFrame:
    if set(menu_idx) & set(audit_idx):
        raise AssertionError(f"anchor menu and audit overlap: {config}|{fold}")
    if sorted(menu_idx + audit_idx) != list(range(len(frame))):
        raise AssertionError(f"menu and audit do not partition curve: {config}|{fold}")
    if len(menu_idx) < MIN_MENU_SIZE:
        raise ValueError("candidate menu cannot support comparative K=3 screening")
    if not audit_idx:
        raise ValueError("audit set is empty")

    J = frame["J_Acm2"].to_numpy(float)
    records: list[dict[str, object]] = []
    for anchor_idx in itertools.combinations(menu_idx, K_ANCHOR):
        geometry = _geometry(J[list(anchor_idx)], J[audit_idx])
        if geometry["design_rank"] != K_ANCHOR:
            raise AssertionError(f"rank-deficient K3 design: {config}|{anchor_idx}")
        score = _score_tofit(frame, anchor_idx, audit_idx)
        records.append(
            {
                "analysis": analysis,
                "fold": fold,
                "source": source,
                "group": group,
                "config": config,
                "n_curve_points": int(len(frame)),
                "n_menu_points": int(len(menu_idx)),
                "n_audit_points": int(len(audit_idx)),
                "anchor_idx": _stable_list(anchor_idx),
                "audit_idx": _stable_list(audit_idx),
                "J_anchor_Acm2": _stable_list(J[list(anchor_idx)]),
                "J_audit_Acm2": _stable_list(J[audit_idx]),
                "design_id": _design_id(config, fold, anchor_idx, audit_idx),
                **geometry,
                **score,
            }
        )

    candidates = pd.DataFrame(records).sort_values(
        ["G_pred", "anchor_idx"], kind="mergesort"
    )
    candidates = candidates.reset_index(drop=True)
    n_candidates = len(candidates)
    quartile_n = int(math.ceil(LOW_HIGH_FRACTION * n_candidates))
    if quartile_n < 1 or 2 * quartile_n > n_candidates:
        raise AssertionError("invalid low/high quartile size")

    candidates["n_candidates_in_fold"] = n_candidates
    candidates["G_order"] = np.arange(1, n_candidates + 1, dtype=int)
    candidates["G_fractional_rank"] = (
        candidates["G_order"].to_numpy(float) - 0.5
    ) / n_candidates
    candidates["G_screening_stratum"] = "middle"
    candidates.loc[
        candidates.index[:quartile_n], "G_screening_stratum"
    ] = "low_G_quartile"
    candidates.loc[
        candidates.index[-quartile_n:], "G_screening_stratum"
    ] = "high_G_quartile"
    candidates["is_min_G"] = False
    candidates["is_max_G"] = False
    candidates.loc[candidates.index[0], "is_min_G"] = True
    candidates.loc[candidates.index[-1], "is_max_G"] = True
    candidates["quartile_candidate_count"] = quartile_n
    return candidates


def _fold_summary(candidates: pd.DataFrame) -> dict[str, object]:
    candidates = candidates.sort_values(["G_order", "anchor_idx"])
    low = candidates.loc[
        candidates["G_screening_stratum"] == "low_G_quartile"
    ]
    high = candidates.loc[
        candidates["G_screening_stratum"] == "high_G_quartile"
    ]
    all_error = candidates["rmse_TOfit_mV"].to_numpy(float)
    low_error = low["rmse_TOfit_mV"].to_numpy(float)
    high_error = high["rmse_TOfit_mV"].to_numpy(float)
    min_row = candidates.loc[candidates["is_min_G"]].iloc[0]
    max_row = candidates.loc[candidates["is_max_G"]].iloc[0]
    return {
        "n_candidates": int(len(candidates)),
        "n_low_G_quartile": int(len(low)),
        "n_high_G_quartile": int(len(high)),
        "rho_G_rmse": _spearman(
            candidates["G_pred"].to_numpy(float), all_error
        ),
        "low_G_quartile_median_rmse_mV": float(np.median(low_error)),
        "all_candidate_median_rmse_mV": float(np.median(all_error)),
        "high_G_quartile_median_rmse_mV": float(np.median(high_error)),
        "low_G_quartile_policy_rms_mV": float(
            np.sqrt(np.mean(low_error**2))
        ),
        "uniform_policy_rms_mV": float(np.sqrt(np.mean(all_error**2))),
        "high_G_quartile_policy_rms_mV": float(
            np.sqrt(np.mean(high_error**2))
        ),
        "min_G_rmse_mV": float(min_row["rmse_TOfit_mV"]),
        "max_G_rmse_mV": float(max_row["rmse_TOfit_mV"]),
        "min_G": float(min_row["G_pred"]),
        "max_G": float(max_row["G_pred"]),
        "min_G_anchor_idx": str(min_row["anchor_idx"]),
        "max_G_anchor_idx": str(max_row["anchor_idx"]),
        "low_vs_all_median_benefit_mV": float(
            np.median(all_error) - np.median(low_error)
        ),
        "low_vs_high_median_benefit_mV": float(
            np.median(high_error) - np.median(low_error)
        ),
        "low_policy_vs_uniform_policy_benefit_mV": float(
            np.sqrt(np.mean(all_error**2))
            - np.sqrt(np.mean(low_error**2))
        ),
    }


def _load_primary_curves() -> tuple[pd.DataFrame, list[str]]:
    manifest = json.loads(SPLITS.read_text(encoding="utf-8"))
    random_rows = [row for row in manifest if row["regime"] == "random_K3"]
    configs = sorted({str(row["config"]) for row in random_rows})
    if len(configs) != 23:
        raise AssertionError(f"expected 23 T1 curves, found {len(configs)}")
    random_counts = pd.Series([str(row["config"]) for row in random_rows]).value_counts()
    if len(random_rows) != 184 or not (random_counts == 8).all():
        raise AssertionError("frozen random-K3 roster is not 23 curves x 8 designs")

    curves = load_all_sources()
    curves = curves.loc[curves["config"].astype(str).isin(configs)].copy()
    missing = sorted(set(configs) - set(curves["config"].astype(str)))
    if missing:
        raise AssertionError(f"manifest curves missing from loader: {missing}")
    if curves["source"].nunique() != 3:
        raise AssertionError("T1 roster must contain three measured sources")
    groups = curves[["source", "curve_group"]].drop_duplicates()
    if len(groups) != 18:
        raise AssertionError(f"expected 18 T1 groups, found {len(groups)}")
    return curves, configs


def _primary_analysis(
    curves: pd.DataFrame, configs: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    candidate_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    curve_registry: list[dict[str, object]] = []

    for config in configs:
        frame = (
            curves.loc[curves["config"].astype(str) == config]
            .sort_values("J_Acm2")
            .reset_index(drop=True)
        )
        if frame.empty:
            raise AssertionError(f"empty curve: {config}")
        if frame["J_Acm2"].duplicated().any():
            raise AssertionError(f"duplicate current within curve: {config}")
        if np.any(frame["J_Acm2"].to_numpy(float) <= 0):
            raise AssertionError(f"non-positive current: {config}")
        source = str(frame["source"].iloc[0])
        group = str(frame["curve_group"].iloc[0])
        n_points = int(len(frame))

        fold_specs: dict[str, dict[str, list[int]]] = {}
        eligible = True
        reasons: list[str] = []
        for fold, start in PRIMARY_FOLDS.items():
            menu_idx = list(range(start, n_points, 2))
            audit_idx = [idx for idx in range(n_points) if idx not in menu_idx]
            fold_specs[fold] = {
                "menu_idx": menu_idx,
                "audit_idx": audit_idx,
            }
            if len(menu_idx) < MIN_MENU_SIZE:
                eligible = False
                reasons.append(
                    f"{fold} menu has {len(menu_idx)} points; "
                    f"at least {MIN_MENU_SIZE} required"
                )

        curve_registry.append(
            {
                "source": source,
                "group": group,
                "config": config,
                "n_curve_points": n_points,
                "eligible": bool(eligible),
                "eligibility_reason": "" if eligible else "; ".join(reasons),
                "even_menu_idx": _stable_list(
                    fold_specs["even_menu_odd_audit"]["menu_idx"]
                ),
                "even_audit_idx": _stable_list(
                    fold_specs["even_menu_odd_audit"]["audit_idx"]
                ),
                "odd_menu_idx": _stable_list(
                    fold_specs["odd_menu_even_audit"]["menu_idx"]
                ),
                "odd_audit_idx": _stable_list(
                    fold_specs["odd_menu_even_audit"]["audit_idx"]
                ),
            }
        )
        if not eligible:
            exclusions.append(curve_registry[-1].copy())
            continue

        for fold, spec in fold_specs.items():
            candidates = _candidate_rows_for_support(
                frame,
                source=source,
                group=group,
                config=config,
                analysis="primary_complementary_parity",
                fold=fold,
                menu_idx=spec["menu_idx"],
                audit_idx=spec["audit_idx"],
            )
            candidate_frames.append(candidates)
            fold_summaries.append(
                {
                    "source": source,
                    "group": group,
                    "config": config,
                    "n_curve_points": n_points,
                    "point_count_parity": "even" if n_points % 2 == 0 else "odd",
                    "fold": fold,
                    "menu_idx": _stable_list(spec["menu_idx"]),
                    "audit_idx": _stable_list(spec["audit_idx"]),
                    **_fold_summary(candidates),
                }
            )

    per_candidate = pd.concat(candidate_frames, ignore_index=True)
    fold_df = pd.DataFrame(fold_summaries)
    registry_df = pd.DataFrame(curve_registry)

    if per_candidate["design_id"].duplicated().any():
        raise AssertionError("primary design_id is not unique")
    if len(per_candidate) != 1124:
        raise AssertionError(
            f"expected 1124 complementary-fold candidates, found {len(per_candidate)}"
        )
    if len(fold_df) != 44:
        raise AssertionError("expected 22 curves x 2 complementary folds")
    if len(exclusions) != 1:
        raise AssertionError("expected one grid-ineligible short curve")

    combine_columns = [
        "rho_G_rmse",
        "low_G_quartile_median_rmse_mV",
        "all_candidate_median_rmse_mV",
        "high_G_quartile_median_rmse_mV",
        "low_G_quartile_policy_rms_mV",
        "uniform_policy_rms_mV",
        "high_G_quartile_policy_rms_mV",
        "min_G_rmse_mV",
        "max_G_rmse_mV",
        "min_G",
        "max_G",
        "low_vs_all_median_benefit_mV",
        "low_vs_high_median_benefit_mV",
        "low_policy_vs_uniform_policy_benefit_mV",
    ]
    combined = (
        fold_df.groupby(
            ["source", "group", "config", "n_curve_points", "point_count_parity"],
            sort=True,
        )[combine_columns]
        .median()
        .reset_index()
    )
    counts = (
        fold_df.groupby(["source", "group", "config"], sort=True)
        .agg(
            n_complementary_folds=("fold", "nunique"),
            n_candidates_total=("n_candidates", "sum"),
            n_candidates_even_menu=(
                "n_candidates",
                lambda values: int(values.iloc[0]),
            ),
            n_candidates_odd_menu=(
                "n_candidates",
                lambda values: int(values.iloc[-1]),
            ),
        )
        .reset_index()
    )
    # The fold sort order is explicit here rather than relying on lexical order.
    pivot_counts = fold_df.pivot_table(
        index=["source", "group", "config"],
        columns="fold",
        values="n_candidates",
        aggfunc="first",
    ).reset_index()
    counts = counts.drop(
        columns=["n_candidates_even_menu", "n_candidates_odd_menu"]
    ).merge(pivot_counts, on=["source", "group", "config"], validate="one_to_one")
    counts = counts.rename(
        columns={
            "even_menu_odd_audit": "n_candidates_even_menu",
            "odd_menu_even_audit": "n_candidates_odd_menu",
        }
    )
    combined = combined.merge(
        counts, on=["source", "group", "config"], validate="one_to_one"
    )
    fold_wide = fold_df.pivot_table(
        index=["source", "group", "config"],
        columns="fold",
        values=[
            "rho_G_rmse",
            "low_G_quartile_median_rmse_mV",
            "all_candidate_median_rmse_mV",
            "high_G_quartile_median_rmse_mV",
            "low_G_quartile_policy_rms_mV",
            "uniform_policy_rms_mV",
            "min_G_rmse_mV",
            "menu_idx",
            "audit_idx",
        ],
        aggfunc="first",
    )
    fold_wide.columns = [
        f"{fold}__{metric}" for metric, fold in fold_wide.columns
    ]
    fold_wide = fold_wide.reset_index()
    combined = combined.merge(
        fold_wide, on=["source", "group", "config"], validate="one_to_one"
    )
    combined["eligible"] = True
    combined["eligibility_reason"] = ""

    excluded_frame = registry_df.loc[~registry_df["eligible"]].copy()
    for column in combined.columns:
        if column not in excluded_frame.columns:
            excluded_frame[column] = np.nan
    excluded_frame["point_count_parity"] = excluded_frame[
        "n_curve_points"
    ].map(lambda value: "even" if int(value) % 2 == 0 else "odd")
    per_curve = pd.concat(
        [combined, excluded_frame[combined.columns]], ignore_index=True
    ).sort_values(["source", "group", "config"])

    numeric_group_columns = combine_columns
    eligible_curves = per_curve.loc[per_curve["eligible"]].copy()
    group_numeric = (
        eligible_curves.groupby(["source", "group"], sort=True)[
            numeric_group_columns
        ]
        .median()
        .reset_index()
    )
    group_counts = (
        per_curve.groupby(["source", "group"], sort=True)
        .agg(
            n_curves_total=("config", "nunique"),
            n_curves_eligible=("eligible", "sum"),
            configs=("config", lambda values: "|".join(sorted(map(str, values)))),
        )
        .reset_index()
    )
    per_group = group_counts.merge(
        group_numeric, on=["source", "group"], how="left", validate="one_to_one"
    )
    per_group["eligible"] = per_group["n_curves_eligible"] > 0
    per_group["eligibility_reason"] = np.where(
        per_group["eligible"],
        "",
        "no curve has at least four candidate-menu currents in both folds",
    )
    per_group = per_group.sort_values(["source", "group"]).reset_index(drop=True)

    eligible_groups = per_group.loc[per_group["eligible"]].copy()
    if len(eligible_curves) != 22 or len(eligible_groups) != 17:
        raise AssertionError("unexpected primary curve/group eligibility")
    if eligible_groups["source"].nunique() != 3:
        raise AssertionError("eligible groups do not retain all three sources")

    context = {
        "fold_df": fold_df,
        "eligible_curves": eligible_curves,
        "eligible_groups": eligible_groups,
        "registry_df": registry_df,
        "exclusions": exclusions,
    }
    return per_candidate, per_curve, per_group, context


def _paired_group_summary(
    groups: pd.DataFrame,
    low_column: str,
    comparator_column: str,
    *,
    low_label: str,
    comparator_label: str,
) -> dict[str, object]:
    finite = groups.dropna(subset=[low_column, comparator_column]).copy()
    low = finite[low_column].to_numpy(float)
    comparator = finite[comparator_column].to_numpy(float)
    benefit = comparator - low
    ratio = comparator / np.where(low > 0, low, np.nan)
    try:
        p_value = float(wilcoxon(benefit).pvalue)
    except ValueError:
        p_value = None
    return {
        "contrast": f"{comparator_label} minus {low_label}; positive favours {low_label}",
        "n_groups": int(len(finite)),
        f"{low_label}_group_median_mV": float(np.median(low)),
        f"{comparator_label}_group_median_mV": float(np.median(comparator)),
        "paired_group_median_benefit_mV": float(np.median(benefit)),
        "paired_group_mean_benefit_mV": float(np.mean(benefit)),
        "paired_group_median_ratio": float(np.nanmedian(ratio)),
        "direction": {
            "positive": int(np.sum(benefit > 0)),
            "zero": int(np.sum(benefit == 0)),
            "negative": int(np.sum(benefit < 0)),
        },
        "paired_wilcoxon_p_descriptive": p_value,
        "inference_note": (
            "configuration-group paired diagnostic conditional on the observed "
            "group representation; candidate rows and complementary folds are "
            "not treated as independent observations"
        ),
    }


def _source_summary(groups: pd.DataFrame) -> dict[str, object]:
    output: dict[str, object] = {}
    for source, frame in groups.groupby("source", sort=True):
        low_all = (
            frame["all_candidate_median_rmse_mV"]
            - frame["low_G_quartile_median_rmse_mV"]
        )
        low_high = (
            frame["high_G_quartile_median_rmse_mV"]
            - frame["low_G_quartile_median_rmse_mV"]
        )
        output[str(source)] = {
            "n_groups": int(len(frame)),
            "group_equal_mean_rho": float(frame["rho_G_rmse"].mean()),
            "low_G_better_than_all_candidate_median": int(np.sum(low_all > 0)),
            "low_G_better_than_high_G": int(np.sum(low_high > 0)),
            "paired_median_low_vs_all_benefit_mV": float(np.median(low_all)),
            "paired_median_low_vs_high_benefit_mV": float(np.median(low_high)),
        }
    return output


def _source_stratified_bootstrap(
    groups: pd.DataFrame,
    value_column: str,
    *,
    reducer: str,
    seed_offset: int,
) -> dict[str, object]:
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    by_source = [
        frame[value_column].to_numpy(float)
        for _, frame in groups.groupby("source", sort=True)
    ]
    sampled_blocks = [
        values[
            rng.integers(0, len(values), size=(N_BOOTSTRAPS, len(values)))
        ]
        for values in by_source
    ]
    sampled = np.concatenate(sampled_blocks, axis=1)
    if reducer == "mean":
        values = sampled.mean(axis=1)
    elif reducer == "median":
        values = np.median(sampled, axis=1)
    else:
        raise ValueError(f"unknown bootstrap reducer: {reducer}")
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {
        "method": (
            "source-stratified configuration-group bootstrap; descriptive "
            "heterogeneity interval, not a new-source guarantee"
        ),
        "seed": BOOTSTRAP_SEED + seed_offset,
        "n_bootstraps": N_BOOTSTRAPS,
        "interval_95": [float(lower), float(upper)],
        "bootstrap_median": float(np.median(values)),
    }


def _fold_group_summaries(fold_df: pd.DataFrame) -> dict[str, object]:
    output: dict[str, object] = {}
    columns = [
        "rho_G_rmse",
        "low_G_quartile_median_rmse_mV",
        "all_candidate_median_rmse_mV",
        "high_G_quartile_median_rmse_mV",
        "low_G_quartile_policy_rms_mV",
        "uniform_policy_rms_mV",
        "min_G_rmse_mV",
    ]
    for fold, frame in fold_df.groupby("fold", sort=True):
        group = (
            frame.groupby(["source", "group"], sort=True)[columns]
            .median()
            .reset_index()
        )
        output[str(fold)] = {
            "n_candidates": int(frame["n_candidates"].sum()),
            "n_curves": int(frame["config"].nunique()),
            "n_groups": int(len(group)),
            "group_equal_mean_rho": float(group["rho_G_rmse"].mean()),
            "curve_positive_rho": int(np.sum(frame["rho_G_rmse"] > 0)),
            "group_positive_rho": int(np.sum(group["rho_G_rmse"] > 0)),
            "low_vs_all": _paired_group_summary(
                group,
                "low_G_quartile_median_rmse_mV",
                "all_candidate_median_rmse_mV",
                low_label="low_G_quartile",
                comparator_label="all_candidate",
            ),
            "low_vs_high": _paired_group_summary(
                group,
                "low_G_quartile_median_rmse_mV",
                "high_G_quartile_median_rmse_mV",
                low_label="low_G_quartile",
                comparator_label="high_G_quartile",
            ),
            "min_G_vs_all_candidate": _paired_group_summary(
                group,
                "min_G_rmse_mV",
                "all_candidate_median_rmse_mV",
                low_label="exact_min_G",
                comparator_label="all_candidate",
            ),
        }
    return output


def _point_count_parity_summary(fold_df: pd.DataFrame) -> dict[str, object]:
    output: dict[str, object] = {}
    for parity, frame in fold_df.groupby("point_count_parity", sort=True):
        benefit = (
            frame["high_G_quartile_median_rmse_mV"]
            - frame["low_G_quartile_median_rmse_mV"]
        )
        output[str(parity)] = {
            "analysis_unit": "curve-fold cells; descriptive only",
            "n_curve_fold_cells": int(len(frame)),
            "n_curves": int(frame["config"].nunique()),
            "mean_rho": float(frame["rho_G_rmse"].mean()),
            "positive_rho": int(np.sum(frame["rho_G_rmse"] > 0)),
            "low_G_better_than_high_G": int(np.sum(benefit > 0)),
            "paired_median_low_vs_high_benefit_mV": float(np.median(benefit)),
        }
    return output


def _unique_rank_indices(
    n_points: int, quantiles: Iterable[float], blocked: Iterable[int] = ()
) -> list[int]:
    selected: list[int] = []
    blocked_set = {int(value) for value in blocked}
    for quantile in quantiles:
        centre = int(round(float(quantile) * (n_points - 1)))
        chosen: int | None = None
        for distance in range(n_points):
            options = (
                [centre]
                if distance == 0
                else [centre - distance, centre + distance]
            )
            for index in options:
                if (
                    0 <= index < n_points
                    and index not in selected
                    and index not in blocked_set
                ):
                    chosen = index
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError("cannot allocate unique rank-based audit indices")
        selected.append(chosen)
    return sorted(selected)


def _support_interior_three(n_points: int) -> list[int]:
    return _unique_rank_indices(n_points, (0.25, 0.50, 0.75))


def _support_mid_two(n_points: int) -> list[int]:
    return _unique_rank_indices(n_points, (0.40, 0.70))


def _support_mid_plus_top_two(n_points: int) -> list[int]:
    top = [n_points - 2, n_points - 1]
    middle: list[int] = []
    for quantile in (0.40, 0.70):
        index = int(round(quantile * (n_points - 1)))
        while index in top or index in middle:
            index -= 1
        if index < 0:
            raise ValueError("cannot allocate middle audit indices")
        middle.append(index)
    return sorted(middle + top)


def _support_canonical_compatible(n_points: int) -> list[int]:
    canonical = [0, 1, n_points - 1]
    high = [n_points - 3, n_points - 2]
    middle: list[int] = []
    for quantile in (0.40, 0.70):
        index = int(round(quantile * (n_points - 1)))
        while index in canonical or index in high or index in middle:
            index -= 1
        if index < 0:
            raise ValueError("cannot allocate canonical-compatible audit indices")
        middle.append(index)
    return sorted(middle + high)


def _support_single_median(n_points: int) -> list[int]:
    return _unique_rank_indices(n_points, (0.50,))


def _fixed_support_sensitivity(
    curves: pd.DataFrame,
    configs: list[str],
    *,
    name: str,
    support_fn: Callable[[int], list[int]],
    include_comparator: str | None = None,
) -> dict[str, object]:
    curve_rows: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    for config in configs:
        frame = (
            curves.loc[curves["config"].astype(str) == config]
            .sort_values("J_Acm2")
            .reset_index(drop=True)
        )
        source = str(frame["source"].iloc[0])
        group = str(frame["curve_group"].iloc[0])
        n_points = len(frame)
        try:
            audit_idx = support_fn(n_points)
        except ValueError as error:
            exclusions.append(
                {
                    "source": source,
                    "group": group,
                    "config": config,
                    "n_curve_points": int(n_points),
                    "audit_idx": [],
                    "menu_idx": list(range(n_points)),
                    "reason": f"fixed-support construction unavailable: {error}",
                }
            )
            continue
        menu_idx = [index for index in range(n_points) if index not in audit_idx]
        if len(menu_idx) < MIN_MENU_SIZE:
            exclusions.append(
                {
                    "source": source,
                    "group": group,
                    "config": config,
                    "n_curve_points": int(n_points),
                    "audit_idx": audit_idx,
                    "menu_idx": menu_idx,
                    "reason": (
                        f"menu has {len(menu_idx)} points; "
                        f"at least {MIN_MENU_SIZE} required"
                    ),
                }
            )
            continue
        candidates = _candidate_rows_for_support(
            frame,
            source=source,
            group=group,
            config=config,
            analysis=f"sensitivity_{name}",
            fold=name,
            menu_idx=menu_idx,
            audit_idx=audit_idx,
        )
        summary = _fold_summary(candidates)
        row: dict[str, object] = {
            "source": source,
            "group": group,
            "config": config,
            "n_curve_points": int(n_points),
            "audit_idx": _stable_list(audit_idx),
            "menu_idx": _stable_list(menu_idx),
            **summary,
        }
        if include_comparator is not None:
            if include_comparator == "eligible_span":
                comparator_idx = (menu_idx[0], menu_idx[1], menu_idx[-1])
            elif include_comparator == "canonical":
                comparator_idx = (0, 1, n_points - 1)
            else:
                raise ValueError(f"unknown comparator: {include_comparator}")
            match = candidates.loc[
                candidates["anchor_idx"] == _stable_list(comparator_idx)
            ]
            if len(match) != 1:
                raise AssertionError(
                    f"comparator is not one eligible candidate: {config}|{name}"
                )
            row[f"{include_comparator}_rmse_mV"] = float(
                match["rmse_TOfit_mV"].iloc[0]
            )
        curve_rows.append(row)

    curve_df = pd.DataFrame(curve_rows)
    numeric = [
        "rho_G_rmse",
        "low_G_quartile_median_rmse_mV",
        "all_candidate_median_rmse_mV",
        "high_G_quartile_median_rmse_mV",
        "low_G_quartile_policy_rms_mV",
        "uniform_policy_rms_mV",
        "high_G_quartile_policy_rms_mV",
        "min_G_rmse_mV",
        "max_G_rmse_mV",
    ]
    if include_comparator is not None:
        numeric.append(f"{include_comparator}_rmse_mV")
    group_df = (
        curve_df.groupby(["source", "group"], sort=True)[numeric]
        .median()
        .reset_index()
    )
    low_vs_all = _paired_group_summary(
        group_df,
        "min_G_rmse_mV",
        "all_candidate_median_rmse_mV",
        low_label="min_G",
        comparator_label="uniform_candidate_median",
    )
    low_vs_high = _paired_group_summary(
        group_df,
        "min_G_rmse_mV",
        "max_G_rmse_mV",
        low_label="min_G",
        comparator_label="max_G",
    )
    result: dict[str, object] = {
        "name": name,
        "n_curves": int(curve_df["config"].nunique()),
        "n_groups": int(len(group_df)),
        "n_sources": int(group_df["source"].nunique()),
        "excluded": exclusions,
        "group_equal_mean_rho": float(group_df["rho_G_rmse"].mean()),
        "curve_positive_rho": int(np.sum(curve_df["rho_G_rmse"] > 0)),
        "group_positive_rho": int(np.sum(group_df["rho_G_rmse"] > 0)),
        "low_vs_uniform_candidate_median": low_vs_all,
        "low_vs_high_G": low_vs_high,
        "by_source": _source_summary(
            group_df[
                [
                    "source",
                    "group",
                    "rho_G_rmse",
                    "min_G_rmse_mV",
                    "all_candidate_median_rmse_mV",
                    "max_G_rmse_mV",
                ]
            ].rename(
                columns={
                    "min_G_rmse_mV": "low_G_quartile_median_rmse_mV",
                    "max_G_rmse_mV": "high_G_quartile_median_rmse_mV",
                }
            )
        ),
    }
    if include_comparator is not None:
        result[f"min_G_vs_{include_comparator}"] = _paired_group_summary(
            group_df,
            "min_G_rmse_mV",
            f"{include_comparator}_rmse_mV",
            low_label="min_G",
            comparator_label=include_comparator,
        )
    if name == "single_median_all_curves":
        short = group_df.loc[group_df["group"].astype(str).str.contains("Ir_TiN")]
        if len(short) == 1:
            curve_short = curve_df.loc[
                curve_df["group"].astype(str).str.contains("Ir_TiN")
            ].iloc[0]
            result["short_curve_diagnostic"] = {
                "source": str(curve_short["source"]),
                "group": str(curve_short["group"]),
                "config": str(curve_short["config"]),
                "n_curve_points": int(curve_short["n_curve_points"]),
                "audit_idx": str(curve_short["audit_idx"]),
                "min_G_rmse_mV": float(curve_short["min_G_rmse_mV"]),
                "uniform_candidate_median_rmse_mV": float(
                    curve_short["all_candidate_median_rmse_mV"]
                ),
                "rho_G_rmse": float(curve_short["rho_G_rmse"]),
                "interpretation": (
                    "single-target sensitivity is not a multi-current "
                    "fixed-support selection test and does not support a "
                    "universal screening claim"
                ),
            }
    return result


def _strict_json_value(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def build() -> dict[str, object]:
    curves, configs = _load_primary_curves()
    per_candidate, per_curve, per_group, context = _primary_analysis(curves, configs)
    fold_df: pd.DataFrame = context["fold_df"]  # type: ignore[assignment]
    eligible_curves: pd.DataFrame = context["eligible_curves"]  # type: ignore[assignment]
    eligible_groups: pd.DataFrame = context["eligible_groups"]  # type: ignore[assignment]

    finite_candidate_columns = [
        "G_pred",
        "G_pred_centered_check",
        "G_invariance_relative_error",
        "rmse_TOfit_mV",
        "max_abs_error_TOfit_mV",
        "mean_error_TOfit_mV",
    ]
    if not np.isfinite(
        per_candidate[finite_candidate_columns].to_numpy(float)
    ).all():
        raise AssertionError("non-finite primary candidate result")
    maximum_invariance_error = float(
        per_candidate["G_invariance_relative_error"].max()
    )
    if maximum_invariance_error >= 1e-10:
        raise AssertionError("G basis-invariance check failed")

    rho_groups = eligible_groups["rho_G_rmse"].to_numpy(float)
    rho_curves = eligible_curves["rho_G_rmse"].to_numpy(float)
    primary_results = {
        "geometry_error_association": {
            "estimand": (
                "mean of within-curve Spearman correlations after median "
                "collapse across complementary folds and replicate curves; "
                "17 configuration groups equally weighted"
            ),
            "group_equal_mean_rho": float(np.mean(rho_groups)),
            "group_median_rho": float(np.median(rho_groups)),
            "curve_positive_consistency": {
                "positive": int(np.sum(rho_curves > 0)),
                "zero": int(np.sum(rho_curves == 0)),
                "negative": int(np.sum(rho_curves < 0)),
                "total": int(len(rho_curves)),
            },
            "group_positive_consistency": {
                "positive": int(np.sum(rho_groups > 0)),
                "zero": int(np.sum(rho_groups == 0)),
                "negative": int(np.sum(rho_groups < 0)),
                "total": int(len(rho_groups)),
            },
            "source_stratified_group_bootstrap": _source_stratified_bootstrap(
                eligible_groups,
                "rho_G_rmse",
                reducer="mean",
                seed_offset=0,
            ),
        },
        "low_G_screening_vs_all_candidates": _paired_group_summary(
            eligible_groups,
            "low_G_quartile_median_rmse_mV",
            "all_candidate_median_rmse_mV",
            low_label="low_G_quartile",
            comparator_label="all_candidate",
        ),
        "low_G_screening_vs_high_G": _paired_group_summary(
            eligible_groups,
            "low_G_quartile_median_rmse_mV",
            "high_G_quartile_median_rmse_mV",
            low_label="low_G_quartile",
            comparator_label="high_G_quartile",
        ),
        "low_G_policy_vs_uniform_policy": _paired_group_summary(
            eligible_groups,
            "low_G_quartile_policy_rms_mV",
            "uniform_policy_rms_mV",
            low_label="low_G_quartile_policy_RMS",
            comparator_label="uniform_candidate_policy_RMS",
        ),
        "low_G_policy_vs_high_G_policy": _paired_group_summary(
            eligible_groups,
            "low_G_quartile_policy_rms_mV",
            "high_G_quartile_policy_rms_mV",
            low_label="low_G_quartile_policy_RMS",
            comparator_label="high_G_quartile_policy_RMS",
        ),
        "exact_minimum_G_diagnostic": {
            **_paired_group_summary(
                eligible_groups,
                "min_G_rmse_mV",
                "all_candidate_median_rmse_mV",
                low_label="exact_min_G",
                comparator_label="all_candidate",
            ),
            "claim_status": (
                "diagnostic only; exact-minimum optimality is not claimed "
                "because G excludes model discrepancy and the single-fold "
                "contrast is partition-sensitive"
            ),
        },
        "by_source": _source_summary(eligible_groups),
        "by_complementary_fold": _fold_group_summaries(fold_df),
        "point_count_parity": _point_count_parity_summary(fold_df),
    }
    bootstrap_frame = eligible_groups.copy()
    bootstrap_frame["low_vs_all_benefit_mV"] = (
        bootstrap_frame["all_candidate_median_rmse_mV"]
        - bootstrap_frame["low_G_quartile_median_rmse_mV"]
    )
    bootstrap_frame["low_vs_high_benefit_mV"] = (
        bootstrap_frame["high_G_quartile_median_rmse_mV"]
        - bootstrap_frame["low_G_quartile_median_rmse_mV"]
    )
    primary_results[
        "low_G_screening_vs_all_candidates"
    ]["source_stratified_group_bootstrap"] = _source_stratified_bootstrap(
        bootstrap_frame,
        "low_vs_all_benefit_mV",
        reducer="median",
        seed_offset=1,
    )
    primary_results[
        "low_G_screening_vs_high_G"
    ]["source_stratified_group_bootstrap"] = _source_stratified_bootstrap(
        bootstrap_frame,
        "low_vs_high_benefit_mV",
        reducer="median",
        seed_offset=2,
    )

    sensitivities = {
        "interior_three_quantiles": _fixed_support_sensitivity(
            curves,
            configs,
            name="interior_three_quantiles",
            support_fn=_support_interior_three,
            include_comparator="canonical",
        ),
        "mid_two_quantiles": _fixed_support_sensitivity(
            curves,
            configs,
            name="mid_two_quantiles",
            support_fn=_support_mid_two,
            include_comparator="canonical",
        ),
        "mid_plus_top_two": _fixed_support_sensitivity(
            curves,
            configs,
            name="mid_plus_top_two",
            support_fn=_support_mid_plus_top_two,
            include_comparator="eligible_span",
        ),
        "canonical_compatible_four": _fixed_support_sensitivity(
            curves,
            configs,
            name="canonical_compatible_four",
            support_fn=_support_canonical_compatible,
            include_comparator="canonical",
        ),
        "single_median_all_curves": _fixed_support_sensitivity(
            curves,
            configs,
            name="single_median_all_curves",
            support_fn=_support_single_median,
            include_comparator="canonical",
        ),
    }

    OUT_CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    per_candidate.to_csv(
        OUT_CANDIDATE,
        index=False,
        float_format="%.15g",
        lineterminator="\n",
    )
    per_curve.to_csv(
        OUT_CURVE,
        index=False,
        float_format="%.15g",
        lineterminator="\n",
    )
    per_group.to_csv(
        OUT_GROUP,
        index=False,
        float_format="%.15g",
        lineterminator="\n",
    )

    inputs = [
        SPLITS,
        ROOT / "src" / "calibration" / "loso_test.py",
        ROOT / "src" / "calibration" / "v5_comparison_models.py",
        ROOT / "src" / "calibration" / "oedi_preprocessing.py",
        OEDI_WORKBOOK,
        UCT_JSON,
        CHARLES_JSON,
    ]
    missing_inputs = [str(path) for path in inputs if not path.exists()]
    if missing_inputs:
        raise FileNotFoundError(f"provenance inputs missing: {missing_inputs}")

    summary: dict[str, object] = {
        "analysis": {
            "name": "fixed-support current-only screening of K3 anchor candidates",
            "scientific_status": (
                "retrospective measured-curve analysis with outcome-blind "
                "support partition and candidate classification"
            ),
            "primary_question": (
                "whether G_pred can screen candidate anchor sets for a specified "
                "fixed prediction support"
            ),
            "claim_ceiling": [
                "supports retrospective candidate screening on grid-eligible measured curves",
                "does not establish a causal placement effect",
                "does not establish exact-minimum-G optimality",
                "does not establish a prospective guarantee for an unseen source or stack",
            ],
        },
        "design": {
            "K": K_ANCHOR,
            "model": "TO-Fit: V = E + B log10(J) + R J; ordinary least squares",
            "prediction_clip_V": list(VOLTAGE_CLIP_V),
            "geometry": (
                "G_pred = sqrt(mean_j ||x_j X_anchor^+||_2^2), "
                "x=[1,log10(J/1 A cm^-2),J]"
            ),
            "primary_support": (
                "two complementary folds on each ordered current grid: even "
                "ranks as candidate menu with odd ranks fixed for audit, and "
                "odd ranks as candidate menu with even ranks fixed for audit"
            ),
            "candidate_enumeration": "all K3 combinations in each fold menu",
            "screening_rule": (
                "lowest and highest ceil(25% of candidates) after sorting by "
                "G_pred; ties resolved by anchor-index lexicographic order"
            ),
            "outcome_separation": (
                "current locations determine eligibility, folds, G_pred and "
                "screening strata; voltages are accessed only for subsequent "
                "TO-Fit fitting and audit scoring"
            ),
            "aggregation": (
                "candidate summaries within curve-fold; complementary-fold "
                "median within curve; replicate-curve median within "
                "configuration group; 17 groups equally weighted"
            ),
            "eligibility": (
                "both complementary folds require at least four candidate-menu "
                "currents, so more than one K3 candidate is available"
            ),
        },
        "population": {
            "roster": "random-K3 T1 configurations in results/splits_manifest.json",
            "all": {
                "curves": 23,
                "configuration_groups": 18,
                "sources": 3,
            },
            "primary_eligible": {
                "candidate_designs": int(len(per_candidate)),
                "curve_fold_cells": int(len(fold_df)),
                "curves": int(eligible_curves["config"].nunique()),
                "configuration_groups": int(len(eligible_groups)),
                "sources": int(eligible_groups["source"].nunique()),
                "fold_candidate_counts": {
                    str(fold): int(frame["n_candidates"].sum())
                    for fold, frame in fold_df.groupby("fold", sort=True)
                },
            },
            "excluded": context["exclusions"],
        },
        "primary_results": primary_results,
        "support_sensitivities": sensitivities,
        "numerical_contracts": {
            "all_primary_designs_rank_three": bool(
                (per_candidate["design_rank"] == 3).all()
            ),
            "maximum_G_basis_invariance_relative_error": maximum_invariance_error,
            "all_G_basis_invariance_relative_error_below_1e-10": bool(
                maximum_invariance_error < 1e-10
            ),
            "candidate_rows_used_as_independent_inference_units": False,
            "folds_used_as_independent_inference_units": False,
            "randomness": {
                "candidate_enumeration": "exhaustive; no random seed",
                "bootstrap_seed_base": BOOTSTRAP_SEED,
                "n_bootstraps": N_BOOTSTRAPS,
            },
        },
        "provenance": {
            "inputs": {
                _relative(path): _sha256(path)
                for path in inputs
            },
            "generator": {
                "path": _relative(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "outputs": {
                _relative(path): _sha256(path)
                for path in [OUT_CANDIDATE, OUT_CURVE, OUT_GROUP]
            },
        },
    }
    summary = _strict_json_value(summary)  # type: ignore[assignment]
    OUT_JSON.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="build outputs and print the compact numerical contract",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    summary = build()
    if args.check:
        population = summary["population"]["primary_eligible"]
        result = summary["primary_results"]
        compact = {
            "population": population,
            "group_equal_mean_rho": result["geometry_error_association"][
                "group_equal_mean_rho"
            ],
            "low_vs_all": result["low_G_screening_vs_all_candidates"],
            "low_vs_high": result["low_G_screening_vs_high_G"],
            "G_invariance_max_relerr": summary["numerical_contracts"][
                "maximum_G_basis_invariance_relative_error"
            ],
        }
        print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
