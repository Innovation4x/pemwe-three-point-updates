"""Hierarchy-preserving anchor geometry versus held-out error analysis.

The fixed split manifest contains repeated random anchor designs from the same
polarization curve and, for five OEDI curve groups, replicate curves from the
same experimental group.  Treating all split rows as independent therefore
ignores the effective sampling hierarchy. This module keeps every stored row
for traceability but makes the scientific estimand explicitly hierarchical:

* the primary cohort is the eight ``random_K3`` designs within each of 23
  curves (canonical anchors are reported separately);
* a Spearman association is calculated within each curve;
* replicate-curve associations are collapsed by their median to 18 curve
  groups; and
* the primary estimate is the equal-weight mean of those 18 group estimates.

Post-hoc sensitivity calculations use a deterministic within-curve block
permutation and a source-stratified group bootstrap.  No p-value is calculated by treating the
184 random splits (or the 207 free-fit rows) as independent observations.
Each held-out set is the complement of its anchor set, so the analysis compares
anchor--complement pairs; it does not estimate a placement effect on one common
prediction set or establish a prospective screening rule.

The primary design-quality metric is the parameterization-invariant held-out
leverage

    G = sqrt(mean_j ||x_j X^+||_2^2),

where X is the anchor design and x_j is a held-out design row.  If anchor
voltage noise is independent and homoscedastic with standard deviation
``sigma_V``, ``G * sigma_V`` is the RMS standard uncertainty of the fitted mean
at held-out currents.  The RMS error against a *new noisy observation* also
contains its independent noise and is ``sqrt(1 + G**2) * sigma_V`` before any
model discrepancy.  Neither quantity is a measured noise floor.

Column-scaled condition numbers in the fixed physical basis
``[1, log10(J/J_ref), J]``, where ``J_ref = 1 A cm^-2``, are retained as
secondary diagnostics.  A centred-basis
condition number is reported as a parameterization sensitivity; unlike G,
condition number is not invariant to a nonsingular change of coefficient
basis.

No model is refitted. Held-out errors are joined from the stored rescoring
master.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from calibration.loso_test import load_all_sources  # noqa: E402

SPLITS = ROOT / "results" / "splits_manifest.json"
RESCORE = (
    ROOT
    / "analysis"
    / "gate1"
    / "gate11_rescoring_per_split.csv"
)
OUT_JSON = ROOT / "results" / "conditioning_error_binding.json"
OUT_SPLIT = ROOT / "results" / "conditioning_error_binding_per_split.csv"
OUT_CURVE = ROOT / "results" / "conditioning_error_binding_per_curve.csv"
OUT_GROUP = ROOT / "results" / "conditioning_error_binding_per_group.csv"

SIGMA_V_REF_MV = 5.0
SIGMA_V_GRID_MV = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
J_REF_A_CM2 = 1.0
PERMUTATION_SEED = 2026072301
BOOTSTRAP_SEED = 2026072302
N_PERMUTATIONS = 99_999
N_BOOTSTRAPS = 50_000

PRIMARY_METRIC = "G_pred"
METRICS = {
    "G_pred": {
        "label": "parameterization-invariant held-out leverage G",
        "direction": "larger is worse",
    },
    "kappa_fixed_scaled": {
        "label": (
            "condition number, column-scaled fixed "
            "[1, log10(J/J_ref), J] basis; J_ref=1 A cm^-2"
        ),
        "direction": "larger is worse",
    },
    "kappa_centered_scaled": {
        "label": "condition number, column-scaled anchor-centred basis",
        "direction": "larger is worse",
    },
    "negative_span_decades": {
        "label": "negative anchor log-current span (shorter span is worse)",
        "direction": "larger is worse",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_indices(values: Iterable[int]) -> str:
    """A stable, lossless CSV representation of manifest indices."""
    return json.dumps([int(value) for value in values], separators=(",", ":"))


def _split_id(regime: str, config: str, rep: int) -> str:
    """Stable unique ID without changing the fixed manifest."""
    return f"{regime}|{config}|rep={rep}"


def _design_identity(config: str, train_idx: list[int], test_idx: list[int]) -> str:
    """Hash the exact curve, anchor and test design independent of regime."""
    payload = json.dumps(
        {
            "config": config,
            "train_idx": [int(value) for value in train_idx],
            "test_idx": [int(value) for value in test_idx],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _scaled_singular_metrics(X: np.ndarray) -> tuple[float, float]:
    scale = np.linalg.norm(X, axis=0)
    scale[scale == 0.0] = 1.0
    singular = np.linalg.svd(X / scale, compute_uv=False)
    kappa = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
    return kappa, float(singular[-1])


def _design_metrics(J_anchor: np.ndarray, J_test: np.ndarray) -> dict[str, float]:
    """Return invariant prediction leverage and basis-sensitive diagnostics."""
    log_anchor = np.log10(J_anchor / J_REF_A_CM2)
    log_test = np.log10(J_test / J_REF_A_CM2)
    X = np.column_stack([np.ones_like(J_anchor), log_anchor, J_anchor])
    X_test = np.column_stack([np.ones_like(J_test), log_test, J_test])

    # Centring is a nonsingular coefficient reparameterization.  Computing G in
    # both bases provides an explicit numerical invariance check.
    log_origin = float(log_anchor.mean())
    current_origin = float(J_anchor.mean())
    X_centred = np.column_stack(
        [
            np.ones_like(J_anchor),
            log_anchor - log_origin,
            J_anchor - current_origin,
        ]
    )
    X_test_centred = np.column_stack(
        [
            np.ones_like(J_test),
            log_test - log_origin,
            J_test - current_origin,
        ]
    )

    weights = X_test @ np.linalg.pinv(X, rcond=1e-14)
    weights_centred = X_test_centred @ np.linalg.pinv(X_centred, rcond=1e-14)
    leverage = np.sum(weights**2, axis=1)
    leverage_centred = np.sum(weights_centred**2, axis=1)
    G = float(np.sqrt(np.mean(np.clip(leverage, 0.0, None))))
    G_centred = float(np.sqrt(np.mean(np.clip(leverage_centred, 0.0, None))))
    invariance_relerr = abs(G - G_centred) / max(abs(G), 1e-15)

    kappa_fixed, smin_fixed = _scaled_singular_metrics(X)
    kappa_centred, smin_centred = _scaled_singular_metrics(X_centred)
    span = float(np.log10(J_anchor.max() / J_anchor.min()))
    return {
        "G_pred": G,
        "G_pred_centered_check": G_centred,
        "G_invariance_relative_error": float(invariance_relerr),
        "G_sigma_ref_mV": G * SIGMA_V_REF_MV,
        "future_observation_sd_ref_mV": float(np.sqrt(1.0 + G**2) * SIGMA_V_REF_MV),
        "kappa_fixed_scaled": kappa_fixed,
        "s_min_fixed_scaled": smin_fixed,
        "kappa_centered_scaled": kappa_centred,
        "s_min_centered_scaled": smin_centred,
        "span_decades": span,
        "negative_span_decades": -span,
    }


def _spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    value = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).statistic
    return float(value)


def _curve_and_group_estimates(
    random_df: pd.DataFrame, metric: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve_rows: list[dict[str, object]] = []
    for (source, group, config), frame in random_df.groupby(
        ["source", "group", "config"], sort=True
    ):
        curve_rows.append(
            {
                "source": source,
                "group": group,
                "config": config,
                "n_random_K3": int(len(frame)),
                f"rho_{metric}": _spearman(frame[metric], frame["rmse_TOfit_mV"]),
            }
        )
    curves = pd.DataFrame(curve_rows)
    groups = (
        curves.groupby(["source", "group"], sort=True)
        .agg(
            n_curves=("config", "nunique"),
            n_random_K3=("n_random_K3", "sum"),
            **{f"rho_{metric}": (f"rho_{metric}", "median")},
        )
        .reset_index()
    )
    return curves, groups


def _block_permutation(
    random_df: pd.DataFrame,
    metric: str,
    observed: float,
    *,
    seed: int = PERMUTATION_SEED,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, object]:
    """Permute errors within curves while preserving replicate-group blocks.

    Replicate curves in an experimental group share the same permutation of
    random-replicate labels on every Monte Carlo draw.  This retains possible
    dependence induced by their common experimental group instead of granting
    each replicate curve an independent permutation.
    """
    rng = np.random.default_rng(seed)
    group_curves = (
        random_df[["source", "group", "config"]]
        .drop_duplicates()
        .groupby(["source", "group"], sort=True)["config"]
        .nunique()
        .to_dict()
    )
    group_null: dict[tuple[str, str], np.ndarray] = {}

    for key, group_frame in random_df.groupby(["source", "group"], sort=True):
        replicate_sets = [
            tuple(frame.sort_values("rep")["rep"].astype(int))
            for _, frame in group_frame.groupby("config", sort=True)
        ]
        if len(set(replicate_sets)) != 1:
            raise AssertionError(f"random-replicate labels differ within group {key}")
        n_replicates = len(replicate_sets[0])
        permutations = np.argsort(
            rng.random((n_permutations, n_replicates)), axis=1
        )
        curve_nulls: list[np.ndarray] = []
        for config, frame in group_frame.groupby("config", sort=True):
            frame = frame.sort_values("rep")
            x_rank = rankdata(frame[metric].to_numpy(float), method="average")
            y_rank = rankdata(
                frame["rmse_TOfit_mV"].to_numpy(float), method="average"
            )
            x_centered = x_rank - x_rank.mean()
            y_centered = y_rank - y_rank.mean()
            denominator = float(
                np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))
            )
            if denominator <= 0:
                raise AssertionError(
                    f"Undefined within-curve rank correlation: {config}"
                )
            permuted_rho = (y_centered[permutations] @ x_centered) / denominator
            curve_nulls.append(permuted_rho)
        if len(curve_nulls) != group_curves[key]:
            raise AssertionError(f"replicate-curve count changed within group {key}")
        group_null[key] = np.median(np.vstack(curve_nulls), axis=0)

    null_estimates = np.mean(np.vstack(list(group_null.values())), axis=0)
    p_value = (
        1 + int(np.count_nonzero(np.abs(null_estimates) >= abs(observed) - 1e-15))
    ) / (n_permutations + 1)
    return {
        "method": (
            "Monte Carlo two-sided permutation of RMSE labels within curves, "
            "using the same replicate-label permutation for replicate curves in "
            "each experimental group; curve rho values collapsed by their "
            "median within 18 groups and groups equally weighted"
        ),
        "seed": seed,
        "n_permutations": n_permutations,
        "p_value": float(p_value),
        "null_mean": float(null_estimates.mean()),
        "null_sd": float(null_estimates.std(ddof=1)),
    }


def _stratified_group_bootstrap(
    group_df: pd.DataFrame,
    rho_column: str,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_bootstraps: int = N_BOOTSTRAPS,
) -> dict[str, object]:
    """Descriptive interval resampling groups within each source."""
    rng = np.random.default_rng(seed)
    total_groups = len(group_df)
    bootstrap_sum = np.zeros(n_bootstraps, dtype=float)
    source_counts: dict[str, int] = {}
    for source, frame in group_df.groupby("source", sort=True):
        values = frame[rho_column].to_numpy(float)
        source_counts[str(source)] = int(len(values))
        sampled = values[
            rng.integers(0, len(values), size=(n_bootstraps, len(values)))
        ]
        bootstrap_sum += sampled.sum(axis=1)
    distribution = bootstrap_sum / total_groups
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return {
        "method": (
            "source-stratified nonparametric bootstrap of the 18 curve groups; "
            "descriptive heterogeneity interval, not a new-population guarantee"
        ),
        "seed": seed,
        "n_bootstraps": n_bootstraps,
        "source_group_counts": source_counts,
        "interval_95": [float(lower), float(upper)],
        "bootstrap_median": float(np.median(distribution)),
    }


def _metric_summary(
    random_df: pd.DataFrame,
    curves: pd.DataFrame,
    groups: pd.DataFrame,
    metric: str,
) -> dict[str, object]:
    rho_column = f"rho_{metric}"
    estimate = float(groups[rho_column].mean())
    leave_one_out = []
    for source, group in groups[["source", "group"]].itertuples(index=False):
        keep = ~((groups["source"] == source) & (groups["group"] == group))
        leave_one_out.append(float(groups.loc[keep, rho_column].mean()))
    by_source = {
        str(source): {
            "n_groups": int(len(frame)),
            "group_equal_mean_rho": float(frame[rho_column].mean()),
        }
        for source, frame in groups.groupby("source", sort=True)
    }
    return {
        **METRICS[metric],
        "estimand": (
            "mean within-curve Spearman rho; replicate curves collapsed by "
            "their median within "
            "their curve group; 18 groups equally weighted"
        ),
        "group_equal_mean_rho": estimate,
        "group_median_rho": float(groups[rho_column].median()),
        "group_iqr_rho": [
            float(groups[rho_column].quantile(0.25)),
            float(groups[rho_column].quantile(0.75)),
        ],
        "curve_positive_consistency": {
            "positive": int((curves[rho_column] > 0).sum()),
            "zero": int((curves[rho_column] == 0).sum()),
            "negative": int((curves[rho_column] < 0).sum()),
            "total": int(len(curves)),
        },
        "group_positive_consistency": {
            "positive": int((groups[rho_column] > 0).sum()),
            "zero": int((groups[rho_column] == 0).sum()),
            "negative": int((groups[rho_column] < 0).sum()),
            "total": int(len(groups)),
        },
        "by_source_descriptive": by_source,
        "leave_one_group_out_range": [
            float(min(leave_one_out)),
            float(max(leave_one_out)),
        ],
        "block_permutation": _block_permutation(random_df, metric, estimate),
        "group_bootstrap": _stratified_group_bootstrap(
            groups, rho_column, seed=BOOTSTRAP_SEED
        ),
        "flat_split_rho_descriptive_only": _spearman(
            random_df[metric], random_df["rmse_TOfit_mV"]
        ),
        "flat_split_p_value": None,
    }


def _paired_low_high(random_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-curve descriptive contrast of the two lowest/highest G designs."""
    curve_rows: list[dict[str, object]] = []
    for (source, group, config), frame in random_df.groupby(
        ["source", "group", "config"], sort=True
    ):
        ordered = frame.sort_values(["G_pred", "rep"])
        low = ordered.head(2)
        high = ordered.tail(2)
        low_rmse = float(low["rmse_TOfit_mV"].median())
        high_rmse = float(high["rmse_TOfit_mV"].median())
        curve_rows.append(
            {
                "source": source,
                "group": group,
                "config": config,
                "low_G_two_median_rmse_mV": low_rmse,
                "high_G_two_median_rmse_mV": high_rmse,
                "high_minus_low_rmse_mV": high_rmse - low_rmse,
                "high_over_low_rmse_ratio": (
                    high_rmse / low_rmse if low_rmse > 0 else np.nan
                ),
            }
        )
    curves = pd.DataFrame(curve_rows)
    groups = (
        curves.groupby(["source", "group"], sort=True)
        .agg(
            low_G_two_median_rmse_mV=("low_G_two_median_rmse_mV", "median"),
            high_G_two_median_rmse_mV=("high_G_two_median_rmse_mV", "median"),
        )
        .reset_index()
    )
    groups["high_minus_low_rmse_mV"] = (
        groups["high_G_two_median_rmse_mV"]
        - groups["low_G_two_median_rmse_mV"]
    )
    groups["high_over_low_rmse_ratio"] = (
        groups["high_G_two_median_rmse_mV"]
        / groups["low_G_two_median_rmse_mV"].replace(0.0, np.nan)
    )
    return curves, groups


def _load_split_rows() -> pd.DataFrame:
    curves_df = load_all_sources()
    curves: dict[str, tuple[np.ndarray, str, str]] = {}
    for config, frame in curves_df.groupby("config"):
        frame = frame.sort_values("J_Acm2")
        curves[str(config)] = (
            frame["J_Acm2"].to_numpy(float),
            str(frame["source"].iloc[0]),
            str(frame["curve_group"].iloc[0]),
        )

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    rescore = pd.read_csv(RESCORE)
    rmse_to = (
        rescore.loc[rescore["model"] == "TO-Fit"]
        .set_index(["regime", "config", "rep"])["rmse_stored_mV"]
    )
    if not rmse_to.index.is_unique:
        raise AssertionError("TO-Fit gate11 key is not unique")

    rows: list[dict[str, object]] = []
    for manifest_index, split in enumerate(splits):
        config = str(split["config"])
        regime = str(split["regime"])
        rep = int(split["rep"])
        train_idx = [int(value) for value in split["train_idx"]]
        test_idx = [int(value) for value in split["test_idx"]]
        if config not in curves or len(train_idx) < 3:
            continue
        J, source, group = curves[config]
        if str(split["curve_group"]) != group:
            raise AssertionError(f"curve-group mismatch for {config}")
        if max(train_idx + test_idx) >= len(J):
            raise AssertionError(f"split index outside curve for {config}")
        J_anchor = J[train_idx]
        J_test = J[test_idx]
        if np.any(J_anchor <= 0) or np.any(J_test <= 0):
            raise AssertionError(f"non-positive current for {config}")
        key = (regime, config, rep)
        if key not in rmse_to.index:
            raise AssertionError(f"missing stored TO-Fit RMSE: {key}")
        rows.append(
            {
                "manifest_index": manifest_index,
                "split_id": _split_id(regime, config, rep),
                "regime": regime,
                "rep": rep,
                "seed": int(split["seed"]),
                "config": config,
                "source": source,
                "group": group,
                "K": len(train_idx),
                "train_idx": _json_indices(train_idx),
                "test_idx": _json_indices(test_idx),
                "exact_design_id": _design_identity(config, train_idx, test_idx),
                "J_anchor_min": float(J_anchor.min()),
                "J_anchor_max": float(J_anchor.max()),
                "rmse_TOfit_mV": float(rmse_to.loc[key]),
                **_design_metrics(J_anchor, J_test),
            }
        )
    frame = pd.DataFrame(rows)
    multiplicity = frame.groupby("exact_design_id")["split_id"].transform("size")
    frame["exact_design_multiplicity"] = multiplicity.astype(int)
    frame["unique_design_weight"] = 1.0 / multiplicity
    frame["duplicate_across_regimes"] = (
        frame.groupby("exact_design_id")["regime"].transform("nunique") > 1
    )
    return frame.sort_values("manifest_index").reset_index(drop=True)


def build() -> dict[str, object]:
    split_df = _load_split_rows()
    finite_columns = [
        "G_pred",
        "G_pred_centered_check",
        "G_invariance_relative_error",
        "kappa_fixed_scaled",
        "kappa_centered_scaled",
        "span_decades",
        "rmse_TOfit_mV",
    ]
    if not np.isfinite(split_df[finite_columns].to_numpy(float)).all():
        raise AssertionError("non-finite design metric or error")
    if split_df["split_id"].duplicated().any():
        raise AssertionError("split_id is not unique")
    if len(split_df) != 207:
        raise AssertionError(f"expected 207 free-fit rows, found {len(split_df)}")

    random_df = split_df.loc[split_df["regime"] == "random_K3"].copy()
    anchor_df = split_df.loc[split_df["regime"] == "anchor"].copy()
    if len(random_df) != 184 or len(anchor_df) != 23:
        raise AssertionError("unexpected random_K3/canonical-anchor accounting")
    if not (random_df.groupby("config").size() == 8).all():
        raise AssertionError("primary random_K3 cohort must have eight designs per curve")
    if random_df["exact_design_id"].duplicated().any():
        raise AssertionError("duplicate random_K3 design within the primary cohort")
    group_label_sources = (
        random_df[["source", "group"]]
        .drop_duplicates()
        .groupby("group")["source"]
        .nunique()
    )
    if (group_label_sources > 1).any():
        raise AssertionError(
            "curve-group label collision across sources; hierarchical keys must "
            "remain (source, group)"
        )

    curve_summary: pd.DataFrame | None = None
    group_summary: pd.DataFrame | None = None
    metric_summaries: dict[str, dict[str, object]] = {}
    for metric in METRICS:
        curves, groups = _curve_and_group_estimates(random_df, metric)
        if curve_summary is None:
            curve_summary = curves
            group_summary = groups
        else:
            curve_summary = curve_summary.merge(
                curves[["source", "group", "config", f"rho_{metric}"]],
                on=["source", "group", "config"],
                validate="one_to_one",
            )
            group_summary = group_summary.merge(
                groups[["source", "group", f"rho_{metric}"]],
                on=["source", "group"],
                validate="one_to_one",
            )
        metric_summaries[metric] = _metric_summary(
            random_df, curves, groups, metric
        )
    assert curve_summary is not None and group_summary is not None

    paired_curves, paired_groups = _paired_low_high(random_df)
    curve_summary = curve_summary.merge(
        paired_curves,
        on=["source", "group", "config"],
        validate="one_to_one",
    )
    group_summary = group_summary.merge(
        paired_groups,
        on=["source", "group"],
        validate="one_to_one",
    )

    # Respect the curve -> configuration-group hierarchy for every descriptive
    # summary.  Row pooling would give replicate-curve groups disproportionate
    # influence even though every curve happens to have eight random designs.
    random_curve_error = (
        random_df.groupby(["source", "group", "config"], sort=True)
        .agg(
            random_K3_curve_median_rmse_mV=("rmse_TOfit_mV", "median"),
            random_K3_curve_max_rmse_mV=("rmse_TOfit_mV", "max"),
            random_K3_curve_median_G=("G_pred", "median"),
            random_K3_curve_max_G=("G_pred", "max"),
        )
        .reset_index()
    )
    random_group_error = (
        random_curve_error.groupby(["source", "group"], sort=True)
        .agg(
            random_K3_group_median_rmse_mV=(
                "random_K3_curve_median_rmse_mV",
                "median",
            ),
            random_K3_group_max_rmse_mV=("random_K3_curve_max_rmse_mV", "max"),
            random_K3_group_median_G=("random_K3_curve_median_G", "median"),
            random_K3_group_max_G=("random_K3_curve_max_G", "max"),
        )
        .reset_index()
    )
    anchor_group = (
        anchor_df.groupby(["source", "group"], sort=True)
        .agg(
            canonical_anchor_n_curves=("config", "nunique"),
            canonical_anchor_group_median_rmse_mV=("rmse_TOfit_mV", "median"),
            canonical_anchor_group_median_G=("G_pred", "median"),
        )
        .reset_index()
    )
    group_summary = (
        group_summary.merge(
            random_group_error,
            on=["source", "group"],
            validate="one_to_one",
        )
        .merge(
            anchor_group,
            on=["source", "group"],
            validate="one_to_one",
        )
        .sort_values(["source", "group"])
        .reset_index(drop=True)
    )

    duplicate_sets = []
    duplicate_rows = split_df.loc[split_df["exact_design_multiplicity"] > 1]
    for design_id, frame in duplicate_rows.groupby("exact_design_id", sort=True):
        duplicate_sets.append(
            {
                "exact_design_id": design_id,
                "config": str(frame["config"].iloc[0]),
                "train_idx": str(frame["train_idx"].iloc[0]),
                "test_idx": str(frame["test_idx"].iloc[0]),
                "split_ids": frame["split_id"].tolist(),
                "regimes": frame["regime"].tolist(),
                "multiplicity": int(len(frame)),
                "unique_design_weight_per_row": float(
                    frame["unique_design_weight"].iloc[0]
                ),
            }
        )

    extreme_splits = (
        random_df.nlargest(8, "rmse_TOfit_mV")[
            [
                "split_id",
                "config",
                "source",
                "group",
                "rep",
                "train_idx",
                "test_idx",
                "G_pred",
                "kappa_fixed_scaled",
                "kappa_centered_scaled",
                "span_decades",
                "rmse_TOfit_mV",
            ]
        ]
        .to_dict(orient="records")
    )
    extreme_groups = (
        group_summary.nlargest(8, "random_K3_group_max_rmse_mV")[
            [
                "source",
                "group",
                "n_curves",
                "random_K3_group_median_rmse_mV",
                "random_K3_group_max_rmse_mV",
                "random_K3_group_median_G",
                "random_K3_group_max_G",
            ]
        ]
        .to_dict(orient="records")
    )

    split_df.to_csv(OUT_SPLIT, index=False, lineterminator="\n")
    curve_summary.to_csv(OUT_CURVE, index=False, lineterminator="\n")
    group_summary.to_csv(OUT_GROUP, index=False, lineterminator="\n")

    primary = metric_summaries[PRIMARY_METRIC]
    largest_canonical_group = anchor_group.nlargest(
        1, "canonical_anchor_group_median_rmse_mV"
    ).iloc[0]
    paired = {
        "definition": (
            "within each curve, compare the median RMSE of the two lowest-G and "
            "two highest-G random_K3 designs; collapse replicate curves by their "
            "configuration-group median"
        ),
        "groups_high_G_higher_error": int(
            (group_summary["high_minus_low_rmse_mV"] > 0).sum()
        ),
        "groups_total": int(len(group_summary)),
        "group_median_high_minus_low_rmse_mV": float(
            group_summary["high_minus_low_rmse_mV"].median()
        ),
        "group_median_high_over_low_rmse_ratio": float(
            group_summary["high_over_low_rmse_ratio"].median()
        ),
    }
    summary: dict[str, object] = {
        "analysis_status": (
            "post-hoc, stored-data, no-refit descriptive association analysis; "
            "hierarchy-preserving calculation for random_K3 and separate "
            "canonical-anchor description"
        ),
        "analysis_design": {
            "post_hoc_descriptive": True,
            "confirmatory": False,
            "new_model_fitting": False,
            "stored_errors_and_fixed_splits": True,
            "prediction_set_rule": (
                "each held-out set is the complement of its anchor set; the "
                "estimand compares anchor--complement pairs"
            ),
            "common_prediction_set_effect_claimed": False,
            "prospective_screening_rule_claimed": False,
        },
        "primary_question": (
            "at fixed K=3 within the same polarization curve, are "
            "anchor--complement pairs with larger parameterization-invariant "
            "held-out leverage G associated with larger stored held-out TO-Fit "
            "reconstruction error?"
        ),
        "definitions": {
            "G_pred": (
                "sqrt(mean_j ||x_j X^+||_2^2) over held-out currents; "
                "parameterization-invariant RMS fitted-mean leverage"
            ),
            "G_times_sigma_V": (
                "RMS standard uncertainty of the fitted mean caused by "
                "independent homoscedastic anchor noise: G * sigma_V"
            ),
            "future_observation_sd": (
                "RMS standard deviation against a new independently noisy test "
                "observation: sqrt(1 + G^2) * sigma_V, before model discrepancy"
            ),
            "noise_boundary": (
                "sigma_V is a declared sensitivity scale, not a measured noise "
                "floor; observed held-out RMSE also contains model discrepancy"
            ),
            "sigma_V_reference_mV": SIGMA_V_REF_MV,
            "sigma_V_grid_mV": list(SIGMA_V_GRID_MV),
            "J_reference_A_cm2": J_REF_A_CM2,
            "kappa_fixed_scaled": METRICS["kappa_fixed_scaled"]["label"],
            "kappa_centered_scaled": METRICS["kappa_centered_scaled"]["label"],
            "rmse_source": "stored held-out RMSE, TO-Fit arm",
        },
        "sample_accounting": {
            "manifest_rows_all_regimes": 228,
            "free_fit_rows_preserved": int(len(split_df)),
            "canonical_anchor_rows_descriptive_only": int(len(anchor_df)),
            "random_K3_rows_primary": int(len(random_df)),
            "curves_primary": int(random_df["config"].nunique()),
            "curve_groups_primary": int(random_df["group"].nunique()),
            "sources_primary": int(random_df["source"].nunique()),
            "unique_exact_designs_across_free_fit_rows": int(
                split_df["exact_design_id"].nunique()
            ),
            "exact_duplicate_design_sets_across_regimes": int(len(duplicate_sets)),
            "duplicate_rows_preserved": int(len(duplicate_rows)),
            "duplicate_handling": (
                "all audit rows retained; unique_design_weight=1/multiplicity for "
                "any pooled description; regimes are never pooled in the analysis, "
                "and all 184 random_K3 designs are unique within that cohort"
            ),
            "duplicate_sets": duplicate_sets,
        },
        "primary_random_K3_hierarchical_result": primary,
        "metric_sensitivity": metric_summaries,
        "within_curve_low_vs_high_G": paired,
        "canonical_anchor_descriptive": {
            "status": (
                "reported separately; one canonical design per curve cannot "
                "identify a within-curve design-error association"
            ),
            "n_rows": int(len(anchor_df)),
            "n_groups": int(anchor_df["group"].nunique()),
            "group_equal_median_of_group_median_rmse_mV": float(
                anchor_group["canonical_anchor_group_median_rmse_mV"].median()
            ),
            "group_equal_median_of_group_median_G": float(
                anchor_group["canonical_anchor_group_median_G"].median()
            ),
            "largest_group_by_group_median_rmse": {
                "source": str(largest_canonical_group["source"]),
                "group": str(largest_canonical_group["group"]),
                "group_median_rmse_mV": float(
                    largest_canonical_group[
                        "canonical_anchor_group_median_rmse_mV"
                    ]
                ),
                "population_boundary": (
                    "canonical focal anchors; separate from random_K3 primary cohort"
                ),
            },
        },
        "extreme_error_accounting": {
            "interpretation": (
                "split maxima and group medians are distinct descriptive "
                "estimands; no claim that every extreme is the narrowest-span design"
            ),
            "largest_random_K3_split": extreme_splits[0],
            "second_largest_random_K3_split": extreme_splits[1],
            "top_random_K3_splits": extreme_splits,
            "top_groups_by_split_maximum": extreme_groups,
        },
        "numerical_contracts": {
            "maximum_G_basis_invariance_relative_error": float(
                split_df["G_invariance_relative_error"].max()
            ),
            "all_G_basis_invariance_relative_error_below_1e-10": bool(
                (split_df["G_invariance_relative_error"] < 1e-10).all()
            ),
            "flat_split_inferential_p_values_reported": False,
            "random_K3_unique_within_cohort": bool(
                not random_df["exact_design_id"].duplicated().any()
            ),
        },
        "provenance": {
            "inputs": {
                "splits_manifest": {
                    "path": SPLITS.relative_to(ROOT).as_posix(),
                    "sha256": _sha256(SPLITS),
                },
                "gate11_rescoring": {
                    "path": RESCORE.relative_to(ROOT).as_posix(),
                    "sha256": _sha256(RESCORE),
                },
                "curve_loader": {
                    "path": "src/calibration/loso_test.py",
                    "sha256": _sha256(ROOT / "src" / "calibration" / "loso_test.py"),
                    "function": "load_all_sources",
                },
            },
            "generator": Path(__file__).resolve().relative_to(ROOT).as_posix(),
            "generator_sha256": _sha256(Path(__file__).resolve()),
            "outputs": {
                "per_split_csv": {
                    "path": OUT_SPLIT.relative_to(ROOT).as_posix(),
                    "sha256": _sha256(OUT_SPLIT),
                },
                "per_curve_csv": {
                    "path": OUT_CURVE.relative_to(ROOT).as_posix(),
                    "sha256": _sha256(OUT_CURVE),
                },
                "per_group_csv": {
                    "path": OUT_GROUP.relative_to(ROOT).as_posix(),
                    "sha256": _sha256(OUT_GROUP),
                },
            },
            "determinism": {
                "fixed_split_manifest": True,
                "permutation_seed": PERMUTATION_SEED,
                "permutations": N_PERMUTATIONS,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstraps": N_BOOTSTRAPS,
            },
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Run the deterministic analysis and contracts. The current "
            "implementation still refreshes the four hash-bound masters."
        ),
    )
    return parser


def main() -> int:
    _parser().parse_args()
    summary = build()
    primary = summary["primary_random_K3_hierarchical_result"]
    interval = primary["group_bootstrap"]["interval_95"]
    curve_consistency = primary["curve_positive_consistency"]
    group_consistency = primary["group_positive_consistency"]
    print(
        "random_K3 hierarchy-preserving result: "
        f"group-equal mean within-curve rho={primary['group_equal_mean_rho']:.4f}, "
        f"descriptive 95% group-bootstrap interval "
        f"[{interval[0]:.4f}, {interval[1]:.4f}], "
        f"block-permutation p={primary['block_permutation']['p_value']:.6g}"
    )
    print(
        "positive consistency: "
        f"{curve_consistency['positive']}/{curve_consistency['total']} curves; "
        f"{group_consistency['positive']}/{group_consistency['total']} groups"
    )
    print(
        "largest split errors: "
        f"{summary['extreme_error_accounting']['largest_random_K3_split']['config']} "
        f"{summary['extreme_error_accounting']['largest_random_K3_split']['rmse_TOfit_mV']:.3f} mV; "
        f"{summary['extreme_error_accounting']['second_largest_random_K3_split']['config']} "
        f"{summary['extreme_error_accounting']['second_largest_random_K3_split']['rmse_TOfit_mV']:.3f} mV"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
