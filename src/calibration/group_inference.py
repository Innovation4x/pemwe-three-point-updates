"""Shared provenance and nested-inference helpers for benchmark auxiliaries.

The measured development set contains real OEDI A/B polarization curves that
are nested in seven independent configuration groups.  Auxiliary analyses must
therefore use the same contract as the core benchmark:

    repeated split -> real-curve median -> configuration-group median.

This module also prevents a downstream result from being generated against a
stale core benchmark.  Validation recomputes the core run fingerprint from the
current canonical data, base parameters, model roster and hashed implementation
surface, then checks the persisted row/manifest hashes and ``curve_group``
mapping before returning any inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from calibration.loso_test import load_all_sources
from calibration.run_v5_category_benchmark import DEV, _run_fingerprint
from calibration.step3_multi_lit_external import load_base_params


ROOT = Path(__file__).resolve().parents[2]
_SIGN_MATRICES: dict[int, np.ndarray] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_group_frame(df, *, label: str = "analysis frame") -> None:
    """Fail unless every real curve maps to one non-empty group."""
    required = {"source", "config", "curve_group"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"{label} missing required columns: {sorted(missing)}")
    if df.empty:
        raise RuntimeError(f"{label} is empty")
    text = df["curve_group"].astype(str).str.strip()
    if text.eq("").any() or text.str.lower().isin({"nan", "none"}).any():
        raise RuntimeError(f"{label} contains an empty curve_group")
    mapping = df.groupby(["source", "config"], dropna=False)["curve_group"].nunique()
    if (mapping != 1).any():
        bad = mapping[mapping != 1].to_dict()
        raise RuntimeError(f"{label} has curves mapped to multiple groups: {bad}")


def load_verified_core(root: Path = ROOT) -> dict:
    """Load the core result only after full current-state provenance validation."""
    core_path = root / "results" / "v5_category_benchmark.json"
    if not core_path.exists():
        raise RuntimeError("core benchmark is missing; run v5_category_benchmark first")
    doc = json.loads(core_path.read_text(encoding="utf-8"))
    fp = doc.get("run_fingerprint")
    inputs = doc.get("fingerprint_inputs") or {}
    models = inputs.get("models")
    reps = inputs.get("reps")
    if not isinstance(fp, str) or len(fp) != 64 or not isinstance(models, list) or reps is None:
        raise RuntimeError("core benchmark lacks a complete run fingerprint contract")
    if inputs.get("sha256") != fp or len(models) != int(doc.get("n_models", -1)):
        raise RuntimeError("core fingerprint summary/model roster is internally inconsistent")

    all_df = load_all_sources()
    require_group_frame(all_df, label="canonical measured data")
    base = load_base_params()
    dev = all_df[all_df["source"].isin(DEV)].reset_index(drop=True)
    require_group_frame(dev, label="development data")
    current, _ = _run_fingerprint(dev, base, models, int(reps))
    if current != fp:
        raise RuntimeError(
            "stale core benchmark: current canonical data/base/code fingerprint "
            f"{current[:12]} does not match saved {fp[:12]}")

    provenance = doc.get("provenance") or {}
    loaded = {}
    for kind, path_key, hash_key in (
        ("rows", "rows_path", "rows_sha256"),
        ("manifest", "split_manifest_path", "split_manifest_sha256"),
    ):
        rel = provenance.get(path_key)
        expected_hash = provenance.get(hash_key)
        if not rel or not expected_hash:
            raise RuntimeError(f"core provenance is missing {path_key}/{hash_key}")
        path = root / rel
        if not path.exists() or _sha256(path) != expected_hash:
            raise RuntimeError(f"core {kind} file is missing or hash-mismatched: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise RuntimeError(f"core {kind} payload must be list-shaped")
        loaded[kind] = payload

    rows, manifest = loaded["rows"], loaded["manifest"]
    if len(manifest) != int(doc.get("n_splits", -1)):
        raise RuntimeError("core manifest length does not match n_splits")
    if len(rows) != len(manifest) * int(doc.get("n_models", -1)):
        raise RuntimeError("core row count does not match n_splits x n_models")

    expected_map = {
        (str(s), str(c)): str(g)
        for (s, c), g in dev.groupby(["source", "config"])["curve_group"].first().items()
    }
    for kind, payload in (("manifest", manifest), ("rows", rows)):
        for i, rec in enumerate(payload):
            group = str(rec.get("curve_group", "")).strip()
            key = (str(rec.get("system", "")), str(rec.get("config", "")))
            if not group or group.lower() in {"nan", "none"}:
                raise RuntimeError(f"core {kind} record {i} has no curve_group")
            if expected_map.get(key) != group:
                raise RuntimeError(
                    f"core {kind} record {i} has stale curve_group mapping {key}: {group}")

    return {"doc": doc, "rows": rows, "manifest": manifest,
            "all_df": all_df, "base": base, "dev": dev}


def core_provenance(core_doc: Mapping) -> dict:
    """Small serializable provenance block for every derived JSON."""
    return {
        "core_run_fingerprint": core_doc["run_fingerprint"],
        "core_n_splits": int(core_doc["n_splits"]),
        "core_n_models": int(core_doc["n_models"]),
        "inference_contract": (
            "split -> real-curve median -> independent curve_group median; "
            "resampling/randomization at curve_group level"),
    }


def require_result_fingerprint(result: Mapping, core_doc: Mapping, *, label: str) -> None:
    """Fail when a derived JSON belongs to a different core run."""
    got = (result.get("provenance") or {}).get("core_run_fingerprint")
    expected = core_doc.get("run_fingerprint")
    if got != expected:
        raise RuntimeError(
            f"{label} is stale: derived core fingerprint {got!r} != {expected!r}")


def collapse_split_curve_group(
        records: Iterable[Mapping], *, value_key: str = "value",
        strata_keys: Sequence[str] = ()) -> tuple[dict, dict]:
    """Median-collapse finite values from split to curve and curve to group.

    Returns ``(curve_levels, group_levels)``.  Keys are tuples containing the
    requested strata followed by ``(source, config, curve_group)`` for curves
    or ``(source, curve_group)`` for groups.
    """
    curve_buckets: dict[tuple, list[float]] = {}
    curve_to_group: dict[tuple, tuple] = {}
    for i, rec in enumerate(records):
        for key in ("source", "config", "curve_group", value_key, *strata_keys):
            if key not in rec:
                raise RuntimeError(f"nested record {i} missing {key}")
        value = float(rec[value_key])
        if not np.isfinite(value):
            continue
        strata = tuple(rec[k] for k in strata_keys)
        source, config, group = (str(rec["source"]), str(rec["config"]),
                                 str(rec["curve_group"]).strip())
        if not group or group.lower() in {"nan", "none"}:
            raise RuntimeError(f"nested record {i} has empty curve_group")
        curve_key = strata + (source, config, group)
        group_key = strata + (source, group)
        mapping_key = (source, config)
        mapping_value = (source, group)
        old = curve_to_group.setdefault(mapping_key, mapping_value)
        if old != mapping_value:
            raise RuntimeError(f"curve {(source, config)} maps to more than one group")
        curve_buckets.setdefault(curve_key, []).append(value)

    curve_levels = {key: float(np.median(values))
                    for key, values in curve_buckets.items() if values}
    group_buckets: dict[tuple, list[float]] = {}
    n_strata = len(strata_keys)
    for key, value in curve_levels.items():
        strata = key[:n_strata]
        source, _config, group = key[n_strata:]
        group_buckets.setdefault(strata + (source, group), []).append(value)
    group_levels = {key: float(np.median(values))
                    for key, values in group_buckets.items() if values}
    return curve_levels, group_levels


def paired_group_gaps(group_levels: Mapping, treatment, reference, *, strata_pos: int = 0) -> list[float]:
    """Return treatment-reference gaps matched on source/group.

    ``group_levels`` should come from ``collapse_split_curve_group`` with a
    single model-like stratum at ``strata_pos``.
    """
    by_level = {treatment: {}, reference: {}}
    for key, value in group_levels.items():
        level = key[strata_pos]
        if level not in by_level:
            continue
        match = key[:strata_pos] + key[strata_pos + 1:]
        by_level[level][match] = float(value)
    common = sorted(set(by_level[treatment]).intersection(by_level[reference]))
    return [by_level[treatment][key] - by_level[reference][key] for key in common]


def exact_signflip_p(values: Sequence[float]) -> float | None:
    """Full-enumeration two-sided paired sign-flip sensitivity.

    Enumeration is computationally exact.  Its interpretation as a level-exact test
    requires joint sign exchangeability (commonly motivated by symmetry of paired gaps)
    under the null; it is not a treatment-randomization test for these deterministic model
    predictions.
    """
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return None
    observed = abs(float(arr.mean()))
    # All measured benchmark analyses have <=18 groups; retain a modest guard
    # for auxiliary uses while avoiding an accidental exponential run.
    if n > 24:
        raise RuntimeError(f"exact sign-flip enumeration is too large for n={n}")
    total = 1 << n
    # Vectorize in bounded chunks.  This is exact enumeration, not Monte Carlo,
    # and is fast enough for a complete 24-model x three-regime audit at G<=18.
    hits = 0
    bit_positions = np.arange(n, dtype=np.uint64)
    if n <= 20:
        signs = _SIGN_MATRICES.get(n)
        if signs is None:
            codes = np.arange(total, dtype=np.uint64)[:, None]
            signs = (((codes >> bit_positions) & 1).astype(np.int8) * 2 - 1)
            _SIGN_MATRICES[n] = signs
        stats = np.abs((signs @ arr) / n)
        hits = int(np.count_nonzero(stats >= observed - 1e-12))
    else:
        chunk = 1 << 18
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            codes = np.arange(start, stop, dtype=np.uint64)[:, None]
            signs = (((codes >> bit_positions) & 1).astype(np.int8) * 2 - 1)
            stats = np.abs((signs @ arr) / n)
            hits += int(np.count_nonzero(stats >= observed - 1e-12))
    return float(hits / total)


def holm_adjust(pvalues: Mapping[str, float | None]) -> dict[str, float]:
    """Step-down Holm adjustment for one explicitly declared family."""
    family = sorted(((str(key), float(value)) for key, value in pvalues.items()
                     if value is not None and np.isfinite(value)), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    previous = 0.0
    total = len(family)
    for index, (key, value) in enumerate(family):
        previous = min(1.0, max(previous, (total - index) * value))
        adjusted[key] = previous
    return adjusted


def benchmark_group_medians(rows: Iterable[Mapping], models: Sequence[str], regime: str) -> dict:
    """Canonical split -> real curve -> configuration-group median RMSE."""
    model_set = set(models)
    records = []
    for row in rows:
        if row.get("regime") != regime or row.get("model") not in model_set:
            continue
        value = row.get("rmse_mV")
        if value is None or not np.isfinite(float(value)):
            continue
        records.append({
            "regime": str(regime),
            "model": str(row["model"]),
            "source": str(row["system"]),
            "config": str(row["config"]),
            "curve_group": str(row["curve_group"]),
            "value": float(value),
        })
    _, grouped = collapse_split_curve_group(
        records, value_key="value", strata_keys=("regime", "model"))
    out = {model: {} for model in models}
    for (row_regime, model, source, group), value in grouped.items():
        if row_regime == regime and model in out:
            out[model][(source, group)] = float(value)
    return out


def attach_exact_group_pvalues(aggregate: dict, rows: Iterable[Mapping],
                               models: Sequence[str], reference: str) -> dict:
    """Replace inferential p fields with exact paired sign-flip/Holm values.

    Percentile cluster-bootstrap confidence intervals remain untouched.  The
    earlier bootstrap tail areas are retained under explicit ``bootstrap_*``
    keys so downstream code cannot silently conflate them with hypothesis-test
    p values.
    """
    rows = list(rows)
    for regime in aggregate:
        group_levels = benchmark_group_medians(rows, models, regime)
        reference_levels = group_levels[reference]
        raw: dict[str, float | None] = {}
        gaps_by_model: dict[str, list[float]] = {}
        for model in models:
            if model == reference:
                continue
            common = sorted(set(group_levels[model]).intersection(reference_levels))
            gaps = [group_levels[model][key] - reference_levels[key] for key in common]
            gaps_by_model[model] = gaps
            raw[model] = exact_signflip_p(gaps)
        adjusted = holm_adjust(raw)
        for model in models:
            if model == reference:
                continue
            entry = aggregate[regime][model]["gap_vs_ridge"]
            gaps = gaps_by_model[model]
            if int(entry.get("n", -1)) != len(gaps):
                raise AssertionError(f"{regime}|{model}: exact-test G mismatch")
            observed = float(np.mean(gaps)) if gaps else np.nan
            reported = entry.get("mean_mV")
            if reported is not None and abs(observed - float(reported)) > 0.011:
                raise AssertionError(f"{regime}|{model}: exact-test estimand mismatch")
            entry["bootstrap_tail_p"] = entry.get("p")
            entry["bootstrap_tail_p_holm"] = entry.get("p_holm")
            entry["p"] = round(float(raw[model]), 8) if raw[model] is not None else None
            entry["p_holm"] = (round(float(adjusted[model]), 8)
                               if model in adjusted else None)
            entry["p_method"] = (
                "full-enumeration paired sign-flip on configuration-group gaps; "
                "level-exact conditional on joint sign exchangeability/symmetry")
            entry["holm_family_n"] = len(adjusted)
    return aggregate
