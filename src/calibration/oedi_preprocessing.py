"""Canonical preprocessing for the OEDI 8567 polarization curves.

The operational release contains genuine replicate polarization curves (A/B)
nested within worksheet-level catalyst configurations.  Replicates are target
curves, not repeated rows to average.  One pair of worksheet labels contains
bit-identical J/V/HFR records; that duplicate worksheet is represented once,
without merging replicate A with replicate B.

Protocol:
  1. retain each real A/B replicate as a stable target ``config``;
  2. map worksheet labels to seven canonical configuration ``curve_group``s;
  3. verify and drop the bit-identical twin worksheet;
  4. replace measured-current jitter by the nominal 0.01 A cm-2 set point; and
  5. for source-prior fitting, exclude the complete target group and give each
     of the seven configuration groups equal total least-squares weight.

The functions are idempotent on an already canonical OEDI frame.
"""
from __future__ import annotations

from collections.abc import Iterable
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


HOME = "OEDI_8567"
ROOT = Path(__file__).resolve().parents[2]
OEDI_WORKBOOK = ROOT / "data" / "experimental" / "oedi_8567" / "BOT_Data.xlsx"
OEDI_T_K = 353.15
OEDI_P_BAR = 1.0
NOMINAL_CURRENT_DECIMALS = 2
OPERATIONAL_J_MIN = 0.10
OPERATIONAL_J_MAX = 3.00
FIT_WEIGHT_COLUMN = "_curve_fit_weight"  # retained name for downstream compatibility
CURVE_ID_SEPARATOR = " :: replicate "
PREPROCESSING_PROTOCOL = (
    "oedi-replicate-v3|replicate-id>round-0.01>nominal-window-0.10-3.00>"
    "drop-exact-twin>group-loco>equal-source-group-weight")

# These sheets are bit-identical in J, V and HFR in the upstream workbook.
CANONICAL_TWIN = "Gravure, 30wt% IrO2, R80"
TWIN_ALIAS = "Slot, 30wt% IrO2, 2.08 mL min-1"
CONFIG_TO_GROUP = {TWIN_ALIAS: CANONICAL_TWIN}


def canonical_curve_group(config: object) -> str:
    """Return the canonical worksheet/configuration-group identifier."""
    label = str(config)
    if CURVE_ID_SEPARATOR in label:
        label = label.split(CURVE_ID_SEPARATOR, 1)[0]
    return CONFIG_TO_GROUP.get(label, label)


def canonical_curve_id(curve_group: object, replicate: object) -> str:
    """Return a stable target-curve id for one replicate within a group."""
    group = canonical_curve_group(curve_group)
    rep = str(replicate).strip()
    if not rep:
        raise ValueError("OEDI replicate label must be non-empty")
    return f"{group}{CURVE_ID_SEPARATOR}{rep}"


def _joined_unique(values: Iterable[object]) -> str:
    return " | ".join(sorted({str(v) for v in values}))


def _validate_twin_equivalence(work: pd.DataFrame) -> None:
    """Require exact J/V/HFR equality before discarding the twin worksheet."""
    labels = set(work["_source_config"].astype(str))
    if not {CANONICAL_TWIN, TWIN_ALIAS}.issubset(labels):
        return
    compare = ["replicate", "J_Acm2", "V_cell_V"]
    if "HFR_Ohmcm2" in work.columns:
        compare.append("HFR_Ohmcm2")
    left = (work[work["_source_config"] == CANONICAL_TWIN][compare]
            .sort_values(["replicate", "J_Acm2"]).reset_index(drop=True))
    right = (work[work["_source_config"] == TWIN_ALIAS][compare]
             .sort_values(["replicate", "J_Acm2"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(left, right, check_exact=True)


def load_oedi_workbook_rows(path: str | Path = OEDI_WORKBOOK) -> pd.DataFrame:
    """Parse all valid replicate-level J/V/HFR rows from the BOT workbook."""
    xls = pd.ExcelFile(path)
    rows: list[dict[str, object]] = []
    for sheet in xls.sheet_names:
        frame = pd.read_excel(xls, sheet_name=sheet, header=None)
        header_row = None
        for row_i in range(len(frame)):
            row = frame.iloc[row_i].astype(str).str.lower()
            if any("current density" in value for value in row):
                header_row = row_i
                break
        if header_row is None:
            continue

        loadings: list[float] = []
        for row_i in range(min(8, len(frame))):
            for col_i in range(frame.shape[1] - 1):
                key = frame.iat[row_i, col_i]
                if isinstance(key, str) and "loading" in key.lower():
                    try:
                        loadings.append(float(frame.iat[row_i, col_i + 1]))
                    except (TypeError, ValueError):
                        pass

        for (j_col, v_col, hfr_col), replicate in (
                ((0, 1, 2), "A"), ((4, 5, 6), "B")):
            if j_col >= frame.shape[1] or v_col >= frame.shape[1]:
                continue
            for row_i in range(header_row + 1, len(frame)):
                try:
                    current = float(frame.iat[row_i, j_col])
                    voltage = float(frame.iat[row_i, v_col])
                except (TypeError, ValueError):
                    continue
                if not (0.005 <= current <= 5.0 and 1.2 <= voltage <= 2.5):
                    continue
                try:
                    hfr = float(frame.iat[row_i, hfr_col])
                except (TypeError, ValueError):
                    hfr = np.nan
                loading = (loadings[0] if replicate == "A" and loadings
                           else loadings[1] if replicate == "B" and len(loadings) > 1
                           else np.nan)
                rows.append({
                    "source": HOME,
                    "config": sheet.strip(),
                    "replicate": replicate,
                    "T_K": OEDI_T_K,
                    "P_bar": OEDI_P_BAR,
                    "J_Acm2": current,
                    "V_cell_V": voltage,
                    "HFR_Ohmcm2": hfr,
                    "loading_mgIr_cm2": loading,
                })
    return pd.DataFrame(rows)


def preprocess_oedi_curves(
    df: pd.DataFrame,
    *,
    current_decimals: int = NOMINAL_CURRENT_DECIMALS,
    j_min: float | None = OPERATIONAL_J_MIN,
    j_max: float | None = OPERATIONAL_J_MAX,
) -> pd.DataFrame:
    """Return one row per real replicate curve and nominal-current point."""
    required = {"config", "replicate", "J_Acm2", "V_cell_V", "T_K", "P_bar"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"OEDI preprocessing missing columns: {missing}")
    if df.empty:
        out = df.copy()
        out["curve_group"] = pd.Series(dtype=str)
        out["J_nominal_Acm2"] = pd.Series(dtype=float)
        out["n_source_rows"] = pd.Series(dtype=int)
        out["source_config_labels"] = pd.Series(dtype=str)
        return out

    work = df.copy()
    # On first entry ``config`` is the worksheet label.  On an already
    # canonical frame it is the replicate-specific id and ``curve_group``
    # carries the worksheet/configuration group.
    if "curve_group" in work.columns:
        work["_source_config"] = work["curve_group"].astype(str)
        work["curve_group"] = work["curve_group"].map(canonical_curve_group)
    else:
        work["_source_config"] = work["config"].astype(str)
        work["curve_group"] = work["_source_config"].map(canonical_curve_group)
    work["replicate"] = work["replicate"].astype(str).str.strip()
    if bool((work["replicate"] == "").any()):
        raise ValueError("OEDI preprocessing found an empty replicate label")

    _validate_twin_equivalence(work)
    # Keep the chosen canonical worksheet.  A and B remain separate because
    # the drop is by worksheet label, not by group/current aggregation.
    work = work[work["_source_config"] != TWIN_ALIAS].copy()
    work["J_nominal_Acm2"] = work["J_Acm2"].astype(float).round(current_decimals)
    work["J_Acm2"] = work["J_nominal_Acm2"].astype(float)
    # The declared protocol is nominal-current based: identify the replicate,
    # round away acquisition jitter, then apply the operational window. Raw-J
    # filtering would wrongly drop nominal 0.10 and some 3.00 A cm-2 set points.
    if j_min is not None:
        work = work[work["J_nominal_Acm2"] >= float(j_min)].copy()
    if j_max is not None:
        work = work[work["J_nominal_Acm2"] <= float(j_max)].copy()
    work["config"] = [canonical_curve_id(g, r)
                      for g, r in zip(work["curve_group"], work["replicate"])]

    keys = ["config", "J_nominal_Acm2"]
    dup = work.duplicated(keys, keep=False)
    if bool(dup.any()):
        bad = work.loc[dup, ["config", "replicate", "J_Acm2"]]
        raise AssertionError(
            "a real OEDI replicate contains repeated nominal-current rows:\n"
            + bad.to_string(index=False)
        )

    work["n_source_rows"] = 1
    work["source_config_labels"] = work["curve_group"].astype(str)
    twin_mask = work["curve_group"] == CANONICAL_TWIN
    work.loc[twin_mask, "n_source_rows"] = 2
    work.loc[twin_mask, "source_config_labels"] = _joined_unique(
        [CANONICAL_TWIN, TWIN_ALIAS])
    if "source" not in work.columns:
        work["source"] = HOME

    order = [c for c in (
        "source", "lab", "config", "curve_group", "replicate", "T_K", "P_bar",
        "J_Acm2", "V_cell_V", "J_nominal_Acm2", "n_source_rows",
        "source_config_labels", "HFR_Ohmcm2", "loading_mgIr_cm2",
    ) if c in work.columns]
    return (work[order].sort_values(["curve_group", "replicate", "J_Acm2"])
            .reset_index(drop=True))


def load_canonical_oedi(
    path: str | Path = OEDI_WORKBOOK,
    *,
    j_min: float = OPERATIONAL_J_MIN,
    j_max: float = OPERATIONAL_J_MAX,
) -> pd.DataFrame:
    """Load the authoritative 12-curve nominal-window OEDI analysis table."""
    return preprocess_oedi_curves(
        load_oedi_workbook_rows(path), j_min=j_min, j_max=j_max)


def canonical_oedi_fingerprint(df: pd.DataFrame) -> str:
    """Hash the canonical OEDI values together with preprocessing semantics."""
    oedi = (df[df["source"] == HOME].copy()
            if "source" in df.columns else df.copy())
    oedi = preprocess_oedi_curves(oedi)
    columns = [c for c in (
        "source", "config", "curve_group", "replicate", "T_K", "P_bar",
        "J_Acm2", "V_cell_V", "HFR_Ohmcm2", "loading_mgIr_cm2",
    ) if c in oedi.columns]
    frame = oedi[columns].sort_values(
        [c for c in ("source", "curve_group", "replicate", "J_Acm2")
         if c in columns]).reset_index(drop=True)
    payload = frame.to_csv(index=False, float_format="%.17g", na_rep="<NA>")
    digest = hashlib.sha256()
    digest.update(PREPROCESSING_PROTOCOL.encode("utf-8"))
    digest.update(b"\n")
    digest.update(payload.encode("utf-8"))
    return digest.hexdigest()


def resolve_curve_group(df: pd.DataFrame, target: object) -> str:
    """Resolve a raw label or replicate-specific target id to its group."""
    text = str(target)
    oedi = (df[df["source"] == HOME] if "source" in df.columns else df)
    if {"config", "curve_group"}.issubset(oedi.columns):
        hits = oedi.loc[oedi["config"].astype(str) == text, "curve_group"].unique()
        if len(hits) > 1:
            raise AssertionError(f"target curve id maps to multiple groups: {text}")
        if len(hits) == 1:
            return canonical_curve_group(hits[0])
    parsed = canonical_curve_group(text)
    if "curve_group" in oedi.columns:
        groups = set(oedi["curve_group"].astype(str).map(canonical_curve_group))
        if parsed not in groups:
            raise KeyError(f"unknown OEDI target/group: {text}")
    return parsed


def assign_equal_group_fit_weight(
    df: pd.DataFrame,
    *,
    source_col: str = "source",
    group_col: str = "curve_group",
    weight_col: str = FIT_WEIGHT_COLUMN,
) -> pd.DataFrame:
    """Give every ``(source, curve_group)`` equal total fit weight.

    This is reusable for single- and multi-source priors.  Row weights retain
    mean one, so the relative scale of the fit-data and L2 residual blocks is
    unchanged while replicate-rich or densely sampled groups cannot dominate.
    """
    missing = [c for c in (source_col, group_col) if c not in df.columns]
    if missing:
        raise ValueError(f"group weighting missing columns: {missing}")
    out = df.copy()
    if out.empty:
        out[weight_col] = pd.Series(dtype=float)
        return out
    keys = [source_col, group_col]
    sizes = out.groupby(keys, dropna=False)[group_col].transform("size").astype(float)
    n_groups = int(out.groupby(keys, dropna=False).ngroups)
    out[weight_col] = len(out) / (n_groups * sizes)
    totals = out.groupby(keys, dropna=False)[weight_col].sum().to_numpy(dtype=float)
    if not np.allclose(totals, totals[0]) or not np.isclose(out[weight_col].mean(), 1.0):
        raise AssertionError("fit weights are not equal-total per source/configuration group")
    return out


def prepare_oedi_prior_rows(
    all_df: pd.DataFrame,
    *,
    exclude_curve_group: object | None = None,
    j_min: float = 0.1,
    j_max: float = 3.0,
    equal_curve_weight: bool = True,
) -> pd.DataFrame:
    """Return OEDI prior rows, optionally excluding a whole target group.

    ``equal_curve_weight`` is retained as a public argument name for backward
    compatibility; weighting is now equal per configuration group, not per
    replicate curve.
    """
    oedi = (all_df[all_df["source"] == HOME].copy()
            if "source" in all_df.columns else all_df.copy())
    oedi = preprocess_oedi_curves(oedi)
    if exclude_curve_group is not None:
        group = resolve_curve_group(oedi, exclude_curve_group)
        oedi = oedi[oedi["curve_group"] != group]
    oedi = oedi[(oedi["J_Acm2"] >= j_min) & (oedi["J_Acm2"] <= j_max)].copy()

    if equal_curve_weight:
        oedi = assign_equal_group_fit_weight(oedi)
    return oedi.reset_index(drop=True)


def validate_canonical_oedi(df: pd.DataFrame) -> dict[str, int]:
    """Validate replicate-curve, group and nominal-current invariants."""
    oedi = df[df["source"] == HOME] if "source" in df.columns else df
    required = {"config", "curve_group", "replicate", "J_Acm2"}
    missing = sorted(required.difference(oedi.columns))
    if missing:
        raise AssertionError(f"canonical OEDI data missing columns: {missing}")
    n_groups = int(oedi["curve_group"].nunique())
    n_curves = int(oedi["config"].nunique())
    if n_groups != 7 or n_curves != 12:
        raise AssertionError(
            f"expected 12 replicate curves nested in 7 groups, found {n_curves}/{n_groups}")
    if len(oedi) != 142:
        raise AssertionError(f"expected 142 nominal-current rows, found {len(oedi)}")
    if bool(oedi.duplicated(["config", "J_Acm2"], keep=False).any()):
        raise AssertionError("canonical OEDI data contain repeated within-curve nominal currents")
    mapping = oedi.groupby("config")["curve_group"].nunique()
    if not bool((mapping == 1).all()):
        raise AssertionError("a replicate-specific curve id maps to multiple groups")
    curves_per_group = oedi.groupby("curve_group")["config"].nunique()
    if sorted(curves_per_group.tolist()) != [1, 1, 2, 2, 2, 2, 2]:
        raise AssertionError(f"unexpected replicate nesting: {curves_per_group.to_dict()}")
    if TWIN_ALIAS in set(oedi["curve_group"].astype(str)):
        raise AssertionError("bit-identical twin alias survived canonicalization")
    return {
        "n_unique_curves": n_curves,
        "n_configuration_groups": n_groups,
        "n_nominal_points": int(len(oedi)),
    }
