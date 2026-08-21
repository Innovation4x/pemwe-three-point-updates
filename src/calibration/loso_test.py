"""
Leave-One-Source-Out (LOSO) cross-validation across 4 public-measured PEMWE sources.

Sources:
  #1 OEDI 8567 (Nel/NREL H2NEW)   - in the paper; used to fit V_base prior
  #2 NREL ARIES MC250 (OEDI 8586) - new (this session)
  #3 UCT Prague WSe2 (Zenodo 13889802) - new (this session)
  #4 CharlesU_2024 Ti-supported Ir family (Zenodo 14545131) - new (this session)

Protocol:
  For each held-out source S:
    1. Re-fit V_base prior on the UNION of all OTHER sources' raw points
       (this is the proper LOSO: source S is never touched during prior fit).
    2. For each curve in S, take 3 anchor points (low2+high1: 2 lowest J
       + 1 highest J) as train, the rest as test.
    3. Run fit_all_baselines to obtain RidgeCorrection prediction; report
       RMSE on the held-out test points of each curve.
    4. Aggregate per source: median RMSE, mean RMSE, 95% IQR.

Output:
  results/loso_results.json   - per-curve detail + per-source aggregate
  results/loso_results.csv    - flat per-curve table
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from calibration.step3_multi_lit_external import (  # noqa: E402
    load_oedi, load_base_params, fit_split_prior, v_base,
    fit_all_baselines, rmse_mV)
from calibration.oedi_preprocessing import (  # noqa: E402
    preprocess_oedi_curves, validate_canonical_oedi)


def load_all_sources():
    """Return one row per source curve and nominal-current point.

    OEDI A/B replicate curves remain separate, nested in seven canonical
    configuration groups. The bit-identical 30 wt% twin worksheet is
    represented once without merging its A and B replicates.
    """
    # Source #1
    oedi = load_oedi().copy()
    oedi["source"] = "OEDI_8567"
    oedi["lab"] = "NREL_Nel"
    if "config" not in oedi.columns:
        oedi["config"] = "OEDI_cell_" + oedi.index.astype(str)
    oedi = preprocess_oedi_curves(oedi)
    validate_canonical_oedi(oedi)
    common_cols = ["source", "lab", "config", "curve_group", "replicate", "T_K", "P_bar",
                   "J_Acm2", "V_cell_V", "J_nominal_Acm2", "n_source_rows",
                   "source_config_labels"]

    def _ingest(json_path, src_name, lab, T_key="T_K", P_key="P_bar_abs"):
        d = json.loads(Path(json_path).read_text(encoding="utf-8"))
        cc = d["common_conditions"]
        T_K = float(cc.get(T_key, cc.get("T_K_inlet_mean", 353.15)))
        P_bar = float(cc.get(P_key, cc.get("P_bar_abs_outlet_mean", 1.0)))
        rows = []
        for c in d["curves"]:
            for pt in c["data"]:
                rows.append({"source": src_name, "lab": lab, "config": c["id"],
                             "T_K": T_K, "P_bar": P_bar,
                             "J_Acm2": float(pt["J_Acm2"]),
                             "V_cell_V": float(pt["V_cell_V"])})
        out = pd.DataFrame(rows)
        out["curve_group"] = out["config"].astype(str)
        out["replicate"] = "single"
        out["J_nominal_Acm2"] = out["J_Acm2"]
        out["n_source_rows"] = 1
        out["source_config_labels"] = out["config"].astype(str)
        return out[common_cols]

    src2 = _ingest("data/external/nrel_aries_mc250_polarization.json",
                   "NREL_MC250", "NREL_ARIES",
                   T_key="T_K_inlet_mean", P_key="P_bar_abs_outlet_mean")
    src3 = _ingest("data/external/uct_prague_wse2_polarization.json",
                   "UCT_Prague_2024", "UCT_Prague")
    src4 = _ingest("data/external/charlesu_ti_iro2_polarization.json",
                   "CharlesU_2024", "CharlesU_Prague")

    return pd.concat([oedi[common_cols], src2, src3, src4], ignore_index=True)


def anchor_protocol_rmse(curve_df, p, seed=42):
    """low2+high1 anchor: 2 lowest J + 1 highest J as train; rest as test."""
    cdf = curve_df.sort_values("J_Acm2").reset_index(drop=True)
    n = len(cdf)
    if n < 5:
        return {"n_points": n, "skip_reason": "too few points"}
    train_idx = [0, 1, n - 1]
    test_idx = [i for i in range(n) if i not in train_idx]
    tr = cdf.iloc[train_idx].reset_index(drop=True)
    te = cdf.iloc[test_idx].reset_index(drop=True)
    # Uncorrected baseline (V_base prior with no correction)
    te = te.copy()
    te["V_base"] = v_base(te, p)
    uncorr_rmse = float(np.sqrt(np.mean((te["V_cell_V"] - te["V_base"])**2)) * 1000)
    try:
        preds = fit_all_baselines(tr, te, p, seed=seed)
    except Exception as e:
        return {"n_points": n, "skip_reason": f"baseline-fit error: {e}"}
    y = te["V_cell_V"].values
    out = {"n_points": n, "n_train": 3, "n_test": len(te),
           "uncorr_rmse_mV": round(uncorr_rmse, 3)}
    for key, name in [("RidgeCorrection", "ridge_anchor_rmse_mV"),
                       ("BayesianCorrection", "bayes_anchor_rmse_mV"),
                       ("ResidualGPR_J_config", "rgpr_anchor_rmse_mV"),
                       ("PhysicsMeanGPR_J_config", "pmgpr_anchor_rmse_mV"),
                       ("Linear_J", "linearJ_rmse_mV"),
                       ("GPR_J", "gpr_J_rmse_mV")]:
        if key in preds:
            out[name] = round(float(rmse_mV(preds[key], y)), 3)
    return out


def loso_run(all_df):
    """For each source, refit prior on the others, then anchor-protocol each curve in source."""
    base_params = load_base_params()
    sources = sorted(all_df["source"].unique())
    all_results = []
    per_source = {}

    for held in sources:
        print(f"\n{'='*78}")
        print(f"LOSO fold: HELD OUT = {held}")
        print(f"{'='*78}")
        prior_df = all_df[all_df["source"] != held].copy()
        test_df = all_df[all_df["source"] == held].copy()
        # Renormalize columns for prior fit (it needs J_Acm2 in [0.1, 3])
        prior_fit_df = prior_df[(prior_df["J_Acm2"] >= 0.1) &
                                 (prior_df["J_Acm2"] <= 3.0)].reset_index(drop=True)
        print(f"  prior set:  {len(prior_fit_df):>5d} pts from {prior_df['source'].nunique()} sources / "
              f"T={prior_fit_df['T_K'].min():.1f}-{prior_fit_df['T_K'].max():.1f}K / "
              f"P={prior_fit_df['P_bar'].min():.2f}-{prior_fit_df['P_bar'].max():.2f} bar")
        p = fit_split_prior(prior_fit_df, base_params)
        print(f"  prior fit:  E_rev0={p['E_rev0_V']:.4f} V, "
              f"alpha_a={p['alpha_a']:.3f}, "
              f"j0_a={p['j0_a_Acm2']:.2e} A/cm2, "
              f"R_contact={p['R_contact_Ohmcm2']*1e3:.2f} mOhm·cm2")

        curve_rmses_ridge = []
        curve_rmses_bayes = []
        curve_uncorr = []
        for cfg, cdf in test_df.groupby("config"):
            r = anchor_protocol_rmse(cdf, p)
            r.update({"source": held, "config": cfg})
            all_results.append(r)
            tag = r.get("skip_reason", "OK")
            print(f"    {cfg:<46s}  n={r['n_points']:>3d}  "
                  f"uncorr={r.get('uncorr_rmse_mV','--'):>7}  "
                  f"ridge={r.get('ridge_anchor_rmse_mV','--'):>7}  "
                  f"bayes={r.get('bayes_anchor_rmse_mV','--'):>7}  {tag}")
            if "ridge_anchor_rmse_mV" in r:
                curve_rmses_ridge.append(r["ridge_anchor_rmse_mV"])
                curve_rmses_bayes.append(r.get("bayes_anchor_rmse_mV", float("nan")))
                curve_uncorr.append(r["uncorr_rmse_mV"])

        if curve_rmses_ridge:
            arr = np.array(curve_rmses_ridge)
            ub = np.array(curve_uncorr)
            per_source[held] = {
                "n_curves_tested": len(curve_rmses_ridge),
                "n_curves_total":  test_df["config"].nunique(),
                "uncorr_median_mV": round(float(np.median(ub)), 2),
                "uncorr_mean_mV": round(float(np.mean(ub)), 2),
                "ridge_median_mV": round(float(np.median(arr)), 2),
                "ridge_mean_mV": round(float(np.mean(arr)), 2),
                "ridge_iqr_mV": [round(float(np.percentile(arr, 25)), 2),
                                  round(float(np.percentile(arr, 75)), 2)],
                "ridge_min_mV": round(float(arr.min()), 2),
                "ridge_max_mV": round(float(arr.max()), 2),
                "prior_params": {k: float(v) for k, v in p.items()},
            }
            print(f"  >>> {held} aggregate: ridge median {np.median(arr):.2f} mV "
                  f"(mean {np.mean(arr):.2f}, IQR [{np.percentile(arr,25):.2f}, "
                  f"{np.percentile(arr,75):.2f}], n={len(arr)})")
    return per_source, all_results


def main():
    all_df = load_all_sources()
    print(f"Unified dataset: {len(all_df)} pts / {all_df['config'].nunique()} configs / "
          f"{all_df['source'].nunique()} sources")
    per_source, all_results = loso_run(all_df)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = {
        "purpose": "LOSO test across 4 measured PEMWE sources",
        "sources": ["OEDI_8567", "NREL_MC250", "UCT_Prague_2024", "CharlesU_2024"],
        "protocol": "For each held-out source S: refit V_base prior on all OTHER "
                    "sources, then apply low2+high1 anchor protocol (Ridge correction) "
                    "to each curve in S; report uncorrected and corrected RMSE.",
        "per_source": per_source,
        "per_curve": all_results,
    }
    (out_dir / "loso_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(all_results).to_csv(out_dir / "loso_results.csv", index=False)
    print(f"\nsaved: {out_dir / 'loso_results.json'}")
    print(f"saved: {out_dir / 'loso_results.csv'}")

    print(f"\n{'='*78}\nLOSO SUMMARY\n{'='*78}")
    print(f"  {'source':<22s}  {'n_curves':>8s}  {'uncorr_med':>11s}  "
          f"{'ridge_med':>10s}  {'IQR':>16s}")
    print("  " + "-" * 76)
    for s, d in per_source.items():
        iqr = f"[{d['ridge_iqr_mV'][0]:.1f}, {d['ridge_iqr_mV'][1]:.1f}]"
        print(f"  {s:<22s}  {d['n_curves_tested']:>8d}  "
              f"{d['uncorr_median_mV']:>9.1f} mV  "
              f"{d['ridge_median_mV']:>8.2f} mV  {iqr:>16s}")


if __name__ == "__main__":
    main()
