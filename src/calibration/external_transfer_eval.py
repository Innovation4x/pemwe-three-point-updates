"""
Generic EXTERNAL-target transfer evaluation under the paper's exact protocol.

Runs any measured external PEMWE polarization source (ingest-JSON schema, as used by
loso_test._ingest / brundiers_polarization.json) through the identical frozen-prior
low2+high1 anchor (K=3) Ridge-correction pipeline used for the published 4x4 matrix:
priors are fitted on the existing measured sources only (the external target never
enters any prior fit -> strictly held out), then anchor_protocol_rmse per curve.

Usage:
  python src/calibration/external_transfer_eval.py <ingest.json> <source_name> <out_name>
e.g.
  python src/calibration/external_transfer_eval.py \
      data/external/krammer_2026_ruo2_pemwe_zenodo_18851479/krammer_polarization.json \
      Krammer_AIT_2026 krammer_transfer

Output: results/calibration/<out_name>.json
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.loso_test import load_all_sources, anchor_protocol_rmse   # noqa: E402
from calibration.step3_multi_lit_external import load_base_params, fit_split_prior  # noqa: E402

PRIORS = {
    "OEDI":      ["OEDI_8567"],
    "UCT":       ["UCT_Prague_2024"],
    "Charles":   ["CharlesU_2024"],
    "NREL30bar": ["NREL_MC250"],
    "dev3_80C1bar_leaveNRELout": ["OEDI_8567", "UCT_Prague_2024", "CharlesU_2024"],
    "all4":      ["OEDI_8567", "UCT_Prague_2024", "CharlesU_2024", "NREL_MC250"],
}


def load_target(json_path, source_name):
    d = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cc = d["common_conditions"]
    rows = []
    for c in d["curves"]:
        for pt in c["data"]:
            rows.append({"source": source_name, "lab": d.get("lab", source_name), "config": c["id"],
                         "T_K": float(cc["T_K"]), "P_bar": float(cc["P_bar_abs"]),
                         "J_Acm2": float(pt["J_Acm2"]), "V_cell_V": float(pt["V_cell_V"])})
    return pd.DataFrame(rows), d


def _fit_prior(all_df, sources, base):
    sdf = all_df[all_df["source"].isin(sources) &
                 (all_df["J_Acm2"] >= 0.1) & (all_df["J_Acm2"] <= 3.0)].copy()
    group_col = "curve_group" if "curve_group" in sdf.columns else "config"
    counts = sdf.groupby([sdf["source"].astype(str), sdf[group_col].astype(str)],
                         dropna=False)["J_Acm2"].transform("size").astype(float)
    n_groups = int(sdf.groupby(["source", group_col], dropna=False).ngroups)
    sdf["_curve_fit_weight"] = len(sdf) / (n_groups * counts)
    return fit_split_prior(sdf, base)


def main(json_path, source_name, out_name):
    all_df = load_all_sources()
    base = load_base_params()
    tgt, meta = load_target(json_path, source_name)
    cc = meta["common_conditions"]
    print(f"{source_name}: {len(tgt)} pts / {tgt['config'].nunique()} curves @ "
          f"{cc.get('T_C', '?')}C / {cc.get('P_bar_abs', '?')} bar (never in any prior)")

    pressure_note = cc.get("pressure_note")
    out = {
        "purpose": f"Prespecified full-curve evaluation of external measured target {source_name} "
                   "under the frozen-prior low2+high1 anchor Ridge protocol; the target is "
                   "strictly held out of every prior fit.",
        "target_source": {
            "source": source_name,
            "cond": f"{cc.get('T_C', '?')}C/{cc.get('P_bar_abs', '?')}bar",
            "pressure_note": pressure_note,
            "provenance": meta.get("doi_or_url"), "license": meta.get("license"),
            "provenance_type": meta.get("provenance_type"),
            "input_path": str(json_path),
            "n_curves": int(tgt["config"].nunique()), "n_pts": int(len(tgt)),
        },
        "metric": "prespecified full-curve low2+high1 anchor Ridge-correction RMSE [mV], median over curves",
        "prior_weighting": "equal total fit weight per (source, configuration group)",
        "per_prior": {},
    }

    for name, srcs in PRIORS.items():
        p = _fit_prior(all_df, srcs, base)
        rows = []
        print(f"\nprior = {name}")
        for cfg, cdf in tgt.groupby("config"):
            r = anchor_protocol_rmse(cdf, p)
            r["config"] = cfg
            rows.append(r)
            print(f"  {cfg:<28s} n={r['n_points']}  uncorr={r.get('uncorr_rmse_mV','--'):>8}  "
                  f"ridge={r.get('ridge_anchor_rmse_mV','--'):>8}")
        ridge = [r["ridge_anchor_rmse_mV"] for r in rows if "ridge_anchor_rmse_mV" in r]
        unc = [r["uncorr_rmse_mV"] for r in rows if "uncorr_rmse_mV" in r]
        out["per_prior"][name] = {
            "prior_sources": srcs,
            "prior_params": {k: float(v) for k, v in p.items()},
            "uncorr_median_mV": round(float(np.median(unc)), 2) if unc else None,
            "ridge_median_mV": round(float(np.median(ridge)), 2) if ridge else None,
            "ridge_min_max_mV": [round(float(min(ridge)), 2), round(float(max(ridge)), 2)] if ridge else None,
            "per_curve": rows,
        }
        if ridge:
            print(f"  >>> median: uncorr {np.median(unc):.1f} mV -> ridge {np.median(ridge):.2f} mV "
                  f"(range {min(ridge):.2f}-{max(ridge):.2f}, n={len(ridge)})")

    out_path = ROOT / "results" / "calibration" / f"{out_name}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
