"""
src/calibration/step3_multi_lit_external.py
STEP 3 EXP-S3-10: digitized PEMWE external validation (D1-D5 only).

Loads the current curated WebPlotDigitizer JSONs in data/external:
Bernt 2018, Bernt 2020, Martin 2022, Parimuha 2025, and Klose 2020.
Suermann 2017 (D7) is archived/unused and is not loaded by this script.
Official D1-D5 data block: 392 points / 16 configs / 5 papers / 4 labs.
D1 Bernt_2018 contribution: 4 configs / 62 points / TUM.

Setup:
  - V_base calibrated on OEDI only (no leakage)
  - K=1 and K=2 few-shot adaptation from external points
  - Leave-K-out CV across all combinations

Output: results/calibration/step3_multi_lit_external.json
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
import xgboost as xgb

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.pem_model import (  # noqa: E402
    PEMParams, V_cell, eta_act_anode, normalize_pem_parameter_aliases)
from calibration.oedi_preprocessing import load_canonical_oedi  # noqa: E402

OEDI_CSV = ROOT / "gpt-test" / "oedi_operational_config_labeled.csv"  # legacy provenance only
PARAMS_JSON = ROOT / "data" / "calibration" / "oedi_h2new_params.json"
RESULTS = ROOT / "results" / "calibration"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------
# External cross-vendor data (WebPlotDigitizer manual extraction, 2026-05-28)
# Loaded from data/external/*_polarization.json. Each curve = one distinct
# config (membrane x loading x pressure x compression). Current D1-D5
# curated set: 392 points / 16 configs / 5 papers / 4 labs.
#
# NOTE on pressure: differential cells (Bernt 2020, Martin 2022) report cathode
# H2 partial pressure with anode at ambient. The PEM V_base uses a balanced
# Nernst term ln(P^1.5); the balanced-vs-differential offset is J-independent
# and is fully absorbed by the per-config b_config correction, so few-shot RMSE
# is invariant to this choice.
# ----------------------------------------------------------------------
EXT_DIR = ROOT / "data" / "external"
EXTERNAL_FILES = {
    "Bernt_2018": ("bernt_2018_polarization.json", "TUM"),
    "Bernt_2020": ("bernt_2020_polarization.json", "TUM"),
    "Martin_2022": ("martin_2022_polarization.json", "FZ_Julich"),
    "Parimuha_2025": ("parimuha_2025_polarization.json", "NREL"),
    # Klose 2020 (Freiburg) — membrane-chemistry diversity (sPPS vs Nafion), 80C.
    # Provenance: WebPlotDigitizer manual digitization of Fig 3a (~+/-5 mV), 2026-05-28
    # (see klose_2020_polarization.json: extraction / data_provenance). V0 gate: figure overlay + repeatability.
    "Klose_2020": ("klose_2020_polarization.json", "Freiburg"),
}


def load_external():
    rows = []
    for paper, (fn, lab) in EXTERNAL_FILES.items():
        fp = EXT_DIR / fn
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        cc = d.get("common_conditions", {})
        T_K = float(cc.get("T_K", 353.15))
        for c in d["curves"]:
            cfg = c.get("config", {}) or {}
            P = cfg.get("cathode_P_bar", cfg.get("P_bar", cc.get("P_bar", 1.0)))
            mode = cfg.get("pressure_mode", cc.get("pressure_mode", "balanced/ambient"))
            for pt in c.get("data", []):
                if "V_cell_V" not in pt:
                    continue
                rows.append({
                    "source": paper, "lab": lab, "config": c["id"],
                    "T_K": T_K, "P_bar": float(P), "pressure_mode": mode,
                    "J_Acm2": float(pt["J_Acm2"]), "V_cell_V": float(pt["V_cell_V"]),
                })
    return pd.DataFrame(rows)


EXTERNAL = load_external()


# ----------------------------------------------------------------------
# Shared helpers (copied from step3_main)
# ----------------------------------------------------------------------
def load_oedi():
    """Load replicate-aware nominal-window OEDI data from the raw workbook.

    The historical 145-row CSV applied the window to jittered measured current
    and is retained only as provenance; it is not an analysis input.
    """
    return load_canonical_oedi()


def normalize_parameter_aliases(p):
    """Backward-compatible public wrapper for central alias normalization."""
    return normalize_pem_parameter_aliases(p)


def load_base_params():
    p = json.loads(PARAMS_JSON.read_text())["representative_for_MATLAB_NREL"]
    numeric = {k: float(v) for k, v in p.items() if isinstance(v, (int, float))}
    return normalize_parameter_aliases(numeric)


def to_pem_params(p):
    pp = PEMParams()
    for k, v in normalize_parameter_aliases(p).items():
        if hasattr(pp, k):
            setattr(pp, k, v)
    return pp


def v_base(df, p):
    pp = to_pem_params(p)
    return V_cell(df["T_K"].values, df["P_bar"].values, df["J_Acm2"].values, pp)


def eta_a_base(df, p):
    pp = to_pem_params(p)
    return eta_act_anode(df["T_K"].values, df["J_Acm2"].values, pp)


def fit_split_prior(prior_df, p0, *, reg_weight=0.15, centre=None):
    """Fit the four free source-prior coordinates.

    ``p0`` supplies the fixed coordinates and the default initialization/L2 centre.
    ``centre`` and ``reg_weight`` are exposed for the OEDI upstream-centre
    sensitivity audit; all benchmark callers retain the historical defaults.
    """
    p = {k: float(v) for k, v in p0.items()}
    if len(prior_df) < 4:
        return p
    centre_p = p if centre is None else {k: float(v) for k, v in centre.items()}
    theta0 = np.array([centre_p["E_rev0_V"], math.log(centre_p["j0_a_Acm2"]),
                        centre_p["alpha_a"], centre_p["R_contact_Ohmcm2"]])
    lo = np.array([1.05, math.log(1e-14), 0.8, 0.0])
    hi = np.array([1.32, math.log(1e-8), 5.0, 0.20])
    reg_scale = np.array([0.04, 2.0, 0.8, 0.03])
    reg_weight = float(reg_weight)
    if reg_weight < 0:
        raise ValueError("reg_weight must be non-negative")
    y = prior_df["V_cell_V"].values
    # Canonical preprocessing optionally supplies mean-one weights whose total
    # is equal for every (source, configuration group). Other callers retain the
    # historical unweighted behaviour.
    fit_weight = np.asarray(prior_df.get("_curve_fit_weight", 1.0), dtype=float)
    if fit_weight.ndim == 0:
        fit_weight = np.full(len(prior_df), float(fit_weight))
    if fit_weight.shape != (len(prior_df),):
        raise ValueError("fit weights must have one value per prior row")
    if not np.all(np.isfinite(fit_weight)) or np.any(fit_weight <= 0):
        raise ValueError("fit weights must be finite and strictly positive")
    sqrt_weight = np.sqrt(fit_weight)
    def residual(theta):
        pp = {k: float(v) for k, v in p.items()}
        pp["E_rev0_V"] = float(theta[0])
        pp["j0_a_Acm2"] = float(np.exp(theta[1]))
        pp["alpha_a"] = float(theta[2])
        pp["R_contact_Ohmcm2"] = float(theta[3])
        pred = v_base(prior_df, pp)
        return np.concatenate([(pred - y) * 1000.0 * sqrt_weight,
                                reg_weight * ((theta - theta0) / reg_scale)])
    sol = least_squares(residual, theta0, bounds=(lo, hi), max_nfev=5000)
    p["E_rev0_V"] = float(sol.x[0])
    p["j0_a_Acm2"] = float(np.exp(sol.x[1]))
    p["alpha_a"] = float(sol.x[2])
    p["R_contact_Ohmcm2"] = float(sol.x[3])
    return p


class InversePINN(nn.Module):
    def __init__(self, n_cfg):
        super().__init__()
        self.raw_b = nn.Parameter(torch.zeros(n_cfg))
        self.raw_r = nn.Parameter(torch.zeros(n_cfg))
        self.raw_a = nn.Parameter(torch.zeros(n_cfg))
    def forward(self, vb, eta, j, c):
        b = 0.08 * torch.tanh(self.raw_b[c])
        dr = 0.04 * torch.tanh(self.raw_r[c])
        a = 0.20 * torch.tanh(self.raw_a[c])
        return vb + b + dr * (j - 1.5) + a * eta
    def reg(self):
        return self.raw_b.square().mean() + self.raw_r.square().mean() + self.raw_a.square().mean()


def train_inv(train_df, cfg2i, p, seed=0, epochs=3000, lr=0.03, reg_weight=2e-4):
    torch.manual_seed(seed)
    vb = torch.tensor(v_base(train_df, p), dtype=torch.float32, device=DEVICE)
    eta = torch.tensor(eta_a_base(train_df, p), dtype=torch.float32, device=DEVICE)
    j = torch.tensor(train_df["J_Acm2"].values, dtype=torch.float32, device=DEVICE)
    c = torch.tensor([cfg2i[x] for x in train_df["config"]], dtype=torch.long, device=DEVICE)
    y = torch.tensor(train_df["V_cell_V"].values, dtype=torch.float32, device=DEVICE)
    model = InversePINN(len(cfg2i)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = (model(vb, eta, j, c) - y).square().mean() + reg_weight * model.reg()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def predict_inv(model, df, cfg2i, p):
    vb = torch.tensor(v_base(df, p), dtype=torch.float32, device=DEVICE)
    eta = torch.tensor(eta_a_base(df, p), dtype=torch.float32, device=DEVICE)
    j = torch.tensor(df["J_Acm2"].values, dtype=torch.float32, device=DEVICE)
    c = torch.tensor([cfg2i[x] for x in df["config"]], dtype=torch.long, device=DEVICE)
    model.eval()
    with torch.no_grad():
        return model(vb, eta, j, c).cpu().numpy()


def onehot(df, cfgs):
    arr = np.zeros((len(df), len(cfgs)))
    for i, c in enumerate(df["config"]):
        if c in cfgs:
            arr[i, cfgs.index(c)] = 1.0
    return arr


def features(df, cfgs, p, mode):
    j = df[["J_Acm2"]].values
    oh = onehot(df, cfgs)
    if mode == "J": return j
    if mode == "J_config": return np.hstack([j, oh])
    if mode == "J_config_Vbase":
        vb = v_base(df, p).reshape(-1, 1)
        return np.hstack([j, vb, oh])
    raise ValueError(mode)


def correction_basis(df, cfgs, p):
    oh = onehot(df, cfgs)
    eta = eta_a_base(df, p).reshape(-1, 1)
    jc = (df["J_Acm2"].values - 1.5).reshape(-1, 1)
    return np.hstack([oh, oh * jc, oh * eta])


def fit_all_baselines(train_df, test_df, p, seed=42):
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    y = train_df["V_cell_V"].values
    preds = {}
    for mode in ["J", "J_config", "J_config_Vbase"]:
        Xtr = features(train_df, cfgs, p, mode)
        Xte = features(test_df, cfgs, p, mode)
        try:
            gpr = GaussianProcessRegressor(
                kernel=RBF(1.0) + WhiteKernel(1e-4),
                normalize_y=True, random_state=seed, n_restarts_optimizer=1)
            gpr.fit(Xtr, y); preds[f"GPR_{mode}"] = gpr.predict(Xte)
        except Exception:
            preds[f"GPR_{mode}"] = np.full(len(test_df), np.nan)
    residual = y - v_base(train_df, p)
    Xtr = features(train_df, cfgs, p, "J_config")
    Xte = features(test_df, cfgs, p, "J_config")
    for name, normalize in [("ResidualGPR_J_config", True), ("PhysicsMeanGPR_J_config", False)]:
        try:
            gpr = GaussianProcessRegressor(
                kernel=RBF(1.0) + WhiteKernel(1e-5),
                normalize_y=normalize, random_state=seed + 100, n_restarts_optimizer=1)
            gpr.fit(Xtr, residual)
            preds[name] = v_base(test_df, p) + gpr.predict(Xte)
        except Exception:
            preds[name] = np.full(len(test_df), np.nan)
    Btr = correction_basis(train_df, cfgs, p)
    Bte = correction_basis(test_df, cfgs, p)
    for name, model in [
        ("BayesianCorrection", BayesianRidge(fit_intercept=False)),
        ("RidgeCorrection", Ridge(alpha=1e-2, fit_intercept=False)),
    ]:
        try:
            model.fit(Btr, residual)
            preds[name] = v_base(test_df, p) + model.predict(Bte)
        except Exception:
            preds[name] = np.full(len(test_df), np.nan)
    Xtr = features(train_df, cfgs, p, "J_config_Vbase")
    Xte = features(test_df, cfgs, p, "J_config_Vbase")
    try:
        rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed, n_jobs=-1)
        rf.fit(Xtr, y); preds["RF_J_config_Vbase"] = rf.predict(Xte)
    except Exception:
        preds["RF_J_config_Vbase"] = np.full(len(test_df), np.nan)
    try:
        xgr = xgb.XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.03,
                                tree_method="hist", random_state=seed, n_jobs=-1)
        xgr.fit(Xtr, y); preds["XGB_J_config_Vbase"] = xgr.predict(Xte)
    except Exception:
        preds["XGB_J_config_Vbase"] = np.full(len(test_df), np.nan)
    if len(train_df) >= 2:
        try:
            lin = LinearRegression(); lin.fit(train_df[["J_Acm2"]].values, y)
            preds["Linear_J"] = lin.predict(test_df[["J_Acm2"]].values)
        except Exception:
            preds["Linear_J"] = np.full(len(test_df), np.nan)
    return preds


def rmse_mV(pred, y):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(y)) ** 2))) * 1000


def _aggregate(rmse_list):
    """rmse_list: list of {model: rmse_mV}. Return {model: {mean, std, n}}."""
    models = sorted(set(k for r in rmse_list for k in r.keys()))
    agg = {}
    for m in models:
        vals = [r[m] for r in rmse_list if m in r and not np.isnan(r[m])]
        if vals:
            agg[m] = {"mean_mV": round(float(np.mean(vals)), 3),
                      "std_mV": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3),
                      "n": len(vals)}
    return agg


def config_ksweep(cfg_df, p, cfg2i, K_list, mode="random", n_combos=10, rng=None):
    """K-sweep within one config. mode='random' (subsets) or 'lowJ' (extrapolation).
    Returns {K: list of per-split {model: rmse_mV}}."""
    from math import comb
    n = len(cfg_df)
    order = np.argsort(cfg_df["J_Acm2"].values)
    out = {}
    for K in K_list:
        if K >= n:
            continue
        if mode == "lowJ":
            combos = [tuple(int(i) for i in order[:K])]   # K lowest-J -> train; rest test
        else:
            if comb(n, K) <= n_combos:
                combos = list(combinations(range(n), K))
            else:
                seen, combos = set(), []
                while len(combos) < n_combos:
                    s = tuple(sorted(int(i) for i in rng.choice(n, size=K, replace=False)))
                    if s not in seen:
                        seen.add(s); combos.append(s)
        per = []
        for ci, tr in enumerate(combos):
            te = [i for i in range(n) if i not in tr]
            if not te:
                continue
            train_df = cfg_df.iloc[list(tr)].reset_index(drop=True)
            test_df = cfg_df.iloc[te].reset_index(drop=True)
            try:
                model = train_inv(train_df, cfg2i, p, seed=42 + ci, epochs=2000)
                preds = {"InversePINN": predict_inv(model, test_df, cfg2i, p)}
                preds.update(fit_all_baselines(train_df, test_df, p, seed=42 + ci))
                y = test_df["V_cell_V"].values
                per.append({k: rmse_mV(v, y) for k, v in preds.items()})
            except Exception as e:
                print(f"      combo {ci} failed: {e}")
        out[K] = per
    return out


# ----------------------------------------------------------------------
# Main: per-config cross-vendor few-shot validation (WebPlotDigitizer data)
# ----------------------------------------------------------------------
def main():
    print("=" * 70)
    print("STEP 3 EXP-S3-10: Cross-vendor external validation (WPD data)")
    print("=" * 70)
    df_oedi = load_oedi()
    p0 = load_base_params()
    p = fit_split_prior(df_oedi, p0)

    ext = EXTERNAL.copy()
    configs = sorted(ext["config"].unique())
    cfg2i = {c: i for i, c in enumerate(configs)}
    print(f"External: {len(ext)} points / {len(configs)} configs / "
          f"{ext['source'].nunique()} papers / {ext['lab'].nunique()} labs")
    for paper, g in ext.groupby("source"):
        print(f"  {paper:14s} lab={g['lab'].iloc[0]:9s} configs={g['config'].nunique()} "
              f"pts={len(g)} T={g['T_K'].iloc[0]:.0f}K P={sorted(g['P_bar'].unique())}")

    rng = np.random.default_rng(42)
    K_list = [1, 2, 3]
    out = {
        "purpose": (
            "EXP-S3-10 digitized PEMWE external validation "
            f"(D1-D5 WebPlotDigitizer, {len(ext)} pts / {len(configs)} configs / "
            f"{ext['source'].nunique()} papers / {ext['lab'].nunique()} labs; "
            "D1 Bernt_2018 = 4 configs / 62 points / TUM)"
        ),
        "data": {
            "n_points": int(len(ext)), "n_configs": len(configs),
            "n_papers": int(ext["source"].nunique()), "n_labs": int(ext["lab"].nunique()),
            "by_paper": {pp: {"configs": int(g["config"].nunique()), "points": int(len(g)),
                              "labs": g["lab"].iloc[0]} for pp, g in ext.groupby("source")},
        },
        "per_config": {},
        "by_lab": {},
        "overall": {"random": {}, "lowJ_extrapolation": {}},
    }

    # accumulate pooled per-split RMSEs for overall + per-lab aggregation
    pool = {"random": {K: [] for K in K_list}, "lowJ": {K: [] for K in K_list}}
    lab_pool = {}  # lab -> mode -> K -> list

    print("\n--- Per-config few-shot K-sweep (random subsets + low-J extrapolation) ---")
    for cfg in configs:
        cdf = ext[ext["config"] == cfg].reset_index(drop=True)
        lab = cdf["lab"].iloc[0]
        rand = config_ksweep(cdf, p, cfg2i, K_list, mode="random", n_combos=6, rng=rng)
        lowj = config_ksweep(cdf, p, cfg2i, K_list, mode="lowJ", rng=rng)
        out["per_config"][cfg] = {
            "lab": lab, "n_points": int(len(cdf)),
            "random": {f"K={K}": _aggregate(v) for K, v in rand.items() if v},
            "lowJ": {f"K={K}": _aggregate(v) for K, v in lowj.items() if v},
        }
        for K in K_list:
            pool["random"][K].extend(rand.get(K, []))
            pool["lowJ"][K].extend(lowj.get(K, []))
            lab_pool.setdefault(lab, {"random": {k: [] for k in K_list}, "lowJ": {k: [] for k in K_list}})
            lab_pool[lab]["random"][K].extend(rand.get(K, []))
            lab_pool[lab]["lowJ"][K].extend(lowj.get(K, []))
        # quick line: InversePINN vs best baseline at K=2 random
        a = out["per_config"][cfg]["random"].get("K=2", {})
        if a:
            inv = a.get("InversePINN", {}).get("mean_mV", float("nan"))
            base = sorted([(m, v["mean_mV"]) for m, v in a.items() if m != "InversePINN"],
                          key=lambda x: x[1])
            bstr = f"{base[0][0]}={base[0][1]:.1f}" if base else "-"
            print(f"  {cfg:42s} [{lab:9s}] K=2 rand: InvPINN={inv:5.1f}  best_base={bstr}")

    # overall pooled
    for mode_key, pkey in [("random", "random"), ("lowJ_extrapolation", "lowJ")]:
        for K in K_list:
            agg = _aggregate(pool[pkey][K])
            if agg:
                out["overall"][mode_key][f"K={K}"] = {"n_splits": len(pool[pkey][K]), "summary": agg}
    # per-lab pooled
    for lab, modes in lab_pool.items():
        out["by_lab"][lab] = {}
        for mk, pk in [("random", "random"), ("lowJ_extrapolation", "lowJ")]:
            out["by_lab"][lab][mk] = {}
            for K in K_list:
                agg = _aggregate(modes[pk][K])
                if agg:
                    out["by_lab"][lab][mk][f"K={K}"] = {"n_splits": len(modes[pk][K]), "summary": agg}

    print("\n--- OVERALL pooled across all configs ---")
    for mk in ["random", "lowJ_extrapolation"]:
        print(f"  [{mk}]")
        for K in K_list:
            d = out["overall"][mk].get(f"K={K}")
            if not d:
                continue
            agg = d["summary"]
            inv = agg.get("InversePINN", {})
            ranked = sorted([(m, v["mean_mV"]) for m, v in agg.items()], key=lambda x: x[1])[:4]
            rstr = ", ".join(f"{m}={mv:.1f}" for m, mv in ranked)
            print(f"    K={K} (n={d['n_splits']:3d}): InvPINN={inv.get('mean_mV', float('nan')):5.1f}"
                  f"±{inv.get('std_mV', 0):.1f} | top4: {rstr}")

    out_json = RESULTS / "step3_multi_lit_external.json"
    out_json.write_text(json.dumps(out, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x)),
                         encoding="utf-8")
    print(f"\nsaved: {out_json}")


if __name__ == "__main__":
    main()
