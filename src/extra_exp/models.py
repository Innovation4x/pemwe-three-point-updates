"""
PIML-R-family models + comparison baselines for 4-condition experiments.

Aligned with the manuscript's existing code:
  - V_base = paper's V_cell (calibration.pem_model)  via to_pem_params
  - correction_basis = paper's config-one-hot basis [oh, oh*jc, oh*eta_a]
  - baseline features = paper's J / J_config / J_config_Vbase modes
  - rmse_mV = paper's metric (identical formula)

PIML-R family (config-onehot, paper-canonical):
  - PIML-R(Ridge)        (paper RidgeCorrection)
  - PIML-R(Bayes)        (paper BayesianCorrection)
  - PIML-R(RGPR)         (paper ResidualGPR_J_config)
  - PIML-R(PhysGPR)      (paper PhysicsMeanGPR_J_config)

Extrapolation-capable PIML-R (config-free, paper-extension):
  - PIML-R(Ridge)-glob   global basis [1, J, J^2, sig(J), T_z, P_z] for unseen configs
  - PIML-R(NN)           V_base + MLP residual (Deep Ensemble of 5 seeds)

Comparison baselines (paper-canonical):
  - GPR_J / GPR_J_config / GPR_J_config_Vbase  (sklearn)
  - RF_J_config_Vbase
  - XGB_J_config_Vbase
  - Linear_J
  - NN (pure MLP Deep Ensemble) -- our extrapolation baseline
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

# === paper-canonical imports ===
from calibration.pem_model import V_cell as _V_cell_paper, PEMParams
from calibration.step3_multi_lit_external import (
    v_base as v_base_paper,
    correction_basis as correction_basis_paper,
    features as features_paper,
    eta_a_base as eta_a_base_paper,
    onehot as onehot_paper,
    rmse_mV as rmse_mV_paper,
    to_pem_params,
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# V_base prior — IDENTICAL to paper
# ============================================================
def v_base(df, p):
    """V_base = paper's V_cell with to_pem_params mapping."""
    return v_base_paper(df, p)


def rmse_mV(pred, y):
    pred = np.asarray(pred, float); y = np.asarray(y, float)
    m = np.isfinite(pred)
    if m.sum() == 0: return float("nan")
    return float(np.sqrt(np.mean((pred[m] - y[m]) ** 2)) * 1000)


def mae_mV(pred, y):
    pred = np.asarray(pred, float); y = np.asarray(y, float)
    m = np.isfinite(pred)
    if m.sum() == 0: return float("nan")
    return float(np.mean(np.abs(pred[m] - y[m])) * 1000)


# ============================================================
# PIML-R config-onehot family — paper-canonical
# ============================================================
def piml_r_ridge_paper(train_df, test_df, p, alpha=1e-2):
    """Paper RidgeCorrection: residual = oh·a + oh·jc·b + oh·eta_a·c, Ridge."""
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    y = train_df["V_cell_V"].values - v_base(train_df, p)
    Btr = correction_basis_paper(train_df, cfgs, p)
    Bte = correction_basis_paper(test_df, cfgs, p)
    m = Ridge(alpha=alpha, fit_intercept=False); m.fit(Btr, y)
    return v_base(test_df, p) + m.predict(Bte)


def piml_r_bayes_paper(train_df, test_df, p):
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    y = train_df["V_cell_V"].values - v_base(train_df, p)
    Btr = correction_basis_paper(train_df, cfgs, p)
    Bte = correction_basis_paper(test_df, cfgs, p)
    m = BayesianRidge(fit_intercept=False); m.fit(Btr, y)
    return v_base(test_df, p) + m.predict(Bte)


def piml_r_rgpr_paper(train_df, test_df, p, seed=42, normalize_y=True):
    """Paper ResidualGPR (normalize_y=True) / PhysicsMeanGPR (False) over J_config feature."""
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, "J_config")
    Xte = features_paper(test_df, cfgs, p, "J_config")
    y_resid = train_df["V_cell_V"].values - v_base(train_df, p)
    gpr = GaussianProcessRegressor(
        kernel=RBF(1.0) + WhiteKernel(1e-5),
        normalize_y=normalize_y, random_state=seed + 100, n_restarts_optimizer=1)
    gpr.fit(Xtr, y_resid)
    return v_base(test_df, p) + gpr.predict(Xte)


def piml_r_phys_gpr_paper(train_df, test_df, p, seed=42):
    return piml_r_rgpr_paper(train_df, test_df, p, seed=seed, normalize_y=False)


# ============================================================
# Paper baselines (config-onehot)
# ============================================================
def gpr_baseline_paper(train_df, test_df, mode, p, seed=42):
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, mode)
    Xte = features_paper(test_df, cfgs, p, mode)
    y = train_df["V_cell_V"].values
    gpr = GaussianProcessRegressor(
        kernel=RBF(1.0) + WhiteKernel(1e-4),
        normalize_y=True, random_state=seed, n_restarts_optimizer=1)
    gpr.fit(Xtr, y); return gpr.predict(Xte)


def rf_paper(train_df, test_df, p, seed=42):
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, "J_config_Vbase")
    Xte = features_paper(test_df, cfgs, p, "J_config_Vbase")
    y = train_df["V_cell_V"].values
    m = RandomForestRegressor(n_estimators=300, max_depth=8,
                               random_state=seed, n_jobs=-1)
    m.fit(Xtr, y); return m.predict(Xte)


def xgb_paper(train_df, test_df, p, seed=42):
    if not _HAS_XGB: return np.full(len(test_df), np.nan)
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, "J_config_Vbase")
    Xte = features_paper(test_df, cfgs, p, "J_config_Vbase")
    y = train_df["V_cell_V"].values
    m = xgb.XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.03,
                          tree_method="hist", random_state=seed, n_jobs=-1)
    m.fit(Xtr, y); return m.predict(Xte)


def linear_paper(train_df, test_df):
    Xtr = train_df[["J_Acm2"]].values; Xte = test_df[["J_Acm2"]].values
    y = train_df["V_cell_V"].values
    m = LinearRegression(); m.fit(Xtr, y); return m.predict(Xte)


def fit_all_paper_canonical(train_df, test_df, p, seed=42, ridge_alpha=1e-2):
    """All paper-canonical sklearn models (config-onehot). Use for 1-A, 1-B."""
    preds = {}
    try: preds["PIML-R(Ridge)"] = piml_r_ridge_paper(train_df, test_df, p, alpha=ridge_alpha)
    except Exception: preds["PIML-R(Ridge)"] = np.full(len(test_df), np.nan)
    try: preds["PIML-R(Bayes)"] = piml_r_bayes_paper(train_df, test_df, p)
    except Exception: preds["PIML-R(Bayes)"] = np.full(len(test_df), np.nan)
    try: preds["PIML-R(RGPR)"] = piml_r_rgpr_paper(train_df, test_df, p, seed)
    except Exception: preds["PIML-R(RGPR)"] = np.full(len(test_df), np.nan)
    try: preds["PIML-R(PhysGPR)"] = piml_r_phys_gpr_paper(train_df, test_df, p, seed)
    except Exception: preds["PIML-R(PhysGPR)"] = np.full(len(test_df), np.nan)
    try: preds["GPR_J"] = gpr_baseline_paper(train_df, test_df, "J", p, seed)
    except Exception: preds["GPR_J"] = np.full(len(test_df), np.nan)
    try: preds["GPR_J_config"] = gpr_baseline_paper(train_df, test_df, "J_config", p, seed)
    except Exception: preds["GPR_J_config"] = np.full(len(test_df), np.nan)
    try: preds["GPR_J_config_Vbase"] = gpr_baseline_paper(train_df, test_df, "J_config_Vbase", p, seed)
    except Exception: preds["GPR_J_config_Vbase"] = np.full(len(test_df), np.nan)
    try: preds["RF_J_config_Vbase"] = rf_paper(train_df, test_df, p, seed)
    except Exception: preds["RF_J_config_Vbase"] = np.full(len(test_df), np.nan)
    try: preds["XGB_J_config_Vbase"] = xgb_paper(train_df, test_df, p, seed)
    except Exception: preds["XGB_J_config_Vbase"] = np.full(len(test_df), np.nan)
    try: preds["Linear_J"] = linear_paper(train_df, test_df)
    except Exception: preds["Linear_J"] = np.full(len(test_df), np.nan)
    return preds


# ============================================================
# Config-free PIML-R extension (for unseen-config extrapolation)
# ============================================================
def _global_correction_basis(df, p):
    """Global Ridge basis without config one-hot (for unseen-config inference).
       Columns: [1, J-1.5, (J-1.5)^2, eta_a_base, (T-353.15)/30, (P-1)/29]."""
    J = df["J_Acm2"].values
    T = df["T_K"].values
    P = df["P_bar"].values
    eta = eta_a_base_paper(df, p)
    return np.column_stack([
        np.ones(len(df)),
        J - 1.5,
        (J - 1.5) ** 2,
        eta,
        (T - 353.15) / 30.0,
        (P - 1.0) / 29.0,
    ])


def piml_r_ridge_global(train_df, test_df, p, alpha=1e-2):
    """Config-free PIML-R(Ridge) for unseen-config extrapolation."""
    y = train_df["V_cell_V"].values - v_base(train_df, p)
    Btr = _global_correction_basis(train_df, p)
    Bte = _global_correction_basis(test_df, p)
    m = Ridge(alpha=alpha, fit_intercept=False); m.fit(Btr, y)
    return v_base(test_df, p) + m.predict(Bte)


# ============================================================
# Neural Network (Deep Ensemble) — both with and without V_base
# ============================================================
class MLP(nn.Module):
    def __init__(self, in_dim=3, hidden=64, layers=3):
        super().__init__()
        mods = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        mods += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x): return self.net(x).squeeze(-1)


def _train_mlp(Xtr, ytr, Xte, weights=None, hidden=64, layers=3, epochs=200,
                lr=1e-3, batch=256, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    sc_X = StandardScaler().fit(Xtr)
    Xtr_s = sc_X.transform(Xtr); Xte_s = sc_X.transform(Xte)
    sc_y = StandardScaler().fit(ytr.reshape(-1, 1))
    ytr_s = sc_y.transform(ytr.reshape(-1, 1)).ravel()
    Xtr_t = torch.tensor(Xtr_s, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(ytr_s, dtype=torch.float32, device=DEVICE)
    Xte_t = torch.tensor(Xte_s, dtype=torch.float32, device=DEVICE)
    w_t = torch.tensor(weights, dtype=torch.float32, device=DEVICE) if weights is not None else None
    model = MLP(in_dim=Xtr.shape[1], hidden=hidden, layers=layers).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    n = len(Xtr_t)
    for ep in range(epochs):
        idx = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            pred = model(Xtr_t[j]); diff = pred - ytr_t[j]
            loss = (w_t[j] * diff ** 2).mean() if w_t is not None else (diff ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred_s = model(Xte_t).cpu().numpy()
    return sc_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()


def piml_r_nn_ensemble(train_df, test_df, p, n_seeds=5, hidden=64, layers=3,
                      epochs=200, use_weight=True, seed=42):
    """V_base + NN residual; Deep Ensemble over n_seeds.
    Inputs: [J, T, P]. NO config onehot → works for unseen configs.
    `seed` is the ensemble base seed (seed+s per member) so callers can vary init across splits."""
    Xtr = train_df[["J_Acm2", "T_K", "P_bar"]].values.astype(float)
    Xte = test_df[["J_Acm2", "T_K", "P_bar"]].values.astype(float)
    y_resid = (train_df["V_cell_V"].values - v_base(train_df, p)).astype(float)
    w = (train_df["weight"].values.astype(float)
         if use_weight and "weight" in train_df else None)
    preds = []
    for s in range(n_seeds):
        pr = _train_mlp(Xtr, y_resid, Xte, weights=w, hidden=hidden,
                        layers=layers, epochs=epochs, seed=seed + s)
        preds.append(v_base(test_df, p) + pr)
    arr = np.array(preds)
    return arr.mean(0), arr.std(0), arr


def nn_baseline_ensemble(train_df, test_df, n_seeds=5, hidden=64, layers=3,
                         epochs=200, use_weight=True, seed=42):
    """Pure NN on [J,T,P]; Deep Ensemble. `seed` = ensemble base seed (seed+s per member)."""
    Xtr = train_df[["J_Acm2", "T_K", "P_bar"]].values.astype(float)
    Xte = test_df[["J_Acm2", "T_K", "P_bar"]].values.astype(float)
    y = train_df["V_cell_V"].values.astype(float)
    w = (train_df["weight"].values.astype(float)
         if use_weight and "weight" in train_df else None)
    preds = []
    for s in range(n_seeds):
        pr = _train_mlp(Xtr, y, Xte, weights=w, hidden=hidden,
                        layers=layers, epochs=epochs, seed=seed + s)
        preds.append(pr)
    arr = np.array(preds)
    return arr.mean(0), arr.std(0), arr
