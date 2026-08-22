"""
v5 comparison-model REGISTRY (adaptation-strategy axis S0-S7).

Single place that exposes every publication-ready comparison model behind a uniform
per-configuration adaptation interface:

    predict(train_df, test_df, p, seed=42) -> np.ndarray   # V_cell on test rows

Grouped by adaptation strategy (how the calibrated EPB prior is re-used to a new
lab/config from sparse points); see task/todo/v5_comparison_model_training_strategy_*.md.

Most canonical models reuse the proven implementations in extra_exp/models.py.
This module ADDS the small new ones (ExtraTrees, KRR+V_base, NN+V_base,
cubic-spline, linear-Ridge, EPB-recal). The two substantial builds — PIML-L(EPB-consistency)
(S3, soft_pinn_fewshot.py) and the FT-Transformer (S7, transformer_fewshot.py,
pretrain + no-pretrain control) — live in their own modules and are wired in here.

Metric helper rmse_mV is the paper's.
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from scipy.interpolate import PchipInterpolator, CubicSpline  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor  # noqa: E402
from sklearn.kernel_ridge import KernelRidge  # noqa: E402
from sklearn.linear_model import Ridge as _RidgeLin  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

# proven implementations (reuse)
from extra_exp.models import (  # noqa: E402
    v_base, rmse_mV,
    piml_r_ridge_paper, piml_r_bayes_paper, piml_r_rgpr_paper, piml_r_phys_gpr_paper,
    gpr_baseline_paper, rf_paper, xgb_paper, linear_paper,
    piml_r_nn_ensemble, _train_mlp,
)
from calibration.step3_multi_lit_external import (  # noqa: E402
    features as features_paper, eta_a_base as eta_a_base_paper, to_pem_params,
)
from calibration.pem_model import V_cell_array  # noqa: E402


# ============================================================
# S0  No-adapt (EPB prior as-is)
# ============================================================
def epb_uncorr(train_df, test_df, p, seed=42):
    return v_base(test_df, p)


# ============================================================
# S1  Parameter-efficient: re-fit 1-2 physical EPB params on K points
# ============================================================
def epb_recal(train_df, test_df, p, seed=42):
    """Re-fit (R_contact, log10 j0_a_scale) on train points via least-squares,
    then predict V_cell on test. Physics-only few-shot adaptation (no data-driven analog)."""
    pp = to_pem_params(p)
    Tt = train_df["T_K"].values; Pt = train_df["P_bar"].values
    Jt = train_df["J_Acm2"].values; yt = train_df["V_cell_V"].values

    def _V(Tk, Pk, Jk, R_contact, log_scale):
        return V_cell_array(
            Tk, Pk, Jk,
            j0_a=pp.j0_a_Acm2 * (10.0 ** log_scale), alpha_a=pp.alpha_a,
            j0_c=pp.j0_c_Acm2, alpha_c=pp.alpha_c,
            delta_mem_cm=pp.delta_mem_cm, sigma_ref=pp.sigma_ref_Scm,
            E_a_K=pp.E_a_K, R_contact=max(R_contact, 0.0),
            dEdT=pp.dEdT_VK, E_rev0=pp.E_rev0_V)

    def resid(theta):
        return _V(Tt, Pt, Jt, theta[0], theta[1]) - yt

    x0 = np.array([float(pp.R_contact_Ohmcm2), 0.0])
    try:
        sol = least_squares(resid, x0, bounds=([0.0, -1.0], [0.5, 1.0]), max_nfev=200)
        R_c, log_s = sol.x
    except Exception:
        R_c, log_s = x0
    return _V(test_df["T_K"].values, test_df["P_bar"].values,
              test_df["J_Acm2"].values, R_c, log_s)


# ============================================================
# S2  Separated-prior + residual correction (proposed; reuse)
# ============================================================
def piml_r_ridge(train_df, test_df, p, seed=42):
    return piml_r_ridge_paper(train_df, test_df, p)

def piml_r_nn(train_df, test_df, p, seed=42):           # claim-(2) control
    # V_base + 3x64 MLP residual on [J,T,P], 5-seed deep ensemble. NO model-specific physics
    # regularizer (monotonicity was rejected as structurally unfair: the same corrupt-config overfit
    # hits PIML-L/PIML-F(NN) too, so rescuing only this model would bias the comparison — all PIML
    # learners are evaluated identically; the wide gap-CI is the honest high-capacity variance signal).
    mean, _std, _arr = piml_r_nn_ensemble(train_df, test_df, p, n_seeds=5, seed=seed)
    return mean

def piml_r_bayes(train_df, test_df, p, seed=42):
    return piml_r_bayes_paper(train_df, test_df, p)

def piml_r_rgpr(train_df, test_df, p, seed=42):
    return piml_r_rgpr_paper(train_df, test_df, p, seed)

def piml_r_physgpr(train_df, test_df, p, seed=42):
    return piml_r_phys_gpr_paper(train_df, test_df, p, seed)


# ============================================================
# S4  Feature-reuse (V_base as input feature; physics-feature ML, NOT PINN)
# ============================================================
def gpr_vbase(train_df, test_df, p, seed=42):
    return gpr_baseline_paper(train_df, test_df, "J_config_Vbase", p, seed)

def nn_vbase(train_df, test_df, p, seed=42, n_seeds=5):  # arch-matched claim-(2) control
    """MLP predicting V directly from [J,T,P,V_base,eta_a]; deep ensemble.
    Same backbone as piml_r_nn / PIML-L(EPB-consistency) but physics enters only as a feature."""
    def _X(df):
        return np.column_stack([
            df["J_Acm2"].values, df["T_K"].values, df["P_bar"].values,
            v_base(df, p), eta_a_base_paper(df, p)]).astype(float)
    Xtr, Xte = _X(train_df), _X(test_df)
    y = train_df["V_cell_V"].values.astype(float)
    preds = [_train_mlp(Xtr, y, Xte, seed=seed + s) for s in range(n_seeds)]
    return np.mean(preds, axis=0)

def krr_vbase(train_df, test_df, p, seed=42):
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, "J_config_Vbase")
    Xte = features_paper(test_df, cfgs, p, "J_config_Vbase")
    y = train_df["V_cell_V"].values
    sc = StandardScaler().fit(Xtr)
    m = KernelRidge(kernel="rbf", alpha=1e-2, gamma=None)
    m.fit(sc.transform(Xtr), y)
    return m.predict(sc.transform(Xte))

def rf_vbase(train_df, test_df, p, seed=42):
    return rf_paper(train_df, test_df, p, seed)

def xgb_vbase(train_df, test_df, p, seed=42):
    return xgb_paper(train_df, test_df, p, seed)


# ============================================================
# S5  From-scratch (no prior)
# ============================================================
def gpr_j(train_df, test_df, p, seed=42):
    return gpr_baseline_paper(train_df, test_df, "J", p, seed)

def ert_jconfig(train_df, test_df, p, seed=42):
    """ExtraTrees on [J, config one-hot] (data-only, full capacity)."""
    cfgs = sorted(set(train_df["config"]).union(set(test_df["config"])))
    Xtr = features_paper(train_df, cfgs, p, "J_config")
    Xte = features_paper(test_df, cfgs, p, "J_config")
    y = train_df["V_cell_V"].values
    m = ExtraTreesRegressor(n_estimators=500, max_depth=None,
                            random_state=seed, n_jobs=-1)
    m.fit(Xtr, y); return m.predict(Xte)

def linear_j(train_df, test_df, p, seed=42):
    return linear_paper(train_df, test_df)

def nn_dataonly(train_df, test_df, p, seed=42, n_seeds=5):   # data-only NN control (same MLP, no physics)
    """MLP predicting V directly from [J,T,P] with NO physics (no V_base, no backbone, no residual).
    Same 3x64 MLP backbone (_train_mlp) as piml_r_nn (residual) and nn_vbase (feature) and the
    PIML-L soft-loss net; physics is ABSENT here. Completes the same-architecture physics-placement
    ladder (residual / feature / soft-loss / data-only), so 'capacity' is held fixed and only WHERE
    the physics enters varies."""
    def _X(df):
        return np.column_stack([df["J_Acm2"].values, df["T_K"].values, df["P_bar"].values]).astype(float)
    Xtr, Xte = _X(train_df), _X(test_df)
    y = train_df["V_cell_V"].values.astype(float)
    preds = [_train_mlp(Xtr, y, Xte, seed=seed + s) for s in range(n_seeds)]
    return np.mean(preds, axis=0)


# ============================================================
# S6  Classical empirical / interpolation (J only; no prior)
# ============================================================
def _sorted_unique(train_df):
    d = train_df[["J_Acm2", "V_cell_V"]].sort_values("J_Acm2")
    d = d.groupby("J_Acm2", as_index=False)["V_cell_V"].mean()
    return d["J_Acm2"].values, d["V_cell_V"].values

def to_fit(train_df, test_df, p=None, seed=42):
    """Target-fitted Tafel-Ohmic: V = E + B*log10(J) + R*J (K>=3)."""
    Js, ys = _sorted_unique(train_df)
    Jte = test_df["J_Acm2"].values
    if len(Js) < 3:
        return np.full(len(test_df), np.nan)
    A = np.column_stack([np.ones_like(Js), np.log10(Js), Js])
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    Ate = np.column_stack([np.ones_like(Jte), np.log10(Jte), Jte])
    return Ate @ coef

def pchip(train_df, test_df, p=None, seed=42):
    Js, ys = _sorted_unique(train_df)
    if len(Js) < 2:
        return np.full(len(test_df), np.nan)
    return PchipInterpolator(Js, ys, extrapolate=True)(test_df["J_Acm2"].values)

def piecewise_linear(train_df, test_df, p=None, seed=42):
    Js, ys = _sorted_unique(train_df)
    if len(Js) < 2:
        return np.full(len(test_df), np.nan)
    return np.interp(test_df["J_Acm2"].values, Js, ys)

def cubic_spline(train_df, test_df, p=None, seed=42):
    Js, ys = _sorted_unique(train_df)
    if len(Js) < 4:
        return pchip(train_df, test_df)  # fallback when <4 points
    return CubicSpline(Js, ys, extrapolate=True)(test_df["J_Acm2"].values)

def ridge_linear(train_df, test_df, p=None, seed=42, alpha=1.0):
    """Ridge on raw [J] (no physics prior, no V_base) -- linear sanity (S6)."""
    Xtr = train_df[["J_Acm2"]].values; Xte = test_df[["J_Acm2"]].values
    m = _RidgeLin(alpha=alpha); m.fit(Xtr, train_df["V_cell_V"].values)
    return m.predict(Xte)


# ============================================================
# S3 / S7  substantial new builds (own modules)
# ============================================================
def soft_pinn(train_df, test_df, p, seed=42):
    from calibration.soft_pinn_fewshot import soft_pinn_predict
    return soft_pinn_predict(train_df, test_df, p, beta=0.5, n_seeds=5, seed=seed)

def pde_pinn(train_df, test_df, p, seed=42):     # C3 PIML-L(PDE-residual), few-shot (genuine differential PDE)
    from calibration.pde_pinn_fewshot import pde_pinn_predict
    return pde_pinn_predict(train_df, test_df, p, n_seeds=3, seed=seed)

def transformer_nopretrain(train_df, test_df, p, seed=42):
    from calibration.transformer_fewshot import transformer_predict
    return transformer_predict(train_df, test_df, p, pretrain=False, n_seeds=5, seed=seed)

def transformer_pretrain(train_df, test_df, p, seed=42):
    from calibration.transformer_fewshot import transformer_predict
    return transformer_predict(train_df, test_df, p, pretrain=True, n_seeds=5, seed=seed)


# ============================================================
# Registry
# ============================================================
MODELS = {
    "EPB":              {"fn": epb_uncorr,   "strategy": "S0", "role": "main", "status": "ready"},
    "EPB-recal":        {"fn": epb_recal,    "strategy": "S1", "role": "main", "status": "new"},
    "PIML-R(Ridge)":       {"fn": piml_r_ridge,   "strategy": "S2", "role": "main", "status": "ready"},
    "PIML-R(NN)":          {"fn": piml_r_nn,      "strategy": "S2", "role": "main(claim2)", "status": "ready"},
    "PIML-R(Bayes)":       {"fn": piml_r_bayes,   "strategy": "S2", "role": "SI", "status": "ready"},
    "PIML-R(RGPR)":        {"fn": piml_r_rgpr,    "strategy": "S2", "role": "SI", "status": "ready"},
    "PIML-R(PhysGPR)":     {"fn": piml_r_physgpr, "strategy": "S2", "role": "SI", "status": "ready"},
    "PIML-L(EPB-consistency)":        {"fn": soft_pinn,    "strategy": "S3", "role": "main", "status": "new"},
    "PIML-L(PDE-residual)":           {"fn": pde_pinn,     "strategy": "S3", "role": "SI", "status": "new"},
    "GPR+Vbase":        {"fn": gpr_vbase,    "strategy": "S4", "role": "main(claim2)", "status": "ready"},
    "NN+Vbase":         {"fn": nn_vbase,     "strategy": "S4", "role": "main(claim2)", "status": "new"},
    "KRR+Vbase":        {"fn": krr_vbase,    "strategy": "S4", "role": "SI", "status": "new"},
    "RF+Vbase":         {"fn": rf_vbase,     "strategy": "S4", "role": "SI", "status": "ready"},
    "XGB+Vbase":        {"fn": xgb_vbase,    "strategy": "S4", "role": "SI", "status": "ready"},
    "GPR(J)":           {"fn": gpr_j,        "strategy": "S5", "role": "main", "status": "ready"},
    "ExtraTrees":       {"fn": ert_jconfig,  "strategy": "S5", "role": "main", "status": "new"},
    "Linear(J)":        {"fn": linear_j,     "strategy": "S5", "role": "SI", "status": "ready"},
    "NN(J)":            {"fn": nn_dataonly,  "strategy": "S5", "role": "main(claim2)", "status": "new"},
    "TO-Fit":           {"fn": to_fit,       "strategy": "S6", "role": "main", "status": "ready"},
    "PiecewiseLinear":  {"fn": piecewise_linear, "strategy": "S6", "role": "main", "status": "ready"},
    "PCHIP":            {"fn": pchip,        "strategy": "S6", "role": "SI", "status": "ready"},
    "CubicSpline":      {"fn": cubic_spline, "strategy": "S6", "role": "SI", "status": "new"},
    "Ridge(linear)":    {"fn": ridge_linear, "strategy": "S6", "role": "SI", "status": "new"},
    "Transformer-nopt": {"fn": transformer_nopretrain, "strategy": "S7", "role": "main", "status": "new"},
    "Transformer-pre":  {"fn": transformer_pretrain,   "strategy": "S7", "role": "SI", "status": "new"},
}


def predict(name, train_df, test_df, p, seed=42):
    pred = MODELS[name]["fn"](train_df, test_df, p, seed=seed)
    # Physical PEMWE cell-voltage clip [0.5, 3.5] V: kills pathological
    # extrapolation blow-ups (e.g. TO-Fit/spline/PCHIP outside the fit range,
    # ill-conditioned lstsq) so RMSE reflects "wrong but bounded", not 1e8.
    # np.clip preserves NaN (e.g. TO-Fit at K<3 → under-determined).
    return np.clip(np.asarray(pred, dtype=float), 0.5, 3.5)


def ready_models(include_si=True):
    return [n for n, m in MODELS.items()
            if m["status"] in ("ready", "new") and (include_si or "main" in m["role"])]


# ============================================================
# Diagnostic smoke demo: run all ready models on one target curve (anchor split).
# Authoritative benchmark artifacts are produced by run_v5_category_benchmark.py.
# ============================================================
def _smoke():
    """Direct-run diagnostic only; mirrors the benchmark prior protocol for one curve.

    The saved B1/S0-S7 benchmark artifacts come from run_v5_category_benchmark.py.
    This smoke path is intentionally small and uses home_lab_prior(): OEDI targets
    get in-home LOCO priors, while cross-vendor targets get the frozen OEDI prior.
    """
    from calibration.loso_test import load_all_sources
    from calibration.step3_multi_lit_external import load_base_params
    from calibration.prior_utils import home_lab_prior
    all_df = load_all_sources()
    base = load_base_params()

    # One B1/OEDI curve, anchor split (low2 + highest measured J). The prior is
    # OEDI-minus-this-config, matching the in-home LOCO benchmark protocol.
    target_system = "OEDI_8567"
    tgt = all_df[all_df["source"] == target_system]
    cfg = sorted(tgt["config"].unique())[0]
    cdf = tgt[tgt["config"] == cfg].sort_values("J_Acm2").reset_index(drop=True)
    n = len(cdf)
    if n < 5:
        raise RuntimeError(f"smoke target {target_system}/{cfg} has too few points: n={n}")
    train_idx = [0, 1, n - 1]
    test_idx = [i for i in range(n) if i not in train_idx]
    tr = cdf.iloc[train_idx].reset_index(drop=True)
    te = cdf.iloc[test_idx].reset_index(drop=True)
    p = home_lab_prior(all_df, base, target_system, cfg)
    y = te["V_cell_V"].values
    print("smoke diagnostic only: authoritative S0-S7/B1 artifacts come from "
          "run_v5_category_benchmark.py")
    print(f"smoke: target_system={target_system} target={cfg} "
          f"prior=OEDI-home in-home-LOCO  n_train=3  n_test={len(te)}")
    for name in ready_models():
        try:
            pred = predict(name, tr, te, p)
            print(f"  {name:<18s} status={MODELS[name]['status']:<5s} "
                  f"strat={MODELS[name]['strategy']}  RMSE={rmse_mV(pred, y):.2f} mV")
        except Exception as e:
            print(f"  {name:<18s} ERROR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    _smoke()
