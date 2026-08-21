"""
L3 (identifiability core) — identifiability-aware reparameterization + PROFILE LIKELIHOOD
of the EPB anode-kinetic / ohmic parameters, resolving the alpha_a confound.

Motivation
----------
l3_fisher.py showed an effective rank of about 2/4, while a free EPB calibration drives alpha_a
onto its box bound. These observations must not be conflated. The exact structural null is the
joint offset--kinetic-intercept direction; the one-parameter alpha_a profile is not flat. The
additional loss from rank three to the practical rank two is conditional on the fitted effective
slope, current window, noise floor and perturbation metric. This module checks the coordinate
implementation by expressing the same local physical perturbation metric in alpha_a and Tafel-slope
coordinates; it does not claim invariance to an arbitrary change of prior metric.

The EPB anode overpotential is
    eta_a = (R*T)/(alpha_a*F) * asinh( J / (2*j0_a) ).
For J >> 2*j0_a this is approximately  b*ln(J) - b*ln(j0_a),  with the natural-log Tafel slope
    b = R*T/(alpha_a*F).
Hence E_rev0 (a constant offset), log10(j0_a) (the kinetic intercept) and alpha_a (the slope)
enter a two-coefficient (intercept, slope) Tafel line, with the ohmic term J*R providing a third
coefficient. Four physical parameters therefore have one exact joint null (a structural 4-to-3
reduction); under the fitted effective slope and tested current/noise window, the curvature
direction falls below the noise floor (a practical 3-to-2 reduction). Alpha_a alone is not the
exact null direction.

Two analyses (one frozen all-OEDI home-lab prior; non-anode parameters frozen at the prior).
In-home fits and sensitivity grids are diagnostic rather than target-held-out:

  (A) Coordinate consistency under one pushed-forward perturbation metric.
        Original coords:  theta = [E_rev0, log10 j0_a, alpha_a,  R_contact]
        Natural coords:   phi   = [E_rev0, log10 j0_a, b_Tafel,  R_contact],  b = R*T_ref/(alpha_a*F)
      The alpha_a perturbation width is pushed through b=RT/(alpha_a F), then the prior-scaled
      sensitivity is compared in both coordinates. Equality checks the implementation under the same
      local metric; only the exact structural rank deficit is invariant without specifying a metric.

  (B) Profile likelihood per parameter (Raue et al. 2009, Bioinformatics 25:1923).
      For each EPB parameter, fix it on a grid; re-fit the other three (bounded least squares) to the
      config's polarization data; record the minimized RMSE(value). A FLAT profile (RMSE rise below
      the measurement noise sigma_V across the declared diagnostic range) => practically non-identifiable /
      data-uninformative. Computed on the FULL curve (intrinsic identifiability with rich data) AND
      the K=3 anchor subset (the actual few-shot adaptation budget).

Output: results/l3_reparam.json
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.loso_test import load_all_sources                      # noqa: E402
from calibration.step3_multi_lit_external import load_base_params, to_pem_params  # noqa: E402
from calibration.prior_utils import home_lab_prior                      # noqa: E402
from calibration.pem_model import V_cell_array, R_GAS, F_CONST          # noqa: E402

DEV = ["OEDI_8567", "UCT_Prague_2024", "CharlesU_2024"]
HOME = "OEDI_8567"                    # home lab where the EPB anchor is calibrated
ALPHA_PHYS = 0.5                      # textbook symmetric single-step Butler--Volmer reference
EREV_PHYS = 1.229                     # textbook reversible-voltage reference (25 C, 1 atm)
SIGMA_V = 0.005                       # measurement/model noise [V] (5 mV)
PARAMS = ["E_rev0", "log10_j0a", "alpha_a", "R_contact"]
NATPAR = ["E_rev0", "log10_j0a", "b_Tafel", "R_contact"]
PRIOR_SCALE = np.array([0.05, 1.0, 0.5, 0.03])     # declared local perturbation widths [V, dex, -, Ohm*cm2]
STEPS = np.array([1e-3, 2e-2, 1e-2, 2e-4])         # finite-diff steps (original coords)
# Separate sensitivity-analysis box for profile/constraint refits.  This is deliberately
# not the source-prior calibration box and must not be described as such in the paper.
LO = np.array([1.15, -8.5, 0.25, 0.0])
HI = np.array([1.32, -3.0, 5.00, 0.40])
# Declared diagnostic sweep grids for the profiled parameter.
SWEEP = {
    "E_rev0":    np.linspace(1.17, 1.30, 13),
    "log10_j0a": np.linspace(-8.0, -3.0, 13),
    "alpha_a":   np.linspace(0.30, 3.00, 13),
    "R_contact": np.linspace(0.00, 0.30, 13),
}


def _theta0(pp):
    return np.array([pp.E_rev0_V, np.log10(pp.j0_a_Acm2), pp.alpha_a, pp.R_contact_Ohmcm2], float)


def _V(theta, pp, T, P, J):
    """Cell voltage in ORIGINAL coords theta = [E_rev0, log10 j0_a, alpha_a, R_contact]."""
    return np.asarray(V_cell_array(
        T, P, J, j0_a=10.0 ** theta[1], alpha_a=theta[2],
        j0_c=pp.j0_c_Acm2, alpha_c=pp.alpha_c, delta_mem_cm=pp.delta_mem_cm,
        sigma_ref=pp.sigma_ref_Scm, E_a_K=pp.E_a_K, R_contact=max(theta[3], 0.0),
        dEdT=pp.dEdT_VK, E_rev0=theta[0]), float)


def _V_nat(phi, pp, T, P, J, T_ref):
    """Cell voltage in NATURAL coords phi = [E_rev0, log10 j0_a, b_Tafel, R_contact].

    alpha_a is recovered from the Tafel slope at the curve's reference temperature:
    alpha_a = R*T_ref/(b*F).
    """
    alpha_a = R_GAS * T_ref / (max(phi[2], 1e-9) * F_CONST)
    return _V(np.array([phi[0], phi[1], alpha_a, phi[3]]), pp, T, P, J)


def _jacobian(theta0, pp, T, P, J, natural=False, T_ref=None):
    n = len(J); G = np.zeros((n, 4))
    if natural:
        if T_ref is None:
            raise ValueError("T_ref is required for the natural coordinate")
        alpha = R_GAS * T_ref / (max(theta0[2], 1e-9) * F_CONST)
        step_b = abs(R_GAS * T_ref / (F_CONST * alpha ** 2) * STEPS[2])
        steps = np.array([STEPS[0], STEPS[1], max(step_b, 1e-8), STEPS[3]])
    else:
        steps = STEPS
    for k in range(4):
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += steps[k]; tm[k] -= steps[k]
        if natural:
            fp = _V_nat(tp, pp, T, P, J, T_ref)
            fm = _V_nat(tm, pp, T, P, J, T_ref)
        else:
            fp = _V(tp, pp, T, P, J)
            fm = _V(tm, pp, T, P, J)
        G[:, k] = (fp - fm) / (2.0 * steps[k])
    return G


def _eff_rank(G, scale):
    Gs = G * scale[None, :]
    sv = np.clip(np.linalg.svd(Gs, compute_uv=False), 0, None)
    smin = float(sv[-1])
    return {"eff_rank": int(np.sum(sv > SIGMA_V)),
            "cond": float(sv[0] / smin) if smin > 1e-300 else float("inf"),
            "sv_scaled": [round(float(s), 4) for s in sv]}


def _phi0(theta0, T_ref):
    """Original theta -> natural phi (swap alpha_a for the Tafel slope b)."""
    b = R_GAS * T_ref / (theta0[2] * F_CONST)
    return np.array([theta0[0], theta0[1], b, theta0[3]])


def _natural_scale(theta0, T_ref):
    """Push the alpha_a perturbation width through b=RT/(alpha_a F)."""
    db_dalpha = abs(R_GAS * T_ref / (F_CONST * theta0[2] ** 2))
    return np.array([PRIOR_SCALE[0], PRIOR_SCALE[1],
                     db_dalpha * PRIOR_SCALE[2], PRIOR_SCALE[3]])


def _fit_rmse(pp, T, P, J, Vd, fixed_k=None, fixed_v=None, x0=None):
    """Bounded least-squares fit of the 4 EPB params to (J, Vd); optionally fix one param.
    Returns (rmse, theta_hat)."""
    free = [k for k in range(4) if k != fixed_k]
    x0 = (_theta0(pp) if x0 is None else x0).copy()
    if fixed_k is not None:
        x0[fixed_k] = fixed_v
    lo = LO[free]; hi = HI[free]
    xf0 = np.clip(x0[free], lo + 1e-9, hi - 1e-9)

    def resid(xf):
        th = x0.copy()
        th[free] = xf
        if fixed_k is not None:
            th[fixed_k] = fixed_v
        return _V(th, pp, T, P, J) - Vd

    try:
        sol = least_squares(resid, xf0, bounds=(lo, hi), method="trf", max_nfev=400)
        r = sol.fun
        th = x0.copy(); th[free] = sol.x
        if fixed_k is not None:
            th[fixed_k] = fixed_v
        return float(np.sqrt(np.mean(r ** 2))), th
    except Exception:
        return float("nan"), x0


def _profile(pp, T, P, J, Vd):
    """Profile likelihood for each parameter on the data (J, Vd). Returns per-param summary."""
    rmse0, th_hat = _fit_rmse(pp, T, P, J, Vd)        # joint optimum (all four free)
    out = {"rmse0_mV": round(rmse0 * 1e3, 3)}
    for k, name in enumerate(PARAMS):
        grid = SWEEP[name]
        rmses = np.array([_fit_rmse(pp, T, P, J, Vd, fixed_k=k, fixed_v=v, x0=th_hat)[0]
                          for v in grid])
        ok = np.isfinite(rmses)
        grid_ok, r_ok = grid[ok], rmses[ok]
        if len(r_ok) < 3:
            out[name] = {"flat": None}; continue
        max_rise = float(np.nanmax(r_ok) - rmse0)
        # 'within-noise' band: parameter values whose RMSE stays <= rmse0 + sigma_V
        within = grid_ok[r_ok <= rmse0 + SIGMA_V]
        if len(within):
            band = float(within.max() - within.min())
            full_span = float(grid_ok.max() - grid_ok.min())
            band_frac = band / full_span if full_span > 0 else 1.0
        else:
            band, band_frac = 0.0, 0.0
        out[name] = {
            "flat": bool(max_rise < SIGMA_V),          # non-identifiable if RMSE never rises past noise
            "max_rise_mV": round(max_rise * 1e3, 2),
            "band_param_units": round(band, 4),         # CI-like width in the param's own units
            "band_frac_of_sweep": round(band_frac, 3),  # 1.0 => flat across the whole physical range
        }
    return out


def _agg_profile(profiles):
    """Aggregate curve profiles with equal configuration-group weight."""
    agg = {}
    for name in PARAMS:
        recs = [p[name] for p in profiles if name in p and p[name].get("flat") is not None]
        if not recs:
            agg[name] = None; continue
        grouped = {}
        for profile in profiles:
            if name in profile and profile[name].get("flat") is not None:
                grouped.setdefault((profile["_system"], profile["_curve_group"]), []).append(profile[name])
        # A group is called flat only when every observed replicate profile is flat.
        flats = [all(r["flat"] for r in rs) for rs in grouped.values()]
        rises = [float(np.median([r["max_rise_mV"] for r in rs])) for rs in grouped.values()]
        bands = [float(np.median([r["band_frac_of_sweep"] for r in rs])) for rs in grouped.values()]
        agg[name] = {
            "n": len(grouped), "n_configuration_groups": len(grouped),
            "n_curves": len(recs),
            "frac_flat_nonident": round(float(np.mean(flats)), 3),
            "median_max_rise_mV": round(float(np.median(rises)), 2),
            "median_band_frac": round(float(np.median(bands)), 3),
        }
    return agg


def _fit_free(pp, T, P, J, Vd):
    """Free 4-parameter EPB fit (the standard home-lab calibration)."""
    x0 = np.clip(_theta0(pp), LO + 1e-9, HI - 1e-9)
    sol = least_squares(lambda x: _V(x, pp, T, P, J) - Vd, x0, bounds=(LO, HI),
                        method="trf", max_nfev=600)
    return float(np.sqrt(np.mean(sol.fun ** 2))), sol.x


def _fit_physical(pp, T, P, J, Vd):
    """Sensitivity fit under one textbook symmetric-BV reference constraint.

    ``alpha_a=0.5`` is not asserted to be the true multistep IrOx OER transfer
    coefficient. Only log10 j0_a and R_contact remain free in this diagnostic.
    """
    free = [1, 3]
    lo, hi = LO[free], HI[free]
    x0 = np.clip(_theta0(pp)[free], lo + 1e-9, hi - 1e-9)

    def resid(xf):
        return _V(np.array([EREV_PHYS, xf[0], ALPHA_PHYS, xf[1]]), pp, T, P, J) - Vd

    sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=600)
    return float(np.sqrt(np.mean(sol.fun ** 2))), sol.x


def _effective_anchor_evidence(pp, home_df):
    """HOME-curve refits: free vs one textbook symmetric-BV constraint.

    A large penalty means only that this conventional reference constraint does
    not reproduce the effective fit; it does not establish true IrOx kinetics.
    """
    records = []
    for _, cdf in home_df.groupby("config"):
        cdf = cdf.sort_values("J_Acm2")
        J = cdf["J_Acm2"].values.astype(float)
        if len(J) < 4:
            continue
        T = cdf["T_K"].values.astype(float); P = cdf["P_bar"].values.astype(float)
        Vd = cdf["V_cell_V"].values.astype(float)
        rf, xf = _fit_free(pp, T, P, J, Vd)
        rp, xp = _fit_physical(pp, T, P, J, Vd)
        records.append({"curve_group": str(cdf["curve_group"].iloc[0]),
                        "free_rmse": rf, "phys_rmse": rp,
                        "alpha_free": float(xf[2]), "logj0_phys": float(xp[0])})
    grouped = {}
    for r in records:
        grouped.setdefault(r["curve_group"], []).append(r)
    group_values = []
    for group, rs in grouped.items():
        group_values.append({
            "curve_group": group,
            "free_rmse": float(np.median([r["free_rmse"] for r in rs])),
            "phys_rmse": float(np.median([r["phys_rmse"] for r in rs])),
            "alpha_free": float(np.median([r["alpha_free"] for r in rs])),
            "logj0_phys": float(np.median([r["logj0_phys"] for r in rs])),
        })
    free_rmse = [r["free_rmse"] for r in group_values]
    phys_rmse = [r["phys_rmse"] for r in group_values]
    aa_free = [r["alpha_free"] for r in group_values]
    lj0_phys = [r["logj0_phys"] for r in group_values]
    med = lambda a: round(float(np.median(a)), 4) if a else None
    return {
        "n_home_configs": len(free_rmse), "n_home_configuration_groups": len(free_rmse),
        "n_home_curves": len(records),
        "median_free_RMSE_mV": round(float(np.median(free_rmse)) * 1e3, 2) if free_rmse else None,
        "median_physical_RMSE_mV": round(float(np.median(phys_rmse)) * 1e3, 2) if phys_rmse else None,
        "physical_penalty_mV": round((float(np.median(phys_rmse)) - float(np.median(free_rmse))) * 1e3, 2)
        if free_rmse else None,
        "median_free_alpha_a": med(aa_free),
        "median_physical_log10_j0a": med(lj0_phys),
        "per_group": group_values,
        "physical_Tafel_slope_mVdec": round(
            R_GAS * float(np.median(home_df["T_K"])) / (ALPHA_PHYS * F_CONST)
            * np.log(10) * 1e3, 1),
        "physical_Tafel_slope_reference_T_K": round(float(np.median(home_df["T_K"])), 2),
        "constraint_interpretation": ("textbook symmetric single-step Butler--Volmer reference; "
                                      "not asserted to be the true multistep IrOx OER kinetics"),
        "verdict": "Imposing the textbook alpha_a/E_rev0 reference constraint inflates the home-curve "
                   "refit RMSE and rails j0_a to the diagnostic box's upper bound, so that particular "
                   "constraint does not reproduce the effective fit; this is not evidence that the "
                   "one-parameter alpha_a profile is flat or that the constraint represents true kinetics. "
                   "The EPB is used as an EFFECTIVE physics-structured anchor, and its individual fitted "
                   "parameters are not interpreted. Within the tested current/noise window, interpretation "
                   "is restricted to the practical 2-D coordinate (kinetic intercept + ohmic R).",
    }


def _anchor_idx(J):
    order = list(np.argsort(J))
    low = [i for i in order if J[i] <= 1.0]
    if len(low) < 2:
        return None
    return [low[0], low[1], order[-1]]


def main():
    all_df = load_all_sources(); base = load_base_params()
    dev = all_df[all_df["source"].isin(DEV)].reset_index(drop=True)
    pp = to_pem_params(home_lab_prior(all_df, base, "UCT_Prague_2024", None))  # frozen OEDI prior
    th0 = _theta0(pp)
    dev_T_ref = float(np.median(dev["T_K"]))
    ph0_report = _phi0(th0, dev_T_ref)
    eff_anchor = _effective_anchor_evidence(pp, all_df[all_df["source"] == HOME])

    rank_orig, rank_nat = [], []
    prof_full, prof_k3 = [], []
    n_cfg = 0
    for system, sdf in dev.groupby("source"):
        for cfg, cdf in sdf.groupby("config"):
            cdf = cdf.sort_values("J_Acm2").reset_index(drop=True)
            J = cdf["J_Acm2"].values.astype(float)
            T = cdf["T_K"].values.astype(float); P = cdf["P_bar"].values.astype(float)
            Vd = cdf["V_cell_V"].values.astype(float)
            if len(J) < 4:
                continue
            n_cfg += 1
            # (A) same-metric coordinate consistency of the practical effective rank
            T_ref = float(np.median(T))
            ph0 = _phi0(th0, T_ref)
            group = str(cdf["curve_group"].iloc[0])
            ro = _eff_rank(_jacobian(th0, pp, T, P, J, natural=False), PRIOR_SCALE)
            rn = _eff_rank(
                _jacobian(ph0, pp, T, P, J, natural=True, T_ref=T_ref),
                _natural_scale(th0, T_ref))
            ro.update({"_system": system, "_curve_group": group})
            rn.update({"_system": system, "_curve_group": group})
            rank_orig.append(ro); rank_nat.append(rn)
            # (B) profile likelihood, full curve + K=3 anchor
            pf = _profile(pp, T, P, J, Vd)
            pf.update({"_system": system, "_curve_group": group})
            prof_full.append(pf)
            ai = _anchor_idx(J)
            if ai:
                pk = _profile(pp, T[ai], P[ai], J[ai], Vd[ai])
                pk.update({"_system": system, "_curve_group": group})
                prof_k3.append(pk)

    def _rank_dist(rs):
        grouped = {}
        for r in rs:
            grouped.setdefault((r["_system"], r["_curve_group"]), []).append(r)
        rk = [int(np.rint(np.median([r["eff_rank"] for r in vals])))
              for vals in grouped.values()]
        conds = [float(np.median([r["cond"] for r in vals if np.isfinite(r["cond"])]))
                 for vals in grouped.values()
                 if any(np.isfinite(r["cond"]) for r in vals)]
        return {"median_eff_rank": int(np.median(rk)) if rk else None,
                "eff_rank_dist": {str(v): int(np.sum(np.array(rk) == v)) for v in sorted(set(rk))},
                "median_cond": float(f"{np.median(conds):.3g}") if conds else None,
                "n_configuration_groups": len(grouped), "n_curves": len(rs)}

    out = {
        "purpose": "L3 identifiability-aware reparameterization + profile likelihood; separates the "
                   "joint offset--intercept structural null from the non-flat alpha_a profile and checks "
                   "the practical rank under the same locally pushed-forward physical perturbation metric.",
        "prior": "one frozen all-OEDI source prior; in-home fits/sensitivity grids are diagnostic, not target-held-out",
        "sigma_V": SIGMA_V, "T_ref_K": dev_T_ref,
        "n_curves": n_cfg,
        "n_configuration_groups": int(dev.groupby(["source", "curve_group"]).ngroups),
        "params_original": PARAMS, "params_natural": NATPAR,
        "local_perturbation_widths": {PARAMS[k]: float(PRIOR_SCALE[k]) for k in range(4)},
        "diagnostic_refit_box": {PARAMS[k]: [float(LO[k]), float(HI[k])] for k in range(4)},
        "diagnostic_profile_sweeps": {name: [float(grid.min()), float(grid.max()), int(len(grid))]
                                      for name, grid in SWEEP.items()},
        "theta0_prior": {PARAMS[k]: round(float(th0[k]), 5) for k in range(4)},
        "b_Tafel_prior_Vdec": round(float(ph0_report[2] * np.log(10)), 4),
        "A_reparam_invariance": {
            "original_coords": _rank_dist(rank_orig),
            "natural_coords":  _rank_dist(rank_nat),
            "note": "The alpha_a width is pushed through the local coordinate Jacobian before the "
                    "comparison. Equality therefore checks the implementation under the same physical "
                    "perturbation metric; it is not invariance to an arbitrary prior metric.",
        },
        "C_effective_anchor": eff_anchor,
        "B_profile_likelihood": {
            "full_curve": _agg_profile(prof_full),
            "anchor_K3":  _agg_profile(prof_k3),
            "legend": {
                "frac_flat_nonident": "fraction of configs where RMSE never rises past sigma_V over the "
                                      "declared diagnostic sweep => parameter practically non-identifiable",
                "median_band_frac": "median fraction of the diagnostic sweep within rmse0 + sigma_V "
                                    "(1.0 => entirely flat / unconstrained)",
            },
        },
        "interpretation": "The one-parameter profiles must be read separately from the joint null: E_rev0 "
                          "is flat in most configurations, whereas alpha_a is not flat. The exact structural "
                          "non-identifiability is the correlated offset--kinetic-intercept direction, not "
                          "alpha_a alone. Conditional on the fitted effective slope, current window and "
                          "noise floor, the robustly resolved directions are the Tafel-line intercept and "
                          "ohmic R, matching the protocol's practical low-dimensional residual coordinate.",
    }
    (ROOT / "results" / "l3_reparam.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"L3 reparam + profile likelihood ({n_cfg} dev curves / "
          f"{out['n_configuration_groups']} groups, OEDI home-lab prior, sigma={SIGMA_V*1e3:.0f} mV)")
    ro, rn = out["A_reparam_invariance"]["original_coords"], out["A_reparam_invariance"]["natural_coords"]
    print(f"  (A) eff_rank  original {ro['median_eff_rank']}/4 {ro['eff_rank_dist']}  | "
          f"natural {rn['median_eff_rank']}/4 {rn['eff_rank_dist']}  (Tafel-slope coords)")
    print(f"      b_Tafel prior = {out['b_Tafel_prior_Vdec']} V/dec")
    ea = out["C_effective_anchor"]
    print(f"  (C) effective-anchor: home free-RMSE {ea['median_free_RMSE_mV']} mV (alpha_a={ea['median_free_alpha_a']}) "
          f"vs textbook-constrained {ea['median_physical_RMSE_mV']} mV "
          f"(penalty +{ea['physical_penalty_mV']} mV, reference Tafel "
          f"{ea['physical_Tafel_slope_mVdec']:.0f} mV/dec) => EPB = effective anchor")
    for regime, key in (("FULL curve", "full_curve"), ("anchor K=3", "anchor_K3")):
        a = out["B_profile_likelihood"][key]
        print(f"  (B) profile likelihood [{regime}]: flat-fraction (non-identifiable) / median max-RMSE-rise")
        for name in PARAMS:
            r = a.get(name)
            if r:
                print(f"        {name:11s}: flat {r['frac_flat_nonident']:.2f}  rise {r['median_max_rise_mV']:6.2f} mV  bandfrac {r['median_band_frac']:.2f}")
    print("saved: results/l3_reparam.json")


if __name__ == "__main__":
    main()
