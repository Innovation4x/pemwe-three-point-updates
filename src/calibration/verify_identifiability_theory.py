"""
IDENTIFIABILITY OF THE EPB POLARIZATION MODEL -- corrected, adversarially-audited verification.

Two-tier result (kept strictly separate):
  TIER 1 (STRUCTURAL, exact in the stated Tafel reduction and dataset-independent at fixed T):
    the map theta -> reduced coefficients has a
    rank-1 deficit. E_rev0 (additive) and ln(j0_a) (anode kinetic intercept) are EXACTLY confounded: in the
    OER high-field limit J >> 2 j0_a (the generated artifact reports the actual minimum across the
    canonical fitted records; it is currently 1.1e11),
    eta_a = (RT/aa F) asinh(J/2j0a)
    -> (RT/aa F) ln(J/j0a), so d(eta_a)/d(ln j0a) = -RT/(aa F) is J-INDEPENDENT and exactly parallel to
    dV/dE_rev0 = 1. Null direction: dE_rev0 = (RT/aa F) d(ln j0a). This is a true rank deficiency (zero singular
    value), scaling-invariant (the two reduced-model columns are exactly-parallel constant-in-J vectors).
  TIER 2 (PRACTICAL / sloppy, sigma- & window- & operating-point-dependent): the third direction (the Tafel
    curvature / effective slope) has a prior-scaled singular value BELOW the sigma=5 mV noise floor, so the
    noise-resolved rank is 2 rather than 3. This is NOT structural: at the textbook-reference alpha_a=0.5
    (~140 mV/dec at the OEDI temperature) the third singular value exceeds sigma (rank 3); it falls below sigma only at the effective
    (railed) shallow effective slope the data prefer. At 353.15 K, alpha_a=0.5 corresponds to about
    140 mV/dec. This conventional symmetric-BV value is a local sensitivity point, not an assertion
    about the true multistep IrOx OER kinetics. This thresholded rank also depends on the stated
    local perturbation metric; only the reduced-model structural null is metric-independent.

CORRECTIONS over the first draft (each caught by independent adversarial recomputation):
  #2  third-direction signal is ~0.17-0.19 sigma (3rd scaled SV ~0.84-0.96 mV), NOT "~0.6 sigma".
  #3  the identifiable ln(J) slope is B = (RT/F)(1/alpha_a + 1/alpha_c) (anode+cathode, cathode-dominated);
      the STRUCTURAL-NULL ratio uses the anode-only RT/(alpha_a F). These are different objects -- reported both.
  #4  the {1,lnJ,J} reduction residual (~1.4 mV for the canonical OEDI curves) is CATHODE asinh curvature
      (j0_c=0.1 => J/2j0_c ~ 1-15, not
      high-field); the ANODE Tafel reduction is exact to ~0 uV. Decomposed explicitly.
  #5  cond([1,lnJ,J]) ~ 9 is WELL-conditioned and is NOT the cause of 3->2; the prior-scaled parameter-Jacobian
      cond ~1e13 is circular (= 1/eps from the exact null). The 3->2 evidence is "3rd scaled SV < sigma".
  #6  the exact reduced-model null is dataset-independent only at FIXED T (B = RT/(alpha_a F) constant); under multi-T it
      degrades to an approximate null (~1 mV/dex). Quantified.
  #7  noise-resolved rank 2 is metric/noise/window/operating-point-contingent
      (alpha_a set to 0.5 -> rank 3). Quantified as a local sensitivity, not a constrained refit.

Output: results/calibration/identifiability_theory.json + ASCII report.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from scipy.optimize import least_squares

from calibration.loso_test import load_all_sources
from calibration.step3_multi_lit_external import load_base_params, to_pem_params
from calibration.pem_model import V_cell_array, R_GAS, F_CONST

HOME = "OEDI_8567"
SIGMA_V = 0.005
PRIOR_SCALE = np.array([0.05, 1.0, 0.5, 0.03])      # [E_rev0, log10 j0a, alpha_a, R_c]
PRIOR_SCALE_ALT = {"ones": np.array([1.0, 1.0, 1.0, 1.0]), "2x": PRIOR_SCALE * 2.0}
LO = np.array([1.05, np.log10(1e-14), 0.8, 0.0])
HI = np.array([1.32, np.log10(1e-8), 5.0, 0.20])


def epb_V(theta, T, P, J, pp):
    return V_cell_array(T, P, J, j0_a=10.0 ** theta[1], alpha_a=theta[2], j0_c=pp.j0_c_Acm2,
                        alpha_c=pp.alpha_c, delta_mem_cm=pp.delta_mem_cm, sigma_ref=pp.sigma_ref_Scm,
                        E_a_K=pp.E_a_K, R_contact=max(theta[3], 0.0), dEdT=pp.dEdT_VK, E_rev0=theta[0])


def eta_cathode(theta, T, J, pp):
    return (R_GAS * T) / (pp.alpha_c * F_CONST) * np.arcsinh(J / (2.0 * pp.j0_c_Acm2))


def fit_epb(T, P, J, V, pp, x0):
    x0 = np.clip(x0, LO + 1e-9, HI - 1e-9)
    sol = least_squares(lambda th: epb_V(th, T, P, J, pp) - V, x0, bounds=(LO, HI), method="trf", max_nfev=600)
    return sol.x


def jac_scaled(theta, T, P, J, pp, scale):
    G = np.zeros((len(J), 4))
    for k in range(4):
        h = max(1e-5, abs(theta[k]) * 1e-4)
        tp, tm = theta.copy(), theta.copy(); tp[k] += h; tm[k] -= h
        G[:, k] = (epb_V(tp, T, P, J, pp) - epb_V(tm, T, P, J, pp)) / (2 * h)
    return G * scale[None, :]


def lstsq_resid_mV(basis, y):
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return float(np.sqrt(np.mean((basis @ coef - y) ** 2)) * 1e3)


def main():
    all_df = load_all_sources(); base = load_base_params()
    pp = to_pem_params(base.__dict__ if hasattr(base, "__dict__") else base)
    home = all_df[all_df["source"] == HOME]
    rows = []
    for cfg, c in home.groupby(home["config"].astype(str), sort=True):
        c = c.sort_values("J_Acm2")
        if len(c) < 5:
            continue
        curve_group = str(c["curve_group"].iloc[0]) if "curve_group" in c else str(cfg)
        T = c["T_K"].values; P = c["P_bar"].values; J = c["J_Acm2"].values; V = c["V_cell_V"].values
        x0 = np.array([pp.E_rev0_V, np.log10(pp.j0_a_Acm2), pp.alpha_a, pp.R_contact_Ohmcm2], float)
        th = fit_epb(T, P, J, V, pp, x0)
        Tm = float(T.mean())
        B_anode = R_GAS * Tm / (th[2] * F_CONST)                         # RT/(alpha_a F)  -- the NULL ratio
        B_cathode = R_GAS * Tm / (pp.alpha_c * F_CONST)                  # RT/(alpha_c F)
        Vepb = epb_V(th, T, P, J, pp)
        one, lnJ = np.ones_like(J), np.log(J)
        basis = np.column_stack([one, lnJ, J])

        # TIER 1 -- exact structural null {E_rev0 <-> ln j0_a}
        eps = 1.0
        d_raw = np.array([B_anode * np.log(10.0) * eps, eps, 0.0, 0.0])
        null_dV_uV = float(np.sqrt(np.mean((epb_V(th + d_raw, T, P, J, pp) - Vepb) ** 2)) * 1e6)
        # scaling-invariance of the rank deficit + the null direction match
        cos_by_scale, sv4_by_scale = {}, {}
        for name, sc in {"default": PRIOR_SCALE, **PRIOR_SCALE_ALT}.items():
            _, sv, Vt = np.linalg.svd(jac_scaled(th, T, P, J, pp, sc))
            d_sc = d_raw / sc; d_sc /= np.linalg.norm(d_sc)
            cos_by_scale[name] = round(float(abs(np.dot(d_sc, Vt[-1]))), 6)
            sv4_by_scale[name] = float(sv[-1])
        # default-scale spectrum for the practical-rank diagnostics
        _, sv, _ = np.linalg.svd(jac_scaled(th, T, P, J, pp, PRIOR_SCALE))
        eff_rank = int(np.sum(sv > SIGMA_V))
        sv3_over_sigma = float(sv[2] / SIGMA_V)                          # CORRECTED 3rd-direction signal

        # TIER 1b -- anode vs cathode reduction decomposition (relabel #4)
        red_full_uV = lstsq_resid_mV(basis, Vepb) * 1e3                  # total {1,lnJ,J} residual (uV)
        red_anode_uV = lstsq_resid_mV(basis, Vepb - eta_cathode(th, T, J, pp)) * 1e3   # anode-only (uV)
        red_cathode_uV = lstsq_resid_mV(basis, eta_cathode(th, T, J, pp)) * 1e3        # cathode alone (uV)

        # TIER 2 contingency -- textbook-reference alpha_a=0.5 -> 3rd SV exceeds sigma (rank 3) (#7)
        th_phys = th.copy(); th_phys[2] = 0.5
        _, sv_phys, _ = np.linalg.svd(jac_scaled(th_phys, T, P, J, pp, PRIOR_SCALE))
        sv3_phys_mV = float(sv_phys[2] * 1e3)
        eff_rank_phys = int(np.sum(sv_phys > SIGMA_V))

        # conditioning, correctly labelled (#5)
        sd = np.linalg.svd(basis, compute_uv=False)
        design_cond = float(sd[0] / sd[-1])                              # ~9, WELL-conditioned (not the cause)
        ident_subspace_cond = float(sv[0] / sv[2])                       # ~300+, conditioning of the 3 resolvable dirs

        rows.append({"config": str(cfg), "curve_id": str(cfg), "curve_group": curve_group,
                     "T_K": round(Tm, 1), "alpha_a_fit": round(float(th[2]), 3),
                     "Jmin_over_2j0a": f"{float(J.min()/(2*10**th[1])):.1e}",
                     "null_dV_uV_eps1": round(null_dV_uV, 4), "cos_null_by_scale": cos_by_scale,
                     "sv4_by_scale": {k: float(f"{v:.2e}") for k, v in sv4_by_scale.items()},
                     "eff_rank": eff_rank, "sv3_over_sigma": round(sv3_over_sigma, 3),
                     "sv_scaled": [round(float(s), 5) for s in sv],
                     "red_total_uV": round(red_full_uV, 1), "red_anode_uV": round(red_anode_uV, 3),
                     "red_cathode_uV": round(red_cathode_uV, 1),
                     "B_anode_null_ratio_V": round(B_anode, 5), "B_identifiable_slope_V": round(B_anode + B_cathode, 5),
                     "sv3_physical_alpha0p5_mV": round(sv3_phys_mV, 2), "eff_rank_physical_alpha0p5": eff_rank_phys,
                     "design_cond_1lnJJ": round(design_cond, 6),
                     "identifiable_subspace_cond": round(ident_subspace_cond, 3)})

    # multi-T null degradation (#6): synthetic isobar, 4 T, operational J, null with B at mean T
    Tg = np.array([333.15, 343.15, 353.15, 363.15]); Jg = np.linspace(0.2, 3.0, 12)
    TT = np.repeat(Tg, len(Jg)); JJ = np.tile(Jg, len(Tg)); PP = np.ones_like(TT)
    th0 = np.array([pp.E_rev0_V, np.log10(pp.j0_a_Acm2), 3.0, pp.R_contact_Ohmcm2], float)
    Bmean = R_GAS * TT.mean() / (th0[2] * F_CONST)
    multiT_null_uV = {}
    for dex in (0.5, 1.0):
        d = np.array([Bmean * np.log(10.0) * dex, dex, 0.0, 0.0])
        v0 = epb_V(th0, TT, PP, JJ, pp); v1 = epb_V(th0 + d, TT, PP, JJ, pp)
        multiT_null_uV[f"{dex}dex"] = round(float(np.sqrt(np.mean((v1 - v0) ** 2)) * 1e6), 1)

    # Replicate curves are genuine measurements but are nested in seven OEDI condition groups.
    # Every headline summary therefore gives each condition group equal weight.
    groups = sorted({r["curve_group"] for r in rows})
    def group_values(k):
        return [float(np.median([r[k] for r in rows if r["curve_group"] == g])) for g in groups]
    def med(k): return float(np.median(group_values(k)))
    group_rows = []
    for g in groups:
        rr = [r for r in rows if r["curve_group"] == g]
        group_rows.append({
            "curve_group": g,
            "n_replicate_curves": len(rr),
            "median_eff_rank": int(np.rint(np.median([r["eff_rank"] for r in rr]))),
            "median_eff_rank_physical_alpha0p5": int(np.rint(np.median(
                [r["eff_rank_physical_alpha0p5"] for r in rr]))),
            "median_sv3_over_sigma": round(float(np.median([r["sv3_over_sigma"] for r in rr])), 4),
        })
    min_high_field_ratio = min(float(r["Jmin_over_2j0a"]) for r in rows)
    high_field_order = int(np.floor(np.log10(min_high_field_ratio)))
    agg = {"n_curves": len(rows), "n_configuration_groups": len(groups),
           "n_configs_legacy_curve_count": len(rows),
           "median_eff_rank": int(np.rint(np.median([r["median_eff_rank"] for r in group_rows]))),
           "TIER1_structural": {
               "median_null_dV_uV_eps1": round(med("null_dV_uV_eps1"), 4),
               "cos_null_min_over_all_scales": round(min(min(r["cos_null_by_scale"].values()) for r in rows), 6),
               "max_sv4_over_all_scales": float(f"{max(max(r['sv4_by_scale'].values()) for r in rows):.2e}"),
               "anode_reduction_err_uV_median": round(med("red_anode_uV"), 3),
               "note": ("rank-1 deficit {E_rev0<->ln j0a} is exact in the Tafel-reduced anodic model; "
                        "the full-asinh numerical check is indistinguishable from zero here because "
                        f"J/(2j0a) is of order 10^{high_field_order} and above across the fitted records "
                        f"(minimum {min_high_field_ratio:.1e})")},
           "TIER1b_reduction_decomposition_uV": {
               "total_to_1lnJJ": round(med("red_total_uV"), 1), "anode_only": round(med("red_anode_uV"), 3),
               "cathode_alone": round(med("red_cathode_uV"), 1),
               "note": "the ~1.4 mV reduction residual is CATHODE asinh curvature (j0_c not high-field); the anodic Tafel reduction is numerically exact over this window"},
           "TIER2_practical": {
               "median_sv3_over_sigma": round(med("sv3_over_sigma"), 3),
               "sv3_over_sigma_range_across_groups": [round(min(group_values("sv3_over_sigma")), 3), round(max(group_values("sv3_over_sigma")), 3)],
               "median_sv3_physical_alpha0p5_mV": round(med("sv3_physical_alpha0p5_mV"), 2),
               "median_eff_rank_physical_alpha0p5": int(np.rint(np.median(
                   [r["median_eff_rank_physical_alpha0p5"] for r in group_rows]))),
               "note": ("3rd direction ~0.17-0.19 sigma at the effective (railed) slope => rank 2; "
                        "at textbook-reference alpha=0.5 the 3rd SV exceeds sigma => rank 3 "
                        "(a local sensitivity, not asserted true IrOx kinetics)")},
           "conditioning": None,  # filled cleanly below
           "B_identity": {"null_ratio_anode_RT_over_aaF_V": round(med("B_anode_null_ratio_V"), 5),
                          "identifiable_slope_anode_plus_cathode_V": round(med("B_identifiable_slope_V"), 5),
                          "note": "structural null uses anode RT/(aa F); the empirically identifiable ln J slope is RT/F (1/aa + 1/ac), cathode-dominated"},
           "dataset_independence_scope": {"multiT_null_residual_uV": multiT_null_uV,
                          "note": "the reduced-model null is exact only at fixed T; pressure does not enter its coefficient. Under multi-T, B=RT/(aa F) varies and the null becomes approximate."}}
    # fix conditioning block cleanly
    agg["conditioning"] = {"design_cond_1lnJJ_well_conditioned": round(med("design_cond_1lnJJ"), 1),
        "note": "design cond ~9 is WELL-conditioned => NOT the cause of 3->2; the cause is 3rd scaled SV < sigma. The cond ~1e13 (l3_reparam) is the parameter-Jacobian cond = 1/eps from the exact null (circular), not independent evidence."}

    t1, t1b, t2 = agg["TIER1_structural"], agg["TIER1b_reduction_decomposition_uV"], agg["TIER2_practical"]
    print(f"OEDI home curves/groups: {agg['n_curves']}/{agg['n_configuration_groups']}   "
          f"group-weighted median eff_rank {agg['median_eff_rank']}/4   sigma={SIGMA_V*1e3:.0f} mV\n")
    print("TIER 1 (STRUCTURAL, exact, scaling-invariant): null {E_rev0 <-> ln j0a}")
    print(f"   null dV (eps=1.0 finite step): {t1['median_null_dV_uV_eps1']} uV ;  cos with measured null (all scales) min = {t1['cos_null_min_over_all_scales']} ;  smallest sv (all scales) <= {t1['max_sv4_over_all_scales']}")
    print(f"   anode Tafel reduction error: {t1b['anode_only']} uV (exact)  |  total {{1,lnJ,J}} residual {t1b['total_to_1lnJJ']} uV = CATHODE curvature ({t1b['cathode_alone']} uV)")
    print("\nTIER 2 (PRACTICAL, sigma/window/operating-point dependent): 3rd direction")
    print(f"   3rd scaled SV = {t2['median_sv3_over_sigma']} sigma "
          f"(group range {t2['sv3_over_sigma_range_across_groups']})")
    print(f"   at textbook-reference alpha=0.5: 3rd SV = {t2['median_sv3_physical_alpha0p5_mV']} mV > {SIGMA_V*1e3:.0f} mV => eff_rank {t2['median_eff_rank_physical_alpha0p5']} (local sensitivity; rank-2 is practical, not structural)")
    print(f"\nB identity: null ratio (anode) = {agg['B_identity']['null_ratio_anode_RT_over_aaF_V']} V ; identifiable slope (anode+cathode) = {agg['B_identity']['identifiable_slope_anode_plus_cathode_V']} V")
    print(f"conditioning: design cond([1,lnJ,J]) = {agg['conditioning']['design_cond_1lnJJ_well_conditioned']} (well-conditioned; NOT the 3->2 cause)")
    print(f"dataset-independence scope: multi-T null residual = {multiT_null_uV} uV (exact only at fixed T)")

    out = {"purpose": "two-tier identifiability: exact Tafel-reduced structural null plus a metric/noise/window-conditional practical sub-sigma direction",
           "home": HOME, "sigma_V_mV": SIGMA_V * 1e3, "analysis_unit": "curve, nested in configuration group; aggregate summaries give each group equal weight",
           "aggregate": agg, "per_curve": rows, "per_group": group_rows,
           "per_config": rows,
           "adversarial_corrections_applied": ["#2 3rd-dir ~0.17-0.19 sigma not 0.6", "#3 B=anode+cathode vs null=anode-only",
               "#4 0.8mV residual is cathode curvature not anode", "#5 design cond~9 not 1e13(circular)",
               "#6 dataset-indep only at fixed T", "#7 rank-2 practical (reference alpha=0.5 -> rank 3)"]}
    (ROOT / "results" / "calibration" / "identifiability_theory.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nsaved: results/calibration/identifiability_theory.json")


if __name__ == "__main__":
    main()
