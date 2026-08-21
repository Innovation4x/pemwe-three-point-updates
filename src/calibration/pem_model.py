"""
src/calibration/pem_model.py

Physically-grounded PEM electrolyzer cell-voltage model used for OEDI
parameter calibration and for downstream MATLAB / NREL data regeneration.

The functional form mirrors the structure already used in MATLAB
(`src/data_gen/matlab_sweep.py`) and in NREL/electrolyzer
(`PEMCell.calc_cell_voltage`), but exposes every parameter that varies
across vendors and operating points, so that scipy.optimize can fit them
to OEDI H2NEW measurements.

V_cell(T, P, J) =
    E_rev(T, P)
  + eta_act_a(T, J; j0_a, alpha_a)
  + eta_act_c(T, J; j0_c, alpha_c)
  + J * (R_mem(T; delta_mem, sigma_ref, E_a) + R_contact)

References:
  Nernst:    Bard & Faulkner (2001), eq. 2.1.4
  BV:        Newman & Thomas-Alyea (2004), Ch. 8
  Membrane:  Springer et al. (1991), J. Electrochem. Soc. 138(8)
  IrO2 anode: Marshall et al. (2007), Int. J. Hydrogen Energy 32:2320
  Carmo 2013 (Int. J. Hydrogen Energy 38:4901) — PEM design review
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

R_GAS = 8.314      # J/(mol*K)
F_CONST = 96485.0  # C/mol


@dataclass
class PEMParams:
    """Calibratable PEM cell parameters.

    Default values reflect the *uncalibrated* MATLAB inline-script setup
    in `src/data_gen/matlab_sweep.py`. Calibration overrides these.
    """
    # Reversible voltage
    E_rev0_V: float = 1.229
    dEdT_VK: float = -8.5e-4         # dE_rev/dT [V/K]

    # Anode (IrO2) kinetics
    j0_a_Acm2: float = 1.0e-6        # anode exchange current density [A/cm^2]
    alpha_a: float = 0.5             # anode charge transfer coefficient

    # Cathode (Pt/C) kinetics
    j0_c_Acm2: float = 1.0e-3        # cathode exchange current density [A/cm^2]
    alpha_c: float = 0.5             # cathode charge transfer coefficient

    # Membrane (Nafion 117 default)
    delta_mem_cm: float = 0.0178     # 178 um Nafion 117 [cm]
    sigma_ref_Scm: float = 0.5193    # reference conductivity at 303.15 K [S/cm]
    E_a_K: float = 1144.0            # activation temperature (E_a/R) [K]

    # Contact / bipolar plate / interfacial resistance
    R_contact_Ohmcm2: float = 0.0    # additional ohmic on top of membrane [Ohm*cm^2]

    # Optional: anode active site multiplier (loading-dependent)
    j0_a_scale: float = 1.0          # multiplicative correction (per-config)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_pem_parameter_aliases(parameters: dict) -> dict:
    """Map legacy serialized parameter names to active model fields.

    Older calibration artifacts stored ``E_a_K_Springer`` while ``PEMParams``
    consumes ``E_a_K``.  Returning both names preserves legacy regeneration
    code, and an exact conflict check prevents a silent fallback to the class
    default (1144 K) or an ambiguous activation temperature.
    """
    out = dict(parameters)
    legacy = out.get("E_a_K_Springer")
    active = out.get("E_a_K")
    if active is None and legacy is not None:
        out["E_a_K"] = legacy
    elif legacy is None and active is not None:
        out["E_a_K_Springer"] = active
    elif active is not None and legacy is not None and float(active) != float(legacy):
        raise ValueError(
            f"conflicting E_a_K aliases: E_a_K={active}, E_a_K_Springer={legacy}")
    return out


def E_rev(T_K, P_bar, p: PEMParams):
    """Nernst reversible cell voltage at (T_K, P_bar)."""
    return (
        p.E_rev0_V
        + p.dEdT_VK * (T_K - 298.15)
        + (R_GAS * T_K) / (2.0 * F_CONST) * np.log(P_bar ** 1.5)
    )


def eta_act_anode(T_K, J, p: PEMParams):
    """Anode activation overpotential (Butler-Volmer, asinh form).

    With alpha_a around 0.5 the asinh form ~ Tafel at high J.
    """
    j0 = p.j0_a_Acm2 * p.j0_a_scale
    return (R_GAS * T_K) / (p.alpha_a * F_CONST) * np.arcsinh(J / (2.0 * j0))


def eta_act_cathode(T_K, J, p: PEMParams):
    """Cathode activation overpotential.

    For PEM, HER on Pt is fast so this is usually small (10-30 mV).
    """
    j0 = p.j0_c_Acm2
    return (R_GAS * T_K) / (p.alpha_c * F_CONST) * np.arcsinh(J / (2.0 * j0))


def sigma_mem(T_K, p: PEMParams):
    """Springer-form temperature-dependent membrane conductivity [S/cm]."""
    return p.sigma_ref_Scm * np.exp(p.E_a_K * (1.0 / 303.15 - 1.0 / T_K))


def R_ohmic(T_K, p: PEMParams):
    """Total ohmic specific resistance [Ohm*cm^2]: membrane + contact."""
    return p.delta_mem_cm / sigma_mem(T_K, p) + p.R_contact_Ohmcm2


def V_cell(T_K, P_bar, J, p: PEMParams):
    """Full cell voltage [V]."""
    return (
        E_rev(T_K, P_bar, p)
        + eta_act_anode(T_K, J, p)
        + eta_act_cathode(T_K, J, p)
        + J * R_ohmic(T_K, p)
    )


# ------------------------------------------------------------------
# Plain numpy helper (no dataclass) for scipy.optimize hot loops
# ------------------------------------------------------------------

def V_cell_array(
    T_K, P_bar, J,
    *,
    j0_a, alpha_a, j0_c, alpha_c,
    delta_mem_cm, sigma_ref, E_a_K,
    R_contact, dEdT, E_rev0=1.229,
):
    """Vectorized V_cell for optimizer hot loops.

    All scalar parameters can be NumPy floats. T_K, P_bar, J can be
    arrays of equal shape (broadcasting is supported).
    """
    T_K = np.asarray(T_K, dtype=np.float64)
    P_bar = np.asarray(P_bar, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)

    E_r = E_rev0 + dEdT * (T_K - 298.15) + (R_GAS * T_K) / (2.0 * F_CONST) * np.log(P_bar ** 1.5)
    eta_a = (R_GAS * T_K) / (alpha_a * F_CONST) * np.arcsinh(J / (2.0 * j0_a))
    eta_c = (R_GAS * T_K) / (alpha_c * F_CONST) * np.arcsinh(J / (2.0 * j0_c))
    sigma = sigma_ref * np.exp(E_a_K * (1.0 / 303.15 - 1.0 / T_K))
    R_ohm = delta_mem_cm / sigma + R_contact
    return E_r + eta_a + eta_c + J * R_ohm
