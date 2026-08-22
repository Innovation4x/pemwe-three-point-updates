"""Build Figure 2: structural null and practical observability.

Only verified scalar checks and panel rows are rendered.  No response curves
or unreported singular values are synthesized.  All diagrams and quantitative
marks remain native Matplotlib vectors.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import numpy as np
import pandas as pd

from figure_common import (
    C,
    ROOT,
    clean_axis,
    common_parser,
    make_figure,
    observed_min_font,
    panel_label,
    read_csv,
    save_bundle,
    sha256_file,
    write_source_data,
)


STEM = "Figure2_observability"
SOURCE_DATA_NAME = "Figure2_source_data.csv"
SCRIPT_PATH = Path(__file__).resolve()
REFERENCE_SCALE_MV = 5.0
SCALE_PLOT_MIN_MV = 0.42
SCALE_PLOT_MAX_MV = 25.0
PANEL_A_FRAME_LW_PT = 0.50
PANEL_A_INNER_PAD_X = 0.020
PANEL_A_FRAME_TINT = 0.62
PANEL_A_FRAME_ROUNDING = 0.012

_NORMALIZED_GROUPS = {
    "Gravure, 20wt% IrO2, R120": "Gravure, 20 wt% IrO2, R120",
    "Gravure, 20wt% IrO2, R80": "Gravure, 20 wt% IrO2, R80",
    "Gravure, 30wt% IrO2, R80": "Gravure, 30 wt% IrO2, R80",
    "Slot, 20wt% IrO2, 1.73 mL min-1": "Slot, 20 wt% IrO2, 1.73 mL min-1",
    "Slot, 20wt% IrO2, 2.6 mL min-1": "Slot, 20 wt% IrO2, 2.60 mL min-1",
    "Slot, 20wt% IrO2, 3.47 mL min-": "Slot, 20 wt% IrO2, 3.47 mL min-1",
    "Spray": "Spray",
}

_DISPLAY_GROUPS = {
    "Gravure, 20wt% IrO2, R120": "Gravure | 20 wt% IrO2 | R120",
    "Gravure, 20wt% IrO2, R80": "Gravure | 20 wt% IrO2 | R80",
    "Gravure, 30wt% IrO2, R80": "Gravure | 30 wt% IrO2 | R80",
    "Slot, 20wt% IrO2, 1.73 mL min-1": "Slot | 20 wt% IrO2 | 1.73 mL min-1",
    "Slot, 20wt% IrO2, 2.6 mL min-1": "Slot | 20 wt% IrO2 | 2.60 mL min-1",
    "Slot, 20wt% IrO2, 3.47 mL min-": "Slot | 20 wt% IrO2 | 3.47 mL min-1",
    "Spray": "Spray",
}


def _tint(color: str, frac: float) -> tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)


def _round_box(
    ax, x, y, w, h, *, fc, ec, lw=1.0, aspect=2.0, rounding=0.035,
    zorder=2,
):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, transform=ax.transAxes,
        boxstyle=f"round,pad=0,rounding_size={rounding}", fc=fc, ec=ec, lw=lw,
        mutation_aspect=aspect, clip_on=False, zorder=zorder))


def _snapshot(paths: list[Path]) -> dict[str, str]:
    return {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p)
            for p in paths if p.is_file()}


def _protected_paths() -> list[Path]:
    candidates = [ROOT / "results" / "publication" / "main.tex"]
    live = ROOT / "analysis"
    candidates.extend(live / f"fig2_observability.{ext}" for ext in ("pdf", "svg", "png"))
    return [path for path in candidates if path.is_file()]


def _locate_gate15(input_root: Path) -> Path:
    candidates = [
        input_root / "gate15_rank_and_scale.json",
        input_root.parent / "gate1" / "gate15_rank_and_scale.json",
        input_root.parent.parent / "gate1" / "gate15_rank_and_scale.json",
        ROOT / "analysis" / "gate1" /
        "gate15_rank_and_scale.json",
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("gate15_rank_and_scale.json was not found near --input-root")


def _derive_scale_staircase(b: pd.DataFrame) -> pd.DataFrame:
    """Derive the exact panel-c staircase from the seven panel-b thresholds."""
    thresholds = np.sort(b["s3_mV"].to_numpy(float))
    unique_thresholds = np.unique(thresholds)
    if not (SCALE_PLOT_MIN_MV < unique_thresholds[0]
            and unique_thresholds[-1] < SCALE_PLOT_MAX_MV):
        raise AssertionError("Panel-c display domain does not bracket every critical scale")
    sigma = np.concatenate((
        np.array([SCALE_PLOT_MIN_MV]),
        unique_thresholds,
        np.array([SCALE_PLOT_MAX_MV]),
    ))
    # A group resolves only when s3 > sigma_V. At an exact critical scale the
    # corresponding group therefore belongs to the lower-count step.
    counts = np.array([
        np.count_nonzero(thresholds > value)
        for value in sigma
    ], dtype=int)
    dropped = np.array([
        np.count_nonzero(np.isclose(thresholds, value, rtol=0.0, atol=1e-12))
        for value in sigma
    ], dtype=int)
    roles = (
        ["display-domain start"]
        + ["critical scale"] * len(unique_thresholds)
        + ["display-domain end"]
    )
    return pd.DataFrame({
        "sigma_mV": sigma,
        "n_rank3_of_7": counts,
        "groups_dropping_at_sigma": dropped,
        "step_vertex_role": roles,
    })


def _load_and_validate(input_root: Path):
    a, pa = read_csv(input_root, "fig2a_null_checks.csv",
                     ["check", "max_abs_dV_mV", "status"])
    b, pb = read_csv(input_root, "fig2b_sv3.csv",
                     ["group", "sv3_over_sigma", "short_id"])
    c, pc = read_csv(input_root, "fig2c_sigma.csv",
                     ["sigma_mV", "n_rank3_of_7"])
    gate_path = _locate_gate15(input_root)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))

    a["max_abs_dV_mV"] = pd.to_numeric(a["max_abs_dV_mV"], errors="raise")
    b["sv3_over_sigma"] = pd.to_numeric(b["sv3_over_sigma"], errors="raise")
    c["sigma_mV"] = pd.to_numeric(c["sigma_mV"], errors="raise")
    c["n_rank3_of_7"] = pd.to_numeric(c["n_rank3_of_7"], errors="raise")
    for label, frame, cols in (
        (pa.name, a, ["max_abs_dV_mV"]),
        (pb.name, b, ["sv3_over_sigma"]),
        (pc.name, c, ["sigma_mV", "n_rank3_of_7"]),
    ):
        if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: non-finite quantitative values")

    if set(a["check"]) != {"reduced_form_exact", "full_asinh_at_this_prior"} or len(a) != 2:
        raise AssertionError("Panel a must contain the separate exact and prior-specific checks")
    exact = float(a.loc[a["check"].eq("reduced_form_exact"), "max_abs_dV_mV"].iloc[0])
    near = float(a.loc[a["check"].eq("full_asinh_at_this_prior"), "max_abs_dV_mV"].iloc[0])
    tier1 = gate["tier1_exact_null"]
    if exact != float(tier1["max_abs_dV_reduced_form_mV"]):
        raise AssertionError("Reduced-form exact-null value differs from gate15")
    if near != float(tier1["max_abs_dV_full_asinh_backbone_mV"]):
        raise AssertionError("Full-asinh near-null value differs from gate15")
    if "prior-specific" not in " ".join(a["status"].astype(str)).lower():
        raise AssertionError("Panel a lost the prior-specific limitation")

    scope = gate["tier2_practical_rank"]["sigma_sweep_scope"]
    n_groups = int(scope["n_configuration_groups"])
    n_curves = int(scope["n_curves"])
    if len(b) != n_groups or b["group"].nunique() != n_groups:
        raise AssertionError("Panel b must contain all seven distinct OEDI configuration groups")
    if np.any(b["sv3_over_sigma"].to_numpy(float) <= 0):
        raise AssertionError("Panel b log-scale values must be positive")
    if np.any(b["sv3_over_sigma"].to_numpy(float) >= 1):
        raise AssertionError("The verified panel-b values are expected to remain below threshold 1")
    source_groups = b["group"].astype(str)
    unknown_groups = sorted(set(source_groups).difference(_NORMALIZED_GROUPS))
    if unknown_groups:
        raise AssertionError(f"Panel b contains unmapped configuration groups: {unknown_groups}")
    b["source_group"] = source_groups
    b["configuration_group"] = source_groups.map(_NORMALIZED_GROUPS)
    b["display_label"] = source_groups.map(_DISPLAY_GROUPS)
    b["s3_mV"] = (REFERENCE_SCALE_MV * b["sv3_over_sigma"]).round(4)

    c = c.sort_values("sigma_mV", kind="stable").reset_index(drop=True)
    if np.any(np.diff(c["sigma_mV"].to_numpy(float)) <= 0):
        raise AssertionError("Panel c sigma values must be strictly increasing")
    counts = c["n_rank3_of_7"].to_numpy(float)
    if not np.all(counts == np.round(counts)) or np.any((counts < 0) | (counts > n_groups)):
        raise AssertionError("Panel c group counts must be integers from 0 to seven")
    aggregate = scope["aggregate_rank_by_sigma"]
    for row in c.itertuples(index=False):
        key = f"{float(row.sigma_mV):g}"
        if key not in aggregate or int(row.n_rank3_of_7) != int(aggregate[key]["n_rank3"]):
            raise AssertionError(f"Panel c row for sigma={key} differs from gate15")
        derived_count = int(np.count_nonzero(
            b["s3_mV"].to_numpy(float) > float(row.sigma_mV)
        ))
        if int(row.n_rank3_of_7) != derived_count:
            raise AssertionError(
                f"Panel c row for sigma={key} is inconsistent with the strict "
                "s3 > sigma_V rule applied to panel b"
            )

    critical = tuple(float(value) for value in scope["sigma_crit_rank3_range_mV"])
    if len(critical) != 2 or not (0 < critical[0] <= critical[1]):
        raise AssertionError("Invalid critical-scale range in gate15")
    b_critical = np.sort(b["s3_mV"].to_numpy(float))
    if not np.allclose(
        [b_critical[0], b_critical[-1]], critical, rtol=0.0, atol=1e-12
    ):
        raise AssertionError("Critical-scale range is not derived from panel-b values")
    c_step = _derive_scale_staircase(b)
    unique_critical = np.unique(b_critical)
    probe_count = int(np.count_nonzero(b_critical > 0.85))
    if probe_count != 4:
        raise AssertionError("Panel-c strict staircase failed its 0.85 mV sentinel")
    five_mv_note = str(gate["five_mV_label_frozen"])
    required_scope = (
        "best-case in-house reproducibility reference",
        "not a cross-laboratory repeatability value",
        "per-source measured stochastic noise floor",
    )
    if any(token not in five_mv_note for token in required_scope):
        raise AssertionError("gate15 no longer carries the required 5 mV limitation")

    assertions = {
        "main_panel_count": 3,
        "main_panel_labels": ["a", "b", "c"],
        "panel_d_plotted_in_main": False,
        "joint_constraint_plotted_in_main": False,
        "structural_checks": 2,
        "panel_a_enclosing_frame": True,
        "panel_a_frame_linewidth_pt": PANEL_A_FRAME_LW_PT,
        "panel_a_frame_grey_tint": PANEL_A_FRAME_TINT,
        "panel_a_frame_rounding_axes": PANEL_A_FRAME_ROUNDING,
        "panel_a_inner_horizontal_padding_axes": PANEL_A_INNER_PAD_X,
        "exact_null_max_abs_dV_mV": exact,
        "prior_specific_near_null_max_abs_dV_mV": near,
        "practical_rank_groups": n_groups,
        "practical_rank_curves": n_curves,
        "only_third_scaled_singular_value_plotted": True,
        "main_rank_result_uses_curve_specific_fitted_references_under_one_declared_window_and_metric_protocol": True,
        "reference_slope_sensitivity_plotted_in_main": False,
        "current_window_sensitivity_plotted_in_main": False,
        "alternative_metric_sensitivity_plotted_in_main": False,
        "sigma_sweep_rows": int(len(c)),
        "critical_scale_range_mV": list(critical),
        "critical_scale_values_mV": [
            round(float(value), 4) for value in unique_critical
        ],
        "panel_c_plot_encoding": "exact integer post staircase",
        "panel_c_resolution_rule": "strict s3 > sigma_V",
        "panel_c_step_vertices": int(len(c_step)),
        "panel_c_grid_cross_validated_from_panel_b": True,
        "panel_c_count_at_0_85_mV": probe_count,
        "panel_b_source_group_preserved": True,
        "panel_b_normalized_configuration_group_provided": True,
        "panel_b_wt_percent_labels": True,
        "five_mV_annotation": "5 mV literature ref.",
        "five_mV_is_reference_not_measured_noise_floor": True,
        "response_curves_synthesized": False,
        "concept_png_used_as_data": False,
        "schematics_are_native_vector_primitives": True,
    }
    return (a, b, c, c_step, gate, critical, (pa, pb, pc, gate_path), assertions)


def _state_box(ax, xy: tuple[float, float], label: str, color: str,
               aspect: float = 2.0) -> None:
    x, y = xy
    _round_box(ax, x, y, 0.13, 0.225, fc=_tint(color, 0.92), ec=color, lw=1.0,
               aspect=aspect, rounding=0.018)
    ax.text(x + 0.065, y + 0.1125, label, transform=ax.transAxes, zorder=4,
            ha="center", va="center", fontsize=5.6, color=C["ink"], fontweight="bold")


def _draw_null_panel(ax, a: pd.DataFrame) -> None:
    """Full-width structural-null schematic: two parameter states related by the
    null direction give the same predicted response (exact for the reduced form,
    a fitted-state near-null for the full asinh backbone)."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # The panel letter remains outside the frame, aligned to its left edge.
    panel_label(ax, "a", x=0.0, y=1.045)
    exact = float(a.loc[a["check"].eq("reduced_form_exact"), "max_abs_dV_mV"].iloc[0])
    near = float(a.loc[a["check"].eq("full_asinh_at_this_prior"), "max_abs_dV_mV"].iloc[0])
    # Panel a is wide and short; this display aspect keeps box corners circular
    # (matches the panel's on-canvas width/height ratio, ~6.5).
    ASPECT = 6.5
    _round_box(
        ax, 0.0, 0.025, 1.0, 0.975,
        fc="none",
        ec=_tint(C["grey"], PANEL_A_FRAME_TINT),
        lw=PANEL_A_FRAME_LW_PT,
        aspect=ASPECT,
        rounding=PANEL_A_FRAME_ROUNDING,
        zorder=0,
    )

    # The evidence-level distinction is carried by the two short arrow labels;
    # the full canonical null direction is stated in-panel and scoped in the caption.
    ax.text(PANEL_A_INNER_PAD_X, 0.905,
            r"$\delta E_{\mathrm{rev}}^{0,\mathrm{eff}}=\varepsilon,\quad"
            r"\delta\log_{10}(j_{0,a}/J_{\rm ref})=\varepsilon/B_a$",
            ha="left", va="center", fontsize=5.4)

    rows = [
        (0.47, "Tafel-reduced", "exact", exact, "same response", "exact null"),
        (0.13, "Full asinh\nat fitted state", "near-null", near,
         "near-coincident", "Tafel-derived"),
    ]
    # Neutral cards avoid implying a performance ranking; the short labels
    # distinguish the analytic null from the fitted-state numerical near-null.
    for y, family, qualifier, value, response, arrow_label in rows:
        qc = C["grey"]
        yc = y + 0.1125
        ax.text(PANEL_A_INNER_PAD_X, yc, family, ha="left", va="center", fontsize=5.5,
                fontweight="bold")
        # A reference parameter state and its null-direction perturbation: two
        # different states that give the same predicted response.
        _state_box(ax, (0.16, y), "Reference", C["blue"], ASPECT)
        _state_box(ax, (0.425, y), "Perturbed", C["orange"], ASPECT)
        ax.add_patch(FancyArrowPatch((0.295, yc), (0.42, yc), transform=ax.transAxes,
                                     arrowstyle="<->", mutation_scale=8, lw=0.9,
                                     color=C["grey"], zorder=3))
        ax.text(0.3575, yc + 0.05, arrow_label + r" $\delta$",
                ha="center", va="bottom",
                fontsize=5.0, color=C["grey"], zorder=4)
        ax.add_patch(FancyArrowPatch((0.56, yc), (0.64, yc), transform=ax.transAxes,
                                     arrowstyle="-|>", mutation_scale=11, lw=1.0,
                                     color=C["grey"], zorder=3))
        _round_box(ax, 0.65, y - 0.015, 0.33, 0.255, fc=_tint(qc, 0.94),
                   ec=_tint(qc, 0.5), lw=0.9, aspect=ASPECT, rounding=0.016)
        # Divider sits in the gap between the left response text (ends ~0.806) and
        # the right value block (starts ~0.829), biased left so "max |dV|" breathes.
        ax.plot([0.81, 0.81], [y + 0.02, y + 0.205], transform=ax.transAxes,
                color=_tint(qc, 0.6), lw=0.6, zorder=3)
        ax.text(0.67, yc, response, ha="left", va="center", fontsize=5.7,
                fontweight="bold", color=C["ink"], zorder=4)
        # Right cell: the classification headline over its supporting value, as one
        # tight right-justified block centred on the row so the qualifier reads as
        # the verdict rather than a tag stranded in the corner.
        exp = int(np.floor(np.log10(abs(value))))
        mant = value / 10.0 ** exp
        ax.text(0.965, yc + 0.042, qualifier, ha="right", va="center", fontsize=5.6,
                color=C["ink"], fontweight="bold", zorder=4)
        ax.text(0.965, yc - 0.045,
                rf"max $|\Delta V|$ = ${mant:.2f}\times10^{{{exp}}}$ mV",
                ha="right", va="center", fontsize=5.1, color=C["grey"], zorder=4)


def _short_group_labels(groups: pd.Series) -> list[str]:
    replacements = {
        "Gravure, 20wt% IrO2, R120":
            r"Gravure $\cdot$ 20 wt% IrO$_2$ $\cdot$ R120",
        "Gravure, 20wt% IrO2, R80":
            r"Gravure $\cdot$ 20 wt% IrO$_2$ $\cdot$ R80",
        "Gravure, 30wt% IrO2, R80":
            r"Gravure $\cdot$ 30 wt% IrO$_2$ $\cdot$ R80",
        "Slot, 20wt% IrO2, 1.73 mL min-1":
            r"Slot $\cdot$ 20 wt% IrO$_2$ $\cdot$ 1.73 mL min$^{-1}$",
        "Slot, 20wt% IrO2, 2.6 mL min-1":
            r"Slot $\cdot$ 20 wt% IrO$_2$ $\cdot$ 2.60 mL min$^{-1}$",
        "Slot, 20wt% IrO2, 3.47 mL min-":
            r"Slot $\cdot$ 20 wt% IrO$_2$ $\cdot$ 3.47 mL min$^{-1}$",
        "Spray": "Spray",
    }
    return [replacements[str(group)] for group in groups]


def _draw_rank_panel(container, b: pd.DataFrame) -> None:
    """Show the clustered values and the distant threshold on a broken x axis."""
    container.set_axis_off()
    container.set_xlim(0, 1)
    container.set_ylim(0, 1)
    # Letter right-anchored to the plot's left edge (inset starts at x=0.015).
    panel_label(container, "b", x=0.016, y=1.05)
    # Group labels sit INSIDE the plot, above each lollipop, so the wide category
    # names need no left margin and the plot fills the panel. Provenance (OEDI,
    # 12 curves / 7 groups, curve-specific fitted references) is stated in the
    # caption, so the frame spans the full cell height to match panel c.
    # Inset bottom at 0 puts panel b's x-axis on the same figure line as panel c's.
    ax = container.inset_axes([0.015, 0.0, 0.80, 1.0])
    threshold_ax = container.inset_axes([0.875, 0.0, 0.125, 1.0], sharey=ax)

    ordered = b.sort_values("sv3_over_sigma", ascending=True, kind="stable").reset_index(drop=True)
    labels = _short_group_labels(ordered["group"])
    values = ordered["sv3_over_sigma"].to_numpy(float)
    y = np.arange(len(ordered))
    display_lo = float(values.min()) - 0.0028
    display_hi = float(values.max()) + 0.0050
    ax.hlines(y, display_lo, values, color=C["light_grey"], lw=0.9, zorder=1)
    ax.plot(values, y, linestyle="none", marker="o", ms=4.0, mfc=C["blue"],
            mec=C["white"], mew=0.4, zorder=3)
    for yi, value, label in zip(y, values, labels):
        ax.text(display_lo + 0.0015, yi + 0.15, label, va="bottom", ha="left",
                fontsize=5.1, color=C["ink"], zorder=4)
        ax.text(value + 0.0009, yi, f"{value:.3f}", va="center", ha="left",
                fontsize=5.0, color=C["blue"], zorder=4)
    ax.set_xlim(display_lo, display_hi)
    ax.set_ylim(-0.6, len(y) - 0.10)
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False)
    ax.xaxis.set_major_locator(FixedLocator([0.17, 0.18, 0.19]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.17", "0.18", "0.19"]))
    ax.xaxis.set_minor_locator(NullLocator())
    clean_axis(ax)

    threshold_ax.axvline(1.0, color=C["grey"], lw=0.9, ls=(0, (3, 2)))
    threshold_ax.set_xlim(0.985, 1.015)
    threshold_ax.set_xticks([1.0])
    threshold_ax.set_xticklabels(["1.0"])
    threshold_ax.tick_params(axis="y", left=False, labelleft=False)
    threshold_ax.spines["left"].set_visible(False)
    threshold_ax.spines["right"].set_visible(False)
    threshold_ax.spines["top"].set_visible(False)
    # The threshold is defined in the caption ("reference threshold at 1") and the
    # shared legend ("Reference / threshold"), so no in-panel label is needed.

    # Axis-break slashes straddling the x-axis line (container y=0); decoration only.
    for x0 in (0.822, 0.850):
        container.plot([x0, x0 + 0.020], [-0.018, 0.018], transform=container.transAxes,
                       color=C["ink"], lw=0.7, clip_on=False, solid_capstyle="round")
    container.text(0.50, -0.165, r"Third scaled singular value at 5 mV, $s_3/\sigma_V$",
                   transform=container.transAxes, ha="center", va="bottom", fontsize=6.5,
                   clip_on=False)


def _draw_scale_panel(
    ax,
    c: pd.DataFrame,
    c_step: pd.DataFrame,
    critical: tuple[float, float],
) -> None:
    sigma = c["sigma_mV"].to_numpy(float)
    count = c["n_rank3_of_7"].to_numpy(int)
    step_sigma = c_step["sigma_mV"].to_numpy(float)
    step_count = c_step["n_rank3_of_7"].to_numpy(int)
    # Critical transition band: sky fill PLUS thin dotted boundary rules so the
    # region is encoded by shape as well as colour (contract: no colour-only
    # meaning) and cannot be conflated with the blue data line under CVD.
    ax.axvspan(critical[0], critical[1], color=C["sky"], alpha=0.18, lw=0, zorder=0)
    for xb in critical:
        ax.axvline(xb, color=C["grey"], lw=0.7, ls=(0, (1, 1.6)), zorder=1)
    ax.step(step_sigma, step_count, where="post", color=C["blue"], lw=1.0, zorder=2)
    # The supplied coarse sweep remains visible as cross-validated grid points,
    # but it is not used as a continuous interpolation.
    ax.plot(sigma, count, linestyle="none", marker="o", ms=4.0,
            mfc=C["blue"], mec=C["white"], mew=0.4, zorder=3)
    ax.axvline(5.0, color=C["grey"], lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(5.15, 6.3, "5 mV literature ref.", ha="left", va="top", fontsize=5.1,
            color=C["grey"])
    # Transition range read from the loaded gate tuple, never hard-coded.
    ax.annotate(f"transition\n{critical[0]:.3f}–{critical[1]:.3f} mV",
                xy=(critical[1], 4.2), xytext=(1.45, 5.1), fontsize=5.0,
                color=C["ink"], ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.65, color=C["ink"]))
    ax.set_xscale("log")
    ax.set_xlim(0.42, 25.0)
    ax.set_ylim(-0.25, 7.35)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Assumed voltage scale (mV)")
    ax.set_ylabel("Groups resolving a third direction")
    # Letter aligned with the y-axis title's x position (title centre ~-0.082).
    panel_label(ax, "c", x=-0.07, y=1.05)
    # Provenance (OEDI, seven groups) is stated once in the caption for both b
    # and c, so no in-panel source tag is needed here.
    clean_axis(ax)


def _build_figure(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame,
                  c_step: pd.DataFrame,
                  critical: tuple[float, float]):
    # Panel a (structural null) spans the full top row; the two data panels b and
    # c share the bottom row.
    fig = make_figure(112.0)
    grid = fig.add_gridspec(
        2, 2, left=0.075, right=0.985, top=0.905, bottom=0.135,
        width_ratios=[1.0, 1.0], height_ratios=[0.52, 1.0],
        wspace=0.11, hspace=0.20,
    )
    axa = fig.add_subplot(grid[0, :])
    _draw_null_panel(axa, a)
    axb = fig.add_subplot(grid[1, 0])
    _draw_rank_panel(axb, b)
    axc = fig.add_subplot(grid[1, 1])
    _draw_scale_panel(axc, c, c_step, critical)

    handles = [
        Line2D([], [], color=C["blue"], marker="o", lw=1.0, ms=4.0,
               label="Resolved direction / value"),
        Line2D([], [], color=C["grey"], ls=(0, (3, 2)), lw=0.9,
               label="Reference / threshold"),
    ]
    # Legend sits low so it clears panel b's x-axis title above it, centred on the
    # gridspec symmetry axis (0.075+0.985)/2 = 0.53 rather than the raw canvas.
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.013),
               ncol=2, handlelength=1.7, columnspacing=2.0, handletextpad=0.55,
               frameon=False)
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build Figure 2")
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    a, b, c, c_step, gate, critical, source_paths, assertions = _load_and_validate(
        input_root
    )

    if args.check_only:
        print(json.dumps({"figure": STEM, "status": "inputs valid", **assertions}, indent=2))
        return

    protected_before = _snapshot(_protected_paths())
    source_data_path = output_dir / "source_data" / SOURCE_DATA_NAME
    a_out = a.assign(
        analysis_unit="model-form check",
        transformation="none; scalar max absolute voltage difference displayed",
    )
    a_out.loc[
        a_out["check"].eq("full_asinh_at_this_prior"), "status"
    ] = "fitted-state/window numerical near-null; not a structural identity"
    b_out = b.drop(columns=["group"]).assign(
        analysis_unit="OEDI configuration group",
        transformation=(
            "source group retained; public labels normalized; "
            "s3_mV = 5 mV * sv3_over_sigma"
        ),
    )
    c_out = c.assign(
        analysis_unit="seven-group aggregate at each assumed voltage scale",
        transformation=(
            "supplied coarse scale grid; cross-validated by counting panel-b groups "
            "with s3_mV > sigma_mV; displayed as markers only"
        ),
    )
    c_step_out = c_step.assign(
        analysis_unit="seven-group aggregate over the displayed voltage-scale domain",
        transformation=(
            "derived from panel b: s3_mV = 5 mV * sv3_over_sigma; strict resolution "
            "iff s3_mV > sigma_mV; plotted as an exact post staircase"
        ),
    )
    scope = gate["tier2_practical_rank"]["sigma_sweep_scope"]
    meta = pd.DataFrame([{
        "scope_n_curves": int(scope["n_curves"]),
        "scope_n_configuration_groups": int(scope["n_configuration_groups"]),
        "critical_scale_min_mV": critical[0],
        "critical_scale_max_mV": critical[1],
        "reference_scale_description": (
            "literature-reported 5 mV best-case intralaboratory reproducibility "
            "reference; not a measured noise floor for these records"
        ),
        "conditional_scope_note": (
            "curve-specific fitted references under one declared fitting/window/metric "
            "protocol (per-curve fit -> Jacobian -> SVD, replicate-median to groups), the "
            "observed OEDI current window and the "
            "declared pushed-forward perturbation metric; slope/window/alternative-metric "
            "sensitivity is not shown in this Main Figure"
        ),
        "analysis_unit": "OEDI practical-rank scope metadata",
        "transformation": (
            "practical-rank numeric scope fields plus the protocol stated in "
            "Supplementary Method SM5"
        ),
    }])
    write_source_data(
        [("a", source_paths[0], a_out), ("b", source_paths[1], b_out),
         ("c", source_paths[2], c_out),
         ("c_step", source_paths[1], c_step_out),
         ("c_metadata", source_paths[3], meta)],
        source_data_path,
    )

    fig = _build_figure(a, b, c, c_step, critical)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=source_paths,
        source_data_path=source_data_path,
        script_path=SCRIPT_PATH,
        assertions=assertions,
    )
    protected_after = _snapshot(_protected_paths())
    if protected_before != protected_after:
        raise AssertionError("Existing main.tex or prewrite-gate Figure 2 changed during rendering")

    print(json.dumps({"figure": STEM, "status": "written", "outputs": {
        key: value.relative_to(ROOT).as_posix() for key, value in outputs.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
