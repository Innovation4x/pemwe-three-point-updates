"""Build Figure 1: measurement span bounds the admissible target update.

The concept PNG is deliberately not read.  Every quantitative mark comes from
the three verified panel CSV files; source-to-model arrows and the admissibility
matrix are native Matplotlib vector primitives.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import (
    FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Polygon, Rectangle)
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

# Diagonal-hatch strokes (used only for the panel-a mismatch texture) are kept
# hairline so the textured region reads as a difference, not a heavy fill.
plt.rcParams["hatch.linewidth"] = 0.5

from figure_common import (
    C,
    ROOT,
    clean_axis,
    common_parser,
    make_figure,
    observed_min_font,
    panel_label,
    panel_title,
    read_csv,
    save_bundle,
    sha256_file,
    write_source_data,
)


STEM = "Figure1_transfer_span"
SOURCE_DATA_NAME = "Figure1_source_data.csv"
SCRIPT_PATH = Path(__file__).resolve()
J_REF_ACM2 = 1.0

# Publication-facing claim ceiling.  The verified input CSV predates the final
# wording audit, so the renderer normalizes only these two categorical rows;
# it does not alter any quantitative coordinate or infer a new estimator.
K2_PUBLICATION_TEXT = (
    "free three-coefficient fit inadmissible; "
    "an admissible K=2 update requires an explicit constraint, regularization, "
    "or a lower-dimensional residual formulation"
)
K2_INFORMATION_STATE_TEXT = "K=2\n(any pair)"
OUTSIDE_SPAN_PUBLICATION_TEXT = (
    "target data alone do not validate extrapolation beyond the observed span"
)


def _tint(color: str, frac: float) -> tuple[float, float, float]:
    """Mix a palette colour toward white (frac in [0, 1])."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)


def _boolean(series: pd.Series, *, label: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    allowed = {"true", "false"}
    if not set(normalized).issubset(allowed):
        raise ValueError(f"{label}: expected only True/False values")
    return normalized.eq("true").to_numpy(dtype=bool)


def _snapshot(paths: list[Path]) -> dict[str, str]:
    return {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p)
            for p in paths if p.is_file()}


def _protected_paths() -> list[Path]:
    candidates = [ROOT / "results" / "paper_ne" / "main.tex"]
    live = ROOT / "analysis"
    candidates.extend(live / f"fig1_transfer_problem.{ext}" for ext in ("pdf", "svg", "png"))
    return [path for path in candidates if path.is_file()]


def _load_and_validate(input_root: Path):
    a, pa = read_csv(
        input_root,
        "fig1a_mismatch.csv",
        ["curve_id", "source", "J_Acm2", "V_measured", "V_frozen_model"],
    )
    b, pb = read_csv(
        input_root,
        "fig1b_placement.csv",
        ["curve_id", "source", "J", "V", "is_low_anchor", "is_span_anchor"],
    )
    c, pc = read_csv(
        input_root,
        "fig1c_concept.csv",
        ["information_state", "admissible_update", "color"],
    )

    for frame, cols, label in (
        (a, ["J_Acm2", "V_measured", "V_frozen_model"], pa.name),
        (b, ["J", "V"], pb.name),
    ):
        values = frame[cols].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: non-finite plotted coordinates")

    if len(a) < 3 or len(b) < 3:
        raise ValueError("Figure 1 requires at least three measured current levels")
    if a["curve_id"].nunique() != 1 or b["curve_id"].nunique() != 1:
        raise ValueError("Figure 1 inputs must each describe exactly one curve")
    if a["source"].nunique() != 1 or b["source"].nunique() != 1:
        raise ValueError("Figure 1 inputs must each describe exactly one source")

    a = a.sort_values("J_Acm2", kind="stable").reset_index(drop=True)
    b = b.sort_values("J", kind="stable").reset_index(drop=True)
    if np.any(np.diff(a["J_Acm2"].to_numpy(float)) <= 0) or np.any(
            np.diff(b["J"].to_numpy(float)) <= 0):
        raise ValueError("Figure 1 current coordinates must be strictly increasing")

    joined = a.merge(
        b,
        left_on=["curve_id", "source", "J_Acm2"],
        right_on=["curve_id", "source", "J"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise AssertionError("fig1a and fig1b do not contain identical measured currents")
    if not np.array_equal(joined["V_measured"].to_numpy(float), joined["V"].to_numpy(float)):
        raise AssertionError("fig1a and fig1b measured voltages are not exact matches")

    low = _boolean(b["is_low_anchor"], label="is_low_anchor")
    span = _boolean(b["is_span_anchor"], label="is_span_anchor")
    if int(low.sum()) != 3 or int(span.sum()) != 3:
        raise AssertionError("Both placement strategies must contain exactly K=3 anchors")
    if np.linalg.matrix_rank(
        np.column_stack([np.ones(span.sum()),
                         np.log10(b.loc[span, "J"].to_numpy(float) / J_REF_ACM2),
                         b.loc[span, "J"].to_numpy(float)])
    ) != 3:
        raise AssertionError(
            "The spanning K=3 design does not satisfy "
            "rank([1, log10(J/J_ref), J])=3 for J_ref=1 A cm^-2"
        )

    expected_states = {"K=0", "K=2", "K=3", "beyond"}
    normalized_states = "\n".join(c["information_state"].astype(str)).lower()
    if not all(token.lower() in normalized_states for token in expected_states):
        raise AssertionError("fig1c is missing one or more required information states")
    k3_text = " ".join(c.loc[c["information_state"].astype(str).str.contains("K=3", regex=False),
                              "admissible_update"].astype(str))
    required_notation = (
        "rank([1, log10(J/J_ref), J])=3", "J_ref=1 A cm^-2",
        "A, B_eff, R_eff", "physical decomposition",
    )
    if not all(token in k3_text for token in required_notation):
        raise AssertionError(
            "fig1c does not preserve the reduced-coefficient rank statement"
        )

    assertions = {
        "curve_rows_panel_a": int(len(a)),
        "curve_rows_panel_b": int(len(b)),
        "single_curve_exact_coordinate_join": True,
        "low_current_anchor_count": int(low.sum()),
        "spanning_anchor_count": int(span.sum()),
        "spanning_design_rank": 3,
        "adapted_prediction_plotted": False,
        "k2_free_three_coefficient_fit_inadmissible": True,
        "k2_requires_constraint_regularization_or_lower_dimensional_residual": True,
        "k2_rule_applies_to_any_anchor_pair": True,
        "outside_span_claim_limited_to_target_data_alone": True,
        "concept_png_used_as_data": False,
        "schematics_are_native_vector_primitives": True,
    }
    return a, b, c, low, span, (pa, pb, pc), assertions


def _curve_glyph(ax, x0: float, y0: float, width: float, height: float, color: str,
                 lw: float = 1.1) -> None:
    """Draw an axis-free schematic response glyph (not a quantitative curve)."""
    verts = [
        (x0, y0),
        (x0 + 0.12 * width, y0 + 0.55 * height),
        (x0 + 0.48 * width, y0 + 0.82 * height),
        (x0 + width, y0 + height),
    ]
    patch = PathPatch(
        MplPath(verts, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]),
        transform=ax.transAxes, fill=False, color=color, lw=lw, clip_on=False,
    )
    ax.add_patch(patch)


def _rounded_box(ax, x0, y0, w, h, *, fc, ec, lw=0.9):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, transform=ax.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.045", fc=fc, ec=ec, lw=lw,
        mutation_aspect=0.5, clip_on=False))


# --- Illustrative schematic curves (NOT the measured data) -------------------
# One generic concave polarization shape is reused by the panel-a thumbnails and
# the panel-c mini-illustrations. It carries no fitted values and its axes never
# show numbers, so it reads as a concept sketch, not a performance estimate.
_SCHEM_XLIM = (0.02, 2.05)
_SCHEM_YLIM = (1.50, 2.44)


def _schem_curve(j):
    return 1.60 + 0.42 * np.log10(j / 0.1) + 0.10 * j


def _mini_setup(ax):
    ax.set_xlim(*_SCHEM_XLIM)
    ax.set_ylim(*_SCHEM_YLIM)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(C["grey"])
        ax.spines[side].set_linewidth(0.5)
    ax.patch.set_alpha(0.0)


def _mini_sources(ax):
    _mini_setup(ax)
    jj = np.linspace(0.06, 2.0, 200)
    # A family of source curves in graduated greys -- none singled out.
    for shift, col in ((0.05, _tint(C["ink"], 0.25)), (-0.10, C["grey"]),
                       (-0.25, _tint(C["grey"], 0.5))):
        ax.plot(jj, _schem_curve(jj) + shift, color=col, lw=1.0)


def _mini_model(ax):
    _mini_setup(ax)
    jj = np.linspace(0.06, 2.0, 200)
    ax.plot(jj, _schem_curve(jj) - 0.12, ls=(0, (3, 2)), color=C["grey"], lw=1.3)


def _mini_update(ax, kind):
    """The Update column, drawn as an identifiability sketch per information state."""
    _mini_setup(ax)
    jj = np.linspace(0.06, 2.0, 220)
    anchor = dict(marker="o", ms=4.0, mfc=C["orange"], mec=C["ink"], mew=0.5,
                  ls="none", zorder=6)
    if kind == "none":                                   # K=0: nothing to fit
        ax.plot(jj, _schem_curve(jj) - 0.24, ls=(0, (3, 2)), color=C["grey"], lw=1.0)
    elif kind == "k2":                                   # K=2: two points -> many curves
        # A one-parameter family of reduced-form curves V=A+B log10 J+R J that all
        # pass through the two anchors but differ in R: the free third coefficient
        # is unconstrained. All are monotone-increasing (physically plausible).
        ja = np.array([0.16, 0.34])
        va = _schem_curve(ja)
        lg = np.log10(ja)
        jf = np.linspace(0.06, 1.65, 180)
        for r in (0.03, 0.13, 0.24):
            b = ((va[1] - va[0]) - r * (ja[1] - ja[0])) / (lg[1] - lg[0])
            a0 = va[0] - b * lg[0] - r * ja[0]
            ax.plot(jf, a0 + b * np.log10(jf) + r * jf, ls=(0, (2, 2)),
                    color=C["grey"], lw=0.8, zorder=2)
        ax.plot(ja, va, **anchor)
    elif kind == "k3":                                   # K=3 spanning: one reduced fit
        # Focal-accent blue, distinct from the black measured-target series.
        ja = np.array([0.16, 0.62, 1.82])
        inside = (jj >= ja[0]) & (jj <= ja[-1])
        ax.plot(jj[inside], _schem_curve(jj[inside]), color=C["blue"], lw=1.4, zorder=3)
        ax.plot(ja, _schem_curve(ja), **anchor)
    elif kind == "outside":                              # supported within span only
        ja = np.array([0.16, 0.32, 0.52])
        ax.axvspan(ja[-1], _SCHEM_XLIM[1], color=C["pale_grey"], zorder=0)
        inside = (jj >= ja[0]) & (jj <= ja[-1])
        beyond = jj >= ja[-1]
        ax.plot(jj[inside], _schem_curve(jj[inside]), color=C["ink"], lw=1.3, zorder=3)
        ax.plot(jj[beyond], _schem_curve(jj[beyond]), ls=(0, (2, 2)),
                color=C["grey"], lw=0.9, zorder=3)
        ax.plot(ja, _schem_curve(ja), **anchor)
        ax.text(0.80, 0.46, "?", transform=ax.transAxes, ha="center", va="center",
                fontsize=8, fontweight="bold", color=C["vermillion"])


def _draw_workflow(ax) -> None:
    """Premium flow: a source-curve thumbnail, frozen into an unadapted-model
    thumbnail, then applied to the target plot below. Both thumbnails are
    illustrative schematics (not measured data); the model thumbnail carries the
    same grey dashed frozen curve that appears in the plot."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    src = ax.inset_axes([0.02, 0.18, 0.35, 0.58])
    _mini_sources(src)
    ax.text(0.195, 0.95, "Source curves", ha="center", va="center", fontsize=5.8,
            color=C["ink"])
    ax.add_patch(FancyArrowPatch((0.40, 0.47), (0.55, 0.47), transform=ax.transAxes,
                                 arrowstyle="-|>", mutation_scale=13, lw=1.0,
                                 color=C["grey"], shrinkA=0, shrinkB=0))
    ax.text(0.475, 0.66, "source fit", ha="center", va="center", fontsize=5.3,
            color=C["grey"])
    mdl = ax.inset_axes([0.58, 0.18, 0.35, 0.58])
    _mini_model(mdl)
    # Both thumbnail captions share weight; the bold panel title carries emphasis.
    ax.text(0.755, 0.95, "Unadapted model", ha="center", va="center", fontsize=5.8,
            color=C["ink"])
    # The 'apply' connector is drawn at figure level in _build_figure so it can
    # dock cleanly onto the target plot below.


def _plot_target(ax, data: pd.DataFrame) -> None:
    j = data["J_Acm2"].to_numpy(float)
    measured = data["V_measured"].to_numpy(float)
    frozen = data["V_frozen_model"].to_numpy(float)
    # The mismatch region is TEXTURED (hatch) so it never shares a plain solid
    # tint with panel b's supported-span band: hatch here vs solid there is the
    # non-colour discriminator. No adapted prediction is implied.
    ax.fill_between(j, frozen, measured, facecolor=C["sky"], alpha=0.22,
                    hatch="////", edgecolor=C["sky"], linewidth=0.0, zorder=0)
    # Measured target is the primary series and reads heaviest; frozen model is
    # secondary (dashed, no markers).
    ax.plot(j, frozen, ls=(0, (4, 2.5)), color=C["grey"], lw=1.0, zorder=2)
    ax.plot(j, measured, color=C["ink"], lw=1.1, marker="o", ms=2.8,
            mfc=C["ink"], mec=C["white"], mew=0.25, zorder=3)
    pad_x = 0.04 * np.ptp(j)
    pad_y = 0.08 * (max(measured.max(), frozen.max()) - min(measured.min(), frozen.min()))
    ax.set_xlim(j.min() - pad_x, j.max() + pad_x)
    ax.set_ylim(min(measured.min(), frozen.min()) - pad_y,
                max(measured.max(), frozen.max()) + pad_y)
    ax.set_xlabel(r"Current density, $J$ (A cm$^{-2}$)")
    ax.set_ylabel(r"Cell voltage, $V$ (V)")
    ax.text(0.035, 0.955, "UCT Prague target\n11 measured points",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color=C["grey"])
    # Name the textured region in place so it needs no legend token; a flat
    # translucent plaque keeps the label crisp over the hatch without per-glyph
    # halo blobbing.
    ax.text(0.60, 0.40, "Source–target\nmismatch\n(no adapted fit)",
            transform=ax.transAxes, ha="center", va="center", fontsize=5.3,
            color=C["grey"], linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.35", fc=C["white"], ec="none", alpha=0.72))
    clean_axis(ax)


def _plot_placement(ax, data: pd.DataFrame, mask: np.ndarray, *, title: str,
                    descriptor: str, show_ylabel: bool) -> None:
    j = data["J"].to_numpy(float)
    v = data["V"].to_numpy(float)
    j_anchor = j[mask]
    lo, hi = float(j_anchor.min()), float(j_anchor.max())
    pad_x = 0.04 * np.ptp(j)
    ptp_v = float(np.ptp(v))
    ax.axvspan(j.min() - pad_x, lo, color=C["pale_grey"], lw=0, zorder=0)
    ax.axvspan(lo, hi, color=C["sky"], alpha=0.20, lw=0, zorder=0)
    ax.axvspan(hi, j.max() + pad_x, color=C["pale_grey"], lw=0, zorder=0)
    ax.plot(j, v, color=C["ink"], lw=1.1, marker="o", ms=2.8,
            mfc=C["ink"], mec=C["white"], mew=0.25, zorder=2)
    ax.plot(j_anchor, v[mask], linestyle="none", marker="o", ms=5.2,
            mfc=C["orange"], mec=C["ink"], mew=0.65, zorder=4)
    ax.set_xlim(j.min() - pad_x, j.max() + pad_x)
    ax.set_ylim(v.min() - 0.16 * ptp_v, v.max() + 0.10 * ptp_v)
    # Supported-span bracket just above the x-axis: its WIDTH is the whole message,
    # so the clustered/spanning contrast becomes the dominant read. Geometry of the
    # current axis only -- no voltage, no error, no performance is implied.
    y_bar = v.min() - 0.11 * ptp_v
    ax.annotate("", xy=(hi, y_bar), xytext=(lo, y_bar),
                arrowprops=dict(arrowstyle="|-|,widthA=0.35,widthB=0.35",
                                color=C["blue"], lw=0.9, shrinkA=0, shrinkB=0))
    # Descriptor + numeric span in the empty upper-left (low J, high V) corner.
    ax.text(0.045, 0.955, f"{descriptor}\n{lo:.2f}–{hi:.2f} A cm$^{{-2}}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.2,
            color=C["grey"], linespacing=1.35,
            path_effects=[pe.withStroke(linewidth=1.8, foreground=C["white"])])
    ax.set_title(title, fontsize=6.2, fontweight="normal", pad=3)
    ax.set_xlabel(r"$J$ (A cm$^{-2}$)")
    if show_ylabel:
        ax.set_ylabel(r"$V$ (V)")
    else:
        # Shares the left panel's y-scale; drop its ticks so none float without a spine.
        ax.tick_params(left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
    clean_axis(ax)


def _draw_state_map(ax) -> None:
    """Graphicized decision panel: each information state is a card whose Update
    column is a small identifiability sketch rather than prose. K=3 spanning is
    the focal card. Claim phrases live in the consequence text; the mini-graphs
    are schematics of identifiability, not fitted-accuracy displays."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # The panel letter and 2/3-width title box for panel c are drawn at figure
    # level in _build_figure; this panel carries only its column labels and cards.

    x_state = 0.135
    mini_x, mini_w = 0.30, 0.245
    x_cons = 0.585
    # Column labels sit just above the cards, level with panel b's subplot titles.
    for xh, lab, ha in ((x_state, "State", "center"),
                        (mini_x + mini_w / 2, "Update", "center"),
                        (x_cons, "Consequence", "left")):
        ax.text(xh, 0.848, lab, ha=ha, va="center", fontsize=5.3,
                color=C["grey"], fontweight="bold")

    cards = [
        ("K=0", C["grey"], "none", "No target update.", False),
        ("K=2\n(any pair)", C["orange"], "k2",
         "Free 3-coeff. fit\ninadmissible\nConstrained or\nregularized update only", False),
        ("K=3\nspanning", C["blue"], "k3",
         r"Reduced $A,B_{\rm eff},R_{\rm eff}$" "\n(rank $X=3$); not their"
         "\nphysical decomposition.", True),
        ("Outside\nspan", C["vermillion"], "outside",
         "Not validated by\ntarget data alone.\nBeyond observed span.", False),
    ]
    # Card block spans the same figure band as the panel-b plots (baseline aligned).
    top, card_h, gap = 0.830, 0.174, 0.018
    for i, (state, color, kind, cons, emph) in enumerate(cards):
        c_top = top - i * (card_h + gap)
        c_bot = c_top - card_h
        c_mid = (c_top + c_bot) / 2
        fill = _tint(C["blue"], 0.82) if emph else "#F5F6F8"
        ax.add_patch(Rectangle((0.0, c_bot), 1.0, card_h, transform=ax.transAxes,
                               fc=fill, ec=(C["blue"] if emph else "none"),
                               lw=(0.8 if emph else 0.0), zorder=0))
        ax.add_patch(Rectangle((0.0, c_bot), 0.016, card_h, transform=ax.transAxes,
                               fc=color, ec="none", zorder=1))
        ax.text(x_state, c_mid, state, ha="center", va="center", fontsize=5.4,
                fontweight="bold", color=C["ink"])
        mini = ax.inset_axes([mini_x, c_bot + 0.020, mini_w, card_h - 0.040])
        _mini_update(mini, kind)
        ax.text(x_cons, c_mid, cons, ha="left", va="center", fontsize=5.1,
                color=C["ink"], linespacing=1.35)

    bottom = top - 4 * card_h - 3 * gap
    ax.text(0.0, bottom - 0.035,
            r"$X=[1,\log_{10}(J/J_{\rm ref}),J]$, $J_{\rm ref}=1$ A cm$^{-2}$."
            "\nSketches illustrate identifiability, not fitted accuracy.",
            ha="left", va="top", fontsize=5.1, color=C["grey"], linespacing=1.4)


def _panel_letter(fig, x, y, letter):
    """Bold Nature-style panel letter (panels carry no plain title text)."""
    fig.text(x, y, letter, ha="left", va="center", fontsize=8.0,
             fontweight="bold", color=C["ink"])


def _title_box(fig, cx, y, width, text, *, height=0.038, fontsize=5.9):
    """A soft rounded title box of fixed width, centred at (cx, y)."""
    fig.add_artist(FancyBboxPatch(
        (cx - width / 2, y - height / 2), width, height,
        transform=fig.transFigure, mutation_aspect=1.99,
        boxstyle="round,pad=0,rounding_size=0.011",
        fc="#EEF1F4", ec=C["light_grey"], lw=0.7, clip_on=False))
    fig.text(cx, y, text, ha="center", va="center", fontsize=fontsize,
             fontweight="bold", color=C["ink"])


def _build_figure(a: pd.DataFrame, b: pd.DataFrame, low: np.ndarray,
                  span: np.ndarray):
    fig = make_figure(92.0)
    outer = fig.add_gridspec(
        1, 3, left=0.052, right=0.988, top=0.925, bottom=0.175,
        width_ratios=[1.02, 1.27, 1.14], wspace=0.31,
    )

    ax0 = outer[0].get_position(fig)
    ax_x0, ax_w = ax0.x0, ax0.width
    b_pos = outer[1].get_position(fig)
    c_pos = outer[2].get_position(fig)
    b_x0, b_w = b_pos.x0, b_pos.width
    c_x0, c_w = c_pos.x0, c_pos.width
    # Bold panel letters on one baseline. b and c titles sit in 2/3-width boxes;
    # panel a's title lives inside its enlarged funnel (no plain titles anywhere).
    _panel_letter(fig, ax_x0 - 0.004, 0.955, "a")
    _panel_letter(fig, b_x0 - 0.004, 0.955, "b")
    _panel_letter(fig, c_x0 - 0.004, 0.955, "c")
    _title_box(fig, b_x0 + b_w / 2, 0.900, (2.0 / 3.0) * b_w, "Same $K$, different placement")
    _title_box(fig, c_x0 + c_w / 2, 0.900, (2.0 / 3.0) * c_w, "Admissible update")

    # Column a: schematic thumbnails raised to the top; an enlarged inverted-
    # triangle title banner (2x wider, ~1.5x taller than the old connector)
    # carries panel a's title and points down into the plot below.
    SCHEM_Y0, SCHEM_H = 0.735, 0.185          # schematic top restored to full height
    PLOT_Y0, PLOT_H = 0.235, 0.420            # shorter target plot
    workflow = fig.add_axes([ax_x0, SCHEM_Y0, ax_w, SCHEM_H])
    _draw_workflow(workflow)
    target = fig.add_axes([ax_x0, PLOT_Y0, ax_w, PLOT_H])
    _plot_target(target, a)
    # Wider, taller inverted-triangle banner so the panel title sits comfortably.
    top_y, apex_y = 0.725, 0.663
    funnel = Polygon(
        [(ax_x0 + 0.05 * ax_w, top_y), (ax_x0 + 0.95 * ax_w, top_y),
         (ax_x0 + 0.50 * ax_w, apex_y)],
        closed=True, transform=fig.transFigure, fc="#EEF1F4",
        ec=C["light_grey"], lw=0.7, joinstyle="round")
    fig.add_artist(funnel)
    fig.text(ax_x0 + 0.50 * ax_w, top_y - 0.020, "Unadapted transfer",
             ha="center", va="center", fontsize=5.9, fontweight="bold", color=C["ink"])

    b_container = fig.add_subplot(outer[1])
    b_container.set_axis_off()
    low_ax = b_container.inset_axes([0.00, 0.08, 0.465, 0.75])
    span_ax = b_container.inset_axes([0.535, 0.08, 0.465, 0.75])
    _plot_placement(low_ax, b, low, title="Low-current clustered ($K=3$)",
                    descriptor="narrow span", show_ylabel=True)
    _plot_placement(span_ax, b, span, title="Spanning ($K=3$)",
                    descriptor="wide span", show_ylabel=False)

    state_ax = fig.add_subplot(outer[2])
    _draw_state_map(state_ax)

    handles = [
        Line2D([], [], color=C["ink"], marker="o", ms=2.8, lw=1.1,
               mfc=C["ink"], mec=C["white"], mew=0.25, label="Measured target"),
        Line2D([], [], color=C["grey"], ls=(0, (4, 2.5)), lw=1.0,
               label="Unadapted model"),
        Patch(facecolor=C["sky"], alpha=0.30, hatch="////", edgecolor=C["sky"], lw=0.5,
              label="Source–target mismatch (a)"),
        Line2D([], [], color=C["orange"], marker="o", ms=5.2, lw=0,
               mec=C["ink"], mew=0.6, label="Anchor"),
        Patch(facecolor=C["sky"], alpha=0.30, edgecolor=C["blue"], lw=0.5,
              label="Supported span (b)"),
        Patch(facecolor=C["pale_grey"], edgecolor=C["grey"], lw=0.5, label="Outside span (b)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075),
               ncol=6, handlelength=1.6, columnspacing=1.2, handletextpad=0.5,
               frameon=False)
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build Figure 1")
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    a, b, c, low, span, source_paths, assertions = _load_and_validate(input_root)

    if args.check_only:
        print(json.dumps({"figure": STEM, "status": "inputs valid", **assertions}, indent=2))
        return

    protected_before = _snapshot(_protected_paths())
    source_data_path = output_dir / "source_data" / SOURCE_DATA_NAME
    a_out = a.assign(
        analysis_unit="one representative target polarization curve",
        transformation="none; mismatch fill is bounded by the two supplied voltage columns",
    )
    b_out = b.assign(
        analysis_unit="same representative target polarization curve",
        transformation="none; support bands use min/max J among each supplied anchor flag",
    )
    c_out = c.copy()
    k2_mask = c_out["information_state"].astype(str).str.contains("K=2", regex=False)
    outside_mask = c_out["information_state"].astype(str).str.contains(
        "beyond", case=False, regex=False
    )
    if int(k2_mask.sum()) != 1 or int(outside_mask.sum()) != 1:
        raise AssertionError("Figure 1 publication wording requires one K=2 and one beyond-span row")
    c_out.loc[k2_mask, "admissible_update"] = K2_PUBLICATION_TEXT
    c_out.loc[k2_mask, "information_state"] = K2_INFORMATION_STATE_TEXT
    c_out.loc[outside_mask, "admissible_update"] = OUTSIDE_SPAN_PUBLICATION_TEXT
    c_out = c_out.assign(
        analysis_unit="information state (schematic, not a performance estimate)",
        transformation=(
            "categorical claim-ceiling normalization only; no quantitative value or "
            "estimator result inferred"
        ),
    )
    write_source_data(
        [("a", source_paths[0], a_out), ("b", source_paths[1], b_out),
         ("c", source_paths[2], c_out)],
        source_data_path,
    )

    fig = _build_figure(a, b, low, span)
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
        raise AssertionError("Existing main.tex or prewrite-gate Figure 1 changed during rendering")

    print(json.dumps({"figure": STEM, "status": "written", "outputs": {
        key: value.relative_to(ROOT).as_posix() for key, value in outputs.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
