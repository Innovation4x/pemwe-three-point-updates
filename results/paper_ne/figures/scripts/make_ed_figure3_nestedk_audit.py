"""Build Extended Data Figure 3: fixed-manifest nested-K audit.

The minimum-norm K=2 result is shown only as an isolated, post-hoc constrained
diagnostic.  It is never connected to, or represented as, the inadmissible free
three-coefficient K=2 fit.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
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
    require_finite,
    save_bundle,
    write_source_data,
)


STEM = "ED_Figure3_nestedK_audit"
PRIMARY_ARMS = (
    "ridge_residual",
    "tofit_free",
    "tafel_fixedb_alpha05",
    "intercept_only_residual",
)
ALL_ARMS = (*PRIMARY_ARMS, "tafel_minnorm")
ARM_STYLE = {
    # Canonical public arm name matches the caption/Figure 4 wording
    # ("free target-only").  Colour+shape double-encode every arm.
    "ridge_residual": ("Ridge residual", C["blue"], "o"),
    "tofit_free": ("Free target-only", C["sky"], "D"),
    "tafel_fixedb_alpha05": ("Reduced fixed slope", C["vermillion"], "^"),
    "intercept_only_residual": ("Intercept only", C["teal"], "s"),
    "tafel_minnorm": ("Minimum norm", C["purple"], "P"),
}

# Shared held-out RMSE axis for panels a--d.  The upper cap removes the empty
# top decade; the single configuration-group median above it (free target-only,
# K=3) is preserved as an explicit off-scale flag rather than silently dropped.
AD_YLIM_BOTTOM = 0.3
AD_YLIM_TOP = 500.0
AD_YTICKS = (0.3, 1, 3, 10, 30, 100, 300)
AD_YTICKLABELS = ("0.3", "1", "3", "10", "30", "100", "300")

# Evidence-tier shading for the panel-f composition (graded neutral greys; kept
# distinct from the arm colour palette so tiers are never read as arms).
TIER_ORDER = ("T1", "T3", "T4", "T4b", "T5-alkaline")
TIER_SHADE = {
    "T1": "#C9CDD2",
    "T3": "#9AA0A6",
    "T4": "#6B7178",
    "T4b": "#4A4F54",
    "T5-alkaline": "#2E3236",
}


def _read(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    return frame


def _load_inputs(summary_path: Path, raw_path: Path, registry_path: Path,
                 estimator_path: Path):
    summary_all = _read(summary_path, {
        "sequence", "K", "audit", "arm", "n_groups_finite",
        "group_median_mV", "descriptive_group_resampling_interval_lo_mV",
        "descriptive_group_resampling_interval_hi_mV", "largest_group_error_mV",
    })
    # ED Table 4 is an audit ledger with two explicitly separated blocks:
    # the 140 single-arm cell summaries consumed here and paired K-step rows.
    # Select the cell block by its complete identity rather than treating the
    # additional step rows as malformed summary cells.
    summary_all = summary_all.dropna(
        subset=["sequence", "K", "audit", "arm", "n_groups_finite"]
    ).copy()
    if len(summary_all) != 140 or summary_all.duplicated(
        ["sequence", "K", "audit", "arm"]
    ).any():
        raise AssertionError(
            "nested-K cell-summary master must contain 140 unique cells"
        )
    summary = summary_all.loc[
        summary_all["sequence"].eq("spanning")
        & summary_all["audit"].eq("interpolation")
        & summary_all["arm"].isin(ALL_ARMS)
    ].copy()
    raw_all = _read(raw_path, {
        "sequence", "K", "audit", "arm", "curve_uid", "curve_group",
        "source", "rmse_mV",
    })
    raw = raw_all.loc[
        raw_all["sequence"].eq("spanning")
        & raw_all["audit"].eq("interpolation")
        & raw_all["arm"].isin(ALL_ARMS)
    ].copy()
    registry = _read(registry_path, {
        "curve_uid", "curve_group", "source_id", "chemistry",
        "shared_provenance_block_id", "evidence_tier",
    })
    estimators = _read(estimator_path, {
        "arm_id", "definition", "fitted_coordinates", "constraint", "min_K",
        "region_eligibility", "status",
    })
    return summary, raw, registry, estimators, (
        summary_path, raw_path, registry_path, estimator_path,
    )


def _validate(summary: pd.DataFrame, raw: pd.DataFrame,
              registry: pd.DataFrame, estimators: pd.DataFrame):
    require_finite(summary, (
        "K", "n_groups_finite", "group_median_mV",
        "descriptive_group_resampling_interval_lo_mV",
        "descriptive_group_resampling_interval_hi_mV"), label="nested-K summary")
    require_finite(raw, ("K", "rmse_mV"), label="nested-K curve ledger")
    summary["K"] = pd.to_numeric(summary["K"], errors="raise").astype(int)
    raw["K"] = pd.to_numeric(raw["K"], errors="raise").astype(int)
    raw["rmse_mV"] = pd.to_numeric(raw["rmse_mV"], errors="raise")
    if (raw["rmse_mV"] <= 0).any():
        raise AssertionError("Nested-K RMSE must be positive")

    expected_ks = {
        "ridge_residual": set(range(2, 9)),
        "tofit_free": set(range(3, 9)),
        "tafel_fixedb_alpha05": set(range(2, 9)),
        "intercept_only_residual": set(range(2, 9)),
        "tafel_minnorm": {2},
    }
    for arm, expected in expected_ks.items():
        got = set(summary.loc[summary["arm"].eq(arm), "K"])
        if got != expected:
            raise AssertionError(f"{arm} K coverage changed: {sorted(got)}")
    if summary.duplicated(["arm", "K"]).any():
        raise AssertionError("Duplicate nested-K summary cells")

    group = (raw.groupby(["arm", "K", "curve_group", "source"], as_index=False,
                         sort=True)["rmse_mV"].median()
             .rename(columns={"rmse_mV": "configuration_group_median_rmse_mV"}))
    for _, row in summary.iterrows():
        cell = group.loc[group["arm"].eq(row["arm"]) & group["K"].eq(row["K"])]
        if len(cell) != int(row["n_groups_finite"]):
            raise AssertionError(f"Finite group count mismatch for {(row['arm'], row['K'])}")
        if not np.isclose(cell["configuration_group_median_rmse_mV"].median(),
                          float(row["group_median_mV"]), atol=5e-4, rtol=0):
            raise AssertionError(f"Group median mismatch for {(row['arm'], row['K'])}")

    minnorm = summary.loc[summary["arm"].eq("tafel_minnorm")]
    if len(minnorm) != 1 or int(minnorm.iloc[0]["K"]) != 2:
        raise AssertionError("Minimum-norm evidence must be one isolated K=2 cell")
    est = estimators.loc[estimators["arm_id"].eq("tafel_minnorm")]
    if len(est) != 1 or "post-hoc diagnostic" not in str(est.iloc[0]["status"]):
        raise AssertionError("Minimum-norm arm is not registered as post-hoc diagnostic")
    if "underdetermined" not in str(est.iloc[0]["constraint"]):
        raise AssertionError("Minimum-norm underdetermined constraint is not registered")
    minnorm_groups = group.loc[
        group["arm"].eq("tafel_minnorm") & group["K"].eq(2)]
    if len(minnorm_groups) != 64:
        raise AssertionError("Minimum-norm K=2 raw group count changed")
    if not np.isclose(
            minnorm_groups["configuration_group_median_rmse_mV"].median(),
            211.708, atol=5e-4, rtol=0):
        raise AssertionError("Minimum-norm K=2 raw group median changed")

    cohort_groups = set(group.loc[
        group["arm"].eq("ridge_residual") & group["K"].eq(2), "curve_group"])
    meta = registry.loc[registry["curve_group"].isin(cohort_groups),
                        ["curve_group", "source_id", "chemistry",
                         "shared_provenance_block_id",
                         "evidence_tier"]].drop_duplicates("curve_group")
    if len(meta) != 64:
        raise AssertionError(f"Expected 64 fixed-manifest groups, got {len(meta)}")
    chemistry = meta["chemistry"].value_counts().to_dict()
    if chemistry != {"alkaline": 39, "PEM": 25}:
        raise AssertionError(f"Fixed-manifest chemistry changed: {chemistry}")
    if (
        meta["source_id"].nunique() != 13
        or meta["shared_provenance_block_id"].nunique() != 12
    ):
        raise AssertionError(
            "Fixed-manifest source/shared-provenance-block count changed"
        )
    tier_counts = meta["evidence_tier"].value_counts().to_dict()
    tier_chemistry = (
        pd.crosstab(meta["evidence_tier"], meta["chemistry"]).astype(int)
    )
    primary_group = group.loc[group["arm"].isin(PRIMARY_ARMS)]
    off_scale = primary_group.loc[
        primary_group["configuration_group_median_rmse_mV"] > AD_YLIM_TOP]
    modal_finite_n = int(
        summary.loc[summary["arm"].isin(PRIMARY_ARMS), "n_groups_finite"]
        .mode().iloc[0]
    )
    assertions = {
        "fixed_manifest_groups": 64,
        "fixed_manifest_PEM_groups": 25,
        "fixed_manifest_alkaline_groups": 39,
        "fixed_manifest_sources": 13,
        "fixed_manifest_shared_provenance_blocks": 12,
        "physical_measurement_laboratory_count_reported": False,
        "evidence_tier_group_counts": {k: int(v) for k, v in tier_counts.items()},
        "evidence_tier_by_chemistry_group_counts": {
            tier: {chem: int(tier_chemistry.loc[tier, chem])
                   for chem in tier_chemistry.columns}
            for tier in tier_chemistry.index
        },
        "panel_f_form": "composition_graphic",
        "panel_titles_rendered": False,
        "arm_name_header_style": "rounded chip",
        "free_target_only_K2_not_admissible_shaded_column": True,
        "free_target_only_K2_not_applicable_slot_panel_e": True,
        "modal_finite_configuration_group_count": modal_finite_n,
        "shared_ad_axis_upper_cap_mV": float(AD_YLIM_TOP),
        "off_scale_configuration_group_medians_flagged": int(len(off_scale)),
        "off_scale_configuration_group_median_max_mV": (
            float(off_scale["configuration_group_median_rmse_mV"].max())
            if not off_scale.empty else None),
        "scoring_support": "spanning sequence; interpolation audit",
        "primary_arm_summary_cells": int(summary["arm"].isin(PRIMARY_ARMS).sum()),
        "minimum_norm_K2_evaluated": True,
        "minimum_norm_K2_group_median_mV": float(minnorm.iloc[0]["group_median_mV"]),
        "minimum_norm_K2_configuration_groups": int(len(minnorm_groups)),
        "minimum_norm_upstream_summary": (
            "analysis/nested_k/ED_table4_nestedK_audit.csv"),
        "minimum_norm_upstream_raw": (
            "analysis/nested_k/nested_k_curve_rmse.csv"),
        "minimum_norm_extraction": (
            "filter sequence=spanning, audit=interpolation, arm=tafel_minnorm, "
            "K=2; collapse curve-level RMSE to the median within each "
            "configuration group; report the median of 64 group medians and "
            "the registered descriptive group-resampling interval"),
        "minimum_norm_status": (
            "isolated post-hoc underdetermined diagnostic; not a free-fit K=2 result"),
        "free_fit_K2_numeric_point": False,
        "summary_markers_connected": False,
        "interval_interpretation": (
            "descriptive 2.5--97.5 percentile group-resampling interval"),
    }
    return summary, group, meta, est, assertions


def _bucket(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:2],
                          "big") % 9 - 4


def _panel_chip(ax, text: str, *, x: float = 0.0) -> None:
    """Rounded header chip carrying the panel's arm/analysis name.

    Replaces the descriptive set_title so panels keep bold index letters only,
    while the arm identity stays visible (and is duplicated in the caption).
    """
    ax.text(x, 1.045, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=5.8, fontweight="bold", color=C["ink"], clip_on=False,
            bbox=dict(boxstyle="round,pad=0.34,rounding_size=0.45",
                      facecolor=C["pale_grey"], edgecolor=C["light_grey"],
                      linewidth=0.5))


def _draw_arm(ax, arm: str, summary: pd.DataFrame, group: pd.DataFrame,
              letter: str, show_ylabel: bool, modal_n: int) -> None:
    clean_axis(ax)
    title, colour, marker = ARM_STYLE[arm]
    panel_label(ax, letter, x=-0.16, y=1.045)
    _panel_chip(ax, title)
    arm_group = group.loc[group["arm"].eq(arm)]
    for bucket in range(-4, 5):
        pts = arm_group.loc[arm_group["curve_group"].map(_bucket).eq(bucket)]
        if pts.empty:
            continue
        ax.scatter(pts["K"] + bucket * 0.012,
                   pts["configuration_group_median_rmse_mV"], s=3.1,
                   color="#AAB0B5", alpha=0.34, linewidths=0, zorder=1)
    if arm == "tofit_free":
        # K=2 is not admissible for the free target-only arm.  Mark the empty
        # column as not applicable with a hatched grey band; it implies no
        # value and the column carries no marker.  Wording lives in the caption.
        ax.axvspan(1.45, 2.5, facecolor="#DCE0E4", edgecolor="none", zorder=0)
        ax.axvspan(1.45, 2.5, facecolor="none", edgecolor="#8A9098",
                   linewidth=0.0, hatch="////", zorder=0.6)
    # Configuration-group medians above the shared cap are flagged off scale so
    # the tightened axis never hides a real point.  A caret sits on the top
    # frame exactly above the affected K column, with an ink leader to the note.
    clipped = arm_group.loc[
        arm_group["configuration_group_median_rmse_mV"] > AD_YLIM_TOP]
    if not clipped.empty:
        k_vals = sorted(int(k) for k in clipped["K"].unique())
        k_str = ",".join(str(k) for k in k_vals)
        for kx in k_vals:
            ax.plot([kx], [AD_YLIM_TOP], marker="^", ms=3.8, color=C["ink"],
                    mec=C["ink"], mew=0.0, clip_on=False, zorder=5)
        mx = float(clipped["configuration_group_median_rmse_mV"].max())
        ax.annotate(
            f"$K={k_str}$ configuration-group\nmedian off scale ({mx:,.0f} mV)",
            xy=(k_vals[0], AD_YLIM_TOP), xycoords="data",
            xytext=(k_vals[0] + 0.28, AD_YLIM_TOP * 0.50), textcoords="data",
            ha="left", va="top", fontsize=5.0, color=C["ink"], linespacing=1.0,
            arrowprops=dict(arrowstyle="-", lw=0.5, color=C["grey"],
                            shrinkA=1.5, shrinkB=3.0))
    cells = summary.loc[summary["arm"].eq(arm)].sort_values("K")
    values = cells["group_median_mV"].to_numpy(float)
    lo = cells["descriptive_group_resampling_interval_lo_mV"].to_numpy(float)
    hi = cells["descriptive_group_resampling_interval_hi_mV"].to_numpy(float)
    ax.errorbar(cells["K"], values, yerr=np.vstack([values - lo, hi - values]),
                fmt=marker, linestyle="none", ms=4.6, mfc=colour, mec=colour,
                mew=0.7, ecolor=colour, elinewidth=0.9, capsize=2.0,
                capthick=0.8, zorder=4)
    # Data-driven finite-n annotation: label every (arm, K) cell whose finite
    # configuration-group count departs from the modal count.
    for _, cell in cells.iterrows():
        n_cell = int(cell["n_groups_finite"])
        if n_cell != modal_n:
            yv = float(cell["group_median_mV"])
            ax.text(float(cell["K"]), min(yv * 1.75, AD_YLIM_TOP * 0.5),
                    f"$n={n_cell}$", ha="center", va="bottom",
                    fontsize=5.0, color=C["grey"])
    ax.set_yscale("log")
    ax.set_xlim(1.45, 8.55)
    ax.set_ylim(AD_YLIM_BOTTOM, AD_YLIM_TOP)
    ax.set_xticks(np.arange(2, 9))
    ax.set_yticks(list(AD_YTICKS))
    ax.set_yticklabels(list(AD_YTICKLABELS))
    ax.set_xlabel(r"Number of anchors, $K$")
    if show_ylabel:
        ax.set_ylabel("Held-out RMSE (mV)")
    else:
        ax.tick_params(axis="y", labelleft=False)


def _draw_k2_diagnostic(ax, summary: pd.DataFrame) -> None:
    clean_axis(ax)
    panel_label(ax, "e", x=-0.10, y=1.045)
    _panel_chip(ax, "$K=2$ constrained diagnostics")
    # A leading, explicit not-applicable slot makes the absence of a free-fit
    # K=2 point a visible category rather than a floating footnote.  It carries
    # no marker and implies no value.
    free_x = 0.0
    arms = ("ridge_residual", "tafel_fixedb_alpha05",
            "intercept_only_residual", "tafel_minnorm")
    labels = ("Free\ntarget-only", "Ridge", "Fixed\nslope", "Intercept",
              "Minimum\nnorm")
    cells = summary.set_index(["arm", "K"])
    x = np.arange(1, len(arms) + 1)
    for xi, arm in zip(x, arms):
        row = cells.loc[(arm, 2)]
        value = float(row["group_median_mV"])
        lo = float(row["descriptive_group_resampling_interval_lo_mV"])
        hi = float(row["descriptive_group_resampling_interval_hi_mV"])
        _, colour, marker = ARM_STYLE[arm]
        ax.errorbar(xi, value, yerr=np.asarray([[value - lo], [hi - value]]),
                    fmt=marker, ms=5.0, mfc=colour, mec=colour, mew=0.7,
                    ecolor=colour, elinewidth=0.9, capsize=2.2, zorder=3)
    # Free target-only not-applicable slot (hatched; same language as panel b).
    ax.axvspan(free_x - 0.48, free_x + 0.48, facecolor="#DCE0E4",
               edgecolor="none", zorder=0)
    ax.axvspan(free_x - 0.48, free_x + 0.48, facecolor="none",
               edgecolor="#8A9098", linewidth=0.0, hatch="////", zorder=0.6)
    ax.text(free_x, 75.0, "not admissible", rotation=90, ha="center",
            va="center", fontsize=5.0, color=C["grey"])
    # Widened isolation band so it visibly contains the minimum-norm point and
    # its wrapped caveat label.
    mn_x = x[-1]
    ax.axvspan(mn_x - 0.72, mn_x + 0.72, facecolor="#F3EEF7", edgecolor="none",
               zorder=0)
    ax.text(mn_x, 880, "post-hoc\nunderdetermined\ndiagnostic;\nisolated point",
            ha="center", va="top", fontsize=5.0, color=C["purple"],
            linespacing=1.05)
    ax.set_yscale("log")
    ax.set_xlim(-0.65, mn_x + 0.85)
    ax.set_ylim(8, 1000)
    # Plain-decimal ticks to match panels a--d (no 10^1/10^2 scientific labels).
    ax.set_yticks([10, 30, 100, 300])
    ax.set_yticklabels(["10", "30", "100", "300"])
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="x", labelsize=5.2)
    ax.set_ylabel("Held-out RMSE (mV)")


def _draw_contract(ax, meta: pd.DataFrame) -> None:
    """Panel f: graphic composition of the fixed manifest.

    A two-row segmented bar shows the 64 configuration groups split by
    chemistry and, within each chemistry, by registered evidence tier.  Every
    count is single-sourced from the cohort registry (``meta``); tier is never
    conflated with chemistry (each tier lives on exactly one chemistry row).
    """
    ax.axis("off")
    panel_label(ax, "f", x=-0.04, y=1.045)
    _panel_chip(ax, "Fixed-manifest composition")

    # Single-source every headline count from the registry frame.
    n_groups = int(len(meta))
    n_sources = int(meta["source_id"].nunique())
    n_blocks = int(meta["shared_provenance_block_id"].nunique())
    ct = pd.crosstab(meta["chemistry"], meta["evidence_tier"])
    present = [tier for tier in TIER_ORDER if tier in ct.columns]
    if set(present) != set(ct.columns):
        raise AssertionError(
            f"Unexpected evidence tier(s) in fixed manifest: "
            f"{sorted(set(ct.columns).difference(present))}"
        )
    chem_totals = meta["chemistry"].value_counts()
    scale = int(chem_totals.max())  # groups per full-width bar

    # Chemistry rows top-to-bottom: PEM then alkaline (both derived from data),
    # separated by a clear vertical gap.  Each segment carries its exact count
    # inside and its registered tier name above; nothing overflows the panel.
    row_order = [c for c in ("PEM", "alkaline") if c in chem_totals.index]
    row_label = {"PEM": "PEM", "alkaline": "Alkaline"}
    x0, x_span = 0.29, 0.68
    bar_h = 0.11
    row_y = {row_order[0]: 0.77, row_order[1]: 0.51} if len(row_order) == 2 \
        else {row_order[0]: 0.77}

    for chem in row_order:
        y = row_y[chem]
        ax.text(0.0, y + bar_h / 2, f"{row_label[chem]}", transform=ax.transAxes,
                ha="left", va="center", fontsize=6.0, color=C["ink"],
                fontweight="bold")
        ax.text(0.0, y - bar_h / 2 + 0.004, f"$n={int(chem_totals[chem])}$",
                transform=ax.transAxes, ha="left", va="center", fontsize=5.2,
                color=C["grey"])
        cursor = x0
        for tier in present:
            count = int(ct.loc[chem, tier]) if tier in ct.columns else 0
            if count <= 0:
                continue
            width = x_span * count / scale
            ax.add_patch(Rectangle(
                (cursor, y), width, bar_h, transform=ax.transAxes,
                facecolor=TIER_SHADE[tier], edgecolor=C["white"],
                linewidth=0.6, zorder=2))
            shade = TIER_SHADE[tier].lstrip("#")
            lum = sum(int(shade[i:i + 2], 16) for i in (0, 2, 4)) / 3
            ax.text(cursor + width / 2, y + bar_h / 2, f"{count}",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=5.2, color=C["white"] if lum < 150 else C["ink"])
            ax.text(cursor + width / 2, y + bar_h + 0.030, tier,
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=5.0, color=C["grey"])
            cursor += width

    # Compact stat chips make the manifest scale a graphic, not a text line.
    chips = (
        (str(n_groups), "configuration\ngroups"),
        (str(n_sources), "sources"),
        (str(n_blocks), "shared-provenance\nblocks"),
    )
    for cx, (big, small) in zip((0.17, 0.50, 0.83), chips):
        ax.add_patch(FancyBboxPatch(
            (cx - 0.15, 0.17), 0.30, 0.22,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            transform=ax.transAxes, facecolor=C["pale_grey"],
            edgecolor=C["light_grey"], linewidth=0.5, zorder=1))
        ax.text(cx, 0.345, big, transform=ax.transAxes, ha="center",
                va="center", fontsize=9.0, fontweight="bold", color=C["ink"],
                zorder=2)
        ax.text(cx, 0.238, small, transform=ax.transAxes, ha="center",
                va="center", fontsize=5.0, color=C["grey"], linespacing=1.0,
                zorder=2)

    # The minimum-norm honesty caveat stays in-panel (the "same manifest at
    # every K" statement now lives in the caption).
    ax.text(0.0, 0.045,
            "Minimum norm: $K=2$ diagnostic only, not a free fit",
            transform=ax.transAxes, ha="left", va="center", fontsize=5.3,
            color=C["purple"], fontweight="bold")


def _build_figure(summary: pd.DataFrame, group: pd.DataFrame,
                  meta: pd.DataFrame):
    fig = make_figure(136.0)
    gs = fig.add_gridspec(2, 12, left=0.07, right=0.985, top=0.94, bottom=0.155,
                          height_ratios=(1.0, 0.62), hspace=0.45, wspace=1.0)
    modal_n = int(summary["n_groups_finite"].mode().iloc[0])
    axes = [fig.add_subplot(gs[0, i * 3:(i + 1) * 3]) for i in range(4)]
    for ax, arm, letter, show_ylabel in zip(
            axes, PRIMARY_ARMS, "abcd", (True, False, False, False)):
        _draw_arm(ax, arm, summary, group, letter, show_ylabel, modal_n)
    ax_e = fig.add_subplot(gs[1, 0:6])
    ax_f = fig.add_subplot(gs[1, 7:12])
    _draw_k2_diagnostic(ax_e, summary)
    _draw_contract(ax_f, meta)

    # The grey dot cloud appears only in panels a--d (panel e has no cloud), so
    # its key sits directly beneath the a--d row rather than in the shared
    # footer.
    dot_handle = [Line2D([], [], marker="o", ls="none", ms=3.2, color="#AAB0B5",
                         alpha=0.34, label="configuration-group median")]
    fig.legend(handles=dot_handle, loc="center", bbox_to_anchor=(0.5, 0.470),
               frameon=False, handletextpad=0.5)

    # Shared footer, row 1 (applies to a--e): the summary glyph is a filled
    # neutral marker WITH an error-bar cap, matching the real marks.
    handle_ax = fig.add_axes([0.0, 0.0, 1e-3, 1e-3])
    handle_ax.set_axis_off()
    summary_handle = handle_ax.errorbar(
        [0.0], [0.0], yerr=[[1.0], [1.0]], fmt="o", ms=4.6, mfc=C["ink"],
        mec=C["ink"], mew=0.7, ecolor=C["ink"], elinewidth=0.9, capsize=2.0,
        capthick=0.8, label="group median + descriptive interval")
    handle_ax.set_visible(False)
    leg_summary = fig.legend(
        handles=[summary_handle], loc="lower center",
        bbox_to_anchor=(0.5, 0.056), frameon=False, handletextpad=0.5)
    fig.add_artist(leg_summary)

    # Shared footer, row 2: the arm colour+shape mapping (tight gap to row 1).
    arm_handles = [
        Line2D([], [], marker=ARM_STYLE[arm][2], ls="none", ms=4.4,
               mfc=ARM_STYLE[arm][1], mec=ARM_STYLE[arm][1],
               label=ARM_STYLE[arm][0])
        for arm in ALL_ARMS
    ]
    fig.legend(handles=arm_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.012), ncol=len(arm_handles),
               frameon=False, handletextpad=0.4, columnspacing=1.2)
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build Extended Data nested-K audit")
    parser.add_argument(
        "--summary", type=Path,
        default=ROOT / "analysis" / "tables"
        / "ED_table4_nestedK_audit.csv")
    parser.add_argument(
        "--raw", type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate14_nested_k_curve_rmse.csv")
    parser.add_argument(
        "--registry", type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv")
    parser.add_argument(
        "--estimators", type=Path,
        default=ROOT / "analysis" / "tables"
        / "SI_table_S7_estimators.csv")
    args = parser.parse_args()
    paths = tuple(path.resolve() for path in (
        args.summary, args.raw, args.registry, args.estimators))
    summary, raw, registry, estimators, input_paths = _load_inputs(*paths)
    summary, group, meta, minnorm_estimator, assertions = _validate(
        summary, raw, registry, estimators)
    if args.check_only:
        print(f"{STEM}: 27 primary cells plus one isolated minimum-norm K=2 "
              "diagnostic verified; no files written")
        return
    output_dir = args.output_dir.resolve()
    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    group_export = group.copy()
    group_export.insert(0, "analysis_unit", "configuration-group median")
    minnorm_export = minnorm_estimator.copy()
    for column in minnorm_export.select_dtypes(include="object").columns:
        minnorm_export[column] = minnorm_export[column].str.replace(
            "implicit minimum-norm prior (underdetermined at K=2)",
            "minimum-norm solution rule (underdetermined at K=2)",
            regex=False,
        )
    write_source_data([
        ("a--e summary", input_paths[0], summary),
        ("a--e group points", input_paths[1], group_export),
        ("f cohort registry", input_paths[2], meta),
        ("e minimum-norm estimator contract", input_paths[3], minnorm_export),
    ], source_data_path)
    fig = _build_figure(summary, group, meta)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig, stem=STEM, output_dir=output_dir, source_inputs=input_paths,
        source_data_path=source_data_path, script_path=Path(__file__),
        assertions=assertions,
    )
    print("\n".join(f"{key}: {value}" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
