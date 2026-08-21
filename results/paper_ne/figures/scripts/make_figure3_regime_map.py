"""Build Main Figure 3: algebraic admissibility and matched-support evidence.

The Main figure deliberately stops after the algebraic map and the five
common-support placement contrasts.  The broad mixed-pool nested-K audit is
generated separately as Extended Data so that supporting evidence does not
visually outrank the focal argument.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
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
    require_finite,
    save_bundle,
    write_source_data,
)

import matplotlib.pyplot as plt

# Hatch strokes carry the data-support layer (beyond-span prediction).  The
# legacy default profile also uses them for its structural not-applicable band;
# the reader-facing ED profile keeps those two meanings visually distinct.
plt.rcParams["hatch.linewidth"] = 0.5


STEM = "Figure3_regime_map"
# Data contract order (audit + validation); display order is grouped by K in
# _draw_contrast so anchor count reads top-to-bottom without implying a
# trajectory.
CONTRAST_ORDER = (
    ("ridge_residual", 2, "Ridge residual"),
    ("ridge_residual", 3, "Ridge residual"),
    ("tofit_free", 3, "Free target-only"),
    ("ridge_residual", 4, "Ridge residual"),
    ("tofit_free", 4, "Free target-only"),
)
ARM_LABEL = {
    "ridge_residual": "Ridge residual",
    "tofit_free": "Free target-only",
}
ARM_STYLE = {
    "ridge_residual": (C["blue"], "o"),
    "tofit_free": (C["sky"], "D"),
}
# Structural not-applicable band (ED3 vocabulary): grey band + thin diagonal
# hatch; it implies no value and carries no marker.
NA_FACE = "#DCE0E4"
NA_HATCH_EDGE = "#8A9098"
# Algebraic-layer fill for the structurally inadmissible free 3-coefficient
# update at K=2 (Okabe-Ito vermillion edge on a pale warm tint; colourblind
# safe against the blue family and double-encoded by the in-cell wording).
INADMISSIBLE_FACE = "#F6E3D7"
# Reader-profile footer alignment contract, in figure coordinates.  This is
# the visual lower edge shared by (i) the second row of panel a's 2 x 2 key
# (both chip and text) and (ii) panel b's direction guide.  The direction
# guide is the lowest element in panel b's content bounding box; the axis
# label and spine sit above it.
READER_FOOTER_VISUAL_BOTTOM = 0.078
READER_KEY_CHIP_HEIGHT = 0.028
READER_KEY_ROW_SEPARATION = 0.060


def _load_inputs(input_root: Path, matched_rows_path: Path,
                 unit_registry_path: Path):
    admiss, admiss_path = read_csv(input_root, "fig3a_admissibility_source.csv", (
        "regime", "K", "placement", "prediction_region", "free_update_dimension",
        "anchors_required_for_free_fit", "added_constraint", "source_information",
        "algebraic_status",
    ))
    contrast, contrast_path = read_csv(input_root, "fig3b_span_vs_random.csv", (
        "K", "arm", "diff_median_mV",
        "descriptive_paired_diff_resampling_interval_lo_mV",
        "descriptive_paired_diff_resampling_interval_hi_mV", "n_pair_rows",
        "n_paired_finite",
        "n_groups", "n_sources", "n_groups_PEM", "n_groups_alkaline",
        "family_id", "interval_policy",
    ))
    if not matched_rows_path.is_file():
        raise FileNotFoundError(matched_rows_path)
    matched = pd.read_csv(matched_rows_path)
    required_matched = {
        "curve_uid", "curve_group", "source", "family", "K", "arm",
        "region_contract", "rmse_random_mV", "rmse_span_mV",
    }
    missing = sorted(required_matched.difference(matched.columns))
    if missing:
        raise ValueError(f"{matched_rows_path.name}: missing columns: {missing}")
    if not unit_registry_path.is_file():
        raise FileNotFoundError(unit_registry_path)
    registry = pd.read_csv(unit_registry_path)
    required_registry = {
        "curve_uid", "curve_group", "source_id", "chemistry",
        "shared_provenance_block_id", "evidence_tier",
    }
    missing = sorted(required_registry.difference(registry.columns))
    if missing:
        raise ValueError(f"{unit_registry_path.name}: missing columns: {missing}")
    return admiss, contrast, matched, registry, (
        admiss_path, contrast_path, matched_rows_path, unit_registry_path,
    )


def _ordered_tier_counts(values: pd.Series) -> str:
    preferred = ("T1", "T2", "T3", "T4", "T4b", "T5-alkaline")
    counts = values.value_counts().to_dict()
    extras = sorted(set(counts).difference(preferred))
    return "; ".join(f"{key}={int(counts[key])}" for key in (*preferred, *extras)
                     if key in counts)


def _contrast_audit(contrast: pd.DataFrame, matched: pd.DataFrame,
                    registry: pd.DataFrame) -> pd.DataFrame:
    numeric = matched.copy()
    numeric["K"] = pd.to_numeric(numeric["K"], errors="raise").astype(int)
    numeric["rmse_random_mV"] = pd.to_numeric(
        numeric["rmse_random_mV"], errors="coerce")
    numeric["rmse_span_mV"] = pd.to_numeric(
        numeric["rmse_span_mV"], errors="coerce")

    # One metadata row per configuration group; duplicates at curve level may
    # occur, but their registered chemistry/source/shared-block/tier must agree.
    meta_cols = (
        "source_id", "chemistry", "shared_provenance_block_id",
        "evidence_tier",
    )
    for col in meta_cols:
        if (registry.groupby("curve_group")[col].nunique(dropna=False) > 1).any():
            raise AssertionError(f"Registry {col} is inconsistent within curve_group")
    group_meta = registry[["curve_group", *meta_cols]].drop_duplicates("curve_group")

    rows: list[dict[str, object]] = []
    contrast_index = contrast.assign(K=contrast["K"].astype(int)).set_index(["arm", "K"])
    for arm, K, _ in CONTRAST_ORDER:
        family = f"K{K}_span_vs_random"
        candidate = numeric.loc[
            numeric["family"].eq(family)
            & numeric["arm"].eq(arm)
        ].copy()
        selected = candidate.loc[
            candidate["rmse_random_mV"].notna()
            & candidate["rmse_span_mV"].notna()
        ].copy()
        if selected.empty:
            raise AssertionError(f"No finite matched-support rows for {(arm, K)}")
        support = sorted(selected["region_contract"].dropna().unique())
        if support != ["interpolation-only (in-span both arms)"]:
            raise AssertionError(f"Unexpected scoring support for {(arm, K)}: {support}")
        group_ids = sorted(selected["curve_group"].unique())
        meta = group_meta.loc[group_meta["curve_group"].isin(group_ids)].copy()
        if len(meta) != len(group_ids):
            raise AssertionError(f"Registry does not cover every group for {(arm, K)}")
        panel = contrast_index.loc[(arm, K)]
        # Reconstruct the displayed effect from the raw matched-support ledger:
        # first collapse repeated random draws within each curve, then collapse
        # curves within a configuration group, and finally take the median
        # across configuration groups.  This prevents a jointly altered summary
        # CSV and hard-coded sentinel from bypassing the raw evidence contract.
        curve_level = (
            selected.groupby(["curve_uid", "curve_group", "source"], as_index=False)
            [["rmse_random_mV", "rmse_span_mV"]].median()
        )
        curve_level["paired_difference_mV"] = (
            curve_level["rmse_random_mV"] - curve_level["rmse_span_mV"]
        )
        group_level = curve_level.groupby("curve_group")["paired_difference_mV"].median()
        raw_diff_median = float(group_level.median())
        if not np.isclose(raw_diff_median, float(panel["diff_median_mV"]),
                          atol=5e-4, rtol=0):
            raise AssertionError(
                f"{(arm, K)} raw effect {raw_diff_median} != panel "
                f"{panel['diff_median_mV']}"
            )
        chem = meta["chemistry"].value_counts().to_dict()
        facts = {
            "arm": arm,
            "K": K,
            "n_pair_rows": int(len(candidate)),
            "n_paired_finite": int(len(selected)),
            "n_curve_records": int(selected["curve_uid"].nunique()),
            "n_groups": int(len(group_ids)),
            "n_groups_PEM": int(chem.get("PEM", 0)),
            "n_groups_alkaline": int(chem.get("alkaline", 0)),
            "n_sources": int(meta["source_id"].nunique()),
            "n_shared_provenance_blocks": int(
                meta["shared_provenance_block_id"].nunique()
            ),
            "evidence_tier_group_counts": _ordered_tier_counts(meta["evidence_tier"]),
            "evidence_status": "retrospective supporting; mixed registered evidence tiers",
            "scoring_support": support[0],
            "analysis_unit": "configuration-group median",
            "raw_recomputed_diff_median_mV": raw_diff_median,
        }
        checks = {
            "n_pair_rows": int(panel["n_pair_rows"]),
            "n_paired_finite": int(panel["n_paired_finite"]),
            "n_groups": int(panel["n_groups"]),
            "n_groups_PEM": int(panel["n_groups_PEM"]),
            "n_groups_alkaline": int(panel["n_groups_alkaline"]),
            "n_sources": int(panel["n_sources"]),
        }
        for name, expected in checks.items():
            if facts[name] != expected:
                raise AssertionError(
                    f"{(arm, K)} {name}: raw/registry={facts[name]}, panel={expected}")
        if facts["n_groups"] != facts["n_groups_PEM"] + facts["n_groups_alkaline"]:
            raise AssertionError(f"Chemistry counts do not sum for {(arm, K)}")
        rows.append(facts)
    return pd.DataFrame(rows)


def _validate(admiss: pd.DataFrame, contrast: pd.DataFrame, matched: pd.DataFrame,
              registry: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    expected_regimes = {
        "zeroshot", "fewshot_K2_span", "fewshot_K3_span", "fewshot_K4_span",
        "random_K2", "random_K3", "random_K4", "extrap_low2", "extrap_low3",
        "extrap_low4",
    }
    if set(admiss["regime"]) != expected_regimes or len(admiss) != 10:
        raise AssertionError("Figure 3a is not the locked ten-regime contract")
    k3_contract = " ".join(
        admiss.loc[
            admiss["regime"].isin(("fewshot_K3_span", "random_K3")),
            "free_update_dimension",
        ].astype(str)
    )
    for token in (
        "A, B_eff, R_eff", "log10(J/J_ref)", "J_ref=1 A cm^-2",
        "physical decomposition",
    ):
        if token not in k3_contract:
            raise AssertionError(
                f"Figure 3a reduced-coefficient contract missing {token!r}"
            )
    require_finite(contrast, (
        "K", "diff_median_mV",
        "descriptive_paired_diff_resampling_interval_lo_mV",
        "descriptive_paired_diff_resampling_interval_hi_mV", "n_groups",
        "n_groups_PEM", "n_groups_alkaline", "n_sources",
    ), label="fig3b_span_vs_random.csv")
    expected = {
        ("ridge_residual", 2): (-13.869, -20.877, -8.866),
        ("ridge_residual", 3): (-13.953, -17.702, -9.318),
        ("tofit_free", 3): (-4.071, -5.737, -2.248),
        ("ridge_residual", 4): (-6.440, -9.891, -4.563),
        ("tofit_free", 4): (-0.802, -1.293, -0.415),
    }
    got = set(zip(contrast["arm"], contrast["K"].astype(int)))
    if got != set(expected):
        raise AssertionError(f"Figure 3b row contract changed: {sorted(got)}")
    for _, row in contrast.iterrows():
        key = (row["arm"], int(row["K"]))
        values = np.asarray([
            row["diff_median_mV"],
            row["descriptive_paired_diff_resampling_interval_lo_mV"],
            row["descriptive_paired_diff_resampling_interval_hi_mV"],
        ], dtype=float)
        if not np.allclose(values, expected[key], atol=1e-12, rtol=0):
            raise AssertionError(f"Locked contrast values changed for {key}: {values}")
    if set(contrast["family_id"]) != {"F4a_contract"}:
        raise AssertionError("Figure 3b must contain only the F4a matched-support family")
    audit = _contrast_audit(contrast, matched, registry)
    return audit, {
        "admissibility_regimes": 10,
        "placement_contrasts": 5,
        "nested_k_location": "Extended Data; absent from Main Figure 3",
        "all_contrasts_scoring_support": "interpolation-only (in-span both arms)",
        "all_contrasts_sources": sorted(audit["n_sources"].unique().tolist()),
        "all_contrasts_shared_provenance_blocks": sorted(
            audit["n_shared_provenance_blocks"].unique().tolist()),
        "physical_measurement_laboratory_count_reported": False,
        "contrast_group_counts": audit[["arm", "K", "n_groups",
                                          "n_groups_PEM", "n_groups_alkaline"]]
        .to_dict(orient="records"),
        "raw_recomputed_contrast_medians_mV": {
            f"{row.arm}_K{int(row.K)}": round(
                float(row.raw_recomputed_diff_median_mV), 3
            )
            for row in audit.itertuples(index=False)
        },
        "evidence_status": "retrospective supporting; mixed registered tiers",
        "interval_interpretation": (
            "descriptive 2.5--97.5 percentile group-resampling interval"),
    }


def _tile(ax, x: int, y: int, state: str, beyond_span: bool,
          label: str, *, reader_profile: bool = False) -> None:
    """Two-layer cell: fill = algebraic admissibility; hatch = data support.

    The hatch overlay marks a beyond-span prediction that is not data
    supported; it never replaces the algebraic fill, so the two layers stay
    visually separable.  Hatched cells carry a small white plaque under the
    label so the wording stays legible over the texture.
    """
    styles = {
        "overdetermined": (C["blue"], C["blue"], C["white"]),
        "conditional": ("#DCECF7", C["sky"], C["ink"]),
        "inadmissible_free": (INADMISSIBLE_FACE, C["vermillion"], C["ink"]),
    }
    face, edge, text_colour = styles[state]
    ax.add_patch(mpatches.Rectangle(
        (x + 0.04, y + 0.08), 0.92, 0.78, facecolor=face,
        edgecolor=edge, linewidth=0.75))
    text_kwargs = {"color": text_colour}
    if beyond_span:
        ax.add_patch(mpatches.Rectangle(
            (x + 0.04, y + 0.08), 0.92, 0.78, facecolor="none",
            edgecolor=NA_HATCH_EDGE, linewidth=0.0, hatch="////"))
        text_kwargs = {
            "color": C["ink"],
            "bbox": {"facecolor": C["white"], "alpha": 0.85,
                     "edgecolor": "none",
                     "pad": 0.45 if reader_profile else 0.7},
        }
    ax.text(x + 0.50, y + 0.47, label, ha="center", va="center",
            fontsize=5.5 if reader_profile else 5.1,
            linespacing=1.0, **text_kwargs)


def _draw_admissibility(
        ax, admiss: pd.DataFrame, *, reader_profile: bool = False) -> None:
    ax.set_xlim(-1.30 if reader_profile else -1.80,
                4.58 if reader_profile else 3.05)
    ax.set_ylim(-0.10, 3.52)
    ax.axis("off")
    panel_label(ax, "a", x=-0.04, y=1.02)
    by_regime = admiss.set_index("regime")
    # K=0 zero-shot strip: the tenth regime of the locked contract.  It is a
    # self-labelled category (source model only; no target update possible),
    # not a value, and completes the anchor-count axis of the map.
    zero = by_regime.loc["zeroshot"]
    if int(zero["K"]) != 0 or "no target update" not in str(
            zero["algebraic_status"]):
        raise AssertionError("Zero-shot regime contract changed")
    if reader_profile:
        ax.text(0.77, 3.08, r"$K=0$", ha="center", va="bottom",
                fontsize=6.4)
        ax.add_patch(mpatches.Rectangle(
            (0.04, 0.08), 1.46, 2.78, facecolor=C["pale_grey"],
            edgecolor="#B9BEC3", linewidth=0.75))
        ax.text(0.77, 1.47, "source model\nno target update",
                ha="center", va="center", fontsize=5.5, color=C["ink"],
                linespacing=1.12)
        reader_cell_x = (1.58, 2.58, 3.58)
        for x, title in zip(
                reader_cell_x, (r"$K=2$", r"$K=3$", r"$K=4$")):
            ax.text(x + 0.5, 3.08, title, ha="center", va="bottom",
                    fontsize=6.4)
        k2_free_label = "free fit\nnot\nadmissible"
    else:
        ax.text(-0.35, 3.08, r"$K=0$", ha="center", va="bottom",
                fontsize=6.4)
        ax.add_patch(mpatches.Rectangle(
            (-0.52, 0.08), 0.34, 2.78, facecolor=C["pale_grey"],
            edgecolor="#B9BEC3", linewidth=0.75))
        ax.text(-0.35, 1.47, "zero-shot: source model only —\n"
                "no target update possible", rotation=90, ha="center",
                va="center", fontsize=5.1, color=C["ink"], linespacing=1.1)
        for x, title in enumerate((r"$K=2$", r"$K=3$", r"$K=4$")):
            ax.text(x + 0.5, 3.08, title, ha="center", va="bottom",
                    fontsize=6.4)
        x_offset = 0
        k2_free_label = (
            "free 3-coef fit\nstructurally\ninadmissible;\nconstrained\n"
            "arms only"
        )
    rows = (
        (2, "Spanning\ninterpolation",
         "in-span prediction" if reader_profile else "prediction in-span", (
            ("fewshot_K2_span", "inadmissible_free", False, k2_free_label),
            ("fewshot_K3_span", "conditional", False,
             "rank-3\ndesign" if reader_profile else
             "rank-3 design\ncondition"),
            ("fewshot_K4_span", "overdetermined", False,
             "over-\ndetermined" if reader_profile else
             "over-\ndetermined"),
        )),
        (1, "Random subsets\nmixed region",
         "draw-dependent support" if reader_profile else
         "support varies by draw", (
            ("random_K2", "inadmissible_free", False, k2_free_label),
            ("random_K3", "conditional", False,
             "rank-3;\nplacement-\ndependent" if reader_profile else
             "rank-3 +\nplacement\nby draw"),
            ("random_K4", "overdetermined", False,
             "over-\ndetermined;\nplacement-\ndependent" if reader_profile else
             "over-\ndetermined;\nplacement\nby draw"),
        )),
        (0, "Low-current only\nhigh-$J$ extrapolation",
         "beyond anchor span" if reader_profile else
         "prediction beyond anchor span", (
            ("extrap_low2", "inadmissible_free", True,
             k2_free_label if reader_profile else
             "free 3-coef fit\nstructurally\ninadmissible"),
            ("extrap_low3", "conditional", True,
             "identified\nin-window" if reader_profile else
             "identified\nin-window\nonly"),
            ("extrap_low4", "overdetermined", True,
             "over-\ndetermined\nin-window" if reader_profile else
             "identified\nin-window\nonly; over-\ndetermined"),
        )),
    )
    for y, row_label, support_label, cells in rows:
        label_x = -0.08 if reader_profile else -0.64
        ax.text(label_x, y + 0.56, row_label, ha="right", va="center",
                fontsize=5.8 if reader_profile else 5.5,
                fontweight="semibold" if reader_profile else "normal",
                color=C["ink"], linespacing=1.0)
        ax.text(label_x, y + 0.22, support_label, ha="right", va="center",
                fontsize=5.5 if reader_profile else 5.1,
                color=C["grey"], linespacing=1.0)
        for x, (regime, state, beyond_span, label) in enumerate(cells):
            row = by_regime.loc[regime]
            if int(row["K"]) != x + 2:
                raise AssertionError(f"Tile K mismatch for {regime}")
            tile_x = reader_cell_x[x] if reader_profile else x + x_offset
            _tile(ax, tile_x, y, state, beyond_span, label,
                  reader_profile=reader_profile)


def _draw_contrast(
        ax, contrast: pd.DataFrame, audit: pd.DataFrame,
        *, reader_profile: bool = False) -> None:
    clean_axis(ax)
    panel_label(ax, "b", x=-0.15, y=1.02)
    indexed = contrast.assign(K=contrast["K"].astype(int)).set_index(["arm", "K"])
    audit_index = audit.set_index(["arm", "K"])
    # Display rows grouped by anchor count.  The free target-only arm has no
    # K=2 contrast BY CONSTRUCTION (structurally inadmissible; panel a), so
    # that slot is an explicit warm not-applicable band with no hatch, marker,
    # interval or implied value, not a silent omission.  Rows are never
    # connected:
    # separate K rows are not a trajectory.
    display_rows = (
        (2, "ridge_residual", 6.6),
        (2, None, 5.8),
        (3, "ridge_residual", 4.6),
        (3, "tofit_free", 3.8),
        (4, "ridge_residual", 2.6),
        (4, "tofit_free", 1.8),
    )
    x_mid = -9.0
    ys: list[float] = []
    labels: list[str] = []
    for K, arm, y in display_rows:
        ys.append(y)
        if arm is None:
            labels.append(
                f"{ARM_LABEL['tofit_free']}\n$K = {K}$"
                if reader_profile
                else f"{ARM_LABEL['tofit_free']}, $K={K}$"
            )
            if reader_profile:
                ax.text(-12.4, y,
                        r"N/A $\cdot$ free fit inadmissible ($K=2$)",
                        ha="center", va="center", fontsize=5.5,
                        color=C["ink"], zorder=1,
                        bbox={
                            "boxstyle": "round,pad=0.45,rounding_size=0.5",
                            "facecolor": INADMISSIBLE_FACE,
                            "edgecolor": C["vermillion"],
                            "linewidth": 0.7,
                        })
            else:
                ax.axhspan(y - 0.34, y + 0.34, facecolor=NA_FACE,
                           edgecolor="none", zorder=0)
                ax.axhspan(y - 0.34, y + 0.34, facecolor="none",
                           edgecolor=NA_HATCH_EDGE, linewidth=0.0,
                           hatch="////", zorder=0.6)
                ax.text(
                    x_mid, y,
                    "structurally inadmissible — no contrast by construction",
                    ha="center", va="center", fontsize=5.1, color=C["ink"],
                    bbox={"facecolor": C["white"], "alpha": 0.85,
                          "edgecolor": "none", "pad": 0.8})
            continue
        labels.append(
            f"{ARM_LABEL[arm]}\n$K = {K}$"
            if reader_profile
            else f"{ARM_LABEL[arm]}, $K={K}$"
        )
        row = indexed.loc[(arm, K)]
        facts = audit_index.loc[(arm, K)]
        val = float(row["diff_median_mV"])
        lo = float(row["descriptive_paired_diff_resampling_interval_lo_mV"])
        hi = float(row["descriptive_paired_diff_resampling_interval_hi_mV"])
        colour, marker = ARM_STYLE[arm]
        # Open-face markers keep every descriptive interval visible even when
        # it is narrower than the marker (free target-only, K=4).
        ax.errorbar(val, y, xerr=np.asarray([[val - lo], [hi - val]]),
                    fmt=marker, ms=4.4, mfc=C["white"], mec=colour, mew=0.9,
                    ecolor=C["ink"], elinewidth=0.8, capsize=2.2,
                    capthick=0.9, zorder=3)
        count_text = (
            f"{int(facts['n_groups'])} "
            f"({int(facts['n_groups_PEM'])} + "
            f"{int(facts['n_groups_alkaline'])})"
        )
        if reader_profile:
            ax.text(1.025, y, count_text, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=5.5, color=C["grey"],
                    clip_on=False)
        else:
            ax.text(5.7, y, f"n={int(facts['n_groups'])} "
                    f"({int(facts['n_groups_PEM'])}+"
                    f"{int(facts['n_groups_alkaline'])})",
                    ha="right", va="center", fontsize=5.1, color=C["grey"])
    if reader_profile:
        ax.text(1.025, 7.18, r"$n$ (PEM + alkaline)",
                transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=5.5, color=C["grey"], clip_on=False)
    ax.axvline(0, color=C["grey"] if reader_profile else C["ink"],
               lw=0.65 if reader_profile else 0.7, zorder=0)
    ax.set_xlim(-24, 1.2 if reader_profile else 6)
    ax.set_ylim(1.0, 7.5)
    ax.set_xticks([-20, -15, -10, -5, 0])
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0, pad=4,
                   labelsize=5.5 if reader_profile else 5.2)
    if reader_profile:
        for tick_label in ax.get_yticklabels():
            tick_label.set_ha("right")
            tick_label.set_multialignment("right")
            tick_label.set_linespacing(0.92)
    ax.set_xlabel(r"Median $\Delta$RMSE, random $-$ spanning (mV)")
    if reader_profile:
        panel_box = ax.get_position()
        ax.figure.text(
            panel_box.x0 + 0.5 * panel_box.width,
            READER_FOOTER_VISUAL_BOTTOM,
            "\N{LEFTWARDS ARROW} random lower error"
            "                 spanning lower error \N{RIGHTWARDS ARROW}",
            transform=ax.figure.transFigure, ha="center", va="bottom",
            fontsize=5.5, color=C["grey"])
    else:
        ax.text(0.00, -0.150, "random lower error", transform=ax.transAxes,
                ha="left", va="top", fontsize=5.2, color=C["grey"])
        ax.text(1.00, -0.150, "spanning lower error", transform=ax.transAxes,
                ha="right", va="top", fontsize=5.2, color=C["grey"])
        ax.annotate("", xy=(0.00, -0.110), xytext=(0.22, -0.110),
                    xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops={"arrowstyle": "-|>", "lw": 0.55,
                                "color": C["grey"]})
        ax.annotate("", xy=(1.00, -0.110), xytext=(0.78, -0.110),
                    xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops={"arrowstyle": "-|>", "lw": 0.55,
                                "color": C["grey"]})


def _footer_key(fig, *, reader_profile: bool = False) -> None:
    """Fig-level decode key (panel a) and caveat lines (panel b).

    Both blocks share the same figure-space baselines so the footers of the
    two panels stay aligned (suite pattern).  The key defines every mark used
    in panel a; the caveat lines keep only honesty caveats and the count
    decode in-figure — descriptive tier prose lives in the caption.
    """
    key_rows = (
        (C["blue"], C["blue"], None,
         "algebraic: admissible (overdetermined)"),
        ("#DCECF7", C["sky"], None,
         "algebraic: conditional — rank-3 design condition"),
        (INADMISSIBLE_FACE, C["vermillion"], None,
         "algebraic: free 3-coefficient fit structurally inadmissible "
         "(constrained arms only)"),
        (NA_FACE, NA_HATCH_EDGE, "////",
         "data support: prediction beyond anchor span — not data-supported "
         "(hatch overlays cell fill)"),
    )
    if reader_profile:
        compact_rows = (
            (C["blue"], C["blue"], None, "admissible"),
            ("#DCECF7", C["sky"], None, "conditional (rank-3)"),
            (INADMISSIBLE_FACE, C["vermillion"], None,
             "free fit inadmissible"),
            (NA_FACE, NA_HATCH_EDGE, "////",
             "beyond-span (unsupported)"),
        )
        # Store row positions by their visual lower edge.  The lower row uses
        # the same figure-space bottom as panel b's direction guide.
        positions = (
            (0.075, READER_FOOTER_VISUAL_BOTTOM
             + READER_KEY_ROW_SEPARATION),
            (0.270, READER_FOOTER_VISUAL_BOTTOM
             + READER_KEY_ROW_SEPARATION),
            (0.075, READER_FOOTER_VISUAL_BOTTOM),
            (0.270, READER_FOOTER_VISUAL_BOTTOM),
        )
        for (face, edge, hatch, label), (x, bottom) in zip(
                compact_rows, positions):
            chip = mpatches.Rectangle(
                (x, bottom), 0.016, READER_KEY_CHIP_HEIGHT,
                transform=fig.transFigure,
                facecolor=face, edgecolor=edge,
                linewidth=0.0 if hatch else 0.65, hatch=hatch,
                clip_on=False)
            fig.add_artist(chip)
            fig.text(x + 0.022, bottom, label, ha="left", va="bottom",
                     fontsize=5.5, color=C["ink"])
        return
    baselines = (0.245, 0.195, 0.145, 0.095)
    for y, (face, edge, hatch, label) in zip(baselines, key_rows):
        chip = mpatches.Rectangle(
            (0.075, y - 0.013), 0.014, 0.026, transform=fig.transFigure,
            facecolor=face, edgecolor=edge,
            linewidth=0.0 if hatch else 0.65, hatch=hatch, clip_on=False)
        fig.add_artist(chip)
        fig.text(0.094, y, label, ha="left", va="center", fontsize=5.2,
                 color=C["ink"])
    caveats = (
        "n = configuration groups (PEM + alkaline); 15 sources / "
        "14 conservative shared-provenance blocks.",
        "Retrospective supporting evidence; interpolation-only common "
        "support (in-span both arms).",
        "Intervals are descriptive group-resampling ranges.",
    )
    for y, line in zip(baselines[1:], caveats):
        fig.text(0.535, y, line, ha="left", va="center", fontsize=5.1,
                 color=C["grey"])


def _build_figure(
        admiss: pd.DataFrame, contrast: pd.DataFrame, audit: pd.DataFrame,
        *, reader_profile: bool = False):
    fig = make_figure(100.0)
    if reader_profile:
        gs = fig.add_gridspec(
            1, 2, left=0.060, right=0.885, top=0.94, bottom=0.22,
            width_ratios=(1.22, 1.18), wspace=0.38)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
    else:
        gs = fig.add_gridspec(
            1, 12, left=0.075, right=0.985, top=0.94,
            bottom=0.34, wspace=1.05)
        ax_a = fig.add_subplot(gs[0, 0:5])
        ax_b = fig.add_subplot(gs[0, 6:12])
    _draw_admissibility(ax_a, admiss, reader_profile=reader_profile)
    _draw_contrast(
        ax_b, contrast, audit, reader_profile=reader_profile)
    _footer_key(fig, reader_profile=reader_profile)
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build Main Figure 3")
    parser.add_argument(
        "--matched-rows", type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate13b_matched_support_rows.csv",
        help="Curve-level matched-support rows used to audit every contrast count",
    )
    parser.add_argument(
        "--unit-registry", type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv",
        help="Registry used for chemistry, source, shared-provenance-block and tier counts",
    )
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    matched_rows_path = args.matched_rows.resolve()
    unit_registry_path = args.unit_registry.resolve()
    admiss, contrast, matched, registry, paths = _load_inputs(
        input_root, matched_rows_path, unit_registry_path)
    audit, assertions = _validate(admiss, contrast, matched, registry)
    if args.check_only:
        print(f"{STEM}: ten regimes and five matched-support contrasts verified; "
              "nested-K reserved for Extended Data; no files written")
        return

    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    audit_export = audit.copy()
    audit_export["matched_support_rows_file"] = paths[2].relative_to(ROOT).as_posix()
    audit_export["metadata_registry_file"] = paths[3].relative_to(ROOT).as_posix()
    write_source_data([
        ("a", paths[0], admiss),
        ("b", paths[1], contrast),
        ("b exact cohort audit", paths[2], audit_export),
    ], source_data_path)
    fig = _build_figure(admiss, contrast, audit)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig, stem=STEM, output_dir=output_dir, source_inputs=paths,
        source_data_path=source_data_path, script_path=Path(__file__),
        assertions=assertions,
    )
    print("\n".join(f"{key}: {value}" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
