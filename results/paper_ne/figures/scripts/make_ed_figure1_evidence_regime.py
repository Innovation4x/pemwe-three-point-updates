"""Build Extended Data Figure 1: regime-resolved descriptive evidence map.

Each estimator/region contrast is drawn in its own forest axis.  The figure
therefore never manufactures a pooled effect across K, estimator, chemistry or
prediction region.  Candidate-subset support loss is also kept distinct from
pair-row availability; in particular, the structurally inadmissible free
three-coefficient K=2 arm is excluded from the attrition denominator.
"""
from __future__ import annotations

import re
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
    panel_title,
    require_finite,
    save_bundle,
    write_source_data,
)


STEM = "ED_Figure1_evidence_regime"
STRATA = (
    "T1_primary_dev_PEM",
    "T2_NREL_stack",
    "T3_external_PEM",
    "T4_field_PEM",
    "AllPEM_T1T2T3T4",
    "T5alk_alkaline",
    "T5_broad_mixed",
)
REGIMES = (
    "fewshot_K2",
    "fewshot_K3",
    "fewshot_K4",
    "extrap_paper",
    "zeroshot",
)
STRATUM_STYLE = {
    "T1_primary_dev_PEM": {
        "short": "T1 primary · PEM", "tier": "T1", "chemistry": "PEM",
        "role": "focal descriptive stratum",
    },
    "T2_NREL_stack": {
        "short": "T2 stack · PEM", "tier": "T2", "chemistry": "PEM",
        "role": "retrospective/supporting stratum",
    },
    "T3_external_PEM": {
        "short": "T3 external · PEM", "tier": "T3", "chemistry": "PEM",
        "role": "retrospective/supporting stratum",
    },
    "T4_field_PEM": {
        "short": "T4 lab-profile · PEM", "tier": "T4", "chemistry": "PEM",
        "role": "retrospective/supporting stratum",
    },
    "AllPEM_T1T2T3T4": {
        "short": "All PEM", "tier": "T1–T4", "chemistry": "PEM",
        "role": "retrospective composite (overlaps T1–T4)",
    },
    "T5alk_alkaline": {
        "short": "Alkaline", "tier": "T4b + T5-alk", "chemistry": "alkaline",
        "role": "retrospective/supporting stratum",
    },
    "T5_broad_mixed": {
        "short": "Broad mixed", "tier": "T1–T5-alk", "chemistry": "PEM + alkaline",
        "role": "retrospective composite (overlapping)",
    },
}
REGIME_STYLE = {
    "fewshot_K2": {
        "title": "$K=2$ interpolation",
        "contrast": "fixed-slope constrained − ridge",
        "xlim": (-38.0, 75.0), "ticks": (-25, 0, 25, 50, 75),
    },
    "fewshot_K3": {
        "title": "$K=3$ interpolation",
        "contrast": "free target-only fit − ridge",
        "xlim": (-35.0, 7.0), "ticks": (-30, -20, -10, 0),
    },
    "fewshot_K4": {
        "title": "$K=4$ interpolation",
        "contrast": "free target-only fit − ridge",
        "xlim": (-27.0, 7.0), "ticks": (-20, -10, 0),
    },
    "extrap_paper": {
        "title": "Low-current extrapolation",
        "contrast": "fixed-slope constrained − ridge",
        "xlim": (-180.0, 1700.0), "ticks": (-100, 0, 100, 1000),
        "scale": "symlog",
    },
    "zeroshot": {
        "title": "Zero-shot",
        "contrast": "source-pooled line − registered reference",
        "xlim": (-8.0, 122.0), "ticks": (0, 40, 80, 120),
    },
}
TIER_MAP = {
    "T1_primary_dev_PEM": ("T1",),
    "T2_NREL_stack": ("T2",),
    "T3_external_PEM": ("T3",),
    "T4_field_PEM": ("T4",),
    "AllPEM_T1T2T3T4": ("T1", "T2", "T3", "T4"),
    "T5alk_alkaline": ("T4b", "T5-alkaline"),
    "T5_broad_mixed": ("T1", "T2", "T3", "T4", "T4b", "T5-alkaline"),
}
FAMILY_ORDER = ("K2_span_vs_random", "K3_span_vs_random", "K4_span_vs_random")
FAMILY_SHORT = {
    "K2_span_vs_random": "$K=2$",
    "K3_span_vs_random": "$K=3$",
    "K4_span_vs_random": "$K=4$",
}


def _read(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    return frame


def _parse_interval(value: object) -> tuple[float, float]:
    if pd.isna(value) or not str(value).strip():
        return np.nan, np.nan
    match = re.fullmatch(
        r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]",
        str(value).strip(),
    )
    if not match:
        raise ValueError(f"Malformed descriptive interval: {value!r}")
    lo, hi = (float(item) for item in match.groups())
    if lo > hi:
        raise ValueError(f"Reversed descriptive interval: {value!r}")
    return lo, hi


def _load_inputs(table_path: Path, attrition_path: Path,
                 admissibility_path: Path, registry_path: Path):
    effects = _read(table_path, {
        "stratum", "regime", "comparator", "n_groups", "n_sources",
        "n_shared_provenance_blocks", "ridge_median_mV", "comp_median_mV",
        "diff_median_mV", "descriptive_group_resampling_interval_mV",
        "inference_label", "comparator_arm", "p_value_policy",
        "interval_policy",
    })
    attrition = _read(attrition_path, {
        "family", "candidate_subsets", "support_eligible_ge2pts",
        "pair_rows_written", "pair_rows_finite", "note",
    })
    admissibility = _read(admissibility_path, {
        "regime", "K", "placement", "prediction_region",
        "free_update_dimension", "anchors_required_for_free_fit",
        "added_constraint", "source_information", "algebraic_status",
    })
    registry = _read(registry_path, {
        "curve_group", "source_id", "shared_provenance_block_id", "chemistry",
        "evidence_tier",
    })
    return effects, attrition, admissibility, registry, (
        table_path, attrition_path, admissibility_path, registry_path,
    )


def _registry_scope(registry: pd.DataFrame) -> pd.DataFrame:
    groups = registry[[
        "curve_group", "source_id", "shared_provenance_block_id", "chemistry",
        "evidence_tier",
    ]].drop_duplicates("curve_group")
    rows = []
    for stratum in STRATA:
        cell = groups.loc[groups["evidence_tier"].isin(TIER_MAP[stratum])]
        chemistry_counts = cell["chemistry"].value_counts().sort_index()
        rows.append({
            "stratum": stratum,
            "evidence_tier_scope": STRATUM_STYLE[stratum]["tier"],
            "chemistry_scope": STRATUM_STYLE[stratum]["chemistry"],
            "registry_group_count": int(cell["curve_group"].nunique()),
            "registry_source_count": int(cell["source_id"].nunique()),
            "registry_shared_provenance_block_count": int(
                cell["shared_provenance_block_id"].nunique()
            ),
            "registry_chemistry_group_counts": "; ".join(
                f"{name}={int(value)}" for name, value in chemistry_counts.items()),
            "registered_tiers_included": "; ".join(TIER_MAP[stratum]),
        })
    return pd.DataFrame(rows)


def _validate(effects: pd.DataFrame, attrition: pd.DataFrame,
              admissibility: pd.DataFrame, registry: pd.DataFrame):
    effects = effects.copy()
    if effects.duplicated(["stratum", "regime"]).any():
        raise AssertionError("Duplicate stratum×regime cells in ED Table 1")
    if set(effects["stratum"]) != set(STRATA):
        raise AssertionError("ED Table 1 stratum set changed")
    if set(effects["regime"]) != set(REGIMES):
        raise AssertionError("ED Table 1 regime set changed")
    expected_cells = {(s, r) for s in STRATA for r in REGIMES}
    observed_cells = set(zip(effects["stratum"], effects["regime"]))
    if observed_cells != expected_cells:
        raise AssertionError("ED Table 1 is not the complete 7×5 regime grid")
    require_finite(effects, (
        "n_groups", "n_sources", "n_shared_provenance_blocks",
        "ridge_median_mV",
        "comp_median_mV", "diff_median_mV"), label="ED Table 1 effects")
    for col in ("n_groups", "n_sources", "n_shared_provenance_blocks"):
        effects[col] = pd.to_numeric(effects[col], errors="raise").astype(int)
        if (effects[col] < 1).any():
            raise AssertionError(f"Non-positive count in {col}")
    if (effects["n_sources"] > effects["n_groups"]).any():
        raise AssertionError("Sources exceed groups in ED Table 1")
    if (effects["n_shared_provenance_blocks"] > effects["n_groups"]).any():
        raise AssertionError(
            "Shared-provenance blocks exceed groups in ED Table 1"
        )

    parsed = effects["descriptive_group_resampling_interval_mV"].map(
        _parse_interval)
    effects["interval_lo_mV"] = [item[0] for item in parsed]
    effects["interval_hi_mV"] = [item[1] for item in parsed]
    has_interval = effects["interval_lo_mV"].notna()
    if not (has_interval == effects["interval_hi_mV"].notna()).all():
        raise AssertionError("One-sided missing interval endpoint")
    if not (has_interval == effects["n_groups"].ge(3)).all():
        raise AssertionError("Interval availability no longer follows n_groups>=3")
    inside = (
        effects.loc[has_interval, "interval_lo_mV"]
        <= effects.loc[has_interval, "diff_median_mV"]
    ) & (
        effects.loc[has_interval, "diff_median_mV"]
        <= effects.loc[has_interval, "interval_hi_mV"]
    )
    if not inside.all():
        raise AssertionError("Point estimate lies outside its descriptive interval")

    expected_arm_phrases = {
        "fewshot_K2": "free 3-coef not identifiable",
        "fewshot_K3": "free target-only Tafel-ohmic fit",
        "fewshot_K4": "free target-only Tafel-ohmic fit",
        "extrap_paper": "reduced fixed-slope two-point fit (constrained arm)",
        "zeroshot": "source-pooled Tafel line (source-model baseline)",
    }
    if not effects["comparator"].eq(effects["comparator_arm"]).all():
        raise AssertionError("Comparator and comparator_arm diverge")
    for regime, phrase in expected_arm_phrases.items():
        values = effects.loc[effects["regime"].eq(regime), "comparator"]
        if len(values.unique()) != 1 or phrase not in str(values.iloc[0]):
            raise AssertionError(f"Estimator contract changed for {regime}")
    if not effects["inference_label"].str.contains(
            "group-level, conditional", regex=False).all():
        raise AssertionError("Inference labels are not conditional group-level labels")
    if not effects["inference_label"].str.contains(
            "DESCRIPTIVE|not a source-population inference", regex=True).all():
        raise AssertionError("A cell is no longer explicitly descriptive")
    if not effects["interval_policy"].str.contains(
            "NOT an inferential statement", regex=False).all():
        raise AssertionError("Interval policy lost its non-inferential label")
    if not effects["interval_policy"].str.contains(
            "NOT multiplicity-adjusted", regex=False).all():
        raise AssertionError("Interval multiplicity policy changed")
    if not effects["p_value_policy"].str.contains(
            "effect-only descriptive table", regex=False).all():
        raise AssertionError("Unexpected P-value policy in ED Table 1")

    scope = _registry_scope(registry)
    scope_idx = scope.set_index("stratum")
    for stratum in STRATA:
        cell = effects.loc[effects["stratum"].eq(stratum)]
        reg = scope_idx.loc[stratum]
        if int(cell["n_groups"].max()) != int(reg["registry_group_count"]):
            raise AssertionError(f"Registry group scope changed for {stratum}")
        if int(cell["n_sources"].max()) != int(reg["registry_source_count"]):
            raise AssertionError(f"Registry source scope changed for {stratum}")
        if int(cell["n_shared_provenance_blocks"].max()) != int(
            reg["registry_shared_provenance_block_count"]
        ):
            raise AssertionError(
                f"Registry shared-provenance scope changed for {stratum}"
            )
        if (cell["n_groups"] > int(reg["registry_group_count"])).any():
            raise AssertionError(f"Regime count exceeds registry scope for {stratum}")
        effects.loc[cell.index, "evidence_tier_scope"] = STRATUM_STYLE[stratum]["tier"]
        effects.loc[cell.index, "chemistry_scope"] = STRATUM_STYLE[stratum]["chemistry"]
        effects.loc[cell.index, "evidential_role"] = STRATUM_STYLE[stratum]["role"]
        effects.loc[cell.index, "display_stratum"] = STRATUM_STYLE[stratum]["short"]
    effects["effect_definition"] = (
        "median paired group ΔRMSE = comparator minus registered reference; "
        "negative favours comparator")
    effects["pooling_policy"] = (
        "no pooling across estimator, K, prediction region or stratum; chemistry "
        "is separate except in the explicitly registered broad-mixed stratum")
    broad = effects["stratum"].eq("T5_broad_mixed")
    if not effects.loc[broad, "chemistry_scope"].eq("PEM + alkaline").all():
        raise AssertionError("Registered broad-mixed chemistry scope changed")
    if effects.loc[~broad, "chemistry_scope"].str.contains("+", regex=False).any():
        raise AssertionError("Chemistry pooling escaped the registered broad-mixed stratum")

    attrition = attrition.copy()
    if attrition.duplicated("family").any() or set(attrition["family"]) != set(FAMILY_ORDER):
        raise AssertionError("Matched-support family set changed")
    for col in ("candidate_subsets", "support_eligible_ge2pts",
                "pair_rows_written", "pair_rows_finite"):
        attrition[col] = pd.to_numeric(attrition[col], errors="raise").astype(int)
        if (attrition[col] < 0).any():
            raise AssertionError(f"Negative attrition count in {col}")
    attrition = attrition.set_index("family").loc[list(FAMILY_ORDER)].reset_index()
    if (attrition["support_eligible_ge2pts"] > attrition["candidate_subsets"]).any():
        raise AssertionError("Support-eligible subsets exceed candidate subsets")
    if not (attrition["pair_rows_written"]
            == 6 * attrition["support_eligible_ge2pts"]).all():
        raise AssertionError("Pair ledger is no longer six rows per eligible subset")
    if (attrition["pair_rows_finite"] > attrition["pair_rows_written"]).any():
        raise AssertionError("Finite pair rows exceed written pair rows")
    if not attrition["note"].str.contains(
            "support-ineligible", regex=False).all():
        raise AssertionError("Support-loss provenance changed")

    k2_contract = admissibility.loc[admissibility["regime"].eq("fewshot_K2_span")]
    if len(k2_contract) != 1:
        raise AssertionError("Missing or duplicate K2 admissibility contract")
    k2_contract = k2_contract.iloc[0]
    if "NOT identifiable" not in str(k2_contract["free_update_dimension"]):
        raise AssertionError("Free-fit K2 is no longer registered as unidentifiable")
    if "required" not in str(k2_contract["added_constraint"]).lower():
        raise AssertionError("K2 added-constraint requirement disappeared")
    k2_idx = attrition.index[attrition["family"].eq("K2_span_vs_random")][0]
    structural_k2 = int(attrition.loc[k2_idx, "support_eligible_ge2pts"])
    evaluable_k2 = int(attrition.loc[k2_idx, "pair_rows_written"] - structural_k2)
    if evaluable_k2 != int(attrition.loc[k2_idx, "pair_rows_finite"]):
        raise AssertionError("K2 finite/evaluable equality changed")
    attrition["support_eligible_pct"] = (
        100 * attrition["support_eligible_ge2pts"]
        / attrition["candidate_subsets"])
    attrition["K2_free_fit_structural_rows_excluded"] = 0
    attrition.loc[k2_idx, "K2_free_fit_structural_rows_excluded"] = structural_k2
    attrition["pair_row_display_denominator"] = attrition["pair_rows_written"]
    attrition.loc[k2_idx, "pair_row_display_denominator"] = evaluable_k2
    attrition["finite_pair_pct_on_display_denominator"] = (
        100 * attrition["pair_rows_finite"]
        / attrition["pair_row_display_denominator"])
    attrition["unit_policy"] = (
        "candidate/support counts are subset-level; written/finite counts are "
        "estimator-pair-row-level and are not pooled with subset counts")
    attrition["K2_structural_policy"] = (
        "one free-fit row per K2 support-eligible subset is structurally "
        "inadmissible and excluded before attrition")

    contract_regimes = (
        "zeroshot", "fewshot_K2_span", "fewshot_K3_span",
        "fewshot_K4_span", "extrap_low2",
    )
    contract = admissibility.loc[
        admissibility["regime"].isin(contract_regimes)].copy()
    if set(contract["regime"]) != set(contract_regimes):
        raise AssertionError("A displayed regime lacks an admissibility contract")

    assertions = {
        "regime_resolved_effect_cells": 35,
        "strata": 7,
        "regimes": 5,
        "effect_definition": (
            "median paired group difference, comparator minus registered reference"),
        "negative_difference_favours_comparator": True,
        "cross_estimator_or_region_pooling": False,
        "registered_broad_mixed_chemistry_exception": True,
        "focal_T1_cells": 5,
        "retrospective_or_supporting_cells": 30,
        "descriptive_interval_cells": int(has_interval.sum()),
        "point_only_cells_fewer_than_3_groups": int((~has_interval).sum()),
        "inferential_CI_or_P_values_drawn": False,
        "interval_interpretation": (
            "2.5--97.5 percentile group-resampling interval; descriptive, "
            "conditional on recorded groups, not multiplicity-adjusted"),
        "free_fit_K2_numeric_effect_drawn": False,
        "K2_free_fit_structural_pair_rows_excluded_from_attrition": structural_k2,
        "K2_pair_rows_evaluable_after_structural_exclusion": evaluable_k2,
        "K2_pair_rows_finite": int(attrition.loc[k2_idx, "pair_rows_finite"]),
        "K2_finite_fraction_after_structural_exclusion": 1.0,
        "subset_and_pair_row_units_kept_separate": True,
        "registry_scope_bound_to_all_effect_cells": True,
        "shared_provenance_blocks_are_descriptive_sensitivity_partitions": True,
        "physical_measurement_laboratory_count_or_loo_reported": False,
    }
    return effects, attrition, contract, scope, assertions


def _draw_forest(ax, effects: pd.DataFrame, regime: str, letter: str,
                 show_ylabels: bool) -> None:
    clean_axis(ax)
    style = REGIME_STYLE[regime]
    panel_label(ax, letter, x=-0.16 if show_ylabels else -0.09, y=1.075)
    panel_title(ax, style["title"])
    ax.text(0.0, 1.005, style["contrast"], transform=ax.transAxes,
            ha="left", va="top", fontsize=5.2, color=C["grey"])
    rows = effects.loc[effects["regime"].eq(regime)].set_index("stratum")
    y_by_stratum = {name: len(STRATA) - 1 - i for i, name in enumerate(STRATA)}
    ax.axhspan(y_by_stratum["T1_primary_dev_PEM"] - 0.42,
               y_by_stratum["T1_primary_dev_PEM"] + 0.42,
               facecolor="#EAF3F9", edgecolor="none", zorder=0)
    ax.axvline(0, color=C["ink"], lw=0.7, ls=(0, (2.0, 1.8)), zorder=1)
    for stratum in STRATA:
        row = rows.loc[stratum]
        y = y_by_stratum[stratum]
        value = float(row["diff_median_mV"])
        focal = stratum == "T1_primary_dev_PEM"
        colour = C["blue"] if focal else C["grey"]
        marker = "D" if focal else "o"
        lo = float(row["interval_lo_mV"])
        hi = float(row["interval_hi_mV"])
        if np.isfinite(lo) and np.isfinite(hi):
            ax.errorbar(
                value, y, xerr=np.asarray([[value - lo], [hi - value]]),
                fmt=marker, ms=4.2 if focal else 3.7,
                mfc=colour if focal else C["white"], mec=colour, mew=0.8,
                ecolor=colour, elinewidth=0.85, capsize=1.8, capthick=0.75,
                zorder=3,
            )
        else:
            ax.plot(value, y, marker=marker, ms=4.2 if focal else 3.7,
                    mfc=colour if focal else C["white"], mec=colour, mew=0.8,
                    ls="none", zorder=3)
            ax.text(value, y + 0.28, "point only", ha="center", va="bottom",
                    fontsize=5.0, color=C["grey"], clip_on=True)
    if style.get("scale") == "symlog":
        ax.set_xscale("symlog", linthresh=50.0, linscale=0.8, base=10)
    ax.set_xlim(*style["xlim"])
    ax.set_xticks(style["ticks"])
    ax.set_ylim(-0.55, len(STRATA) - 0.45)
    ax.set_yticks([y_by_stratum[name] for name in STRATA])
    if show_ylabels:
        ax.set_yticklabels([STRATUM_STYLE[name]["short"] for name in STRATA])
        ax.tick_params(axis="y", pad=2.0)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    xlabel = "Median paired ΔRMSE (mV)"
    if style.get("scale") == "symlog":
        xlabel = "Median paired ΔRMSE (mV, symlog)"
    ax.set_xlabel(xlabel, labelpad=2.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.5)


def _draw_attrition(ax, attrition: pd.DataFrame) -> None:
    """Two support accountings as paired progress bars: subset support (support-
    eligible / candidate subsets) and the pair-row ledger (finite / written rows).
    Bar fill encodes the fraction; the fraction above each bar keeps it auditable.
    Definitions and the K=2 structural-exclusion note live in the caption."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    panel_label(ax, "f", x=-0.055, y=1.055)

    # Thin rounded outline enclosing the graph area (matches the Figure 3 frame),
    # padded symmetrically around the content (K labels at 0.0 → bars to ~0.875).
    ax.add_patch(FancyBboxPatch(
        (-0.04, 0.05), 0.955, 0.92, boxstyle="round,pad=0,rounding_size=0.02",
        transform=ax.transAxes, facecolor="none", edgecolor="#CACACA",
        linewidth=0.5, clip_on=False, zorder=-5))

    sub_x0, pair_x0, bar_w, bar_h = 0.115, 0.560, 0.315, 0.048
    ax.text(sub_x0, 0.86, "subset support", transform=ax.transAxes,
            fontsize=5.4, fontweight="bold", color=C["ink"], va="center")
    ax.text(pair_x0, 0.86, "pair-row ledger", transform=ax.transAxes,
            fontsize=5.4, fontweight="bold", color=C["ink"], va="center")

    def _bar(x0, y, frac, label):
        ax.add_patch(Rectangle((x0, y - bar_h / 2), bar_w, bar_h,
                               transform=ax.transAxes, facecolor=C["pale_grey"],
                               edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((x0, y - bar_h / 2), bar_w * frac, bar_h,
                               transform=ax.transAxes, facecolor=C["teal"],
                               edgecolor="none", zorder=2))
        ax.text(x0, y + 0.078, label, transform=ax.transAxes, ha="left",
                va="center", fontsize=5.0, color=C["ink"], zorder=3)

    for y, (_, row) in zip((0.61, 0.40, 0.19), attrition.iterrows()):
        candidate = int(row["candidate_subsets"])
        eligible = int(row["support_eligible_ge2pts"])
        finite = int(row["pair_rows_finite"])
        denominator = int(row["pair_row_display_denominator"])
        ax.text(0.0, y, FAMILY_SHORT[row["family"]], transform=ax.transAxes,
                ha="left", va="center", fontsize=5.7, fontweight="bold")
        _bar(sub_x0, y, eligible / candidate, f"{eligible} / {candidate}")
        _bar(pair_x0, y, finite / denominator, f"{finite:,} / {denominator:,}")


def _draw_ledger(ax, effects: pd.DataFrame) -> None:
    """Evidence base as a data-bar matrix: bar length encodes the number of curve
    groups (shared scale); the label carries the exact groups / sources / shared-
    provenance-block triple. Bars are coloured by chemistry (T1 focal in blue) and
    the extrapolation regime is shaded to show its reduced support."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "g", x=-0.014, y=1.025)

    regime_disp = {
        "fewshot_K2": "K = 2",
        "fewshot_K3": "K = 3",
        "fewshot_K4": "K = 4",
        "extrap_paper": "Extrapolation",
        "zeroshot": "Zero-shot",
    }
    stratum_color = {
        "T1_primary_dev_PEM": C["blue"],
        "T2_NREL_stack": C["teal"],
        "T3_external_PEM": C["teal"],
        "T4_field_PEM": C["teal"],
        "AllPEM_T1T2T3T4": C["teal"],
        "T5alk_alkaline": C["orange"],
        "T5_broad_mixed": C["grey"],
    }

    matrix_x0 = 0.185
    matrix_x1 = 0.998
    n_reg = len(REGIMES)
    col_w = (matrix_x1 - matrix_x0) / n_reg
    header_y = 0.905
    rule_y = header_y - 0.030
    row_top = rule_y - 0.012
    row_h = 0.095
    bar_h = 0.034
    max_groups = 76.0
    col_pad = 0.012
    bar_max_w = 0.058
    extrap_j = list(REGIMES).index("extrap_paper")
    y_bot = row_top - len(STRATA) * row_h

    # Thin grey separators between the stratum labels (kept outside, y-label style
    # like panels a/d) and each regime column.
    for j in range(n_reg):
        sx = matrix_x0 + j * col_w
        ax.plot([sx, sx], [y_bot, rule_y], color=C["light_grey"], lw=0.5,
                zorder=0.3)

    # "Few-shot interpolation" group header — same weight/size as the column
    # headers, set above its bracket so the two never touch.
    k_x0, k_x1 = matrix_x0 + 0.010, matrix_x0 + 3 * col_w - 0.010
    ax.text((k_x0 + k_x1) / 2, 0.985, "Few-shot interpolation", ha="center",
            va="center", fontsize=5.3, fontweight="bold", color=C["ink"])
    ax.plot([k_x0, k_x0, k_x1, k_x1], [0.945, 0.957, 0.957, 0.945],
            color=C["grey"], lw=0.55, clip_on=False)

    # Regime column headers (no "Stratum" header — the stratum column is outside).
    for j, regime in enumerate(REGIMES):
        cx = matrix_x0 + j * col_w
        ax.text(cx + col_w / 2, header_y, regime_disp[regime], ha="center",
                va="center", fontsize=5.3, fontweight="bold", color=C["ink"])
    ax.plot([0.0, matrix_x1], [rule_y, rule_y], color=C["ink"], lw=0.7)

    indexed = effects.set_index(["stratum", "regime"])
    for i, stratum in enumerate(STRATA):
        y_c = row_top - i * row_h - row_h / 2
        color = stratum_color[stratum]
        is_t1 = i == 0
        if is_t1:
            ax.add_patch(Rectangle((0.0, y_c - row_h / 2), matrix_x1, row_h,
                                   facecolor="#EAF3F9", edgecolor="none", zorder=0))
        elif i % 2 == 1:
            ax.add_patch(Rectangle((0.0, y_c - row_h / 2), matrix_x1, row_h,
                                   facecolor=C["pale_grey"], edgecolor="none",
                                   alpha=0.45, zorder=0))
        # Left stratum label (single line; the name already carries tier and
        # chemistry, and composite tier ranges are given in the caption).
        ax.text(0.0, y_c, STRATUM_STYLE[stratum]["short"], ha="left",
                va="center", fontsize=5.2, fontweight="bold" if is_t1 else "normal",
                color=color if is_t1 else C["ink"])
        for j, regime in enumerate(REGIMES):
            row = indexed.loc[(stratum, regime)]
            g = int(row["n_groups"])
            s = int(row["n_sources"])
            b = int(row["n_shared_provenance_blocks"])
            cx = matrix_x0 + j * col_w
            bar_x0 = cx + col_pad
            # Track then value bar (shared groups scale).
            ax.add_patch(Rectangle(
                (bar_x0, y_c - bar_h / 2), bar_max_w, bar_h,
                facecolor=color, edgecolor="none", alpha=0.15, zorder=1))
            w = max(0.0045, (g / max_groups) * bar_max_w)
            ax.add_patch(Rectangle(
                (bar_x0, y_c - bar_h / 2), w, bar_h,
                facecolor=color, edgecolor="none", alpha=0.95, zorder=2))
            # Exact groups · sources · shared-provenance-blocks triple.
            ax.text(cx + col_w - col_pad, y_c, f"{g} · {s} · {b}",
                    ha="right", va="center", fontsize=5.1,
                    fontweight="bold" if is_t1 else "normal", color=C["ink"],
                    zorder=4)
    # Extrapolation reduced-support tint — drawn after the row bands (zorder 0)
    # so it tints every row uniformly, but beneath the bars (zorder 1–2) and the
    # triple labels (zorder 4).
    ex_x0 = matrix_x0 + extrap_j * col_w
    ax.add_patch(Rectangle((ex_x0, y_bot), col_w, header_y + 0.052 - y_bot,
                           facecolor=C["light_grey"], edgecolor="none",
                           alpha=0.45, zorder=0.6))
    ax.plot([0.0, matrix_x1], [y_bot, y_bot], color=C["ink"], lw=0.7)

    # Colour key: bar colour marks the focal stratum and chemistry.
    key_y = y_bot - 0.050
    kx = 0.0
    for col, lab in ((C["blue"], "T1 focal"), (C["teal"], "PEM"),
                     (C["orange"], "alkaline"), (C["grey"], "mixed")):
        ax.add_patch(Rectangle((kx, key_y - 0.014), 0.015, 0.028,
                               facecolor=col, edgecolor="none"))
        ax.text(kx + 0.020, key_y, lab, ha="left", va="center", fontsize=5.0,
                color=C["ink"])
        kx += 0.020 + 0.0088 * len(lab) + 0.024


def _build_figure(effects: pd.DataFrame, attrition: pd.DataFrame):
    fig = make_figure(168.0)
    gs = fig.add_gridspec(
        3, 12, left=0.145, right=0.985, top=0.935, bottom=0.055,
        height_ratios=(1.0, 1.0, 0.82), hspace=0.50, wspace=0.95,
    )
    top = [fig.add_subplot(gs[0, i * 4:(i + 1) * 4]) for i in range(3)]
    bottom = [fig.add_subplot(gs[1, i * 4:(i + 1) * 4]) for i in range(3)]
    for ax, regime, letter, show_ylabels in zip(
            top, REGIMES[:3], "abc", (True, False, False)):
        _draw_forest(ax, effects, regime, letter, show_ylabels)
    for ax, regime, letter, show_ylabels in zip(
            bottom[:2], REGIMES[3:], "de", (True, False)):
        _draw_forest(ax, effects, regime, letter, show_ylabels)
    _draw_attrition(bottom[2], attrition)
    ledger = fig.add_subplot(gs[2, :])
    _draw_ledger(ledger, effects)
    handles = [
        Line2D([], [], marker="D", ls="none", ms=4.0, mfc=C["blue"],
               mec=C["blue"], label="T1 focal descriptive stratum"),
        Line2D([], [], marker="o", ls="none", ms=3.7, mfc=C["white"],
               mec=C["grey"], label="retrospective/supporting stratum"),
        Line2D([], [], color=C["grey"], marker="o", mfc=C["white"],
               mec=C["grey"], lw=0.85,
               label="median paired difference + descriptive interval"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.997),
               ncol=3, frameon=False, fontsize=5.2, handlelength=1.7,
               columnspacing=1.35, handletextpad=0.45)
    return fig


def main() -> None:
    parser = common_parser(__doc__ or "Build regime-resolved ED evidence map")
    parser.add_argument(
        "--table", type=Path,
        default=ROOT / "analysis" / "tables"
        / "ED_table1_regime_resolved.csv")
    parser.add_argument(
        "--attrition", type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate13_attrition_flow.csv")
    parser.add_argument(
        "--admissibility", type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate13_admissibility_matrix.csv")
    parser.add_argument(
        "--registry", type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv")
    args = parser.parse_args()
    paths = tuple(path.resolve() for path in (
        args.table, args.attrition, args.admissibility, args.registry))
    effects, attrition, admissibility, registry, input_paths = _load_inputs(*paths)
    effects, attrition, contract, scope, assertions = _validate(
        effects, attrition, admissibility, registry)
    if args.check_only:
        print(
            f"{STEM}: 35 separate descriptive effect cells, 3 attrition "
            "families and K2 structural exclusion verified; no files written")
        return

    output_dir = args.output_dir.resolve()
    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    effect_export = effects.copy()
    effect_export["artwork_panel"] = effect_export["regime"].map({
        "fewshot_K2": "a", "fewshot_K3": "b", "fewshot_K4": "c",
        "extrap_paper": "d", "zeroshot": "e",
    })
    attrition_export = attrition.copy()
    attrition_export["artwork_panel"] = "f"
    scope_export = scope.copy()
    scope_export["artwork_panel"] = "g"
    contract_export = contract.copy()
    contract_export["artwork_panel"] = contract_export["regime"].map({
        "fewshot_K2_span": "a/f", "fewshot_K3_span": "b/f",
        "fewshot_K4_span": "c/f", "extrap_low2": "d", "zeroshot": "e",
    })
    write_source_data([
        ("a--e regime-resolved effects; g exact n ledger", input_paths[0],
         effect_export),
        ("f matched-support accounting", input_paths[1], attrition_export),
        ("a--f estimator/region admissibility contract", input_paths[2],
         contract_export),
        ("g registered evidence/chemistry scope", input_paths[3], scope_export),
    ], source_data_path)
    fig = _build_figure(effects, attrition)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig, stem=STEM, output_dir=output_dir, source_inputs=input_paths,
        source_data_path=source_data_path, script_path=Path(__file__),
        assertions=assertions,
    )
    print("\n".join(f"{key}: {value}" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
