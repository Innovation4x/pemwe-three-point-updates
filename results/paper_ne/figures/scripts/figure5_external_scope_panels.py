"""Vector drawing primitives for Main Figure 5 panels a--c.

This module contains only the panels used by ``make_figure5_external_scope``.
It deliberately has no standalone figure generator or legacy timing panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.lines import Line2D

from figure_common import C, clean_axis, panel_label


SOURCE_LABELS = {
    "Brundiers_LUH_2025": "Brundiers",
    "Krammer_AIT_2026": "Krammer",
    "Tan_NatComm_2025": "Tan",
}
TIER_MARKERS = {"T1": "o", "T2": "D", "T3": "s", "T4": "^"}


def _bubble_size(n: int | float) -> float:
    """Marker area in points squared; deliberately sublinear in record count."""
    return 22.0 + 5.0 * float(n)


def draw_panel_a(ax, coverage: pd.DataFrame) -> None:
    panel_label(ax, "a", x=-0.14, y=1.04)

    plot = coverage.assign(T_C=coverage["T_K"] - 273.15)
    grouped = (
        plot.groupby(
            ["evidence_tier", "T_C", "P_display_bar"], as_index=False
        )
        .size()
        .rename(columns={"size": "n_records"})
    )
    occupancy = grouped.groupby(["T_C", "P_display_bar"]).size()
    # Display-only horizontal offsets keep tier-specific bubbles legible when
    # several evidence classes share the same temperature and pressure.
    # Undisturbed coordinates remain in the source-data export.
    tier_dodge = {"T1": -2.20, "T2": -0.70, "T3": 0.00, "T4": 2.20}
    for row in grouped.itertuples(index=False):
        co_located = int(
            occupancy.loc[(row.T_C, row.P_display_bar)]
        ) > 1
        x_plot = row.T_C + (
            tier_dodge[row.evidence_tier] if co_located else 0.0
        )
        ax.scatter(
            x_plot,
            row.P_display_bar,
            s=_bubble_size(row.n_records),
            marker=TIER_MARKERS[row.evidence_tier],
            facecolor=C["sky"],
            edgecolor=C["blue"],
            linewidth=0.9,
            zorder=3,
        )
        ax.annotate(
            f"{int(row.n_records)}",
            (x_plot, row.P_display_bar),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.3,
            color=C["ink"],
        )

    clean_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.75, 43)
    ax.set_yticks([1, 10, 30])
    ax.set_yticklabels(["1", "10", "30"])
    ax.set_ylabel("Nominal pressure (bar(a))")
    ax.set_xlabel("Temperature (°C)")
    ax.set_xlim(44, 86)
    ax.minorticks_off()

    tier_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=TIER_MARKERS[tier],
            markersize=4.2,
            markerfacecolor=C["white"],
            markeredgecolor=C["blue"],
            markeredgewidth=0.85,
            label=tier,
        )
        for tier in TIER_MARKERS
    ]
    ax.legend(
        handles=tier_handles,
        title="Evidence tier",
        ncol=2,
        loc="center left",
        bbox_to_anchor=(0.02, 0.47),
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.0,
        title_fontsize=5.8,
    )


def draw_panel_b(ax, external: pd.DataFrame) -> None:
    panel_label(ax, "b", x=-0.12, y=1.04)

    order = list(SOURCE_LABELS)
    y_positions = {
        source: float(len(order) - 1 - i) for i, source in enumerate(order)
    }
    for source in order:
        row = external.loc[external["source"].eq(source)].iloc[0]
        ridge = float(row["ridge_median"])
        free = float(row["comp_median"])
        delta = float(row["diff_median"])
        y = y_positions[source]

        # The categorical-axis dodge is uniform across sources. Numerical
        # x coordinates remain exact while near-coincident Tan medians stay
        # individually legible.
        y_ridge = y + 0.055
        y_free = y - 0.055
        ax.plot(
            [ridge, free],
            [y_ridge, y_free],
            color=C["light_grey"],
            linewidth=1.15,
            solid_capstyle="round",
            zorder=1,
        )
        ax.scatter(
            ridge,
            y_ridge,
            s=42,
            marker="o",
            facecolor=C["blue"],
            edgecolor=C["white"],
            linewidth=0.8,
            zorder=4,
        )
        ax.scatter(
            free,
            y_free,
            s=43,
            marker="s",
            facecolor=C["orange"],
            edgecolor=C["white"],
            linewidth=0.8,
            zorder=4,
        )
        ax.annotate(
            f"paired median Δ {delta:+.1f}",
            ((ridge + free) / 2.0, y_ridge),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.3,
            color=C["ink"],
        )

    clean_axis(ax)
    ax.set_xlim(0, 46)
    ax.set_xticks(np.arange(0, 46, 10))
    ax.set_xlabel("Group-median held-out RMSE (mV)")
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks([y_positions[source] for source in order])
    ax.set_yticklabels(
        [
            (
                f"{SOURCE_LABELS[source]}\n"
                f"(n={int(external.loc[external['source'].eq(source), 'n_groups'].iloc[0])})"
            )
            for source in order
        ]
    )
    for tick_label in ax.get_yticklabels():
        tick_label.set_multialignment("right")
        tick_label.set_linespacing(0.90)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.axvline(0, color=C["light_grey"], linewidth=0.65, zorder=0)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=5.1,
            markerfacecolor=C["blue"],
            markeredgecolor=C["white"],
            markeredgewidth=0.75,
            label="ridge residual",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            markersize=5.1,
            markerfacecolor=C["orange"],
            markeredgecolor=C["white"],
            markeredgewidth=0.75,
            label="free target-only fit",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
        borderaxespad=0.2,
    )


def draw_panel_c(ax, eligibility: pd.DataFrame) -> None:
    panel_label(ax, "c", x=-0.12, y=1.04)
    ax.set_axis_off()
    ax.add_patch(
        patches.FancyBboxPatch(
            (-0.02, -0.055),
            1.04,
            1.09,
            boxstyle="round,pad=0,rounding_size=0.012",
            transform=ax.transAxes,
            facecolor="none",
            edgecolor=C["light_grey"],
            linewidth=0.5,
            clip_on=False,
            zorder=-2,
        )
    )

    columns = [
        ("eligible_full_curve", "Full\ncurve"),
        ("eligible_window_restricted", "Window\nanchors"),
        ("eligible_full_anchor_window_test", "Window\nscore"),
        ("pressure_basis", "Pressure\nbasis"),
        ("geometry_as_reported", "Geometry\nmetadata"),
    ]
    x_positions = np.asarray([0.40, 0.535, 0.67, 0.81, 0.95])
    y_positions = np.linspace(0.72, 0.23, len(eligibility))

    for x, (_, label) in zip(x_positions, columns):
        ax.text(
            x,
            0.91,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5.5,
            fontweight="bold",
            color=C["ink"],
        )
    for y, row in zip(
        y_positions, eligibility.itertuples(index=False)
    ):
        ax.text(
            0.02,
            y,
            f"{row.source_label}  (n={row.n_curve_records})",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color=C["ink"],
        )
        for x, (column, _) in zip(x_positions, columns):
            value = getattr(row, column)
            if column.startswith("eligible_"):
                complete = int(value) == int(row.n_curve_records)
                label = f"{int(value)}/{int(row.n_curve_records)}"
            elif column == "pressure_basis":
                label = {
                    "direct": "dir.",
                    "source": "src.",
                    "inferred": "inf.",
                }[str(value)]
                complete = str(value) != "inferred"
            else:
                complete = bool(value)
                label = "yes" if complete else "NR"
            if column == "pressure_basis" and str(value) == "source":
                face, edge = C["blue"], C["blue"]
            elif column == "pressure_basis" and str(value) == "inferred":
                face, edge = C["white"], C["orange"]
            else:
                face = C["teal"] if complete else C["white"]
                edge = C["teal"] if complete else C["vermillion"]
            ax.scatter(
                x,
                y,
                transform=ax.transAxes,
                s=98,
                marker="o",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.0,
                zorder=2,
            )
            ax.text(
                x,
                y,
                label,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=5.0,
                color=(C["white"] if face != C["white"] else edge),
                fontweight="bold",
                zorder=3,
            )
    for y in np.linspace(0.475, 0.965, 3):
        ax.plot(
            [0.0, 0.98],
            [y, y],
            transform=ax.transAxes,
            color=C["pale_grey"],
            linewidth=0.6,
            zorder=0,
        )
    ax.text(
        0.02,
        0.02,
        r"n = curve records. Pressure basis: dir., direct source; src., source"
        "\n"
        r"SI/cited rig; inf., methods inference. Window: $J \geq 0.1$ A cm$^{-2}$.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.1,
        color=C["grey"],
        fontstyle="italic",
    )
