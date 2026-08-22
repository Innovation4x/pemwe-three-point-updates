"""Generate the canonical Supplementary Figure S4 only.

The shared SI module supplies the base ``fig_s4`` definition, whereas its
command-line entry point owns S1, S2 and S5.  This isolated entry point calls
only S4 and refines the completed Matplotlib figure immediately before export,
so no other SI figure can be overwritten.  The shared module is recorded as
an explicit manifest input.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.lines as mlines
from matplotlib.patches import FancyBboxPatch

import make_si_figures as _base


BASE_SCRIPT = Path(_base.__file__).resolve()
THIS_SCRIPT = Path(__file__).resolve()
_ORIGINAL_SAVE_BUNDLE = _base.fc.save_bundle


def _axis_with_xlabel(fig, needle: str):
    matches = [ax for ax in fig.axes if needle in ax.get_xlabel()]
    if len(matches) != 1:
        raise RuntimeError(
            f"S4 axis contract changed for {needle!r}: {len(matches)} matches")
    return matches[0]


def _group_rail(ax, group_codes, boundaries, *, code_x, divider_start,
                code_colour="#333333"):
    """Separate group identity from data rows without altering row order."""
    code_artists = [t for t in ax.texts if t.get_text() in group_codes]
    if sorted(t.get_text() for t in code_artists) != sorted(group_codes):
        raise RuntimeError("S4 group-label contract changed")
    for artist in code_artists:
        _, y = artist.get_position()
        artist.set_position((code_x, y))
        artist.set_rotation(0)
        artist.set_ha("center")
        artist.set_va("center")
        artist.set_fontweight("semibold")
        artist.set_color(code_colour)
        artist.set_bbox({
            "boxstyle": "round,pad=0.12",
            "facecolor": "#F5F7F8",
            "edgecolor": "none",
            "alpha": 1.0,
        })
    trans = ax.get_yaxis_transform()
    for y in boundaries:
        ax.plot(
            [divider_start, -0.025], [y, y],
            transform=trans, clip_on=False, zorder=1,
            color="#CDD2D6", lw=0.35, solid_capstyle="butt")


def _refine_figure(fig):
    C = _base.C
    NOTE = "#555555"
    STEM = "#AEB4B9"
    TEXT_PT = 5.5
    LABEL_PT = 5.8

    ax_a = _axis_with_xlabel(fig, "per-source median")
    ax_b = _axis_with_xlabel(fig, "after deleting one data source")
    ax_c = _axis_with_xlabel(fig, "shared-provenance block")
    ax_eff = _axis_with_xlabel(fig, "paired mean")
    ax_p = _axis_with_xlabel(fig, "within-deletion sensitivity")

    # The three sentence-length decoder blocks duplicate the caption and make
    # the top row read like a second caption.  Remove them from the artwork.
    decoder_starts = (
        "T1 primary-development PEM",
        "Grey pair:",
        "Open: one-source block",
    )
    removed = 0
    for artist in list(fig.texts):
        if artist.get_text().startswith(decoder_starts):
            artist.remove()
            removed += 1
    if removed != 3:
        raise RuntimeError(f"Expected three S4 decoder blocks, removed {removed}")

    # Group labels occupy a dedicated rail, visually separated from the data
    # label column.  Thin rules terminate before the marker field, so they
    # cannot be mistaken for data references.
    _group_rail(
        ax_a, ("T1", "T2", "T3", "T4", "T5"),
        (12.5, 11.5, 8.5, 7.5),
        code_x=-0.670, divider_start=-0.655)
    _group_rail(
        ax_b, ("T1", "All PEM"), (7.5,),
        code_x=-0.655, divider_start=-0.625)
    _group_rail(
        ax_c, ("T1", "All PEM"), (6.5,),
        code_x=-0.865, divider_start=-0.835)

    # The retained-count subline remains visually subordinate and consistently
    # aligned beneath the omitted source/block label.
    for axis in (ax_b, ax_c):
        for artist in axis.texts:
            text = artist.get_text()
            if " src, " in text and text.endswith(" grp"):
                artist.set_color(NOTE)
                artist.set_fontweight("normal")
            elif text not in {"T1", "All PEM"}:
                artist.set_fontweight("medium")

    # K, deletion unit, variable and units remain explicit without repeating
    # sentence-length method clauses.
    ax_a.set_xlabel(
        "Median $\\Delta$RMSE by source (mV)\n$K = 3$",
        fontsize=LABEL_PT, labelpad=2.0, linespacing=1.15)
    ax_b.set_xlabel(
        "Median $\\Delta$RMSE after source omission (mV)\n$K = 3$",
        fontsize=LABEL_PT, labelpad=2.0, linespacing=1.15)
    ax_c.set_xlabel(
        "Median $\\Delta$RMSE after block omission (mV)\n$K = 3$",
        fontsize=LABEL_PT, labelpad=2.0, linespacing=1.15)
    ax_eff.set_xlabel(
        "Mean $\\Delta$RMSE after group omission (mV)\n$K = 3$",
        fontsize=LABEL_PT, labelpad=2.0, linespacing=1.15)
    ax_p.set_xlabel(
        "Within-deletion $P$ (Holm-adjusted)",
        fontsize=LABEL_PT, labelpad=2.0)

    # Replace the three floating badges with one workflow strip spanning both
    # panel-d result axes.  Arrow order encodes the leave-one-out operation.
    card_axes = [
        ax for ax in fig.axes
        if not ax.get_xlabel() and len(ax.patches) == 3 and len(ax.texts) == 3
    ]
    if len(card_axes) != 1:
        raise RuntimeError(
            f"S4 workflow-card axis contract changed: {len(card_axes)} matches")
    flow = card_axes[0]
    W, H = _base.fc.FULL_WIDTH_MM, 156.0
    flow.clear()
    flow.set_position([42.0 / W, 73.0 / H, 128.0 / W, 8.0 / H])
    flow.set_xlim(0, 128)
    flow.set_ylim(0, 8)
    flow.axis("off")
    flow.add_patch(FancyBboxPatch(
        (0.0, 0.25), 128.0, 7.25,
        boxstyle="round,pad=0.10,rounding_size=1.0",
        facecolor="#F8FAFB", edgecolor="#CBD3D9", linewidth=0.45,
        zorder=0))
    flow.text(
        64.0, 6.4, "Configuration-group leave-one-out workflow",
        ha="center", va="center", fontsize=TEXT_PT, fontweight="semibold",
        color=C["ink"], zorder=3)
    stages = (
        (2.0, 28.0, "18 groups\nfull set", False),
        (35.0, 25.0, "omit one\nper run", False),
        (67.0, 27.0, "17 retained\nper run", False),
        (101.0, 25.0, "post-hoc $P$ scan\nunadjusted across runs", True),
    )
    for x, width, label, caveat in stages:
        flow.add_patch(FancyBboxPatch(
            (x, 1.05), width, 3.85,
            boxstyle="round,pad=0.10,rounding_size=0.75",
            facecolor="#EDF3F9" if not caveat else "#FFF8F3",
            edgecolor="#9DBBD6" if not caveat else "#C45A11",
            linewidth=0.45, zorder=2))
        flow.text(
            x + width / 2, 2.98, label,
            ha="center", va="center", fontsize=TEXT_PT,
            color=C["ink"] if not caveat else "#A84500",
            linespacing=1.05, zorder=3)
    for x0, x1 in ((30.4, 34.3), (60.4, 66.3), (94.4, 100.3)):
        flow.annotate(
            "", xy=(x1, 2.98), xytext=(x0, 2.98),
            arrowprops={
                "arrowstyle": "-|>", "lw": 0.45, "color": "#8E969C",
                "shrinkA": 0, "shrinkB": 0,
            }, zorder=4)
    # The strip is a shared header, not an unbound annotation.
    flow.plot([0.5, 127.5], [0.35, 0.35], color="#AAB3BA", lw=0.45, zorder=1)
    flow.plot([0.5, 0.5], [0.35, 0.02], color="#AAB3BA", lw=0.45, zorder=1)
    flow.plot([127.5, 127.5], [0.35, 0.02], color="#AAB3BA", lw=0.45, zorder=1)

    # Remove the hierarchy prose inset from the P-value data field.  Its
    # scientifically relevant nested-count statement is preserved in caption.
    hierarchy_axes = [
        ax for ax in fig.axes
        if any(t.get_text() == "hierarchy counts, not replications"
               for t in ax.texts)
    ]
    if len(hierarchy_axes) != 1:
        raise RuntimeError(
            f"S4 hierarchy-inset contract changed: {len(hierarchy_axes)} matches")
    hierarchy_axes[0].remove()

    # The reference meaning is declared once in the local key below; repeated
    # labels above both axes add clutter without adding information.
    reference_labels = [
        t for axis in (ax_eff, ax_p) for t in axis.texts
        if t.get_text() == "All 18"
    ]
    if len(reference_labels) != 2:
        raise RuntimeError(
            f"S4 all-18 label contract changed: {len(reference_labels)} matches")
    for artist in reference_labels:
        artist.remove()

    # Replace it with a compact, target-bound decoder in the empty lower-left
    # part of the log-P field.  Each encoding appears once.
    key_handles = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=3.2,
                      markerfacecolor=C["blue"], markeredgecolor=C["white"],
                      markeredgewidth=0.3, label="UCT"),
        mlines.Line2D([], [], marker="s", linestyle="None", markersize=3.2,
                      markerfacecolor=C["blue"], markeredgecolor=C["white"],
                      markeredgewidth=0.3, label="OEDI"),
        mlines.Line2D([], [], marker="^", linestyle="None", markersize=3.5,
                      markerfacecolor=C["blue"], markeredgecolor=C["white"],
                      markeredgewidth=0.3, label="CharlesU"),
        mlines.Line2D([], [], color=C["grey"], lw=0.48, ls=(0, (2, 2)),
                      label="all-18 reference"),
    ]
    legend = ax_p.legend(
        handles=key_handles, loc="lower left", bbox_to_anchor=(0.018, 0.025),
        ncol=2, fontsize=TEXT_PT, frameon=True, fancybox=True,
        framealpha=0.94, facecolor=C["white"], edgecolor="#BFC5CA",
        handlelength=1.25, handletextpad=0.38, columnspacing=0.85,
        borderpad=0.42, labelspacing=0.42)
    legend.get_frame().set_linewidth(0.4)

    panel_d_indices = [
        t for t in fig.texts if t.get_text() == "d" and t.get_fontweight() == "bold"
    ]
    if len(panel_d_indices) != 1:
        raise RuntimeError(
            f"S4 panel-d index contract changed: {len(panel_d_indices)} matches")
    panel_d_indices[0].set_position((2.0 / W, 78.5 / H))

    # Move the Ir/TiN callout next to its point.  The short, low-chroma leader
    # cannot be mistaken for a data stem or trend line.
    callouts = [t for t in ax_p.texts if t.get_text().startswith("Ir/TiN omitted")]
    if len(callouts) != 1:
        raise RuntimeError(
            f"S4 Ir/TiN callout contract changed: {len(callouts)} matches")
    old = callouts[0]
    old.remove()
    inf_point_x = 0.004425
    inf_point_y = 17
    ax_p.annotate(
        "Ir/TiN omitted\n$P = 0.004425$",
        xy=(inf_point_x, inf_point_y),
        xytext=(0.0064, 15.65), textcoords="data",
        ha="left", va="center", fontsize=TEXT_PT, color="#A84500",
        linespacing=1.08, zorder=6,
        arrowprops={
            "arrowstyle": "-", "color": "#9AA1A6", "lw": 0.35,
            "shrinkA": 2.0, "shrinkB": 2.0,
            "connectionstyle": "arc3,rad=0.0",
        },
        bbox={
            "boxstyle": "round,pad=0.20", "facecolor": C["white"],
            "edgecolor": "#C78659", "linewidth": 0.35, "alpha": 0.95,
        })

    fig.canvas.draw()
    min_font = float(_base.fc.observed_min_font(fig))
    if min_font < 5.5 - 1e-9:
        raise AssertionError(
            f"S4 refined final-size text below 5.5 pt: {min_font:.3f}")
    return min_font


def _save_refined(fig, **kwargs):
    min_font = _refine_figure(fig)
    source_inputs = list(kwargs.get("source_inputs", []))
    if BASE_SCRIPT not in source_inputs:
        source_inputs.insert(0, BASE_SCRIPT)
    kwargs["source_inputs"] = source_inputs
    kwargs["script_path"] = THIS_SCRIPT
    assertions = dict(kwargs.get("assertions", {}))
    assertions.update({
        "minimum_font_pt_observed": min_font,
        "compact_decoder_notes": "local keys only",
        "sentence_length_panel_decoders": "caption only",
        "panel_abc_group_hierarchy": "dedicated group rail and label dividers",
        "panel_d_workflow_header": "shared arrow-linked strip",
        "panel_d_hierarchy_inset": "caption only",
        "panel_d_local_key": "source markers and all-18 reference",
        "Ir_TiN_leader_width_pt": 0.35,
    })
    kwargs["assertions"] = assertions
    return _ORIGINAL_SAVE_BUNDLE(fig, **kwargs)


if __name__ == "__main__":
    _base.FDIR.mkdir(parents=True, exist_ok=True)
    _base.SDIR.mkdir(parents=True, exist_ok=True)
    _base.fc.save_bundle = _save_refined
    try:
        _base.fig_s4()
    finally:
        _base.fc.save_bundle = _ORIGINAL_SAVE_BUNDLE
