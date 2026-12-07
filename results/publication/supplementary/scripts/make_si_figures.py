"""Shared SI figure definitions and the canonical S1--S6 entry point.

Every panel visualizes existing frozen numerical masters; no new scientific
analysis is performed.  Each figure is exported as PDF/SVG/600-dpi PNG through
the shared vector-first pipeline (final width 183 mm, nominal text >= 5 pt,
editable vector text, hash-bound manifest, Source Data CSV).

The module retains the base drawing functions for S1--S6.  The public
command-line entry point builds the complete set through
``build_si_figures.py``: this module directly owns S1, S2 and S5, while the
final S3, S4 and S6 assets are owned by their dedicated generators.  This
separation preserves the figure-specific final states behind one common build
command.

S7 (per-curve practical rank) and S8 (capacity matrix) are intentionally
omitted per the inclusion registry: they would duplicate Extended Data Fig. 2
and Supplementary Table S10 without adding reader information.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUPP = HERE.parent
ROOT = SUPP.parents[2]
sys.path.insert(0, str(ROOT / "results" / "publication" / "figures" / "scripts"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

import figure_common as fc  # noqa: E402

GATE = ROOT / "analysis"
TAB2 = ROOT / "results" / "publication" / "tables"
FDIR = SUPP / "figures"
SDIR = SUPP / "source_data"

C = fc.C
ARM_COLOR = {
    "frozen_epb": C["grey"],
    "ridge_residual": C["blue"],
    "tofit_free": C["vermillion"],
    "tafel_fixedb_alpha05": C["teal"],
    "intercept_only_residual": C["orange"],
    "tafel_minnorm": C["purple"],
}
ARM_MARK = {
    "frozen_epb": "s",
    "ridge_residual": "o",
    "tofit_free": "D",
    "tafel_fixedb_alpha05": "^",
    "intercept_only_residual": "v",
    "tafel_minnorm": "P",
}
ARM_LABEL = {
    "frozen_epb": "unadapted source model",
    "ridge_residual": "ridge residual",
    "tofit_free": "free target-only fit",
    "tafel_fixedb_alpha05": "fixed-slope fit",
    "intercept_only_residual": "intercept-only residual",
    "tafel_minnorm": "minimum-norm diagnostic",
}


def box(ax, x, y, w, h, text, *, fc_color="#FFFFFF", ec=C["ink"], fs=5.8,
        lw=0.8, text_color=None, style="round,pad=0.012", weight="normal"):
    from matplotlib.patches import FancyBboxPatch
    patch = FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=lw,
                           edgecolor=ec, facecolor=fc_color, mutation_scale=1.0)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=text_color or C["ink"], fontweight=weight,
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, *, color=None, lw=0.9):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw,
                                color=color or C["grey"], shrinkA=1, shrinkB=1))


def blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


# =========================================================================== S1
def fig_s1() -> None:
    """Evidence hierarchy, unit structure and inclusion flow.

    The panels are encodings rather than paragraphs.  Tier size, hierarchy
    aggregation, population nesting and audit consequence are carried by
    proportional marks that print their own exact count, while the registry
    definitions and the registered audit findings live in the caption and in
    Supplementary Table S6.  In-panel prose is restricted to status words,
    decode keys and honesty bounds; panel titles are intentionally absent.
    Every displayed count is recomputed from the registered masters, and the
    registry's own observed counts and role qualifiers are asserted against
    the recomputed values so that a master edit cannot silently desynchronise
    the artwork.  Absent categories follow the package vocabulary: a level
    that is never counted is hatched grey and carries no value, a population
    excluded by construction keeps the pale-warm/vermillion slot, and no
    counted quantity ever wears either fill.  The package's third non-value
    state, the neutral protocol-scope slot used in S2 for a quantity that is
    present but deliberately not evaluated, has no referent in S1 and is
    therefore not drawn.
    """
    import re

    hier = pd.read_csv(GATE / "tables" / "SI_table_S2_hierarchy.csv")
    tiers = pd.read_csv(GATE / "registries" / "evidence_tier_registry.csv")
    elig = pd.read_csv(GATE / "tables" / "SI_table_S3_eligibility.csv")
    dup = pd.read_csv(GATE / "tables" / "SI_table_S6_duplicate_audit.csv")
    prov = pd.read_csv(SDIR / "SI_Table_S1A_provenance_master.csv")
    excluded = pd.read_csv(SDIR / "SI_Table_S1B_excluded_master.csv")
    frel = pd.read_csv(GATE / "registries" / "facility_relation_registry.csv")

    # --- registered unit counting -------------------------------------------
    UNIT_KEYS = ("curves", "groups", "sources", "blocks")

    def units(frame):
        return dict(curves=int(len(frame)),
                    groups=int(frame["curve_group"].nunique()),
                    sources=int(frame["source_id"].nunique()),
                    blocks=int(frame["shared_provenance_block_id"].nunique()))

    DIGI_TIER, UNION_TIER, ALK_LABEL = "T6", "T5", "T5-alkaline"
    measured = hier[hier["evidence_tier"] != DIGI_TIER]
    digitized = hier[hier["evidence_tier"] == DIGI_TIER]
    n_all, n_meas, n_digi = units(hier), units(measured), units(digitized)
    if (set(measured["source_id"]) & set(digitized["source_id"])
            or set(measured["shared_provenance_block_id"])
            & set(digitized["shared_provenance_block_id"])):
        raise AssertionError("measured and digitized cohorts are no longer disjoint")
    for key in UNIT_KEYS:
        if n_meas[key] + n_digi[key] != n_all[key]:
            raise AssertionError(f"hierarchy {key} no longer decompose exactly")

    per_tier = {t: units(hier[hier["evidence_tier"] == t])
                for t in hier["evidence_tier"].unique()}
    tier_sum = {k: sum(v[k] for v in per_tier.values()) for k in UNIT_KEYS}
    if (tier_sum["curves"], tier_sum["groups"]) != (n_all["curves"],
                                                    n_all["groups"]):
        raise AssertionError("curve/group counts are no longer disjoint across tiers")
    shared_lab = (set(hier[hier.evidence_tier == "T4"]["source_id"])
                  & set(hier[hier.evidence_tier == "T4b"]["source_id"]))
    if len(shared_lab) != 1 or tier_sum["sources"] <= n_all["sources"]:
        raise AssertionError("laboratory-profile shared-source accounting changed")
    if len(frel) != 1 or str(frel.iloc[0]["evidence_status"]) != "unresolved":
        raise AssertionError("facility-relation registry scope changed")

    # The analysed populations partition the measured pool exactly, which is
    # what lets c draw the nesting instead of asserting it in a footnote.
    POP_PARTS = (("primary benchmark (T1)", ("T1",)),
                 ("external PEM (T2+T3)", ("T2", "T3")),
                 ("laboratory profile (T4/T4b)", ("T4", "T4b")),
                 ("alkaline-labelled (T5)", (ALK_LABEL,)))
    pop_units = [(name, units(hier[hier["evidence_tier"].isin(labels)]))
                 for name, labels in POP_PARTS]
    part_sum = {k: sum(u[k] for _, u in pop_units) for k in UNIT_KEYS}
    if part_sum != n_meas:
        raise AssertionError(
            "the analysed populations no longer partition the measured pool: "
            f"{part_sum} versus {n_meas}")
    if per_tier[ALK_LABEL] != pop_units[-1][1]:
        raise AssertionError("the alkaline-labelled population left the tier label")

    # --- display mappings ---------------------------------------------------
    # Venue wording is a display decision; every qualifier registered for a
    # tier must survive into the displayed venue/qualifier pair, which the row
    # loop asserts, and the floor list below is a second, explicit guard on the
    # claim-bounding phrases that must never leave the artwork again.
    VENUE = {"T1": "Main", "T2": "Main/ED", "T3": "Main/ED", "T4": "Main",
             "T4b": "not displayed", "T5": "supporting only", "T6": "SI only"}
    # The qualifiers stay at the marks because they bound what each tier's
    # counts may be read as, but they are carried as status tags rather than
    # as prose; the caption holds the expanded registered wording.
    QUALIFIER_TAGS = {
        "T1": ("fixed analysis specification", "retrospective",
               "no confirmatory status"),
        "T2": ("conditional sensitivity",),
        "T3": ("retrospective robustness", "post-selection"),
        "T4": ("descriptive", "separate stratum"),
        "T4b": ("excluded from PEM pools",),
        "T5": ("post-hoc", "fixed OEDI source fit"),
        "T6": ("descriptive or exploratory",),
    }
    QUALIFIER = {tier: "; ".join(tags) for tier, tags in QUALIFIER_TAGS.items()}
    QUALIFIERS = ("fixed analysis specification", "retrospective",
                  "no confirmatory status",
                  "conditional", "post-selection", "descriptive",
                  "separate stratum", "excluded", "post-hoc", "supporting",
                  "exploratory")
    QUALIFIER_FLOOR = ("retrospective", "no confirmatory status",
                       "post-selection", "post-hoc", "exploratory",
                       "descriptive", "supporting only", "SI only",
                       "fixed analysis specification", "fixed OEDI source fit",
                       "conditional", "separate stratum",
                       "excluded from PEM pools")
    # Typographic normalisation of master strings only; the released Source
    # Data keeps the registered wording verbatim.
    FIXES = {"I--V": "I–V", "FZ-Juelich": "FZ-Jülich",
             " x ": " × ", "UCT_Prague_2024": "UCT",
             "CharlesU_2024": "CharlesU"}
    # Status words are claim boundaries, not decoration; panel d carries no
    # marker shapes of its own, so the words are paired with the key-defined
    # state chips rather than with an undefined glyph vocabulary.
    STATUS = {
        "Schneider zip pairs": "deduplicated at load",
        "FEKKSS vs wind-profile records": "dependency disclosed",
        "OEDI vs NREL MC250": "no independence claim",
        "Huang 2025": "excluded from analysis",
        "Mendeley 29,160 rows": "not independent units",
    }
    if any(not str(word).strip() for word in STATUS.values()):
        raise AssertionError("a registered duplicate-audit status word is blank")
    if set(dup["item"]) != set(STATUS):
        raise AssertionError(f"duplicate-audit roster changed: {sorted(dup['item'])}")
    MENDELEY_ITEM = "Mendeley 29,160 rows"
    mend = excluded[excluded["candidate_id"] == "Mendeley_93jz2rgy4d"]
    if len(mend) != 1:
        raise AssertionError("Mendeley excluded-candidate contract changed")
    mend_hierarchy = str(mend.iloc[0]["hierarchy"])
    for token in ("721,439 raw rows", "1,080 retained IV points",
                  "29,160 = scenario-expanded evaluation rows"):
        if token not in mend_hierarchy:
            raise AssertionError(
                f"Mendeley raw/scenario row contract lost token {token!r}")
    MENDELEY_DISPLAY_HANDLING = (
        "721,439 raw rows → 1,080 retained I–V points "
        "(4 cells × 9 states); 29,160 scenario-expanded evaluation rows "
        "are not independent units"
    )
    NESTED_RULE = {"n_pts >= 12": "≥ 12 points per curve"}
    # Two audited items change or bound a displayed inventory, so their numbers
    # are read out of the registered finding rather than restated by hand.
    schn_finding = str(dup[dup["item"] == "Schneider zip pairs"].iloc[0]["finding"])
    schn = re.search(r"\((\d+) records; (\d+) unique\)", schn_finding)
    if not schn:
        raise AssertionError(
            f"Schneider archive-member contract changed: {schn_finding!r}")
    n_arch, n_uniq = int(schn.group(1)), int(schn.group(2))
    n_dupe = n_arch - n_uniq
    huang_finding = str(dup[dup["item"] == "Huang 2025"].iloc[0]["finding"])
    huang = re.search(r"(\d+) publication / (\d+) catalyst configurations",
                      huang_finding)
    if not huang:
        raise AssertionError(f"Huang inventory contract changed: {huang_finding!r}")
    n_huang_pub, n_huang_cfg = int(huang.group(1)), int(huang.group(2))

    def show(text):
        for internal, display in FIXES.items():
            text = text.replace(internal, display)
        return text

    # --- geometry, vocabulary and typography --------------------------------
    W, H = fc.FULL_WIDTH_MM, 123.0
    FS = 5.5                    # in-panel body size (pt); suite floor
    FS_KEY = 6.0                # tier code and rung total (pt)
    LETTER_PT = 8.0
    LETTER_GAP = 4.30           # panel index to its panel's leftmost ink (mm)
    LEFT_INK = 8.0              # common left ink line of panels a, b and d
    RIGHT_INK = 181.0
    COL_R_INK = 96.0            # left ink line of panel c
    # ---- non-value vocabulary; none of these states is ever a plotted value -
    NA_FACE, NA_EDGE = "#DCE0E4", "#8A9098"    # never counted; no value implied
    INADM_FACE = "#F6E3D7"                     # excluded by construction
    COUNTED = "#D6E6F4"                        # counted plate tint
    CHIP_FACE, CHIP_EDGE = "#EDF3F9", "#9DBBD6"
    BAR_M, BAR_D = C["blue"], C["sky"]         # measured / digitized segments
    TRACK_EDGE = C["light_grey"]

    with mpl.rc_context({"hatch.linewidth": 0.5}):
        from matplotlib.patches import FancyBboxPatch

        fig = fc.make_figure(H)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()

        def text_mm(string, fs, **kwargs):
            """Rendered size (mm) of a string at final size."""
            probe = fig.text(0.5, 0.5, string, fontsize=fs, **kwargs)
            box = probe.get_window_extent(rend)
            probe.remove()
            return (box.width / fig.dpi * fc.MM_PER_INCH,
                    box.height / fig.dpi * fc.MM_PER_INCH)

        def ink_mm(artist):
            box = artist.get_window_extent(rend)
            scale = fc.MM_PER_INCH / fig.dpi
            return (box.x0 * scale, box.y0 * scale,
                    box.x1 * scale, box.y1 * scale)

        def panel(x0, y0, x1, y1):
            """Axes whose data coordinates are figure millimetres."""
            ax = fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.axis("off")
            return ax

        def letter(x_mm, y_mm, char):
            return fig.text(x_mm / W, y_mm / H, char, ha="left", va="bottom",
                            fontsize=LETTER_PT, fontweight="bold",
                            color=C["ink"])

        def wrap(text, fs, width_mm):
            out, current = [], ""
            for word in text.split():
                trial = word if not current else current + " " + word
                if current and text_mm(trial, fs)[0] > width_mm:
                    out.append(current)
                    current = word
                else:
                    current = trial
            if current:
                out.append(current)
            return out

        def plate(ax, x0, y0, x1, y1, *, face="#FFFFFF", edge=C["ink"],
                  lw=0.6, hatch=None, radius=0.32, zorder=0.6):
            # One patch carries fill, hatch and border together, so a hatched
            # plate has the same single rendered style as the hatched swatch
            # that decodes it.
            geom = ((x0 + radius, y0 + radius), (x1 - x0) - 2 * radius,
                    (y1 - y0) - 2 * radius)
            ax.add_patch(FancyBboxPatch(
                *geom, boxstyle="round,pad=%g" % radius, mutation_scale=1.0,
                linewidth=lw, edgecolor=edge, facecolor=face, hatch=hatch,
                zorder=zorder))

        def track(ax, x0, x1, y, height):
            ax.add_patch(Rectangle((x0, y - height / 2), x1 - x0, height,
                                   facecolor="none", edgecolor=TRACK_EDGE,
                                   linewidth=0.4, zorder=1.4))

        def bar(ax, x0, width, y, height, face, *, edge="none", lw=0.0,
                hatch=None, zorder=2.0):
            ax.add_patch(Rectangle((x0, y - height / 2), width, height,
                                   facecolor=face, edgecolor=edge, linewidth=lw,
                                   hatch=hatch, zorder=zorder))

        def label(ax, x, y, text, *, fs=FS, ha="left", va="center", color=None,
                  weight="normal", zorder=4.0):
            return ax.text(x, y, text, fontsize=fs, ha=ha, va=va,
                           color=color or C["ink"], fontweight=weight,
                           zorder=zorder, linespacing=1.15)

        def chip(ax, x0, y, text, *, fs=FS, face=CHIP_FACE, edge=CHIP_EDGE,
                 color=None, weight="normal", padx=0.95, height=2.9,
                 hatch=None, zorder=3.0):
            width = text_mm(text, fs, fontweight=weight)[0] + 2 * padx
            plate(ax, x0, y - height / 2, x0 + width, y + height / 2,
                  face=face, edge=edge, lw=0.5, radius=0.28, hatch=hatch,
                  zorder=zorder - 0.5)
            if hatch:
                # A translucent plaque keeps the wording crisp over the hatch
                # without turning the slot into a second, solid fill.
                ax.add_patch(FancyBboxPatch(
                    (x0 + 0.55, y - height / 2 + 0.55), width - 1.1,
                    height - 1.1, boxstyle="round,pad=0.2", mutation_scale=1.0,
                    linewidth=0.0, facecolor="#FFFFFF", alpha=0.72,
                    zorder=zorder - 0.3))
            ax.text(x0 + width / 2, y, text, fontsize=fs, ha="center",
                    va="center", color=color or C["ink"], fontweight=weight,
                    zorder=zorder)
            return width

        def scale_rule(ax, x, y0, y1):
            """Hairline separating the record columns from the provenance
            columns, which carry a different proportional scale."""
            ax.plot([x, x], [y0, y1], color=TRACK_EDGE, lw=0.4, zorder=1.1,
                    solid_capstyle="butt")

        def arrowhead(ax, x0, y0, x1, y1, *, color=None, lw=0.6):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2.2,
                        arrowprops=dict(arrowstyle="-|>", lw=lw, shrinkA=0,
                                        shrinkB=0, mutation_scale=4.5,
                                        color=color or C["grey"]))

        # ---- connector contract ------------------------------------------
        # Every connector is registered with the anchor it leaves and, when it
        # carries a head, the target it lands on.  The rendered geometry is
        # then checked: an origin must sit on its anchor and a head must stop
        # inside a small stand-off band, so no arrowhead can end in white
        # space and no dangling stub can be shipped.
        connectors = []
        STANDOFF_MM = (0.10, 0.45)
        ORIGIN_TOL_MM = 0.06

        def text_box(x, y, string, fs, *, ha="left"):
            width, height = text_mm(string, fs)
            x0 = {"left": x, "right": x - width,
                  "center": x - width / 2}[ha]
            return (x0, y - height / 2, x0 + width, y + height / 2)

        def rect_gap(point, rect):
            """Shortest distance from a point to a rectangle; 0 when inside."""
            dx = max(rect[0] - point[0], 0.0, point[0] - rect[2])
            dy = max(rect[1] - point[1], 0.0, point[1] - rect[3])
            return (dx * dx + dy * dy) ** 0.5

        def connect(ax, path, *, source, name, target=None, head=True,
                    color=None, lw=0.6, ls="-"):
            for (x0, y0), (x1, y1) in zip(path, path[1:]):
                if abs(x0 - x1) > 1e-9 and abs(y0 - y1) > 1e-9:
                    raise AssertionError(f"connector {name!r} has a diagonal leg")
            if head and target is None:
                raise AssertionError(f"connector {name!r} has a head but no target")
            ax.plot([p[0] for p in path], [p[1] for p in path],
                    color=color or C["grey"], lw=lw, ls=ls, zorder=1.6,
                    solid_joinstyle="miter", solid_capstyle="butt")
            if head:
                arrowhead(ax, path[-2][0], path[-2][1], path[-1][0], path[-1][1],
                          color=color, lw=lw)
            connectors.append(dict(
                name=name, head=bool(head),
                origin_gap_mm=round(rect_gap(path[0], source), 4),
                standoff_mm=(None if target is None
                             else round(rect_gap(path[-1], target), 4))))

        def matrix_columns(x_left, specs, right_limit, gap=2.0, pad=0.9):
            """Value column plus proportional track for each unit kind."""
            value_w = text_mm(str(n_all["curves"]), FS)[0]
            columns, cursor = [], x_left
            for name, width, top in specs:
                x0 = cursor + value_w + pad
                columns.append((name, x0, x0 + width, top))
                cursor = x0 + width + gap
            if columns[-1][2] > right_limit:
                raise AssertionError(
                    f"count columns overrun by {columns[-1][2] - right_limit:.2f} mm")
            return columns

        letter_w = max(text_mm(char, LETTER_PT, fontweight="bold")[0]
                       for char in "abcd")
        LEFT_LETTER_X = LEFT_INK - LETTER_GAP - letter_w
        RIGHT_LETTER_X = COL_R_INK - LETTER_GAP - letter_w
        LET_LIFT = 0.85
        BAR_H, TRACK_H = 1.9, 2.6
        rec_max = max(n_all["curves"], n_all["groups"])
        prov_max = max(n_all["sources"], n_all["blocks"])
        letter_art = {}

        # =================================================== a: registered tiers
        # The four counts per tier become four proportional marks on two shared
        # scales, records (curves, groups) and provenance (sources, blocks);
        # the longest bar of a scale fills its track and every mark prints its
        # exact count, so tier size is seen rather than read.
        A_TOP = H - 5.3
        A_ROW, A_ROWS = 3.6, len(tiers)
        A_HEAD = A_TOP - 1.4
        A_TAG = A_TOP - 3.9
        A_ROW0 = A_TOP - 7.1
        t5_alk = per_tier[ALK_LABEL]
        A_BOT = A_ROW0 - (A_ROWS - 1) * A_ROW - 2.4
        ax_a = panel(LEFT_INK, A_BOT, RIGHT_INK, A_TOP)
        letter_art["a"] = letter(LEFT_LETTER_X, A_TOP + LET_LIFT, "a")

        TIER_X0, TIER_X1 = LEFT_INK, LEFT_INK + 8.4
        A_COLS = matrix_columns(TIER_X1 + 1.6,
                                (("curves", 17.0, rec_max),
                                 ("groups", 17.0, rec_max),
                                 ("sources", 11.0, prov_max),
                                 ("blocks", 11.0, prov_max)), RIGHT_INK)
        A_BRACE = A_COLS[-1][2] + 1.4
        A_VENUE = A_BRACE + 3.2
        A_VENUE_W = max(text_mm(v, FS)[0] for v in VENUE.values()) + 1.9
        A_QUAL = A_VENUE + A_VENUE_W + 2.2
        tag_w = {tier: sum(text_mm(t, FS)[0] + 1.9 for t in tags)
                 + 1.4 * (len(tags) - 1)
                 for tier, tags in QUALIFIER_TAGS.items()}
        if A_QUAL + max(tag_w.values()) > RIGHT_INK:
            raise AssertionError(
                "panel a role-qualifier tags overrun the canvas by "
                f"{A_QUAL + max(tag_w.values()) - RIGHT_INK:.2f} mm")
        for name, x0, _, _ in A_COLS:
            label(ax_a, x0, A_HEAD, name, fs=FS, color=C["grey"])
        scale_rule(ax_a, (A_COLS[1][2] + A_COLS[2][1]) / 2.0 - 1.0,
                   A_ROW0 - (A_ROWS - 1) * A_ROW - 2.0, A_HEAD + 1.4)
        # Additivity is a property of the scale group, so the bound sits on the
        # group rather than in a footnote; the reproducible sums are captioned.
        label(ax_a, (A_COLS[0][1] + A_COLS[1][2]) / 2.0, A_TAG,
              "tier sums disjoint", fs=FS, ha="center", color=C["grey"])
        label(ax_a, (A_COLS[2][1] + A_COLS[3][2]) / 2.0, A_TAG,
              "tier sums not disjoint", fs=FS, ha="center",
              color=C["vermillion"])

        a_rows, tier_y = [], {}
        for i, (_, r) in enumerate(tiers.iterrows()):
            tier = str(r["tier"])
            counts = n_meas if tier == UNION_TIER else per_tier[tier]
            expected = (int(r["observed_curves"]), int(r["observed_groups"]),
                        int(r["observed_sources"]))
            if (counts["curves"], counts["groups"],
                    counts["sources"]) != expected:
                raise AssertionError(
                    f"{tier}: registry observed counts and recomputed "
                    f"hierarchy counts diverge: {expected} vs {counts}")
            venue, qual = VENUE[tier], QUALIFIER[tier]
            role = f"{venue} — {qual}"
            lost = [q for q in QUALIFIERS
                    if q in str(r["role"]).lower() and q not in role.lower()]
            if lost:
                raise AssertionError(f"{tier}: registered qualifiers dropped: {lost}")
            y = A_ROW0 - i * A_ROW
            tier_y[tier] = y
            plate(ax_a, TIER_X0, y - 1.45, TIER_X1, y + 1.45, face=CHIP_FACE,
                  edge=CHIP_EDGE, lw=0.5, radius=0.28, zorder=0.8)
            label(ax_a, (TIER_X0 + TIER_X1) / 2, y, tier, fs=FS_KEY,
                  ha="center", weight="bold")
            for name, x0, x1, top in A_COLS:
                value = counts[name]
                track(ax_a, x0, x1, y, TRACK_H)
                bar(ax_a, x0, (x1 - x0) * value / top, y, BAR_H, BAR_M)
                label(ax_a, x0 - 0.9, y, str(value), fs=FS, ha="right")
            chip(ax_a, A_VENUE, y, venue, fs=FS)
            tag_x = A_QUAL
            for tag in QUALIFIER_TAGS[tier]:
                tag_x += chip(ax_a, tag_x, y, tag, fs=FS, face="#FFFFFF",
                              edge=CHIP_EDGE) + 1.4
            a_rows.append(dict(tier=tier, definition=str(r["definition"]),
                               registered_role=str(r["role"]),
                               displayed_venue=venue,
                               displayed_qualifiers=qual,
                               curves=counts["curves"], groups=counts["groups"],
                               sources=counts["sources"],
                               shared_provenance_blocks=counts["blocks"]))
        displayed_roles = " | ".join(
            f"{d['displayed_venue']} {d['displayed_qualifiers']}"
            for d in a_rows).lower()
        missing_floor = [q for q in QUALIFIER_FLOOR
                         if q.lower() not in displayed_roles]
        if missing_floor:
            raise AssertionError(
                f"panel a lost claim-bounding role qualifiers: {missing_floor}")

        # T4 and T4b are braced because they are one source in one block; that
        # single exception is why the tier-label source and block sums exceed
        # the distinct counts of b.
        ax_a.plot([A_BRACE, A_BRACE + 1.0, A_BRACE + 1.0, A_BRACE],
                  [tier_y["T4"], tier_y["T4"], tier_y["T4b"], tier_y["T4b"]],
                  color=C["grey"], lw=0.5, zorder=2.0, solid_joinstyle="miter")

        # ============================================ b: experimental-unit ladder
        B_TOP = A_BOT - 4.2
        B_L, B_R = LEFT_INK, 82.0
        RAIL_X, RUNG_X0 = LEFT_INK + 2.4, LEFT_INK + 4.6
        fac = (hier["physical_measurement_facility_id"].dropna().astype(str)
               .str.strip().replace("", pd.NA).dropna().value_counts())
        fac_text = ", ".join(f"{show(k)} {int(fac[k])}" for k in
                             sorted(fac.index, key=lambda k: (-int(fac[k]), k)))
        n_fac = int(fac.sum())
        rungs = [
            ("curve_state", "curve / state record", n_all["curves"],
             n_meas["curves"], n_digi["curves"], None),
            ("configuration_group", "configuration group", n_all["groups"],
             n_meas["groups"], n_digi["groups"], None),
            ("physical_unit", "physical cell / MEA / stack", None, None, None,
             "unresolved for every record"),
            ("campaign", "campaign", None, None, None,
             "unresolved; metadata not available"),
            ("physical_measurement_facility", "physical measurement facility",
             None, None, None,
             f"identified for {n_fac} of {n_all['curves']} records"),
            ("source", "publication / source", n_all["sources"],
             n_meas["sources"], n_digi["sources"], None),
            ("shared_provenance_block", "shared-provenance block",
             n_all["blocks"], n_meas["blocks"], n_digi["blocks"], None),
        ]
        NAME_W = max(text_mm(row[1], FS)[0] for row in rungs)
        VAL_R = RUNG_X0 + 1.5 + NAME_W + 1.6 + text_mm(str(n_all["curves"]),
                                                       FS_KEY)[0]
        TRK0, TRK1 = VAL_R + 1.5, VAL_R + 25.5
        SPLIT_X = TRK1 + 1.3
        split_w = max(text_mm(f"{row[3]} + {row[4]}", FS)[0]
                      for row in rungs if row[2] is not None)
        if SPLIT_X + split_w > B_R:
            raise AssertionError(
                f"panel b split labels overrun by {SPLIT_X + split_w - B_R:.2f} mm")
        cover = (TRK1 - TRK0) / n_all["curves"] * n_fac
        status_w = max(text_mm(row[5], FS)[0] + (cover + 0.9 if
                       row[5].startswith("identified") else 0.0)
                       for row in rungs if row[5] is not None)
        if TRK0 + status_w > B_R:
            raise AssertionError("panel b status words overrun the column")

        RUNG_H, RUNG_GAP = 4.0, 0.5
        centres = [B_TOP - RUNG_H / 2.0 - i * (RUNG_H + RUNG_GAP)
                   for i in range(len(rungs))]
        B_LADDER_BOT = centres[-1] - RUNG_H / 2.0
        B_KEY1 = B_LADDER_BOT - 2.9
        B_KEY2 = B_KEY1 - 3.4
        caveat = ("Hierarchy counts, not independent cells, facilities or "
                  "replications; facility identity is not independence; "
                  f"{show(str(frel.iloc[0]['source_id_a']))}–"
                  f"{show(str(frel.iloc[0]['source_id_b']))} facility relation "
                  f"{frel.iloc[0]['evidence_status']}.")
        caveat_rows = wrap(caveat, FS, B_R - B_L)
        if len(caveat_rows) > 2:
            raise AssertionError(
                f"panel b caveat grew to {len(caveat_rows)} lines")
        B_CAV = B_KEY2 - 3.6
        B_BOT = B_CAV - (len(caveat_rows) - 1) * 2.5 - 1.6
        ax_b = panel(B_L, B_BOT, B_R, B_TOP)
        letter_art["b"] = letter(LEFT_LETTER_X, B_TOP + LET_LIFT, "b")

        for (_, name, total, n_m, n_d, status), y in zip(rungs, centres):
            counted = total is not None
            plate(ax_b, RUNG_X0, y - RUNG_H / 2.0, B_R, y + RUNG_H / 2.0,
                  face=COUNTED if counted else NA_FACE,
                  edge=C["ink"] if counted else NA_EDGE, lw=0.55,
                  hatch=None if counted else "////")
            if not counted:
                # Translucent plaque keeps the wording crisp over the hatch.
                ax_b.add_patch(FancyBboxPatch(
                    (RUNG_X0 + 1.2, y - RUNG_H / 2.0 + 1.0),
                    B_R - RUNG_X0 - 2.4, RUNG_H - 2.0,
                    boxstyle="round,pad=0.28", mutation_scale=1.0,
                    linewidth=0.0, facecolor="#FFFFFF", alpha=0.80, zorder=0.9))
            label(ax_b, RUNG_X0 + 1.5, y, name, fs=FS,
                  color=C["ink"] if counted else NA_EDGE)
            if counted:
                track(ax_b, TRK0, TRK1, y, TRACK_H)
                span = (TRK1 - TRK0) / n_all["curves"]
                bar(ax_b, TRK0, span * n_m, y, BAR_H, BAR_M)
                bar(ax_b, TRK0 + span * n_m, span * n_d, y, BAR_H, BAR_D)
                label(ax_b, VAL_R, y, str(total), fs=FS_KEY, ha="right",
                      weight="bold")
                label(ax_b, SPLIT_X, y, f"{n_m} + {n_d}", fs=FS, color=C["grey"])
            else:
                label(ax_b, VAL_R, y, "n/a", fs=FS, ha="right", color=NA_EDGE)
                offset = 0.0
                if status.startswith("identified"):
                    # Metadata coverage, drawn at half height in the grey of the
                    # never-counted vocabulary so that it cannot be read as a
                    # unit count on the counted scale beside it.
                    bar(ax_b, TRK0, cover, y, BAR_H * 0.55, NA_EDGE,
                        zorder=2.4)
                    offset = cover + 0.9
                label(ax_b, TRK0 + offset, y, status, fs=FS, color=NA_EDGE)
        keep = [i for i, row in enumerate(rungs) if row[2] is not None]
        hi = centres[keep[1]] - RUNG_H / 2.0 - RUNG_GAP / 2.0
        lo = centres[keep[2]] + RUNG_H / 2.0 + RUNG_GAP / 2.0
        ax_b.plot([RAIL_X, RAIL_X], [centres[keep[0]], hi], color=C["grey"],
                  lw=0.6, zorder=1.2)
        ax_b.plot([RAIL_X, B_L + 0.3, B_L + 0.3, RAIL_X], [hi, hi, lo, lo],
                  color=C["grey"], lw=0.6, zorder=1.2, solid_joinstyle="round")
        ax_b.plot([RAIL_X, RAIL_X], [lo, centres[keep[3]]], color=C["grey"],
                  lw=0.6, zorder=1.2)
        rail_rect = (B_L + 0.3, centres[keep[3]], RAIL_X, centres[keep[0]])
        for i in keep:
            connect(ax_b, [(RAIL_X, centres[i]),
                           (RUNG_X0 - 0.30, centres[i])],
                    source=rail_rect,
                    target=(RUNG_X0, centres[i] - RUNG_H / 2.0, B_R,
                            centres[i] + RUNG_H / 2.0),
                    name=f"b_rail_to_{rungs[i][0]}")
        key_x = B_L
        for face, text in ((BAR_M, "measured/laboratory-profile"),
                           (BAR_D, "digitized")):
            bar(ax_b, key_x, 2.3, B_KEY1, 2.0, face, zorder=3.0)
            label(ax_b, key_x + 3.1, B_KEY1, text, fs=FS)
            key_x += 3.1 + text_mm(text, FS)[0] + 3.4
        if key_x > B_R:
            raise AssertionError("panel b segment key overruns the column")
        bar(ax_b, B_L, 2.3, B_KEY2, 2.0, NA_FACE, edge=NA_EDGE, lw=0.45,
            hatch="////", zorder=3.0)
        label(ax_b, B_L + 3.1, B_KEY2, "never counted; no value implied", fs=FS)
        for j, line in enumerate(caveat_rows):
            label(ax_b, B_L, B_CAV - j * 2.5, line, fs=FS, color=C["vermillion"])

        # ================================ c: analysed populations and exclusions
        C_TOP, C_L, C_R = B_TOP, COL_R_INK, RIGHT_INK
        n_sources = int(prov["source_id"].nunique())
        if n_sources != n_all["sources"]:
            raise AssertionError("provenance master and hierarchy source counts "
                                 "differ")
        nk = elig[elig["analysis"].str.startswith("nested-K cohort")].iloc[0]
        rule = str(nk["rule"]).strip()
        if rule not in NESTED_RULE:
            raise AssertionError(f"nested-K eligibility rule changed: {rule!r}")
        nk_cand, nk_keep, nk_drop = (int(nk["candidate"]), int(nk["included"]),
                                     int(nk["excluded"]))
        if nk_cand != nk_keep + nk_drop or nk_cand != n_meas["curves"]:
            raise AssertionError("nested-K attrition no longer closes on the "
                                 "measured curve pool")

        C_SRC_H = 4.4
        C_SRC_Y = C_TOP - C_SRC_H / 2.0
        C_HEAD = C_TOP - C_SRC_H - 3.2
        C_ROW, C_ROW0 = 3.9, C_TOP - C_SRC_H - 6.4
        C_NEST_Y = [C_ROW0 - (i + 1) * C_ROW for i in range(len(pop_units))]
        C_DIV = C_NEST_Y[-1] - C_ROW / 2.0 - 1.5
        C_NK = C_DIV - 3.1
        ax_c_name = C_L + 4.6
        SUB_INDENT, PARENT_NAME = 3.4, f"broad supporting pool ({UNION_TIER})"
        name_w = max([text_mm(PARENT_NAME, FS)[0],
                      text_mm("nested-K cohort", FS)[0]]
                     + [SUB_INDENT + text_mm(n, FS)[0] for n, _ in pop_units])
        C_COLS = matrix_columns(ax_c_name + name_w + 2.0,
                                (("curves", 9.3, rec_max),
                                 ("groups", 9.3, rec_max),
                                 ("sources", 5.5, prov_max),
                                 ("blocks", 5.5, prov_max)), C_R)
        exc_text = (f"{len(excluded)} excluded candidates (Table S1B): off the "
                    "analysed flow, no displayed performance value")
        exc_rows = wrap(exc_text, FS, C_R - C_L - 3.4)
        C_EXC_H = 2.6 + len(exc_rows) * 2.5
        C_EXC_Y = C_NK - 2.6 - C_EXC_H / 2.0
        C_BOT = C_EXC_Y - C_EXC_H / 2.0 - 1.2
        ax_c = panel(C_L, C_BOT, C_R, C_TOP)
        letter_art["c"] = letter(RIGHT_LETTER_X, C_TOP + LET_LIFT, "c")

        for name, x0, _, _ in C_COLS:
            label(ax_c, x0, C_HEAD, name, fs=FS, color=C["grey"])
        # The track maximum is established in b, whose top rung fills it, and
        # is stated in the caption; repeating it here would be redundant text.
        scale_rule(ax_c, (C_COLS[1][2] + C_COLS[2][1]) / 2.0 - 0.7,
                   C_NK - 2.0, C_HEAD + 1.4)
        src_text = f"{n_sources} analysed sources — Supplementary Table S1A"
        src_rect = (C_L, C_SRC_Y - C_SRC_H / 2.0,
                    C_L + text_mm(src_text, FS)[0] + 3.4,
                    C_SRC_Y + C_SRC_H / 2.0)
        plate(ax_c, *src_rect, face=COUNTED, edge=C["ink"], lw=0.55)
        label(ax_c, C_L + 1.7, C_SRC_Y, src_text, fs=FS)

        def pop_row(y, name, counts, *, indent=0.0, segments=None):
            label(ax_c, ax_c_name + indent, y, name, fs=FS)
            for key, x0, x1, top in C_COLS:
                value = counts[key]
                track(ax_c, x0, x1, y, TRACK_H)
                unit = (x1 - x0) / top
                if segments is None:
                    bar(ax_c, x0, unit * value, y, BAR_H, BAR_M)
                else:
                    # Containment is the encoding: the parent bar is tiled by
                    # its four sub-populations, which sum to it exactly.  The
                    # bar is drawn as ONE continuous mark and divided by
                    # hairline ticks laid on top; white gaps would remove bar
                    # area and, in the narrow provenance columns where the
                    # tiles are only a unit or two wide, would read as a broken
                    # bar rather than a divided one.
                    bar(ax_c, x0, unit * value, y, BAR_H, BAR_M)
                    cursor = x0
                    for k, part in enumerate(segments):
                        width = unit * part[key]
                        if k:
                            ax_c.plot([cursor, cursor],
                                      [y - BAR_H / 2.0, y + BAR_H / 2.0],
                                      color=C["ink"], lw=0.4, alpha=0.55,
                                      zorder=2.4, solid_capstyle="butt")
                        cursor += width
                label(ax_c, x0 - 0.9, y, str(value), fs=FS, ha="right")

        pop_row(C_ROW0, PARENT_NAME, n_meas,
                segments=[counts for _, counts in pop_units])
        for y, (name, counts) in zip(C_NEST_Y, pop_units):
            pop_row(y, name, counts, indent=SUB_INDENT)

        # One flow trunk leaves the source plate and lands on the two
        # populations it feeds; containment is carried by the tiled parent bar
        # and by a brace that hangs from the parent row, never by an arrow.
        parent_box = text_box(ax_c_name, C_ROW0, PARENT_NAME, FS)
        nk_box = text_box(ax_c_name, C_NK, "nested-K cohort", FS)
        TRUNK_X = C_L + 1.8
        trunk_rect = (TRUNK_X, C_NK, TRUNK_X, src_rect[1])
        connect(ax_c, [(TRUNK_X, src_rect[1]), (TRUNK_X, C_ROW0),
                       (parent_box[0] - 0.30, C_ROW0)],
                source=src_rect, target=parent_box,
                name="c_sources_to_broad_pool")
        connect(ax_c, [(TRUNK_X, C_ROW0), (TRUNK_X, C_NK),
                       (nk_box[0] - 0.30, C_NK)],
                source=trunk_rect, target=nk_box,
                name="c_trunk_to_nested_k")
        BRACE_X = ax_c_name + 1.2
        brace_rect = (BRACE_X, C_NEST_Y[-1], BRACE_X, parent_box[1])
        ax_c.plot([BRACE_X, BRACE_X], [parent_box[1], C_NEST_Y[-1]],
                  color=C["grey"], lw=0.55, zorder=1.6, solid_capstyle="butt")
        for y, (name, _) in zip(C_NEST_Y, pop_units):
            sub_box = text_box(ax_c_name + SUB_INDENT, y, name, FS)
            connect(ax_c, [(BRACE_X, y), (sub_box[0] - 0.30, y)],
                    source=brace_rect, target=sub_box, head=False, lw=0.55,
                    name=f"c_contains_{name}")

        ax_c.plot([C_L, C_R], [C_DIV, C_DIV], color=C["light_grey"], lw=0.4,
                  zorder=1.2)
        label(ax_c, ax_c_name, C_NK, "nested-K cohort", fs=FS)
        _, cur_x0, cur_x1, cur_top = C_COLS[0]
        _, grp_x0, grp_x1, grp_top = C_COLS[1]
        track(ax_c, cur_x0, cur_x1, C_NK, TRACK_H)
        unit = (cur_x1 - cur_x0) / cur_top
        bar(ax_c, cur_x0, unit * nk_keep, C_NK, BAR_H, BAR_M)
        bar(ax_c, cur_x0 + unit * nk_keep, unit * nk_drop, C_NK, BAR_H,
            INADM_FACE, edge=C["vermillion"], lw=0.4)
        label(ax_c, cur_x0 + unit * nk_keep / 2.0, C_NK, str(nk_keep), fs=FS,
              ha="center", color="#FFFFFF")
        label(ax_c, cur_x1 + 0.5, C_NK, str(nk_drop), fs=FS,
              color=C["vermillion"])
        label(ax_c, cur_x0 - 0.9, C_NK, str(nk_cand), fs=FS, ha="right")
        track(ax_c, grp_x0, grp_x1, C_NK, TRACK_H)
        grp_len = (grp_x1 - grp_x0) * nk_keep / grp_top
        bar(ax_c, grp_x0, grp_len, C_NK, BAR_H, BAR_M)
        # The eligible count sits on its own mark in both columns, which keeps
        # the excluded label clear of the neighbouring column and shows the
        # one-to-one curve/group relation as two equal bars.
        label(ax_c, grp_x0 + grp_len / 2.0, C_NK, str(nk_keep), fs=FS,
              ha="center", color="#FFFFFF")
        for _, x0, x1, _ in C_COLS[2:]:
            bar(ax_c, x0, x1 - x0, C_NK, TRACK_H, NA_FACE, edge=NA_EDGE,
                lw=0.45, hatch="////", zorder=1.8)
            ax_c.add_patch(FancyBboxPatch(
                ((x0 + x1) / 2.0 - 1.55, C_NK - 0.95), 3.1, 1.9,
                boxstyle="round,pad=0.18", mutation_scale=1.0, linewidth=0.0,
                facecolor="#FFFFFF", alpha=0.78, zorder=2.6))
            label(ax_c, (x0 + x1) / 2.0, C_NK, "n/a", fs=FS, ha="center",
                  color=NA_EDGE, zorder=3.0)
        plate(ax_c, C_L, C_EXC_Y - C_EXC_H / 2.0, C_R, C_EXC_Y + C_EXC_H / 2.0,
              face=INADM_FACE, edge=C["vermillion"], lw=0.5)
        for j, line in enumerate(exc_rows):
            label(ax_c, C_L + 1.7,
                  C_EXC_Y + (len(exc_rows) - 1) * 1.25 - j * 2.5, line, fs=FS,
                  color=C["vermillion"])

        # ================================= d: dependency and duplicate accounting
        # Every mark in this panel is one of three key-defined states.  The
        # middle column is the key's own swatch, not an ad-hoc marker shape, so
        # the key decodes it literally; quantities and relations that carry no
        # inclusion state are plain type, not boxes, so no undefined fill
        # exists.  The key sits at the foot, centred and below a hairline, in
        # grey against the ink of the data rows.  It is panel-local: the
        # "counted" swatch decodes a duplicate-audit consequence, and the two
        # absence states here are audit outcomes rather than the hierarchy and
        # population states decoded inside b and c, so it is not merged into a
        # figure-wide strip.
        D_STATES = (
            ("counted", BAR_M, "none", None),
            ("excluded by construction", INADM_FACE, C["vermillion"], None),
            ("not counted as an independent unit", NA_FACE, NA_EDGE, "////"),
        )
        D_STYLE = {name: (face, edge, hatch) for name, face, edge, hatch in D_STATES}
        d_drawn = set()
        D_ROW_STATE = {
            "Schneider zip pairs": ("counted", "excluded by construction"),
            "FEKKSS vs wind-profile records": ("counted",),
            "OEDI vs NREL MC250": ("counted",),
            "Huang 2025": ("excluded by construction",),
            "Mendeley 29,160 rows": ("not counted as an independent unit",),
        }
        # The state of each row is evidenced by the registered masters, not by
        # the display map: a removal state needs removed units or registered
        # exclusion wording, and a counted state needs neither.
        for item, states in D_ROW_STATE.items():
            handling = (MENDELEY_DISPLAY_HANDLING if item == MENDELEY_ITEM
                        else str(dup[dup["item"] == item].iloc[0]["handling"])).lower()
            if item == "Schneider zip pairs":
                if not (n_uniq > 0 and n_dupe > 0
                        and states == ("counted", "excluded by construction")):
                    raise AssertionError(
                        "the Schneider audit no longer both counts and removes units")
                continue
            if "excluded by construction" in states and "excluded" not in handling:
                raise AssertionError(
                    f"{item}: an excluded-by-construction state is not evidenced "
                    "in the registered handling")
            if ("not counted as an independent unit" in states
                    and "not independent units" not in handling):
                raise AssertionError(
                    f"{item}: a non-independent-unit state is not evidenced in "
                    "the registered handling")
            if states == ("counted",) and ("excluded" in handling
                                           or "not independent units" in handling):
                raise AssertionError(
                    f"{item}: the registered handling contradicts a counted state")

        def state_mark(ax, x, y, name, *, width=2.3, height=2.0, zorder=3.0,
                       key_entry=False):
            if name not in D_STYLE:
                raise AssertionError(f"panel d mark {name!r} is not in the key")
            face, edge, hatch = D_STYLE[name]
            if not key_entry:
                d_drawn.add((face, edge, hatch))
            bar(ax, x, width, y, height, face, edge=edge,
                lw=0.0 if edge == "none" else 0.45, hatch=hatch, zorder=zorder)
            return width

        def state_fill(name):
            if name not in D_STYLE:
                raise AssertionError(f"panel d fill {name!r} is not in the key")
            d_drawn.add(D_STYLE[name])
            return D_STYLE[name]

        SWATCH_W, SWATCH_GAP = 2.3, 0.7
        D_TOP = min(B_BOT, C_BOT) - 4.2
        D_L, D_R = LEFT_INK, RIGHT_INK
        D_ROW, D_ROW0 = 4.6, D_TOP - 2.4
        D_RULE = D_ROW0 - (len(dup) - 1) * D_ROW - 4.6
        D_KEY = D_RULE - 3.0
        D_BOT = D_KEY - 2.3
        ax_d = panel(D_L, D_BOT, D_R, D_TOP)
        letter_art["d"] = letter(LEFT_LETTER_X, D_TOP + LET_LIFT, "d")

        D_STATE_X = D_L + max(text_mm(show(str(i)), FS)[0]
                              for i in dup["item"]) + 4.0
        D_WORD = D_STATE_X + 2 * SWATCH_W + SWATCH_GAP + 1.8
        D_CONS = D_WORD + max(text_mm(STATUS[str(i)], FS)[0]
                              for i in dup["item"]) + 4.2
        d_words_drawn = []
        for i, (_, r) in enumerate(dup.iterrows()):
            item = str(r["item"])
            word = STATUS[item]
            y = D_ROW0 - i * D_ROW
            label(ax_d, D_L, y, show(item), fs=FS)
            sx = D_STATE_X
            for state in D_ROW_STATE[item]:
                sx += state_mark(ax_d, sx, y, state) + SWATCH_GAP
            label(ax_d, D_WORD, y, word, fs=FS)
            d_words_drawn.append(word)
            x = D_CONS
            if item == "Schneider zip pairs":
                span, unit = 30.0, 30.0 / n_arch
                face, edge, hatch = state_fill("counted")
                bar(ax_d, x, unit * n_uniq, y, TRACK_H, face, edge=edge,
                    lw=0.0, hatch=hatch)
                face, edge, hatch = state_fill("excluded by construction")
                bar(ax_d, x + unit * n_uniq, unit * n_dupe, y, TRACK_H, face,
                    edge=edge, lw=0.45, hatch=hatch)
                label(ax_d, x + unit * n_uniq / 2.0, y, str(n_uniq), fs=FS,
                      ha="center", color="#FFFFFF")
                label(ax_d, x + unit * (n_uniq + n_dupe / 2.0), y, str(n_dupe),
                      fs=FS, ha="center", color=C["vermillion"])
                end = x + span + 1.4
                label(ax_d, end, y, f"of {n_arch} archive members", fs=FS,
                      color=C["grey"])
                end += text_mm(f"of {n_arch} archive members", FS)[0]
            elif item in ("FEKKSS vs wind-profile records", "OEDI vs NREL MC250"):
                shared = item.startswith("FEKKSS")
                badge = ("shared provenance block" if shared
                         else "distinct sources and blocks")
                style = "-" if shared else (0, (2.0, 1.4))
                node_r = 0.34
                left_node = (x - node_r, y - node_r, x + node_r, y + node_r)
                badge_box = text_box(x + 3.4, y, badge, FS)
                right_x = badge_box[2] + 3.4
                right_node = (right_x - node_r, y - node_r,
                              right_x + node_r, y + node_r)
                ax_d.plot([x], [y], marker="o", ms=1.9, color=C["grey"],
                          zorder=2.4)
                connect(ax_d, [(x, y), (badge_box[0] - 0.30, y)],
                        source=left_node, target=badge_box, head=False,
                        ls=style, name=f"d_link_in_{item}")
                label(ax_d, badge_box[0], y, badge, fs=FS)
                connect(ax_d, [(right_x, y), (badge_box[2] + 0.30, y)],
                        source=right_node, target=badge_box, head=False,
                        ls=style, name=f"d_link_out_{item}")
                ax_d.plot([right_x], [y], marker="o", ms=1.9, color=C["grey"],
                          zorder=2.4)
                end = right_x + 1.6
                label(ax_d, end, y, "no record removed", fs=FS, color=C["grey"])
                end += text_mm("no record removed", FS)[0]
            elif item == "Huang 2025":
                inventory = (f"{n_huang_pub} publication · {n_huang_cfg} "
                             "catalyst configurations")
                # The row's state chip already carries the state; the
                # consequence column only names the inventory it removes.
                inv_box = text_box(x, y, inventory, FS)
                label(ax_d, inv_box[0], y, inventory, fs=FS,
                      color=C["vermillion"])
                end = inv_box[2] + 1.6
                label(ax_d, end, y, "0 enter the analysed counts", fs=FS,
                      color=C["grey"])
                end += text_mm("0 enter the analysed counts", FS)[0]
            else:
                b1 = text_box(x, y, "721,439 raw rows", FS)
                label(ax_d, x, y, "721,439 raw rows", fs=FS)
                b2 = text_box(b1[2] + 3.4, y, "1,080 retained I–V points", FS)
                connect(ax_d, [(b1[2], y), (b2[0] - 0.30, y)], source=b1,
                        target=b2, name="d_mendeley_raw_to_retained")
                label(ax_d, b2[0], y, "1,080 retained I–V points", fs=FS)
                x2 = b2[2] + 1.4
                label(ax_d, x2, y, "(4 cells × 9 states)", fs=FS,
                      color=C["grey"])
                x3 = x2 + text_mm("(4 cells × 9 states)", FS)[0] + 3.8
                w3 = text_mm("29,160 scenario-expanded rows", FS)[0] + 1.9
                r3 = (x3, y - 1.45, x3 + w3, y + 1.45)
                connect(ax_d, [(x3 - 3.0, y), (r3[0] - 0.30, y)],
                        source=(x3 - 3.0, y, x3 - 3.0, y), target=r3,
                        name="d_mendeley_retained_to_scenario")
                face, edge, hatch = state_fill("not counted as an independent unit")
                chip(ax_d, x3, y, "29,160 scenario-expanded rows", fs=FS,
                     face=face, edge=edge, hatch=hatch, color=NA_EDGE)
                end = r3[2]
            if end > D_R:
                raise AssertionError(
                    f"panel d row {item!r} overruns by {end - D_R:.2f} mm")

        if (sorted(d_words_drawn) != sorted(STATUS.values())
                or any(not w.strip() for w in d_words_drawn)):
            raise AssertionError(
                f"a panel d status word was dropped or blanked: {d_words_drawn}")

        # ---- panel-local key: bottom, centred, below a hairline, in grey ----
        key_widths = [SWATCH_W + 1.0 + text_mm(name, FS)[0]
                      for name, _, _, _ in D_STATES]
        KEY_ENTRY_GAP = 5.6
        key_w = sum(key_widths) + KEY_ENTRY_GAP * (len(D_STATES) - 1)
        if key_w > D_R - D_L - 8.0:
            raise AssertionError(f"the panel d key is {key_w:.2f} mm wide")
        key_x0 = (D_L + D_R) / 2.0 - key_w / 2.0
        ax_d.plot([key_x0 - 4.0, key_x0 + key_w + 4.0], [D_RULE, D_RULE],
                  color=C["light_grey"], lw=0.4, zorder=1.2)
        key_x = key_x0
        for (name, _, _, _), entry_w in zip(D_STATES, key_widths):
            state_mark(ax_d, key_x, D_KEY, name, key_entry=True)
            label(ax_d, key_x + SWATCH_W + 1.0, D_KEY, name, fs=FS,
                  color=C["grey"])
            key_x += entry_w + KEY_ENTRY_GAP
        key_span = (round(key_x0, 3), round(key_x0 + key_w, 3))
        if abs((key_span[0] + key_span[1]) / 2.0 - (D_L + D_R) / 2.0) > 0.05:
            raise AssertionError("the panel d key is not centred on the panel")
        # Every key entry must decode a data mark, or the key is decorative.
        key_styles = {(face.upper(), None if edge == "none" else edge.upper(),
                       hatch) for _, face, edge, hatch in D_STATES}
        drawn_states = {(face.upper(), None if edge == "none" else edge.upper(),
                         hatch) for face, edge, hatch in d_drawn}
        if drawn_states != key_styles:
            raise AssertionError(
                "panel d key and data marks disagree: "
                f"undeclared={sorted(map(str, drawn_states - key_styles))}, "
                f"key entries decoding nothing="
                f"{sorted(map(str, key_styles - drawn_states))}")
        # The same check is then made on the RENDERED patches, so a mark drawn
        # without going through the key table is caught as well.  A pure white
        # fill with no visible edge is a legibility plaque, not a mark.
        PLAQUE = ("#FFFFFF", None, None)

        def rendered_style(patch):
            face_rgba, edge_rgba = patch.get_facecolor(), patch.get_edgecolor()
            alpha = 1.0 if patch.get_alpha() is None else float(patch.get_alpha())
            face = (mpl.colors.to_hex(face_rgba).upper()
                    if face_rgba[3] * alpha > 0.01 else None)
            edge = (mpl.colors.to_hex(edge_rgba).upper()
                    if edge_rgba[3] * alpha > 0.01
                    and float(patch.get_linewidth()) > 0.01 else None)
            return (face, edge, patch.get_hatch())

        rendered = {rendered_style(patch) for patch in ax_d.patches}
        rendered.discard((None, None, None))
        rendered.discard(PLAQUE)
        if not rendered <= key_styles:
            raise AssertionError(
                "panel d renders mark styles that its key does not define: "
                f"{sorted(map(str, rendered - key_styles))}")

        # ------------------------------------------- connector contract
        # No connector may leave its anchor or stop in white space.
        if not connectors:
            raise AssertionError("S1 drew no registered connectors")
        for item in connectors:
            if item["origin_gap_mm"] > ORIGIN_TOL_MM:
                raise AssertionError(
                    f"connector {item['name']!r} starts {item['origin_gap_mm']:.3f} "
                    "mm off its anchor")
            if item["standoff_mm"] is None:
                continue
            if not (STANDOFF_MM[0] <= item["standoff_mm"] <= STANDOFF_MM[1]):
                raise AssertionError(
                    f"connector {item['name']!r} terminates "
                    f"{item['standoff_mm']:.3f} mm from its target, outside the "
                    f"{STANDOFF_MM[0]}-{STANDOFF_MM[1]} mm stand-off band")
        if any(item["head"] and item["name"].startswith("c_contains")
               for item in connectors):
            raise AssertionError("containment is drawn as a flow arrow")

        # ------------------------------------- caption residency contract
        # Manuscript/SI prose is deliberately outside the public code-and-data
        # release.  The retained caption registry therefore carries the
        # interpretation boundaries required by the compact encodings.
        caption_source = (SUPP / "captions_si.md").read_text(encoding="utf-8")
        caption_rows = [
            line for line in caption_source.splitlines()
            if line.startswith("| Fig. S1 |")
        ]
        if len(caption_rows) != 1:
            raise AssertionError("captions_si.md must contain one Fig. S1 row")
        caption = " ".join(caption_rows[0].split())
        CAPTION_BINDINGS = (
            "Every count names its hierarchy unit",
            "bar length is proportional only within the two declared scales",
            "tier source and shared-provenance-block counts are not disjoint",
            "never-counted hierarchy levels are hatched and carry no value",
            "facility stub is metadata coverage rather than a unit count",
            "hierarchy counts are not independent cells, facilities or replications",
            "facility identifiers do not establish independence",
            "analysed populations are nested rather than disjoint",
            "excluded candidates lie off the analysed flow and contribute no "
            "displayed result or validation value",
        )
        absent = [phrase for phrase in CAPTION_BINDINGS if phrase not in caption]
        if absent:
            raise AssertionError(
                "the S1 caption lost required interpretation text: "
                + "; ".join(repr(p) for p in absent))

        # --------------------------------------- rendered geometry contract
        # The panel indices and the panel ink boxes are verified on the
        # rendered artwork, not on the requested coordinates.
        fig.canvas.draw()
        panel_ink = {}
        for key, ax in (("a", ax_a), ("b", ax_b), ("c", ax_c), ("d", ax_d)):
            box = ax.get_tightbbox(rend)
            scale = fc.MM_PER_INCH / fig.dpi
            panel_ink[key] = (box.x0 * scale, box.y0 * scale,
                              box.x1 * scale, box.y1 * scale)
        index_offset = {key: round(panel_ink[key][0]
                                   - ink_mm(letter_art[key])[2], 3)
                        for key in panel_ink}
        if (max(index_offset.values()) - min(index_offset.values()) > 0.45
                or min(index_offset.values()) < 3.5
                or max(index_offset.values()) > 5.2):
            raise AssertionError(
                f"panel indices are not on one measured line: {index_offset}")
        if min(box[0] for box in panel_ink.values()) < 1.5:
            raise AssertionError("panel ink runs into the left canvas edge")
        if max(box[2] for box in panel_ink.values()) > W - 1.5:
            raise AssertionError("panel ink runs into the right canvas edge")
        if min(box[1] for box in panel_ink.values()) < 1.5:
            raise AssertionError("panel ink runs into the bottom canvas edge")
        letter_top = max(ink_mm(item)[3] for item in letter_art.values())
        if letter_top > H - 1.5:
            raise AssertionError(
                f"the panel-index top margin is only {H - letter_top:.3f} mm")
        if RIGHT_LETTER_X - panel_ink["b"][2] < 6.0:
            raise AssertionError(
                "the column gutter is only "
                f"{RIGHT_LETTER_X - panel_ink['b'][2]:.2f} mm")

        # ------------------------------------------- Source Data and bundle
        panel_a = pd.DataFrame(a_rows)
        panel_b = pd.DataFrame([
            dict(level=key, unit=name,
                 count_or_status=(str(total) if total is not None
                                  else "not counted as an analysis unit"),
                 counted_as_analysis_unit=total is not None,
                 measured_or_laboratory_profile="" if n_m is None else n_m,
                 digitized="" if n_d is None else n_d,
                 note=((status + f" ({fac_text})"
                        if key == "physical_measurement_facility" else status)
                       if status is not None
                       else f"{n_m} measured/laboratory-profile + "
                            f"{n_d} digitized"))
            for key, name, total, n_m, n_d, status in rungs])
        panel_c = pd.DataFrame(
            [dict(population=f"broad supporting pool ({UNION_TIER})",
                  relation="union of the four nested rows", **n_meas)]
            + [dict(population=name, relation="nested within the union row",
                    **counts) for name, counts in pop_units]
            + [dict(population="nested-K cohort",
                    relation=f"attrition step on the {nk_cand} candidate curves",
                    curves=nk_keep, groups=nk_keep, sources="", blocks="")])
        panel_d = dup.copy()
        panel_d["handling"] = [
            MENDELEY_DISPLAY_HANDLING if str(i) == MENDELEY_ITEM else str(h)
            for i, h in zip(panel_d["item"], panel_d["handling"])]
        panel_d["status_flag"] = [STATUS[str(i)] for i in dup["item"]]
        minimum_font = fc.observed_min_font(fig)
        if minimum_font < 5.5 - 1e-9:
            raise AssertionError(
                f"S1 final-size text below 5.5 pt: {minimum_font:.3f}")
        src = SDIR / "Supplementary_Figure_S1_source_data.csv"
        fc.write_source_data(
            [("panel_a_tiers", GATE / "registries" / "evidence_tier_registry.csv",
              panel_a),
             ("panel_b_hierarchy_levels",
              GATE / "tables" / "SI_table_S2_hierarchy.csv", panel_b),
             ("panel_c_populations",
              GATE / "tables" / "SI_table_S2_hierarchy.csv", panel_c),
             ("panel_c_eligibility",
              GATE / "tables" / "SI_table_S3_eligibility.csv", elig),
             ("panel_c_excluded", SDIR / "SI_Table_S1B_excluded_master.csv",
              excluded[["candidate_id", "exclusion_status"]]),
             ("panel_d_duplicates",
              GATE / "tables" / "SI_table_S6_duplicate_audit.csv", panel_d)],
            src)
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S1", output_dir=FDIR,
            source_inputs=[GATE / "tables" / "SI_table_S2_hierarchy.csv",
                           GATE / "registries" / "evidence_tier_registry.csv",
                           GATE / "registries" / "facility_relation_registry.csv",
                           GATE / "tables" / "SI_table_S3_eligibility.csv",
                           GATE / "tables" / "SI_table_S6_duplicate_audit.csv",
                           SDIR / "SI_Table_S1A_provenance_master.csv",
                           SDIR / "SI_Table_S1B_excluded_master.csv"],
            source_data_path=src, script_path=Path(__file__),
            assertions={"analysed_sources": int(n_sources),
                        "excluded_candidates": int(len(excluded)),
                        "hierarchy_records": int(len(hier)),
                        "measured_units": n_meas, "digitized_units": n_digi,
                        "tier_sum_sources": int(tier_sum["sources"]),
                        "tier_sum_blocks": int(tier_sum["blocks"]),
                        "facility_established_records": n_fac,
                        "all_units": n_all,
                        "t5_alkaline_tier_units": t5_alk,
                        "analysed_population_partition": {
                            name: counts for name, counts in pop_units},
                        "schneider_archive_units": {
                            "archive_members": n_arch,
                            "unique_records_counted": n_uniq,
                            "bit_identical_removed": n_dupe,
                        },
                        "huang_inventory_units": {
                            "publications": n_huang_pub,
                            "catalyst_configurations": n_huang_cfg,
                            "counted": 0,
                        },
                        "nested_k_units": {
                            "candidate_curves": nk_cand,
                            "excluded_curves": nk_drop,
                            "eligible_curves": nk_keep,
                            "eligible_groups": nk_keep,
                            "curve_group_relation": "one-to-one",
                        },
                        "excluded_status": {
                            "candidates": int(len(excluded)),
                            "scope": "excluded from all analysed populations",
                        },
                        "mendeley_row_units": {
                            "raw_rows": 721439,
                            "retained_iv_points": 1080,
                            "scenario_expanded_evaluation_rows": 29160,
                        },
                        "displayed_role_qualifiers": {
                            row["tier"]: f"{row['displayed_venue']} — "
                                         f"{row['displayed_qualifiers']}"
                            for row in a_rows},
                        "panel_index_offset_mm": index_offset,
                        "panel_d_states": {
                            "defined_in_key": [name for name, _, _, _ in D_STATES],
                            "state_count": len(D_STATES),
                            "drawn_style_count": len(d_drawn),
                            "row_states": {item: list(states) for item, states
                                           in D_ROW_STATE.items()},
                            "key_span_mm": list(key_span),
                            "key_centre_mm": round(sum(key_span) / 2.0, 3),
                            "key_baseline_mm": round(D_KEY, 3),
                            "key_rule_mm": round(D_RULE, 3),
                        },
                        "connectors": {
                            "count": len(connectors),
                            "standoff_band_mm": list(STANDOFF_MM),
                            "measured": {item["name"]: item["standoff_mm"]
                                         for item in connectors},
                            "origin_gap_mm": {item["name"]:
                                              item["origin_gap_mm"]
                                              for item in connectors},
                        },
                        "canvas_height_mm": H,
                        "minimum_font_pt_observed": minimum_font})
    print("S1 done")


# =========================================================================== S2
def fig_s2() -> None:
    """Complete matched-support placement family and region-confounded diagnostic.

    Panel titles are intentionally absent: every description lives in the
    caption and only honesty tags, decode keys and counts remain inside the
    panels.  Both contrast families are drawn as the same complete
    six-arm-by-three-anchor-count grid so that no cell can go missing
    silently.  Three non-value states are kept visually distinct: the
    algebraically inadmissible free fit at K=2 is a pale-warm slot with a
    vermillion outline; the minimum-norm arm intentionally outside the
    K=3/4 protocol is a neutral solid-grey slot; and a prediction region the
    anchors do not support is hatched grey.  None carries a marker, interval
    or axis position.  Every count, reason string and placement rule is
    derived from the frozen masters, and the re-derived configuration-group
    composition is asserted against both the frozen summary and the released
    Extended Data Fig. 7b cohort audit.
    """
    SUM_PATH = GATE / "gate1" / "gate13b_matched_support_summary.json"
    ATTR_PATH = GATE / "gate1" / "gate13_attrition_flow.csv"
    ROWS_PATH = GATE / "gate1" / "gate13b_matched_support_rows.csv"
    SPLIT_PATH = GATE / "gate1" / "gate13b_split_manifest.csv"
    ADM_PATH = GATE / "gate1" / "gate13_admissibility_matrix.csv"
    REG_PATH = GATE / "registries" / "experimental_unit_registry.csv"
    ED7_PATH = (ROOT / "results" / "publication" / "figures" / "source_data" /
                "ED_Figure8_regime_map_source_data.csv")

    summ = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    fams = summ["families"]
    attr = pd.read_csv(ATTR_PATH)
    pair = pd.read_csv(ROWS_PATH, usecols=[
        "curve_uid", "curve_group", "source", "family", "K", "arm",
        "rmse_random_mV", "rmse_span_mV", "missing_reason"])
    split = pd.read_csv(SPLIT_PATH,
                        usecols=["curve_uid", "family", "n_common_inspan"])
    adm = pd.read_csv(ADM_PATH).set_index("regime")
    reg = pd.read_csv(REG_PATH)
    ed7 = pd.read_csv(ED7_PATH)

    # ---- non-value vocabulary; none of these states is ever a plotted value --
    # Algebraically inadmissible: pale warm with vermillion outline.
    INADM_FACE = "#F6E3D7"
    # Protocol scope: deliberately not evaluated, but not algebraically
    # inadmissible.  A neutral solid slot prevents conflation with either
    # structural absence or unsupported prediction.
    SCOPE_FACE, SCOPE_EDGE = "#EEF0F2", "#6F7780"
    # Prediction region not supported by the anchors: hatched grey.
    NA_FACE, NA_EDGE = "#DCE0E4", "#8A9098"
    SUPPORT_FACE = "#DCE8F4"                    # common scoring support (a)
    CHIP_FACE, CHIP_EDGE = "#EDF3F9", "#9DBBD6"
    MIN_S2_FONT_PT = 5.5
    FS = MIN_S2_FONT_PT                         # in-panel body size (pt)
    AXIS_FS = 5.6                               # axis-label size (pt)
    LETTER_PT = 8.0                             # panel-index size (pt)
    W, H = fc.FULL_WIDTH_MM, 150.0
    K_VALS = (2, 3, 4)
    ARMS = list(ARM_LABEL)
    # Row labels must read as chart labels rather than prose, so sentence case
    # is applied to the canonical arm names at draw time only.  ARM_LABEL is
    # shared registered vocabulary and is never edited here; the round trip
    # below fails the build if this display map ever renames a quantity.
    ROW_LABEL = {arm: name[:1].upper() + name[1:]
                 for arm, name in ARM_LABEL.items()}
    if ({arm: name[:1].lower() + name[1:] for arm, name in ROW_LABEL.items()}
            != dict(ARM_LABEL)):
        raise AssertionError("the S2 row-label display map is not sentence case")
    KIND_SUFFIX = {"F4a": "span_vs_random", "F4b": "low_vs_span_CONFOUNDED"}
    OFF_LIMIT = 60.0                            # display limit only (mV)

    def fam_key(kind: str, K: int) -> str:
        return f"K{K}_{KIND_SUFFIX[kind]}"

    # ------------------------------------------------- re-derived composition
    chem = reg.drop_duplicates("curve_uid").set_index("curve_uid")["chemistry"]
    blocks = (reg.drop_duplicates("source_id")
              .set_index("source_id")["shared_provenance_block_id"])
    if not set(pair["curve_uid"]).issubset(set(chem.index)):
        raise AssertionError("a matched-support curve is not in the registry")
    if not set(pair["source"].astype(str)).issubset(set(blocks.index)):
        raise AssertionError("a matched-support source is not in the registry")

    def composition(frame):
        """Groups, PEM, alkaline, sources and blocks of one finite contrast."""
        finite = frame.dropna(subset=["rmse_random_mV", "rmse_span_mV"])
        per = (finite.groupby(["curve_uid", "curve_group", "source"])
               [["rmse_random_mV", "rmse_span_mV"]].median().reset_index())
        per["chemistry"] = per["curve_uid"].map(chem)
        by_group = per.groupby("curve_group")["chemistry"].agg(
            lambda values: sorted(set(values)))
        if any(len(value) != 1 for value in by_group):
            raise AssertionError("a configuration group mixes chemistries")
        pem = int(sum(1 for value in by_group if value[0] == "PEM"))
        alkaline = int(sum(1 for value in by_group if value[0] == "alkaline"))
        if pem + alkaline != len(by_group):
            raise AssertionError("chemistry composition does not close")
        return (int(len(by_group)), pem, alkaline,
                int(per["source"].nunique()),
                int(len({blocks[s] for s in per["source"].astype(str)})))

    # ------------------------------------- released Extended Data Fig. 7b set
    ed_shown = {(int(r.K), str(r.arm)) for r in
                ed7[ed7["panel"].astype(str) == "b: common-support placement"]
                .itertuples()}
    if len(ed_shown) != 5:
        raise AssertionError(
            f"Extended Data Fig. 7b displays {len(ed_shown)} contrasts, not 5")
    ed_audit = (ed7[ed7["panel"].astype(str) == "b: exact cohort audit"]
                .assign(K=lambda frame: frame["K"].astype(int)))
    ed_blocks = sorted({int(v) for v
                        in ed_audit["n_shared_provenance_blocks"]})
    if len(ed_blocks) != 1:
        raise AssertionError("the released cohort audit disagrees on blocks")
    n_blocks = ed_blocks[0]

    # --------------------------------------- complete 6-arm x 3-K state grid
    grid = {}
    for kind in ("F4a", "F4b"):
        cells = []
        for K in K_VALS:
            for arm in ARMS:
                family = fam_key(kind, K)
                sub = pair[(pair["family"] == family) & (pair["arm"] == arm)]
                if not len(sub):
                    raise AssertionError(f"no master rows for {family}::{arm}")
                cell = {"kind": kind, "K": K, "arm": arm,
                        "label": ARM_LABEL[arm], "n_pair_rows": int(len(sub)),
                        "displayed_in_ED7b": kind == "F4a"
                        and (K, arm) in ed_shown}
                key = f"{family}::{arm}"
                if key in fams:
                    entry = fams[key]
                    lo, hi = entry[
                        "descriptive_paired_diff_resampling_interval_mV"]
                    n_grp, pem, alkaline, n_src, n_blk = composition(sub)
                    if (n_grp != int(entry["n_groups"])
                            or n_src != int(entry["n_sources"])):
                        raise AssertionError(
                            f"{key}: re-derived cohort disagrees with master")
                    if n_blk != n_blocks:
                        raise AssertionError(f"{key}: {n_blk} blocks")
                    cell.update(
                        state=("degenerate"
                               if entry.get("wilcoxon_p_raw") is None
                               else "tested"),
                        diff=float(entry["diff_median_mV"]), lo=float(lo),
                        hi=float(hi), n_groups=n_grp, n_pem=pem,
                        n_alkaline=alkaline, n_sources=n_src, n_blocks=n_blk,
                        win_share_span=float(entry["win_share_span"]),
                        p_raw=entry.get("wilcoxon_p_raw"),
                        p_holm=entry.get(
                            "wilcoxon_p_holm_contract",
                            entry.get("wilcoxon_p_holm_region_confounded")),
                        n_finite=int(entry["n_paired_finite"]),
                        n_non_finite=int(entry["n_missing"]), reason="")
                else:
                    reasons = sorted({str(v) for v
                                      in sub["missing_reason"].dropna()
                                      if str(v).strip()})
                    finite = sub.dropna(
                        subset=["rmse_random_mV", "rmse_span_mV"])
                    if len(finite) or len(reasons) != 1:
                        raise AssertionError(
                            f"{key}: absent from the summary yet not wholly "
                            f"inadmissible ({len(finite)} finite, {reasons})")
                    reason = reasons[0]
                    if "K<3" in reason:
                        state = "inadmissible"
                    elif "defined at K=2 only" in reason:
                        state = "scope_na"
                    else:
                        raise AssertionError(
                            f"{key}: unclassified non-value state {reason!r}")
                    cell.update(
                        state=state, diff=float("nan"),
                        lo=float("nan"), hi=float("nan"), n_groups=None,
                        n_pem=None, n_alkaline=None, n_sources=None,
                        n_blocks=None, win_share_span=float("nan"),
                        p_raw=None, p_holm=None, n_finite=0,
                        n_non_finite=int(len(sub)), reason=reason)
                cells.append(cell)
        if len(cells) != len(ARMS) * len(K_VALS):
            raise AssertionError(f"{kind}: the display grid is not complete")
        census = {s: sum(1 for c in cells if c["state"] == s)
                  for s in ("tested", "degenerate", "inadmissible",
                            "scope_na")}
        expected = {"tested": 12, "degenerate": 3, "inadmissible": 1,
                    "scope_na": 2}
        if census != expected:
            raise AssertionError(f"{kind}: unexpected state census {census}")
        grid[kind] = cells

    holm_m = sum(1 for c in grid["F4a"] if c["p_holm"] is not None)
    if holm_m != sum(1 for c in grid["F4a"] if c["state"] == "tested"):
        raise AssertionError("the Holm family size disagrees with the cells")
    for row in ed_audit.itertuples():
        match = [c for c in grid["F4a"] if c["K"] == int(row.K)
                 and c["arm"] == str(row.arm)]
        if len(match) != 1:
            raise AssertionError(f"released audit row {row.K} is unmatched")
        cell = match[0]
        if ((cell["n_groups"], cell["n_pem"], cell["n_alkaline"])
                != (int(row.n_groups), int(row.n_groups_PEM),
                    int(row.n_groups_alkaline))):
            raise AssertionError(
                "the re-derived composition differs from Extended Data "
                f"Fig. 7b for K = {row.K} {row.arm}")
    if not all(c["displayed_in_ED7b"] for c in grid["F4a"]
               if (c["K"], c["arm"]) in ed_shown):
        raise AssertionError("an Extended Data Fig. 7b contrast is unflagged")

    # ------------------------------------------------- attrition accounting
    flow_rows = []
    for K in K_VALS:
        family = fam_key("F4a", K)
        ledger = attr[attr["family"] == family]
        if len(ledger) != 1:
            raise AssertionError(f"the attrition master lacks {family}")
        ledger = ledger.iloc[0]
        candidates = int(ledger["candidate_subsets"])
        eligible = int(ledger["support_eligible_ge2pts"])
        written = int(ledger["pair_rows_written"])
        finite = int(ledger["pair_rows_finite"])
        sub = pair[pair["family"] == family]
        if len(sub) != written:
            raise AssertionError(f"{family}: rows disagree with the ledger")
        if written != eligible * len(ARMS):
            raise AssertionError(f"{family}: rows are not one per arm")
        non_finite = sub[sub["rmse_random_mV"].isna()
                        | sub["rmse_span_mV"].isna()]
        if written - finite != len(non_finite):
            raise AssertionError(f"{family}: finite accounting is not closed")
        whole = sorted(arm for arm in ARMS
                       if int((sub["arm"] == arm).sum())
                       == int((non_finite["arm"] == arm).sum()))
        algebraic_arms, scope_arms = [], []
        for arm in whole:
            reasons = sorted({
                str(value) for value in
                sub.loc[sub["arm"] == arm, "missing_reason"].dropna()
                if str(value).strip()
            })
            if len(reasons) != 1:
                raise AssertionError(
                    f"{family}::{arm}: whole-arm absence has {reasons}")
            if "K<3" in reasons[0]:
                algebraic_arms.append(arm)
            elif "defined at K=2 only" in reasons[0]:
                scope_arms.append(arm)
            else:
                raise AssertionError(
                    f"{family}::{arm}: unclassified whole-arm absence")
        algebraic = int(sum(int((sub["arm"] == arm).sum())
                            for arm in algebraic_arms))
        scope_na = int(sum(int((sub["arm"] == arm).sum())
                           for arm in scope_arms))
        manifest = split[split["family"] == family]
        curves = int(manifest["curve_uid"].nunique())
        if candidates != len(manifest) or candidates % curves:
            raise AssertionError(f"{family}: candidates are not whole draws")
        support = manifest.loc[manifest["n_common_inspan"] >= 2,
                               "n_common_inspan"]
        if len(support) != eligible:
            raise AssertionError(f"{family}: eligible subsets disagree")
        flow_rows.append(dict(
            K=K, family=family, candidate_subsets=candidates,
            support_eligible_subsets=eligible,
            support_ineligible_subsets=candidates - eligible,
            pair_rows_written=written, pair_rows_finite=finite,
            pair_rows_non_finite=int(len(non_finite)),
            non_finite_algebraically_inadmissible_arm=algebraic,
            non_finite_protocol_scope_na_arm=scope_na,
            non_finite_rank_deficient=(
                int(len(non_finite)) - algebraic - scope_na),
            algebraically_inadmissible_arms="|".join(
                ARM_LABEL[arm] for arm in algebraic_arms),
            protocol_scope_na_arms="|".join(
                ARM_LABEL[arm] for arm in scope_arms),
            candidate_curves=curves,
            random_draws_per_curve=candidates // curves,
            scored_points_median=float(support.median()),
            scored_points_min=int(support.min()),
            scored_points_max=int(support.max())))
    flow = pd.DataFrame(flow_rows)
    draws = sorted(set(flow["random_draws_per_curve"]))
    if len(draws) != 1:
        raise AssertionError(f"the random-draw count varies with K: {draws}")
    n_draws = int(draws[0])

    # ------------------------------------------------------- placement rules
    def placement(regime):
        return str(adm.loc[regime, "placement"])

    K_SCHEMATIC = 3
    rail_rule = {
        "spanning": placement(f"fewshot_K{K_SCHEMATIC}_span"),
        "random": placement(f"random_K{K_SCHEMATIC}"),
        "low-current": placement(f"extrap_low{K_SCHEMATIC}"),
    }

    # =========================================================== the figure
    with mpl.rc_context({"hatch.linewidth": 0.5}):
        fig = fc.make_figure(H)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        def ax_mm(left, bottom, width, height):
            return fig.add_axes([left / W, bottom / H, width / W, height / H])

        def text_mm(string, fs, **kwargs):
            """Rendered size (mm) of a string at final size."""
            probe = fig.text(0.5, 0.5, string, fontsize=fs, **kwargs)
            box = probe.get_window_extent(renderer)
            probe.remove()
            return (box.width / fig.dpi * fc.MM_PER_INCH,
                    box.height / fig.dpi * fc.MM_PER_INCH)

        def ink_mm(artist):
            """Rendered bounding box of one artist in figure millimetres."""
            box = artist.get_window_extent(renderer)
            scale = fc.MM_PER_INCH / fig.dpi
            return (box.x0 * scale, box.y0 * scale,
                    box.x1 * scale, box.y1 * scale)

        def letter(x_mm, y_mm, text):
            return fig.text(x_mm / W, y_mm / H, text, ha="left", va="bottom",
                            fontsize=LETTER_PT, fontweight="bold",
                            color=C["ink"])

        def to_frac(left_mm, width_mm):
            return lambda position: (position - left_mm) / width_mm

        def tag(ax, x, y, text, *, face=CHIP_FACE, edge=CHIP_EDGE, colour=None,
                ha="center", fs=FS, zorder=6):
            ax.text(x, y, text, ha=ha, va="center", fontsize=fs,
                    color=colour or C["ink"], zorder=zorder, linespacing=1.15,
                    bbox={"boxstyle": "round,pad=0.24", "facecolor": face,
                          "edgecolor": edge, "linewidth": 0.5})

        # ------------------------------------------------- the millimetre grid
        # Every column, baseline and panel index is derived from rendered type,
        # so the four panel indices sit at one measured distance from their own
        # content and the two panel rows keep shared bottom baselines.
        PAD_MM = 3.0 / 72.0 * fc.MM_PER_INCH        # tick_params(pad=3) in mm
        XLAB_PAD_MM = 3.0 / 72.0 * fc.MM_PER_INCH   # panel-a x/y label pad
        LETTER_GAP = 4.30        # panel index to its panel's leftmost ink (mm)
        LEFT_INK = 8.0           # common left ink line of panels a and c
        LEFT_R = 80.0            # right edge of the left column
        RIGHT_LETTER_X = 88.0    # common left line of the b and d indices
        LET_LIFT = 0.9           # index baseline above its panel's content top
        ROW1_TOP = H - 5.5       # content top of the a / b row
        FOOT_TOP_BASE = 81.5     # shared bottom ink baseline of the a / b row
        FOOT_BOT_BASE = 11.0     # shared bottom ink baseline of the c / d row
        DECODE = {
            "F4a": "← random lower error          spanning lower error →",
            "F4b": "← low-current lower error          spanning lower error →"}
        DECODE_MM = 7.5          # decode strip top, below the axis (mm)
        FOOT_STACK = DECODE_MM + max(text_mm(line, FS)[1]
                                     for line in DECODE.values())
        AX_H = ROW1_TOP - FOOT_TOP_BASE - FOOT_STACK
        ROW2_TOP = FOOT_BOT_BASE + FOOT_STACK + AX_H
        letter_w = max(text_mm(char, LETTER_PT)[0] for char in "abcd")
        LEFT_LETTER_X = LEFT_INK - LETTER_GAP - letter_w

        # ------------------------------------------------------------ panel a
        letter_artist = {"a": letter(LEFT_LETTER_X, ROW1_TOP + LET_LIFT, "a")}
        panel_axes = {"a": [], "b": [], "c": [], "d": []}
        dense = np.linspace(0.05, 1.0, 240)
        raw = 0.34 * np.log10(dense / 0.045) + 0.30 * dense
        curve = 0.17 + 0.72 * (raw - raw.min()) / (raw.max() - raw.min())
        idx = np.linspace(6, 232, 12).round().astype(int)
        jj, vv = dense[idx], curve[idx]
        n_pts = len(jj)
        rail_sel = {"spanning": [0, 1, n_pts - 1],
                    "random": [3, 6, 9],
                    "low-current": [0, 1, 2]}
        rail_style = {"spanning": ("s", True), "random": ("o", False),
                      "low-current": ("^", True)}
        rails = list(rail_sel)
        support_lo = max(jj[rail_sel["spanning"]].min(),
                         jj[rail_sel["random"]].min())
        support_hi = min(jj[rail_sel["spanning"]].max(),
                         jj[rail_sel["random"]].max())
        held_out = [i for i in range(n_pts)
                    if i not in set(rail_sel["spanning"])
                    | set(rail_sel["random"])]
        scored = [i for i in held_out if support_lo <= jj[i] <= support_hi]
        x_lim = (dense[0] - 0.02, 1.02)
        # The rail names are the widest ink on this panel's left, so they set
        # the axis origin and, with it, the left ink line the index attaches to.
        A_L = LEFT_INK + max(text_mm(name, FS)[0] for name in rails) + PAD_MM
        A_W = LEFT_R - A_L
        A0_H, A_GAP = 32.0, 4.0
        # The rail axis is closed on the shared bottom baseline of this row.
        A1_B = (FOOT_TOP_BASE + XLAB_PAD_MM
                + text_mm("current density (schematic)", AXIS_FS)[1])
        A1_H = ROW1_TOP - A0_H - A_GAP - A1_B

        ax = ax_mm(A_L, ROW1_TOP - A0_H, A_W, A0_H)
        panel_axes["a"].append(ax)
        ax.add_patch(Rectangle((support_lo, 0.0), support_hi - support_lo, 1.0,
                               transform=ax.get_xaxis_transform(),
                               facecolor=SUPPORT_FACE, edgecolor="none",
                               zorder=0))
        ax.plot(dense, curve, color=C["light_grey"], lw=1.2, zorder=1)
        ax.scatter(jj, vv, s=9, marker="o", facecolor=C["white"],
                   edgecolor=C["grey"], linewidth=0.6, zorder=3)
        ax.scatter(jj[scored], vv[scored], s=11, marker="o",
                   facecolor=C["ink"], edgecolor=C["white"], linewidth=0.4,
                   zorder=4)
        for edge in (support_lo, support_hi):
            ax.axvline(edge, color=CHIP_EDGE, lw=0.5, ls=(0, (2, 2)), zorder=2)
        tag(ax, x_lim[0] + 0.02, 0.93, "SCHEMATIC · not measured",
            face=C["white"], edge=C["vermillion"], colour=C["vermillion"],
            ha="left")
        ax.text(jj[scored].mean(), 0.05,
                f"scored held-out points ({len(scored)} shown)",
                ha="center",
                va="center", fontsize=FS, color=C["ink"], zorder=5,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": C["white"],
                      "edgecolor": "none"})
        ax.set_xlim(*x_lim)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel("cell voltage (schematic)", fontsize=AXIS_FS)
        # Both halves of panel a are closed on one flush left ink line, so the
        # panel index attaches to a single edge instead of floating.
        ax.yaxis.set_label_coords((LEFT_INK - A_L) / A_W, 0.5)
        fig.canvas.draw()
        ax.yaxis.set_label_coords(
            (LEFT_INK - A_L + LEFT_INK - ink_mm(ax.yaxis.label)[0]) / A_W, 0.5)
        fc.clean_axis(ax)

        ax = ax_mm(A_L, A1_B, A_W, A1_H)
        panel_axes["a"].append(ax)
        ax.add_patch(Rectangle((support_lo, 0.0), support_hi - support_lo, 1.0,
                               transform=ax.get_xaxis_transform(),
                               facecolor=SUPPORT_FACE, edgecolor="none",
                               zorder=0))
        for position, name in zip((2, 1, 0), rails):
            sel = rail_sel[name]
            marker, filled = rail_style[name]
            ax.plot([x_lim[0] + 0.01, x_lim[1] - 0.01], [position] * 2,
                    color=C["light_grey"], lw=0.6, zorder=1,
                    solid_capstyle="butt")
            ax.plot([jj[sel].min(), jj[sel].max()], [position] * 2,
                    color=C["grey"], lw=1.4, zorder=2, solid_capstyle="butt")
            if name == "low-current":
                ax.add_patch(Rectangle(
                    (jj[sel].max(), position - 0.30),
                    x_lim[1] - 0.01 - jj[sel].max(), 0.60, facecolor=NA_FACE,
                    edgecolor=NA_EDGE, linewidth=0.0, hatch="////",
                    zorder=1.5))
                # A translucent plaque keeps the wording crisp over the hatch
                # without breaking its texture (suite idiom).
                ax.text((jj[sel].max() + x_lim[1]) / 2, position,
                         "outside low-current anchor span (d)",
                        ha="center", va="center", fontsize=FS, color=C["ink"],
                        zorder=4,
                        bbox={"boxstyle": "round,pad=0.2",
                              "facecolor": C["white"], "edgecolor": "none",
                              "alpha": 0.88})
            ax.scatter(jj[sel], [position] * len(sel), s=13, marker=marker,
                       facecolor=C["ink"] if filled else C["white"],
                       edgecolor=C["ink"], linewidth=0.6, zorder=4)
        for edge in (support_lo, support_hi):
            ax.axvline(edge, color=CHIP_EDGE, lw=0.5, ls=(0, (2, 2)), zorder=2)
        ax.annotate("", xy=(support_lo, -0.62), xytext=(support_hi, -0.62),
                    arrowprops={"arrowstyle": "|-|,widthA=0.22,widthB=0.22",
                                "lw": 0.6, "color": CHIP_EDGE,
                                "shrinkA": 0, "shrinkB": 0})
        ax.text((support_lo + support_hi) / 2, -1.08,
                "common scoring support\nheld out and in-span for both arms",
                ha="center", va="center", fontsize=FS, color=C["ink"],
                linespacing=1.15)
        ax.set_xlim(*x_lim)
        ax.set_ylim(-1.55, 2.45)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(rails, fontsize=FS)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xticks([])
        ax.set_xlabel("current density (schematic)", fontsize=AXIS_FS,
                      labelpad=3.0)
        fc.clean_axis(ax)

        # -------------------------------------------------------- panels b, d
        # Column grid: rotated K rail, block bracket, row labels, plotting
        # field, group-count column.  The K rail is the leftmost ink of both
        # forests and is what their panel indices attach to.
        K_TEXT_W = text_mm("$K$ = 2", FS)[0]
        K_RAIL_W = text_mm("$K$ = 2", FS, rotation=90)[0]
        KCOL_MM = RIGHT_LETTER_X + letter_w + LETTER_GAP + K_RAIL_W / 2.0
        BRACKET_MM = KCOL_MM + 2.2
        LABEL_MM = KCOL_MM + 4.7
        LABEL_W = max(text_mm(ROW_LABEL[arm], FS)[0] for arm in ARMS)
        STAR_X = {arm: LABEL_MM + text_mm(ROW_LABEL[arm], FS)[0]
                  + text_mm(" ", FS)[0] for arm in ARMS}
        FIELD_L = LABEL_MM + LABEL_W + 2.6
        N_COL_MM = W - 4.0 - text_mm("(PEM + alkaline)", FS)[0]
        FIELD_W = N_COL_MM - 1.3 - FIELD_L
        RULE_L, RULE_R = LABEL_MM - 1.0, W - 4.0
        N_ROWS = len(ARMS) * len(K_VALS)
        # Rows keep a tight within-block pitch and are separated between anchor
        # counts by a full row unit plus a gap and a light rule.  No fill is
        # used for the separation, so it can never be read as a value.
        BLOCK_GAP = 1.10
        BLOCK_STEP = len(ARMS) + BLOCK_GAP
        ROWS_TOP = (len(K_VALS) - 1) * BLOCK_STEP + (len(ARMS) - 1)
        HEADER_Y = ROWS_TOP + 1.70

        def row_y(index):
            block, within = divmod(index, len(ARMS))
            return ROWS_TOP - block * BLOCK_STEP - within

        def family_panel(kind, bottom_mm, x_label, decode, tick_step,
                         *, off_limit=None, hatched=False, banner=None):
            cells = grid[kind]
            ax = ax_mm(FIELD_L, bottom_mm, FIELD_W, AX_H)
            panel_axes["b" if kind == "F4a" else "d"].append(ax)
            fx = to_frac(FIELD_L, FIELD_W)
            trans = ax.get_yaxis_transform()
            shown = [c for c in cells if c["state"] in ("tested", "degenerate")
                     and (off_limit is None or abs(c["diff"]) <= off_limit)]
            lo = min([0.0] + [c["lo"] for c in shown])
            hi = max([0.0] + [c["hi"] for c in shown])
            span = hi - lo
            x0, x1 = lo - 0.055 * span, hi + 0.055 * span
            ax.set_xlim(x0, x1)
            ax.set_ylim(-0.95, ROWS_TOP + 2.55)
            if hatched:
                ax.add_patch(Rectangle(
                    (0.0, 0.0), 1.0, 1.0, transform=ax.transAxes,
                    facecolor="none", edgecolor=NA_EDGE, linewidth=0.0,
                    hatch="//", zorder=0.3))
            n_off = 0
            for index, cell in enumerate(cells):
                y = row_y(index)
                colour = ARM_COLOR[cell["arm"]]
                ax.text(fx(LABEL_MM), y, ROW_LABEL[cell["arm"]],
                        ha="left", va="center", fontsize=FS, transform=trans,
                        clip_on=False)
                if cell["displayed_in_ED7b"]:
                    # The cross-reference flag sits in a measured column one
                    # word-space after its own label, never at a ragged offset.
                    ax.text(fx(STAR_X[cell["arm"]]), y, "*", ha="left",
                            va="center", fontsize=FS, transform=trans,
                            clip_on=False)
                if cell["state"] in ("inadmissible", "scope_na"):
                    is_structural = cell["state"] == "inadmissible"
                    ax.add_patch(Rectangle(
                        (0.025, y - 0.40), 0.95, 0.80, transform=trans,
                        facecolor=INADM_FACE if is_structural else SCOPE_FACE,
                        edgecolor=(C["vermillion"] if is_structural
                                   else SCOPE_EDGE),
                        linewidth=0.5, zorder=1))
                    words = ("N/A · free fit undefined at $K$ = 2"
                             if is_structural
                             else "N/A · protocol scope: $K$ = 2 only")
                    ax.text(0.5, y, words, ha="center", va="center",
                             fontsize=FS, color=C["ink"], transform=trans,
                             zorder=3)
                    continue
                ax.text(fx(N_COL_MM), y,
                        f"{cell['n_groups']} ({cell['n_pem']} + "
                        f"{cell['n_alkaline']})", ha="left", va="center",
                        fontsize=FS, color=C["grey"], transform=trans,
                        clip_on=False)
                if cell["state"] == "degenerate":
                    ax.scatter([cell["diff"]], [y], s=15,
                               marker=ARM_MARK[cell["arm"]],
                               facecolor=C["white"], edgecolor=colour,
                               linewidth=0.8, zorder=3)
                    # Place the tag on whichever side of the zero marker is
                    # empty in this family, so it never crosses a row label.
                    if (0.0 - x0) > (x1 - 0.0):
                        anchor, align = -0.045 * span, "right"
                    else:
                        anchor, align = 0.045 * span, "left"
                    ax.text(anchor, y, "0 by construction; outside Holm",
                            ha=align, va="center", fontsize=FS,
                            color=C["grey"], zorder=3,
                            bbox={"boxstyle": "round,pad=0.18",
                                  "facecolor": C["white"],
                                  "edgecolor": "none"})
                    continue
                if off_limit is not None and abs(cell["diff"]) > off_limit:
                    n_off += 1
                    ax.scatter([x0 + 0.022 * span], [y], s=15, marker="<",
                               color=colour, zorder=3)
                    ax.text(x0 + 0.085 * span, y,
                            ("off scale "
                             f"{cell['diff']:+,.1f} mV "
                             f"[{cell['lo']:,.1f}, {cell['hi']:,.1f}]")
                            .replace("-", "−"),
                            ha="left", va="center", fontsize=FS, color=colour,
                            zorder=3,
                            bbox={"boxstyle": "round,pad=0.18",
                                  "facecolor": C["white"],
                                  "edgecolor": "none"})
                    continue
                # The interval is drawn ABOVE its open marker, and the caps are
                # sized in points, so a descriptive range narrower than the
                # glyph still reads through it (free target-only fit, K = 4).
                ax.errorbar(
                    cell["diff"], y,
                    xerr=np.asarray([[cell["diff"] - cell["lo"]],
                                     [cell["hi"] - cell["diff"]]]),
                    fmt="none", ecolor=C["ink"], elinewidth=0.7,
                    capsize=2.8, capthick=0.7, zorder=5)
                ax.plot(cell["diff"], y, ARM_MARK[cell["arm"]], ms=3.8,
                        mfc=C["white"], mec=colour, mew=0.9, zorder=4)
            cap = 0.9 / FIELD_W          # bracket end cap, in axes fractions
            for block in range(len(K_VALS)):
                top = row_y(block * len(ARMS)) + 0.5
                base = row_y(block * len(ARMS) + len(ARMS) - 1) - 0.5
                ax.plot([fx(BRACKET_MM)] * 2, [base, top], color=C["grey"],
                        lw=0.7, solid_capstyle="butt", transform=trans,
                        clip_on=False, zorder=2)
                for end in (base, top):
                    ax.plot([fx(BRACKET_MM), fx(BRACKET_MM) + cap], [end] * 2,
                            color=C["grey"], lw=0.7, solid_capstyle="butt",
                            transform=trans, clip_on=False, zorder=2)
                ax.text(fx(KCOL_MM), (base + top) / 2,
                        f"$K$ = {K_VALS[block]}", rotation=90, ha="center",
                        va="center", fontsize=FS, transform=trans,
                        clip_on=False)
                if block:
                    # A hairline in the inter-block gap, run across the label
                    # and count columns as well as the field: it separates
                    # blocks without any fill that could read as a value.
                    ax.plot([fx(RULE_L), fx(RULE_R)],
                            [row_y(block * len(ARMS))
                             + (1.0 + BLOCK_GAP) / 2.0] * 2,
                            color=C["light_grey"], lw=0.5, transform=trans,
                            solid_capstyle="butt", clip_on=False, zorder=0.2)
            ax.axvline(0.0, color=C["grey"], lw=0.6, ls=":", zorder=1.6)
            ax.text(fx(N_COL_MM), HEADER_Y, "$n$ groups\n(PEM + alkaline)",
                    ha="left", va="center", fontsize=FS, color=C["grey"],
                    linespacing=1.1, transform=trans, clip_on=False)
            if banner is not None:
                tag(ax, x0 + 0.025 * span, HEADER_Y, banner,
                    face=C["white"], edge=C["vermillion"],
                    colour=C["vermillion"], ha="left")
            ax.set_yticks([])
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(tick_step))
            ax.set_xlabel(x_label, fontsize=AXIS_FS, labelpad=2.0)
            ax.text(0.5, -DECODE_MM / AX_H, decode, transform=ax.transAxes,
                    ha="center", va="top", fontsize=FS, color=C["grey"])
            fc.clean_axis(ax)
            return n_off

        letter_artist["b"] = letter(RIGHT_LETTER_X, ROW1_TOP + LET_LIFT, "b")
        n_off_f4a = family_panel(
            "F4a", ROW1_TOP - AX_H,
            "median paired difference, random $-$ spanning (mV)",
            DECODE["F4a"], 10.0, off_limit=OFF_LIMIT)
        letter_artist["d"] = letter(RIGHT_LETTER_X, ROW2_TOP + LET_LIFT, "d")
        n_off_f4b = family_panel(
            "F4b", ROW2_TOP - AX_H,
            "median paired difference, low-current $-$ spanning (mV)",
            DECODE["F4b"], 50.0, hatched=True,
            banner="F4b · REGION-CONFOUNDED")
        if n_off_f4a != 1 or n_off_f4b != 0:
            raise AssertionError(
                f"off-scale rows changed: F4a {n_off_f4a}, F4b {n_off_f4b}")

        # ------------------------------------------------------------ panel c
        # The two accounting units are stacked as one ladder so that the K rows
        # of the funnel sit on the same left spine as each other and carry the
        # same K ladder as panels b and d.
        letter_artist["c"] = letter(LEFT_LETTER_X, ROW2_TOP + LET_LIFT, "c")
        LANE_L = LEFT_INK + K_TEXT_W + PAD_MM
        LANE_W = LEFT_R - LANE_L
        LANE_GAP, BAR_H, DIRECT_DY = 4.5, 0.52, 0.36
        LANE_STACK = (mpl.rcParams["xtick.major.size"]
                      + mpl.rcParams["xtick.major.pad"] + 2.0
                      ) / 72.0 * fc.MM_PER_INCH + text_mm("1,500", 5.8)[1]
        CAPTION_H = text_mm("one\ntwo\nthree", AXIS_FS, linespacing=1.3)[1]
        LANE_H = (ROW2_TOP - FOOT_BOT_BASE
                  - 2.0 * (LANE_STACK + CAPTION_H) - LANE_GAP) / 2.0

        def lane(top_mm, segments, decode, x_max, x_label, tick_step):
            ax = ax_mm(LANE_L, top_mm - LANE_H, LANE_W, LANE_H)
            panel_axes["c"].append(ax)
            per_unit = LANE_W / x_max                 # mm of bar per count
            for index, K in enumerate(K_VALS):
                y = (len(K_VALS) - 1) - index
                start = 0.0
                for slot, (value, face, edge, ink) in enumerate(segments(K)):
                    if value <= 0:
                        raise AssertionError(
                            f"panel c: non-positive segment at K = {K}")
                    ax.barh(y, value, left=start, height=BAR_H,
                            facecolor=face, edgecolor=edge, linewidth=0.5,
                            zorder=2)
                    count = f"{value:,}"
                    width_mm = text_mm(count, FS)[0]
                    if value * per_unit >= width_mm + 1.6:
                        ax.text(start + value / 2.0, y, count, ha="center",
                                va="center", fontsize=FS, color=ink, zorder=3)
                    else:
                        ax.text(start + value + 0.7 / per_unit, y, count,
                                ha="left", va="center", fontsize=FS,
                                color=C["ink"], zorder=3)
                    if index == 0:
                        # Direct labels on the first bar decode both segment
                        # kinds without a colour-only key.
                        ax.text(start + value / 2.0, y + DIRECT_DY, decode[slot],
                                ha="center", va="bottom", fontsize=FS,
                                color=C["ink"], zorder=3)
                    start += value
            ax.set_xlim(0.0, x_max)
            ax.set_ylim(-0.62, len(K_VALS) - 1 + 1.05)
            ax.set_yticks(list(range(len(K_VALS))))
            ax.set_yticklabels([f"$K$ = {K}" for K in reversed(K_VALS)],
                               fontsize=FS)
            ax.tick_params(axis="y", length=0, pad=3)
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(tick_step))
            ax.xaxis.set_major_formatter(
                mpl.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
            ax.set_xlabel(x_label, fontsize=AXIS_FS, labelpad=2.0,
                          linespacing=1.3)
            fc.clean_axis(ax)
            return ax

        # Both dropped categories are COUNTS, so they are drawn neutral-grey
        # outline-only.  This count encoding is intentionally different from
        # every non-value state in panels b and d.
        def subset_segments(K):
            row = flow[flow["K"] == K].iloc[0]
            return ((int(row["support_eligible_subsets"]), C["blue"],
                     C["blue"], C["white"]),
                    (int(row["support_ineligible_subsets"]), C["white"],
                     NA_EDGE, C["ink"]))

        def row_segments(K):
            row = flow[flow["K"] == K].iloc[0]
            return ((int(row["pair_rows_finite"]), C["teal"], C["teal"],
                     C["white"]),
                    (int(row["pair_rows_non_finite"]), C["white"],
                     NA_EDGE, C["ink"]))

        lane_a = lane(ROW2_TOP, subset_segments,
                      ("support-eligible", "support-ineligible"),
                      float(flow["candidate_subsets"].max()) * 1.06,
                      "candidate subsets $\\rightarrow$\nsupport-eligible "
                      "subsets\n(unit: curve $\\times$ random draw)", 200)
        lane_b = lane(ROW2_TOP - LANE_H - LANE_STACK - CAPTION_H - LANE_GAP,
                      row_segments, ("finite", "non-finite"),
                      float(flow["pair_rows_written"].max()) * 1.06,
                      "pair rows written $\\rightarrow$\nfinite pair rows\n"
                      "(unit: arm $\\times$ support-eligible subset)", 1000)
        # The unit captions are multi-line mathtext, so the lane heights are
        # re-solved from the rendered stack: the ladder then closes exactly on
        # the shared bottom baseline of this row.
        fig.canvas.draw()
        scale = fc.MM_PER_INCH / fig.dpi
        stack_a, stack_b = (item.get_position().y0 * H
                            - item.get_tightbbox(renderer).y0 * scale
                            for item in (lane_a, lane_b))
        lane_h = (ROW2_TOP - FOOT_BOT_BASE
                  - stack_a - stack_b - LANE_GAP) / 2.0
        for item, top in ((lane_a, ROW2_TOP),
                          (lane_b, ROW2_TOP - lane_h - stack_a - LANE_GAP)):
            item.set_position([LANE_L / W, (top - lane_h) / H,
                               LANE_W / W, lane_h / H])

        # ------------------------------------------- shared figure-level key
        # Entry by entry, every state decoded here occurs in panel d as well as
        # in panels a and b: d carries the same tested markers and descriptive
        # ranges, the same structurally inadmissible and protocol-scope slots,
        # and the same hatched unsupported field.  The strip is therefore a
        # figure-level key and is centred on the figure width at the foot.
        # Panel-specific decodes stay with their panel: the common scoring
        # support is labelled inside panel a, the counted funnel categories are
        # direct-labelled in panel c, and the Extended Data cross-reference
        # flag occurs only in panel b.
        KEY_GLYPH_W, KEY_LINE_W = 3.0, 5.2
        KEY_TEXT_GAP, KEY_ENTRY_GAP = 1.3, 6.6
        KEY_Y, KEY_H = 5.2, 4.0
        key_entries = [
            ("interval", None, None, None,
             "tested: median + descriptive range"),
            ("slot", INADM_FACE, C["vermillion"], None,
             "structural N/A: algebraically undefined"),
            ("slot", SCOPE_FACE, SCOPE_EDGE, None,
             "protocol-scope N/A: not evaluated"),
            ("slot", NA_FACE, NA_EDGE, "////",
             "unsupported prediction region"),
        ]
        key_widths = [(KEY_LINE_W if kind == "interval" else KEY_GLYPH_W)
                      + KEY_TEXT_GAP + text_mm(text, FS)[0]
                      for kind, _, _, _, text in key_entries]
        key_w = sum(key_widths) + KEY_ENTRY_GAP * (len(key_entries) - 1)
        if key_w > W - 8.0:
            raise AssertionError(f"the shared key is {key_w:.2f} mm wide")
        kax = ax_mm(0.0, KEY_Y - KEY_H / 2.0, W, KEY_H)
        kax.set_xlim(0.0, W)
        kax.set_ylim(0.0, KEY_H)
        kax.axis("off")
        key_x = (W - key_w) / 2.0
        for (kind, face, edge, hatch, text), entry_w in zip(key_entries,
                                                            key_widths):
            if kind == "interval":
                # The glyph is drawn with the panel's own interval and marker
                # settings, so the key cannot drift from what it decodes.
                kax.errorbar(key_x + KEY_LINE_W / 2.0, KEY_H / 2.0,
                             xerr=np.asarray([[KEY_LINE_W / 2.0],
                                              [KEY_LINE_W / 2.0]]),
                             fmt="none", ecolor=C["ink"], elinewidth=0.7,
                             capsize=2.8, capthick=0.7, zorder=3)
                kax.plot([key_x + KEY_LINE_W / 2.0], [KEY_H / 2.0], "o",
                         ms=3.8, mfc=C["white"], mec=C["ink"], mew=0.9,
                         zorder=4)
                text_x = key_x + KEY_LINE_W + KEY_TEXT_GAP
            else:
                kax.add_patch(Rectangle(
                    (key_x, KEY_H / 2.0 - 0.85), KEY_GLYPH_W, 1.7,
                    facecolor=face, edgecolor=edge, linewidth=0.55,
                    hatch=hatch))
                text_x = key_x + KEY_GLYPH_W + KEY_TEXT_GAP
            kax.text(text_x, KEY_H / 2.0, text, ha="left", va="center",
                     fontsize=FS, color=C["ink"])
            key_x += entry_w + KEY_ENTRY_GAP

        # ------------------------------------- rendered geometry contract
        # The panel indices and the two row baselines are verified on the
        # rendered artwork, not on the requested coordinates.
        fig.canvas.draw()

        def axes_ink(axes_list):
            boxes = [item.get_tightbbox(renderer) for item in axes_list]
            scale = fc.MM_PER_INCH / fig.dpi
            return (min(box.x0 for box in boxes) * scale,
                    min(box.y0 for box in boxes) * scale,
                    max(box.x1 for box in boxes) * scale,
                    max(box.y1 for box in boxes) * scale)

        panel_ink = {key: axes_ink(axes) for key, axes in panel_axes.items()}
        index_offset = {
            key: round(panel_ink[key][0] - ink_mm(letter_artist[key])[2], 3)
            for key in panel_ink}
        if (max(index_offset.values()) - min(index_offset.values()) > 0.45
                or min(index_offset.values()) < 3.5
                or max(index_offset.values()) > 5.2):
            raise AssertionError(
                f"panel indices are not on one measured line: {index_offset}")
        baseline = {key: round(panel_ink[key][1], 3) for key in panel_ink}
        if (abs(baseline["a"] - baseline["b"]) > 0.6
                or abs(baseline["c"] - baseline["d"]) > 0.6):
            raise AssertionError(f"row baselines are ragged: {baseline}")
        if min(box[0] for box in panel_ink.values()) < 1.5:
            raise AssertionError("panel ink runs into the left canvas edge")
        if max(box[2] for box in panel_ink.values()) > W - 1.5:
            raise AssertionError("panel ink runs into the right canvas edge")
        if panel_ink["a"][3] > H - 1.5 or panel_ink["b"][3] > H - 1.5:
            raise AssertionError("panel ink runs into the top canvas edge")
        letter_top = max(ink_mm(item)[3] for item in letter_artist.values())
        if letter_top > H - 1.5:
            raise AssertionError(
                f"the panel-index top margin is only {H - letter_top:.3f} mm")
        gutter = min(panel_ink[key][2] for key in ("a", "c"))
        if RIGHT_LETTER_X - gutter < 6.0:
            raise AssertionError(
                f"the column gutter is only {RIGHT_LETTER_X - gutter:.2f} mm")

        # ------------------------------------------- Source Data and bundle
        def frame_of(kind):
            family_size = sum(
                1 for cell in grid[kind] if cell["state"] == "tested")
            return pd.DataFrame([
                {"family": c["kind"], "K": c["K"], "arm": c["arm"],
                 "arm_display_label": c["label"], "display_state": c["state"],
                 "non_value_status_reason": c["reason"],
                 "diff_median_mV": c["diff"],
                 "descriptive_paired_diff_resampling_interval_lo_mV": c["lo"],
                 "descriptive_paired_diff_resampling_interval_hi_mV": c["hi"],
                 "n_groups": c["n_groups"], "n_groups_PEM": c["n_pem"],
                 "n_groups_alkaline": c["n_alkaline"],
                 "n_sources": c["n_sources"],
                 "n_shared_provenance_blocks": c["n_blocks"],
                 "n_pair_rows": c["n_pair_rows"],
                 "n_pair_rows_finite": c["n_finite"],
                 "n_pair_rows_non_finite": c["n_non_finite"],
                 "win_share_span": c["win_share_span"],
                 "wilcoxon_p_raw": c["p_raw"],
                 "wilcoxon_p_holm_within_family": c["p_holm"],
                 "wilcoxon_test": (
                     "two-sided Wilcoxon signed-rank on configuration-group "
                     "median paired differences"
                     if c["state"] == "tested" else ""),
                 "wilcoxon_test_unit": (
                     "configuration-group median paired difference"
                     if c["state"] == "tested" else ""),
                 "holm_family_size": family_size,
                 "p_value_status": (
                     "conditional sensitivity value; groups are not "
                     "independent physical replications"
                     if c["state"] == "tested"
                     else ("excluded: zero by construction"
                           if c["state"] == "degenerate"
                           else "not evaluated")),
                 "displayed_in_ED_Figure7b": c["displayed_in_ED7b"],
                 "off_scale_display_flag": bool(
                     c["state"] == "tested" and c["kind"] == "F4a"
                     and abs(c["diff"]) > OFF_LIMIT),
                 "off_scale_display_limit_mV": (
                     OFF_LIMIT if kind == "F4a" else float("nan"))}
                for c in grid[kind]])

        schematic = pd.DataFrame([
            {"rail": name, "placement_rule": rail_rule[name],
             "schematic_K": K_SCHEMATIC,
             "illustrated_anchor_positions": "|".join(
                 f"{jj[i]:.4f}" for i in rail_sel[name]),
             "illustrated_scored_held_out_positions": "|".join(
                 f"{jj[i]:.4f}" for i in scored),
             "note": "schematic geometry only; no measured value is plotted"}
            for name in rails])
        src = SDIR / "Supplementary_Figure_S2_source_data.csv"
        fc.write_source_data(
            [("panel_a_schematic_geometry", ADM_PATH, schematic),
             ("panel_b_f4a_contract_family", SUM_PATH, frame_of("F4a")),
             ("panel_c_attrition", ATTR_PATH, flow),
             ("panel_d_f4b_region_confounded", SUM_PATH, frame_of("F4b"))],
            src)
        observed_font = float(fc.observed_min_font(fig))
        if observed_font < MIN_S2_FONT_PT:
            raise AssertionError(f"minimum font {observed_font} pt")
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S2", output_dir=FDIR,
            source_inputs=[SUM_PATH, ATTR_PATH, ROWS_PATH, SPLIT_PATH,
                           ADM_PATH, REG_PATH, ED7_PATH],
            source_data_path=src, script_path=Path(__file__),
            assertions={
                "display_grid_cells_per_family": N_ROWS,
                "f4a_tested_contrasts": holm_m,
                "f4a_holm_family_size": holm_m,
                "f4b_tested_contrasts": sum(
                    1 for c in grid["F4b"] if c["state"] == "tested"),
                "degenerate_zero_by_construction_rows_per_family": 3,
                "structurally_inadmissible_slots_per_family": 1,
                "protocol_scope_na_slots_per_family": 2,
                "structurally_inadmissible_encoding":
                    "pale warm slot with vermillion outline; no hatch, "
                    "marker, interval or axis position",
                "protocol_scope_na_encoding":
                    "neutral solid-grey slot; no hatch, marker, interval or "
                    "axis position",
                "region_confounded_field_encoding":
                    "hatched grey field; prediction region not supported by "
                    "the anchors",
                "off_scale_rows_f4a": n_off_f4a,
                "off_scale_display_limit_mV": OFF_LIMIT,
                "candidate_subsets_K2_K3_K4":
                    flow["candidate_subsets"].tolist(),
                "support_ineligible_subsets_K2_K3_K4":
                    flow["support_ineligible_subsets"].tolist(),
                "pair_rows_written_K2_K3_K4":
                    flow["pair_rows_written"].tolist(),
                "finite_pairs_K2_K3_K4": flow["pair_rows_finite"].tolist(),
                "non_finite_pairs_K2_K3_K4":
                    flow["pair_rows_non_finite"].tolist(),
                "algebraically_inadmissible_rows_K2_K3_K4":
                    flow["non_finite_algebraically_inadmissible_arm"].tolist(),
                "protocol_scope_na_rows_K2_K3_K4":
                    flow["non_finite_protocol_scope_na_arm"].tolist(),
                "rank_deficient_rows_K2_K3_K4":
                    flow["non_finite_rank_deficient"].tolist(),
                "random_draws_per_curve": n_draws,
                "configuration_group_composition_source":
                    "re-derived and asserted against the frozen summary and "
                    "the released Extended Data Fig. 7b cohort audit",
                "shared_provenance_blocks": n_blocks,
                "panel_titles": "none",
                "row_label_display_case":
                    "sentence case applied to the canonical arm label at draw "
                    "time; the canonical labels are unchanged and are the ones "
                    "written to Source Data",
                "k_block_separation":
                    "one extra row unit plus a light hairline between anchor-"
                    "count blocks; no fill is used, so the separation cannot "
                    "be read as a value",
                "panel_index_left_offset_mm": index_offset,
                "panel_row_bottom_baseline_mm": baseline,
                "shared_key_placement":
                    "bottom centre of the figure; every entry decodes panel d "
                    "as well as panels a and b",
                "panel_c_outline_encoding":
                    "neutral grey outlines denote counted exclusions or "
                    "non-finite rows, never absent values",
                "panel_c_category_decode": "direct labels, no colour-only key",
                "wilcoxon_sensitivity_contract":
                    "two-sided signed-rank on configuration-group median "
                    "paired differences; Holm within F4a and F4b separately; "
                    "conditional sensitivity values, not independent physical "
                    "replications",
                "rows_connected_as_trajectory": False,
                "minimum_font_pt_observed": observed_font})
    print(f"S2 done (grid {N_ROWS} cells/family, Holm m={holm_m}, "
          f"structural slots=1+1, scope N/A=2+2, off-scale={n_off_f4a})")


# =========================================================================== S3
def fig_s3() -> None:
    """Fixed-manifest nested-$K$, per-step and onset displays.

    Absence is encoded with the two-layer suite vocabulary and never as a
    value: a structurally inadmissible algebraic cell (the free
    three-coefficient fit at ``K = 2``) is a pale warm slot with a vermillion
    outline and carries no hatch, marker or interval; anything that is not
    applicable, never counted or not assessable is hatched grey.  Every count
    is derived from the frozen masters.
    """
    import textwrap as _tw
    from matplotlib.patches import FancyBboxPatch

    cells = pd.read_csv(GATE / "gate1" / "gate14_cell_summaries.csv")
    steps = pd.read_csv(GATE / "gate1" / "gate14_step_stats.csv")
    onsets = pd.read_csv(GATE / "tables" / "SI_table_S9_onsets.csv")
    summary = json.loads((GATE / "gate1" / "gate14_nested_k_summary.json")
                         .read_text(encoding="utf-8"))
    elig = pd.read_csv(GATE / "tables" / "SI_table_S3_eligibility.csv")
    kman = pd.read_csv(GATE / "gate1" / "gate14_nested_k_manifest.csv")
    hier = pd.read_csv(GATE / "tables" / "SI_table_S2_hierarchy.csv")

    # ---- suite absence vocabulary -----------------------------------------
    # Layer 1 - structurally inadmissible (algebraic): pale warm slot with a
    # vermillion outline, NO hatch, no marker, no interval, no value implied.
    INADM_FACE = "#F6E3D7"
    # Layer 2 - not applicable / never counted / not assessable: hatched grey.
    NA_FACE, NA_EDGE = "#DCE0E4", "#8A9098"
    # Isolated post-hoc underdetermined diagnostic (Extended Data Fig. 3e).
    ISO_FACE = "#F3EEF7"
    MIN_S3_FONT_PT = 5.5

    # ---- canonical arm order and sweep membership (data-driven) -----------
    present = set(cells["arm"]) | set(steps["arm"]) | set(onsets["arm"])
    arm_order = [a for a in ARM_LABEL if a in present]
    k_span = cells.groupby("arm")["K"].nunique()
    sweep_arms = [a for a in arm_order if int(k_span.get(a, 0)) > 1]
    iso_arms = [a for a in arm_order if int(k_span.get(a, 0)) == 1]
    if len(iso_arms) != 1:
        raise AssertionError(f"expected one K-isolated arm, found {iso_arms}")
    iso_arm = iso_arms[0]
    iso_K = int(cells.loc[cells["arm"] == iso_arm, "K"].unique()[0])

    # Degenerate arms: identically zero per-step change and no test at all.
    degenerate_arms = [
        a for a in arm_order
        if a in set(steps["arm"])
        and bool((steps.loc[steps["arm"] == a, "delta_median_mV"] == 0).all())
        and bool(steps.loc[steps["arm"] == a, "wilcoxon_p_holm_F3"].isna().all())
    ]
    step_arms = [a for a in arm_order
                 if a in set(steps["arm"]) and a not in degenerate_arms]

    # ---- derived cohort counts (nothing hard-coded) ------------------------
    nk = elig[elig.analysis.str.startswith("nested-K cohort")].iloc[0]
    fin = elig[elig.analysis.str.startswith("nested-K cell-level")].iloc[0]
    cohort = summary["cohort"]
    chem = cohort["chemistry_composition_groups"]
    stability_note = str(summary["stability_scale_note"])
    stability_mV = float(stability_note.split(" mV", 1)[0])
    k_max = int(cohort["K_max"])
    if stability_mV != 5.0:
        raise AssertionError("nested-K descriptive stability scale changed")
    n_cand = int(nk["candidate"])
    n_excl = len(cohort["attrition"]["excluded_ids"])
    n_curves_in, n_groups_in = int(cohort["n_curves"]), int(cohort["n_groups"])
    n_sources, n_pts_min = int(cohort["n_sources"]), int(cohort["n_pts_min"])
    if n_excl != int(nk["excluded"]) or int(nk["included"]) != n_groups_in:
        raise AssertionError("nested-K attrition disagrees with the ledger")
    if n_curves_in != n_groups_in:
        raise AssertionError("curve/group counts are no longer 1:1")
    if int(chem["PEM"]) + int(chem["alkaline"]) != n_groups_in:
        raise AssertionError("chemistry composition does not close")
    src_block = (hier.drop_duplicates("source_id")
                 .set_index("source_id")["shared_provenance_block_id"].to_dict())
    man_sources = sorted(kman["source"].astype(str).unique())
    if len(man_sources) != n_sources:
        raise AssertionError("manifest source count disagrees with the summary")
    missing_block = [s for s in man_sources if s not in src_block]
    if missing_block:
        raise AssertionError(f"unregistered provenance block: {missing_block}")
    n_blocks = len({src_block[s] for s in man_sources})
    n_cells, n_full = int(len(cells)), int(cells["n_groups_finite"].max())
    n_reduced = int((cells["n_groups_finite"] < n_full).sum())
    if n_reduced != int(fin["affected_cells"]):
        raise AssertionError("reduced-finite cell count disagrees with the ledger")
    nf_groups = int(fin["unique_groups_excluded"])

    with mpl.rc_context({"hatch.linewidth": 0.5}):
        fig = fc.make_figure(168.0)

        # =============================================== a-d small multiple
        AD_L, AD_R, AD_T, AD_B = 0.078, 0.945, 0.940, 0.585
        gs = fig.add_gridspec(2, 2, left=AD_L, right=AD_R, top=AD_T,
                              bottom=AD_B, hspace=0.14, wspace=0.085)
        seqs = ["spanning", "low_current"]
        audits = ["interpolation", "extrapolation"]
        seq_label = {"spanning": "spanning anchors",
                     "low_current": "low-current anchors"}
        K_vals = sorted(int(k) for k in cells["K"].unique())
        sep_x = max(K_vals) + 0.42
        iso_lo, iso_hi = max(K_vals) + 0.50, max(K_vals) + 1.42
        iso_x = max(K_vals) + 1.22
        x_lim = (min(K_vals) - 0.48, iso_hi + 0.08)
        y_lo = float(cells["descriptive_group_resampling_interval_lo_mV"].min())
        y_hi = float(cells["descriptive_group_resampling_interval_hi_mV"].max())
        y_lim = (y_lo * 0.80, y_hi * 1.25)
        y_mid = float(np.sqrt(y_lim[0] * y_lim[1]))

        def _marks(ax, frame, xpos, arm):
            """Draw one arm's markers; open face flags a reduced finite n."""
            for reduced in (False, True):
                mask = ((frame["n_groups_finite"] < n_full) if reduced
                        else (frame["n_groups_finite"] >= n_full))
                t, xt = frame[mask], np.asarray(xpos)[mask.to_numpy()]
                if not len(t):
                    continue
                value = t["group_median_mV"].to_numpy(dtype=float)
                ax.errorbar(
                    xt, value,
                    yerr=np.vstack([
                        value - t["descriptive_group_resampling_interval_lo_mV"]
                        .to_numpy(dtype=float),
                        t["descriptive_group_resampling_interval_hi_mV"]
                        .to_numpy(dtype=float) - value]),
                    fmt=ARM_MARK[arm], ecolor=ARM_COLOR[arm], ms=3.4,
                    elinewidth=0.6, capsize=0, ls="none",
                    mfc=C["white"] if reduced else ARM_COLOR[arm],
                    mec=ARM_COLOR[arm], mew=0.7 if reduced else 0.0, zorder=3)

        n_inadm_ad = 0
        for i, (seq, audit) in enumerate([(s, a) for s in seqs for a in audits]):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            fc.panel_label(ax, "abcd"[i], x=-0.055, y=1.005)
            sub = cells[(cells.sequence == seq) & (cells.audit == audit)]
            ax.set_yscale("log")
            ax.set_xlim(*x_lim)
            ax.set_ylim(*y_lim)
            # Plain-decimal decades: mathtext exponents render at 0.7x the
            # nominal size and would fall below the 5 pt floor.
            y_ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000)
                       if y_lim[0] <= t <= y_lim[1]]
            ax.set_yticks(y_ticks)
            ax.set_yticklabels([f"{t:g}" for t in y_ticks])
            # Isolated K-only diagnostic band, kept out of the K sweep.
            ax.axvspan(iso_lo, iso_hi, facecolor=ISO_FACE, zorder=0)
            ax.axvline(sep_x, color=C["light_grey"], lw=0.6, zorder=0.2)
            for j, arm in enumerate(sweep_arms):
                s = sub[sub.arm == arm].sort_values("K")
                xoff = (j - 0.5 * (len(sweep_arms) - 1)) * 0.13
                for k in [k for k in K_vals if k not in set(s["K"])]:
                    # Layer 1: structurally inadmissible - slot, never a value.
                    # The slot carries no hatch, marker, interval or value; the
                    # wording sits in the shared key and in panel a.
                    ax.axvspan(k + xoff - 0.078, k + xoff + 0.078,
                               facecolor=INADM_FACE, edgecolor=C["vermillion"],
                               linewidth=0.5, zorder=0.4)
                    if i == 0:
                        ax.annotate(
                            "structurally\ninadmissible",
                            xy=(k + xoff, y_lim[1] * 0.40),
                            xytext=(k + xoff + 0.42, y_lim[1] * 0.62),
                            fontsize=MIN_S3_FONT_PT, color=C["ink"],
                            ha="left",
                            va="center", linespacing=1.15, zorder=4,
                            arrowprops=dict(arrowstyle="-", lw=0.5,
                                            color=C["vermillion"], shrinkA=1.5,
                                            shrinkB=0.5))
                    n_inadm_ad += 1
                if len(s):
                    _marks(ax, s, s["K"].to_numpy() + xoff, arm)
            t = sub[sub.arm == iso_arm]
            if len(t):
                _marks(ax, t, np.full(len(t), iso_x), iso_arm)
            ax.text(iso_lo + 0.05, y_mid, f"isolated $K$ = {iso_K}\n"
                    "diagnostic", rotation=90, ha="left",
                    va="center", fontsize=MIN_S3_FONT_PT, color=C["ink"],
                    linespacing=1.10, zorder=4)
            ax.set_xticks(K_vals)
            ax.tick_params(labelbottom=(i // 2 == 1),
                           labelleft=(i % 2 == 0))
            fc.clean_axis(ax)
            if i // 2 == 0:
                ax.text(0.5, 1.045, audit, transform=ax.transAxes, ha="center",
                        va="bottom", fontsize=6.0, color=C["ink"])
            if i % 2 == 1:
                ax.text(1.028, 0.5, seq_label[seq], transform=ax.transAxes,
                        rotation=270, ha="left", va="center", fontsize=6.0)
        fig.text(0.026, (AD_T + AD_B) / 2, "group median RMSE (mV)",
                 rotation=90, ha="left", va="center", fontsize=6.5)
        fig.text((AD_L + AD_R) / 2, 0.5545, "anchor count $K$", ha="center",
                 va="top", fontsize=6.5)

        # =============================================== shared key / caveats
        klab = {
            "frozen_epb": "unadapted source",
            "ridge_residual": "ridge residual",
            "tofit_free": "free target-only",
            "tafel_fixedb_alpha05": "fixed-slope",
            "intercept_only_residual": "intercept-only",
            "tafel_minnorm": f"minimum-norm $K$ = {iso_K}",
        }
        fig.legend(
            handles=[mpl.lines.Line2D([], [], marker=ARM_MARK[a], ls="none",
                                      color=ARM_COLOR[a], ms=3.4, label=klab[a])
                     for a in arm_order],
            loc="upper center", bbox_to_anchor=(0.5, 0.5325),
            ncol=len(arm_order), fontsize=MIN_S3_FONT_PT, frameon=False,
            handletextpad=0.35, columnspacing=0.95)
        kax = fig.add_axes([0.070, 0.434, 0.915, 0.066])
        kax.set_xlim(0, 1)
        kax.set_ylim(0, 1)
        kax.axis("off")

        def _swatch(x, y, label, *, face, edge, hatch=None):
            kax.add_patch(Rectangle((x, y - 0.10), 0.012, 0.30, facecolor=face,
                                    edgecolor=edge, linewidth=0.5, hatch=hatch))
            kax.text(x + 0.016, y + 0.05, label, ha="left", va="center",
                     fontsize=MIN_S3_FONT_PT, color=C["ink"])

        _swatch(0.00, 0.78, "structural N/A: free fit undefined at $K$ = 2",
                face=INADM_FACE, edge=C["vermillion"])
        _swatch(0.57, 0.78, "hatched: onset not assessable by $K\\leq8$",
                face=NA_FACE, edge=NA_EDGE, hatch="////")
        _swatch(0.00, 0.43, f"isolated minimum-norm diagnostic ($K$ = {iso_K})",
                face=ISO_FACE, edge=C["purple"])
        kax.plot([0.574], [0.48], marker="o", ms=3.4,
                 mfc=C["white"], mec=C["ink"], mew=0.7, ls="none")
        kax.text(0.584, 0.48,
                 f"open marker: $n$ = {n_full - 1}/{n_full} finite groups",
                 ha="left", va="center", fontsize=MIN_S3_FONT_PT,
                 color=C["ink"])
        kax.text(0.0, 0.08, "Independent $K$ summaries (no connecting "
                 "trajectory); whiskers: descriptive 2.5–97.5% ranges.",
                 ha="left", va="center", fontsize=MIN_S3_FONT_PT,
                 color=C["ink"])

        # =============================================== e per-step change
        ax = fig.add_axes([0.070, 0.150, 0.272, 0.258])
        fig.text(0.036, 0.414, "e", ha="left", va="bottom", fontsize=8.0,
                 fontweight="bold")
        steps_sp = steps[(steps.sequence == "spanning")
                         & (steps.audit == "interpolation")].copy()
        step_order = sorted(steps_sp["step"].unique(),
                            key=lambda s: int(s.split("->")[0][1:]))
        xbase = np.arange(len(step_order))
        n_full_step = int(steps_sp["n_groups"].max())
        e_lo = float(steps_sp["descriptive_paired_diff_resampling_interval_lo_mV"]
                     [steps_sp.arm.isin(step_arms)].min())
        e_hi = float(steps_sp["descriptive_paired_diff_resampling_interval_hi_mV"]
                     [steps_sp.arm.isin(step_arms)].max())
        # Headroom above the plotted range hosts the inadmissible-slot caveat
        # so no leader or label ever crosses a whisker.
        e_span = e_hi - e_lo
        ax.set_xlim(-0.55, len(step_order) - 0.45)
        ax.set_ylim(e_lo - 0.10 * e_span, e_hi + 0.26 * e_span)
        n_inadm_e = 0
        for j, arm in enumerate(step_arms):
            s = steps_sp[steps_sp.arm == arm].set_index("step").reindex(step_order)
            xoff = (j - 0.5 * (len(step_arms) - 1)) * 0.15
            for xi, have in zip(xbase, s["delta_median_mV"].notna()):
                if have:
                    continue
                ax.axvspan(xi + xoff - 0.058, xi + xoff + 0.058,
                           facecolor=INADM_FACE, edgecolor=C["vermillion"],
                           linewidth=0.5, zorder=0.4)
                ax.annotate(
                    "structurally inadmissible",
                    xy=(xi + xoff, e_hi + 0.06 * e_span),
                    xytext=(xi + xoff + 0.55, e_hi + 0.175 * e_span),
                    fontsize=MIN_S3_FONT_PT, color=C["ink"], ha="left",
                    va="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", lw=0.5,
                                    color=C["vermillion"], shrinkA=1.5,
                                    shrinkB=0.5))
                n_inadm_e += 1
            for reduced in (False, True):
                keep = ((s["n_groups"] < n_full_step) if reduced
                        else (s["n_groups"] >= n_full_step))
                keep = keep.fillna(False)
                t, xt = s[keep], xbase[keep.to_numpy()]
                if not len(t):
                    continue
                value = t["delta_median_mV"].to_numpy(dtype=float)
                ax.errorbar(
                    xt + xoff, value,
                    yerr=np.vstack([
                        value - t[
                            "descriptive_paired_diff_resampling_interval_lo_mV"]
                        .to_numpy(dtype=float),
                        t["descriptive_paired_diff_resampling_interval_hi_mV"]
                        .to_numpy(dtype=float) - value]),
                    fmt=ARM_MARK[arm], ecolor=ARM_COLOR[arm], ms=3.4,
                    elinewidth=0.6, capsize=0, ls="none",
                    mfc=C["white"] if reduced else ARM_COLOR[arm],
                    mec=ARM_COLOR[arm], mew=0.7 if reduced else 0.0, zorder=3)
        ax.axhline(0.0, color=C["grey"], lw=0.6, ls=":", zorder=1)
        ax.set_xticks(xbase)
        ax.set_xticklabels([s.replace("->", "$\\rightarrow$")
                            for s in step_order], fontsize=MIN_S3_FONT_PT)
        ax.set_ylabel("$\\Delta$ median (mV)", fontsize=6.2)
        fc.clean_axis(ax)

        # =============================================== f onset matrix
        fig.text(0.360, 0.414, "f", ha="left", va="bottom", fontsize=8.0,
                 fontweight="bold")
        ax = fig.add_axes([0.503, 0.196, 0.212, 0.150])
        strata = ["mixed_all", "PEM_only", "alkaline_only"]
        stratum_head = {"mixed_all": "mixed", "PEM_only": "PEM",
                        "alkaline_only": "alkaline"}
        weight_cols = ["onset_group_weighted", "onset_mean_of_source_medians",
                       "onset_median_of_source_medians"]
        weight_head = {"onset_group_weighted": "gw",
                       "onset_mean_of_source_medians": "mean",
                       "onset_median_of_source_medians": "med"}
        NOT_ASSESSABLE = "not-assessable(K_max)"
        onsets_sp = onsets[(onsets.sequence == "spanning")
                           & (onsets.audit == "interpolation")]
        f_arms = [a for a in arm_order if a in set(onsets_sp["arm"])]
        tokens = np.empty((len(f_arms), len(strata) * len(weight_cols)),
                          dtype=object)
        for r_i, arm in enumerate(f_arms):
            for s_i, st in enumerate(strata):
                rows = onsets_sp[(onsets_sp.arm == arm)
                                 & (onsets_sp.stratum == st)]
                if len(rows) != 1:
                    raise AssertionError(f"onset row not unique: {arm}/{st}")
                for w_i, wc in enumerate(weight_cols):
                    raw = str(rows[wc].iloc[0]).strip()
                    if not (raw.isdigit() or raw == NOT_ASSESSABLE):
                        raise AssertionError(f"unrecognised onset token: {raw}")
                    tokens[r_i, s_i * 3 + w_i] = raw
        numeric = [
            int(v)
            for r_i, arm in enumerate(f_arms) if arm != iso_arm
            for v in tokens[r_i, :] if str(v).isdigit()
        ]
        ramp = mpl.colors.LinearSegmentedColormap.from_list(
            "si_onset", ["#EDF3F9", "#BDD5E9", "#8DB6D7", "#5A93C3",
                         "#2D72A9", "#10537F"])
        norm = mpl.colors.Normalize(vmin=min(numeric), vmax=max(numeric))

        def _ink_or_white(colour):
            def _lin(c):
                return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
            r, g, b = mpl.colors.to_rgb(colour)
            lum = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
            on_white = 1.05 / (lum + 0.05)
            on_ink = (lum + 0.05) / 0.05859
            return (C["white"], on_white) if on_white >= on_ink else (C["ink"], on_ink)

        n_na = 0
        n_iso_na = 0
        worst_contrast = 99.0
        for r_i, arm in enumerate(f_arms):
            degenerate = arm in degenerate_arms
            if arm == iso_arm:
                ax.add_patch(Rectangle(
                    (-0.5, r_i - 0.42), 9.4, 0.84,
                    facecolor=ISO_FACE, edgecolor=C["purple"],
                    linewidth=0.6))
                ax.text(4.2, r_i, f"onset N/A · $K$-isolated "
                        f"($K$ = {iso_K} only)", ha="center", va="center",
                        fontsize=MIN_S3_FONT_PT, color=C["ink"])
                n_iso_na += len(strata) * len(weight_cols)
                ax.plot([-0.78], [r_i], marker=ARM_MARK[arm], ms=3.4,
                        color=ARM_COLOR[arm], ls="none", clip_on=False)
                ax.text(-1.15, r_i, ARM_LABEL[arm], ha="right", va="center",
                        fontsize=MIN_S3_FONT_PT, clip_on=False)
                continue
            for c_i in range(tokens.shape[1]):
                cx = c_i + 0.20 * (c_i // 3)
                raw = tokens[r_i, c_i]
                if raw == NOT_ASSESSABLE:
                    ax.add_patch(Rectangle((cx - 0.5, r_i - 0.5), 1.0, 1.0,
                                           facecolor=NA_FACE, edgecolor=NA_EDGE,
                                           linewidth=0.4, hatch="////"))
                    ax.text(cx, r_i, "n.a.", ha="center", va="center",
                            fontsize=MIN_S3_FONT_PT, color=C["ink"])
                    n_na += 1
                    continue
                face = "#EFEFEF" if degenerate else ramp(norm(int(raw)))
                colour, contrast = _ink_or_white(face)
                worst_contrast = min(worst_contrast, contrast)
                ax.add_patch(Rectangle((cx - 0.5, r_i - 0.5), 1.0, 1.0,
                                       facecolor=face, edgecolor=C["white"],
                                       linewidth=0.4))
                ax.text(cx, r_i, f"K{int(raw)}", ha="center", va="center",
                        fontsize=MIN_S3_FONT_PT, color=colour)
            ax.plot([-0.78], [r_i], marker=ARM_MARK[arm], ms=3.4,
                    color=ARM_COLOR[arm], ls="none", clip_on=False)
            ax.text(-1.15, r_i, ARM_LABEL[arm], ha="right", va="center",
                    fontsize=MIN_S3_FONT_PT, clip_on=False)
        if worst_contrast < 4.5:
            raise AssertionError(f"onset cell text contrast {worst_contrast:.2f}")
        for s_i, st in enumerate(strata):
            ax.text(s_i * 3.2 + 1.0, -1.05, stratum_head[st], ha="center",
                    va="center", fontsize=5.8, clip_on=False)
        ax.text(4.2, -2.05, "fill darkens with a later onset $K$", ha="center",
                va="center", fontsize=MIN_S3_FONT_PT, color=C["ink"],
                clip_on=False)
        ax.set_xlim(-0.5, 8.9)
        ax.set_ylim(len(f_arms) - 0.5, -0.5)
        ax.set_xticks([c + 0.20 * (c // 3) for c in range(9)])
        ax.set_xticklabels([weight_head[w] for w in weight_cols] * 3,
                           fontsize=MIN_S3_FONT_PT, rotation=55)
        ax.set_yticks([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # =============================================== g cohort status cards
        gax = fig.add_axes([0.755, 0.150, 0.230, 0.258])
        gax.set_xlim(0, 1)
        gax.set_ylim(0, 1)
        gax.axis("off")
        fig.text(0.740, 0.414, "g", ha="left", va="bottom", fontsize=8.0,
                 fontweight="bold")
        GW = 0.230 * fc.FULL_WIDTH_MM

        def _card(x, y, w, h, text, *, face=C["white"], edge=C["ink"],
                  fs=MIN_S3_FONT_PT, lw=0.7, colour=None):
            gax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.020",
                linewidth=lw, edgecolor=edge, facecolor=face,
                mutation_scale=1.0, zorder=1))
            gax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                     fontsize=fs, color=colour or C["ink"], linespacing=1.20,
                     zorder=3)

        def _chips(x0, y_top, max_w, labels, *, fs=MIN_S3_FONT_PT,
                   face="#EDF3F9",
                   edge="#9DBBD6", hatch=None):
            ch, gap, vgap = 0.072, 0.028, 0.016
            x, y = x0, y_top - ch
            for text in labels:
                w = len(text) * fs * 0.500 / 2.835 / GW + 0.060
                if x > x0 and x + w > x0 + max_w:
                    x, y = x0, y - ch - vgap
                gax.add_patch(FancyBboxPatch(
                    (x, y), w, ch,
                    boxstyle="round,pad=0.003,rounding_size=0.014",
                    linewidth=0.5, edgecolor=edge, facecolor=face,
                    hatch=hatch, mutation_scale=1.0, zorder=2))
                gax.text(x + w / 2, y + ch / 2, text, ha="center", va="center",
                         fontsize=fs, zorder=3)
                x += w + gap
            return y

        def _spine_elbow(x, y_from, y_to, *, branches=()):
            gax.plot([x, x], [y_from, y_to], color=C["grey"], lw=0.7,
                     solid_capstyle="butt", zorder=0.5)
            for by, bx_end in branches:
                gax.annotate("", xy=(bx_end - 0.022, by), xytext=(x, by),
                             arrowprops=dict(arrowstyle="-|>", lw=0.7,
                                             color=C["grey"], shrinkA=0,
                                             shrinkB=0))
            gax.annotate("", xy=(x, y_to - 0.030), xytext=(x, y_to),
                         arrowprops=dict(arrowstyle="-|>", lw=0.7,
                                         color=C["grey"], shrinkA=0, shrinkB=0))

        # The eligibility rule belongs to the branch that applies it, not to the
        # candidate pool: 17 of the 81 candidates fail it.
        _card(0.06, 0.880, 0.94, 0.120,
              f"{n_cand} candidate curves", face="#EFEFEF")
        _spine_elbow(0.16, 0.874, 0.734, branches=((0.796, 0.44),))
        _card(0.44, 0.736, 0.56, 0.120,
              f"{n_excl} excluded\n"
              f"npts < {n_pts_min}",
              face="#F6E3D7", edge=C["vermillion"])
        _card(0.06, 0.584, 0.94, 0.120,
              f"{n_curves_in} eligible curves\n"
              f"= {n_groups_in} groups (1:1)", face="#D6E6F4")
        y = _chips(0.06, 0.560, 0.94,
                   [f"{int(chem['PEM'])} PEM",
                    f"{int(chem['alkaline'])} alkaline",
                    f"{n_sources} sources",
                    f"{n_blocks} provenance blocks"])
        y -= 0.044
        gax.plot([0.06, 1.00], [y, y], color=C["light_grey"], lw=0.6,
                 ls=(0, (2.5, 1.8)))
        gax.text(0.53, y - 0.024, "aggregate-cell layer",
                 ha="center", va="top", fontsize=MIN_S3_FONT_PT,
                 color=C["ink"])
        y = _chips(0.06, y - 0.072, 0.94,
                   [f"{n_cells} cells · 0 dropped",
                    f"{n_reduced} cells · n = {n_full - 1}"],
                   face="#F1F1F1", edge=C["grey"])
        card_top = y - 0.026
        gax.add_patch(FancyBboxPatch(
            (0.06, 0.010), 0.94, card_top - 0.010,
            boxstyle="round,pad=0.004,rounding_size=0.020", linewidth=0.6,
            edgecolor=C["grey"], facecolor="#F1F1F1",
            mutation_scale=1.0, zorder=1))
        gax.text(0.53, (0.010 + card_top) / 2,
                 f"{n_reduced} non-finite cells\n"
                 f"{nf_groups} duplicate-current group",
                 ha="center", va="center", fontsize=MIN_S3_FONT_PT,
                 linespacing=1.20,
                 zorder=3)

        # =============================================== aligned footnotes
        ptested = steps["wilcoxon_p_holm_F3"].dropna()
        deg_names = ", ".join(ARM_LABEL[a] for a in degenerate_arms)
        displayed_tests = int(steps_sp["wilcoxon_p_holm_F3"].notna().sum())
        onset_source_rows = int(len(onsets_sp))
        onset_grid_slots = int(tokens.size)
        onset_k_isolated_slots = int(len(strata) * len(weight_cols))
        onset_k_sweep_slots = onset_grid_slots - onset_k_isolated_slots
        if (len(ptested), displayed_tests, onset_source_rows,
                onset_grid_slots, onset_k_sweep_slots,
                onset_k_isolated_slots) != (92, 23, 18, 54, 45, 9):
            raise AssertionError("S3 displayed/full-family census changed")

        fig.text(0.070, 0.112, _tw.fill(
            f"F3: {len(ptested)} two-sided Wilcoxon–Holm sensitivity tests "
            f"({displayed_tests} shown). "
            "$\\Delta=\\mathrm{RMSE}(K+1)-\\mathrm{RMSE}(K)$; negative = "
            "improvement. Whiskers: 5,000 paired-group resamples. "
            f"{deg_names}: $\\Delta=0$, not tested; "
            f"{ARM_LABEL[iso_arm]}: $K={iso_K}$ only, not tested. "
            "$P$ is conditional on the recorded hierarchical groups.", 58),
            ha="left", va="top", fontsize=MIN_S3_FONT_PT, color=C["ink"],
            linespacing=1.18)
        # The ledger's own wording is carried through; only the internal file
        # reference is dropped and "Main/ED" is spelled out for the reader.
        rule_status = (str(onsets["rule_status"].iloc[0])
                       .replace(" in analysis_contract.md", ""))
        si_only_note = (str(onsets["si_only_note"].iloc[0])
                        .replace("Main/ED", "Main or Extended Data"))
        if onsets["rule_status"].nunique() != 1 or \
                onsets["si_only_note"].nunique() != 1:
            raise AssertionError("onset status wording is not constant")
        if "NOT pre-registered" not in rule_status or \
                "SI-only" not in si_only_note:
            raise AssertionError("onset caveat lost its status wording")
        fig.text(0.360, 0.112, _tw.fill(
            f"Post-hoc onset = smallest $K$ whose aggregate remains within "
            f"{stability_mV:.1f} mV at every later evaluated "
            f"K′ ≤ {k_max}. Shown: {onset_source_rows} source rows / "
            f"{onset_grid_slots} slots ({onset_k_sweep_slots} $K$-sweep + "
            f"{onset_k_isolated_slots} $K$-isolated N/A); all {len(onsets)} "
            "source rows are in Supplementary Table S9. Hatched n.a.: only "
            f"$K={k_max}$ satisfies, so no later $K$ tests stability. "
            "Chemistry- and weighting-dependent; descriptive, not a "
            "threshold.", 76),
            ha="left", va="top", fontsize=MIN_S3_FONT_PT, color=C["ink"],
            linespacing=1.18)
        fig.text(0.755, 0.112, _tw.fill(
            "Counts are hierarchy levels—not independent cells, facilities or "
            "replications.", 42),
            ha="left", va="top", fontsize=MIN_S3_FONT_PT, color=C["ink"],
            linespacing=1.18)

        # =============================================== source data + bundle
        cells_out = cells.assign(
            panel_display=np.where(cells["arm"] == iso_arm,
                                   f"isolated K = {iso_K} diagnostic",
                                   "K-sweep marker"),
            open_marker_face_reduced_finite=cells["n_groups_finite"] < n_full)
        step_display = ((steps["sequence"] == "spanning")
                        & (steps["audit"] == "interpolation"))
        steps_out = steps.assign(
            displayed_in_panel=step_display,
            panel_display=np.where(
                step_display,
                np.where(steps["arm"].isin(degenerate_arms),
                         "displayed degenerate: delta = 0, no test",
                         "displayed marker and descriptive range"),
                "full F3 family; not displayed"),
            delta_definition="RMSE(K+1) - RMSE(K); negative = improvement",
            interval_contract=("5,000 paired configuration-group resamples; "
                               "descriptive 2.5-97.5% range"),
            test_contract=("two-sided Wilcoxon signed-rank; Holm over 92 "
                           "non-degenerate F3 tests; conditional sensitivity"))
        onset_display = ((onsets["sequence"] == "spanning")
                         & (onsets["audit"] == "interpolation"))
        onset_iso = onsets["arm"] == iso_arm
        onset_raw_na = onsets[weight_cols].astype(str).eq(
            NOT_ASSESSABLE).any(axis=1)
        onsets_out = onsets.copy()
        for column in weight_cols:
            onsets_out[f"raw_{column}"] = onsets_out[column]
            onsets_out.loc[onset_iso, column] = \
                "not-applicable(K-isolated)"
        onsets_out = onsets_out.assign(
            displayed_in_panel=onset_display,
            panel_display=np.where(
                onset_display & onset_iso,
                "neutral K-isolated N/A strip",
                np.where(onset_display, "onset matrix cells", "not displayed")),
            cell_status=np.select(
                [onset_iso, onset_raw_na],
                [f"not applicable: K-isolated diagnostic at K = {iso_K}",
                 f"contains not-assessable within K <= {k_max}"],
                default="numeric onset"),
            onset_rule=(f"smallest K whose aggregate remains within "
                        f"{stability_mV:.1f} mV at every later evaluated "
                        f"K' <= {k_max}"))
        src = SDIR / "Supplementary_Figure_S3_source_data.csv"
        fc.write_source_data(
            [("panels_ad_cells", GATE / "gate1" / "gate14_cell_summaries.csv",
              cells_out),
             ("panel_e_and_f3_family_steps",
              GATE / "gate1" / "gate14_step_stats.csv",
              steps_out),
             ("panel_f_onsets", GATE / "tables" / "SI_table_S9_onsets.csv",
              onsets_out)],
            src)
        observed_font = float(fc.observed_min_font(fig))
        if observed_font < MIN_S3_FONT_PT:
            raise AssertionError(f"minimum font {observed_font} pt")
        if (n_na, n_iso_na) != (1, 9):
            raise AssertionError(
                f"onset N/A census changed: assessability={n_na}, "
                f"K-isolated={n_iso_na}")
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S3", output_dir=FDIR,
            source_inputs=[GATE / "gate1" / "gate14_cell_summaries.csv",
                           GATE / "gate1" / "gate14_step_stats.csv",
                           GATE / "gate1" / "gate14_nested_k_summary.json",
                           GATE / "gate1" / "gate14_nested_k_manifest.csv",
                           GATE / "tables" / "SI_table_S9_onsets.csv",
                           GATE / "tables" / "SI_table_S3_eligibility.csv",
                           GATE / "tables" / "SI_table_S2_hierarchy.csv"],
            source_data_path=src, script_path=Path(__file__),
            assertions={"aggregate_cells": n_cells,
                        "f3_tested": int(len(ptested)),
                        "f3_full_family_rows": int(len(steps)),
                        "f3_displayed_source_rows": int(len(steps_sp)),
                        "f3_displayed_tests": displayed_tests,
                        "f3_delta_definition":
                            "RMSE(K+1) - RMSE(K); negative = improvement",
                        "f3_interval_resamples": 5000,
                        "f3_test_contract":
                            "two-sided Wilcoxon signed-rank; Holm m=92; "
                            "conditional sensitivity on hierarchical groups",
                        "onset_rows": int(len(onsets)),
                        "panel_e_step_rows": int(len(steps_sp)),
                        "panel_f_source_rows": onset_source_rows,
                        "panel_f_grid_slots": onset_grid_slots,
                        "panel_f_k_sweep_slots": onset_k_sweep_slots,
                        "panel_f_k_isolated_na_slots":
                            onset_k_isolated_slots,
                        "panel_f_k_isolated_encoding":
                            "neutral solid strip; onset N/A; K=2 only",
                        "onset_stability_scale_mV": stability_mV,
                        "onset_rule":
                            "smallest K whose aggregate remains within the "
                            "stability scale at every later evaluated K <= 8",
                        "structurally_inadmissible_slots":
                            int(n_inadm_ad + n_inadm_e),
                        "reduced_finite_cells": n_reduced,
                        "not_assessable_onset_cells": int(n_na),
                        "isolated_diagnostic_K": iso_K,
                        "nested_k_curves_and_groups":
                            [n_curves_in, n_groups_in],
                        "nested_k_sources": n_sources,
                        "nested_k_shared_provenance_blocks": n_blocks,
                        "nested_k_chemistry_groups":
                            [int(chem["PEM"]), int(chem["alkaline"])],
                        "onset_cell_min_text_contrast":
                            round(float(worst_contrast), 2),
                        "minimum_font_pt_observed": observed_font})
    print(f"S3 done (inadmissible slots={n_inadm_ad + n_inadm_e}, "
          f"not-assessable={n_na}, K-isolated N/A={n_iso_na}, "
          f"reduced-finite cells={n_reduced}, "
          f"blocks={n_blocks})")


# =========================================================================== S4
def fig_s4() -> None:
    """Source, shared-provenance-block and configuration-group deletions.

    Panel titles are intentionally absent: the deletion unit and the ``K = 3``
    condition are carried by the axis labels, and the post-hoc boundary by an
    in-panel caveat plus a stat chip.  Compact decoder lines retain only the
    information needed to read the marks; the full interpretation lives in the
    caption.  No uncertainty interval is drawn anywhere in this figure; grey
    stems only join a marker to its zero or all-18-group reference, and no
    significance threshold is drawn.  Every displayed value, count, reference
    and duplication flag is derived from the frozen masters and bound by an
    assertion.
    """
    import textwrap as _tw
    from matplotlib.patches import FancyBboxPatch

    A3_PATH = TAB2 / "ED_Table3A_per_source.csv"
    B3_PATH = TAB2 / "ED_Table3B_leave_one_source_out.csv"
    C3_PATH = TAB2 / "ED_Table3C_leave_one_shared_provenance_block_out.csv"
    ED4_PATH = (ROOT / "results" / "publication" / "figures" / "source_data" /
                "ED_Figure4_robustness_source_data.csv")
    HIER_PATH = GATE / "tables" / "SI_table_S2_hierarchy.csv"

    per_src = pd.read_csv(A3_PATH)
    loso = pd.read_csv(B3_PATH)
    blockdel = pd.read_csv(C3_PATH)
    robust = pd.read_csv(ED4_PATH)
    hier = pd.read_csv(HIER_PATH)

    REGIME = "fewshot_K3"
    # Extended Data Fig. 4 stem colour.  A stem only joins a marker to its
    # zero or all-group reference and is never an uncertainty interval.
    STEM = "#AEB4B9"
    NOTE = "#555555"
    DARK_VERMILLION = "#A84500"
    DARK_PURPLE = "#6F4B98"
    TEXT_PT, LABEL_PT = 5.5, 5.8
    # Suite absence layer 2 - not applicable / never counted: hatched grey,
    # no value implied.
    NA_FACE, NA_EDGE = "#DCE0E4", "#8A9098"
    # Display limit only (mV).  Flagged rows print their exact values.
    OFF_SCALE_LIMIT = 50.0
    W, H = fc.FULL_WIDTH_MM, 156.0
    ROW_TOP, ROW_H = 99.0, 53.0
    TOP_LETTER_Y = 151.5
    TOP_LETTER_PT = 8.0
    top_letter_safety_mm = (
        H - (TOP_LETTER_Y + TOP_LETTER_PT * fc.MM_PER_INCH / 72.0)
    )
    if top_letter_safety_mm < 1.5:
        raise AssertionError(
            f"S4 panel-index top safety is only {top_letter_safety_mm:.3f} mm")

    # ------------------------------------------------ reader-facing name maps
    DISPLAY = {
        "OEDI_8567": "OEDI",
        "UCT_Prague_2024": "UCT",
        "CharlesU_2024": "CharlesU",
        "NREL_MC250": "NREL MC250",
        "Brundiers_LUH_2025": "Brundiers",
        "Krammer_AIT_2026": "Krammer",
        "Tan_NatComm_2025": "Liu",
        "FZJ_wind": "FZ-Jülich",
        "hodges_2022_capillary_fed_alkaline": "Hodges",
        "mendeley_raney_ni_tthzg5wf2f": "Raney-Ni",
        "ppuranen_electrolyzer_modelling_toolbox": "Puranen",
        "wan_2022_oriented_intergrowth_awe": "Wan",
        "xia_2023": "Xia",
        "you_2025_pmcm_industrial_awe": "You",
        "zuo_2023_ru_cu_ael": "Zuo",
    }
    BLOCK_DISPLAY = {
        "Prague-ECOStor-linked": "Prague ECO&Stor-linked",
        "US-DOE-OEDI": "US-DOE-OEDI",
        "FZ-Juelich-linked": "FZ-Jülich-linked",
        "NREL-MC250": "NREL-MC250",
    }
    # Registered strata of panel a.  Every key must exist in the master: a
    # silent stratum rename would otherwise drop a measured row from view.
    STRAT_STYLE = {
        "T1_primary_dev_PEM": ("T1", C["blue"], "o"),
        "T2_NREL_stack": ("T2", C["grey"], "s"),
        "T3_external_PEM": ("T3", C["teal"], "^"),
        "T4_laboratory_profile_PEM": ("T4", C["orange"], "D"),
        "T5alk_alkaline": ("T5", C["purple"], "v"),
    }
    STRAT_FULL = {
        "T1_primary_dev_PEM": "T1 primary-development PEM",
        "T2_NREL_stack": "T2 NREL stack",
        "T3_external_PEM": "T3 external PEM",
        "T4_laboratory_profile_PEM": "T4 laboratory-profile PEM",
        "T5alk_alkaline": "T5 supporting alkaline",
    }
    # Deletion strata.  The all-PEM pool is a superset, not an evidence tier,
    # so it never reuses a tier colour.
    DEL_STYLE = {
        "T1_primary_dev_PEM": ("T1", C["blue"], "o"),
        "AllPEM_T1T2T3T4": ("All PEM", C["ink"], "s"),
    }
    SHAPE = {"circle": "o", "square": "s", "triangle": "^"}

    k3 = per_src[per_src["regime"] == REGIME].copy()
    absent = [s for s in STRAT_STYLE if s not in set(per_src["stratum"])]
    if absent:
        raise AssertionError(f"registered stratum key absent from master: {absent}")
    loso_k3 = loso[loso["regime"] == REGIME].copy()
    block_k3 = blockdel[blockdel["regime"] == REGIME].copy()

    # ------------------------------------------------ panel a row construction
    a_rows = []
    for stratum in STRAT_STYLE:
        block = (k3[k3["stratum"] == stratum]
                 .sort_values("diff_median", kind="stable"))
        if not len(block):
            a_rows.append({"stratum": stratum, "source": None})
            continue
        for row in block.itertuples():
            name = DISPLAY.get(str(row.source))
            if name is None:
                raise AssertionError(f"unmapped source in panel a: {row.source}")
            if str(row.source) == "FZJ_wind":
                name += (" (PEM)" if stratum == "T4_laboratory_profile_PEM"
                         else " (AWE)")
            a_rows.append({
                "stratum": stratum, "source": str(row.source), "label": name,
                "n_groups": int(row.n_groups),
                "value": float(row.diff_median),
                "ridge": float(row.ridge_median),
                "free": float(row.comp_median)})
    n_a_expected = int(sum(len(k3[k3["stratum"] == s]) for s in STRAT_STYLE))
    n_a_plotted = sum(1 for r in a_rows if r["source"] is not None)
    if n_a_plotted != n_a_expected:
        raise AssertionError(
            f"panel a plots {n_a_plotted} of {n_a_expected} registered rows")
    fzj = sorted(r["label"] for r in a_rows if r["source"] == "FZJ_wind")
    if fzj != ["FZ-Jülich (AWE)", "FZ-Jülich (PEM)"]:
        raise AssertionError(f"FZ-Jülich strata are not disambiguated: {fzj}")
    n_single_group = sum(1 for r in a_rows
                         if r["source"] is not None and r["n_groups"] == 1)
    off_rows = [r for r in a_rows if r["source"] is not None
                and abs(r["value"]) > OFF_SCALE_LIMIT]
    in_vals = [r["value"] for r in a_rows if r["source"] is not None
               and abs(r["value"]) <= OFF_SCALE_LIMIT]
    a_lo, a_hi = min(in_vals), max(in_vals)
    a_span = a_hi - a_lo

    # ------------------------------------ deletion units retained per deletion
    src_block = (hier.drop_duplicates("source_id")
                 .set_index("source_id")["shared_provenance_block_id"].to_dict())

    def stratum_units(stratum):
        rows = k3[k3["stratum"] == stratum]
        return {str(r.source): int(r.n_groups) for r in rows.itertuples()}

    def block_members(stratum, block_id):
        units = stratum_units(stratum)
        text = str(block_id)
        if text.startswith("source::"):
            member = text.split("::", 1)[1]
            members = [member] if member in units else []
        else:
            members = [s for s in units if src_block.get(s) == text]
        if not members:
            raise AssertionError(
                f"shared-provenance block {block_id!r} has no member source "
                f"in {stratum}")
        return members

    b_rows, c_rows = [], []
    for stratum in DEL_STYLE:
        units = stratum_units(stratum)
        if not units:
            raise AssertionError(f"no per-source units for {stratum}")
        n_src, n_grp = len(units), sum(units.values())
        for row in (loso_k3[loso_k3["stratum"] == stratum]
                    .sort_values("diff_median_mV", kind="stable").itertuples()):
            source = str(row.omitted_source)
            if source not in units:
                raise AssertionError(f"{source} omitted but absent from {stratum}")
            b_rows.append({
                "stratum": stratum, "omitted": source,
                "label": DISPLAY[source], "value": float(row.diff_median_mV),
                "src_left": n_src - 1, "grp_left": n_grp - units[source]})
        for row in (block_k3[block_k3["stratum"] == stratum]
                    .sort_values("diff_median_mV", kind="stable").itertuples()):
            block_id = str(row.omitted_shared_provenance_block_id)
            members = block_members(stratum, block_id)
            label = BLOCK_DISPLAY.get(block_id)
            if label is None:
                if not block_id.startswith("source::"):
                    raise AssertionError(f"unmapped block id: {block_id}")
                label = DISPLAY[block_id.split("::", 1)[1]]
            value = float(row.diff_median_mV)
            twin = None
            if len(members) == 1:
                same = [r for r in b_rows if r["stratum"] == stratum
                        and r["omitted"] == members[0]]
                if len(same) != 1 or not np.isclose(same[0]["value"], value,
                                                    atol=1e-12, rtol=0):
                    raise AssertionError(
                        f"single-source block {block_id} does not reproduce the "
                        f"{members[0]} source deletion exactly")
                twin = members[0]
            removed = sum(units[m] for m in members)
            c_rows.append({
                "stratum": stratum, "block": block_id, "label": label,
                "value": value, "members": members,
                "src_left": n_src - len(members), "grp_left": n_grp - removed,
                "duplicates_source_row": twin})
    n_single_block = sum(1 for r in c_rows if r["duplicates_source_row"])
    n_multi_block = len(c_rows) - n_single_block
    bc_lo = min(r["value"] for r in b_rows + c_rows)
    bc_lim = (bc_lo - 0.12 * abs(bc_lo), 0.10 * abs(bc_lo))

    # ---------------------------------------------- panel d: all 18 deletions
    del18 = robust[robust["panel"].astype(str)
                   == "a configuration-group deletion"].copy()
    del18["P"] = pd.to_numeric(
        del18["leave_one_configuration_group_out_Holm_adjusted_P"],
        errors="coerce")
    del18["eff"] = pd.to_numeric(
        del18["leave_one_configuration_group_out_mean_difference_mV"],
        errors="coerce")
    del18 = del18.dropna(subset=["P", "eff"])
    if len(del18) != 18:
        raise AssertionError(f"Expected 18 group deletions, found {len(del18)}")
    influential = del18["omitted_configuration_group"].astype(str).str.contains("Ir_TiN")
    if influential.sum() != 1:
        raise AssertionError("Expected exactly one Ir/TiN influential deletion")
    inf_row = del18[influential].iloc[0]
    inf_group = str(inf_row["omitted_configuration_group"])
    if str(inf_row["source_id"]) != "CharlesU_2024":
        raise AssertionError("Ir/TiN group is no longer a CharlesU group")
    retained = sorted(set(pd.to_numeric(
        del18["remaining_equally_weighted_configuration_groups"],
        errors="coerce").dropna().astype(int)))
    if retained != [17]:
        raise AssertionError(f"retained-group count changed: {retained}")
    unmapped = sorted(set(del18["source_marker_shape"].astype(str)) - set(SHAPE))
    if unmapped:
        raise AssertionError(f"unmapped source marker shape: {unmapped}")
    ref = robust[robust["panel"].astype(str) == "a full-18-group reference"]
    if len(ref) != 1:
        raise AssertionError("expected exactly one all-18-group reference row")
    full_mean = float(ref["full_sample_mean_difference_mV"].iloc[0])
    full_p = float(ref["full_sample_Holm_adjusted_P"].iloc[0])
    if not (np.isfinite(full_mean) and np.isfinite(full_p)):
        raise AssertionError("all-18-group reference is not finite")
    other_p = del18.loc[~influential, "P"]
    if not bool((other_p > full_p).all()):
        raise AssertionError(
            "the other 17 deletions no longer all exceed the all-18 reference P")
    d_ordered = pd.concat(
        [del18[influential],
         del18[~influential].sort_values("eff", kind="stable")],
        ignore_index=True)
    d_y = (len(d_ordered) - 1) - np.arange(len(d_ordered))

    # ================================================================ figure
    n_intervals = 0          # nothing in this figure draws an interval
    with mpl.rc_context({"hatch.linewidth": 0.5}):
        fig = fc.make_figure(H)

        def ax_mm(left, bottom, width, height):
            return fig.add_axes([left / W, bottom / H, width / W, height / H])

        def letter(x_mm, y_mm, text):
            return fig.text(
                x_mm / W, y_mm / H, text, ha="left", va="bottom",
                fontsize=TOP_LETTER_PT, fontweight="bold", color=C["ink"])

        def to_frac(left_mm, width_mm):
            return lambda p: (p - left_mm) / width_mm

        def bracket(ax, fx, x_mm, y_lo, y_hi, code):
            trans = ax.get_yaxis_transform()
            ax.plot([fx(x_mm)] * 2, [y_lo, y_hi], color=C["grey"], lw=0.7,
                    solid_capstyle="butt", transform=trans, clip_on=False,
                    zorder=2)
            ax.text(fx(x_mm + 1.7), (y_lo + y_hi) / 2, code, rotation=90,
                    ha="center", va="center", fontsize=TEXT_PT, color=C["ink"],
                    transform=trans, clip_on=False)

        # -------------------------------------------------------------- panel a
        A_L, A_W = 25.0, 34.0
        ax = ax_mm(A_L, ROW_TOP, A_W, ROW_H)
        top_letter_artists = [letter(2.0, TOP_LETTER_Y, "a")]
        fa = to_frac(A_L, A_W)
        trans = ax.get_yaxis_transform()
        n_rows_a = len(a_rows)
        # The flag sits at the very end of the axis so that it reads as "value
        # beyond the axis" and never as a bar clipped by the frame.
        flag_x = a_hi + 0.135 * a_span
        for i, row in enumerate(a_rows):
            y = (n_rows_a - 1) - i
            code, colour, mark = STRAT_STYLE[row["stratum"]]
            if row["source"] is None:
                ax.add_patch(Rectangle(
                    (fa(A_L + 1.0), y - 0.34), 1.0 - fa(A_L + 1.0) - 0.01, 0.68,
                    transform=trans, facecolor=NA_FACE, edgecolor=NA_EDGE,
                    linewidth=0.0, hatch="////", zorder=1))
                ax.text(0.5, y, "not applicable", ha="center", va="center",
                        fontsize=TEXT_PT, transform=trans, zorder=3)
                ax.text(fa(5.0), y, f"{code} (0)", ha="left", va="center",
                        fontsize=TEXT_PT, transform=trans, clip_on=False)
                continue
            ax.text(fa(5.0), y, f"{row['label']} ({row['n_groups']})",
                    ha="left", va="center", fontsize=TEXT_PT, transform=trans,
                    clip_on=False)
            if abs(row["value"]) > OFF_SCALE_LIMIT:
                ax.scatter([flag_x], [y], s=15, marker=">", color=colour,
                           zorder=3)
                ax.text(a_lo - 0.06 * a_span, y,
                        f"{row['value']:+,.3f} "
                        f"({row['ridge']:,.3f}\N{RIGHTWARDS ARROW}"
                        f"{row['free']:,.3f})",
                        ha="left", va="center", fontsize=TEXT_PT,
                        color=DARK_PURPLE,
                        zorder=3,
                        bbox={"facecolor": C["white"], "edgecolor": "none",
                              "alpha": 0.85, "pad": 0.6})
            else:
                ax.scatter([row["value"]], [y], s=15, marker=mark,
                           facecolor=colour, edgecolor=C["white"],
                           linewidth=0.3, zorder=3)
        start = 0
        for stratum in STRAT_STYLE:
            count = sum(1 for r in a_rows if r["stratum"] == stratum)
            bracket(ax, fa, 1.5,
                    (n_rows_a - 1) - (start + count - 1) - 0.36,
                    (n_rows_a - 1) - start + 0.36, STRAT_STYLE[stratum][0])
            start += count
        ax.axvline(0.0, color=C["grey"], lw=0.6, ls=":", zorder=1)
        ax.set_xlim(a_lo - 0.12 * a_span, a_hi + 0.16 * a_span)
        ax.set_ylim(-0.7, n_rows_a - 0.3)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
        ax.set_xlabel("per-source median $\\Delta$RMSE\nat $K = 3$ (mV)",
                      fontsize=LABEL_PT, labelpad=2.0, linespacing=1.25)
        fc.clean_axis(ax)

        # ------------------------------------------------------------ panel b/c
        def deletion_panel(rows, left_mm, width_mm, text_mm, bracket_mm,
                           x_label, *, open_face_key=None):
            ax = ax_mm(left_mm, ROW_TOP, width_mm, ROW_H)
            fx = to_frac(left_mm, width_mm)
            trans = ax.get_yaxis_transform()
            n_rows = len(rows)
            for i, row in enumerate(rows):
                y = (n_rows - 1) - i
                code, colour, mark = DEL_STYLE[row["stratum"]]
                ax.hlines(y, 0.0, row["value"], color=STEM, lw=0.7, zorder=0)
                hollow = bool(open_face_key and row[open_face_key])
                ax.scatter([row["value"]], [y], s=17, marker=mark,
                           facecolor=C["white"] if hollow else colour,
                           edgecolor=colour if hollow else C["white"],
                           linewidth=0.6 if hollow else 0.3, zorder=3)
                ax.text(fx(text_mm), y + 0.19, row["label"], ha="left",
                        va="center", fontsize=TEXT_PT, transform=trans,
                        clip_on=False)
                ax.text(fx(text_mm), y - 0.30,
                        f"{row['src_left']} src, {row['grp_left']} grp",
                        ha="left", va="center", fontsize=TEXT_PT, color=NOTE,
                        transform=trans, clip_on=False)
            start = 0
            for stratum in DEL_STYLE:
                count = sum(1 for r in rows if r["stratum"] == stratum)
                if not count:
                    continue
                bracket(ax, fx, bracket_mm,
                        (n_rows - 1) - (start + count - 1) - 0.42,
                        (n_rows - 1) - start + 0.42, DEL_STYLE[stratum][0])
                start += count
            ax.axvline(0.0, color=C["grey"], lw=0.6, ls=":", zorder=1)
            ax.set_xlim(*bc_lim)
            ax.set_ylim(-0.7, n_rows - 0.3)
            ax.set_yticks([])
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
            ax.set_xlabel(x_label, fontsize=LABEL_PT, labelpad=2.0,
                          linespacing=1.25)
            fc.clean_axis(ax)

        top_letter_artists.append(letter(62.0, TOP_LETTER_Y, "b"))
        deletion_panel(b_rows, 83.0, 32.0, 67.0, 63.5,
                       "median $\\Delta$RMSE at $K = 3$ (mV)\n"
                       "after deleting one data source")
        top_letter_artists.append(letter(119.0, TOP_LETTER_Y, "c"))
        deletion_panel(c_rows, 146.5, 32.0, 124.0, 120.5,
                       "median $\\Delta$RMSE at $K = 3$ (mV)\n"
                       "after deleting one\nshared-provenance block",
                       open_face_key="duplicates_source_row")

        # -------------------------------------------------------------- panel d
        letter(2.0, 71.0, "d")
        # Card axes work in millimetres so the rounded corners stay isotropic.
        CHIP_MM = TEXT_PT * 0.500 / 2.835  # conservative mm per character
        cax = ax_mm(42.0, 70.5, 128.0, 5.6)
        cax.set_xlim(0, 128.0)
        cax.set_ylim(0, 5.6)
        cax.axis("off")
        x = 0.0
        for text, face, edge, colour in (
                (f"{len(d_ordered)} configuration-group deletions",
                 "#EDF3F9", "#9DBBD6", C["ink"]),
                (f"{retained[0]} groups retained in each",
                 "#EDF3F9", "#9DBBD6", C["ink"]),
                (f"post-hoc scan; not adjusted across the {len(d_ordered)} "
                 "deletions", C["white"], C["vermillion"], C["vermillion"])):
            width = len(text) * CHIP_MM + 3.0
            cax.add_patch(FancyBboxPatch(
                (x, 0.8), width, 4.0,
                boxstyle="round,pad=0.15,rounding_size=1.0", linewidth=0.5,
                edgecolor=edge, facecolor=face, mutation_scale=1.0, zorder=2))
            cax.text(x + width / 2, 2.8, text, ha="center", va="center",
                     fontsize=TEXT_PT,
                     color=(DARK_VERMILLION
                            if colour == C["vermillion"] else colour),
                     zorder=3)
            x += width + 2.8

        D_L, D_W = 42.0, 62.0
        ax_eff = ax_mm(D_L, 12.0, D_W, 55.0)
        ax_p = ax_mm(116.0, 12.0, 54.0, 55.0)
        fd = to_frac(D_L, D_W)
        trans = ax_eff.get_yaxis_transform()
        for y, row in zip(d_y, d_ordered.itertuples()):
            is_inf = str(row.omitted_configuration_group) == inf_group
            mark = SHAPE[str(row.source_marker_shape)]
            colour = C["vermillion"] if is_inf else C["blue"]
            size = 22 if is_inf else 15
            zed = 4 if is_inf else 3
            ax_eff.hlines(y, full_mean, row.eff, color=STEM, lw=0.7, zorder=0)
            ax_eff.scatter([row.eff], [y], s=size, marker=mark,
                           facecolor=colour, edgecolor=C["white"],
                           linewidth=0.35, zorder=zed)
            ax_p.hlines(y, full_p, row.P, color=STEM, lw=0.7, zorder=0)
            ax_p.scatter([row.P], [y], s=size, marker=mark, facecolor=colour,
                         edgecolor=C["white"], linewidth=0.35, zorder=zed)
            ax_eff.text(fd(2.0), y, str(row.omitted_configuration_group),
                        ha="left", va="center", fontsize=TEXT_PT,
                        color=DARK_VERMILLION if is_inf else C["ink"],
                        transform=trans, clip_on=False)
            ax_eff.text(fd(40.0), y, DISPLAY[str(row.source_id)], ha="right",
                        va="center", fontsize=TEXT_PT, color=NOTE,
                        transform=trans, clip_on=False)
        d_lo = float(min(d_ordered["eff"].min(), full_mean))
        d_hi = float(max(d_ordered["eff"].max(), full_mean))
        d_span = d_hi - d_lo
        p_lo, p_hi = float(d_ordered["P"].min()) / 1.9, 1.45
        for axis, value, lo, hi in (
                (ax_eff, full_mean, d_lo - 0.09 * d_span, d_hi + 0.09 * d_span),
                (ax_p, full_p, p_lo, p_hi)):
            axis.axvline(value, color=C["grey"], lw=0.48, ls=(0, (2, 2)),
                         zorder=1)
            axis.set_xlim(lo, hi)
            axis.set_ylim(-0.7, len(d_ordered) - 0.3)
            axis.set_yticks([])
            axis.text(value, 1.012, "All 18", ha="center", va="bottom",
                      fontsize=TEXT_PT, color=NOTE, zorder=5,
                      transform=axis.get_xaxis_transform())
            fc.clean_axis(axis)
        ax_eff.xaxis.set_major_locator(mpl.ticker.MultipleLocator(2))
        ax_eff.set_xlabel("paired mean $\\Delta$RMSE at $K = 3$ (mV)\n"
                          "after deleting one configuration group",
                          fontsize=LABEL_PT, labelpad=2.0, linespacing=1.25)
        ax_p.set_xscale("log")
        ax_p.set_xlim(p_lo, p_hi)
        # Decade labels are written out rather than typeset as mathtext powers:
        # a mathtext exponent renders its digits at 0.7 of the nominal size,
        # which would put glyphs below the 5-pt floor of the figure contract.
        decades = [t for t in (0.001, 0.01, 0.1, 1.0) if p_lo <= t <= p_hi]
        ax_p.set_xticks(decades)
        ax_p.set_xticklabels([("%g" % t) for t in decades], fontsize=5.8)
        ax_p.xaxis.set_minor_locator(
            mpl.ticker.LogLocator(base=10.0, subs=(2.0, 5.0)))
        ax_p.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax_p.tick_params(axis="x", which="minor", length=1.8, width=0.5)
        ax_p.set_xlabel("within-deletion sensitivity $P$ (Holm)",
                        fontsize=LABEL_PT, labelpad=2.0)
        ax_p.annotate(
            f"Ir/TiN omitted\n$P = {float(inf_row['P']):.6f}$\n(post hoc)",
            xy=(float(inf_row["P"]), len(d_ordered) - 1),
            xytext=(0.020, len(d_ordered) - 4.6), textcoords="data",
            ha="left", va="top", fontsize=TEXT_PT, color=DARK_VERMILLION,
            linespacing=1.10, zorder=6,
            arrowprops={"arrowstyle": "-", "color": DARK_VERMILLION,
                        "lw": 0.45, "shrinkA": 2.0, "shrinkB": 2.0},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": C["white"],
                  "edgecolor": DARK_VERMILLION, "linewidth": 0.45,
                  "alpha": 0.94})

        # ------------------------- T1 deletion-resolution ladder (card, in d)
        # The three deletion units of this figure are nested, not parallel.
        # Counts come from the same master rows the panels plot.
        t1_units = stratum_units("T1_primary_dev_PEM")
        t1_blocks = sorted({src_block[s] for s in t1_units})
        multi = [b for b in t1_blocks
                 if len([s for s in t1_units if src_block[s] == b]) > 1]
        if len(multi) != 1:
            raise AssertionError(f"expected one multi-source T1 block: {multi}")
        L_W, L_H = 40.0, 24.0
        lax = ax_mm(118.0, 14.0, L_W, L_H)
        lax.set_xlim(0, L_W)
        lax.set_ylim(0, L_H)
        lax.axis("off")

        def _lchip(y_bottom, text):
            width = len(text) * CHIP_MM + 2.4
            lax.add_patch(FancyBboxPatch(
                (6.5, y_bottom), width, 3.4,
                boxstyle="round,pad=0.15,rounding_size=1.0", linewidth=0.5,
                edgecolor="#9DBBD6", facecolor="#EDF3F9", mutation_scale=1.0,
                zorder=2))
            lax.text(6.5 + width / 2, y_bottom + 1.7, text, ha="center",
                     va="center", fontsize=TEXT_PT, zorder=3)

        _lchip(20.3, f"{sum(t1_units.values())} configuration groups (d)")
        _lchip(13.8, f"{len(t1_units)} data sources (b)")
        _lchip(7.3, f"{len(t1_blocks)} shared-provenance blocks (c)")
        lax.text(6.5, 12.4, " · ".join(f"{DISPLAY[s]} {t1_units[s]}"
                                       for s in sorted(t1_units)),
                 ha="left", va="center", fontsize=TEXT_PT, color=NOTE)
        lax.text(6.5, 5.9, BLOCK_DISPLAY[multi[0]], ha="left", va="center",
                 fontsize=TEXT_PT, color=NOTE)
        lax.text(6.5, 4.2, "= " + " + ".join(DISPLAY[s] for s in sorted(t1_units)
                                             if src_block[s] == multi[0]),
                 ha="left", va="center", fontsize=TEXT_PT, color=NOTE)
        lax.text(1.7, 1.6, "hierarchy counts, not replications", ha="left",
                 va="center", fontsize=TEXT_PT, color=DARK_VERMILLION)
        lax.plot([1.7] * 2, [3.4, 23.7], color=C["grey"], lw=0.7,
                 solid_capstyle="butt", zorder=1)
        lax.text(3.3, 13.5, "T1", rotation=90, ha="center", va="center",
                 fontsize=TEXT_PT, color=C["ink"])
        lax.plot([4.9] * 2, [20.2, 12.2], color=C["grey"], lw=0.7,
                 solid_capstyle="butt", zorder=1)
        lax.annotate("", xy=(5.9, 15.5), xytext=(4.9, 15.5),
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["grey"],
                                     shrinkA=0, shrinkB=0))
        lax.annotate("", xy=(4.9, 11.4), xytext=(4.9, 12.2),
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["grey"],
                                     shrinkA=0, shrinkB=0))

        # ------------------------------------------- compact decoder-only notes
        # The caption is the semantic master.  These aligned lines retain only
        # the keys needed to decode marks without repeating caption prose.
        FOOT_TOP = 87.0 / H
        tier_head = (" · ".join(STRAT_FULL[s] for s in list(STRAT_STYLE)[:3])
                      + "\n"
                      + " · ".join(STRAT_FULL[s] for s in list(STRAT_STYLE)[3:])
                      + ".")
        fig.text(1.5 / W, FOOT_TOP, tier_head + "\n" + _tw.fill(
            f"($n$) = configuration groups ({n_single_group} single-group "
            "rows). Dotted: equal RMSE. Arrow: exact off-scale value, not a "
            "bar.", 67),
            ha="left", va="top", fontsize=TEXT_PT, color=NOTE,
            linespacing=1.22)
        fig.text(63.5 / W, FOOT_TOP, _tw.fill(
            "Grey pair: sources/groups retained. Stems join zero to each "
            "estimate; descriptive sensitivity only, with no interval.", 55),
            ha="left", va="top", fontsize=TEXT_PT, color=NOTE,
            linespacing=1.22)
        fig.text(120.5 / W, FOOT_TOP, _tw.fill(
            f"Open: one-source block (= panel b; {n_single_block} of "
            f"{len(c_rows)}). Filled: two-source block ({n_multi_block}). "
            "Deletion units are related, not independent replications.", 63),
            ha="left", va="top", fontsize=TEXT_PT, color=NOTE,
            linespacing=1.22)
        # ----------------------------------------------- source data + bundle
        a_keys = list(zip(k3["stratum"].astype(str), k3["source"].astype(str)))
        a_display = {(r["stratum"], r["source"]) for r in a_rows
                     if r["source"] is not None}
        a_out = k3.assign(
            displayed_in_panel=[key in a_display for key in a_keys],
            off_scale_flag=[key in a_display and abs(float(v)) > OFF_SCALE_LIMIT
                            for key, v in zip(a_keys, k3["diff_median"])],
            off_scale_display_limit_mV=OFF_SCALE_LIMIT,
            single_configuration_group_row=k3["n_groups"].astype(int).eq(1))
        b_index = {(r["stratum"], r["omitted"]): r for r in b_rows}
        b_keys = list(zip(loso_k3["stratum"].astype(str),
                          loso_k3["omitted_source"].astype(str)))
        b_out = loso_k3.assign(
            displayed_in_panel=[key in b_index for key in b_keys],
            data_sources_retained=[b_index[key]["src_left"] if key in b_index
                                   else "" for key in b_keys],
            configuration_groups_retained=[
                b_index[key]["grp_left"] if key in b_index else ""
                for key in b_keys])
        c_index = {(r["stratum"], r["block"]): r for r in c_rows}
        c_keys = list(zip(block_k3["stratum"].astype(str),
                          block_k3["omitted_shared_provenance_block_id"]
                          .astype(str)))
        c_out = block_k3.assign(
            displayed_in_panel=[key in c_index for key in c_keys],
            deleted_data_sources=["|".join(c_index[key]["members"])
                                  if key in c_index else "" for key in c_keys],
            deleted_data_source_count=[len(c_index[key]["members"])
                                       if key in c_index else ""
                                       for key in c_keys],
            data_sources_retained=[c_index[key]["src_left"] if key in c_index
                                   else "" for key in c_keys],
            configuration_groups_retained=[
                c_index[key]["grp_left"] if key in c_index else ""
                for key in c_keys],
            reproduces_source_deletion_row=[
                (c_index[key]["duplicates_source_row"] or "")
                if key in c_index else "" for key in c_keys])
        d_out = d_ordered[[
            "omitted_configuration_group", "source_id", "source_marker_shape",
            "eff", "P", "remaining_equally_weighted_configuration_groups",
            "deletion_scan_status"]].assign(
                display_row_from_top=np.arange(len(d_ordered)),
                direct_callout_group=[str(g) == inf_group for g
                                      in d_ordered["omitted_configuration_group"]])
        ref_out = ref[["full_sample_mean_difference_mV",
                       "full_sample_Holm_adjusted_P", "reference_population",
                       "reference_line_style", "stem_interpretation",
                       "delta_RMSE_definition",
                       "negative_value_interpretation"]].copy()
        src = SDIR / "Supplementary_Figure_S4_source_data.csv"
        fc.write_source_data(
            [("panel_a_per_source", A3_PATH, a_out),
             ("panel_b_loso", B3_PATH, b_out),
             ("panel_c_blockdel", C3_PATH, c_out),
             ("panel_d_group_deletion", ED4_PATH, d_out),
             ("panel_d_all18_reference", ED4_PATH, ref_out)],
            src)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        rendered_top_margin_mm = min(
            (fig.bbox.ymax - artist.get_window_extent(renderer).ymax)
            / fig.dpi * fc.MM_PER_INCH
            for artist in top_letter_artists
        )
        if rendered_top_margin_mm < 1.5:
            raise AssertionError(
                "S4 rendered panel-index top margin is only "
                f"{rendered_top_margin_mm:.3f} mm")
        observed_font = float(fc.observed_min_font(fig))
        if observed_font < 5.5 - 1e-9:
            raise AssertionError(
                f"S4 final-size text below 5.5 pt: {observed_font:.3f}")
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S4", output_dir=FDIR,
            source_inputs=[A3_PATH, B3_PATH, C3_PATH, ED4_PATH, HIER_PATH],
            source_data_path=src, script_path=Path(__file__),
            assertions={
                "panel_a_rows_displayed": int(n_a_plotted),
                "panel_a_registered_strata": int(len(STRAT_STYLE)),
                "panel_a_single_group_rows": int(n_single_group),
                "panel_a_off_scale_rows": int(len(off_rows)),
                "panel_a_off_scale_display_limit_mV": OFF_SCALE_LIMIT,
                "panel_b_rows_displayed": int(len(b_rows)),
                "panel_c_rows_displayed": int(len(c_rows)),
                "panel_c_single_source_block_rows": int(n_single_block),
                "panel_c_multi_source_block_rows": int(n_multi_block),
                "panel_c_rows_reproducing_panel_b_source_deletion":
                    int(n_single_block),
                "group_deletions": int(len(del18)),
                "influential_group_deletions": int(influential.sum()),
                "remaining_configuration_groups_per_deletion": int(retained[0]),
                "all18_reference_mean_difference_mV": full_mean,
                "all18_reference_Holm_adjusted_P": full_p,
                "other_17_P_range": [float(other_p.min()), float(other_p.max())],
                "significance_threshold_line_drawn": False,
                "uncertainty_intervals_drawn": int(n_intervals),
                "off_scale_labels": "three-decimal exact values",
                "compact_decoder_notes": True,
                "panel_titles": "none",
                "panel_index_top_safety_margin_mm":
                    round(top_letter_safety_mm, 3),
                "panel_index_rendered_top_margin_mm":
                    round(rendered_top_margin_mm, 3),
                "minimum_font_pt_observed": observed_font})
    print(f"S4 done (panel a rows={n_a_plotted}, single-source blocks="
          f"{n_single_block}/{len(c_rows)}, off-scale={len(off_rows)})")


# =========================================================================== S5
def fig_s5() -> None:
    """External per-curve, window and metadata analyses.

    Panel titles are intentionally absent: every description lives in the
    caption and only honesty tags and decode keys remain inside the panels.
    Colour and marker shape encode the evaluation specification exactly as in
    Extended Data Fig. 5 (blue circle, prespecified full-curve rule; teal
    square, window anchors scored in the window; orange diamond, full-range
    anchors scored in the window; open purple diamond, retrospective fixed
    OEDI-source fit).  Source identity is carried by axis grouping and labels
    only, never by colour.  Every count, median and threshold shown is derived
    from the frozen masters and bound by an assertion.
    """
    from matplotlib.patches import FancyBboxPatch

    PERCURVE_PATH = TAB2 / "ED_Table6C_anchor_window_per_curve.csv"
    LEDGER_PATH = TAB2 / "ED_Table5_external_evidence_ledger.csv"
    CROSS_PATH = TAB2 / "ED_Table6A_external_estimand_crosswalk.csv"
    UNIT_PATH = GATE / "registries" / "experimental_unit_registry.csv"
    WINDOW_MASTER_PATH = ROOT / "results" / "calibration" / \
        "external_window_sensitivity.json"
    TRANSFER_PATHS = [
        ROOT / "results" / "calibration" / "brundiers_transfer.json",
        ROOT / "results" / "calibration" / "krammer_transfer.json",
        ROOT / "results" / "calibration" / "tan_transfer.json",
    ]

    percurve = pd.read_csv(PERCURVE_PATH)
    ledger = pd.read_csv(LEDGER_PATH)
    cross = pd.read_csv(CROSS_PATH)
    units = pd.read_csv(UNIT_PATH)

    # Bind the otherwise ambiguous "three-source fit" label to its actual T1
    # development sources and explicitly exclude all external T3 targets.
    t1_fit_sources = ["OEDI_8567", "UCT_Prague_2024", "CharlesU_2024"]
    t3_target_sources = {
        "Brundiers_LUH_2025", "Krammer_AIT_2026", "Tan_NatComm_2025"}
    window_master = json.loads(WINDOW_MASTER_PATH.read_text(encoding="utf-8"))
    if "no external curve enters the fit" not in str(window_master["prior"]) or \
            "equal total weight" not in str(window_master["prior"]):
        raise AssertionError("external-window fit/exclusion contract changed")
    for transfer_path in TRANSFER_PATHS:
        transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
        fit = transfer["per_prior"]["dev3_80C1bar_leaveNRELout"]
        if fit["prior_sources"] != t1_fit_sources:
            raise AssertionError(
                f"{transfer_path.name}: T1 three-source roster changed")
        if transfer["target_source"]["source"] in set(fit["prior_sources"]):
            raise AssertionError(
                f"{transfer_path.name}: external target entered its source fit")
        if transfer["target_source"]["source"] not in t3_target_sources:
            raise AssertionError(
                f"{transfer_path.name}: unexpected external target source")
        if transfer["prior_weighting"] != \
                "equal total fit weight per (source, configuration group)":
            raise AssertionError(
                f"{transfer_path.name}: source-fit weighting changed")

    # ------------------------------------------------- derived reader labels
    def source_label(source_id) -> str:
        head = str(source_id).split("_")[0]
        # Reader-facing source names; Liu is the first creator of the cited dataset.
        return {"NREL": "NREL stack", "Tan": "Liu"}.get(head, head)

    def record_label(source_id, curve_id, *, compact: bool) -> str:
        text = str(curve_id)
        head = str(source_id).split("_")[0] + "_"
        if text.startswith(head):
            text = text[len(head):]
        if compact and text.startswith("MEA_"):
            text = text[len("MEA_"):]
        if text.endswith("_mean"):
            text = text[: -len("_mean")]
        text = text.replace("_", " ")
        if compact and len(text) > 9:
            text = text.split(" ")[0]
        if text.lower() not in str(curve_id).replace("_", " ").lower():
            raise AssertionError(f"record label {text!r} is not part of {curve_id}")
        return text

    def wrap_words(text, budget: int) -> list:
        lines, current = [], ""
        for word in str(text).split():
            candidate = f"{current} {word}".strip()
            if len(candidate) <= budget or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    # ------------------------------------------------------ metadata records
    tier_rows = (ledger[ledger["evidence_tier"].isin(["T2", "T3"])]
                 .reset_index(drop=True))
    unit_columns = ["source", "curve_id", "physical_unit_id",
                    "physical_unit_status", "device_stack"]
    unit_subset = (units.loc[units["curve_id"].isin(set(tier_rows["curve_id"])),
                             unit_columns].reset_index(drop=True))
    meta = tier_rows.merge(unit_subset, on=["source", "curve_id"], how="left",
                           validate="one_to_one")
    if len(meta) != len(tier_rows) or meta["physical_unit_status"].isna().any():
        raise AssertionError("experimental-unit registry join failed for T2/T3 records")
    if not meta["physical_unit_status"].str.contains("unresolved", case=False).all():
        raise AssertionError("physical-unit identity is no longer unresolved")

    # Every metadata statement made in the caption is bound to the master here,
    # so the figure cannot be rebuilt with a silently changed boundary.
    basis_code = {"reported_numeric": "dir.",
                  "source_documented_atmospheric": "src.",
                  "method_inferred_ambient": "inf."}
    tier_counts = {str(key): int(value)
                   for key, value in meta["evidence_tier"].value_counts().items()}
    if tier_counts != {"T3": 12, "T2": 1}:
        raise AssertionError(f"T2/T3 record composition changed: {tier_counts}")
    facility_counts = {str(key): int(value) for key, value
                       in meta["facility_evidence_status"].value_counts().items()}
    if facility_counts != {"unresolved": 12,
                           "established_from_public_metadata": 1}:
        raise AssertionError(f"facility-evidence split changed: {facility_counts}")
    geometry_assumed = sorted(set(
        meta.loc[meta["evidence_tier"].eq("T2"), "area_geometry_assumption"]))
    if geometry_assumed != ["assumed N_cells=200, A_cell=1500 cm2 (stack telemetry)"]:
        raise AssertionError(f"NREL stack geometry assumption changed: {geometry_assumed}")
    card_attributes = ["evidence_tier", "T_K", "P_bar", "pressure_evidence_status",
                       "area_geometry_assumption", "facility_evidence_status",
                       "physical_unit_status"]
    for source, block in meta.groupby("source", sort=False):
        for column in card_attributes:
            if block[column].astype(str).nunique() != 1:
                raise AssertionError(f"{source}: {column} is not homogeneous "
                                     "across its curve records")
    pressure_pairs = {}
    for source, block in meta.groupby("source", sort=False):
        pressure_pairs[source_label(source)] = (
            round(float(block["P_bar"].iloc[0]), 2),
            basis_code[str(block["pressure_evidence_status"].iloc[0])])
    if pressure_pairs != {"NREL stack": (30.02, "dir."), "Brundiers": (30.0, "dir."),
                          "Krammer": (1.0, "inf."), "Liu": (1.0, "src.")}:
        raise AssertionError(f"pressure value/basis pairs changed: {pressure_pairs}")

    # --------------------------------------------- shared per-record row grid
    order = [source for source in dict.fromkeys(tier_rows["source"])
             if source in set(percurve["source"])]
    if len(order) != percurve["source"].nunique():
        raise AssertionError("per-curve sources are not covered by the T2/T3 ledger")
    rank = {source: index for index, source in enumerate(order)}
    percurve = (percurve.assign(_order=percurve["source"].map(rank))
                .sort_values("_order", kind="stable")
                .drop(columns="_order").reset_index(drop=True))

    spec = (
        ("ridge_full_curve_mV", C["blue"], "o", "full curve (prespecified)"),
        ("ridge_window_restricted_mV", C["teal"], "s",
         "window anchors + window score (post-hoc)"),
        ("ridge_full_anchors_scored_in_window_mV", C["orange"], "D",
         "full-range anchors + window score (post-hoc)"),
    )
    value_columns = [column for column, *_ in spec]
    fc.require_columns(percurve, value_columns + ["source", "curve_id"],
                       label="ED_Table6C")
    fc.require_finite(percurve, value_columns, label="ED_Table6C")

    group_gap = 0.85
    ypos, blocks, cursor = [], [], 0.0
    for source in order:
        count = int(percurve["source"].eq(source).sum())
        blocks.append((source, cursor, cursor + count - 1.0))
        ypos.extend(cursor + np.arange(count, dtype=float))
        cursor += count + group_gap
    ypos = np.asarray(ypos, dtype=float)
    last_row = cursor - group_gap - 1.0
    row_labels = [record_label(row.source, row.curve_id, compact=True)
                  for row in percurve.itertuples()]
    if len(set(row_labels)) != len(row_labels):
        raise AssertionError("compact record labels are not unique")
    x_hi = float(4.0 * np.ceil(
        (float(np.nanmax(percurve[value_columns].to_numpy(dtype=float))) + 3.0) / 4.0))

    # --------------------------- post-hoc window: threshold bound to the data
    def anchor_values(text):
        return [float(value) for value in str(text).split("|")]

    window_anchors = [value for text in percurve["window_anchor_currents_A_cm2"]
                      for value in anchor_values(text)]
    full_anchors = [value for text in percurve["full_anchor_currents_A_cm2"]
                    for value in anchor_values(text)]
    window_threshold = 0.1
    displaced = [value for value in full_anchors if value < window_threshold]
    if not max(displaced) < window_threshold <= min(window_anchors):
        raise AssertionError("declared window threshold is not bracketed by the "
                             "stored anchor currents")
    if len(displaced) != int(percurve["n_low_anchors_below_window"].sum()):
        raise AssertionError("displaced low anchors disagree with the stored count")
    if not (percurve["n_points_in_window"] < percurve["n_points"]).all():
        raise AssertionError("window restriction no longer truncates the support")

    # ------------------------- prespecified source medians bound to ED Table 2
    cross = (cross.assign(_order=cross["source"].map(rank))
             .sort_values("_order", kind="stable")
             .drop(columns="_order").reset_index(drop=True))
    source_medians = {}
    for source in order:
        median = float(percurve.loc[percurve["source"].eq(source),
                                    "ridge_full_curve_mV"].median())
        canonical = float(cross.loc[cross["source"].eq(source),
                                    "canonical_ridge_mV"].iloc[0])
        if abs(round(median, 2) - canonical) > 5e-3:
            raise AssertionError(
                f"{source}: per-curve median {median} contradicts the frozen "
                f"three-source-fit full-curve value {canonical}")
        if int(cross.loc[cross["source"].eq(source), "n_groups"].iloc[0]) != int(
                percurve["source"].eq(source).sum()):
            raise AssertionError(f"{source}: crosswalk group count differs from records")
        source_medians[source_label(source)] = round(median, 2)

    # Keep the 183-mm submission width while leaving the long, evidence-rich
    # caption enough vertical room on the compiled A4 review page.
    fig = fc.make_figure(158.0)
    gs = fig.add_gridspec(2, 2, left=0.088, right=0.982, top=0.955, bottom=0.075,
                          hspace=0.34, wspace=0.25, width_ratios=[1.15, 1.0],
                          height_ratios=[1.12, 1.0])
    x_lo = -0.016 * x_hi

    def group_labels(ax) -> None:
        transform = ax.get_yaxis_transform()
        for source, top, bottom in blocks:
            ax.plot([-0.142, -0.142], [top - 0.34, bottom + 0.34],
                    transform=transform, color=C["light_grey"], lw=0.9,
                    solid_capstyle="butt", clip_on=False, zorder=2)
            ax.text(-0.162, (top + bottom) / 2.0, source_label(source),
                    transform=transform, rotation=90, ha="center", va="center",
                    fontsize=5.5, fontweight="bold", color=C["ink"])

    def row_axis(ax) -> None:
        ax.set_yticks(ypos)
        ax.set_yticklabels(row_labels, fontsize=5.5)
        ax.tick_params(axis="y", length=0, pad=1.6)
        ax.set_ylim(last_row + 0.95, -0.95)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks(np.arange(0.0, x_hi + 1.0, 20.0))
        ax.set_xticks(np.arange(10.0, x_hi, 20.0), minor=True)
        fc.clean_axis(ax)
        ax.set_xlabel("ridge residual RMSE (mV)", fontsize=5.8)

    def framed_legend(ax, handles, **kwargs) -> None:
        legend = ax.legend(handles=handles, fontsize=5.5, handlelength=1.35,
                           handletextpad=0.45, labelspacing=0.34,
                           borderaxespad=0.4, frameon=True, fancybox=True,
                           framealpha=0.96, facecolor=C["white"],
                           edgecolor=C["light_grey"], **kwargs)
        legend.get_frame().set_linewidth(0.45)
        if legend.get_title().get_text():
            legend.get_title().set_color(C["grey"])
            legend.get_title().set_fontsize(5.5)

    # --- a: per-curve result under the prespecified full-curve rule ---------
    def panel_a(ax) -> None:
        fc.panel_label(ax, "a", x=-0.150, y=1.015)
        values = percurve["ridge_full_curve_mV"].to_numpy(dtype=float)
        for y, value in zip(ypos, values):
            ax.plot([x_lo, value], [y, y], color=C["light_grey"], lw=0.5,
                    solid_capstyle="butt", zorder=1)
        ax.scatter(values, ypos, s=19, marker="o", color=C["blue"],
                   edgecolor=C["white"], linewidth=0.35, zorder=3)
        for source, top, bottom in blocks:
            median = source_medians[source_label(source)]
            ax.plot([median, median], [top - 0.44, bottom + 0.44],
                    color=C["grey"], lw=0.9, solid_capstyle="butt", zorder=2)
        group_labels(ax)
        row_axis(ax)
        framed_legend(ax, [
            mpl.lines.Line2D([], [], ls="none", marker="o", ms=3.1,
                             markerfacecolor=C["blue"], markeredgecolor=C["blue"],
                             label="prespecified full-curve rule"),
            mpl.lines.Line2D([], [], ls="none", marker="|", ms=4.2, mew=0.9,
                             color=C["grey"], label="source median"),
        ], loc="lower right")

    # --- b: post-hoc anchor/window sensitivity per curve record -------------
    def panel_b(ax) -> None:
        fc.panel_label(ax, "b", x=-0.150, y=1.015)
        dodge = (-0.30, 0.0, 0.30)
        for y, values in zip(ypos, percurve[value_columns].to_numpy(dtype=float)):
            ax.plot(values, [y + offset for offset in dodge],
                    color=C["light_grey"], lw=0.6, solid_capstyle="round",
                    zorder=1)
        for (column, colour, marker, _label), offset, size in zip(
                spec, dodge, (18.0, 17.0, 17.0)):
            ax.scatter(percurve[column].to_numpy(dtype=float), ypos + offset,
                       s=size, marker=marker, color=colour,
                       edgecolor=C["white"], linewidth=0.35, zorder=3)
        group_labels(ax)
        row_axis(ax)
        framed_legend(ax, [
            mpl.lines.Line2D([], [], ls="none", marker=marker, ms=3.3,
                             markerfacecolor=colour, markeredgecolor=colour,
                             label=label)
            for _column, colour, marker, label in spec
        ], loc="lower right",
            # Units on the baseline: mathtext superscripts render at 0.7x the
            # nominal size and would fall below the 5 pt floor.
            title=f"$J$ ≥ {window_threshold:g} A/cm² window, exploratory")

    # --- c: metadata and provenance boundary, one card per source -----------
    def panel_c(ax) -> None:
        blank(ax)
        fc.panel_label(ax, "c", x=-0.150, y=1.015)
        meta_grey = "#5F6368"
        chip_styles = {
            "assumed": ("#FBEDE4", C["vermillion"], C["vermillion"], "bold", False),
            "inferred": ("#FBF1D8", C["orange"], "#8A5D00", "bold", False),
            "unresolved": ("#EBEEF1", meta_grey, meta_grey, "normal", True),
        }
        chip_pad, chip_size = 0.30, 5.5
        # Chip padding expressed in axes fractions, so a left-aligned chip can be
        # set flush with the plain-text column: a pressure value must never be
        # separated from its basis code by an uneven gap.
        chip_inset = (chip_pad * chip_size / 72.0 * 25.4
                      / (ax.get_position().width * fc.FULL_WIDTH_MM))

        def chip(x, y, text, style, *, ha="center"):
            face, edge, colour, weight, dashed = chip_styles[style]
            ax.text(x + chip_inset if ha == "left" else x, y, text,
                    transform=ax.transAxes, ha=ha, va="center",
                    fontsize=chip_size, color=colour, fontweight=weight,
                    bbox=dict(boxstyle=f"round,pad={chip_pad},rounding_size=0.55",
                              facecolor=face, edgecolor=edge, linewidth=0.55,
                              linestyle=(0, (2.2, 1.6)) if dashed else "solid"))

        def label(x, y, text, *, ha="center", size=5.5, colour=None,
                  weight="normal"):
            ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="center",
                    fontsize=size, color=colour or meta_grey,
                    fontweight=weight, linespacing=1.15)

        x_bar, x_text = -0.148, -0.130
        x_temp, x_press, x_basis = 0.230, 0.396, 0.420
        x_geo, x_unit, x_fac = 0.600, 0.760, 0.928
        frame_x, frame_w = -0.170, 1.210
        ax.add_patch(FancyBboxPatch(
            (frame_x, 0.012), frame_w, 0.973,
            boxstyle="round,pad=0.0,rounding_size=0.02", transform=ax.transAxes,
            facecolor="none", edgecolor=C["light_grey"], linewidth=0.7,
            zorder=0.5, clip_on=False))
        for x, text in ((x_temp, "T (°C)"), (0.398, "P (bar(a)) / basis"),
                        (x_geo, "geometry\nbasis"), (x_unit, "unit identity"),
                        (x_fac, "facility\nevidence")):
            label(x, 0.941, text, size=5.5)

        card_h, card_gap, top = 0.190, 0.028, 0.905
        for index, source in enumerate(dict.fromkeys(meta["source"])):
            block = meta.loc[meta["source"].eq(source)]

            def unique(column, frame=block):
                values = sorted(set(frame[column].astype(str)))
                if len(values) != 1:
                    raise AssertionError(
                        f"{source}: {column} is not homogeneous across its records")
                return values[0]

            tier = unique("evidence_tier")
            centre = top - card_h / 2.0 - index * (card_h + card_gap)
            ax.add_patch(FancyBboxPatch(
                (-0.155, centre - card_h / 2.0), 1.180, card_h,
                boxstyle="round,pad=0.0,rounding_size=0.02",
                transform=ax.transAxes, facecolor="#F7F8FA",
                edgecolor=C["light_grey"], linewidth=0.55, zorder=1,
                clip_on=False))
            ax.add_patch(FancyBboxPatch(
                (x_bar, centre - card_h / 2.0 + 0.013), 0.009, card_h - 0.026,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                transform=ax.transAxes,
                facecolor=C["grey"],
                edgecolor="none", zorder=2, clip_on=False))

            role = ("MC250 block" if source_label(source) == "NREL stack"
                    else "external")
            head_lines = [] if tier != "T2" else wrap_words(
                record_label(source, unique("curve_id"), compact=False), 21)
            if len(head_lines) > 2:
                raise AssertionError(f"{source}: record identifier needs > 2 lines")
            offsets = ((0.060, 0.014) if head_lines else (0.030, -0.018))
            label(x_text, centre + offsets[0], source_label(source), ha="left",
                  size=6.0, colour=C["ink"], weight="bold")
            label(x_text, centre + offsets[1],
                  f"{tier} {role} · n = {len(block)}", ha="left", size=5.5)
            for line_index, text in enumerate(head_lines):
                label(x_text, centre - 0.032 - 0.034 * line_index, text,
                      ha="left", size=5.5)

            label(x_temp, centre, f"{round(float(unique('T_K')) - 273.15, 1):g}",
                  size=5.6, colour=C["ink"])
            label(x_press, centre, f"{float(unique('P_bar')):g}", ha="right",
                  size=5.6, colour=C["ink"])
            basis = basis_code[unique("pressure_evidence_status")]
            if basis == "inf.":
                chip(x_basis, centre, basis, "inferred", ha="left")
            else:
                label(x_basis, centre, basis, ha="left", size=5.5)
            if "assumed" in unique("area_geometry_assumption").lower():
                chip(x_geo, centre, "assumed", "assumed")
            else:
                label(x_geo, centre, "reported", size=5.5)
            chip(x_unit, centre, "unresolved", "unresolved")
            if unique("facility_evidence_status") == "established_from_public_metadata":
                label(x_fac, centre, "established", size=5.5)
            else:
                chip(x_fac, centre, "unresolved", "unresolved")

        counts = [int(meta["source"].eq(source).sum())
                  for source in dict.fromkeys(meta["source"])]
        label(frame_x + frame_w / 2.0, 0.036,
              f"{sum(counts)} T2/T3 curve records: "
              + " + ".join(str(n) for n in counts), size=5.5)

    # --- d: estimand crosswalk (also Extended Data Table 2 / ED Fig. 5a) ----
    def panel_d(ax) -> None:
        fc.panel_label(ax, "d", x=-0.150, y=1.015)
        ypos_d = np.arange(len(cross), dtype=float)[::-1]
        for y, row in zip(ypos_d, cross.itertuples()):
            ax.plot([row.retrospective_ridge_median_mV, row.canonical_ridge_mV],
                    [y, y], color=C["light_grey"], lw=0.75, ls=(0, (2, 2)),
                    solid_capstyle="round", zorder=1)
            ax.scatter(row.retrospective_ridge_median_mV, y, s=34, marker="D",
                       facecolor=C["white"], edgecolor=C["purple"],
                       linewidth=1.0, zorder=3)
            ax.scatter(row.canonical_ridge_mV, y, s=34, marker="o",
                       color=C["blue"], zorder=3)
            ax.text(max(row.retrospective_ridge_median_mV,
                        row.canonical_ridge_mV) + 1.4, y,
                    f"n = {int(row.n_groups)}", ha="left", va="center",
                    fontsize=5.5, color=C["grey"])
        ax.set_xlim(0.0, 43.0)
        ax.set_xticks(np.arange(0.0, 41.0, 5.0))
        ax.set_ylim(-0.5, len(cross) - 0.5)
        ax.set_yticks(ypos_d)
        ax.set_yticklabels([source_label(source) for source in cross["source"]],
                           fontsize=5.5)
        ax.tick_params(axis="y", length=0, pad=1.6)
        fc.clean_axis(ax)
        ax.set_xlabel("source-median ridge residual RMSE (mV)", fontsize=5.8)
        d_retro_label = "fixed OEDI-source fit, $K{=}3$ (retrospective)"
        d_connector_label = "paired specifications (not an interval)"
        framed_legend(ax, [
            mpl.lines.Line2D([], [], ls="none", marker="D", ms=3.1,
                             markerfacecolor=C["white"],
                             markeredgecolor=C["purple"], mew=1.0,
                             label=d_retro_label),
            mpl.lines.Line2D([], [], ls="none", marker="o", ms=3.1,
                             markerfacecolor=C["blue"], markeredgecolor=C["blue"],
                             label="T1 three-source fit, full-curve rule"),
            mpl.lines.Line2D([], [], ls=(0, (2, 2)), lw=0.75,
                             color=C["light_grey"],
                             label=d_connector_label),
        ], loc="lower right")
        # Bind both qualifiers so neither can be silently dropped again.
        if "not an interval" not in d_connector_label or \
                "retrospective" not in d_retro_label:
            raise AssertionError("panel d lost a registered status qualifier")

    panel_a(fig.add_subplot(gs[0, 0]))
    panel_b(fig.add_subplot(gs[0, 1]))
    panel_c(fig.add_subplot(gs[1, 0]))
    panel_d(fig.add_subplot(gs[1, 1]))

    src = SDIR / "Supplementary_Figure_S5_source_data.csv"
    fc.write_source_data(
        [("a,b: per-curve specifications", PERCURVE_PATH, percurve),
         ("c: metadata boundary", LEDGER_PATH, tier_rows),
         ("c: physical-unit identity", UNIT_PATH, unit_subset),
         ("d: estimand crosswalk", CROSS_PATH, cross)],
        src)
    observed_font = float(fc.observed_min_font(fig))
    if observed_font < 5.5 - 1e-9:
        raise AssertionError(
            f"S5 final-size text below 5.5 pt: {observed_font:.3f}")
    fc.save_bundle(
        fig, stem="Supplementary_Figure_S5", output_dir=FDIR,
        source_inputs=[PERCURVE_PATH, LEDGER_PATH, CROSS_PATH, UNIT_PATH,
                       WINDOW_MASTER_PATH, *TRANSFER_PATHS],
        source_data_path=src, script_path=Path(__file__),
        assertions={
            "minimum_font_pt_observed": round(observed_font, 3),
            "t3_curves": int(len(percurve)),
            "t2_t3_records": int(len(meta)),
            "curve_records_per_source": {source_label(source):
                                         int(meta["source"].eq(source).sum())
                                         for source in dict.fromkeys(meta["source"])},
            "prespecified_full_curve_source_medians_mV": source_medians,
            "source_medians_equal_frozen_crosswalk": True,
            "t1_three_source_fit_sources": t1_fit_sources,
            "external_t3_target_curves_entered_source_fit": 0,
            "three_source_fit_weighting":
                "equal total fit weight per (source, configuration group)",
            "window_threshold_A_cm2": window_threshold,
            "window_analysis_status": "post-hoc exploratory",
            "window_threshold_bracketed_by_stored_anchors": True,
            "low_anchors_displaced_by_window": len(displaced),
            "specification_encoding": ("colour and marker shape encode the "
                                       "evaluation specification (Extended Data "
                                       "Fig. 5 convention); source is never "
                                       "encoded by colour"),
            "physical_unit_identification": ("unresolved for all "
                                             f"{len(meta)} T2/T3 curve records"),
            "facility_evidence_status": facility_counts,
            "nrel_geometry_assumption": geometry_assumed[0],
            "pressure_value_and_basis": {key: f"{value[0]:g} bar(a) {value[1]}"
                                         for key, value in pressure_pairs.items()},
            "panel_titles": "removed; panel descriptions live in the caption",
            "in_axis_prose_removed": True,
            "panel_d_connector_encoding":
                "neutral dashed same-source specification link; not an interval",
            "canvas_height_mm": 158.0,
            "flag_encoding": "chip shape + colour + explicit text",
        })
    print("S5 done")


# =========================================================================== S6
def fig_s6() -> None:
    record_path = (ROOT / "data" / "external" / "aries_nrel_mc250" /
                   "characterization_200.csv")
    audit_path = ROOT / "results" / "characterization_burden_audit.json"
    fidelity_path = ROOT / "results" / "mc250_holdout_fidelity.json"
    raw = pd.read_csv(record_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    fid = json.loads(fidelity_path.read_text(encoding="utf-8"))
    mc = audit["mc250_timing_audit"]

    # --- record reconstruction, verified against the frozen masters ----------
    stamp = pd.to_datetime(raw.iloc[:, 0])
    step_s = stamp.diff().dt.total_seconds().to_numpy()[1:]
    if np.unique(step_s).size != 1 or float(step_s[0]) != 1.0:
        raise AssertionError("the stack record is not uniformly sampled at 1 Hz")
    sample_s = float(step_s[0])
    sample_hz = 1.0 / sample_s
    elapsed_s = (stamp - stamp.iloc[0]).dt.total_seconds().to_numpy()
    hours = elapsed_s / 3600.0
    cmd = raw["H2E_f_NLR_CurrentCmd (A)"].to_numpy()
    change_indices = np.flatnonzero(cmd[1:] != cmd[:-1]) + 1
    run_id = np.r_[0, np.cumsum(cmd[1:] != cmd[:-1])]
    holds = (pd.DataFrame({
        "run_id": run_id,
        "sample_index": np.arange(len(raw), dtype=int),
        "elapsed_s": elapsed_s,
        "current_A": cmd,
    }).groupby("run_id").agg(
        start_sample_index=("sample_index", "min"),
        end_sample_index=("sample_index", "max"),
        start_s=("elapsed_s", "min"),
        end_s=("elapsed_s", "max"),
        current_A=("current_A", "first"),
        n_samples=("sample_index", "size"),
    ).reset_index(drop=True))
    holds["timestamp_span_s"] = holds["end_s"] - holds["start_s"]
    holds["sample_support_s"] = holds["n_samples"] * sample_s
    holds["sample_count_equivalent_dwell_min"] = (
        holds["sample_support_s"] / 60.0)
    holds["start_h"] = holds["start_s"] / 3600.0
    holds["plot_end_h"] = holds["start_h"].shift(-1)
    n_holds = int(len(holds))
    if not (n_holds == int(mc["n_load_steps"])
            == int(fid["record"]["n_command_holds"]) == 10):
        raise AssertionError("command-hold counts disagree across frozen masters")
    if not (len(raw) == int(mc["n_rows"]) == int(fid["record"]["n_raw_rows"])):
        raise AssertionError("raw sample counts disagree across frozen masters")
    if (sorted(float(v) for v in holds["current_A"])
            != sorted(float(v) for v in fid["record"]["command_grid_A"])):
        raise AssertionError("the reconstructed command grid is not the frozen grid")

    # Anchor commands are read from the frozen fixed-command contract; the
    # figure never hard-codes them.
    anchors = [float(v) for v in fid["canonical_K3"]["anchor_commands_A"]]
    if [float(v) for v in fid["analysis_contract"]["anchor_commands_A"]] != anchors:
        raise AssertionError("anchor commands disagree between contract and result")
    if fid["canonical_K3"]["predictor_coordinate"] != "command_current_A":
        raise AssertionError("the frozen anchors are not command-current coordinates")
    sel = [i for i, value in enumerate(holds["current_A"].astype(float))
           if value in set(anchors)]
    if len(sel) != len(anchors) or len(sel) != 3:
        raise AssertionError("the frozen anchor commands do not select three holds")

    # --- exact dwell accounting from sample counts --------------------------
    n_samples_total = int(holds["n_samples"].sum())
    n_anchor_samples = int(holds["n_samples"].iloc[sel].sum())
    n_other_samples = n_samples_total - n_anchor_samples
    record_h = n_samples_total * sample_s / 3600.0
    anchor_h = n_anchor_samples * sample_s / 3600.0
    remainder_h = record_h - anchor_h
    timestamp_span_s = float(elapsed_s[-1] - elapsed_s[0])
    holds["ledger_start_h"] = (
        holds["sample_support_s"].cumsum().shift(fill_value=0.0) / 3600.0)
    holds["ledger_end_h"] = holds["sample_support_s"].cumsum() / 3600.0
    holds.loc[holds.index[-1], "plot_end_h"] = record_h
    dwell_min = float(mc["dwell_per_step_min"])
    timing = fid["timing_arithmetic"]
    for value, reference in ((record_h, mc["total_duration_h"]),
                             (record_h, timing["ten_30_min_holds_h"]),
                             (anchor_h, mc["k3_duration_h"]),
                             (anchor_h, timing["three_30_min_holds_h"])):
        if abs(value - float(reference)) > 1e-9:
            raise AssertionError("sample-count dwell disagrees with the frozen audit")
    if set(np.round(holds["sample_count_equivalent_dwell_min"].to_numpy(), 1)) != {dwell_min}:
        raise AssertionError("per-hold dwell is not 30.0 min at one decimal place")
    n_transitions = n_holds - 1
    if len(change_indices) != n_transitions:
        raise AssertionError("command-boundary count disagrees with hold census")
    cut = int(change_indices[0])
    if float(cmd[cut - 1]) == float(cmd[cut]):
        raise AssertionError("no command change at the first internal boundary")
    cmd_before, cmd_after = float(cmd[cut - 1]), float(cmd[cut])
    measured_current = raw["H2E_f_PSU_A_Current"].to_numpy(dtype=float)
    measured_voltage = raw["Power Supply Average Voltage (Vdc)"].to_numpy(dtype=float)
    response_rows = np.arange(cut - 1, cut + 2, dtype=int)
    if np.allclose(measured_current[response_rows], cmd[response_rows]):
        raise AssertionError("first-boundary telemetry unexpectedly equals command values")

    # --- reserved vocabulary (suite-wide) -----------------------------------
    NA_FACE, NA_EDGE = "#E4E7EA", "#737A82"
    HOLD_FACE, HOLD_EDGE = "#FFFFFF", C["ink"]
    ANCHOR = C["blue"]
    POSTHOC = "#684786"
    NOTE = "#7A3210"

    def fmt_a(value) -> str:
        return f"{float(value):,.0f}"

    with mpl.rc_context({"hatch.linewidth": 0.5}):
        from matplotlib.patches import ConnectionPatch, FancyBboxPatch

        # Full-width, caption-aware layout. All physical axes positions are
        # specified in millimetres so typography and panel spacing survive
        # changes in raster-review DPI.
        H = 120.0
        L, W = 0.0787, 0.8994
        fig = fc.make_figure(H)
        ax_a = fig.add_axes([L, 81.0 / H, W, 32.0 / H])
        ax_b = fig.add_axes([L, 47.0 / H, W, 24.0 / H])
        ax_c = fig.add_axes([L, 14.0 / H, W, 24.5 / H])
        ax_k = fig.add_axes([L, 2.0 / H, W, 9.2 / H])

        def outside_record_tab(ax, side, y0=0.0, y1=1.0):
            """Fixed-display tab: outside-record extent, never a data width."""
            width = 0.014
            x0 = -width if side == "left" else 1.0
            for face, edge, lw, hatch in (
                    (NA_FACE, "none", 0.0, None),
                    ("none", NA_EDGE, 0.0, "////"),
                    ("none", NA_EDGE, 0.5, None)):
                ax.add_patch(Rectangle(
                    (x0, y0), width, y1 - y0, transform=ax.transAxes,
                    clip_on=False, facecolor=face, edgecolor=edge,
                    linewidth=lw, hatch=hatch, zorder=1.1))

        # --- a: recorded command sequence -----------------------------------
        ax = ax_a
        fc.panel_label(ax, "a", x=-0.052, y=1.058)
        ax.text(0.0, 1.018, "logged current setpoint · 1-Hz timestamp record",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=5.7,
                color=C["grey"])
        y_lo, y_hi = 60.0, 3320.0
        ax.set_xlim(0.0, record_h)
        ax.set_ylim(y_lo, y_hi)
        outside_record_tab(ax, "left")
        outside_record_tab(ax, "right")
        ax.step(np.r_[hours, record_h], np.r_[cmd, cmd[-1]], where="post",
                color=C["grey"], lw=0.85, zorder=2)
        top_command = max(float(v) for v in holds["current_A"])
        for i in sel:
            r = holds.iloc[i]
            value = float(r["current_A"])
            x0, x1 = float(r["start_h"]), float(r["plot_end_h"])
            mid = (x0 + x1) / 2.0
            ax.plot([x0, x1], [value] * 2, color=ANCHOR, lw=2.3,
                    solid_capstyle="butt", zorder=3)
            ax.plot([mid], [value], marker="s", ms=3.0, color=ANCHOR,
                    ls="none", zorder=4)
            below = value == top_command
            ax.text(mid, value - 155.0 if below else value + 155.0,
                    f"{fmt_a(value)} A", ha="center",
                    va="top" if below else "bottom", fontsize=5.5,
                    fontweight="bold", color=ANCHOR, zorder=4)
        ticks = sorted(float(v) for v in holds["current_A"])
        ax.set_yticks(ticks)
        ax.set_yticklabels([fmt_a(v) for v in ticks], fontsize=5.8)
        for label, value in zip(ax.get_yticklabels(), ticks):
            label.set_color(ANCHOR if value in set(anchors) else C["grey"])
            label.set_fontweight("bold" if value in set(anchors) else "normal")
        hour_ticks = np.arange(0.0, record_h + 0.01, 1.0)
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f"{v:g}" for v in hour_ticks], fontsize=5.8)
        ax.set_xlabel("time from first timestamp (h)", fontsize=6.1,
                      labelpad=2.5)
        ax.set_ylabel("logged current command (A)", fontsize=6.1)
        fc.clean_axis(ax)
        ax.text(0.018, 0.045,
                f"{n_samples_total:,} × 1-s sample support · "
                f"{n_holds} command holds · {record_h:.1f} h arithmetic",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5,
                color=C["grey"], zorder=5)

        # The inset exposes the timestamp resolution at the first setpoint
        # boundary. It does not infer a physical transition duration.
        det = ax.inset_axes([0.315, 0.645, 0.365, 0.275])
        window = np.arange(cut - 3, cut + 4)
        relative_s = elapsed_s[window] - elapsed_s[cut]
        det.step(relative_s, cmd[window], where="post", color=C["grey"], lw=0.8)
        det.plot(relative_s, cmd[window], ls="none", marker="o", ms=2.1,
                 color=C["ink"])
        det.axvline(-0.5, color=NA_EDGE, lw=0.55, ls=(0, (2.2, 1.6)),
                    zorder=0.8)
        det.set_xlim(float(relative_s[0]) - 0.5,
                     float(relative_s[-1]) + 0.5)
        det.set_ylim(cmd_after - 150.0, cmd_before + 350.0)
        det.set_xticks([-2.0, 0.0, 2.0])
        det.set_xticklabels(["−2", "0", "2"], fontsize=5.5)
        det.set_yticks([cmd_after, cmd_before])
        det.set_yticklabels([fmt_a(cmd_after), fmt_a(cmd_before)], fontsize=5.5)
        det.tick_params(length=1.5, width=0.5, pad=1.0)
        det.grid(False)
        for side in ("top", "right", "bottom", "left"):
            det.spines[side].set_visible(True)
            det.spines[side].set_linewidth(0.55)
            det.spines[side].set_color("#AEB4B9")
        det.text(0.03, 0.92, "first setpoint boundary · relative time (s)",
                 transform=det.transAxes, ha="left", va="top", fontsize=5.5,
                 color=C["ink"], zorder=4,
                 bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35))
        bracket = mpl.transforms.blended_transform_factory(
            det.transData, det.transAxes)
        det.plot([-1.0, 0.0], [0.13, 0.13], transform=bracket,
                 color=NA_EDGE, lw=0.55, zorder=4)
        det.plot([-1.0, -1.0], [0.10, 0.16], transform=bracket,
                 color=NA_EDGE, lw=0.55, zorder=4)
        det.plot([0.0, 0.0], [0.10, 0.16], transform=bracket,
                 color=NA_EDGE, lw=0.55, zorder=4)
        det.text(-0.5, 0.18, "1 s", transform=bracket, ha="center",
                 va="bottom", fontsize=5.5, color=NA_EDGE, zorder=4,
                 bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.25))
        ax.text(0.695, 0.675,
                "Adjacent setpoint samples;\n"
                "no separate transition / stabilization duration defined.",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.5,
                color=C["grey"], linespacing=1.17, zorder=5)
        boundary_h = float(elapsed_s[cut] / 3600.0)
        boundary_y = (cmd_before + cmd_after) / 2.0
        ax.plot([boundary_h], [boundary_y], marker="o", ms=3.4,
                mfc="#FFFFFF", mec=NA_EDGE, mew=0.65, zorder=5)
        ax.annotate(
            "", xy=(boundary_h, boundary_y), xycoords="data",
            xytext=(0.315, 0.705), textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", lw=0.55, mutation_scale=4.0,
                            color=NA_EDGE, shrinkA=0, shrinkB=2),
            zorder=4)

        # --- b: recorded ledger plus a separate arithmetic equation ----------
        ax = ax_b
        fc.panel_label(ax, "b", x=-0.052, y=1.052)
        ax.set_xlim(0.0, record_h)
        ax.set_ylim(0.0, 1.0)
        bar_bot, bar_top = 0.69, 0.86
        for i, r in holds.iterrows():
            x0 = float(r["ledger_start_h"])
            x1 = float(r["ledger_end_h"])
            is_anchor = i in sel
            ax.add_patch(Rectangle(
                (x0, bar_bot), x1 - x0, bar_top - bar_bot,
                facecolor=ANCHOR if is_anchor else HOLD_FACE,
                edgecolor=ANCHOR if is_anchor else HOLD_EDGE,
                linewidth=0.55, zorder=2))
            ax.text((x0 + x1) / 2.0, (bar_bot + bar_top) / 2.0,
                    fmt_a(r["current_A"]), ha="center", va="center",
                    fontsize=5.5, color="#FFFFFF" if is_anchor else C["ink"],
                    zorder=3)
        for boundary in holds["ledger_end_h"].to_numpy()[:-1]:
            ax.plot([boundary, boundary], [bar_bot, bar_top], color=NA_EDGE,
                    lw=0.55, ls=(0, (2.0, 1.5)), zorder=3)
        outside_record_tab(ax, "left", bar_bot, bar_top)
        outside_record_tab(ax, "right", bar_bot, bar_top)
        ax.text(0.0, 0.925, "recorded command holds (labels: command, A)",
                ha="left", va="center", fontsize=6.2, fontweight="bold",
                color=C["ink"])
        ax.text(record_h, 0.925,
                f"{n_samples_total:,} × 1 s = {record_h:.1f} h",
                ha="right", va="center", fontsize=6.6, fontweight="bold",
                color=C["ink"])

        packed = []
        for i in sel:
            span_h = float(holds["sample_support_s"].iloc[i]) / 3600.0
            packed.append((i, float(holds["current_A"].iloc[i]), span_h))
        if abs(sum(item[2] for item in packed) - anchor_h) > 1e-9:
            raise AssertionError("the anchor sample supports do not sum to 1.5 h")

        calc = ax.inset_axes([0.035, 0.08, 0.48, 0.46])
        blank(calc)
        calc.add_patch(FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor="#F7F9FB", edgecolor=ANCHOR, linewidth=0.6,
            linestyle=(0, (2.2, 1.6)), zorder=1))
        calc.text(0.035, 0.82,
                  "post-hoc arithmetic · not a tested sequence",
                  ha="left", va="center", fontsize=5.6, fontweight="bold",
                  color=POSTHOC, zorder=3)
        term_centres = [0.145, 0.405, 0.665]
        for k, ((i, value, span_h), x) in enumerate(zip(packed, term_centres)):
            calc.add_patch(FancyBboxPatch(
                (x - 0.095, 0.16), 0.19, 0.44,
                boxstyle="round,pad=0.0,rounding_size=0.025",
                facecolor="#E7F0F7", edgecolor=ANCHOR, linewidth=0.55,
                zorder=2))
            calc.text(x, 0.38, f"{fmt_a(value)} A\n× {dwell_min:.1f} min",
                      ha="center", va="center", fontsize=5.5, color=ANCHOR,
                      fontweight="bold", linespacing=1.05, zorder=3)
            if k < 2:
                calc.text(x + 0.130, 0.38, "+", ha="center", va="center",
                          fontsize=7.0, color=C["grey"], zorder=3)
            source_mid = (
                float(holds["ledger_start_h"].iloc[i])
                + float(holds["ledger_end_h"].iloc[i])) / 2.0
            leader = ConnectionPatch(
                xyA=(source_mid, bar_bot), coordsA=ax.transData,
                xyB=(x, 0.62), coordsB=calc.transAxes,
                arrowstyle="-|>", mutation_scale=4.0, shrinkA=2.0, shrinkB=1.5,
                linewidth=0.5, linestyle=(0, (1.4, 1.5)), color=NA_EDGE,
                zorder=1.5)
            fig.add_artist(leader)
        calc.text(0.795, 0.38, "=", ha="center", va="center", fontsize=7.0,
                  color=C["grey"], zorder=3)
        calc.text(0.900, 0.38, f"{anchor_h:.1f} h", ha="center", va="center",
                  fontsize=7.2, fontweight="bold", color=ANCHOR, zorder=3)
        ax.text(0.69, 0.34, f"{record_h:.1f} − {anchor_h:.1f} = "
                f"{remainder_h:.1f} h", transform=ax.transAxes, ha="center",
                va="center", fontsize=6.5, fontweight="bold", color=C["ink"])
        ax.text(0.69, 0.20, "arithmetic remainder · not an elapsed-time saving",
                transform=ax.transAxes, ha="center", va="center", fontsize=5.5,
                color=NOTE)
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f"{v:g}" for v in hour_ticks], fontsize=5.8)
        ax.set_yticks([])
        ax.set_xlabel("position in the recorded sequence (h)", fontsize=6.1,
                      labelpad=2.5)
        ax.grid(False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", direction="out")

        # --- c: evidence boundary and ledger treatment -----------------------
        ax = ax_c
        blank(ax)
        fc.panel_label(ax, "c", x=-0.052, y=1.045)
        columns = [0.0, 0.315, 0.625, 1.0]
        header_y = 0.875
        headers = ("component", "evidence in this record",
                   "treatment in the dwell arithmetic")
        for j, text_value in enumerate(headers):
            ax.text(columns[j] + 0.012, header_y, text_value, ha="left",
                    va="center", fontsize=5.8, fontweight="bold",
                    color=C["ink"])
        rows = [
            ("logged 1-s rows assigned\nto command holds",
             f"{n_samples_total:,} samples present",
             f"all rows → {record_h:.1f} h; anchor rows → {anchor_h:.1f} h"),
            ("boundary-response telemetry",
             "present within logged holds",
             "remains in the assigned sample counts"),
            ("separate transition / stabilization\nallowance or criterion",
             "not defined by this record",
             "not quantified; no allowance added"),
            ("setup outside record /\nfailed-run overhead",
             "not captured",
             "not quantified; no allowance added"),
        ]
        top, row_h = 0.80, 0.175
        for i, row in enumerate(rows):
            y1 = top - i * row_h
            y0 = y1 - row_h + 0.008
            ax.add_patch(Rectangle(
                (0.0, y0), 1.0, row_h - 0.008,
                facecolor="#F6F8FA" if i % 2 == 0 else "#FFFFFF",
                edgecolor=C["light_grey"], linewidth=0.45, zorder=1))
            for xline in columns[1:-1]:
                ax.plot([xline, xline], [y0, y1], color=C["light_grey"],
                        lw=0.45, zorder=2)
            for j, text_value in enumerate(row):
                colour = C["ink"] if j == 0 else C["grey"]
                ax.text(columns[j] + 0.012, (y0 + y1) / 2.0, text_value,
                        ha="left", va="center", fontsize=5.5, color=colour,
                        linespacing=1.07, zorder=3)
        ax.text(
            0.0, 0.035,
            f"Timing basis: N/fs sample support = {n_samples_total * sample_s:,.0f} s; "
            f"first-to-last timestamp span = {timestamp_span_s:,.0f} s.",
            ha="left", va="bottom", fontsize=5.5, color=C["grey"], zorder=3)

        # --- shared decode key and one claim-ceiling line --------------------
        ax = ax_k
        blank(ax)
        renderer = fig.canvas.get_renderer()

        def text_width(text_value, fs=5.5):
            probe = ax.text(0.0, 0.0, text_value, fontsize=fs)
            width = probe.get_window_extent(renderer).width
            probe.remove()
            return width / ax.get_window_extent(renderer).width

        def swatch(x, label, *, face, edge, hatch=None, boundary=False):
            y = 0.72
            if boundary:
                ax.plot([x + 0.008, x + 0.008], [y - 0.13, y + 0.13],
                        color=edge, lw=0.6, ls=(0, (2.0, 1.5)), zorder=2)
                mark_w = 0.016
            else:
                layers = (
                    ((face, "none", 0.0, None),
                     ("none", edge, 0.0, hatch),
                     ("none", edge, 0.5, None))
                    if hatch else ((face, edge, 0.5, None),))
                for fill, line, lw, pattern in layers:
                    ax.add_patch(Rectangle(
                        (x, y - 0.13), 0.016, 0.26, facecolor=fill,
                        edgecolor=line, linewidth=lw, hatch=pattern, zorder=2))
                mark_w = 0.016
            label_x = x + mark_w + 0.007
            ax.text(label_x, y, label, ha="left", va="center", fontsize=5.5,
                    color=C["ink"], zorder=3)
            return label_x + text_width(label) + 0.027

        cursor = swatch(0.0, "anchor hold in the 1.5-h sum",
                        face=ANCHOR, edge=ANCHOR)
        cursor = swatch(cursor, "other recorded hold",
                        face=HOLD_FACE, edge=HOLD_EDGE)
        cursor = swatch(cursor, "command boundary; no extra allowance defined",
                        face="none", edge=NA_EDGE, boundary=True)
        cursor = swatch(cursor, "outside-record extent unavailable",
                        face=NA_FACE, edge=NA_EDGE, hatch="////")
        if cursor > 1.0:
            raise AssertionError("the S6 shared key overruns the canvas")
        ax.add_patch(FancyBboxPatch(
            (0.0, 0.04), 1.0, 0.35,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor="#FAF7F5", edgecolor="#B78C78", linewidth=0.55, zorder=1))
        ax.text(
            0.012, 0.215,
            "Post-hoc same-record dwell arithmetic only · not a tested "
            "three-hold schedule or a validated elapsed-time saving.",
            ha="left", va="center", fontsize=5.7, color=NOTE, zorder=3)

        term_order = {
            i: str(k + 1) for k, (i, _value, _span_h) in enumerate(packed)}
        hold_rows = holds.assign(
            hold_index=[i + 1 for i in range(n_holds)],
            timestamp_span_min=holds["timestamp_span_s"] / 60.0,
            dwell_role=["recorded_dwell_and_three_anchor_arithmetic" if i in sel
                        else "recorded_dwell_only" for i in range(n_holds)],
            three_anchor_arithmetic_term=[
                term_order.get(i, "not_in_three_anchor_arithmetic")
                for i in range(n_holds)],
            timing_basis=(
                "1-Hz sample-count support; not first-to-last timestamp span"))
        hold_rows = hold_rows[[
            "hold_index", "start_sample_index", "end_sample_index",
            "start_s", "end_s", "current_A", "n_samples",
            "timestamp_span_s", "timestamp_span_min", "sample_support_s",
            "sample_count_equivalent_dwell_min", "dwell_role",
            "three_anchor_arithmetic_term", "timing_basis",
        ]]
        quantity_rows = pd.DataFrame([
            {"quantity": "recorded_dwell", "value_h": record_h,
             "n_command_holds": n_holds, "n_samples": n_samples_total,
             "sample_support_s": n_samples_total * sample_s,
             "timestamp_span_s": timestamp_span_s,
             "basis": ("N/fs over all command-assigned rows; nominal "
                       f"{n_holds} × {dwell_min:.1f}-min hold arithmetic"),
             "status": "sample_count_supported_same_record_dwell_arithmetic"},
            {"quantity": "three_anchor_dwell", "value_h": anchor_h,
             "n_command_holds": len(sel), "n_samples": n_anchor_samples,
             "sample_support_s": n_anchor_samples * sample_s,
             "timestamp_span_s": np.nan,
             "basis": (f"arithmetic sum of {len(sel)} of the same recorded "
                       "command-assigned sample sets at the frozen anchors"),
             "status": "calculated_post_hoc_same_record_arithmetic"},
            {"quantity": "recorded_dwell_not_in_three_anchor_dwell",
             "value_h": remainder_h, "n_command_holds": n_holds - len(sel),
             "n_samples": n_other_samples,
             "sample_support_s": n_other_samples * sample_s,
             "timestamp_span_s": np.nan,
             "basis": "sample-count arithmetic difference within the same record",
             "status": "not_a_validated_elapsed_time_saving"}])
        scope_rows = pd.DataFrame([
            {
                "component": "logged_command_assigned_rows",
                "record_evidence": f"{n_samples_total} rows present",
                "arithmetic_treatment":
                    "all rows in 5.0-h sum; anchor-hold rows in 1.5-h sum",
                "telemetry_scope": "in-hold telemetry retained",
            },
            {
                "component": "boundary_response_within_holds",
                "record_evidence":
                    f"telemetry present at {n_transitions} command boundaries",
                "arithmetic_treatment":
                    "retained in the assigned command-hold sample counts",
                "telemetry_scope": "not excluded",
            },
            {
                "component":
                    "separate_transition_or_stabilization_allowance_or_criterion",
                "record_evidence": "not defined by this record",
                "arithmetic_treatment": "not quantified; no allowance added",
                "telemetry_scope":
                    "does not imply zero physical transition or stabilization",
            },
            {
                "component": "setup_outside_record",
                "record_evidence": "not captured",
                "arithmetic_treatment": "not quantified; no allowance added",
                "telemetry_scope": "outside this record",
            },
            {
                "component": "failed_run_overhead",
                "record_evidence": "not captured",
                "arithmetic_treatment": "not quantified; no allowance added",
                "telemetry_scope": "outside this record",
            },
        ])
        sampling_rows = pd.DataFrame([
            {"metric": "sampling_interval", "value": f"{sample_s:g}",
             "unit": "s", "interpretation": "adjacent timestamp spacing"},
            {"metric": "sampling_rate", "value": f"{sample_hz:g}",
             "unit": "Hz", "interpretation": "reciprocal timestamp spacing"},
            {"metric": "raw_samples", "value": str(n_samples_total),
             "unit": "count", "interpretation": "command-assigned rows"},
            {"metric": "sample_count_equivalent_duration",
             "value": f"{n_samples_total * sample_s:g}", "unit": "s",
             "interpretation": "N/fs timing arithmetic"},
            {"metric": "first_to_last_timestamp_span",
             "value": f"{timestamp_span_s:g}", "unit": "s",
             "interpretation": "t_last minus t_first; not N/fs"},
            {"metric": "command_holds", "value": str(n_holds),
             "unit": "count", "interpretation": "contiguous command runs"},
            {"metric": "command_hold_sample_counts",
             "value": ",".join(str(int(v)) for v in holds["n_samples"]),
             "unit": "count_per_hold",
             "interpretation": "ordered as recorded"},
            {"metric": "internal_command_boundaries",
             "value": str(n_transitions), "unit": "count",
             "interpretation": "adjacent command values differ"},
            {"metric": "first_boundary_post_change_sample_index",
             "value": str(cut), "unit": "zero_based_index",
             "interpretation": "first row carrying the new setpoint"},
            {"metric": "command_before_first_boundary",
             "value": f"{cmd_before:g}", "unit": "A",
             "interpretation": "logged setpoint"},
            {"metric": "command_after_first_boundary",
             "value": f"{cmd_after:g}", "unit": "A",
             "interpretation": "logged setpoint"},
            {"metric": "adjacent_command_sample_interval",
             "value": f"{sample_s:g}", "unit": "s",
             "interpretation":
                 "does not measure transition or stabilization duration"},
            {"metric": "measured_current_around_first_boundary",
             "value": ",".join(f"{measured_current[i]:g}" for i in response_rows),
             "unit": "A",
             "interpretation": "rows immediately before, at and after boundary"},
            {"metric": "stack_voltage_around_first_boundary",
             "value": ",".join(f"{measured_voltage[i]:g}" for i in response_rows),
             "unit": "Vdc",
             "interpretation": "rows immediately before, at and after boundary"},
        ])

        src = SDIR / "Supplementary_Figure_S6_source_data.csv"
        fc.write_source_data(
            [("a,b: recorded command holds", record_path, hold_rows),
             ("a: sampling and first command boundary", record_path,
              sampling_rows),
             ("b,c: dwell-time quantities", fidelity_path, quantity_rows),
             ("c: timing evidence and arithmetic boundary", audit_path,
              scope_rows)],
            src)
        fc.save_bundle(
            fig, stem="Supplementary_Figure_S6", output_dir=FDIR,
            source_inputs=[record_path, audit_path, fidelity_path],
            source_data_path=src, script_path=Path(__file__),
            assertions={
                "minimum_font_pt_observed": round(fc.observed_min_font(fig), 3),
                "sampling_interval_s": sample_s,
                "raw_samples": n_samples_total,
                "sample_count_equivalent_duration_s":
                    n_samples_total * sample_s,
                "first_to_last_timestamp_span_s": timestamp_span_s,
                "command_holds": n_holds,
                "hold_sample_counts": [
                    int(v) for v in holds["n_samples"].to_numpy()],
                "internal_command_boundaries": n_transitions,
                "nominal_dwell_per_hold_min": dwell_min,
                "hold_sample_count_range": [
                    int(holds["n_samples"].min()),
                    int(holds["n_samples"].max())],
                "recorded_dwell_h": record_h,
                "three_anchor_dwell_h": anchor_h,
                "recorded_dwell_not_in_three_anchor_dwell_h": remainder_h,
                "timing_basis":
                    "N/fs sample support and scheduled-hold arithmetic",
                "display_precision_h": 0.1,
                "three_anchor_samples_of_total":
                    f"{n_anchor_samples:,} of {n_samples_total:,}",
                "anchor_sample_counts_by_command_A": {
                    fmt_a(holds["current_A"].iloc[i]):
                        int(holds["n_samples"].iloc[i]) for i in sel},
                "anchor_commands_A": anchors,
                "anchor_commands_read_from":
                    "canonical_K3.anchor_commands_A (frozen fixed-command contract)",
                "anchor_selection_status": "post-hoc",
                "panel_titles": "removed; panel descriptions live in the caption",
                "panel_b_arithmetic_layout":
                    "separate inset equation; not positioned on the duration axis",
                "unrecorded_component_encoding":
                    "fixed-display outside-record tabs; no data-width implied",
                "command_boundary_encoding":
                    "zero-width dashed line; no transition duration implied",
                "transition_stabilization_scope":
                    "boundary telemetry retained; no separate allowance or criterion defined",
                "flag_encoding":
                    "fill/outline/dash/hatch shape plus explicit text",
                "claim_ceiling": ("same-record dwell arithmetic; not a validated "
                                  "elapsed-time saving and not multiplied across "
                                  "cells, stacks or fleets"),
            })
    print("S6 done")


def _build_shared_figures() -> int:
    FDIR.mkdir(parents=True, exist_ok=True)
    fig_s1()
    fig_s2()
    fig_s5()
    print("Canonical shared SI figures done: S1, S2 and S5")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args == ["--shared-only"]:
        return _build_shared_figures()
    if args:
        raise SystemExit(
            "usage: make_si_figures.py [--shared-only]"
        )
    from build_si_figures import main as build_all_figures
    return build_all_figures()


if __name__ == "__main__":
    raise SystemExit(main())
