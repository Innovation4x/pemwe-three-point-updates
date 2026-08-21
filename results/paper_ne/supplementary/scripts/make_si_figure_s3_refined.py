"""Generate the canonical Supplementary Figure S3 only.

The shared SI module supplies the base ``fig_s3`` definition, whereas its
command-line entry point owns S1, S2 and S5.  This isolated entry point derives
only S3 and records the shared module as a manifest input, so regenerating S3
cannot overwrite another figure and upstream generator changes remain
detectable.
"""

from __future__ import annotations

import inspect
import re
import textwrap
from pathlib import Path

import make_si_figures as _base


BASE_SCRIPT = Path(_base.__file__).resolve()

# Supply the extracted function with the same scientific and drawing globals as
# the shared generator. ``__file__`` intentionally remains this dedicated
# entry point, so the output manifest binds to this isolated generator.
for _name, _value in vars(_base).items():
    if not _name.startswith("__"):
        globals()[_name] = _value


def _replace_once(source: str, pattern: str, replacement: str,
                  label: str) -> str:
    """Apply one guarded regex refinement and fail on upstream drift."""
    revised, count = re.subn(pattern, replacement, source, count=1,
                             flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"S3 refinement target changed: {label}")
    return revised


def _literal_once(source: str, old: str, new: str, label: str) -> str:
    """Apply one guarded literal refinement and fail on upstream drift."""
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"S3 refinement target changed: {label} (found {count})")
    return source.replace(old, new, 1)


_source = textwrap.dedent(inspect.getsource(_base.fig_s3))

# Panel a: concise visual states only. Full definitions move to the caption.
_source = _literal_once(
    _source,
    '"structurally\\ninadmissible",',
    '"free fit\\nN/A",',
    "panel-a structural state")
_source = _literal_once(
    _source,
    'ax.text(iso_lo + 0.05, y_mid, f"isolated $K$ = {iso_K}\\n"\n'
    '                    "diagnostic", rotation=90, ha="left",',
    'ax.text(iso_lo + 0.05, y_mid, f"$K$ = {iso_K} only",\n'
    '                    rotation=90, ha="left",',
    "K-isolated band")
_source = _replace_once(
    _source,
    r'''kax\.text\(0\.0, 0\.08, "Independent \$K\$ summaries \(no connecting "
                 "trajectory\); whiskers: descriptive 2\.5[^"]+ ranges\.",
                 ha="left", va="center", fontsize=MIN_S3_FONT_PT,
                 color=C\["ink"\]\)''',
    "",
    "remove summary decoder from artwork")
_source = _literal_once(
    _source,
    "bbox_to_anchor=(0.5, 0.5325),",
    "bbox_to_anchor=(0.5, 0.160),",
    "shared method key placement")
_source = _literal_once(
    _source,
    "kax = fig.add_axes([0.070, 0.434, 0.915, 0.066])",
    "kax = fig.add_axes([0.070, 0.065, 0.915, 0.055])",
    "shared state key placement")
_source = _literal_once(
    _source,
    '''_swatch(0.00, 0.78, "structural N/A: free fit undefined at $K$ = 2",
                face=INADM_FACE, edge=C["vermillion"])''',
    '''_swatch(0.00, 0.50,
                "a–e · structural N/A: free fit undefined at $K$ = 2",
                face=INADM_FACE, edge=C["vermillion"])''',
    "structural state scope")
_source = _literal_once(
    _source,
    '''_swatch(0.00, 0.43, f"isolated minimum-norm diagnostic ($K$ = {iso_K})",
                face=ISO_FACE, edge=C["purple"])''',
    '''_swatch(0.40, 0.50,
                f"a–d, f · minimum-norm diagnostic · $K$ = {iso_K} only",
                face=ISO_FACE, edge=C["purple"])''',
    "minimum-norm state scope")
_source = _replace_once(
    _source,
    r'''        _swatch\(0\.57, 0\.78, "hatched: onset not assessable by \$K\\\\leq8\$",
                face=NA_FACE, edge=NA_EDGE, hatch="////"\)
''',
    "",
    "remove panel-f hatch state from a-d key")
_source = _literal_once(
    _source,
    'kax.plot([0.574], [0.48], marker="o", ms=3.4,',
    'kax.plot([0.780], [0.50], marker="o", ms=3.4,',
    "open-marker key alignment")
_source = _literal_once(
    _source,
    'kax.text(0.584, 0.48,',
    'kax.text(0.790, 0.50,',
    "open-marker key text alignment")
_source = _literal_once(
    _source,
    'f"open marker: $n$ = {n_full - 1}/{n_full} finite groups",',
    'f"a–e · open marker: $n$ = {n_full - 1}/{n_full} finite groups",',
    "open-marker state scope")
_source = _replace_once(
    _source,
    r'''        kax = fig\.add_axes\(\[0\.070, 0\.065, 0\.915, 0\.055\]\)
.*?(?=\n        # =============================================== e per-step change)''',
    '''        state_handles = [
            mpl.patches.Patch(
                facecolor=INADM_FACE, edgecolor=C["vermillion"],
                linewidth=0.5,
                label="a–e · structural N/A: free fit undefined at $K$ = 2"),
            mpl.patches.Patch(
                facecolor=ISO_FACE, edgecolor=C["purple"],
                linewidth=0.5,
                label=f"a–d, f · minimum-norm diagnostic · $K$ = {iso_K} only"),
            mpl.lines.Line2D(
                [], [], marker="o", ms=3.4, mfc=C["white"], mec=C["ink"],
                mew=0.7, ls="none",
                label=f"a–e · open marker: $n$ = {n_full - 1}/{n_full} finite groups"),
        ]
        fig.legend(
            handles=state_handles, loc="center",
            bbox_to_anchor=(0.5, 0.092), ncol=3,
            fontsize=MIN_S3_FONT_PT, frameon=False,
            handlelength=0.90, handleheight=0.90,
            handletextpad=0.35, columnspacing=2.16,
            borderpad=0.0, borderaxespad=0.0)
''',
    "compact centred state key")

# Panel e repeats a state already encoded by the warm outlined slot and shared
# key. Removing its long leader avoids a second explanatory paragraph.
_source = _replace_once(
    _source,
    r'''                ax\.annotate\(
                    "structurally inadmissible",
                    xy=\(xi \+ xoff, e_hi \+ 0\.06 \* e_span\),
                    xytext=\(xi \+ xoff \+ 0\.55, e_hi \+ 0\.175 \* e_span\),
                    fontsize=MIN_S3_FONT_PT, color=C\["ink"\], ha="left",
                    va="center", zorder=4,
                    arrowprops=dict\(arrowstyle="-", lw=0\.5,
                                    color=C\["vermillion"\], shrinkA=1\.5,
                                    shrinkB=0\.5\)\)
''',
    "",
    "panel-e repeated structural leader")

# Panel f: enlarge the matrix to roughly square cells and wrap all six arm
# labels onto two semantic lines. Values, order and encodings are untouched.
_source = _literal_once(
    _source,
    "ax = fig.add_axes([0.503, 0.196, 0.212, 0.150])",
    "ax = fig.add_axes([0.475, 0.248, 0.255, 0.186])",
    "panel-f axes")
_source = _literal_once(
    _source,
    'f_arms = [a for a in arm_order if a in set(onsets_sp["arm"])]',
    '''f_arms = [a for a in arm_order if a in set(onsets_sp["arm"])]
        f_label = {
            "frozen_epb": "unadapted source\\nmodel",
            "ridge_residual": "ridge\\nresidual",
            "tofit_free": "free target-only\\nfit",
            "tafel_fixedb_alpha05": "fixed-slope\\nfit",
            "intercept_only_residual": "intercept-only\\nresidual",
            "tafel_minnorm": "minimum-norm\\ndiagnostic",
        }
        if set(f_arms) != set(f_label):
            raise AssertionError("panel f arm-label contract changed")''',
    "panel-f wrapped label map")
_source = _literal_once(
    _source,
    '''ax.text(-1.15, r_i, ARM_LABEL[arm], ha="right", va="center",
                        fontsize=MIN_S3_FONT_PT, clip_on=False)''',
    '''ax.text(-1.15, r_i, f_label[arm], ha="right", va="center",
                        fontsize=MIN_S3_FONT_PT, linespacing=1.05,
                        clip_on=False)''',
    "panel-f isolated arm label")
_source = _literal_once(
    _source,
    '''ax.text(-1.15, r_i, ARM_LABEL[arm], ha="right", va="center",
                    fontsize=MIN_S3_FONT_PT, clip_on=False)''',
    '''ax.text(-1.15, r_i, f_label[arm], ha="right", va="center",
                    fontsize=MIN_S3_FONT_PT, linespacing=1.05,
                    clip_on=False)''',
    "panel-f sweep arm labels")
_source = _replace_once(
    _source,
    r'''        ax\.text\(4\.2, -2\.05, "fill darkens with a later onset \$K\$", ha="center",
                va="center", fontsize=MIN_S3_FONT_PT, color=C\["ink"\],
                clip_on=False\)
''',
    "",
    "panel-f redundant fill sentence")

# Panel g: inset every full-width primitive into a common safe area. This
# restores complete rounded contours without hiding overflow with a white patch
# or disabling clipping.
_source = _literal_once(
    _source, "_card(0.06, 0.880, 0.94, 0.120,",
    "_card(0.05, 0.870, 0.90, 0.110,", "panel-g candidate card")
_source = _literal_once(
    _source,
    "_spine_elbow(0.16, 0.874, 0.734, branches=((0.796, 0.44),))",
    "_spine_elbow(0.16, 0.864, 0.734, branches=((0.796, 0.53),))",
    "panel-g branch")
_source = _literal_once(
    _source, "_card(0.44, 0.736, 0.56, 0.120,",
    "_card(0.53, 0.736, 0.42, 0.120,", "panel-g excluded card")
_source = _literal_once(
    _source, "_card(0.06, 0.584, 0.94, 0.120,",
    "_card(0.05, 0.584, 0.90, 0.120,", "panel-g eligible card")
_source = _literal_once(
    _source, "_chips(0.06, 0.560, 0.94,",
    "_chips(0.05, 0.560, 0.90,", "panel-g cohort chips")
_source = _literal_once(
    _source, "gax.plot([0.06, 1.00], [y, y]",
    "gax.plot([0.05, 0.95], [y, y]", "panel-g divider")
_source = _literal_once(
    _source, 'gax.text(0.53, y - 0.024, "aggregate-cell layer"',
    'gax.text(0.50, y - 0.024, "aggregate-cell layer"',
    "panel-g layer label")
_source = _literal_once(
    _source, "_chips(0.06, y - 0.072, 0.94,",
    "_chips(0.05, y - 0.072, 0.90,", "panel-g cell chips")
_source = _literal_once(
    _source, "(0.06, 0.010), 0.94, card_top - 0.010,",
    "(0.05, 0.015), 0.90, card_top - 0.015,",
    "panel-g non-finite card")
_source = _literal_once(
    _source, "gax.text(0.53, (0.010 + card_top) / 2,",
    "gax.text(0.50, (0.015 + card_top) / 2,",
    "panel-g non-finite text")

# Reclaim the former middle-legend band for the lower panel row while reserving
# a distinct bottom band for the shared method and state keys.
_source = _literal_once(
    _source,
    "ax = fig.add_axes([0.070, 0.150, 0.272, 0.258])",
    "ax = fig.add_axes([0.070, 0.230, 0.272, 0.258])",
    "panel-e placement")
_source = _literal_once(
    _source,
    'fig.text(0.036, 0.414, "e",',
    'fig.text(0.036, 0.494, "e",',
    "panel-e index")
_source = _literal_once(
    _source,
    'fig.text(0.360, 0.414, "f",',
    'fig.text(0.360, 0.494, "f",',
    "panel-f index")
_source = _literal_once(
    _source,
    "gax = fig.add_axes([0.755, 0.150, 0.230, 0.258])",
    "gax = fig.add_axes([0.755, 0.230, 0.230, 0.258])",
    "panel-g placement")
_source = _literal_once(
    _source,
    'fig.text(0.740, 0.414, "g",',
    'fig.text(0.740, 0.494, "g",',
    "panel-g index")

# Sentence-length lower notes become single-line decoders. The full methods,
# counts and interpretation live in the expanded caption.
_source = _replace_once(
    _source,
    r'''        fig\.text\(0\.070, 0\.112, _tw\.fill\(
            f"F3:.*?
            linespacing=1\.18\)
''',
    '''        fig.text(0.070, 0.190,
            "$\\\\Delta$ = RMSE($K$+1) - RMSE($K$); negative = improvement",
            ha="left", va="top", fontsize=MIN_S3_FONT_PT, color=C["ink"])
''',
    "panel-e lower note")
_source = _replace_once(
    _source,
    r'''        fig\.text\(0\.360, 0\.112, _tw\.fill\(
            f"Post-hoc onset.*?
            linespacing=1\.18\)
''',
    '''        hatch_handle = mpl.patches.Patch(
            facecolor=NA_FACE, edgecolor=NA_EDGE, linewidth=0.45,
            hatch="////", label="hatched n.a. = not assessable")
        fig.legend(
            handles=[hatch_handle], loc="center",
            bbox_to_anchor=(0.6025, 0.190), ncol=1,
            fontsize=MIN_S3_FONT_PT, frameon=False,
            handlelength=0.90, handleheight=0.90,
            handletextpad=0.35, borderpad=0.0, borderaxespad=0.0)
''',
    "panel-f lower note")
_source = _replace_once(
    _source,
    r'''        fig\.text\(0\.755, 0\.112, _tw\.fill\(
            "Counts are hierarchy levels.*?
            linespacing=1\.18\)
''',
    '''        fig.text(0.755, 0.190,
            "Hierarchy counts · not independent replications",
            ha="left", va="top", fontsize=MIN_S3_FONT_PT, color=C["ink"])
''',
    "panel-g lower note")

# Record the shared generator as an explicit manifest input.
_source = _replace_once(
    _source,
    r'''source_inputs=\[GATE / "gate1" / "gate14_cell_summaries\.csv",''',
    '''source_inputs=[BASE_SCRIPT,
                           GATE / "gate1" / "gate14_cell_summaries.csv",''',
    "base-generator manifest input")

exec(compile(_source, str(Path(__file__).resolve()), "exec"), globals())


if __name__ == "__main__":
    FDIR.mkdir(parents=True, exist_ok=True)
    SDIR.mkdir(parents=True, exist_ok=True)
    fig_s3()
