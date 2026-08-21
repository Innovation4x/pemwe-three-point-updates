"""Deterministic Supplementary-table builder.

Reads the numerical masters read-only and emits:
  * supplementary/tables/Supplementary_Table_S1A.tex ... S15.tex
  * validates the authored literature-review fragments for Tables S16--S17
  * supplementary/tables/SI_contents.tex   (generated from the inclusion registry)
  * supplementary/si_inclusion_registry.csv
  * supplementary/display_item_crosswalk.csv
  * compact display CSVs under supplementary/source_data/ (reader-facing rounding
    kept separate from the untouched full-precision masters)

No master value is recomputed; every cell is copied (and only rounded) from the
named canonical file.  Banned readings (population CI, threshold, sufficiency,
equivalence, validated selector, realized saving/ROI) are excluded from captions
by construction.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SUPP = HERE.parent
NE = SUPP.parent
ROOT = SUPP.parents[2]
GATE = ROOT / "analysis"
TAB2 = ROOT / "results" / "paper_ne" / "tables"
TDIR = SUPP / "tables"
SDIR = SUPP / "source_data"
FIGURE_SCRIPTS = ROOT / "results" / "paper_ne" / "figures" / "scripts"
sys.path.insert(0, str(FIGURE_SCRIPTS))
from public_provenance import (  # noqa: E402
    assert_public_provenance,
    neutralize_public_provenance,
)


def esc(text: object) -> str:
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                    ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(ch, rep)
    s = s.replace(">=", r"$\geq$").replace("<=", r"$\leq$")
    s = s.replace("->", r"$\rightarrow$")
    # breakpoints after escaped underscores and slashes so long identifiers
    # and paths wrap inside narrow cells (inserted last: braces stay intact)
    s = s.replace(r"\_", r"\_\hspace{0pt}")
    s = s.replace("/", r"/\hspace{0pt}")
    return s


def esc_registry(text: object) -> str:
    """Escape registry prose while retaining the conventional current unit."""
    token = "CurrentDensityUnitPlaceholder"
    return esc(str(text).replace("cm^-2", token)).replace(
        token, r"cm$^{-2}$"
    )


def redact_excluded_results(text: object) -> str:
    """Remove performance values from reader-facing excluded-candidate text."""
    out = re.sub(r";?\s*~?\d+(?:\.\d+)?\s*mV[^;|]*",
                 "; performance values omitted because the dataset is excluded",
                 str(text))
    out = re.sub(r"\(?supports\s+SN\d+;?\s*", "(", out, flags=re.I)
    out = re.sub(
        r"to audit before SN\d+ inclusion",
        "analysis-required metadata unresolved in archived records",
        out,
        flags=re.I,
    )
    return out.replace(
        "(no main-text dependence)",
        "(excluded from all analysed populations)",
    )


def digest_2line(sha: str) -> str:
    return (r"{\fontsize{5.2}{6.0}\selectfont\ttfamily "
            + sha[:32] + r"\newline " + sha[32:] + "}")


def digest_4line(sha: str) -> str:
    """Render a full SHA-256 inside the narrow S1B scope column."""
    chunks = [sha[index:index + 16] for index in range(0, len(sha), 16)]
    return (
        r"{\fontsize{5.2}{6.0}\selectfont\ttfamily "
        + r"\newline ".join(chunks)
        + "}"
    )


def write_tex(name: str, body: str) -> None:
    TDIR.mkdir(parents=True, exist_ok=True)
    (TDIR / name).write_text(body, encoding="utf-8", newline="\n")


def si_table_env(spec: str, caption: str, label: str, rows: str,
                 header: str, font: str = r"\scriptsize",
                 stretch: str = "1.15", colsep: str = "2.5pt",
                 short_caption: str | None = None) -> str:
    if short_caption is None:
        short_caption = caption.partition(". ")[0].rstrip(".")
    caption_command = f"\\caption[{short_caption}]{{{caption}}}"
    return (
        "\\begin{table}[!p]\n\\centering\n" + font + "\n"
        f"\\setlength{{\\tabcolsep}}{{{colsep}}}\n"
        f"\\renewcommand{{\\arraystretch}}{{{stretch}}}\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
        + header + " \\\\\n\\midrule\n" + rows +
        "\\bottomrule\n\\end{tabular}\n"
        f"{caption_command}\n\\label{{{label}}}\n\\end{{table}}\n"
    )


# ------------------------------------------------------------------ S1A / S1B
def build_s1a_tex() -> None:
    d = pd.read_csv(SDIR / "SI_Table_S1A_provenance_master.csv")
    lines = []
    for sid, g in d.groupby("source_id", sort=False):
        first = g.iloc[0]
        head = (rf"\textbf{{{esc(sid)}}} \; tier {esc(first['evidence_tier'])} "
                rf"({int(first['n_curves'])} curves / {int(first['n_groups'])} groups) "
                rf"--- {esc(first['dataset_title'])}\newline "
                rf"{esc(first['doi_or_url'])}; licence: {esc(first['licence'])}; "
                rf"{esc(first['provenance_class'])}; use: {esc(first['use_status'])}"
                rf"\newline\emph{{Lineage:}} {esc(first['lineage'])}")
        lines.append(rf"\multicolumn{{3}}{{p{{178mm}}}}{{{head}}} \\*")
        for _, r in g.iterrows():
            note = f" [{esc(r['note'])}]" if str(r.get("note", "")).strip() not in ("", "nan") else ""
            lines.append(
                rf"\quad {esc(r['file_role'])} & "
                rf"{{\fontsize{{5.6}}{{6.6}}\selectfont\ttfamily {esc(r['file_path'])}}}"
                rf"{note} ({int(r['bytes']):,}\,B) & {digest_2line(r['sha256'])} \\"
            )
        lines.append(r"\addlinespace[3pt]\midrule")
    if lines and lines[-1].endswith(r"\midrule"):
        lines[-1] = r"\addlinespace[2pt]"
    body = (
        "% Auto-generated by build_si_tables.py from "
        "SI_Table_S1A_provenance_master.csv -- do not edit by hand.\n"
        "{\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.12}\n"
        "\\begin{longtable}{p{22mm}p{96mm}p{56mm}}\n"
        "\\caption[Analysed-source provenance and checksum ledger]"
        "{Analysed-source provenance, licence and checksum ledger. "
        "Complete file-level ledger for all 23 analysed sources in the "
        "analysis-unit hierarchy (Supplementary Data 1). Every digest is a "
        "full SHA-256 of the archived file computed at build time; aggregate "
        "rows hash the sorted \\texttt{name:sha256} listing of the named file "
        "set. Roles: primary/curated = the file read by the analysis loaders; "
        "upstream = the repository archive it derives from. Figure-digitized "
        "sources (tier T6) carry the source-article DOI and form descriptive "
        "boundary cohorts; no digitized value supports a main-text "
        "performance claim. Shared normalized CSVs serve several alkaline sources; the "
        "per-source rows are identified by \\texttt{source\\_id} and the "
        "per-source curve/group counts are listed with each block. Internal "
        "\\texttt{source\\_id} year tags are internal analysis identifiers and "
        "can differ from repository publication years (e.g. "
        "Brundiers\\_LUH\\_2025 $\\rightarrow$ Zenodo record published "
        "2026). Curve, "
        "group, source and shared-provenance-block counts are record-hierarchy "
        "counts, not independent physical-cell or measurement-facility counts "
        "(physical-unit identity is unresolved for every record, and unresolved "
        "facility identifiers are not grouped).}"
        "\\label{tab:si-provenance}\\\\\n"
        "\\toprule\n"
        "\\textbf{File role} & \\textbf{Archived file (bytes)} & "
        "\\textbf{SHA-256 (full)} \\\\\n\\midrule\n\\endfirsthead\n"
        "\\multicolumn{3}{l}{\\emph{Supplementary Table S1A (continued)}}\\\\\n"
        "\\toprule\n"
        "\\textbf{File role} & \\textbf{Archived file (bytes)} & "
        "\\textbf{SHA-256 (full)} \\\\\n\\midrule\n\\endhead\n"
        "\\bottomrule\n\\endlastfoot\n"
        + "\n".join(lines) + "\n"
        "\\end{longtable}\n}\n"
    )
    write_tex("Supplementary_Table_S1A.tex", body)


def build_s1b_tex() -> None:
    d = pd.read_csv(SDIR / "SI_Table_S1B_excluded_master.csv")
    disp = d.copy()
    for col in ("hierarchy", "metadata_completeness", "candidate_role"):
        disp[col] = disp[col].map(redact_excluded_results)
    disp.to_csv(SDIR / "SI_Table_S1B_display.csv", index=False, lineterminator="\n")
    rows = []
    for _, r in d.iterrows():
        digest = str(r["sha256_full"])
        if "MISSING" not in digest:
            parts = []
            for piece in digest.split(" ; "):
                piece = piece.strip()
                tag = " (aggregate)" if "(aggregate)" in piece else ""
                hexpart = piece.split(" ")[0]
                parts.append(digest_4line(hexpart) + tag)
            digest_tex = r"\newline ".join(parts)
        else:
            digest_tex = esc(digest)
        local_status = esc(r["result_status"])
        receipt_status = str(r.get("completion_receipt_status", "")).strip()
        receipt_sha = str(r.get("completion_receipt_sha256", "")).strip()
        if receipt_status and receipt_status.lower() != "nan":
            local_status += (
                r"\newline receipt: " + esc(receipt_status)
                + r"\newline SHA-256: " + digest_4line(receipt_sha)
            )
        rows.append(
            rf"\textbf{{{esc(r['candidate_id'])}}} & {esc(r['doi_or_url'])}\newline "
            rf"licence: {esc(r['licence'])} & {digest_tex} & "
            rf"{esc(redact_excluded_results(r['hierarchy']))} & "
            rf"{esc(redact_excluded_results(r['metadata_completeness']))}\newline "
            rf"\emph{{Scientific scope:}} "
            rf"{esc(redact_excluded_results(r['candidate_role']))}\newline "
            rf"\emph{{Local computation status:}} {local_status} "
            rf"\\ \addlinespace[3pt]"
        )
    caption = (
        "Excluded-candidate ledger. Five additional source-released datasets "
        "are excluded from the present analyses because their provenance, unit "
        "hierarchy or metadata contract is incomplete. Available "
        "provenance and archived-file digests are recorded here. No "
        "performance or validation value from an excluded dataset is displayed "
        "or used in any analysis; the ledger separately records whether a local "
        "result artefact exists. "
        "Missing DOI or licence entries are "
        "declared missing rather than filled in. These candidates are held "
        "outside every population and denominator reported in this paper; they "
        "are not additional experiments and do not constitute independent "
        "validation."
    )
    body = si_table_env(
        "p{22mm}p{46mm}p{40mm}p{40mm}p{26mm}", caption, "tab:si-excluded",
        "\n".join(rows),
        r"\textbf{Candidate} & \textbf{DOI / licence status} & "
        r"\textbf{Archived evidence (SHA-256)} & \textbf{Declared hierarchy} & "
        r"\textbf{Metadata limitation / scope}",
        font=r"\fontsize{6.2}{7.4}\selectfont",
    )
    write_tex("Supplementary_Table_S1B.tex", body)


# ------------------------------------------------------------------------- S2
def build_s2_tex() -> None:
    reg = pd.read_csv(GATE / "registries" / "evidence_tier_registry.csv")
    hier = pd.read_csv(GATE / "tables" / "SI_table_S2_hierarchy.csv")
    counts = hier.groupby("evidence_tier").agg(
        curves=("curve_uid", "count"),
        groups=("curve_group", "nunique"),
        sources=("source_id", "nunique"),
        blocks=("shared_provenance_block_id", "nunique"),
    )
    disp = []
    rows = []
    for _, r in reg.iterrows():
        # registry tiers T1..T6 map to hierarchy tier labels; the hierarchy
        # labels the alkaline records of the registry's broad T5 pool as
        # "T5-alkaline"
        key = "T5-alkaline" if r["tier"] == "T5" else r["tier"]
        hrow = counts.loc[key] if key in counts.index else None
        got = (
            f"{int(hrow['curves'])} / {int(hrow['groups'])} / "
            f"{int(hrow['sources'])} / {int(hrow['blocks'])}"
        ) if hrow is not None else "--"
        if r["tier"] == "T5":
            got += " (T5-alkaline rows)"
        role = str(r["role"]).replace(
            "frozen OEDI prior",
            "fixed OEDI source fit",
        )
        if r["tier"] == "T1":
            role = (
                "fixed analysis specification; retrospective; no confirmatory "
                "status; complete-enumeration sign-flip sensitivity under "
                "hypothetical group-level sign invariance"
            )
        rows.append(
            rf"{esc(r['tier'])} & {esc(r['definition'])} & {esc(role)} & "
            rf"{got} \\ \addlinespace[2pt]"
        )
        disp.append(dict(
            tier=r["tier"],
            definition=r["definition"],
            role=role,
            curves_groups_sources_shared_provenance_blocks=got,
        ))
    pd.DataFrame(disp).to_csv(SDIR / "SI_Table_S2_display.csv", index=False,
                              lineterminator="\n")
    caption = (
        "Evidence tiers and experimental-unit hierarchy summary. Registered "
        "tier definitions and roles (registries/evidence\\_tier\\_registry.csv) "
        "with the recorded counts of the fixed 147-record unit hierarchy "
        "(Supplementary Data 1 carries the full curve-level table). Counts are "
        "curves / configuration groups / sources / conservative "
        "shared-provenance sensitivity blocks within the hierarchy rows "
        "carrying each tier label; the blocks are not physical-facility counts "
        "or known dependence units; the "
        "registry tier T5 spans the broad mixed pool whose alkaline records "
        "are labelled T5-alkaline in the hierarchy. "
        "For T1, "
        "complete-enumeration sign-flip values are sensitivity calculations "
        "under hypothetical group-level sign invariance, not exact inference; "
        "\\texttt{physical\\_unit\\_status} is unresolved for every record, so "
        "none of these counts is an independent physical-cell count. The T5 "
        "expectation row of the registry (76 groups / 15 sources) refers to "
        "the assembled broad pool including PEM strata; no tier is pooled "
        "across chemistry except the explicitly registered broad stratum. "
        "Analysis-stratum group counts (Supplementary Table S4) are defined "
        "over regime-eligible configuration groups and therefore differ from "
        "raw label counts: the $K{=}3$ alkaline stratum (40 groups / 8 "
        "sources) includes the T4b laboratory dynamic-profile AWE record and excludes the "
        "commercial 48-cell group that lacks distinct anchors (Supplementary "
        "Table S3)."
    )
    header = (
        r"\textbf{Tier} & \textbf{Definition} & \textbf{Registered role} & "
        r"\textbf{Curves / groups /}\newline "
        r"\textbf{sources / shared blocks}"
    )
    rows_tex = "\n".join(rows)
    write_tex("Supplementary_Table_S2.tex", si_table_env(
        "p{9mm}p{62mm}p{68mm}p{32mm}", caption, "tab:si-tiers", rows_tex, header))


# ------------------------------------------------------------------------- S3
def build_s3_tex() -> None:
    d = pd.read_csv(GATE / "tables" / "SI_table_S3_eligibility.csv")
    display = d.copy()
    display["analysis"] = display["analysis"].replace({
        "nested-K cohort (gate14c)": "fixed-manifest nested-K cohort",
        "nested-K cell-level finite exclusions":
            "nested-K finite-status accounting",
        "n-sweep cohort (CONTEXT ONLY; separate estimand)":
            "own-support n-sweep cohort",
        "matched-support candidates (gate13b)":
            "matched-support candidate cohort",
    })
    display["rule"] = display["rule"].replace({
        "eligible at every K<=12 in the own-support n-sweep file":
            "eligible at every K<=12 under the own-support contract",
        "candidate -> support-eligible(>=2 in-span-both) -> finite pairs":
            "candidate subset -> support eligible in both arms "
            "(>=2 in-span points) -> finite pair",
    })
    display["notes"] = display["analysis"].map({
        "broad regime pool":
            ("At K=3, 75 groups support the free fit; the commercial 48-cell "
             "group lacks distinct anchors."),
        "fixed-manifest nested-K cohort":
            ("Among 81 eligible-length electrolyser curves, 17 fail cohort "
             "eligibility and 64 are included (25 PEM and 39 alkaline "
             "configuration groups)."),
        "nested-K finite-status accounting":
            ("All 140 aggregate cells are retained. In 16 cells, one "
             "duplicate-current group is non-finite, yielding "
             "n_groups_finite=63; point-level finite status accompanies the "
             "nested-K manifest."),
        "own-support n-sweep cohort":
            ("Distinct own-support estimand with 47 curves; it is not pooled "
             "with the fixed-manifest nested-K cohort."),
        "matched-support candidate cohort":
            ("Finite pair rows after both-arm support eligibility: "
             "2,360/2,962/2,990 for K=2/3/4."),
    })
    if display["notes"].isna().any():
        raise AssertionError("unmapped eligibility-analysis row")
    display.to_csv(
        SDIR / "SI_Table_S3_display.csv", index=False, lineterminator="\n"
    )
    rows = []
    for _, r in display.iterrows():
        cand = "" if pd.isna(r["candidate"]) else esc(r["candidate"])
        excl = "" if pd.isna(r["excluded"]) else esc(r["excluded"])
        rows.append(
            rf"{esc(r['analysis'])} & {esc(r['unit'])} & {esc(r['rule'])} & "
            rf"{cand} & {excl} & {esc(r['included'])} & {esc(r['notes'])} \\ "
            r"\addlinespace[2pt]"
        )
    caption = (
        "Inclusion, support-eligibility and attrition ledger. Candidate, "
        "excluded and included counts are reported for each analysis "
        "population. Structural inadmissibility of the free "
        "three-coefficient update at $K{=}2$ is applied before attrition and "
        "is not missing data. Support-ineligible matched-support candidates "
        "lack at least two in-span points in both arms. The own-support "
        "n-sweep is a distinct estimand and is not pooled with the "
        "fixed-manifest nested-$K$ cohort."
    )
    header = (r"\textbf{Analysis} & \textbf{Unit} & \textbf{Rule} & "
              r"\textbf{Cand.} & \textbf{Excl.} & \textbf{Incl.} & \textbf{Notes}")
    write_tex("Supplementary_Table_S3.tex", si_table_env(
        "p{30mm}p{14mm}p{30mm}p{13mm}p{10mm}p{13mm}p{56mm}", caption,
        "tab:si-eligibility", "\n".join(rows), header,
        font=r"\fontsize{6.2}{7.4}\selectfont"))


# ------------------------------------------------------------------------- S4
def build_s4_tex() -> None:
    d = pd.read_csv(GATE / "tables" / "SI_table_S4_source_weighted.csv")
    public = neutralize_public_provenance(d)
    assert_public_provenance(public, label="SI_Table_S4_display.csv")
    public.to_csv(
        SDIR / "SI_Table_S4_display.csv", index=False, lineterminator="\n"
    )
    rows = []
    for _, r in public.iterrows():
        stratum = {
            "T4_laboratory_profile_PEM": "T4 laboratory-profile PEM",
        }.get(str(r["stratum"]), str(r["stratum"]))
        rows.append(
            rf"{esc(stratum)} & {int(r['n_groups'])} & {int(r['n_sources'])} & "
            rf"{r['group_weighted_diff_median_mV']:+.2f} & "
            rf"{r['mean_of_source_medians_mV']:+.2f} & "
            rf"{r['median_of_source_medians_mV']:+.2f} & "
            rf"{esc(r['family_id'])} \\"
        )
    caption = (
        "Source-weighting sensitivity of the $K{=}3$ paired contrast (free "
        "target-only fit minus ridge residual, mV). Three deliberately "
        "distinct estimands are kept side by side: the group-weighted median "
        "paired difference, the mean of source medians and the median of "
        "source medians. Negative values favour the free fit. The alkaline "
        "and broad-mixed rows show the disclosed sign reversal of the mean of "
        "source medians ($+254.3$ and $+131.9$~mV, driven by two extreme "
        "small sources) while the median of source medians does not reverse; "
        "the reversal is reported as weighting sensitivity, not resolved by "
        "choosing one weighting. All values are conditional on the recorded "
        "record set and are descriptive/supporting under the stated family "
        "labels; no equivalence reading is permitted."
    )
    header = (r"\textbf{Stratum} & \textbf{Groups} & \textbf{Sources} & "
              r"\textbf{Group-weighted} & \textbf{Mean of src med.} & "
              r"\textbf{Median of src med.} & \textbf{Family}")
    write_tex("Supplementary_Table_S4.tex", si_table_env(
        "p{34mm}rrp{24mm}p{24mm}p{26mm}p{28mm}", caption, "tab:si-weighting",
        "\n".join(rows), header))


# ------------------------------------------------------------------------- S5
def build_s5_tex() -> None:
    led = pd.read_csv(TAB2 / "ED_Table5_external_evidence_ledger.csv")
    agg = led.groupby(["evidence_tier", "source"], sort=False).agg(
        n=("curve_id", "count"),
        pressure_value=("P_bar", "first"),
        pressure=("pressure_status", "first"),
        pressure_evidence=("pressure_evidence_status", "first"),
        geometry=("area_geometry_assumption", "first"),
        provenance_block=("shared_provenance_block_id", "first"),
        facility=("physical_measurement_facility_id", "first"),
        facility_status=("facility_evidence_status", "first"),
        claim=("permitted_claim", "first"),
    ).reset_index()
    pressure_labels = {
        "reported_numeric": "source reported",
        "source_documented_atmospheric": "source documented",
        "method_inferred_ambient": "methods inference",
    }
    agg["pressure_display"] = agg.apply(
        lambda r: (
            f"{float(r['pressure_value']):.2f} bar(a); "
            f"{pressure_labels[str(r['pressure_evidence'])]}"
        ),
        axis=1,
    )
    agg["provenance_facility"] = agg.apply(
        lambda r: (
            f"{r['provenance_block']}; facility "
            + (
                str(r["facility"])
                if pd.notna(r["facility"]) and str(r["facility"]).strip()
                else "unresolved"
            )
            + f" ({r['facility_status']})"
        ),
        axis=1,
    )
    agg.to_csv(SDIR / "SI_Table_S5_analysed_display.csv", index=False,
               lineterminator="\n")
    rows = []
    for _, r in agg.iterrows():
        rows.append(
            rf"{esc(r['evidence_tier'])} & {esc(r['source'])} ({int(r['n'])}) & "
            rf"{esc(r['pressure_display'])} & {esc(r['geometry'])} & "
            rf"{esc(r['provenance_facility'])} & "
            rf"{esc(r['claim'])} \\ \addlinespace[2pt]"
        )
    caption = (
        "External and laboratory dynamic-profile source metadata. For each analysed source, the "
        "table summarizes the numerical pressure coordinate and its evidence "
        "class, geometry, "
        "conservative shared-provenance block, separately recorded physical "
        "measurement-facility status, and analytical role and "
        "limitation. The complete 18-record evidence ledger is provided in "
        "Supplementary Data 6. Krammer, Tan and FZ-Juelich are represented at "
        "nominal 1.00 bar(a); Krammer and the excluded FZ-Juelich AWE record "
        "are methods-inferred, whereas Tan and FZ-Juelich PEM are "
        "source-documented. Their atmospheric bases and source locators are "
        "detailed in Supplementary Note 8. Pressure is reported numerically "
        "by the Brundiers source. "
        "Excluded candidates and their metadata "
        "limitations are reported separately in Supplementary Table S1B and "
        "do not enter an analysed population. The T4 and T4b rows refer to "
        "the binned supporting-stratum records; the separate raw-trace "
        "static-to-dynamic calculation is reported in Supplementary Table S15."
    )
    header = (
        r"\textbf{Tier} & \textbf{Source (records)} & \textbf{Pressure / basis} & "
        r"\textbf{Geometry assumption} & \textbf{Provenance block / facility} & "
        r"\textbf{Analytical role and limitation}"
    )
    write_tex("Supplementary_Table_S5.tex", si_table_env(
        "p{7mm}p{30mm}p{22mm}p{38mm}p{16mm}p{58mm}", caption, "tab:si-metadata",
        "\n".join(rows), header, font=r"\fontsize{5.8}{7.0}\selectfont"))


# ------------------------------------------------------------------------- S6
def build_s6_tex() -> None:
    d = pd.read_csv(GATE / "tables" / "SI_table_S6_duplicate_audit.csv")
    display = d.rename(columns={"handling": "counting_rule"})
    display.to_csv(
        SDIR / "SI_Table_S6_display.csv", index=False, lineterminator="\n"
    )
    rows = [
        rf"{esc(r['item'])} & {esc(r['finding'])} & "
        rf"{esc(r['counting_rule'])} \\ \addlinespace[2pt]"
        for _, r in display.iterrows()
    ]
    caption = (
        "Duplicate-record and shared-provenance-overlap accounting. "
        "Bit-identical "
        "Schneider archive members are deduplicated at load by SHA-256; the "
        "NREL-associated and FZ-J\\\"ulich provenance links are disclosed and "
        "never counted as independent physical-facility evidence; the "
        "Mendeley scenario-expanded row "
        "count is never reported as a raw sample size. This accounting explains why "
        "curve, configuration and source counts are reported per hierarchy "
        "level rather than as independent units. The 105-record ledger named "
        "in the Huang row is the measured-source eligibility inventory; the "
        "147-record hierarchy is the analysis-unit registry used for the "
        "reported counts."
    )
    header = r"\textbf{Item} & \textbf{Finding} & \textbf{Counting rule}"
    write_tex("Supplementary_Table_S6.tex", si_table_env(
        "p{34mm}p{66mm}p{72mm}", caption, "tab:si-duplicates",
        "\n".join(rows), header))


# ------------------------------------------------------------------------- S7
def build_s7_tex() -> None:
    d = pd.read_csv(TAB2 / "SI_Table_estimator_definitions.csv")
    benchmark = pd.read_csv(
        TAB2 / "SI_Table_benchmark_comparator_definitions.csv"
    )
    active = d.copy()

    registry_display = pd.DataFrame({
        "block": "A analytical arm",
        "item_id": d["arm_id"],
        "family_or_source": "registered sparse-update/admissibility arm",
        "definition": d["definition"],
        "coordinates_or_settings": d["fitted_coordinates"],
        "constraint_or_seed_rule": d["constraint"],
        "status_or_code_provenance": d["status"],
    })
    benchmark_display = pd.DataFrame({
        "block": "B 25-model benchmark implementation",
        "item_id": benchmark["model_id"],
        "family_or_source": benchmark["strategy_family"],
        "definition": "canonical benchmark implementation",
        "coordinates_or_settings": benchmark["implementation_definition"],
        "constraint_or_seed_rule": benchmark["seed_or_ensemble_rule"],
        "status_or_code_provenance": benchmark["code_provenance"],
        "target_training_data": benchmark["target_training_data"],
        "prior_or_source_exposure": benchmark["prior_or_source_exposure"],
        "target_test_exclusion": benchmark["target_test_exclusion"],
        "evaluation_regime": benchmark["evaluation_regime"],
    })
    pd.concat(
        [registry_display, benchmark_display], ignore_index=True
    ).to_csv(SDIR / "SI_Table_S7_display.csv", index=False, lineterminator="\n")

    rows = [r"\multicolumn{6}{l}{\textbf{A. Eight registered active arms}} \\ \midrule"]
    for _, r in active.iterrows():
        rows.append(
            rf"\texttt{{{esc(r['arm_id'])}}} & {esc_registry(r['definition'])} & "
            rf"{esc_registry(r['fitted_coordinates'])} & "
            rf"{esc_registry(r['constraint'])} & "
            rf"{int(r['min_K'])} & {esc_registry(r['status'])} \\ \addlinespace[2pt]"
        )
    caption = (
        "Analytical estimator-arm registry: definitions and constraints. "
        "Eight evaluated sparse-update and admissibility arms form Block A. "
        "This analytical registry is distinct from the "
        "25-model capacity-control benchmark; the implementation definition "
        "for every benchmark model, including the neural, Bayesian and "
        "Gaussian-process residual comparators, follows in Block B, and the "
        "per-model training-data, source-model or pretraining exposure, test-exclusion and "
        "evaluation contracts follow in Block C. The "
        "publication arm master "
        "(tables\\_v2/SI\\_Table\\_estimator\\_definitions.csv) "
        "includes the analytical definitions, status and an explicit "
        "hyperparameters field. Full hyperparameter "
        "strings, source-information and region-eligibility fields are in "
        "the master CSV (Supplementary Data 1)."
    )
    header = (r"\textbf{Arm} & \textbf{Definition} & \textbf{Fitted coords} & "
              r"\textbf{Constraint} & \textbf{min $K$} & \textbf{Status}")
    registry_tex = si_table_env(
        "p{22mm}p{40mm}p{32mm}p{30mm}p{7mm}p{40mm}", caption, "tab:si-estimators",
        "\n".join(rows), header, font=r"\fontsize{6.0}{7.2}\selectfont",
        short_caption="Analytical estimator-arm registry")

    benchmark_rows = []
    for _, r in benchmark.iterrows():
        benchmark_rows.append(
            rf"\texttt{{{esc(r['model_id'])}}} & "
            rf"{esc(r['strategy_family'])} & "
            rf"{r['implementation_definition']} & "
            rf"{r['seed_or_ensemble_rule']} & "
            rf"{{\fontsize{{5.1}}{{6.1}}\selectfont\ttfamily "
            rf"{esc(r['code_provenance'])}}} \\ \addlinespace[2pt]"
        )
    continuation = (
        "\n{\\fontsize{5.6}{6.8}\\selectfont\n"
        "\\renewcommand{\\theHtable}{SI.S7C}% unique continuation anchor\n"
        "\\setlength{\\tabcolsep}{2.2pt}\n"
        "\\renewcommand{\\arraystretch}{1.10}\n"
        "\\begin{longtable}{p{27mm}p{9mm}p{87mm}p{27mm}p{28mm}}\n"
        "\\multicolumn{5}{p{178mm}}{"
        "\\textbf{Supplementary Table S7 (continued).} "
        "Block B --- implementation definitions for all 25 models in "
        "the capacity-control roster. Settings and code locations are listed "
        "in tables\\_v2/SI\\_Table\\_benchmark\\_comparator\\_definitions.csv.}\\\\\n"
        "\\toprule\n"
        "\\textbf{Benchmark model} & \\textbf{Family} & "
        "\\textbf{Implementation and hyperparameters} & "
        "\\textbf{Seed / ensemble} & \\textbf{Code provenance} \\\\\n"
        "\\midrule\n\\endfirsthead\n"
        "\\multicolumn{5}{l}{\\emph{Supplementary Table S7, Block B "
        "(continued)}}\\\\\n"
        "\\toprule\n"
        "\\textbf{Benchmark model} & \\textbf{Family} & "
        "\\textbf{Implementation and hyperparameters} & "
        "\\textbf{Seed / ensemble} & \\textbf{Code provenance} \\\\\n"
        "\\midrule\n\\endhead\n"
        "\\bottomrule\n\\endlastfoot\n"
        + "\n".join(benchmark_rows) + "\n"
        "\\end{longtable}\n"
        "\\addtocounter{table}{-1}% continuation block is not a new table\n"
        "}\n"
    )
    data_contract_rows = []
    for _, r in benchmark.iterrows():
        data_contract_rows.append(
            rf"\texttt{{{esc(r['model_id'])}}} & "
            rf"{esc(r['target_training_data'])} & "
            rf"{esc(r['prior_or_source_exposure'])} & "
            rf"{esc(r['target_test_exclusion'])} & "
            rf"{esc(r['evaluation_regime'])} \\ \addlinespace[2pt]"
        )
    data_contract = (
        "\n{\\fontsize{5.5}{6.7}\\selectfont\n"
        "\\renewcommand{\\theHtable}{SI.S7D}% unique continuation anchor\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\renewcommand{\\arraystretch}{1.10}\n"
        "\\begin{longtable}{p{26mm}p{34mm}p{45mm}p{42mm}p{33mm}}\n"
        "\\multicolumn{5}{p{180mm}}{"
        "\\textbf{Supplementary Table S7 (continued).} "
        "Block C --- per-model training-data, source-model or pretraining exposure, "
        "target-test-exclusion and evaluation contracts. ``Excluded'' refers "
        "to direct voltage-label use by the estimator. For OEDI targets, the "
        "all-OEDI initialization/L2 centre still contains the target group, "
        "so source-model-using OEDI rows are direct-row group-LOCO diagnostics rather "
        "than strictly upstream-independent tests.}\\\\\n"
        "\\toprule\n"
        "\\textbf{Benchmark model} & \\textbf{Training labels / inputs} & "
        "\\textbf{Source-model or pretraining exposure} & "
        "\\textbf{Target-test exclusion} & "
        "\\textbf{Evaluation scope} \\\\\n"
        "\\midrule\n\\endfirsthead\n"
        "\\multicolumn{5}{l}{\\emph{Supplementary Table S7, Block C "
        "(continued)}}\\\\\n"
        "\\toprule\n"
        "\\textbf{Benchmark model} & \\textbf{Training labels / inputs} & "
        "\\textbf{Source-model or pretraining exposure} & "
        "\\textbf{Target-test exclusion} & "
        "\\textbf{Evaluation scope} \\\\\n"
        "\\midrule\n\\endhead\n"
        "\\bottomrule\n\\endlastfoot\n"
        + "\n".join(data_contract_rows) + "\n"
        "\\end{longtable}\n"
        "\\addtocounter{table}{-1}% continuation block is not a new table\n"
        "}\n"
    )
    write_tex(
        "Supplementary_Table_S7.tex",
        registry_tex + "\n\\FloatBarrier\n" + continuation + "\n" + data_contract,
    )


# ------------------------------------------------------------------------- S8
def build_s8_tex() -> None:
    d = pd.read_csv(GATE / "tables" / "SI_table_S8_split_manifest.csv")
    display = d.copy()
    family_public = {
        "primary_228": (
            "primary benchmark",
            "primary_228_split_manifest.json",
            ("training/test indices by configuration group (spanning 23 / "
             "random K=3 184 / low-current K=2 21)"),
        ),
        "regime_experiment": (
            "regime comparison",
            "regime_split_definitions.py",
            "few-shot, random, extrapolation and zero-shot definitions",
        ),
        "nested_K_gate14c": (
            "fixed-manifest nested K",
            "nested_K_64_group_manifest.csv",
            ("selected indices and nested sequences (K=4 full-pool median); "
             "point-level membership accompanies the manifest"),
        ),
        "matched_support_gate13b": (
            "matched-support placement",
            "matched_support_1936_subset_manifest.csv",
            ("candidate subsets including support-ineligible candidates; "
             "11,430 pair rows with finite/support status accompany the "
             "manifest"),
        ),
    }
    if not set(display["family"]).issubset(family_public):
        raise AssertionError("unmapped split-manifest family")
    mapped = display["family"].map(family_public)
    display["family"] = mapped.map(lambda item: item[0])
    display["file"] = mapped.map(lambda item: item[1])
    display["content"] = mapped.map(lambda item: item[2])
    display.to_csv(
        SDIR / "SI_Table_S8_display.csv", index=False, lineterminator="\n"
    )
    rows = [rf"{esc(r['family'])} & \texttt{{{esc(r['file'])}}} & {esc(r['n'])} & "
            rf"{esc(r['seeds'])} & {esc(r['content'])} \\ \addlinespace[2pt]"
            for _, r in display.iterrows()]
    caption = (
        "Split- and support-manifest index. This table indexes the four "
        "manifest families; it does not typeset the split rows themselves. "
        "The full manifests (228 primary splits; 1,936 matched-support "
        "candidate subsets with 11,430 pair rows; the 64-group nested-$K$ "
        "manifest with point-level records; and the deterministic regime "
        "split definitions) are provided as Supplementary Data 2--4. Anchor "
        "placements, seeds and support masks are fixed by these manifests "
        "before scoring; no split was re-drawn for this paper."
    )
    header = (r"\textbf{Family} & \textbf{Manifest file} & \textbf{n} & "
              r"\textbf{Seed rule} & \textbf{Content}")
    write_tex("Supplementary_Table_S8.tex", si_table_env(
        "p{30mm}p{52mm}p{12mm}p{24mm}p{52mm}", caption, "tab:si-splits",
        "\n".join(rows), header, font=r"\fontsize{6.2}{7.4}\selectfont"))


# ------------------------------------------------------------------------- S9
def build_s9_tex() -> None:
    d = pd.read_csv(GATE / "tables" / "SI_table_S9_onsets.csv")
    d.to_csv(SDIR / "SI_Table_S9_display.csv", index=False, lineterminator="\n")
    order = {"mixed_all": 0, "PEM_only": 1, "alkaline_only": 2}
    d = d.sort_values(["stratum", "sequence", "audit", "arm"],
                      key=lambda s: s.map(order).fillna(s))
    lines = []
    for stratum, g in d.groupby("stratum", sort=False):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textbf{{{esc(stratum)}}}}} \\* \midrule")
        for _, r in g.iterrows():
            lines.append(
                rf"{esc(r['sequence'])} & {esc(r['audit'])} & "
                rf"\texttt{{{esc(r['arm'])}}} & {int(r['n_groups'])} & "
                rf"{esc(r['onset_group_weighted'])} & "
                rf"{esc(r['onset_mean_of_source_medians'])} & "
                rf"{esc(r['onset_median_of_source_medians'])} \\"
            )
        lines.append(r"\addlinespace[2pt]\midrule")
    if lines[-1].endswith(r"\midrule"):
        lines[-1] = r"\addlinespace[2pt]"
    body = (
        "% Auto-generated by build_si_tables.py from SI_table_S9_onsets.csv.\n"
        "{\\fontsize{5.8}{6.9}\\selectfont\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.08}\n"
        "\\begin{longtable}{p{16mm}p{18mm}p{34mm}p{9mm}p{26mm}p{28mm}p{28mm}}\n"
        "\\caption[Post-hoc descriptive onset summaries]"
        "{Post-hoc descriptive onset summaries of the fixed-manifest "
        "nested-$K$ analysis (all 72 rows of the specified master). The onset is "
        "the smallest $K$ for which the named aggregate remains within "
        "5.0~mV at every later evaluated $K' \\leq 8$. These values "
        "are exploratory descriptions. Onsets differ across chemistry strata "
        "and across the "
        "three source-weighting summaries (group-weighted, mean of source "
        "medians, median of source medians); therefore, no onset value is a "
        "universal point-count threshold or supports a sufficiency "
        "statement. \\texttt{not-assessable(K\\_max)} marks cases in which "
        "only $K=8$ meets the 5.0-mV condition, so stability cannot be "
        "evaluated at a later $K$.}"
        "\\label{tab:si-onsets}\\\\\n"
        "\\toprule\n"
        "\\textbf{Sequence} & \\textbf{Evaluation region} & \\textbf{Arm} & "
        "\\textbf{$n$} & \\textbf{Onset (group-wt)} & \\textbf{Onset (mean src "
        "med.)} & \\textbf{Onset (median src med.)} \\\\\n\\midrule\n"
        "\\endfirsthead\n"
        "\\multicolumn{7}{l}{\\emph{Supplementary Table S9 (continued)}}\\\\\n"
        "\\toprule\n"
        "\\textbf{Sequence} & \\textbf{Evaluation region} & \\textbf{Arm} & "
        "\\textbf{$n$} & \\textbf{Onset (group-wt)} & \\textbf{Onset (mean src "
        "med.)} & \\textbf{Onset (median src med.)} \\\\\n\\midrule\n\\endhead\n"
        "\\bottomrule\n\\endlastfoot\n"
        + "\n".join(lines) + "\n\\end{longtable}\n}\n"
    )
    write_tex("Supplementary_Table_S9.tex", body)


# ------------------------------------------------------------------------ S10
def build_s10_tex() -> None:
    d = pd.read_csv(TAB2 / "SI_Table_model_capacity_control.csv")
    keep = d[["model", "mean_gap_mV_repro", "p_holm_repro",
              "group_median_anchor_mV", "group_median_random_K3_mV",
              "group_median_low2_only_mV"]].copy()
    keep.to_csv(SDIR / "SI_Table_S10_display.csv", index=False, lineterminator="\n")
    def num(value, spec) -> str:
        # empty master cells (structurally inadmissible regimes) render as a
        # dash, never as a literal 'nan'
        return "--" if pd.isna(value) else format(value, spec)

    rows = []
    for _, r in d.sort_values("model").iterrows():
        rows.append(
            rf"{esc(r['model'])} & {num(r['mean_gap_mV_repro'], '+.3f')} & "
            rf"{num(r['p_holm_repro'], '.3g')} & "
            rf"{num(r['group_median_anchor_mV'], '.2f')} & "
            rf"{num(r['group_median_random_K3_mV'], '.2f')} & "
            rf"{num(r['group_median_low2_only_mV'], '.2f')} \\"
        )
    caption = (
        "Model-capacity control roster. The 24 comparator rows of the "
        "F0 family, each compared with the ridge-residual reference on the 23 "
        "focal spanning-anchor splits (one per curve; 25 estimators in total "
        "including the reference; 24 Holm-adjusted comparisons, reported as "
        "complete-enumeration sensitivity values under hypothetical "
        "group-level sign invariance). Those 23 focal splits are the fixed "
        "canonical subset of the full 228-split manifest (23 spanning, 184 "
        "random-$K3$ and 21 low-current splits). Mean gap is the mean of the "
        "18 paired group-median differences versus the reference (negative "
        "favours the comparator); $P$ values are Holm-adjusted within the "
        "24-comparison family and attach to the anchor-regime paired mean "
        "only. The spanning-anchor, random-$K3$ and low-current group medians "
        "are descriptive cross-regime values with no attached test. A dash marks "
        "an empty master cell: the free target-only fit is structurally "
        "inadmissible on the two-anchor low-current splits, so no value "
        "exists there. The recorded observation --- no consistent "
        "cross-regime winner under this benchmark --- is a statement about "
        "this benchmark only; it is not a universal capacity claim, and an "
        "absence of distinction in this sensitivity calculation is not "
        "equivalence or an inferential ranking."
    )
    header = (r"\textbf{Comparator model} & \textbf{Mean gap (mV)} & "
              r"\textbf{Sensitivity $P$ (Holm)} & \textbf{Anchor med.} & "
              r"\textbf{Random-$K3$ med.} & \textbf{Low-current med.}")
    write_tex("Supplementary_Table_S10.tex", si_table_env(
        "p{52mm}p{22mm}p{18mm}p{20mm}p{24mm}p{24mm}", caption, "tab:si-capacity",
        "\n".join(rows), header, font=r"\fontsize{6.2}{7.4}\selectfont",
        stretch="1.08"))


# ------------------------------------------------------------------------ S11
STATUS_EN = {
    "통과": "PASS",
    "조건부 통과 (headline=admissibility만)": "PASS (conditional: headline = admissibility only)",
    "통과 (조건부 + 단일그룹 의존 + post-hoc 명시)":
        "PASS (conditional; single-group influence and post-hoc status disclosed)",
    "보조 한정 (headline 금지)": "supporting only (headline prohibited)",
    "SI-only descriptive (Main/ED 금지)": "SI-only descriptive (prohibited in Main/ED)",
    "조건부 통과": "PASS (conditional)",
    "통과 (estimand 명시)": "PASS (estimand made explicit)",
}

CLAIM_MAP = [
    # claim_id, estimand/unit, family(multiplicity), tier, permitted location
    ("C1", "algebraic admissibility of update directions (design rank)",
     "none (algebraic); F4a supporting (Holm $m{=}12$)", "T1 + mixed pool",
     "Main headline (admissibility only); placement contrasts supporting"),
    ("C2", "median over 18 group medians (mV)", "F0 descriptive block", "T1",
     "Main descriptive"),
    ("C3", "descriptive group median / largest group error; paired mean "
     "reported as a complete-enumeration sensitivity statistic",
     "F0 (sign-flip sensitivity; Holm $m{=}24$)",
     "T1", "Main; the sensitivity value attaches to the paired mean only"),
    ("C4", "group-weighted and source-weighted paired medians",
     "F2a\\_PEM / F2b\\_mixed (Holm $m{=}2$ each)", "T3/T5",
     "supporting only; never a headline"),
    ("C5", "algebraic identifiability at $K{=}2$", "none (algebraic)", "all",
     "Main"),
    ("C6", "post-hoc descriptive onsets", "F3-adjacent descriptive (no test)",
     "nested-$K$ cohort", "SI only (Supplementary Table S9)"),
    ("C7", "exact reduced-form null; conditional practical rank",
     "none (numerical audit)", "T1 (OEDI scope)",
     "Main, with stated scope conditions"),
    ("C8", "24-comparator capacity control",
     "F0 (sign-flip sensitivity; Holm $m{=}24$)", "T1",
     "Main observation bounded to this benchmark (Supplementary Table S10)"),
    ("C9", "sample-count-equivalent dwell and three-anchor dwell arithmetic",
     "none (timing audit)", "T2 record",
     "SI only; no elapsed-time or fleet-level saving claim"),
    ("C10", "source-disjoint within-curve $K{=}3$ held-out evaluation",
     "descriptive (outcome-inspected)", "T3",
     "Main descriptive boundary; not external validation"),
]

CLAIM_TEXT = {
    "C1": "Sparse target updates are bounded by algebraic design rank.",
    "C2": "Canonical benchmark error is summarized across configuration groups.",
    "C3": ("Group-median and largest-group errors are descriptive; the paired "
           "mean carries a complete-enumeration sign-flip sensitivity value."),
    "C4": "Placement contrasts are summarized under group and source weighting.",
    "C5": "Two current levels do not identify every free reduced-form direction.",
    "C6": "Nested-K onset summaries vary across strata and aggregations.",
    "C7": "The reduced form has an exact null direction and a conditional practical rank.",
    "C8": "No comparator is a consistent cross-regime winner in this benchmark.",
    "C9": ("Sample-count-equivalent full-record dwell and three-anchor dwell "
           "arithmetic are distinct calculated quantities."),
    "C10": "External curves bound descriptive transfer scope.",
}

CLAIM_BOUNDARY = {
    "C1": "algebraic result; no stochastic generalization",
    "C2": "benchmark-bounded descriptive quantity",
    "C3": "sensitivity only; no exact inference, ranking or equivalence",
    "C4": "supporting weighting sensitivity; sources are not independent replicates",
    "C5": "exact for the stated reduced form",
    "C6": "SI-only descriptive; no universal point-count threshold",
    "C7": "practical rank depends on scaling, the local evaluation point and tolerance",
    "C8": "benchmark-bounded sensitivity; no universal winner",
    "C9": "supporting timing audit; no elapsed-time or fleet-level saving claim",
    "C10": "outcome-inspected descriptive evidence; not prospective validation",
}


def build_s11_tex() -> None:
    fam = pd.read_csv(GATE / "registries" / "inferential_family_registry.csv")
    statistical_status = [
        {
            "scope_id": "F0",
            "statistic": "24 paired mean contrasts on the focal spanning-anchor splits",
            "interpretation": "complete-enumeration sign-flip sensitivity calculation",
            "assumption": "hypothetical exchangeable group-level signs",
            "claim_boundary": "not exact inference, equivalence or a population ranking",
        },
        {
            "scope_id": "C3",
            "statistic": "mean of 18 paired configuration-group median differences",
            "interpretation": "paired-mean sensitivity value",
            "assumption": "hypothetical exchangeable group-level signs",
            "claim_boundary": "group median and largest-group error remain descriptive",
        },
        {
            "scope_id": "C8",
            "statistic": "24 comparator-versus-reference paired mean contrasts",
            "interpretation": "benchmark-bounded capacity sensitivity",
            "assumption": "hypothetical exchangeable group-level signs",
            "claim_boundary": "no universal winner, inferential ranking or equivalence",
        },
    ]
    pd.DataFrame(statistical_status).to_csv(
        SDIR / "F0_statistical_status.csv", index=False, lineterminator="\n")
    rows = []
    disp = []
    public_family = {
        "F3": {
            "definition": "nested-$K$ per-step paired contrasts",
            "status": "retrospective descriptive",
            "boundary": "post-hoc descriptive analysis",
        },
        "F4a_contract": {
            "definition": "matched-support spanning-versus-random contrasts",
            "status": "retrospective supporting",
            "boundary": "supporting fixed-support comparison",
        },
        "F4b_confounded": {
            "definition":
                "low-current-versus-spanning region-confounded diagnostic",
            "status": "diagnostic; not a pure placement effect",
            "boundary":
                "current-region and placement effects are not separable",
        },
    }
    for _, r in fam.iterrows():
        if r["family_id"] == "F1":
            continue
        definition = str(r["definition"])
        rule = str(r["multiplicity_rule"])
        status = str(r["evidential_status"])
        boundary = str(r["notes"])
        if r["family_id"] == "F0":
            definition = (
                "primary benchmark's 23 focal spanning-anchor splits within "
                "the 228-split manifest; mean of paired configuration-group "
                "median differences"
            )
            rule = "Holm m=24 (sensitivity calculation)"
            status = (
                "complete-enumeration sign-flip sensitivity under hypothetical "
                "group-level sign invariance"
            )
            boundary = "not exact inference, equivalence or a population ranking"
        elif r["family_id"] in public_family:
            public = public_family[r["family_id"]]
            definition = public["definition"]
            status = public["status"]
            boundary = public["boundary"]
        rows.append(
            rf"\texttt{{{esc(r['family_id'])}}} & {esc(definition)} & "
            rf"{esc(rule)} & {esc(status)} & {esc(boundary)} \\ "
            r"\addlinespace[2pt]"
        )
        disp.append(dict(
            family_id=r["family_id"],
            estimand=definition,
            multiplicity_rule=rule,
            evidential_status=status,
            interpretation_boundary=boundary,
        ))
    pd.DataFrame(disp).to_csv(SDIR / "SI_Table_S11_display.csv", index=False,
                              lineterminator="\n")
    caption = (
        "Multiplicity families and inferential boundaries. F0 (Holm "
        "$m{=}24$), F4a ($m{=}12$) and "
        "F3 ($m{=}92$) are disjoint and no contrast is adjusted in more than "
        "one family. "
        "\\texttt{F0\\_statistical\\_status.csv} records that every F0 "
        "sign-flip $P$ value is a complete-enumeration "
        "sensitivity calculation under hypothetical group-level sign "
        "invariance, not exact inference."
    )
    header = (r"\textbf{Family} & \textbf{Estimand / analysis} & "
              r"\textbf{Multiplicity rule} & \textbf{Evidence status} & "
              r"\textbf{Interpretation boundary}")
    write_tex("Supplementary_Table_S11.tex", si_table_env(
        "p{13mm}p{46mm}p{27mm}p{38mm}p{34mm}", caption, "tab:si-claims",
        "\n".join(rows), header, font=r"\fontsize{5.8}{7.0}\selectfont"))


# ------------------------------------------------------------------------ S12
def build_s12_tex() -> None:
    timing = pd.read_csv(TAB2 / "ED_Table7_timing_layers.csv")
    expected_layers = {
        "calculated from recorded samples", "calculated dwell arithmetic"
    }
    if len(timing) != 2 or set(timing["layer"].astype(str)) != expected_layers:
        raise AssertionError(
            "timing master must contain recorded-sample and dwell-arithmetic rows"
        )
    values = dict(zip(timing["layer"].astype(str), timing["value"].astype(str)))
    if values != {"calculated from recorded samples": "5.0 h",
                  "calculated dwell arithmetic": "1.5 h"}:
        raise AssertionError("timing-master values changed")
    rows = [
        r"calculated from recorded samples & sample-count-equivalent "
        r"full-record dwell & "
        r"18{,}000 samples / 5.0~h & $N/f_s$ at 1~Hz; first-to-last "
        r"timestamp span = 17{,}999~s; boundary-response telemetry retained \\ "
        r"\addlinespace[2pt]",
        r"calculated dwell arithmetic & three-anchor dwell & "
        r"5{,}400 samples / 1.5~h & same three recorded holds; no separate "
        r"transition/\hspace{0pt}stabilization overhead identified or "
        r"quantified; no extra duration added; not a tested schedule or "
        r"saving \\ "
        r"\addlinespace[2pt]",
    ]
    caption = (
        "Characterization-time ledger. The record contains 18,000 samples at "
        "1~Hz: $N/f_s=18{,}000$~s (5.0~h), while the first-to-last timestamp "
        "span is 17,999~s. The three selected holds contain 5,400 samples, "
        "giving 1.5~h of three-anchor dwell arithmetic. Boundary-response "
        "telemetry is retained, but a one-sample command boundary does not "
        "quantify physical transition or stabilization duration; no separate "
        "overhead was identified or quantified, and no extra duration was "
        "added. Neither 1.5~h nor "
        "the 3.5-h arithmetic difference is a tested elapsed-time saving or a "
        "basis for extrapolation across cells, stacks or fleets."
    )
    header = (r"\textbf{Layer / input} & \textbf{Quantity} & \textbf{Value} & "
              r"\textbf{Assumptions / status}")
    write_tex("Supplementary_Table_S12.tex", si_table_env(
        "p{28mm}p{36mm}p{28mm}p{66mm}", caption, "tab:si-timing",
        "\n".join(rows), header, font=r"\fontsize{6.2}{7.4}\selectfont"))


# ------------------------------------------------------------------------ S13
def build_s13_tex() -> None:
    """Stratify canonical-anchor group summaries by source exposure.

    The 18 configuration groups comprise seven OEDI groups exposed to the
    backbone's calibration source and 11 UCT/Charles source-disjoint groups.
    The stored per-group numerical levels are required to reproduce the
    canonical pooled medians at 0.001-mV precision before stratification."""
    import statistics
    s = json.loads((ROOT / "results" / "seed_robustness_anchor.json")
                   .read_text(encoding="utf-8"))
    bit = s["bit_identity_offset0_vs_core"]
    if not (bit.get("identical") is True and bit.get("n_diffs") == 0):
        raise AssertionError(
            "canonical group levels do not match the benchmark at 0.001-mV precision"
        )
    levels = s["per_variant_group_levels"]["0"]
    rows = []
    for model in sorted(levels):
        g = levels[model]["group_levels_mV"]
        exposed = [v for k, v in g.items() if k.startswith("OEDI_8567|")]
        disjoint = [v for k, v in g.items() if not k.startswith("OEDI_8567|")]
        if len(exposed) != 7 or len(disjoint) != 11:
            raise AssertionError(f"{model}: exposure split != 7/11")
        rows.append(dict(
            model=model,
            pooled_median_18_mV=round(statistics.median(list(g.values())), 3),
            source_exposed_median_7_mV=round(statistics.median(exposed), 3),
            source_disjoint_median_11_mV=round(statistics.median(disjoint), 3)))
    d = pd.DataFrame(rows)
    # bind to canonical pooled values
    ridge = d[d.model == "PIML-R(Ridge)"].iloc[0]
    epb = d[d.model == "EPB"].iloc[0]
    if abs(ridge.pooled_median_18_mV - 8.006) > 5e-3 or \
       abs(epb.pooled_median_18_mV - 106.684) > 5e-2:
        raise AssertionError("S13 pooled medians do not match canonical values")
    d.to_csv(SDIR / "SI_Table_S13_exposure_stratified_master.csv", index=False,
             lineterminator="\n")
    rg = levels["PIML-R(Ridge)"]["group_levels_mV"]
    tg = levels["TO-Fit"]["group_levels_mV"]
    wins_all = sum(1 for k in rg if tg[k] < rg[k])
    wins_dis = sum(1 for k in rg
                   if not k.startswith("OEDI_8567|") and tg[k] < rg[k])
    tex_rows = []
    for _, r in d.iterrows():
        tex_rows.append(
            rf"{esc(r['model'])} & {r['pooled_median_18_mV']:.3f} & "
            rf"{r['source_exposed_median_7_mV']:.3f} & "
            rf"{r['source_disjoint_median_11_mV']:.3f} \\")
    caption = (
        "Source-exposure stratified reaggregation of the spanning-anchor "
        "($K{=}3$) rows. Median configuration-group RMSE per arm over the "
        "pooled 18 groups, the 7 source-exposed groups (the backbone's "
        "calibration source, OEDI) and the 11 source-disjoint groups "
        "(UCT/Charles). All values are descriptive; no new $P$ value is "
        "computed, and the F0 estimand (pooled 18-group representation) is "
        "unchanged. The free-fit-versus-ridge group-level preference is "
        f"{wins_all}/18 pooled and {wins_dis}/11 on the source-disjoint "
        "stratum, consistent with the source-conditional reading of Main "
        "Fig.~4c."
    )
    header = (r"\textbf{Arm} & \textbf{Pooled 18 (mV)} & "
              r"\textbf{Source-exposed 7 (mV)} & "
              r"\textbf{Source-disjoint 11 (mV)}")
    write_tex("Supplementary_Table_S13.tex", si_table_env(
        "p{52mm}p{28mm}p{34mm}p{34mm}", caption, "tab:si-exposure",
        "\n".join(tex_rows), header, font=r"\fontsize{6.2}{7.4}\selectfont",
        stretch="1.08"))


# ------------------------------------------------------------------------ S14
def build_s14_tex() -> None:
    """MC250 fixed-command-current post-hoc extraction audit."""
    grid_path = ROOT / "results" / "mc250_holdout_extraction_grid.csv"
    residual_path = ROOT / "results" / "mc250_holdout_extraction_residuals.csv"
    disposition_path = (
        ROOT / "results" / "paper_ne" / "endpoint"
        / "mc250_timing_disposition.json"
    )
    grid = pd.read_csv(grid_path)
    residuals = pd.read_csv(residual_path)
    disposition = json.loads(disposition_path.read_text(encoding="utf-8"))
    required_ids = [
        "central_trim60_mean",
        "central_trim60_median",
        "terminal_last300_mean",
        "terminal_last300_median",
    ]
    if list(grid["extraction_id"]) != required_ids:
        raise AssertionError("S14 extraction grid is not the fixed 2x2 contract")
    if not grid["predictor_coordinate"].eq("command_current_A").all():
        raise AssertionError("S14 must use command current in every grid cell")
    canonical = residuals.loc[
        residuals["extraction_id"].eq("central_trim60_mean")
    ].sort_values("command_A")
    if list(canonical["command_A"].astype(int)) != [
        900, 1200, 1500, 1800, 2100, 2400, 2700
    ]:
        raise AssertionError("S14 canonical held-out command set changed")
    if abs(float(grid.iloc[0]["held_out_voltage_rmse_Vdc"]) -
           0.09687794286096821) > 1e-12:
        raise AssertionError("S14 canonical raw-native RMSE changed")
    if disposition.get("route") != "A":
        raise AssertionError("S14 may only be generated under timing Route A")

    display_rows = []
    for row in canonical.itertuples(index=False):
        display_rows.append({
            "record_type": "canonical_held_out_step",
            "extraction_id": row.extraction_id,
            "command_A": row.command_A,
            "observed_voltage_Vdc": row.observed_voltage_Vdc,
            "predicted_voltage_Vdc": row.predicted_voltage_Vdc,
            "residual_predicted_minus_observed_Vdc": (
                row.residual_predicted_minus_observed_Vdc
            ),
            "absolute_residual_Vdc": row.absolute_residual_Vdc,
        })
    for row in grid.itertuples(index=False):
        display_rows.append({
            "record_type": "fully_enumerated_post_hoc_sensitivity_summary",
            "extraction_id": row.extraction_id,
            "command_A": "",
            "observed_voltage_Vdc": "",
            "predicted_voltage_Vdc": "",
            "residual_predicted_minus_observed_Vdc": "",
            "absolute_residual_Vdc": "",
            "held_out_rmse_Vdc": row.held_out_voltage_rmse_Vdc,
            "held_out_max_absolute_error_Vdc": (
                row.held_out_voltage_max_absolute_error_Vdc
            ),
        })
    pd.DataFrame(display_rows).to_csv(
        SDIR / "SI_Table_S14_mc250_holdout_display.csv",
        index=False,
        lineterminator="\n",
    )

    rows_a = []
    for row in canonical.itertuples(index=False):
        rows_a.append(
            rf"{int(row.command_A):,} & {row.observed_voltage_Vdc:.3f} & "
            rf"{row.predicted_voltage_Vdc:.3f} & "
            rf"{row.residual_predicted_minus_observed_Vdc:+.3f} & "
            rf"{row.absolute_residual_Vdc:.3f} \\"
        )
    window_names = {
        "central_trim60_mean": ("Central trim 60 s", "Mean"),
        "central_trim60_median": ("Central trim 60 s", "Median"),
        "terminal_last300_mean": ("Final 300 rows", "Mean"),
        "terminal_last300_median": ("Final 300 rows", "Median"),
    }
    rows_b = []
    for row in grid.itertuples(index=False):
        window, statistic = window_names[row.extraction_id]
        rows_b.append(
            rf"{window} & {statistic} & "
            rf"{row.held_out_voltage_rmse_Vdc:.3f} & "
            rf"{row.held_out_voltage_max_absolute_error_Vdc:.3f} \\"
        )
    caption = (
        "Post-hoc MC250 within-record reconstruction at fixed command-current "
        "coordinates. The authoritative native-stack record contains ten "
        "30-min command holds. The canonical extraction is the arithmetic mean "
        "of the inclusive central window after 60~s is removed from both ends "
        "of each hold. A three-coefficient reduced Tafel--ohmic model fitted at "
        "300, 600 and 3,000~A gives 0.097~Vdc RMSE over the same seven omitted "
        "command levels in panel a. Panel b reports the complete two-window by "
        "two-statistic post-hoc sensitivity grid; command current is the "
        "predictor in every cell. The record contains 18,000 samples at 1~Hz "
        "($N/f_s=18{,}000$~s, or 5.0~h; first-to-last timestamp span, "
        "17,999~s), and the "
        "three selected holds contain 5,400 samples (1.5~h of three-anchor "
        "dwell arithmetic). Boundary-response telemetry is retained, but no "
        "separate transition or stabilization allowance or criterion was "
        "defined or quantified. No three-hold schedule or elapsed-time saving "
        "was tested. Raw-sample variation within a hold is not an estimate of "
        "protocol repeatability and is not used as a gate."
    )
    body = (
        "\\begin{table}[!p]\n\\centering\n"
        "\\fontsize{6.2}{7.4}\\selectfont\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\renewcommand{\\arraystretch}{1.08}\n"
        "\\textbf{a\\quad Canonical fixed-command-current $K=3$ reconstruction}"
        "\\par\\vspace{2pt}\n"
        "\\begin{tabular}{rrrrr}\n\\toprule\n"
        "\\textbf{Command (A)} & \\textbf{Observed (Vdc)} & "
        "\\textbf{Predicted (Vdc)} & \\textbf{Residual (Vdc)} & "
        "\\textbf{$|$Residual$|$ (Vdc)} \\\\\n\\midrule\n"
        + "\n".join(rows_a)
        + "\n\\bottomrule\n\\end{tabular}\n\\par\\vspace{7pt}\n"
        "\\textbf{b\\quad Fully enumerated extraction sensitivity}"
        "\\par\\vspace{2pt}\n"
        "\\begin{tabular}{llrr}\n\\toprule\n"
        "\\textbf{Window} & \\textbf{Statistic} & \\textbf{RMSE (Vdc)} & "
        "\\textbf{Maximum $|$error$|$ (Vdc)} \\\\\n\\midrule\n"
        + "\n".join(rows_b)
        + "\n\\bottomrule\n\\end{tabular}\n"
        f"\\caption[Post-hoc MC250 within-record reconstruction]{{{caption}}}\n"
        "\\label{tab:si-mc250holdout}\n\\end{table}\n"
    )
    write_tex("Supplementary_Table_S14.tex", body)


# ------------------------------------------------------------------------ S15
def build_s15_tex() -> None:
    """FZ-Juelich bounded static-to-dynamic application check."""
    summary_path = (
        ROOT / "results" / "paper_ne" / "endpoint"
        / "fzj_bounded_application" / "summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    primary = summary["primary_direct_handoff_charge_pooled"]
    support = summary["primary_direct_handoff_support_attrition"]
    if primary.get("status") != "technically_completed":
        raise AssertionError("S15 FZ primary metrics are incomplete")
    rows = []
    tex_rows = []
    for cell in (2, 3, 4, 5):
        metric = primary["per_cell"][str(cell)]
        attr = support["per_cell"][str(cell)]
        if metric.get("status") != "technically_completed":
            raise AssertionError(f"S15 Cell {cell} is incomplete")
        row = {
            "cell_channel": cell,
            "dense_eV_mV": 1e3 * metric["eV_dense_V"],
            "K3_eV_mV": 1e3 * metric["eV_K3_V"],
            "delta_eV_mV": 1e3 * metric["delta_eV_K3_minus_dense_V"],
            "K3_dense_dV_mV": 1e3 * metric["dV_K3_dense_V"],
            "delta_bE_percentage_point": (
                100 * metric["delta_bE_K3_minus_dense_fraction"]
            ),
            "qc_valid_time_percent": 100 * attr["qc_valid_time_fraction"],
            "support_charge_percent_of_QC": (
                100 * attr["support_charge_fraction_of_U_QC"]
            ),
            "primary_blocks": ";".join(metric["blocks"]),
            "population_role": "shared rig/profile channel; descriptive only",
        }
        rows.append(row)
        tex_rows.append(
            rf"{cell} & {row['dense_eV_mV']:.3f} & {row['K3_eV_mV']:.3f} & "
            rf"{row['delta_eV_mV']:+.3f} & {row['K3_dense_dV_mV']:.3f} & "
            rf"{row['delta_bE_percentage_point']:+.3f} & "
            rf"{row['qc_valid_time_percent']:.3f} & "
            rf"{row['support_charge_percent_of_QC']:.3f} \\"
        )
    display = pd.DataFrame(rows)
    if not display["delta_eV_mV"].gt(0).all():
        raise AssertionError("S15 must preserve all four observed positive deltas")
    display.to_csv(
        SDIR / "SI_Table_S15_fzj_bounded_display.csv",
        index=False,
        lineterminator="\n",
    )
    caption = (
        "Bounded static-to-dynamic calculation for four PEMWE measurement "
        "channels on one shared laboratory rig and semi-synthetic wind-derived "
        "profile. Dense and three-anchor ($K=3$) session-specific static models "
        "are evaluated on identical raw-adjacent intervals within their common "
        "static-current hull over the six direct-handoff blocks. "
        "$\\Delta e_V=e_V(K3)-e_V(\\mathrm{dense})$ is signed, whereas $d_V$ "
        "is the non-negative model-to-model displacement. $\\Delta b_E$ is a "
        "signed calculated DC-energy-bias difference in percentage points. "
        "QC-valid time uses the raw time-support denominator; support charge "
        "uses QC-valid charge as its denominator. The four channels share a "
        "rig, profile and session sequence, so medians and ranges are "
        "descriptive and timestamp rows or blocks are not population "
        "replicates. No acceptance or operational-benefit threshold is used."
    )
    header = (
        r"\textbf{Cell} & \textbf{Dense $e_V$ (mV)} & "
        r"\textbf{$K=3$ $e_V$ (mV)} & \textbf{$\Delta e_V$ (mV)} & "
        r"\textbf{$d_V$ (mV)} & \textbf{$\Delta b_E$ (\% point)} & "
        r"\textbf{QC time (\%)} & \textbf{Support charge (\%)}"
    )
    write_tex(
        "Supplementary_Table_S15.tex",
        si_table_env(
            "r" * 8,
            caption,
            "tab:si-fz-bounded",
            "\n".join(tex_rows),
            header,
            font=r"\fontsize{6.8}{8.2}\selectfont",
            stretch="1.16",
            colsep="3.0pt",
        ),
    )


# ------------------------------------------------------ Supplementary Note 11
def build_note11_source_data() -> None:
    """Emit the curve-group and aggregate estimands used in Note 11.

    The canonical L3 artifact stores 12 separate full-EPB home-curve refits
    collapsed to seven OEDI configuration-group medians.  The public Source
    Data preserves those group-level values and computes the two distinct
    aggregate contrasts from the unrounded values:

      * difference of the two marginal medians; and
      * median of the seven within-group paired differences.
    """
    master_path = ROOT / "results" / "l3_reparam.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    effective = master["C_effective_anchor"]
    per_group = effective["per_group"]
    n_curves = int(effective["n_home_curves"])
    n_groups = int(effective["n_home_configuration_groups"])

    if n_curves != 12 or n_groups != 7 or len(per_group) != 7:
        raise AssertionError(
            "Note 11 requires 12 home curves collapsed to seven groups"
        )
    source_group_ids = [str(row["curve_group"]) for row in per_group]
    if len(set(source_group_ids)) != 7:
        raise AssertionError("Note 11 configuration-group names are not unique")
    # One upstream OEDI identifier is visibly truncated at ``min-``. Preserve
    # that exact identifier in a dedicated provenance column while repairing
    # only its public display label by analogy with the other slot-flow groups.
    display_label_repairs = {
        "Slot, 20wt% IrO2, 3.47 mL min-":
            "Slot, 20wt% IrO2, 3.47 mL min-1",
    }
    group_names = [
        display_label_repairs.get(source_id, source_id)
        for source_id in source_group_ids
    ]

    free_mV = [float(row["free_rmse"]) * 1e3 for row in per_group]
    constrained_mV = [float(row["phys_rmse"]) * 1e3 for row in per_group]
    if not all(
        math.isfinite(value) and value >= 0
        for value in free_mV + constrained_mV
    ):
        raise AssertionError("Note 11 RMSE values must be finite and non-negative")

    marginal_free = float(statistics.median(free_mV))
    marginal_constrained = float(statistics.median(constrained_mV))
    difference_of_marginal_medians = marginal_constrained - marginal_free
    paired_differences = [
        constrained - free
        for free, constrained in zip(free_mV, constrained_mV)
    ]
    median_paired_difference = float(statistics.median(paired_differences))

    expected = {
        "median_free_RMSE_mV": marginal_free,
        "median_physical_RMSE_mV": marginal_constrained,
        "physical_penalty_mV": difference_of_marginal_medians,
    }
    for key, calculated in expected.items():
        if round(calculated, 2) != float(effective[key]):
            raise AssertionError(
                f"Note 11 unrounded calculation disagrees with {key}"
            )

    common = {
        "scope_n_home_curves": n_curves,
        "scope_n_configuration_groups": n_groups,
        "constraint": "alpha_a=0.5 and E0=1.229 V",
        "analysis_unit": (
            "home curve; replicate-curve RMSE collapsed by median within "
            "OEDI configuration group"
        ),
        "provenance": "results/l3_reparam.json:C_effective_anchor.per_group",
        "claim_boundary": (
            "in-sample home-source diagnostic; not held out, inferential or "
            "evidence that the textbook constraint represents true IrOx kinetics"
        ),
    }
    rows = []
    for source_id, group, free, constrained, paired in zip(
        source_group_ids, group_names, free_mV, constrained_mV, paired_differences
    ):
        rows.append(
            {
                "row_type": "configuration_group",
                "curve_group": group,
                "source_curve_group_id": source_id,
                "free_group_median_RMSE_mV": free,
                "textbook_constrained_group_median_RMSE_mV": constrained,
                "within_group_constrained_minus_free_RMSE_mV": paired,
                "free_marginal_median_over_7_groups_mV": "",
                "textbook_constrained_marginal_median_over_7_groups_mV": "",
                "difference_of_marginal_medians_mV": "",
                "median_of_7_within_group_paired_differences_mV": "",
                "estimand": "configuration-group median of per-home-curve RMSE",
                **common,
            }
        )
    rows.append(
        {
            "row_type": "aggregate",
            "curve_group": "seven OEDI configuration groups equally weighted",
            "source_curve_group_id": "",
            "free_group_median_RMSE_mV": "",
            "textbook_constrained_group_median_RMSE_mV": "",
            "within_group_constrained_minus_free_RMSE_mV": "",
            "free_marginal_median_over_7_groups_mV": marginal_free,
            "textbook_constrained_marginal_median_over_7_groups_mV":
                marginal_constrained,
            "difference_of_marginal_medians_mV":
                difference_of_marginal_medians,
            "median_of_7_within_group_paired_differences_mV":
                median_paired_difference,
            "estimand": (
                "separate marginal medians across seven group RMSE values and "
                "their difference; paired median reported as a distinct estimand"
            ),
            **common,
        }
    )
    frame = neutralize_public_provenance(pd.DataFrame(rows))
    assert_public_provenance(
        frame, label="Supplementary_Note_11_source_data.csv"
    )
    frame.to_csv(
        SDIR / "Supplementary_Note_11_source_data.csv",
        index=False,
        lineterminator="\n",
    )


# ---------------------------------------------------------- inclusion registry
REGISTRY_ITEMS: list[dict] = []


def reg(item_id, item_type, title, status, label, master, justification=""):
    REGISTRY_ITEMS.append(dict(
        item_id=item_id, item_type=item_type, title=title, status=status,
        label=label, master=master, justification=justification))


def validate_retained_literature_tables() -> None:
    """Validate the two retained literature-table fragments without SI prose."""
    tables = {
        "S16": (TDIR / "Supplementary_Table_S16.tex",
                "tab:si-litreview-landscape"),
        "S17": (TDIR / "Supplementary_Table_S17.tex",
                "tab:si-litreview-gaps"),
    }
    missing = [path for path, _ in tables.values() if not path.is_file()]
    if missing:
        raise AssertionError(
            "Retained literature-table fragments are missing: "
            f"{[str(path) for path in missing]}"
        )
    for number, (path, label) in tables.items():
        table_text = path.read_text(encoding="utf-8")
        if f"\\label{{{label}}}" not in table_text:
            raise AssertionError(f"Supplementary Table {number} label contract is missing")


def build_registry() -> pd.DataFrame:
    for i, title in enumerate([
        "Data sources, inclusion and preprocessing",
        "Experimental-unit hierarchy and dependence assumptions",
        "Evidence tiers, analysis populations and inferential scope",
        "Full polarization backbone and reduced-form identifiability",
        "Practical-rank calculation",
        "Estimator definitions, constraints and hyperparameters",
        "Primary benchmark: 23 focal splits within the 228-split manifest",
        "Fixed-support geometry, statistics, multiplicity and interval policy",
        "Common-support placement analysis and attrition",
        "Fixed-manifest nested-K analysis",
        "Source, shared-provenance-block and configuration deletion analyses",
        "External, laboratory dynamic-profile and broad-pool analyses",
        "Bounded static-to-dynamic calculation",
        "Post-hoc characterization-time calculation",
        "Computational reproducibility",
    ], start=1):
        reg(f"SM{i}", "supp_method", title, "required-included", f"sm:{i}",
            "see main_si_traceability.csv")
    for i, title in enumerate([
        "Evidence hierarchy, provenance and additional-candidate eligibility",
        "Nomenclature and identifiability",
        "Estimator admissibility",
        "Benchmark performance and influence",
        "Fixed support and complementary placement analyses",
        "Source weighting and deletion",
        "Model-capacity control",
        "External analysis, pressure provenance and metadata",
        "Timing analysis",
        "Computational traceability and claim scope",
    ], start=1):
        reg(f"Note{i}", "supp_note", title, "required-included", f"snote:{i}",
            "see main_si_traceability.csv")
    reg(
        "Note11",
        "supp_note",
        "Textbook-constraint home-curve comparison",
        "required-included",
        "snote:jointconstraint",
        "supplementary/source_data/Supplementary_Note_11_source_data.csv",
    )
    reg(
        "Note12",
        "supp_note",
        "Prior approaches: methods, limitations and relation to this study",
        "not-bundled-in-code-data-release",
        "",
        "",
        justification=(
            "Article and Supplementary Information prose are outside the "
            "public code-and-data package"
        ),
    )
    figs = [
        ("S1", "Evidence hierarchy, unit structure and inclusion flow",
         "required-included", "fig:si-hierarchy",
         "SI_table_S1/S2/S3/S6 masters + registries"),
        ("S2", "Complete matched-support placement analysis", "required-included",
         "fig:si-placement", "gate13b rows/summary + gate13_attrition_flow"),
        ("S3", "Fixed-manifest nested-K and onset analyses",
         "required-included", "fig:si-nestedk",
         "gate14 files + SI_table_S9_onsets"),
        ("S4", "Source, shared-provenance-block and unit-deletion analyses",
         "required-included", "fig:si-deletion",
         "ED_Table3A/3B/3C + ED_Figure4 source data"),
        ("S5", "External per-curve and window analyses",
         "required-included", "fig:si-external",
         "ED_Table5/6A/6B/6C + ED_Figure5 source data"),
        ("S6", "Timestamp reconstruction and dwell-time calculation",
         "conditional-included", "fig:si-timing",
         "characterization_200.csv (raw 1-Hz record present and re-verified) "
         "+ characterization_burden_audit.json"),
        ("S7", "Practical-rank numerical audit", "optional-omitted", "",
         "duplicates Extended Data Fig. 2 at per-curve resolution without "
         "changing any conclusion; masters remain in Source Data"),
        ("S8", "Capacity-control matrix", "optional-omitted", "",
         "Supplementary Table S10 carries the complete 24-comparator roster; "
         "a figure would duplicate it"),
    ]
    for num, title, status, label, master in figs:
        if status.endswith("omitted"):
            reg(f"FigSI{num}", "supp_figure", title, status, label, "",
                justification=master)
        else:
            reg(f"FigSI{num}", "supp_figure", title, status, label, master)
    tables = [
        ("S1A", "Analysed-source provenance, licence and checksum ledger",
         "tab:si-provenance", "supplementary/source_data/SI_Table_S1A_provenance_master.csv"),
        ("S1B", "Excluded-candidate ledger", "tab:si-excluded",
         "supplementary/source_data/SI_Table_S1B_excluded_master.csv"),
        ("S2", "Evidence tiers and unit-hierarchy summary", "tab:si-tiers",
         "analysis/registries/evidence_tier_registry.csv + "
         "analysis/tables/SI_table_S2_hierarchy.csv"),
        ("S3", "Inclusion, support eligibility and attrition", "tab:si-eligibility",
         "analysis/tables/SI_table_S3_eligibility.csv"),
        ("S4", "Source-weighting sensitivity", "tab:si-weighting",
         "analysis/tables/SI_table_S4_source_weighted.csv"),
        ("S5", "External and laboratory dynamic-profile source metadata",
         "tab:si-metadata",
         "ED_Table5_external_evidence_ledger.csv"),
        ("S6", "Duplicate and shared-provenance-overlap accounting",
         "tab:si-duplicates",
         "analysis/tables/SI_table_S6_duplicate_audit.csv"),
        ("S7", "Analytical-arm and 25-model benchmark definitions",
         "tab:si-estimators",
         "tables/SI_Table_estimator_definitions.csv + "
         "SI_Table_benchmark_comparator_definitions.csv"),
        ("S8", "Split- and support-manifest index", "tab:si-splits",
         "analysis/tables/SI_table_S8_split_manifest.csv"),
        ("S9", "Post-hoc descriptive onset summaries", "tab:si-onsets",
         "analysis/tables/SI_table_S9_onsets.csv"),
        ("S10", "Model-capacity control roster", "tab:si-capacity",
         "tables/SI_Table_model_capacity_control.csv"),
        ("S11", "Multiplicity families and inferential boundaries", "tab:si-claims",
          "analysis/registries/inferential_family_registry.csv + "
          "supplementary/source_data/F0_statistical_status.csv"),
        ("S12", "Characterization-time ledger", "tab:si-timing",
         "tables/ED_Table7_timing_layers.csv"),
        ("S13", "Source-exposure stratified reaggregation (spanning-anchor rows)",
          "tab:si-exposure",
          "results/seed_robustness_anchor.json; source-exposure partition 7/11"),
        ("S14", "MC250 fixed-command-current post-hoc extraction analysis",
          "tab:si-mc250holdout",
          "results/mc250_holdout_fidelity.json + "
          "results/mc250_holdout_extraction_grid.csv + "
          "results/mc250_holdout_extraction_residuals.csv"),
        ("S15", "FZ-Juelich bounded static-to-dynamic calculation",
           "tab:si-fz-bounded",
           "results/paper_ne/endpoint/fzj_bounded_application/summary.json + "
           "support_attrition.csv + cell_session_metrics.csv"),
        ("S16", "Prior-work landscape by strand",
           "tab:si-litreview-landscape",
           "supplementary/tables/Supplementary_Table_S16.tex (retained table fragment)"),
        ("S17", "Gap-to-contribution map",
           "tab:si-litreview-gaps",
           "supplementary/tables/Supplementary_Table_S17.tex (retained table fragment)"),
    ]
    for num, title, label, master in tables:
        reg(f"TabSI{num}", "supp_table", title, "required-included", label, master)
    for i, title in enumerate([
        "Registries and provenance",
        "Primary benchmark reproduction",
        "Regime, placement, conditioning and attrition",
        "Nested-K audit",
        "Source/deletion robustness",
        "External, laboratory dynamic-profile and timing",
    ], start=1):
        reg(f"SD{i}", "supp_data", title, "required-included", "",
            "companion machine-readable item (outside the manuscript PDF)")
    for cand in ["Huang2025_CoOOH", "Mendeley_93jz2rgy4d", "3Dprinted_longterm",
                 "FEKKSS_100kW_stack", "KIT_twophase_2026"]:
        reg(f"EXCLUDED_{cand}", "excluded_candidate", cand,
            "excluded-not-analysed", "",
            "supplementary/source_data/SI_Table_S1B_excluded_master.csv",
            justification="Excluded from every analytical population and "
                          "denominator; provenance state only")
    frame = neutralize_public_provenance(pd.DataFrame(REGISTRY_ITEMS))
    assert_public_provenance(frame, label="si_inclusion_registry.csv")
    frame.to_csv(SUPP / "si_inclusion_registry.csv", index=False, lineterminator="\n")
    return frame


def build_crosswalk() -> None:
    rows = [
        ("Main Fig. 1", "figures/Figure1_transfer_span.pdf", "reader number = internal number"),
        ("Main Fig. 2", "figures/Figure2_observability.pdf", "reader number = internal number"),
        ("Main Fig. 3", "figures/Figure3_fixed_support.pdf", "reader number = internal number"),
        ("Main Fig. 4", "figures/Figure4_typical_influence.pdf", "reader number = internal number"),
        ("Main Fig. 5", "figures/Figure5_external_scope.pdf", "reader number = internal number"),
        ("Main Table 1", "tables/Main_Table1A_display.tex", "reader number = internal asset name"),
        ("Main Table 2", "tables/Main_Table1B_display.tex", "reader number = internal asset name"),
        ("Extended Data Fig. 1", "figures/ED_Figure1_evidence_regime.pdf", "reader number = internal number"),
        ("Extended Data Fig. 2", "figures/ED_Figure2_practical_rank_sensitivity.pdf", "reader number = internal number"),
        ("Extended Data Fig. 3", "figures/ED_Figure3_nestedK_audit.pdf", "reader number = internal number"),
        ("Extended Data Fig. 4", "figures/ED_Figure4_robustness.pdf", "reader number = internal number"),
        ("Extended Data Fig. 5", "figures/ED_Figure5_external_audit.pdf", "reader number = internal number"),
        ("Extended Data Fig. 6", "figures/ED_Figure7_conditioning_error.pdf",
         "reader number 6; changing-complement sensitivity asset"),
        ("Extended Data Fig. 7", "figures/ED_Figure8_regime_map.pdf",
         "reader number 7; mixed-regime placement asset"),
        ("Extended Data Table 1", "tables/ED_Table2B_reference_slope_sensitivity.tex",
         "source asset ED_Table2B; reader-facing number 1"),
        ("Extended Data Table 2", "tables/ED_Table6A_external_estimand_crosswalk.tex",
         "source asset ED_Table6A; reader-facing number 2"),
        ("Extended Data Table 3", "tables/ED_Table6B_anchor_window_source_summary.tex",
         "source asset ED_Table6B; reader-facing number 3"),
    ]
    for num in ["S1", "S2", "S3", "S4", "S5", "S6"]:
        rows.append((f"Supplementary Fig. {num}",
                     f"supplementary/figures/Supplementary_Figure_{num}.pdf",
                     "reader number = internal number"))
    for num in ["S1A", "S1B"] + [f"S{i}" for i in range(2, 18)]:
        rows.append((f"Supplementary Table {num}",
                     f"supplementary/tables/Supplementary_Table_{num}.tex",
                     "reader number = internal number"))
    frame = pd.DataFrame(rows, columns=["reader_facing_item", "internal_asset", "note"])
    frame.to_csv(SUPP / "display_item_crosswalk.csv", index=False, lineterminator="\n")


def build_contents(registry: pd.DataFrame) -> None:
    lines = [
        "% Auto-generated by build_si_tables.py from si_inclusion_registry.csv.",
        "% Local Supplementary contents: continuous manuscript-PDF pages via \\pageref.",
        r"\subsection*{Supplementary contents}",
        r"\begin{footnotesize}",
        r"\noindent\begin{tabular}{@{}p{158mm}r@{}}",
    ]

    def add(item_label: str, text: str, ref: str) -> None:
        lines.append(rf"{item_label} {esc(text)} \dotfill & \pageref{{{ref}}} \\")

    sm = registry[registry.item_type == "supp_method"]
    lines.append(r"\multicolumn{2}{@{}l}{\textbf{Supplementary Methods}} \\")
    for _, r in sm.iterrows():
        add(f"\\textbf{{{r['item_id']}}}.", r["title"], r["label"])
    lines.append(r"\addlinespace[2pt]\multicolumn{2}{@{}l}{\textbf{Supplementary Notes}} \\")
    for _, r in registry[registry.item_type == "supp_note"].iterrows():
        num = r["item_id"].replace("Note", "")
        add(f"\\textbf{{Note {num}}}.", r["title"], r["label"])
    lines.append(r"\addlinespace[2pt]\multicolumn{2}{@{}l}{\textbf{Supplementary Figures}} \\")
    for _, r in registry[(registry.item_type == "supp_figure")
                         & (registry.status.str.endswith("included"))].iterrows():
        num = r["item_id"].replace("FigSI", "")
        add(f"\\textbf{{Fig. {num}}}.", r["title"], r["label"])
    lines.append(r"\addlinespace[2pt]\multicolumn{2}{@{}l}{\textbf{Supplementary Tables}} \\")
    for _, r in registry[registry.item_type == "supp_table"].iterrows():
        num = r["item_id"].replace("TabSI", "")
        add(f"\\textbf{{Table {num}}}.", r["title"], r["label"])
    lines += [
        r"\addlinespace[2pt]\multicolumn{2}{@{}l}{\textbf{Companion items (outside this PDF)}} \\",
        r"Supplementary Data, Source Data and code archive index "
        r"(Supplementary Data 1--6; Source Data for Figs. 1--5, Extended Data "
        r"Figs. 1--7, Supplementary Figs. S1--S6 and Supplementary Note 11; "
        r"code/data archive) "
        r"\dotfill & \pageref{sec:si-data-index} \\",
        r"\addlinespace[2pt]\textbf{Supplementary References} \dotfill & "
        r"\pageref{sec:si-references} \\",
        r"\end{tabular}",
        r"\end{footnotesize}",
        r"\phantomsection",
        r"\label{sec:si-contents}",
        "",
    ]
    write_tex("SI_contents.tex", "\n".join(lines))


def main() -> int:
    SDIR.mkdir(parents=True, exist_ok=True)
    validate_retained_literature_tables()
    build_s1a_tex()
    build_s1b_tex()
    build_s2_tex()
    build_s3_tex()
    build_s4_tex()
    build_s5_tex()
    build_s6_tex()
    build_s7_tex()
    build_s8_tex()
    build_s9_tex()
    build_s10_tex()
    build_s11_tex()
    build_s12_tex()
    build_s13_tex()
    build_s14_tex()
    build_s15_tex()
    build_note11_source_data()
    registry = build_registry()
    build_crosswalk()
    made = sorted(p.name for p in TDIR.glob("*.tex"))
    print(f"Wrote {len(made)} TeX fragments: {made}")
    print(f"Registry rows: {len(registry)}; crosswalk written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
