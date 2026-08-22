"""Regenerate the analysed-source provenance ledger (Supplementary Table S1A)
and the excluded-candidate ledger (Supplementary Table S1B).

Contract:
  * S1A covers the complete analysed 23-source set of the unit-hierarchy
    registry (prewrite_gate/tables/SI_table_S2_hierarchy.csv) -- one file-level
    row per archived raw/curated file, with dataset DOI/URL, licence, evidence
    tier, use status, provenance class, full SHA-256, byte size and lineage.
  * The legacy indirection "doi_license = verified in manuscript dataset ledger"
    and the contradictory `sha256_16` field name are retired: every digest below
    is a full 64-hex SHA-256 computed at build time from the archived file.
  * S1B keeps the five excluded candidates strictly separate from the analysed
    set; missing DOI/licence entries are declared missing, never invented, and
    any locally completed one-way result is hash-registered but its performance
    values are not read into or displayed by the manuscript.
  * The S1A source-id set is asserted equal to the 23 analysed sources of the
    S2 hierarchy; any drift fails the build.

Outputs (all under supplementary/source_data/):
  SI_Table_S1A_provenance_master.csv   file-level analysed-source ledger
  SI_Table_S1B_excluded_master.csv     excluded-candidate ledger
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SUPP = HERE.parent
ROOT = SUPP.parents[2]
GATE = ROOT / "results" / "publication" / "prewrite_gate"
DATA = ROOT / "data"
OUT = SUPP / "source_data"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate_digest(paths: list[Path]) -> tuple[str, int]:
    """SHA-256 over 'name:sha256\n' lines sorted by file name (method is
    declared in the table caption); returns (digest, total_bytes)."""
    lines = []
    total = 0
    for p in sorted(paths, key=lambda q: q.name.lower()):
        lines.append(f"{p.name}:{sha256_file(p)}\n")
        total += p.stat().st_size
    agg = hashlib.sha256("".join(lines).encode("ascii")).hexdigest()
    return agg, total


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def digitized_meta(json_name: str) -> dict:
    d = json.loads((DATA / "external" / json_name).read_text(encoding="utf-8"))
    src = d.get("source", {})
    return {
        "citation": src.get("citation", ""),
        "doi": src.get("doi", ""),
        "licence": src.get("open_access", "publisher copyright (figure-digitized audit only)"),
    }


# ---------------------------------------------------------------- S1A registry
# DOI / licence identifiers verified against the repository records archived in
# each dataset directory (zenodo_*_metadata.json, figshare_*_metadata.json,
# MANIFEST.md), the digitized-source JSON provenance blocks and the manuscript
# dataset ledger; licence strings are the repository-stated terms.
SOURCES: list[dict] = [
    dict(
        source_id="OEDI_8567",
        title=("Mauger et al. roll-to-roll-coated iridium oxide electrolyzer "
               "catalyst-layer dataset "
               "(NLR Data Catalog submission 303; legacy OEDI submission 8567)"),
        doi_or_url="doi:10.7799/3003929",
        licence="OEDI repository data-use notice",
        provenance_class="measured (repository numeric)",
        use_status="primary development benchmark; source-model calibration",
        files=[("primary", DATA / "experimental" / "oedi_8567" / "BOT_Data.xlsx")],
        lineage="OEDI submission 8567 workbook -> calibration loader "
                "(src/calibration/loso_test.py) -> benchmark-analysis inputs",
    ),
    dict(
        source_id="UCT_Prague_2024",
        title="WSe2-family cathode PEM polarization (UCT Prague, Zenodo 13889802)",
        doi_or_url="doi:10.5281/zenodo.13889802",
        licence="CC BY 4.0",
        provenance_class="measured (repository numeric)",
        use_status="primary development benchmark; cross-source target",
        files=[("curated", DATA / "external" / "uct_prague_wse2_polarization.json")],
        extra_dir=("upstream", DATA / "external" / "uct_prague_wse2"),
        lineage="Zenodo 13889802 archive -> curated polarization JSON -> "
                "calibration loader -> benchmark-analysis inputs",
    ),
    dict(
        source_id="CharlesU_2024",
        title="Ti-supported Ir catalyst PEM polarization (Charles Univ., Zenodo 14545132)",
        doi_or_url="doi:10.5281/zenodo.14545132",
        licence="CC BY 4.0",
        provenance_class="measured (repository numeric)",
        use_status="primary development benchmark; cross-source target",
        files=[("curated", DATA / "external" / "charlesu_ti_iro2_polarization.json")],
        extra_dir=("upstream", DATA / "external" / "zenodo_14545131_ti_iro2"),
        lineage="Zenodo 14545132 (version DOI) EC-Lab records -> curated "
                "polarization JSON -> calibration loader -> benchmark-analysis inputs",
    ),
    dict(
        source_id="NREL_MC250",
        title="MW-scale ARIES electrolysis stack characterization, simulated wind (OEDI 10.7799/3007835)",
        doi_or_url="doi:10.7799/3007835",
        licence="National Laboratory of the Rockies data-use notice",
        provenance_class="measured (stack telemetry; geometry-assumed per-cell target)",
        use_status="T2 cross-condition stack sensitivity; timing record",
        files=[
            ("curated", DATA / "external" / "nrel_aries_mc250_polarization.json"),
            ("upstream", DATA / "external" / "aries_nrel_mc250" / "characterization_200.csv"),
            ("upstream", DATA / "external" / "aries_nrel_mc250" / "electrolyzer_metadata.xlsx"),
        ],
        lineage="Repository 1-Hz stack telemetry + metadata workbook -> curated "
                "per-cell polarization JSON (N_cells=200, A_cell=1500 cm2 assumed) "
                "-> transfer/timing audits",
    ),
    dict(
        source_id="Brundiers_LUH_2025",
        title="High-pressure (30 bar) PEM polarization/degradation (Leibniz Univ. Hannover, Zenodo 19361280)",
        doi_or_url="doi:10.5281/zenodo.19361280",
        licence="CC BY 4.0",
        provenance_class="measured (repository numeric)",
        use_status="T3 external descriptive boundary (post-selection)",
        files=[
            ("curated", DATA / "external" / "brundiers_hannover_pemwe_30bar" / "brundiers_polarization.json"),
            ("upstream", DATA / "external" / "brundiers_hannover_pemwe_30bar" / "pem_water_electrolysis_degradation_data.zip"),
        ],
        lineage="Zenodo 19361280 raw archive -> 17-step BoT DC extraction "
                "(extract_polarization.py; MANIFEST.md) -> curated polarization JSON",
    ),
    dict(
        source_id="Krammer_AIT_2026",
        title=("Analysed PEM polarization records extracted from the Krammer "
               "sputtered-RuO2 dataset (tests at 50 °C; Zenodo 18851479)"),
        doi_or_url="doi:10.5281/zenodo.18851479",
        licence="CC BY 4.0",
        provenance_class="measured (repository numeric; ChemRxiv preprint conditions)",
        use_status="T3 external descriptive boundary (post-selection)",
        files=[
            ("curated", DATA / "external" / "krammer_2026_ruo2_pemwe_zenodo_18851479" / "krammer_polarization.json"),
            ("upstream", DATA / "external" / "krammer_2026_ruo2_pemwe_zenodo_18851479" / "electrolyzer_tests.zip"),
        ],
        lineage="Zenodo 18851479 raw archive -> standardized polarization CSVs "
                "(unit and label corrections recorded in "
                "polcurve_standardized_metadata.json) -> curated polarization JSON",
    ),
    dict(
        source_id="Tan_NatComm_2025",
        title=("Analysed PEM polarization records for fresh and oxidized "
               "titanium flow-field plates, extracted from the associated "
               "figshare Source Data (record 30006256)"),
        doi_or_url="doi:10.6084/m9.figshare.30006256.v1",
        licence="CC BY 4.0 (dataset record)",
        provenance_class="measured (publisher Source Data numeric)",
        use_status="T3 external descriptive boundary (post-selection)",
        files=[
            ("curated", DATA / "external" / "tan_2025_deflagration_figshare_30006256" / "tan_sfig6a_polarization.json"),
            ("upstream", DATA / "external" / "tan_2025_deflagration_figshare_30006256" / "Source_Data.xlsx"),
        ],
        lineage="figshare Source Data workbook (sheet S.fig6a; bit-identical "
                "420/420 extraction check) -> curated polarization JSON",
    ),
    dict(
        source_id="FZJ_wind",
        title="Laboratory electrolyser records under a semi-synthetic "
              "wind-derived dynamic profile (Juelich DATA PYGQTO)",
        doi_or_url="doi:10.26165/JUELICH-DATA/PYGQTO",
        licence="CC BY 4.0",
        provenance_class="measured laboratory dynamic-profile and static "
                         "polarization records",
        use_status="T4 laboratory-profile PEM stratum; T4b laboratory-profile "
                   "AWE record (excluded from PEM pools)",
        files=[
            ("primary", DATA / "external_realworld_wind" / "PEM_recorded_data.csv"),
            ("primary", DATA / "external_realworld_wind" / "AWE_recorded_curves.csv"),
        ],
        lineage="Juelich DATA laboratory records under a semi-synthetic "
                "wind-derived profile -> static and dynamic analyses "
                "(src/calibration/fzj_bounded_application.py; legacy binned "
                "descriptive curves from src/calibration/verify_realworld_wind.py)",
    ),
    # ------------------------------------------------- digitized PEM (T6, SI-only)
    dict(
        source_id="Bernt_2018",
        digitized_json="bernt_2018_polarization.json",
        title="Bernt, Siebel & Gasteiger 2018 PEM voltage-loss curves (figure-digitized)",
        provenance_class="figure-digitized (WebPlotDigitizer; overlay-audited)",
        use_status="T6 digitized descriptive boundary cohort",
        files=[("curated", DATA / "external" / "bernt_2018_polarization.json")],
        lineage="Published figures -> manual digitization with overlay/repeatability "
                "audit (provenance block inside the JSON) -> digitized cohort",
    ),
    dict(
        source_id="Bernt_2020",
        digitized_json="bernt_2020_polarization.json",
        title="Bernt et al. 2020 high-pressure PEM curves (figure-digitized)",
        provenance_class="figure-digitized (WebPlotDigitizer; overlay-audited)",
        use_status="T6 digitized descriptive boundary cohort",
        files=[("curated", DATA / "external" / "bernt_2020_polarization.json")],
        lineage="Published figures -> manual digitization with overlay/repeatability "
                "audit (provenance block inside the JSON) -> digitized cohort",
    ),
    dict(
        source_id="Klose_2020",
        digitized_json="klose_2020_polarization.json",
        title="Klose et al. 2020 hydrocarbon-MEA PEM curves (figure-digitized)",
        provenance_class="figure-digitized (WebPlotDigitizer; overlay-audited)",
        use_status="T6 digitized descriptive boundary cohort",
        files=[("curated", DATA / "external" / "klose_2020_polarization.json")],
        lineage="Published Fig. 3a -> manual digitization with anchor checks "
                "(provenance block inside the JSON) -> digitized cohort",
    ),
    dict(
        source_id="Martin_2022",
        digitized_json="martin_2022_polarization.json",
        title="Martin et al. 2022 compression/crossover PEM curves (figure-digitized)",
        provenance_class="figure-digitized (WebPlotDigitizer)",
        use_status="T6 digitized descriptive boundary cohort",
        files=[("curated", DATA / "external" / "martin_2022_polarization.json")],
        lineage="Published figures -> manual digitization (provenance block inside "
                "the JSON) -> digitized cohort",
    ),
    dict(
        source_id="Parimuha_2025",
        digitized_json="parimuha_2025_polarization.json",
        title="Parimuha et al. 2025 benchmarking PEM curve (figure-digitized)",
        provenance_class="figure-digitized (WebPlotDigitizer; QA-chain audited)",
        use_status="T6 digitized descriptive boundary cohort",
        files=[("curated", DATA / "external" / "parimuha_2025_polarization.json")],
        lineage="Published Fig. 6a (Lab 1/NREL FuGeMEA) -> manual digitization with "
                "QA chain (provenance block inside the JSON) -> digitized cohort",
    ),
    dict(
        source_id="Hancke_IFE_2021",
        title=("High-pressure PEM stack polarization curves digitized from "
               "the Hancke et al. conference paper (Zenodo 5141109)"),
        doi_or_url="doi:10.5281/zenodo.5141109",
        licence="CC BY 4.0 (repository record); curves digitized from the published figure",
        provenance_class="figure-digitized (from the published figure of the archived study)",
        use_status="T6 digitized high-pressure descriptive boundary cohort",
        files=[("curated", DATA / "external" / "hancke_2021_high_pressure_pemwe_zenodo_5141109" / "figure6_digitized_polarization_curves.csv")],
        lineage="Published high-pressure stack figure -> digitized curve CSV "
                "-> descriptive boundary cohort",
    ),
    # ------------------------------------------------- PEMFC methodology cohorts (T6)
    dict(
        source_id="UBFC_PHM2014",
        title="IEEE PHM 2014 fuel-cell ageing polarization (UBFC/FCLAB)",
        doi_or_url="doi:10.25666/dataubfc-2021-07-19",
        licence="CC BY-NC-SA 3.0",
        provenance_class="measured (repository numeric; PEMFC)",
        use_status="T6 fuel-cell methodological boundary cohort",
        files=[("upstream", DATA / "external_l5_validation" / "ubfc_phm2014_FC1_FC2_Excel.zip")],
        extra_glob=("curated", DATA / "external_l5_validation" / "ubfc_extracted", "**/FC*_Pola_T000.xlsx"),
        lineage="UBFC archive -> extracted FC1/FC2 BoL polarization workbooks -> "
                "fuel-cell cohort loader",
    ),
    dict(
        source_id="schneider_2024_figshare_25450177",
        title="PEMFC cathode-degradation population records (figshare 25450177)",
        doi_or_url="doi:10.6084/m9.figshare.25450177",
        licence="CC BY 4.0",
        provenance_class="measured (repository numeric; PEMFC population)",
        use_status=("T6 fuel-cell population boundary cohort "
                    "(5 bit-identical pairs deduplicated)"),
        files=[],
        extra_glob=("primary", DATA / "external_l5_validation" / "schneider_figshare_25450177", "Cell_*.zip"),
        lineage="42 released Cell_*.zip archives -> BoL RH100 IV records; 5 "
                "bit-identical members deduplicated at load (SHA-256) -> 37 unique records",
    ),
    # ------------------------------------------------- alkaline supporting pool (T5)
    dict(
        source_id="wan_2022_oriented_intergrowth_awe",
        title="Wan et al. 2022 AWE Source Data (Nat. Commun. 13, 7956)",
        doi_or_url="doi:10.1038/s41467-022-35603-9",
        licence="CC BY 4.0",
        provenance_class="measured (publisher Source Data numeric)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[("curated", DATA / "external_ael" / "polarization" / "ael_public_extra_normalized_curves.csv")],
        shared_file_note="rows source_id=wan_2022_oriented_intergrowth_awe of the shared normalized CSV",
        lineage="Publisher Source Data workbook (sheet names match curve_id) -> "
                "shared normalized curve CSV -> broad-pool loader",
    ),
    dict(
        source_id="you_2025_pmcm_industrial_awe",
        title="You et al. 2025 industrial AWE Source Data (Nat. Commun. 16)",
        doi_or_url="doi:10.1038/s41467-025-60985-x",
        licence="CC BY-NC-ND 4.0",
        provenance_class="measured (publisher Source Data numeric)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[("curated", DATA / "external_ael" / "polarization" / "ael_public_extra_normalized_curves.csv")],
        shared_file_note="rows source_id=you_2025_pmcm_industrial_awe of the shared normalized CSV",
        lineage="Publisher Source Data workbook -> shared normalized curve CSV -> "
                "broad-pool loader",
    ),
    dict(
        source_id="zuo_2023_ru_cu_ael",
        title="Zuo et al. 2023 Ru@Cu AEL Source Data (Nat. Commun. 14)",
        doi_or_url="doi:10.1038/s41467-023-40319-5",
        licence="CC BY 4.0",
        provenance_class="measured (publisher Source Data numeric)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[("curated", DATA / "external_ael" / "polarization" / "ael_public_extra_normalized_curves.csv")],
        shared_file_note="rows source_id=zuo_2023_ru_cu_ael of the shared normalized CSV",
        lineage="Publisher Source Data workbook -> shared normalized curve CSV -> "
                "broad-pool loader",
    ),
    dict(
        source_id="hodges_2022_capillary_fed_alkaline",
        title="Hodges et al. 2022 capillary-fed alkaline Source Data (Nat. Commun. 13)",
        doi_or_url="doi:10.1038/s41467-022-28953-x",
        licence="CC BY 4.0",
        provenance_class="measured (publisher Source Data numeric)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[
            ("curated", DATA / "external_ael" / "polarization" / "ael_public_extra_normalized_curves.csv"),
            ("upstream", DATA / "external_ael" / "nature_source_xlsx" / "hodges_2022_capillary_fed_alkaline_source_data.xlsx"),
        ],
        shared_file_note="rows source_id=hodges_2022_capillary_fed_alkaline of the shared normalized CSV",
        lineage="Publisher Source Data workbook -> shared normalized curve CSV -> "
                "broad-pool loader",
    ),
    dict(
        source_id="xia_2023",
        title="Xia et al. 2023 renewable-AWE supplementary dataset (Commun. Eng. 2, 22)",
        doi_or_url="doi:10.1038/s44172-023-00070-7",
        licence="CC BY 4.0",
        provenance_class="measured (publisher supplementary dataset numeric)",
        use_status="T5 broad alkaline supporting pool (commercial 48-cell stack records)",
        files=[
            ("curated", DATA / "external_ael" / "measured_alkaline" / "xia.csv"),
            ("upstream", DATA / "external_ael" / "nature_source_xlsx" / "xia_2023_res_awe_supplementary_dataset1.xlsx"),
        ],
        lineage="Publisher supplementary dataset workbook -> curated alkaline CSV -> "
                "broad-pool loader",
    ),
    dict(
        source_id="mendeley_raney_ni_tthzg5wf2f",
        title="Raney-Ni electrode stack polarization (Mendeley Data tthzg5wf2f)",
        doi_or_url="doi:10.17632/tthzg5wf2f.1",
        licence="CC BY-SA 4.0",
        provenance_class="measured (repository numeric)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[("curated", DATA / "external_ael" / "polarization" / "ael_public_normalized_curves.csv")],
        shared_file_note="rows source_id=mendeley_raney_ni_tthzg5wf2f of the shared normalized CSV",
        lineage="Mendeley Data record -> shared normalized curve CSV -> broad-pool loader",
    ),
    dict(
        source_id="ppuranen_electrolyzer_modelling_toolbox",
        title="Alkaline-electrolyser modelling-toolbox measurement set (P. Puranen; GitHub)",
        doi_or_url="https://github.com/pvpuranen/Electrolyzer_modelling (no DOI); companion article doi:10.1016/j.ijhydene.2022.07.085",
        licence="repository terms as posted (no licence file archived); numeric values used for supporting audit only",
        provenance_class="measured (repository numeric; toolbox data)",
        use_status="T5 broad alkaline supporting pool (fixed-source-model analysis)",
        files=[("curated", DATA / "external_ael" / "polarization" / "ael_public_normalized_curves.csv")],
        shared_file_note="rows source_id=ppuranen_electrolyzer_modelling_toolbox of the shared normalized CSV",
        lineage="Toolbox AlkaliData.mat -> shared normalized curve CSV -> broad-pool loader",
    ),
]


def build_s1a(hierarchy: pd.DataFrame) -> pd.DataFrame:
    per_source = hierarchy.groupby("source_id").agg(
        n_curves=("curve_uid", "count"),
        n_groups=("curve_group", "nunique"),
        tiers=("evidence_tier", lambda s: "+".join(sorted(set(s)))),
    )
    rows = []
    for spec in SOURCES:
        sid = spec["source_id"]
        if sid in {"Bernt_2018", "Bernt_2020", "Klose_2020", "Martin_2022", "Parimuha_2025"}:
            meta = digitized_meta(spec["digitized_json"])
            doi = f"doi:{meta['doi']} (source publication; curves digitized)"
            licence = (f"source article {meta['licence']}; digitized values "
                       "used only for descriptive boundary analysis")
        else:
            doi = spec["doi_or_url"]
            licence = spec["licence"]
        stats = per_source.loc[sid]
        file_entries: list[tuple[str, Path]] = list(spec.get("files", []))
        if "extra_dir" in spec:
            role, d = spec["extra_dir"]
            if d.is_dir():
                members = [p for p in sorted(d.rglob("*")) if p.is_file()]
                if members:
                    agg, total = aggregate_digest(members)
                    rows.append(dict(
                        source_id=sid, dataset_title=spec["title"], doi_or_url=doi,
                        licence=licence, evidence_tier=stats["tiers"],
                        use_status=spec["use_status"],
                        provenance_class=spec["provenance_class"],
                        file_role=f"{role}-aggregate ({len(members)} files)",
                        file_path=rel(d) + "/", sha256=agg, bytes=total,
                        n_curves=int(stats["n_curves"]), n_groups=int(stats["n_groups"]),
                        lineage=spec["lineage"],
                        note="aggregate digest: sha256 over sorted 'name:sha256' lines",
                    ))
        if "extra_glob" in spec:
            role, d, pattern = spec["extra_glob"]
            members = sorted(d.glob(pattern))
            if not members:
                raise AssertionError(f"{sid}: no files match {pattern} under {d}")
            agg, total = aggregate_digest(members)
            rows.append(dict(
                source_id=sid, dataset_title=spec["title"], doi_or_url=doi,
                licence=licence, evidence_tier=stats["tiers"],
                use_status=spec["use_status"], provenance_class=spec["provenance_class"],
                file_role=f"{role}-aggregate ({len(members)} files)",
                file_path=rel(d) + "/" + pattern, sha256=agg, bytes=total,
                n_curves=int(stats["n_curves"]), n_groups=int(stats["n_groups"]),
                lineage=spec["lineage"],
                note="aggregate digest: sha256 over sorted 'name:sha256' lines",
            ))
        for role, path in file_entries:
            if not path.is_file():
                raise AssertionError(f"{sid}: missing archived file {path}")
            rows.append(dict(
                source_id=sid, dataset_title=spec["title"], doi_or_url=doi,
                licence=licence, evidence_tier=stats["tiers"],
                use_status=spec["use_status"], provenance_class=spec["provenance_class"],
                file_role=role, file_path=rel(path),
                sha256=sha256_file(path), bytes=path.stat().st_size,
                n_curves=int(stats["n_curves"]), n_groups=int(stats["n_groups"]),
                lineage=spec["lineage"],
                note=spec.get("shared_file_note", ""),
            ))
    return pd.DataFrame(rows)


EXCLUDED_FILES = {
    "Huang2025_CoOOH": [
        ROOT / "experiments" / "to_hybrid_ne" / "new_validation" / "huang2025_ood" / "Huang2025_CoOOH_SourceData.xlsx",
    ],
    "Mendeley_93jz2rgy4d": [
        ROOT / "experiments" / "to_hybrid_ne" / "new_validation" / "93jz2rgy4d-1",
    ],
    "3Dprinted_longterm": [
        ROOT / "experiments" / "to_hybrid_ne" / "new_validation" / "to_residual_confirmation" / "acquisition_prelock" / "official_inputs_v2" / "Data_3DprintedElectrodes_Longterm.zip",
    ],
    "FEKKSS_100kW_stack": [
        ROOT / "experiments" / "to_hybrid_ne" / "new_validation" / "fekkss_stack_confirmation_20260714" / "runs" / "prepared" / "PRIMARY_SOURCE_21987.xlsx",
    ],
    "KIT_twophase_2026": [
        ROOT / "experiments" / "to_hybrid_ne" / "new_validation" / "source_discovery" / "downloads" / "KIT-TWOPHASE-2026" / "40ftt1bc5gdg2cz6_v1.zip",
    ],
}

EXCLUDED_DOI = {
    "Huang2025_CoOOH": (
        "publisher Source Data; article DOI not established from archived metadata",
        "rights statement not identified in archived materials"),
    "Mendeley_93jz2rgy4d": ("doi:10.17632/93jz2rgy4d.1 (archived metadata)",
                            "CC BY 4.0 (archived metadata)"),
    "3Dprinted_longterm": (
        "repository identifier not established from archived materials",
        "rights statement not identified in archived materials"),
    "FEKKSS_100kW_stack": ("doi:10.26165/JUELICH-DATA/FEKKSS (archived metadata)",
                           "CC0 (archived metadata)"),
    "KIT_twophase_2026": (
        "data DOI 10.35097/40ftt1bc5gdg2cz6 (archived metadata)",
        "rights statement not identified in archived materials"),
}

FEKKSS_RESULT = (
    ROOT / "experiments" / "to_hybrid_ne" / "new_validation"
    / "fekkss_stack_confirmation_20260714" / "runs" / "result"
    / "ONE_WAY_RESULT.json"
)
FEKKSS_RECEIPT = (
    ROOT / "experiments" / "to_hybrid_ne" / "new_validation"
    / "fekkss_stack_confirmation_20260714" / "runs" / "result"
    / "COMPLETION_RECEIPT.json"
)
HUANG_RESULT = (
    ROOT / "experiments" / "to_hybrid_ne" / "new_validation"
    / "huang2025_ood" / "huang2025_ood_summary.json"
)
MENDELEY_RESULT = (
    ROOT / "experiments" / "to_hybrid_ne" / "artifacts"
    / "mendeley_untouched_summary.json"
)
KIT_RESULT = (
    ROOT / "experiments" / "to_hybrid_ne" / "new_validation"
    / "locked_external_k5_evaluation" / "locked_external_k5_results.json"
)
THREED_RESULT = (
    ROOT / "experiments" / "to_hybrid_ne" / "new_validation"
    / "to_residual_semantics_corrected_validation_v1" / "results"
    / "primary_result_v1.json"
)
# The status ledger records local-computation history per excluded candidate:
# excluded-from-analysis and never-computed are distinct facts.  An entry with
# only a result_path (no formal completion receipt) records that a local
# evaluation artifact exists; its numeric content is never read here and never
# displayed anywhere.
LOCAL_RESULT_LEDGER = {
    "Huang2025_CoOOH": {
        "result_path": HUANG_RESULT,
        "result_sha256": "5198f1b4e2a170ea8451d2240db61bc828230386256a00d9436568c991b6b7db",
        "receipt_path": None,
        "receipt_sha256": "",
        "receipt_status": "",
    },
    "Mendeley_93jz2rgy4d": {
        "result_path": MENDELEY_RESULT,
        "result_sha256": "f5ba0f3a5231726410367acfc7b32d6a27ac58c4d76c779a610eef72aacdf6ae",
        "receipt_path": None,
        "receipt_sha256": "",
        "receipt_status": "",
    },
    "3Dprinted_longterm": {
        "result_path": THREED_RESULT,
        "result_sha256": "de43bc1e929d9d9741e33f4579fa79c9587355f4d17fcb5989c20622751e18c5",
        "receipt_path": None,
        "receipt_sha256": "",
        "receipt_status": "",
    },
    "FEKKSS_100kW_stack": {
        "result_path": FEKKSS_RESULT,
        "result_sha256": "d14ca4482505562b4785a18ba2e3f738df490c47fe8bd057a3f2c79b6ea5f730",
        "receipt_path": FEKKSS_RECEIPT,
        "receipt_sha256": "727a6a0f0e0977ce748ff7b72d5c039e16d7862955b3ddb760b009c424a985b5",
        "receipt_status": "ONE_WAY_RESPONSE_CONSUMPTION_COMPLETE",
    },
    "KIT_twophase_2026": {
        "result_path": KIT_RESULT,
        "result_sha256": "eef6ae9f3b8bed4eff80a6c6f98abb5caa2cfb539b49f6b616f2126ede5a7e09",
        "receipt_path": None,
        "receipt_sha256": "",
        "receipt_status": "",
    },
}


def redact_excluded_results(text: object) -> str:
    """No excluded candidate may display a performance value in the SI masters.

    Numeric performance clauses inherited from the source inventory are
    replaced with an explicit exclusion marker.
    """
    import re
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
    replacements = {
        "to be confirmed from SI": "not established in archived metadata",
        "declare cell hierarchy first": "physical-cell hierarchy unresolved",
        "ABSENT ->": "not reported; ",
        " -> NO ": "; no ",
        "NEVER raw-data size": "not the raw-data size",
        "1 laboratory cluster": "1 shared-provenance block",
        "SHARED with laboratory semi-synthetic dynamic-profile records -> NOT independent":
            "shared with laboratory dynamic-profile records; not independent",
        "SHARED with field records -> NOT independent":
            "shared with laboratory dynamic-profile records; not independent",
        "NOT an independent stack population":
            "not an independent stack population",
        "to resolve first": "unresolved in archived metadata",
        "to audit": "not established in archived metadata",
    }
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out.replace(
        "(no main-text dependence)",
        "(excluded from all analysed populations)",
    )


def build_s1b() -> pd.DataFrame:
    s5 = pd.read_csv(GATE / "tables" / "SI_table_S5_metadata_claims.csv").set_index("dataset")
    rows = []
    for cand, paths in EXCLUDED_FILES.items():
        doi, licence = EXCLUDED_DOI[cand]
        meta = s5.loc[cand]
        local = LOCAL_RESULT_LEDGER[cand]
        digests = []
        total = 0
        n_files = 0
        for p in paths:
            if p.is_file():
                digests.append(sha256_file(p))
                total += p.stat().st_size
                n_files += 1
            elif p.is_dir():
                members = [q for q in sorted(p.rglob("*")) if q.is_file()]
                agg, sz = aggregate_digest(members)
                digests.append(agg + " (aggregate)")
                total += sz
                n_files += len(members)
        if local is None:
            local_result_status = "no local performance/validation result exists"
            local_result_path = ""
            local_result_sha256 = ""
            completion_receipt_path = ""
            completion_receipt_sha256 = ""
            completion_receipt_status = ""
        else:
            result_path = local["result_path"]
            receipt_path = local["receipt_path"]
            if not result_path.is_file():
                raise AssertionError(f"{cand}: registered local result is missing")
            if sha256_file(result_path) != local["result_sha256"]:
                raise AssertionError(f"{cand}: local result digest drift")
            if receipt_path is not None:
                if not receipt_path.is_file():
                    raise AssertionError(f"{cand}: registered completion receipt is missing")
                if sha256_file(receipt_path) != local["receipt_sha256"]:
                    raise AssertionError(f"{cand}: completion-receipt digest drift")
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if receipt.get("status") != local["receipt_status"]:
                    raise AssertionError(f"{cand}: completion-receipt status drift")
                completion_receipt_path = rel(receipt_path)
                completion_receipt_sha256 = local["receipt_sha256"]
                completion_receipt_status = local["receipt_status"]
            else:
                completion_receipt_path = ""
                completion_receipt_sha256 = ""
                completion_receipt_status = ""
            local_result_status = (
                "local result exists; excluded from all manuscript analyses "
                "and not displayed"
            )
            local_result_path = rel(result_path)
            local_result_sha256 = local["result_sha256"]
        rows.append(dict(
            candidate_id=cand,
            doi_or_url=doi,
            licence=licence,
            archived_path=" ; ".join(rel(p) if p.exists() else str(p) for p in paths),
            sha256_full=" ; ".join(digests) if digests else "MISSING - file not archived",
            bytes=total,
            n_files=n_files,
            hierarchy=redact_excluded_results(meta["hierarchy"]),
            metadata_completeness=redact_excluded_results(meta["metadata_completeness"]),
            candidate_role=redact_excluded_results(meta["main_claim_relevance"]),
            exclusion_status="excluded from all analysed populations",
            result_status=local_result_status,
            local_result_path=local_result_path,
            local_result_sha256=local_result_sha256,
            completion_receipt_path=completion_receipt_path,
            completion_receipt_sha256=completion_receipt_sha256,
            completion_receipt_status=completion_receipt_status,
        ))
    return pd.DataFrame(rows)


def main() -> int:
    hierarchy = pd.read_csv(GATE / "tables" / "SI_table_S2_hierarchy.csv")
    analysed = set(hierarchy["source_id"].unique())

    s1a = build_s1a(hierarchy)
    covered = set(s1a["source_id"].unique())
    if covered != analysed:
        raise AssertionError(
            f"S1A/S2 source-set mismatch: missing={sorted(analysed - covered)}; "
            f"extra={sorted(covered - analysed)}"
        )
    if len(covered) != 23:
        raise AssertionError(f"Expected 23 analysed sources, found {len(covered)}")
    bad = s1a[~s1a["sha256"].str.fullmatch(r"[0-9a-f]{64}")]
    if len(bad):
        raise AssertionError(f"Non-full digests present:\n{bad[['source_id', 'sha256']]}")

    s1b = build_s1b()
    if set(s1b["candidate_id"]) & covered:
        raise AssertionError("Excluded candidate leaked into the analysed S1A set")

    OUT.mkdir(parents=True, exist_ok=True)
    s1a.to_csv(OUT / "SI_Table_S1A_provenance_master.csv", index=False, lineterminator="\n")
    s1b.to_csv(OUT / "SI_Table_S1B_excluded_master.csv", index=False, lineterminator="\n")
    print(f"S1A: {len(s1a)} file rows over {len(covered)} analysed sources "
          f"(set check vs S2 hierarchy PASS)")
    print(
        f"S1B: {len(s1b)} excluded candidates "
        "(separated; no performance values displayed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
