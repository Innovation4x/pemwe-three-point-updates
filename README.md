# Code and derived-data release package

This package accompanies **“Designing identifiable three-point updates for
PEM water-electrolyser polarization models.”** It contains analysis code,
frozen analysis masters, figure and table generators, Source Data, generated
figures/tables and provenance records needed to audit the reported results
and rebuild the retained publication artefacts.

The article and Supplementary Information manuscript sources and their
compiled PDF are intentionally not distributed in this code-and-data
package. Numbered Main, Extended Data and Supplementary table fragments are
retained, together with all figure bundles and their numerical Source Data.

## Raw-data policy

No original source dataset, publisher workbook or repository archive generated
or maintained by external institutions and researchers and used in our analyses
is bundled. Raw inputs are intentionally represented only by persistent links,
upstream filenames, versions, licences, byte counts and SHA-256 checksums:

- `data/raw/RAW_DATA_LINKS.csv`: one reader-facing row per source;
- `data/raw/RAW_DATA_PROVENANCE.csv`: file-level provenance ledger.

Obtain any raw input directly from its custodian and comply with the upstream
terms. `THIRD_PARTY_NOTICES.md` records the relevant rights boundaries. The
package must not be interpreted as redistributing or relicensing upstream
material.

## Included secondary data

- `analysis/`: frozen registries, analysis masters, numerical table masters
  and panel-level inputs;
- `results/*.csv` and `results/*.json`: derived numerical results supporting
  the analyses;
- `results/publication/figures/source_data/`: Source Data for five Main and seven
  Extended Data figures;
- `results/publication/tables/`: numerical and typeset Main/Extended Data tables;
- `results/publication/supplementary/source_data/`: SI figure, table and Note 11
  Source Data;
- `results/publication/supplementary/tables/`: numbered Supplementary table
  fragments retained independently of the excluded SI manuscript;
- `results/publication/endpoint/` and `experiments/t23/`: bounded operational
  analysis outputs and the fixed-support one-shot protocol record.

## Rebuild from the included derived data

The validated environment was Python 3.13.5 with the versions in
`requirements-build.txt` and Poppler command-line tools.

```powershell
python -m pip install -r requirements-build.txt
python build_from_derived.py
```

The command regenerates Main/Extended Data figures and tables, SI Figures
S1--S5, and SI tables; validates the supplied SI Figure S6 bundle; compiles
the numerical and graphical contracts; refreshes the release checksums; and
runs the public-package audit. Use `python build_from_derived.py --check-only`
for a non-writing contract check. No manuscript or SI document compilation is
performed because those sources and PDFs are outside this release.

Supplementary Figure S6 is the deliberate raw-data boundary. Its published
PDF/SVG/PNG, Source Data and numerical masters are included and hash-checked,
but recreating its 1-Hz trace from first principles requires the NREL MC250
raw record identified in `data/raw/RAW_DATA_LINKS.csv`. The default rebuild therefore
does not fetch or bundle that record.

## Optional full numerical reanalysis

Selected scientific-analysis implementations are in `src/calibration/`, with
the prospective T23 implementation in `experiments/t23/`. Install
`requirements-analysis.txt` and place downloaded upstream inputs at the
relative locations declared in the provenance ledger before running those
raw-to-derived entry points. Hardware-specific PyTorch installation may
require the platform command supplied by PyTorch rather than a generic wheel.

The release build never downloads data and never treats absence of raw files
as failure. Frozen derived masters are the input contract for publication
artefact regeneration.

## Integrity and archive hygiene

```powershell
python verify_public_package.py
```

The audit verifies the source rosters and raw-link schema, rejects raw binary
formats, caches, auxiliary build files, local absolute paths and common secret
patterns, and validates every bundled file against `FILE_MANIFEST.csv` and
`SHA256SUMS.txt`. `create_release_manifest.py` refreshes these two inventories
after an authorized change.

The root `.gitattributes` file deliberately disables Git end-of-line
conversion because the inventories bind the exact distributed bytes. The
audit and manifest generator ignore repository implementation metadata
(`.git`, `.hg` and `.svn`) while continuing to reject bundled caches, virtual
environments and IDE metadata.

## Licensing and citation

Author-created Python code is licensed under the PolyForm Noncommercial
License 1.0.0 (`LICENSE-CODE.txt`). To the extent that the authors hold the
relevant rights, author-created secondary and derived data are licensed under
CC BY-NC 4.0 (`LICENSE-DATA.txt`). Exact file scopes, manuscript/publication
artefact exclusions and the precedence of upstream terms are stated in
`LICENSES.md` and `THIRD_PARTY_NOTICES.md`. Commercial-use enquiries are
described in `COMMERCIAL_USE.md`. Citation metadata are provided in
`CITATION.cff`.

## Citation

If you use this code or derived-data package, please cite:

```bibtex
@unpublished{kim2026pemwe,
  author = {Kim, Yong-Woon and Park, Sungtae and Byun, Yung-Cheol},
  title  = {Designing identifiable three-point updates for PEM water-electrolyser polarization models},
  note   = {Manuscript under peer review at Scientific Reports},
  year   = {2026}
}
```
