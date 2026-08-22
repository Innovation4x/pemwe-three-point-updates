# Supplementary figure, table and Source Data package

This directory contains the retained Supplementary figures, numbered tables,
Source Data and deterministic generators. Supplementary Information prose,
references, shared manuscript TeX and compiled manuscript PDFs are
intentionally outside the public code-and-data release.

## Retained contents

- `tables/Supplementary_Table_*.tex`: numbered Tables S1A, S1B and S2--S17;
- `figures/`: Supplementary Figs. S1--S6 as PDF/SVG/PNG, with manifests;
- `source_data/`: plotted values, provenance masters and display CSVs;
- `captions_si.md`: standalone Figure interpretation-boundary registry;
- `scripts/`: deterministic provenance, table and Figure builders; and
- CSV registries and cross-walks linking display items to numerical masters.

`tables/SI_contents.tex` is not distributed because it was a navigation and
page-reference fragment of the excluded SI document rather than a scientific
table. Tables S16 and S17 are retained authored table fragments; the SI prose
from which they were prepared is not bundled.

## Build

From the package root:

```powershell
python build_from_derived.py
```

The canonical Figure command generates S1, S2 and S5 through the shared
module, then dispatches the dedicated final generators for S3, S4 and S6.
Each Figure bundle contains PDF/SVG/PNG artwork, Source Data and a hash-bound
manifest. S1 interpretation boundaries are checked against
`captions_si.md`, so Figure generation does not depend on excluded SI prose.

The table builder regenerates the numerical Tables S1A--S15 and validates the
retained S16/S17 fragments. It does not create an SI document or contents
page.

## Scientific contracts

Main Fig. 3 fixed-support evidence, Extended Data Fig. 6
changing-complement sensitivity and Extended Data Fig. 7 mixed-pool
placement evidence remain separate analyses. The 23 analysed sources carry
DOI/licence/full SHA-256 provenance in Table S1A. Five additional candidates
are excluded from every analytical population and carry no result values in
Table S1B. Descriptive resampling intervals are not population confidence
intervals, and timing outputs do not establish elapsed-time savings.
