# Scientific Reports table package

This directory separates compact manuscript tables from full numerical
ledgers. CSV files preserve the reported precision. Short display tables also
have editable LaTeX fragments; fixed wrapping widths retain legible type
without rasterization or global scaling.

Build and verify from the repository root:

```powershell
python results/publication/tables/scripts/build_tables_v2.py
python results/publication/tables/scripts/build_tables_v2.py --verify-only
```

Evidence boundaries:

- Main Table 1 states algebraic admissibility and makes no performance
  inference.
- Main Table 2 reports the canonical three-anchor comparison. Its
  complete-enumeration sign-flip calculation is conditional on hypothetical
  group-level sign invariance, is not exact inference and does not establish an
  inferential ranking between the two adapted estimators.
- ED Tables 5 and 6 retain external-source metadata, estimands and prediction
  windows. The datasets are source-disjoint but outcome-inspected, so the
  comparisons are descriptive.
- Full source, source-deletion, laboratory-deletion and nested-\(K\) ledgers
  remain machine-readable Source Data; compact display files carry the
  corresponding reader-facing summaries.

`manifests/tables_v2_manifest.json` binds the generator, inputs and outputs by
SHA-256 and records CSV row counts. `--verify-only` also checks the central
numerical sentinels and deterministic source-table transformations.
