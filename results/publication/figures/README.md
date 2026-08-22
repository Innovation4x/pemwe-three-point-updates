# Scientific Reports figure package

This directory contains reproducible Main and Extended Data artwork. The
official 12-figure roster comprises five Main Figures and seven Extended Data
Figures. Numerical values are read from registered analysis outputs; figure
generation does not alter upstream results.

## Build and verify

Run these commands from the repository root:

```powershell
python results/publication/figures/scripts/build_all_figures.py --check-only
python results/publication/figures/scripts/build_all_figures.py
python results/publication/figures/scripts/verify_figures.py --check-determinism
```

The builder invokes exactly the stems listed by the verifier. `--input-root`
selects the registered panel-CSV directory. Reader-facing Extended Data
Figure 6 resolves its conditioning-analysis inputs from `results/`; this
location can be changed with `--conditioning-input-root`. Figure captions
are maintained in `captions_v2.md`.

## Artwork and provenance contract

- Every canvas is 183 mm wide and at most 170 mm high.
- Nominal text is at least 5 pt at final size; panel labels are 8 pt bold.
  Mathematical subscripts and superscripts are recorded separately by the SVG
  typography check.
- Every official figure provides editable SVG, vector PDF and 600-dpi PNG
  files.
- SVG masters contain editable text and no embedded raster `<image>` nodes.
- PDF fonts are embedded, Type 3 fonts are rejected and vector masters contain
  no raster image objects.
- Every figure has an exact Source Data CSV and a SHA-256 manifest binding its
  generator, shared helper, upstream inputs, outputs and any imported
  implementation-dependency file.
- Package verification checks scientific sentinels, dimensions, resolution,
  typography, source-data identity, dependency hashes, caption structure and
  deterministic regeneration.
- All 12 official figures are regeneration sentinels; two complete builds must
  rewrite every manifest, Source Data file and artwork output and produce
  identical hashes.

## Official figure inventory and evidence boundaries

- Main Figure 1: source–target mismatch, anchor span and algebraic
  admissibility. No adapted prediction or unsupported placement ordering is
  introduced. A free three-coefficient update is inadmissible at \(K=2\), and
  target measurements alone do not validate prediction beyond their observed
  span.
- Main Figure 2: exact anodic Tafel-reduced physical null, fitted-state near-null,
  conditional OEDI practical rank and voltage-scale sensitivity. The textbook
  joint-constraint home-curve comparison is reported separately in
  Supplementary Note 11 with dedicated machine-readable Source Data.
- Main Figure 3: fixed-support prediction-variance analysis on complementary
  folds.
  The display contains 1,124 exhaustive \(K=3\) candidate designs from 22
  eligible curves, 17 configuration groups and three sources. Candidates
  within each curve–fold share one fixed audit set; prediction sets are not
  shared across folds or curves. Candidate rows and folds are not treated as
  independent inference units, and no exact-minimum, causal or prospective
  placement claim is made.
- Main Figure 4: paired configuration accuracy, ordered paired differences
  and source-balanced effects. Marginal medians and maxima remain distinct
  from the paired-mean statistic; deletion diagnostics are shown in Extended
  Data Figure 4.
- Main Figure 5: four-panel external operating-scope and bounded-consequence
  display. It covers
  temperature–pressure support, a retrospective same-contract external
  comparison, metadata/evaluability boundaries for 12 curve records and a
  paired dense-versus-three-anchor static-to-dynamic calculation for four
  channels on one shared laboratory rig/profile.
  The three-source-fit external ridge calculation with full-range anchors is a
  distinct estimand retained in the Extended Data cross-walk.
- ED Figure 1: evidence-tiered regime summaries and attrition. Structural
  inadmissibility is kept separate from data attrition.
- ED Figure 2: matched OEDI forced-\(\alpha_a\) local sensitivity and
  voltage-scale re-thresholding. The forced values hold all other coordinates
  fixed and are not constrained refits; practical-rank conclusions remain
  conditional on the observed current window and declared metric.
  Current-window and alternative-metric sensitivity were not evaluated in the
  matched analysis. A separate 20-configuration/4-source parameter-scale audit
  is retained as Source Data context and is not evidence of OEDI metric
  robustness.
- ED Figure 3: fixed-manifest nested-\(K\) summaries and an isolated
  minimum-norm \(K=2\) diagnostic that is not represented as a free
  \(K=2\) fit.
- ED Figure 4: configuration-group deletion, source leave-one-out and
  conservative shared-provenance-block deletion, with their relation stated
  explicitly. The UCT--Charles physical-facility relation remains unresolved;
  laboratory leave-one-out is not estimated.
- ED Figure 5: external estimand cross-walk, anchor-window sensitivity and
  hardware, pressure and geometry metadata boundaries. External outcomes are
  source-disjoint but inspected and support descriptive claims only.
- ED Figure 6: changing-complement sensitivity. The 184
  random-\(K=3\) anchor–complement assignments are descriptive at split level;
  hierarchy-aware summaries collapse complementary designs and replicate
  curves before configuration groups are weighted equally. Association and
  condition number are not causal failure thresholds.
- ED Figure 7: mixed-regime admissibility and K-specific placement evidence.
  The algebraic map and five common-interpolation-support contrasts span mixed
  registered tiers. \(K\)-specific points are independent contrasts rather
  than trajectories and do not constitute a population-level placement test.

`manifests/verification_report.json` records the official roster and package
checks. Caption contracts are validated against the standalone
`captions_v2.md` registry and do not require the excluded manuscript or
Supplementary Information sources.
