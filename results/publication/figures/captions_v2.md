# Scientific Reports figure captions

These standalone figure captions preserve the analysis units, scoring
supports and claim boundaries associated with the retained artwork. Figure
numbering follows the 12-figure package; manuscript sources are not bundled.

## Main Figure 1 | Measurement span constrains admissible free target-only updates

**a,** Unadapted transfer from source curves to a representative UCT Prague target
polarization curve (11 measured points). The shaded region visualizes the source--target
mismatch; no adapted prediction is drawn. **b,** Three anchors clustered at low current
and three anchors spanning the observed current range on the same target curve. Grey
shading marks currents outside the anchor span, where target data do not establish
extrapolation performance. **c,** Algebraic update map. A free three-coefficient target
update is inadmissible for any two-anchor pair. At \(K=2\), an admissible update
requires an explicit constraint, regularization or a lower-dimensional residual
formulation. Three spanning anchors identify the three reduced regression coefficients
(\(A,B_{\mathrm{eff}},R_{\mathrm{eff}}\)) only when the design matrix has rank three;
they do not resolve those coefficients into their physical decomposition.

## Main Figure 2 | Structural and conditional practical observability

**a,** The displayed perturbation \(\delta
E_{\mathrm{rev}}^{0,\mathrm{eff}}=\varepsilon\),
\(\delta\log_{10}(j_{0,a}/J_{\mathrm{ref}})=\varepsilon/B_a\) is an exact structural
null of the Tafel-reduced model (\(\max|\Delta V|=2.22\times10^{-13}\) mV). The same
Tafel-derived perturbation in the full-asinh model gives only a fitted-state/window
numerical near-null (\(4.44\times10^{-13}\) mV), not a structural identity. Here \(B_a\)
is the anodic per-decade coefficient and \(B_{\mathrm{eff}}=B_a+B_c\). **b,** Third
scaled singular value \(s_3/\sigma_V\) for 12 OEDI curves in seven configuration groups,
using curve-specific fits and group-median aggregation (Methods). The 5 mV scale is a
literature-reported best-case intralaboratory reproducibility reference, not a
noise-floor measurement for these records. Labels report IrO\(_2\) loading in wt%; R80
and R120 are source configuration identifiers. **c,** Exact integer staircase from the
seven group-specific critical scales under the strict criterion \(s_3/\sigma_V>1\). None
is resolved at 5 mV; the transition lies at 0.835--0.960 mV (shaded, dotted bounds).

## Main Figure 3 | Outcome-independent geometry is associated with fixed-support reconstruction error

**a,** Complementary-fold design. Ordered current levels alternate between a
candidate-anchor menu and a fixed held-out evaluation set; roles reverse in the second
fold, and every three-point subset of each candidate menu is evaluated on that fold's
identical held-out evaluation currents. One five-point curve is excluded because its
complementary menus (three and two levels) cannot support comparison of multiple
three-anchor designs. **b,** Fitted-mean amplification \(G_{\mathrm{pred}}\) and
target-only held-out evaluation RMSE for all 1,124 candidates across 22 eligible curves.
Faint marks are individual candidate designs. Source-coloured lines connect descriptive
binwise medians after designs are binned by fractional within-curve
\(G_{\mathrm{pred}}\) rank and then aggregated across curve--fold cells within source;
they are not fitted trajectories. **c,** Paired configuration-group errors for the
lowest-\(G_{\mathrm{pred}}\) quartile, the full candidate menu and the highest quartile.
Replicate curves and complementary folds are collapsed before the 17 groups are weighted
equally. **d,** Configuration-group values obtained by collapsing within-curve Spearman
correlations across folds and replicate curves, grouped by source. Horizontal bars mark
source medians. The group-equal mean is 0.598, its source-stratified group-bootstrap
descriptive interval is 0.530--0.662, and all 17 values are positive. These
retrospective summaries motivate prospective evaluation of lower-\(G_{\mathrm{pred}}\)
candidates for held-out evaluation support.

## Main Figure 4 | Typical performance and observed influential cases

**a,** Paired target-only and ridge-residual RMSE for 18 configuration groups (23 curves
and three sources) on held-out points of the same curve. Marginal group medians are
2.233 and 8.006 mV, respectively; the 114.534-mV target-only value is the largest
observed group error. Two near-coincident OEDI marks are offset slightly for visibility;
the offsets have no quantitative meaning, and their numerical coordinates are unchanged.
The dashed diagonal marks equal RMSE. **b,**
Ordered within-group differences (target-only minus ridge). The paired mean is
\(-9.132\) mV, the descriptive group-resampling interval is \([-19.15,\,3.00]\) mV and
the Holm-adjusted complete-enumeration sign-flip sensitivity value is \(P=0.514\) (under
hypothetical group-level sign invariance; Methods); 14 of 18 groups favour target-only.
The Ir/TiN group is marked as the observed influential case. The dotted horizontal
separator distinguishes the paired-mean summary from the 18 group differences. **c,**
Source-level median paired differences and the source-equal mean of source medians
(\(-11.0\) mV), marked by the dashed vertical line and diamond. In **b** and **c,** thin
solid vertical lines mark zero paired difference; negative values favour target-only.
Deletion diagnostics are shown in Extended Data Figure 4.

## Main Figure 5 | External coverage and bounded dynamic-profile consequence

**a,** Temperature--pressure coverage by evidence tier; bubble area denotes curve
records rather than independent physical units. Krammer, Tan and FZ-J\"ulich are shown
at nominal 1 bar(a), with pressure evidence documented in Supplementary Note 8. **b,**
Retrospective \(K=3\) comparison on same-curve interpolation support. Marks show
marginal source medians, annotations show median within-group paired differences
(target-only minus ridge), and connecting lines are not confidence intervals. The
post-selected external sources provide descriptive boundary checks. **c,** Full-curve
and \(J\geq0.1\) A\,cm\(^{-2}\) window eligibility with pressure and geometry metadata
for 12 external curve records; the window analysis is exploratory. **d,** Charge-weighted dense
and fixed current-order three-anchor static-to-dynamic voltage error for Cells 2--5 on
one rig and profile, evaluated over raw-adjacent intervals inside the common
static-current hull. Lines pair models within channel, and annotations give
three-anchor-minus-dense error; this panel is distinct from the \(G_{\mathrm{pred}}\)
analysis.

## Extended Data Figure 1 | Regime-resolved evidence, support and attrition

**a--e,** Median paired configuration-group differences,
\(\Delta\mathrm{RMSE}=\mathrm{comparator}-\mathrm{registered\ reference}\), with
2.5--97.5% descriptive group-resampling ranges; negative values favour the comparator.
The panel-specific estimands are **a,** \(K=2\) interpolation, reduced fixed-slope minus
ridge residual; **b,** \(K=3\) interpolation, free target-only minus ridge residual;
**c,** \(K=4\) interpolation, free target-only minus ridge residual; **d,** low-current
extrapolation, reduced fixed-slope minus ridge residual; and **e,** zero-shot
source-pooled line minus its registered reference. The T1 PEM stratum is the primary
stratum; other cells are supporting analyses, and cells with fewer than three groups are
shown as points only. The broad-mixed stratum combines PEM and alkaline groups; no other
cross-chemistry pooling is performed. **f,** Two support accountings as paired progress
bars: subset support (bar fill is the support-eligible fraction of candidate subsets,
requiring \(\geq2\) in-span-both points) and the distinct pair-row ledger (fill is the
finite fraction of the displayed written-row denominator). The 472 structurally
inadmissible free \(K=2\) three-coefficient rows are excluded from both displayed
\(K=2\) counts, leaving 2,360/2,360 finite rows; the \(K=3\) and \(K=4\) bars report
finite over written rows. Support loss is not missingness. **g,** Evidence base per
stratum and regime: bar length is proportional to the number of curve groups (shared
scale; the shaded extrapolation regime resolves fewer groups), bar colour marks
chemistry (T1 focal, PEM, alkaline, mixed), and the in-cell label gives the exact group,
source and shared-provenance-block counts. The
shared-provenance block is a conservative deletion unit, not a physical-laboratory
count; composites (All PEM, Broad mixed) overlap their constituent strata.

## Extended Data Figure 2 | Practical-rank sensitivity

**a,** Matched-OEDI sensitivity to forced \(\alpha_a\) values with all other fitted
coordinates fixed (Methods). Markers are independent evaluations at their numerical
\(\alpha_a\) coordinates and are not connected. For the fitted baseline, the grey line
spans the seven group-median fitted \(\alpha_a\) values (4.601--5.000) and the open
diamond marks their median; these are descriptive summaries, not uncertainty intervals.
The fitted baseline has 0 of 7 rank-3 groups. **b,** Exact integer staircase under the
strict \(s_3/\sigma_V>1\) criterion, with independently supplied 0.5--20 mV grid points
overlaid. The blue staircase gives the resolved-group count; the shaded band with dotted
bounds marks the 0.835--0.960 mV transition, and the dashed line marks the 5 mV
literature reference. Corresponding curve-specific fitted references, the observed
window and the specified perturbation metric are fixed. Both panels use 12 curves nested
in seven groups and group-median singular spectra.

## Extended Data Figure 3 | Fixed-manifest nested-K and constrained K=2 analysis

**a--d,** Fixed-manifest nested-\(K\) summaries on spanning-sequence interpolation
support for the ridge-residual (**a**), free target-only (**b**), reduced fixed-slope
(**c**) and intercept-only (**d**) arms; each arm is named in its panel header. Grey
points are configuration-group medians in panels **a--d**; in panels **a--e,** the
coloured marker and whisker give their aggregate median and descriptive group-resampling
interval at each \(K\). Each \(K\) is an independent summary rather than a trajectory.
For the free target-only arm (**b**) \(K=2\) is not admissible, so that column carries
no value and is shaded as not applicable; one free target-only configuration-group
median (\(K=3\), 1{,}684 mV) lies above the shared axis and is marked off scale. The
manifest contains 64 configuration groups (25 PEM and 39 alkaline) from 13 sources and
12 shared-provenance blocks. **e,** Isolated post-hoc \(K=2\) constrained diagnostics
for the ridge, fixed-slope, intercept and minimum-norm arms; the free target-only arm
has no admissible \(K=2\) fit and is shown as an explicit not-applicable slot. The
minimum-norm result (median 211.708 mV across 64 group medians) is an underdetermined
diagnostic, not represented as a free \(K=2\) fit. **f,** Fixed-manifest composition by
chemistry and registered evidence tier, scored on the same dense-curve manifest at every
\(K\). Intervals are descriptive group-resampling ranges.

## Extended Data Figure 4 | Deletion sensitivity across distinct analysis units

All panels show the T1 \(K=3\) contrast
\(\Delta\mathrm{RMSE}=\mathrm{RMSE}_{\mathrm{target-only}}-
\mathrm{RMSE}_{\mathrm{ridge}}\); negative values favour target-only. **a,** Paired
group-equal mean difference and within-deletion sign-flip sensitivity after omitting
each of 18 configuration groups. Dashed lines are the all-group references (\(-9.1317\)
mV and Holm-adjusted \(P=0.5141\)), and grey stems connect each omission estimate to its
reference without denoting uncertainty. Omitting Ir/TiN gives \(P=0.004425\); because
the scan across deletions is unadjusted and its minimum is selected post hoc, this is an
influence diagnostic. Within each deletion, Holm adjustment covers the 24-comparator F0
family. **b,c**, Pooled median paired differences after deleting each source (**b**) or
shared-provenance block (**c**); the vertical line marks zero and no new \(P\) value is
calculated. UCT and CharlesU are distinct sources in one conservative block, so source
and block deletions are related descriptive partitions rather than independent tests.

## Extended Data Figure 5 | External comparison, window and metadata

**a,** Cross-walk between the fixed OEDI-source-fit \(K=3\) analysis (open purple
diamonds) and the three-source-fit full-curve analysis (filled blue circles). Horizontal
connectors link results for the same external source; the gaps reflect different source
fits, anchor rules and scoring support and therefore quantify specification sensitivity,
not method effects. **b,** Source-median ridge RMSE under the prespecified full-curve
rule, post-hoc window-matched anchors and full-range anchors scored in the \(J\geq0.1\)
A\,cm\(^{-2}\) window. Blue circles, teal squares and orange diamonds denote these three
specifications, respectively. Source medians summarize 4, 6 and 2 curve records for
Brundiers, Krammer and Tan, respectively. **c,** Per-curve Krammer sensitivity across
the same three specifications (\(n=6\) curve records). The full-curve, window-restricted
and full-range-anchor/window-score medians are 30.15, 3.04 and 27.60 mV, respectively.
In **b,c**, lines join matched specifications within a source or curve and do not denote
uncertainty; small offsets are visual only. **d,** Device, temperature, pressure basis
and physical-unit boundary, drawn as one card per source. Krammer and Tan are at nominal
1 bar(a) with methods-inferred and source-documented bases, respectively, and Brundiers
(30 bar(a)) and the NREL stack (30.02 bar(a)) have directly reported values (basis
codes: dir., direct source; src., source SI; inf., methods inference). The NREL stack is
the MC250 source block; its geometry (200 cells, 1,500 cm\(^2\)) is assumed, while the
timing span is geometry-independent. Physical-unit identities are unresolved for all 13
T2/T3 curve records. OEDI and MC250 are distinct data sources and shared-provenance
blocks although both are NREL-associated; the three T3 sources are source-disjoint from
OEDI, but source-level separation does not establish physical-unit or facility
independence. External contrasts were selected after inspection of results and are
therefore descriptive (Methods).

## Extended Data Figure 6 | Anchor--prediction-support geometry is associated with held-out reconstruction error at fixed point count

The changing-complement sensitivity cohort contains 184 random \(K=3\) designs from 23
curves nested in 18 configuration groups; it is distinct from the fixed-support analysis
in Main Figure 3. All panels show free target-only RMSE. \(G_{\mathrm{pred}}\) is
invariant to invertible changes of the three regression coordinates. **a,** Current-only
\(G_{\mathrm{pred}}\) versus held-out RMSE for individual designs, encoded by source; no
flat split-level inference is made. Within-curve Spearman correlations are collapsed by
the median over replicate curves within each configuration group and the 18 groups are
weighted equally (group-equal mean \(\rho=0.502\); 95% source-stratified group-bootstrap
descriptive interval, 0.396--0.609). A two-sided 99,999-draw Monte Carlo permutation
sensitivity calculation gave \(P=1.0\times10^{-5}\). **b,** The 18 configuration-group
correlations by source; there are 17 positive and one zero at group level. The black
diamond and whiskers give the group-equal mean and descriptive interval. **c,**
Configuration-group median error for the two lowest- and two
highest-\(G_{\mathrm{pred}}\) random designs within each curve. Filled symbols denote
random designs and open symbols the separate canonical spanning-anchor values from 23
curves collapsed to 18 configuration-group medians. Higher-\(G_{\mathrm{pred}}\) designs
have higher error in 17 of 18 groups (group-median ratio 3.33; difference 2.49 mV).
**d,** Group-equal associations with RMSE for \(G_{\mathrm{pred}}\), fixed-basis
\(\kappa\) and anchor-centred \(\kappa\); the vertical line marks zero. All summaries
are post-hoc. Because each held-out set is the complement of its anchor set, the
estimand compares anchor--complement pairs rather than placements on one common
prediction set and does not establish a prospective screening rule.

## Extended Data Figure 7 | Algebraic admissibility and supporting placement evidence

**a,** Algebraic status for the evaluated \(K=0\) and \(K=2\)--4 regimes; \(K=1\) was
not evaluated, lies outside the comparison and is not shown. Grey denotes the unadapted source model, orange outline a structurally
inadmissible free fit, pale blue a conditionally rank-3 update and dark blue an
admissible overdetermined update; hatching exclusively marks beyond-span prediction. The free
three-coefficient fit is structurally inadmissible at \(K=2\), whereas constrained arms
admit a two-anchor update. **b,** Configuration-group paired RMSE difference between
random and extreme-endpoint spanning placement, for the ridge-residual and free
target-only arms, on common interpolation support in a retrospective mixed PEM--alkaline
cohort. Open blue circles and open light-blue diamonds denote the ridge-residual and
free target-only arms, respectively. Markers give the median of the paired
configuration-group differences; whiskers span the 2.5th--97.5th percentiles from 10,000
resamples of the recorded groups and are descriptive ranges, not population confidence
intervals. Here \(n\) is the number of configuration groups and parentheses give PEM
\(+\) alkaline counts. Each displayed contrast draws on 15 sources and 14 conservative
shared-provenance sensitivity blocks spanning mixed registered evidence tiers. The free
target-only \(K=2\) slot is a structural N/A rather than missing data: no contrast
exists by construction, so it carries no marker or interval. Negative values favour
random placement. Separate \(K\) rows are not trajectories and are not pooled with the
17-group fixed-support PEM analysis in Main Figure 3.
