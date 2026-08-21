# Supplementary display captions

This standalone registry records the interpretation boundaries for retained
Supplementary Figs. S1–S6. Numbered table captions remain in
`tables/Supplementary_Table_*.tex`. The Supplementary Information prose and
compiled manuscript PDF are not bundled.

| Item | File | Scientific interpretation boundary |
|---|---|---|
| Fig. S1 | `figures/Supplementary_Figure_S1.{pdf,svg,png}` | Every count names its hierarchy unit and is printed on its own mark, and bar length is proportional only within the two declared scales (records, provenance); the registered role qualifiers are reproduced beside every tier; tier source and shared-provenance-block counts are not disjoint while curve and group counts are; never-counted hierarchy levels are hatched and carry no value, and the facility stub is metadata coverage rather than a unit count; hierarchy counts are not independent cells, facilities or replications, and facility identifiers do not establish independence; analysed populations are nested rather than disjoint; excluded candidates lie off the analysed flow and contribute no displayed result or validation value. |
| Fig. S2 | `figures/Supplementary_Figure_S2.{pdf,svg,png}` | Both contrast families are shown as the same complete six-arm &times; three-anchor-count grid, so no cell is silently absent: 12 tested contrasts, three rows identically zero by construction and excluded from Holm adjustment, one structurally inadmissible cell (free three-coefficient fit at K = 2), and two protocol-scope N/A cells (minimum-norm at K = 3 and 4). Five contrasts are displayed in Extended Data Fig. 7b; group counts are configuration groups (PEM + alkaline) from a broad mixed PEM&ndash;alkaline supporting pool, reported as retrospective post-hoc supporting evidence; intervals are descriptive group-resampling ranges and exclusion of zero is not a significance test. Panel a is schematic and plots no measured value. Attrition is reported separately for candidate subsets and estimator pair rows: at K = 2, all 2,832 written rows are displayed as 2,360 finite rows plus 472 structurally inadmissible free-fit rows; K = 3 and 4 likewise report finite and non-finite rows over the written-row totals, including protocol-scope minimum-norm rows, and K = 3 additionally contains eight rank-deficient duplicate-current rows. Dropped candidates are support-ineligible rather than missing data, and the off-scale contrast prints exact values rather than a clipped interval. F4b is a region-confounded diagnostic in which current-region and placement effects are not separable; it is Holm-adjusted separately, never pooled with F4a and excluded from placement-effect interpretation. |
| Fig. S3 | `figures/Supplementary_Figure_S3.{pdf,svg,png}` | Panels a–d show independent K-specific summaries and panel e shows independent per-step summaries; neither forms a connecting or learning trajectory. The shared method key applies to panels a–f; structural N/A applies to a–e, whereas the isolated K = 2 minimum-norm state applies to a–d and f and its onset is not applicable. Panel e shows 23 of 92 non-degenerate two-sided Wilcoxon signed-rank tests with Holm adjustment over the full F3 family; the P values are conditional sensitivity measures on hierarchical groups, not independent physical replications. The post-hoc onset is the smallest K whose aggregate remains within 5.0 mV at every later evaluated K′ &le; 8; it is a chemistry- and weighting-dependent description rather than a threshold or sufficiency result, and the local hatched n.a. key denotes a state not assessable within the tested range. Panel g reports 25 PEM and 39 alkaline configuration groups from 13 sources and 12 shared-provenance blocks. |
| Fig. S4 | `figures/Supplementary_Figure_S4.{pdf,svg,png}` | Source, shared-provenance-block and configuration-group deletions are reported as separate analyses with different summary statistics (medians in a&ndash;c, a paired group-equal mean in d). Group rails separate the registered strata from the source or omission rows; grey sublabels give the source/group counts retained. Seven of the nine block omissions delete a single-source block and reproduce the corresponding source omission exactly. For T1, 18 configuration groups map to three data sources and two shared-provenance blocks; these are nested hierarchy counts, not replications. The 18 configuration-group-deletion scan is post-hoc and unadjusted across deletions, its displayed minimum is post-hoc selected and no significance threshold is drawn; dashed lines are all-18-group references and grey stems are not uncertainty intervals; no uncertainty interval is displayed in any panel; off-scale flags carry exact values and are not clipped bars. |
| Fig. S5 | `figures/Supplementary_Figure_S5.{pdf,svg,png}` | External sources were selected after inspection of results and are reported descriptively; window analyses are exploratory; physical-unit identity is unresolved for all T2/T3 records and facility independence is unresolved; connectors pair specifications within a record and are not uncertainty intervals. |
| Fig. S6 | `figures/Supplementary_Figure_S6.{pdf,svg,png}` | The record contains 18,000 samples at 1 Hz: N/fs is 18,000 s (5.0 h) of sample-count-equivalent full-record dwell, whereas the first-to-last timestamp span is 17,999 s. Three selected holds contain 5,400 samples, giving 1.5 h of three-anchor dwell arithmetic. The plotted channel is the logged command setpoint; all 18,000 samples, including boundary-response telemetry, are retained, but a command change between consecutive samples does not quantify physical transition or stabilization duration. The connectors gather three separated recorded holds arithmetically and do not define a schedule. Hatching in panel a denotes only the region outside the recorded span; its width is schematic and implies no duration. Additional setup or transition/stabilization overhead was not separately identified or quantified, and no extra duration was added to either calculation. Neither the 1.5-h quantity nor the 3.5-h arithmetic difference is a validated elapsed-time saving or an extrapolation across cells, stacks or fleets. |

Supplementary Figs. S7 and S8 are omitted because Extended Data Fig. 2 and
Supplementary Table S10 already contain the corresponding information.

Table S1A uses full 64-hex SHA-256 values and declares aggregate-digest
construction. Table S1B contains excluded candidates and no result values.
Table S4 discloses source-weighting reversals without resolving them. Table S9
contains post-hoc descriptive onsets. Table S10 distinguishes 25 estimators
from 24 comparator-versus-reference sensitivity calculations. Table S11 keeps
estimands, multiplicity families and interpretation boundaries distinct.
Table S12 separates sample-count-equivalent full-record dwell from three-anchor
dwell arithmetic. Tables S14 and S15 report, respectively, the within-record
fixed-command reconstruction and the bounded static-to-dynamic calculation.

Main Fig. 3 fixed-support evidence, Extended Data Fig. 6 changing-complement
sensitivity and Extended Data Fig. 7 mixed-pool placement evidence are
separate analyses in the captions and traceability records. Fixed-support
reporting uses the two parity folds, both-menu eligibility rule, `ceil(n/4)`
quartiles, curve-to-group-to-source aggregation and outcome-independent
geometry. The primary
free target-only result distinguishes marginal low/all/high group
medians (1.053/1.184/2.367 mV) from the paired median benefit (1.391 mV) and
median within-group ratio (2.751). The single-current 23-curve/18-group
analysis is reported separately because the five-point Ir/TiN group reverses direction
(`rho=-0.60`).
