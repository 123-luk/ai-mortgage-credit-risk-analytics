# Forward Validation Framework

## Governance boundary

Phase 2 commit `f189e42dc31ca9066d3e25c2c6dfeced2b7a22af` is the frozen baseline. Development is 2006–2019; forward OOT is 2020–2023; performance cutoff is 2026-03-31. OOT may be observed, transformed, scored, evaluated, and diagnosed, but never used for fitting, refitting, binning, feature selection, imputation estimation, threshold selection, or calibration changes.

Artifact SHA-256 values are checked before and after panel construction and scoring. Loan-level OOT scores and serialized artifacts are local, gitignored data products.

## Metrics

Discrimination uses ROC-AUC, Gini (`2*AUC-1`), and KS. Probability quality uses Brier score. Calibration uses average predicted PD, observed default rate, expected and observed default counts, O/E, plus diagnostic recalibration intercept and slope. Exposure-weighted calibration uses Original UPB and is reported separately from count-weighted metrics.

Calibration drift and AUC degradation are distinct. No project pass/fail threshold was invented for either.

## Stability

Continuous and categorical PSI definitions are fitted on development only and then applied unchanged to each OOT year. The monitoring convention is: PSI below 0.10 low drift; 0.10–0.25 attention; above 0.25 material. These bands are conventions, not universal statistical laws.

Scorecard grades use the frozen Phase 2 score edges. Non-monotonic observed OOT default rates are reported without moving grade boundaries.

## LGD and expected loss

The Phase 2 LGD hurdle is evaluated only on eligible realized-loss OOT loans. Original clipping remains unchanged. Portfolio EL uses frozen PD, frozen combined LGD, and Original UPB. Realized-loss comparisons are aggregate diagnostics on disposed cohorts; ex-ante EL is not expected to equal individual ex-post loss.
