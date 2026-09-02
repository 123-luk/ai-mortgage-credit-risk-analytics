# SHAP Methodology

## Scope and source model

Phase 5 explains the frozen Phase 4 raw XGBoost model. The verified source model SHA-256 is `9986e9fec613f0320c9e1da0bc52c6081012c39f27d1d811c6af7701b04af0f5`, and the Phase 4 commit is `2e3c1ad09925684591a6a4af1e65826cf800435c`. TreeSHAP is configured for the raw XGBoost margin with tree-path-dependent perturbation. For every processed batch, SHAP's additivity check remains enabled and the project separately checks

`base value + sum(SHAP values) ~= raw model margin`

at absolute tolerance `1e-4`. The maximum observed development OOF error was `4.121e-06`; the maximum representative forward error was `3.243e-06`.

The development-only isotonic calibrator is downstream of the raw model. Local reports may show the calibrated PD beside raw-model attribution, but SHAP values do not decompose calibrated PD and are never described as calibrated-PD percentage-point effects.

## Transformed and grouped features

The fitted final preprocessor produces 23 transformed columns from 12 source variables. Each transformed column maps to exactly one original feature. Numeric passthrough columns map one-to-one; all one-hot columns for a categorical variable map back to that variable.

For a local case, grouped SHAP is the signed sum of its dummy-column SHAP values. For global ranking, grouped importance is the sum of each dummy column's mean absolute SHAP. Both transformed-column and original-feature outputs are retained; selection is performed only at the original-feature level.

## Temporal OOF design

Feature ranking uses 399,815 validation observations from four expanding-window folds:

| Fold | Fit years | Explained years |
| ---: | --- | --- |
| 1 | 2006–2011 | 2012–2013 |
| 2 | 2006–2013 | 2014–2015 |
| 3 | 2006–2015 | 2016–2017 |
| 4 | 2006–2017 | 2018–2019 |

Each fold fits its own training-only one-hot encoder and reconstructs the frozen Phase 4 selected model through its recorded best tree count and class weight. Reconstructed probabilities matched the stored Phase 4 OOF probabilities exactly. SHAP is computed only on each fold's later validation years, in batches of 5,000. Exact aggregate sums use all OOF observations; plots use a deterministic, non-default-enriched population sample of 50,000 observations with seed 42.

## Global, local and interaction analysis

Global importance describes the average magnitude of raw-margin attribution in the portfolio; it does not describe an individual loan. Local cases A–F are anonymized development OOF observations selected by raw OOF risk and outcome. They include only the 12 model fields, actual outcome, raw probability and margin, calibrated PD reported separately, grouped drivers, and an additivity audit.

Dependence plots show associations between feature values and raw model score contribution. They are not causal estimates. Approximate jump locations are the largest changes between decile-median SHAP values, not policy cutoffs or causal thresholds.

Limited interaction values use a deterministic 2,500-row development sample and the final frozen raw model. They identify pairs for later EBM review; they do not select interactions or fit an EBM.

## Selection and freeze

The predeclared rule sorts pooled development OOF grouped mean absolute SHAP and selects the smallest subset reaching 90% cumulative share, subject to a minimum of 5 and maximum of 10 original features. Ties use original feature name ascending. Six features reached 90.8148%: `original_interest_rate`, `credit_score`, `original_cltv`, `original_dti`, `original_ltv`, and `original_loan_term`.

The manifest was frozen before any forward SHAP run. Its SHA-256 is `de350a20589fa5c682037c1ad76b2436043f43f17d4d1b97d75cd97154c43048`. Forward 2020–2023 attribution is used only to diagnose rank/share drift and cannot alter the subset.

## Limitations

- SHAP is a post-hoc decomposition of this fitted model, not a causal explanation.
- Correlated inputs can redistribute attribution. Development Spearman correlation between LTV and CLTV is 0.9521, so their separate importance should not be read as independent economic effects.
- The event is rare, so default-focused local cases are useful diagnostics but are not representative global samples.
- Temporal fold 4 differs materially from earlier folds; selected DTI, LTV and loan term are marked temporally unstable under the descriptive stability labels.
- Results depend on the fitted trees, preprocessing, grouping definition, and representative plotting/interaction samples.
- The forward benchmark had already been opened in Phase 3. Phase 5 protects selection integrity through an auditable development-only freeze-before-forward sequence, but it is not a pristine never-observed holdout for the project as a whole.

## Phase 6 cross-reference

Phase 6 consumed the frozen six-feature manifest without modification. SHAP interaction evidence supplied only the ordered legal candidate list; interaction retention used separate development temporal EBM CV and did not use forward results. `outputs/phase6/explainability/shap_vs_ebm.csv` compares direction and qualitative threshold regions rather than contribution magnitudes, because TreeSHAP and EBM terms explain different fitted models.
