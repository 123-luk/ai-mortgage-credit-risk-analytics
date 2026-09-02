# Phase 5 — SHAP Explainability and Feature Selection

## Frozen source and additivity

- Phase 4 commit: `2e3c1ad09925684591a6a4af1e65826cf800435c`
- Raw XGBoost model SHA-256: `9986e9fec613f0320c9e1da0bc52c6081012c39f27d1d811c6af7701b04af0f5`
- SHAP: 0.52.0; target: raw XGBoost margin
- Final transformed/original columns: 23 / 12; mapping validation passed
- Development OOF maximum additivity error: `4.121e-06` at tolerance `1e-4`
- Forward representative maximum additivity error: `3.243e-06`

## Development OOF attribution

399,815 validation observations were explained across four expanding temporal folds. The leading grouped mean absolute SHAP shares were interest rate 33.04%, credit score 23.91%, CLTV 12.60%, DTI 8.71%, LTV 8.03%, and loan term 4.54%.

Fold rank correlations ranged from 0.8322 to 0.9930 outside the diagonal. Interest rate, credit score and CLTV were labelled Stable High Importance. DTI, LTV, loan term, UPB and channel were labelled Temporally Unstable Importance under the descriptive rule.

Native gain rank versus grouped SHAP rank Spearman correlation was 0.6224. Channel had the largest rank gap: native gain rank 1 versus grouped SHAP rank 9. Gain and SHAP are different quantities and are not expected to agree.

## Dependence, redundancy and interactions

Representative value-to-SHAP Spearman associations were +0.4928 for interest rate, -0.8998 for credit score, +0.8701 for CLTV, +0.7438 for DTI, +0.7345 for LTV and +0.7554 for loan term. These describe fitted-model associations, not causal effects. LTV/CLTV development Spearman correlation was 0.9521.

The top development-only interaction diagnostics were credit score × interest rate (0.02491), DTI × interest rate (0.02254), UPB × interest rate (0.02185), LTV × interest rate (0.01810), and DTI × loan term (0.01757) by mean absolute TreeSHAP interaction.

## Frozen feature subset

The smallest development OOF subset reaching at least 90% cumulative grouped importance, subject to 5–10 features, contained six features:

1. `original_interest_rate`
2. `credit_score`
3. `original_cltv`
4. `original_dti`
5. `original_ltv`
6. `original_loan_term`

Achieved share was 90.8148%; the project-specific reduction was 50.0%. The selection manifest SHA-256 is `de350a20589fa5c682037c1ad76b2436043f43f17d4d1b97d75cd97154c43048`.

## Forward explanation stability

After selection freeze, 12,500 representative observations per year were explained. Development-versus-forward rank Spearman correlations were 0.7762 (2020), 0.7762 (2021), 0.8951 (2022), and 0.8671 (2023). Interest rate fell from development rank 1 to rank 7 in 2020–2021, then returned to rank 1 in 2023. UPB rose from development rank 7 to ranks 3, 3, 4 and 3 across 2020–2023. These are attribution-drift diagnostics and were not used for selection.

## Controls

- Calibrated PD is reported beside local raw-margin explanations but is not labelled as TreeSHAP-decomposed.
- Cases A–F are anonymized development OOF observations; no Freddie Mac loan identifier is written to tracked outputs.
- No EBM, PLTR, LLM, RAG, API call or dashboard work was performed.
- Full SHAP matrices and loan-level attribution datasets were not persisted.
- Final regression suite: 62 passed, 0 failed, with three SHAP matplotlib pending-deprecation warnings.
