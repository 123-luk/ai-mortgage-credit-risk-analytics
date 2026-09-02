# Phase 6 — SHAP-Guided Explainable Boosting Machine

## Status

Phase 6 is complete. The primary glass-box model is EBM-M: six frozen origination-time numeric features, native separate missing bins, no class weighting, and zero interactions. The final artifact was frozen before the audited prediction-only 2020–2023 run.

## Environment and integrity

- Phase 5 commit: `1ccf931e8652e64e393c55a1df87e0713152278e`
- InterpretML: 0.7.8
- Phase 5 selection SHA-256: `de350a20589fa5c682037c1ad76b2436043f43f17d4d1b97d75cd97154c43048`
- Development: 699,620 loans and 1,359 defaults, 2006–2019, complete 12-month observation required
- Primary features: original interest rate, credit score, original CLTV, original DTI, original LTV, original loan term
- Reduction: 12 to 6 original features (50%); selected cumulative grouped SHAP share 90.8148%
- Missing policy: native `missing="separate"`; no row deletion or forward statistic

## Main-effects temporal CV

The selected `compact` specification uses 64 bins, two leaves, learning rate 0.03, minimum leaf 50, four outer bags, 50 smoothing rounds, up to 1,200 rounds, seed 42, and four jobs.

| Statistic | AUC | PR-AUC | KS | Gini | Brier | Calibration intercept | Calibration slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 0.766490 | 0.006570 | 0.437295 | 0.532980 | 0.001582 | -0.944701 | 0.783525 |
| Std | 0.108142 | 0.002232 | 0.181050 | 0.216283 | 0.001415 | 1.440209 | 0.296850 |
| Min | 0.592547 | 0.003868 | 0.151020 | 0.185094 | 0.000600 | -3.439201 | 0.270321 |
| Max | 0.886379 | 0.010045 | 0.653393 | 0.772758 | 0.004016 | -0.108548 | 0.983673 |

The wide fold range, especially the weak 2018–2019 fold, is retained as temporal-instability evidence.

## Interaction policy and outcome

Only Phase 5-ranked legal prefixes were tested. EBM-I1 (Credit Score × Interest Rate) changed mean AUC by -0.001568. EBM-I2 additionally included DTI × Interest Rate and changed it by -0.007786. Neither met the pre-registered +0.005 mean-AUC requirement. Final EBM therefore remains the simpler EBM-M, while all EBM-M evidence is preserved.

## Calibration and frozen model

Platt calibration was selected from development temporal OOF evidence. Pooled raw and calibrated AUC were both 0.735427. Brier changed from 0.001582245 to 0.001580669, calibration intercept from -1.898444 to -0.142949, slope from 0.588911 to 0.977336, and O/E from 2.277768 to 0.996095.

- Artifact: `data/processed/model_artifacts/ebm_pd.joblib` (gitignored)
- Artifact SHA-256: `f050aa92376986bb2df64ea59e40ed32aa579ee73308f6e694c55640850a2685`
- Freeze-manifest SHA-256: `95c548d34d826632573c98585302f5703a3b3d52704a6769db6ad94778ef2c3e`
- Repeated frozen scoring: exactly equal

## Global shapes and SHAP comparison

- Interest rate: learned shape is non-monotonic but broadly rises binwise; higher-rate regions contain higher risk contributions. Its observed-distribution EBM contribution direction differs from XGBoost SHAP, so this is the principal global disagreement.
- Credit score: higher scores are associated with lower contributions; direction strongly agrees with SHAP.
- CLTV: higher regions are associated with higher contributions; direction agrees with SHAP.
- DTI: higher observed DTI is generally associated with higher contribution; the separate missing bin contributes +0.280522 raw logit.
- LTV: higher regions are generally associated with higher contribution; correlated CLTV means neither shape is an independent effect.
- Loan term: longer-term regions are associated with higher contributions, with a strong step-like change; direction agrees with SHAP.

Five of six direction comparisons agree. Threshold locations are descriptive bin/decile diagnostics, not causal thresholds or underwriting cutoffs.

## LTV/CLTV sensitivity

Primary six-feature EBM-M mean AUC was 0.766490. Drop-LTV mean AUC was 0.766197; drop-CLTV was 0.768087. The small differences confirm redundancy sensitivity but do not authorize replacing the frozen primary contract.

## Local explanations

Cases A–F use corresponding anonymized development temporal-OOF observations. Every record reports actual outcome, raw/calibrated PD, intercept, six values, signed feature terms, any interaction terms (none in final EBM), and reconstructed raw score. All additive checks passed. SHAP-versus-EBM comparison uses driver identity, rank, and direction rather than magnitude. Top-three positive-driver overlap was 2, 2, 0, 0, 1, and 2; Cases C/D have no positive EBM top-three terms while their XGBoost positives were excluded variables. Case F has the largest selected-feature direction disagreement.

## Previously-opened forward benchmark

| Sample | Loans | Defaults | AUC | PR-AUC | KS | Gini | Brier | Calibration slope | O/E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020 | 49,981 | 315 | 0.724697 | 0.014210 | 0.341973 | 0.449394 | 0.006261 | 1.267920 | 2.380921 |
| 2021 | 49,978 | 75 | 0.749289 | 0.005674 | 0.419908 | 0.498577 | 0.001498 | 1.082998 | 0.537526 |
| 2022 | 49,942 | 107 | 0.716350 | 0.004341 | 0.387585 | 0.432700 | 0.002142 | 1.073897 | 0.558500 |
| 2023 | 49,925 | 110 | 0.760810 | 0.010867 | 0.418231 | 0.521620 | 0.002221 | 1.193498 | 0.329546 |
| Pooled | 199,826 | 607 | 0.675217 | 0.006130 | 0.283364 | 0.350435 | 0.003031 | 1.012836 | 0.761409 |

These are calibrated EBM-M results. Raw results are retained separately. Calibration slopes are comparatively stable, but annual O/E varies materially; EBM therefore also experiences regime degradation.

## Performance, interpretability, and parsimony

Compared with calibrated XGBoost, calibrated EBM-M loses 0.092230 pooled development temporal-OOF AUC and retains 88.8564% of that AUC. In the previously-opened pooled forward benchmark it gains 0.014073 AUC. The trade is a reduction from 12 to 6 source features, zero pairwise terms, a directly inspectable additive logit, and exact local decomposition. The development loss is material, so Phase 6 does not claim nearly lossless simplification.

The cross-model development table carries its evaluation-design labels: traditional Logistic/Scorecard use the established stratified internal test, whereas XGBoost and EBM use temporal OOF evidence.

## Term stability

Credit score ranked first by mean absolute contribution in development and 2020–2022. Interest rate moved from development rank 4 to forward ranks 6, 6, 3, and 1 in 2020–2023. That 2023 shift is a descriptive input/contribution-regime change and was not used to revise the frozen model.

## Attribution schema and readiness

`src/attribution.py` now validates `model_type="xgboost_shap"` raw-margin records and `model_type="ebm"` raw-logit records. The latter provides raw/calibrated PD, raw logit, intercept, feature/interaction terms, positive drivers, protective factors, and model version. This supports a future grounded analyst without making any LLM call in Phase 6.

## Limitations

- Defaults are rare, making fold and calibration estimates noisy.
- LTV and CLTV have 0.9521 development Spearman correlation, so their separate terms are not independent economic effects.
- Temporal discrimination and contribution ranks shift substantially.
- Limited interaction testing protects interpretability but may omit real nonlinear joint structure.
- Calibration, especially annual O/E, remains regime-sensitive.
- The 2020–2023 benchmark was opened previously and is not a blind holdout.
- Glass-box inspection does not establish causality, fairness, stability, or policy suitability.

Phase 7 may begin from a technical-grounding perspective: both XGBoost-SHAP and EBM explanation schemas are available and validated. Phase 7 must still preserve the Phase 6 limitations and must not turn associative attributions into causal claims.
