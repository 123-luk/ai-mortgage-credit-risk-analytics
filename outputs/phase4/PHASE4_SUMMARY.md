# Phase 4 XGBoost Challenger Summary

## Frozen design

Phase 3 commit: `fc83739ee9fa5eafda65cf1d7fe1247be910ced1`. XGBoost 3.4.1 uses the same 12 origination-time predictors as the frozen Logistic. Development contains 699,620 loans and 1,359 defaults. No synthetic oversampling was used.

The development-only search selected `weighted_sqrt_ratio`; full-development `scale_pos_weight` is 22.667267. Final depth is 3, learning rate 0.05, and tree count 97. Isotonic calibration was selected entirely from development temporal OOF evidence. Model freeze timestamp is `2026-09-01T02:20:00+00:00`.

## Temporal validation

Selected-candidate fold AUC was 0.889282, 0.792793, 0.825297, and 0.632005. Mean AUC was 0.784844 with standard deviation 0.094824. Mean KS was 0.462004 and mean PR-AUC 0.007667. The large 2018–2019 decline is retained as temporal-instability evidence.

Combined 2012–2019 temporal OOF calibrated metrics were AUC 0.827657, KS 0.532445, PR-AUC 0.006908, Brier 0.001578, calibration intercept -0.125069, and slope 0.978125.

## Previously-opened forward benchmark

Calibrated pooled XGBoost metrics were AUC 0.661144, KS 0.275704, Gini 0.322289, PR-AUC 0.004840, Brier 0.003045, calibration intercept -3.096626, slope 0.458302, mean PD 0.401986%, observed rate 0.303764%, and O/E 0.755658.

Pooled Logistic AUC/KS were 0.645034/0.238362, so calibrated XGBoost added 0.016110 AUC and 0.037342 KS. Logistic pooled PR-AUC was higher at 0.005226. The improvement was not consistent: calibrated XGBoost AUC was lower in 2020 and 2023, and higher in 2021 and 2022.

## Rare-event and stability diagnostics

The top 1%, 5%, and 10% of raw XGBoost risk rank captured 2.80%, 8.40%, and 18.29% of defaults, corresponding to lift 2.80, 1.68, and 1.83. Calibrated PD PSI was low in 2020–2021, moderate in 2022, and material in 2023.

Native gain ranks credit score, interest rate, CLTV, LTV, channel, and DTI prominently. Native importance is not equivalent to SHAP attribution.

## Conclusion

The challenger adds modest pooled forward discrimination versus Logistic, but not consistently by year and not in pooled PR-AUC. Calibration and temporal stability remain material limitations. The frozen model is suitable as a Phase 5 SHAP source model, subject to these limitations.
