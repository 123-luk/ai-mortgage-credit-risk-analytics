# XGBoost Challenger Methodology

## Purpose and fair-comparison contract

Phase 4 tests whether nonlinear trees add value over the frozen Statistical Logistic and WOE Scorecard while holding the information set constant. The primary XGBoost uses exactly the same 12 origination-time predictors as Phase 2. Performance, delinquency, loss, recovery, modification, future-balance, future-macro, and other post-origination variables are prohibited by an executable feature guard.

XGBoost was selected as the project's primary black-box challenger because it can represent nonlinearities and interactions while remaining a mature, reproducible tabular modelling implementation. Native feature importance is reported only as a preliminary diagnostic and is not equivalent to SHAP attribution.

## Development and temporal validation

All selection is confined to 2006–2019 loans with complete 12-month observation and the unchanged `default_12m` contract. The expanding folds are 2006–2011→2012–2013, 2006–2013→2014–2015, 2006–2015→2016–2017, and 2006–2017→2018–2019. Each fold fits its one-hot encoder only on its training years; numeric NaN values remain NaN for XGBoost native missing handling. Unknown categories are safely ignored.

The finite search is declared in `config/xgboost_search.json`. Selection is mean temporal ROC-AUC, then mean KS, then lower AUC dispersion. PR-AUC is also reported because defaults are approximately 0.2%, but it does not replace ROC-AUC or KS.

## Rare-event and class-weight policy

SMOTE, ADASYN, and synthetic oversampling are not used because the model is intended for probability estimation on the real portfolio distribution. The search includes an unweighted primary baseline and development-derived `sqrt`, quarter, half, and full class-ratio sensitivities. The selected `sqrt_ratio` weight is 22.667267 on full development data.

## Calibration and freeze

Raw, Platt, and isotonic methods are assessed without forward data. Calibration candidates fit on 2012–2017 temporal OOF predictions and are selected on 2018–2019 OOF predictions by Brier score, then absolute calibration intercept, then declared method order. Isotonic was selected and refitted on all 2012–2019 OOF predictions. Raw probabilities are preserved.

Final tree count is the integer median of temporal-fold `best_iteration + 1`, producing 97 trees. Two complete development fits produced byte-identical native model files and identical prediction hashes. Final spec and artifact hashes were frozen at `2026-09-01T02:20:00+00:00` before challenger forward scoring.

## Forward benchmark interpretation

Vintages 2020–2023 are called the **previously-opened forward benchmark** because Phase 3 had already revealed traditional-baseline performance. No XGBoost prediction or metric from these years was available before the Phase 4 feature, preprocessing, hyperparameter, class-weight, tree-count, and calibration decisions were frozen. Forward scoring is prediction-only and does not call `fit()`.

Development comparisons are not perfectly like-for-like: Logistic and Scorecard use the Phase 2 stratified internal test, whereas XGBoost's primary evidence is temporal OOF validation. Cross-regime degradation is therefore descriptive.
