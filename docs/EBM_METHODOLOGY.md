# Phase 6 EBM Methodology

## Role and scope

The Explainable Boosting Machine (EBM) is the project's **interpretable additive boosting model** and glass-box nonlinear challenger. It is compared with the statistical linear Logistic model, traditional WOE Scorecard, and high-flexibility black-box XGBoost challenger. This is a method-inspired adaptation of Schwartz, Wang, and Fang (2025), not an exact replication.

The primary EBM uses exactly the six original origination-time variables frozen by Phase 5: original interest rate, credit score, original CLTV, original DTI, original LTV, and original loan term. No SHAP values, XGBoost predictions, excluded variables, one-hot source features, or performance-time fields enter the EBM.

## Additive structure

The primary model, EBM-M, has main effects only:

`logit(PD) = intercept + sum_j f_j(x_j)`

Each learned shape function is directly inspectable. For every scored case, the implementation verifies that the intercept plus term contributions reconstructs the raw EBM logit within floating-point tolerance. Calibration is applied after the raw probability and is not presented as an additive contribution target.

## Missing values

InterpretML 0.7.8 exposes `missing="separate"` and accepts missing continuous values. Phase 6 therefore uses a native, separate missing bin, including for original DTI. Missing rows are not deleted. No median or other statistic is learned from development plus forward data, and no forward statistic is used.

## Development-only temporal validation

All selection uses the same expanding folds as Phase 4: train 2006–2011 and validate 2012–2013; train 2006–2013 and validate 2014–2015; train 2006–2015 and validate 2016–2017; train 2006–2017 and validate 2018–2019. Models are fitted only on each fold's earlier years. Mean temporal ROC-AUC is primary, mean KS secondary, with PR-AUC, Brier score, calibration intercept/slope, and fold dispersion reported. The primary model is unweighted because ranking and probability estimation are both central objectives; SMOTE and ADASYN are prohibited.

## Limited interactions: pre-registered rule

EBM-M always remains the pure additive reference. EBM-I may add at most two pairwise terms. The only eligible pairs, ordered by Phase 5 development-only SHAP interaction evidence after excluding UPB, are: Credit Score × Interest Rate; DTI × Interest Rate; LTV × Interest Rate; and DTI × Loan Term. Only the 0-, top-1-, and top-2 prefixes are tested; arbitrary pair combinations are not searched.

Before viewing interaction CV results, retention is defined as mean temporal AUC improvement of at least 0.005 versus EBM-M, AUC fold standard deviation no more than 1.20 times EBM-M, Brier score no more than 1.05 times EBM-M, and absolute calibration-intercept deterioration no greater than 0.25. The largest eligible prefix satisfying every rule may become the final EBM; otherwise final EBM remains EBM-M. Forward performance never selects interactions.

This constraint protects global interpretability and parsimony. Many interactions would make explanations harder to audit and increase overfit risk; AUC is not the sole objective.

## Calibration

Raw EBM probability is always retained. None, Platt, and isotonic calibration are compared using only temporal OOF predictions: fit on 2012–2017 OOF, select on 2018–2019 OOF by Brier score then absolute calibration intercept, and refit the chosen method on all 2012–2019 OOF. The previously-opened 2020–2023 benchmark is never used to fit or select calibration.

## LTV and CLTV redundancy

LTV and CLTV remain together in the primary six-feature model because the Phase 5 feature contract is frozen, despite their 0.9521 Spearman correlation. Development-only drop-LTV and drop-CLTV sensitivity models quantify discrimination, calibration, and shape implications; neither may replace the primary model in Phase 6.

## Interpretation limitations

EBM shapes and local contributions describe model associations, not causal effects. Correlated variables can share, mask, or redistribute contribution. Sparse defaults make shapes and calibration estimates uncertain in some regions. A glass-box model is inspectable but is not automatically stable, unbiased, or causal, and the 2020–2023 results are a previously-opened forward benchmark rather than a blind holdout.
