# Interview Guide

## 30-second pitch

I built an end-to-end mortgage credit-risk research platform on Freddie Mac Release 47. It starts with a frozen 12-month target and Actual Loss reconciliation, then compares Logistic and scorecard baselines with XGBoost and a SHAP-guided six-feature EBM across a 2020–2023 forward benchmark. I also tested whether an LLM explains risk more faithfully when it is given formal SHAP or EBM attribution, and packaged the evidence in a public-safe Streamlit dashboard.

## 2-minute walkthrough

The development sample contains 700,000 loans from 2006–2019, with 699,620 observable for the 12-month target and 1,359 defaults. I defined default as 180+ DPD or specified terminal credit events, measured EAD at first default, reconciled the Release 47 loss equation, and used Original UPB separately as the ex-ante EL exposure proxy.

The Logistic baseline was strong internally at 0.8207 AUC but declined to 0.6450 pooled forward, with large annual calibration and population shifts. XGBoost improved pooled forward AUC to 0.6611, but not consistently each year. TreeSHAP on the raw XGBoost margin identified six features representing 90.8148% of grouped importance. A zero-interaction EBM using those six features achieved 0.6752 pooled forward AUC, although development evidence was weaker and instability remained.

Finally, I separated risk prediction from language generation. The LLM never calculates PD: it verbalizes formal SHAP or EBM attribution. In a 384-call FREE versus GROUNDED audit, grounded explanations achieved perfect fidelity on the predefined identity, rank, direction, and stability metrics, while FREE Grounding@3 was about 0.53. That is fidelity to model attribution, not causal or real-world explanation accuracy.

## 5-minute technical walkthrough

1. **Data contract:** Release 47 schema, 2006–2023 archives, cutoff and key validation.
2. **Targets:** First Payment Date anchor, 12-month default, measured-at-default EAD, reconciled Actual Loss, clipped LGD.
3. **Traditional backbone:** Logistic, WOE scorecard, hurdle LGD, deterministic EL exposure.
4. **Validation:** 2006–2019 development, 2020–2023 forward benchmark, annual/pool metrics, calibration, O/E, PSI.
5. **Challengers:** temporal-fold XGBoost, TreeSHAP raw-margin explanation, 12→6 selection, zero-interaction EBM.
6. **LLM audit:** formal attribution → structured context → DeepSeek → strict schema → deterministic audit; paired FREE/GROUNDED design.
7. **Integrity:** preserve negative results—LGD R², inconsistent XGBoost annual gains, attribution drift, and failed macro satellite.

## Recommended dashboard demo flow

1. Project Overview
2. Model Validation
3. XGBoost & SHAP
4. Explainable Boosting Machine
5. LLM Explanation Audit
6. Case Explorer

Start with the research question and frozen evidence, not the code directory. Use Case Explorer last to make the model-specific explanation scales concrete.

## Key design decisions

- Anchor the target at First Payment Date to make a consistent origination-time prediction contract.
- Use only origination-time predictors to avoid outcome leakage.
- Keep measured-at-default EAD separate from Original UPB used for ex-ante EL.
- Freeze challenger designs before their forward passes.
- Explain raw model score spaces, not downstream calibrated PD.
- Use zero EBM interactions to preserve additive readability.
- Treat the LLM as a narrative interface, never as the risk model.
- Compare FREE and GROUNDED under the same provider/model/schema/cases.

## Likely interview questions

### 1. Why Freddie Mac?

It provides longitudinal mortgage performance across multiple regimes with origination, delinquency, termination, balance, and loss fields suitable for auditable credit-risk research.

### 2. Why Release 47?

It was the frozen current release for the project, with a 2026-03-31 performance cutoff and updated schema conventions that required explicit migration and validation.

### 3. How did you define 12-month default?

From First Payment Date through month +11: first occurrence of 180+ DPD or Zero Balance Code 02, 03, 09, or 15.

### 4. Why 180+ DPD?

It is a severe delinquency threshold aligned with the frozen project contract. Terminal credit events capture defaults that may not first appear as 180+ DPD.

### 5. Why anchor at First Payment Date?

It creates a consistent origination-time horizon and ensures feature availability before outcomes.

### 6. How did you avoid leakage?

PD features are restricted to the frozen origination whitelist. Monthly performance, future balances, default, and loss variables are excluded from model inputs.

### 7. Why Original UPB for ex-ante EL?

It is deterministically known at the prediction anchor. EAD at default is a future realized quantity and is used separately for realized-loss/LGD analysis.

### 8. How did you reconcile Actual Loss?

I implemented Freddie Mac’s Release 47 signed-field equation and matched 134/134 official records within $0.01.

### 9. Why Logistic?

It is a transparent statistical baseline with interpretable direction and calibration diagnostics.

### 10. Why a scorecard?

WOE bins and points provide traditional operational interpretability and a useful contrast with nonlinear models.

### 11. Why did Logistic degrade forward?

The evidence shows population and calibration shift across regimes. I do not make a single causal attribution; PSI is descriptive, not causal.

### 12. What is PSI?

PSI summarizes distribution change between a development reference and a monitoring population. It does not measure outcome causality or model quality by itself.

### 13. Why XGBoost?

It is a strong nonlinear challenger capable of thresholds and interactions absent from Logistic, while remaining compatible with TreeSHAP.

### 14. Why no SMOTE?

Synthetic samples can distort probability calibration and temporal structure. The project used weighting/tuning and rare-event metrics on observed loans.

### 15. Why PR-AUC?

With rare defaults, PR-AUC shows precision–recall performance relative to a low-prevalence baseline and complements ROC-AUC.

### 16. Why SHAP?

TreeSHAP provides additive local/global attribution for the fitted XGBoost score and supports feature-selection and stability diagnostics.

### 17. What exactly does TreeSHAP explain?

The raw XGBoost margin. Isotonic calibration is downstream and is not decomposed by Phase 5 SHAP values.

### 18. What are SHAP’s limitations?

It is model-specific, non-causal, correlation-sensitive, and can change across regimes. LTV/CLTV correlation can redistribute attribution.

### 19. Why reduce 12 features to 6?

The six reached 90.8148% of grouped development SHAP importance under the frozen rule, giving a 50% reduction suitable for a simpler EBM.

### 20. Why EBM?

It provides nonlinear main effects with direct additive score decomposition, bridging Logistic simplicity and tree-model flexibility.

### 21. Why zero interactions?

Zero interactions preserve a compact additive contract and avoid expanding explanation complexity. It is a deliberate simplification, not proof that interactions do not matter.

### 22. Why did EBM development performance fall?

The six-feature additive specification sacrifices features and implicit tree interactions. The comparison also uses temporal OOF evidence rather than Logistic’s identical split design.

### 23. Why was EBM forward pooled AUC higher?

Its simpler shape functions happened to rank the pooled forward benchmark better. That single benchmark does not prove universal superiority, and temporal instability remained.

### 24. Why is LGD R² low?

Realized mortgage severity depends on disposition, timing, recoveries, expenses, collateral, and censoring not fully captured by the available simplified predictors.

### 25. Why is the LLM not predicting PD?

Separating prediction from language preserves the formal model as the numeric source of truth and makes narrative fidelity auditable.

### 26. What is FREE versus GROUNDED?

FREE receives values and prediction and infers drivers. GROUNDED also receives formal SHAP/EBM attribution and must verbalize it.

### 27. Why did GROUNDED reach 1.0?

The structured context directly supplied the reference drivers, and the frozen schema/audit enforced identity, rank, direction, and stability under a narrow task.

### 28. Is that 100% real-world explainability?

No. It is perfect fidelity on predefined benchmark metrics relative to supplied formal attribution. Attribution itself is model-specific and non-causal.

### 29. What would you improve next?

Add a new genuinely blind future vintage, richer and better-censored LGD drivers, subgroup/fairness analysis, challenger calibration monitoring, and provider-independent narrative evaluation.

### 30. What is required for production deployment?

Governed data pipelines, independent validation, fairness/compliance review, decision-policy separation, monitoring thresholds, access controls, incident management, approval workflows, and prospective evidence beyond this research sample.

## Trap questions

### Is 2020–2023 an untouched holdout?

For Phase 2 it was initially untouched OOT. After Phase 3 it became a previously-opened forward benchmark. Later designs were frozen before forward scoring, but it is not globally blind.

### Does SHAP explain calibrated PD?

No. It explains the raw XGBoost margin; isotonic calibration is downstream.

### Do EBM terms decompose calibrated PD?

No. They decompose the raw EBM logit; Platt calibration is downstream.

### Does GROUNDED 1.0 mean the explanation is always correct?

No. It means perfect frozen-benchmark fidelity to formal attribution on predefined metrics, not causal or universal correctness.

## Weaknesses / limitations

Rare defaults, sample-data scope, previously-opened forward years, temporal regime change, modest LGD performance, exposure proxy use, correlated features, non-causal attribution, additive simplification, failed macro satellite, provider drift, API reproducibility, and no production underwriting validation.
