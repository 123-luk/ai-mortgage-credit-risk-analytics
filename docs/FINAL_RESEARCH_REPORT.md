# Final Research Report

## 1. Executive Summary

This research develops an auditable mortgage credit-risk platform on the Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47. It links data contracts, target engineering, traditional risk components, temporal validation, nonlinear and glass-box challengers, formal attribution, grounded LLM narratives, explanation-fidelity testing, stress analysis, and a public-safe dashboard.

The principal finding is not that one algorithm dominates. Logistic discrimination degraded materially from internal to forward evaluation; XGBoost delivered only a small and annually inconsistent pooled forward gain; a six-feature EBM achieved the highest pooled forward AUC in this benchmark despite weaker development evidence; and formal attribution grounding substantially improved LLM fidelity relative to a FREE condition. Temporal instability and model-specific explanation limits remain.

## 2. Research Questions

- **RQ1:** How well do traditional mortgage credit-risk models generalize across time?
- **RQ2:** Does nonlinear XGBoost materially improve discrimination under forward regime shift?
- **RQ3:** Can SHAP-guided feature selection support a simpler glass-box EBM while retaining useful predictive performance?
- **RQ4:** Does grounding an LLM in formal model attribution improve explanation fidelity and stability relative to free attribution?

## 3. Data

The data is the Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47, released 2026-07-29 with a 2026-03-31 performance cutoff. Vintages 2006–2019 form development; 2020–2023 form the forward benchmark. The development panel has 700,000 rows, of which 699,620 are 12-month observable. The observable population contains 1,359 defaults (0.194248%).

Raw archives and processed loan-level panels are local-only and are not distributed.

## 4. Target Contract

`default_12m` is anchored at First Payment Date and observes the anchor month through month +11. Default occurs at 180+ DPD or terminal Zero Balance Code 02, 03, 09, or 15; cure does not revoke a prior default.

EAD at default is Current Actual UPB at first default with Zero Balance Removal UPB as terminal-zero fallback. LGD is Actual Loss divided by EAD at default, with model output clipped to 0–1.10. Original UPB is used separately as the deterministic ex-ante EL exposure proxy.

The Release 47 Actual Loss equation sums Zero Balance Removal UPB, Net Sales Proceeds, Delinquent Accrued Interest, Total Expenses, MI Recoveries, and Non-MI Recoveries. Recoveries/gains are negative and expenses/losses positive. Modification Costs are not summed as monthly loss. The implementation reconciled 134/134 official records within $0.01.

## 5. Data Engineering

ZIP-direct, selective, chunked ingestion validates archive membership, file names, column counts, key uniqueness, performance ordering, and cutoff compliance. Development and forward panels have separate manifests and hashes. Origination-only predictors are enforced for PD models; realized performance and loss fields are excluded from prediction features.

## 6. Traditional Credit-Risk Models

Logistic PD achieved internal AUC 0.820692 and KS 0.492033. The WOE scorecard achieved internal AUC 0.693342 and KS 0.304714. The scorecard sacrifices discrimination for transparent bins, points, and grades.

The LGD hurdle separates positive-loss incidence from positive severity. Combined MAE was 0.2322, RMSE 0.2826, and R² 0.1414. This is modest performance and is retained as a central limitation.

Development Expected Loss was $96.923 million on $148.911 billion Original UPB exposure, an EL rate of 0.065088%.

## 7. Temporal / Forward Validation

RQ1 is answered by material degradation. Logistic pooled forward AUC was 0.645034, well below internal evidence. Calibration slopes and observed/expected ratios varied sharply by year; pooled values masked annual behavior.

The 2020–2023 period was untouched for the Phase 2 baseline, then became previously-opened after Phase 3. Later challenger designs were frozen before their forward passes, but the period is not a globally blind holdout.

PSI identified population shift in Interest Rate, DTI, Channel, Loan Purpose, and other features. Interest Rate PSI was particularly large in several years. PSI is descriptive distribution evidence, not causal proof of model failure.

## 8. XGBoost Challenger

The nonlinear challenger used the same 12 origination-time features, temporal development folds, and no synthetic oversampling. Calibrated pooled forward AUC was 0.661144 and KS 0.275704, compared with Logistic 0.645034 and 0.238362. This is a small pooled discrimination improvement; annual improvement was inconsistent. RQ2 therefore receives a qualified answer rather than a dominance claim.

## 9. SHAP Explainability

TreeSHAP decomposes the raw XGBoost margin. Isotonic calibration is downstream and is not the explanation target. Global, dependence, local, fold-stability, and forward-rank diagnostics were frozen.

Attribution is sensitive to correlated predictors, model specification, and regime. It is not causal. LTV and CLTV correlation is a particular interpretive caveat. Interest Rate attribution rank shifted materially in forward regimes.

## 10. SHAP-Guided Feature Selection

Grouped mean absolute SHAP retained six features: original interest rate, credit score, original CLTV, original DTI, original LTV, and original loan term. These represented 90.8148% of grouped importance, reducing the original feature count by 50%.

The design is a method-inspired adaptation of Schwartz, Wang, and Fang (2025), not an exact replication.

## 11. Explainable Boosting Machine

The final EBM-M uses six features, zero interactions, and downstream Platt calibration. Native main-effect terms reconstruct the raw EBM logit. They do not decompose calibrated PD.

Development AUC was 0.735427 and pooled forward AUC 0.675217, the highest pooled forward AUC among evaluated models in this benchmark. Development evidence was weaker than XGBoost and temporal instability remained. RQ3 is supported in the limited sense that SHAP-guided reduction produced a compact glass-box model with useful forward performance—not in the sense of universal superiority.

## 12. Grounded LLM Risk Analyst

Formal models predict PD and produce attribution. The LLM neither calculates PD nor replaces SHAP/EBM. Structured XGBoost/SHAP or EBM contexts are sent to DeepSeek `deepseek-v4-flash` under frozen model-specific prompts, reasoning `none`, strict JSON Schema, and deterministic audit.

## 13. Free vs Grounded Explanation Audit

FREE receives features plus prediction and infers drivers. GROUNDED receives the same information plus formal attribution and verbalizes supplied drivers. TreeSHAP and EBM native terms are reference explanations, not causal truth.

Across the frozen benchmark, GROUNDED risk/protective Grounding@3, direction, rank, and repeated-run stability were 1.0000. FREE risk/protective Grounding@3 was 0.5259/0.5278; direction agreement was 0.7113; risk/protective Top-3 stability Jaccard was 0.6615/0.6608. All displayed paired-bootstrap confidence intervals for GROUNDED minus FREE were above zero.

RQ4 is supported within this sample: formal attribution substantially improved alignment with formal reference attribution. The 1.0000 result is benchmark fidelity, not universal explanation accuracy. The design is a method-inspired adaptation of Geng et al. (2026), not an exact replication.

## 14. Stress Testing

Historical stress EL was $96.923m Base, $385.300m Mild, $1.418bn Severe, and $387.692m Reverse Stress. The Mild and Reverse scenarios include explicit project assumptions. The annual macro satellite produced non-economic adverse directions and was rejected as the primary stress engine.

## 15. Dashboard

The nine-page Streamlit dashboard integrates Overview, Risk Backbone, Validation, XGBoost/SHAP, EBM, LLM Audit, Stress, anonymous Case Explorer, and optional local scoring. Public Mode reads 58 manifest-validated assets totaling about 1.3 MB and requires no raw data, processed panel, artifacts, or API credentials.

## 16. Limitations

The sample is not the full mortgage market; defaults are rare; 2020–2023 is previously-opened after Phase 3; regimes shift; LGD R² is low; Original UPB is a proxy rather than measured-at-default EAD; LTV/CLTV are correlated; attribution is non-causal; the EBM is additive; the macro satellite failed economic-direction checks; provider aliases can drift; external API experiments are not perfectly reproducible; and none of the models is production underwriting evidence.

## 17. Conclusion

The project demonstrates why model evaluation, simplification, and communication should be governed by explicit contracts. Forward evidence challenges the comfort of internal performance; formal attribution supports a compact glass-box challenger; and attribution grounding converts the LLM from an autonomous driver generator into a substantially more faithful narrative interface. The result is an auditable research framework rather than a lending decision engine.

## 18. References

- Schwartz, S., Wang, Q., & Fang, F. (2025). *Enhancing ML Models Interpretability for Credit Scoring*. arXiv:2509.11389. https://arxiv.org/abs/2509.11389
- Geng, W., Liu, D., Li, L., & Wang, Y. (2026). “Evaluating Large Language Models as Post Hoc Explainability Interfaces for Credit Risk Models.” *Expert Systems*, 43(8), e70351. https://doi.org/10.1111/exsy.70351
- Lundberg, S. M., & Lee, S.-I. (2017). “A Unified Approach to Interpreting Model Predictions.” *NeurIPS*, 30.
- Freddie Mac. *Single-Family Loan-Level Dataset*, Release 47 documentation.

## 19. Open-Source Attribution

This is an independently extended implementation based in part on the MIT-licensed traditional framework in `Jane511/mortgage-credit-risk-pd-lgd-ead`, baseline commit `2502cc8e841ec188bf4568e0d7f97476969d2a27`. The upstream license is preserved. Major extensions are documented in [NOTICE.md](../NOTICE.md).
