# AI-Augmented Mortgage Credit Risk Analytics

Traditional credit-risk modelling, explainable machine learning, and grounded LLM explanations on Freddie Mac mortgage data.

This repository is an end-to-end research platform for mortgage credit risk. It starts with a versioned data and target contract, reconciles realized loss, builds PD/LGD/EAD/EL baselines, evaluates temporal degradation, adds nonlinear and glass-box challengers, audits formal model attribution, and tests whether an LLM becomes a more faithful explanation interface when it is grounded in that attribution.

> Research and educational use only. The project does not generate lending approval or rejection decisions and is not a production underwriting system.

## Overview

The study uses the Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47. The development population covers 2006–2019; 2020–2023 is a forward benchmark. Of 700,000 development loans, 699,620 have a complete 12-month observation window and 1,359 meet the frozen default definition.

The project answers four connected research questions:

1. How well do traditional mortgage credit-risk models generalize across time?
2. Does nonlinear XGBoost materially improve discrimination under forward regime shift?
3. Can SHAP-guided feature selection support a simpler glass-box EBM while retaining useful predictive performance?
4. Does grounding an LLM in formal model attribution improve explanation fidelity and stability relative to free attribution?

## Why This Project

Credit-risk models are useful only when their targets, validation design, calibration, and explanations are auditable. A high internal AUC alone does not establish temporal robustness. A readable LLM narrative alone does not establish faithfulness to the model. This project therefore treats data contracts, forward validation, formal attribution, and explanation fidelity as parts of one research system rather than independent demonstrations.

## Key Results

| Evidence | Development | Forward pooled | Interpretation |
|---|---:|---:|---|
| Logistic AUC | 0.820692 | 0.645034 | Strong internal discrimination, material temporal degradation |
| WOE scorecard AUC | 0.693342 | 0.602167 | Lower discrimination, direct traditional interpretability |
| Calibrated XGBoost AUC | 0.827657¹ | 0.661144 | Small pooled forward gain over Logistic; annual gains were inconsistent |
| Calibrated six-feature EBM AUC | 0.735427¹ | 0.675217 | Highest pooled forward AUC in this benchmark; weaker development evidence |

¹ Logistic development evidence and XGBoost/EBM temporal out-of-fold development evidence are not identical evaluation designs. Development AUCs should not be read as a controlled head-to-head uplift. The pooled forward benchmark is the more comparable cross-model evidence.

Additional frozen findings:

- SHAP-guided selection reduced 12 origination features to 6 while retaining 90.8148% of grouped mean absolute SHAP importance.
- Release 47 Actual Loss reconciliation passed for 134 of 134 official records at a $0.01 tolerance.
- Development exposure was $148.911 billion; modeled Expected Loss was $96.923 million, or 0.065088% of exposure.
- The combined LGD hurdle model had MAE 0.2322, RMSE 0.2826, and R² 0.1414. The modest R² is retained as a limitation.
- GROUNDED LLM explanations achieved 1.0000 on the preregistered feature-identity, direction, rank, and repeated-run stability measures relative to supplied formal attribution.
- FREE explanations achieved risk/protective Grounding@3 of 0.5259/0.5278, direction agreement of 0.7113, and risk/protective Top-3 stability Jaccard of 0.6615/0.6608.
- Every displayed paired-bootstrap confidence interval for GROUNDED minus FREE was above zero within the frozen benchmark.

## Architecture

```mermaid
flowchart TD
    A[Freddie Mac Release 47 data] --> B[Schema and data contract]
    B --> C[Default, EAD, Actual Loss, LGD targets]
    C --> D[PD, LGD, EAD, Expected Loss]
    D --> E[Temporal validation, calibration, PSI]
    E --> F[XGBoost challenger]
    F --> G[TreeSHAP on raw XGBoost margin]
    G --> H[SHAP-guided feature selection]
    H --> I[Six-feature EBM]
    I --> J[Formal model attribution]
    J --> K[Grounded LLM narrative]
    K --> L[FREE vs GROUNDED fidelity audit]
    L --> M[Streamlit risk analytics dashboard]
```

## Data

| Item | Frozen contract |
|---|---|
| Dataset | Freddie Mac Single-Family Loan-Level Dataset Sample |
| Release | 47, released 2026-07-29 |
| Vintages | 2006–2023 |
| Development | 2006–2019 |
| Forward benchmark | 2020–2023 |
| Performance cutoff | 2026-03-31 |
| Development panel | 700,000 loans |
| 12-month observable | 699,620 loans |
| 12-month defaults | 1,359 |

Freddie Mac data is not redistributed. Users who reproduce the research must obtain the sample archives from Freddie Mac and comply with the applicable data terms.

## Target Definitions

The frozen target contract is documented in [docs/TARGET_CONTRACT.md](docs/TARGET_CONTRACT.md).

- **PD target:** `default_12m`, anchored at First Payment Date and observed from the anchor month through month +11.
- **Default event:** 180+ days past due or Zero Balance Code 02, 03, 09, or 15. A later cure does not revoke an observed default.
- **EAD at default:** Current Actual UPB at the first default month, with Zero Balance Removal UPB as the terminal-zero fallback.
- **Ex-ante EL exposure proxy:** Original UPB. It is not the same quantity as EAD measured at default.
- **LGD:** Actual Loss divided by EAD at default. Model output is clipped to the frozen 0–1.10 range.

### Actual Loss reconciliation

Release 47 uses:

```text
Actual Loss = Zero Balance Removal UPB
            + Net Sales Proceeds
            + Delinquent Accrued Interest
            + Total Expenses
            + MI Recoveries
            + Non-MI Recoveries
```

Recoveries and gains are negative; expenses and losses are positive. Modification Costs are preserved separately and are not summed as a monthly loss term. The implementation reconciled 134/134 official Actual Loss records within $0.01.

## Traditional Risk Models

- **Logistic PD:** interpretable coefficient-based baseline with strong internal discrimination and material forward degradation.
- **WOE scorecard:** traditional points-based representation with lower discrimination but transparent bins and score contributions.
- **LGD hurdle model:** separates positive-loss incidence from severity. Combined R² is approximately 0.14 and is not presented as strong explanatory performance.
- **EAD/EL:** EAD at default is measured for realized-loss analysis; deterministic Original UPB is used as the ex-ante portfolio exposure proxy for EL.

## Temporal / Forward Validation

For the Phase 2 traditional baseline, 2020–2023 was initially untouched out-of-time data. After Phase 3 it became a previously-opened forward benchmark. Later XGBoost, SHAP, and EBM designs were frozen before their forward scoring, but this repository does not describe 2020–2023 as a globally blind holdout.

The Logistic pooled forward AUC fell from internal 0.820692 to 0.645034. Annual calibration and discrimination varied materially. Pooled calibration can mask year-specific drift.

Population Stability Index diagnostics showed population shift in Interest Rate, DTI, Channel, and Loan Purpose, among other features. PSI describes distribution change; it does not establish that a feature caused model failure.

## XGBoost Challenger

XGBoost is a nonlinear challenger trained with frozen origination-time features and temporal development folds. Its calibrated pooled forward AUC was 0.661144 versus 0.645034 for Logistic. The improvement was small at the pooled level and inconsistent across individual years, so the evidence does not support a claim that XGBoost universally dominates Logistic.

No synthetic oversampling or SMOTE was used. Rare-event evaluation includes ROC-AUC, PR-AUC, KS, Brier score, calibration, and observed/expected diagnostics.

## SHAP Explainability

Phase 5 TreeSHAP explains the **raw XGBoost margin**, not the downstream isotonic-calibrated PD. Global grouped importance selected:

1. `original_interest_rate`
2. `credit_score`
3. `original_cltv`
4. `original_dti`
5. `original_ltv`
6. `original_loan_term`

The 12→6 reduction removed 50% of the original features while retaining 90.8148% of grouped importance.

SHAP limitations are explicit: attribution is model-specific and non-causal; correlated features can redistribute credit; LTV and CLTV are correlated; dependence shapes are associations with fitted score; and attribution rank changed across forward regimes, especially for Interest Rate.

## SHAP-Guided Feature Selection

The feature-selection procedure is a method-inspired adaptation of Schwartz, Wang, and Fang (2025): a black-box XGBoost model supplies SHAP evidence, which guides a reduced feature set for a glass-box model. This is not an exact replication; the dataset, target, validation design, thresholds, and final model specification are project-specific.

## Explainable Boosting Machine

The final EBM uses six features, zero interactions, and Platt calibration:

```text
raw EBM logit = intercept + f1(rate) + f2(FICO) + f3(CLTV)
                           + f4(DTI) + f5(LTV) + f6(term)
```

Native EBM term contributions decompose the **raw EBM logit**, not the Platt-calibrated PD. The six-feature EBM achieved the highest pooled forward AUC among evaluated models in this benchmark (0.675217), while its development evidence was weaker than XGBoost and temporal instability remained. This is not a claim of universal superiority.

## Grounded LLM Risk Analyst

The LLM does not predict default, calculate PD, or replace SHAP/EBM. Formal models produce the prediction and attribution. The LLM is only a constrained narrative interface:

```text
formal prediction → formal attribution → structured context
                  → DeepSeek narrative → deterministic audit
```

The frozen provider/model configuration is DeepSeek `deepseek-v4-flash`, reasoning effort `none`, strict JSON Schema, versioned prompts, and deterministic semantic checks.

## Free vs Grounded LLM Audit

- **FREE:** input values plus prediction; the LLM independently infers drivers.
- **GROUNDED:** the same input plus formal attribution; the LLM verbalizes supplied drivers.
- **Reference explanations:** TreeSHAP for XGBoost and native term contributions for EBM.

Providing formal attribution substantially improved LLM alignment with reference model attribution within this benchmark. A score of 1.0000 means perfect fidelity on the predefined benchmark measures of feature identity, rank, direction, and repeated-run stability. It does not mean that the explanation is universally correct, causal, or suitable as a lending rationale.

The design is a method-inspired adaptation of Geng et al. (2026), not an exact replication. The project uses Freddie Mac data, two formal model families, minimized structured contexts, frozen prompt hashes, and a deterministic audit tailored to this research contract.

## Stress Testing

| Scenario | Stressed PD | Stressed LGD | Expected Loss |
|---|---:|---:|---:|
| Base | 0.2243% | 25.9926% | $96.923m |
| Mild | 0.6309% | 36.7402% | $385.300m |
| Severe | 1.4563% | 58.5612% | $1.418bn |
| Reverse Stress | 0.4486% | 51.9851% | $387.692m |

The retained macro satellite produced non-economic adverse directions and was therefore not treated as a reliable primary stress engine. This failed diagnostic is retained rather than hidden.

## Streamlit Dashboard

The nine-page dashboard presents the frozen research chain, model validation, explanations, stress results, anonymous cases, and optional local scoring.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

See [docs/DASHBOARD_GUIDE.md](docs/DASHBOARD_GUIDE.md) and [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Public Demo Mode

Public Demo Mode is the default. It requires no Freddie Mac raw data, processed panel, serialized model artifacts, `.env`, API key, or loan identifiers. It provides Overview, Credit Risk Backbone, Model Validation, XGBoost/SHAP, EBM, LLM Audit, Stress Testing, and Case Explorer views from small tracked artifacts.

## Local Live Mode

When the frozen XGBoost and EBM artifacts, preprocessors, calibrators, specifications, and selection manifest are present and hash-valid, the dashboard enables local scoring and formal attribution. If `DEEPSEEK_API_KEY` is configured, a grounded explanation can be requested only by an explicit button click. No API call occurs on startup or widget changes.

## Reproducing the Research

Reproduction is organized into three levels:

1. **Public Demo:** tracked aggregate artifacts only; no data or API access.
2. **Model Reproduction:** locally obtained Freddie Mac sample archives and the versioned tools/configuration.
3. **LLM Experiment:** explicit DeepSeek credentials and external API usage; never run by default.

Commands, order, freeze points, and expected outputs are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). The current implementation source of truth is `src/`, `tools/`, `config/`, `prompts/`, and tracked frozen outputs.

## Repository Structure

```text
app.py                    Streamlit entry point
pages/                    Dashboard pages
src/                      Data contracts, targets, models, audit, dashboard adapters
tools/                    Reproduction and validation entry points
config/                   Frozen modelling and experiment configuration
prompts/                  Versioned FREE and GROUNDED prompt templates
outputs/phase2–phase9/    Frozen aggregate evidence and public demo assets
tests/                    Model, target, audit, and dashboard contract tests
docs/                     Research, reproducibility, release, and career documentation
```

## Limitations

- The Freddie Mac sample dataset is not the full mortgage market.
- Twelve-month defaults are rare: 1,359 among 699,620 observable development loans.
- After Phase 3, 2020–2023 is a previously-opened forward benchmark, not a globally blind holdout.
- Temporal regime shift affects discrimination, calibration, population distributions, and attribution rank.
- Combined LGD R² is approximately 0.14.
- Original UPB is an ex-ante exposure proxy, not EAD measured at default.
- LTV and CLTV correlation complicates feature attribution.
- SHAP and EBM explanations are model-specific and non-causal.
- The zero-interaction EBM is an additive simplification.
- The macro satellite produced non-economic directions and is not the primary stress engine.
- DeepSeek provider behavior and model aliases can drift.
- LLM grounding measures fidelity to formal attribution, not causal truth.
- External API experiments have cost, availability, and reproducibility constraints.
- The system is not a production underwriting model.

## Security and Ethics

- No Freddie Mac loan identifiers are included in public outputs.
- Raw Freddie Mac data and local processed panels are not tracked.
- API credentials and request authorization headers are not tracked.
- LLMs are used only as model-explanation interfaces.
- The dashboard does not produce lending decisions.

## Data & Licensing

Code in this repository is distributed under the [MIT License](LICENSE). The repository is independently extended research based in part on the traditional credit-risk framework and concepts in the upstream project [Jane511/mortgage-credit-risk-pd-lgd-ead](https://github.com/Jane511/mortgage-credit-risk-pd-lgd-ead), upstream baseline commit `2502cc8e841ec188bf4568e0d7f97476969d2a27`.

The upstream project is also distributed under the MIT License. Its license notice is preserved. See [NOTICE.md](NOTICE.md) for adapted components and major extensions.

Freddie Mac sample data is not included and must be obtained independently from the official source.

## References

- Schwartz, S., Wang, Q., & Fang, F. (2025). *Enhancing ML Models Interpretability for Credit Scoring*. arXiv:2509.11389. https://arxiv.org/abs/2509.11389
- Geng, W., Liu, D., Li, L., & Wang, Y. (2026). “Evaluating Large Language Models as Post Hoc Explainability Interfaces for Credit Risk Models.” *Expert Systems*, 43(8), e70351. https://doi.org/10.1111/exsy.70351
- Lundberg, S. M., & Lee, S.-I. (2017). “A Unified Approach to Interpreting Model Predictions.” *Advances in Neural Information Processing Systems*, 30.
- Freddie Mac. *Single-Family Loan-Level Dataset* and Release 47 documentation.

The two project-specific research adaptations above are method-inspired adaptations, not exact replications.

## Acknowledgements

This work acknowledges Freddie Mac for making the Single-Family Loan-Level Dataset available, the upstream MIT-licensed project for its traditional credit-risk starting framework, and the authors of the cited explainability research for the methodological inspiration used in the SHAP→EBM and grounded-LLM experiments.

## Further Reading

- [Final Research Report](docs/FINAL_RESEARCH_REPORT.md)
- [Project One-Pager](docs/PROJECT_ONE_PAGER.md)
- [Reproducibility Guide](docs/REPRODUCIBILITY.md)
- [Release Notes v1.0.0](docs/RELEASE_NOTES_v1.0.0.md)
- [Interview Guide](docs/INTERVIEW_GUIDE.md)
