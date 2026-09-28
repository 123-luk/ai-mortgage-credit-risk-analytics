# AI-Augmented Mortgage Credit Risk Analytics

[![CI](https://github.com/123-luk/ai-mortgage-credit-risk-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/123-luk/ai-mortgage-credit-risk-analytics/actions/workflows/ci.yml)

End-to-end mortgage credit-risk modelling and validation with explainable ML and audited LLM narratives.

This recruiter-facing, reproducible research package uses Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47. It connects target governance, traditional PD/LGD/EL baselines, temporal validation, explainable challengers, stress diagnostics, and a public-safe Streamlit dashboard.

> Research and educational use only. The project does not generate lending decisions and is not a production underwriting system.

## Quick Links

- [Final Research Report](docs/FINAL_RESEARCH_REPORT.md)
- [Reproducibility Guide](docs/REPRODUCIBILITY.md)
- [Dashboard Guide](docs/DASHBOARD_GUIDE.md)
- [Target Contract](docs/TARGET_CONTRACT.md)
- [Frozen v1.0.0 Release](https://github.com/123-luk/ai-mortgage-credit-risk-analytics/releases/tag/v1.0.0)

## At a Glance

| Evidence | Result | Risk interpretation |
|---|---:|---|
| Observable development population | 699,620 loans | 2006–2019 development; 1,359 frozen 12-month defaults |
| Forward benchmark | 2020–2023 | Previously opened after Phase 3; not a globally blind holdout |
| Logistic pooled forward AUC | 0.6450 | Material degradation from 0.8207 internal AUC |
| XGBoost pooled forward AUC | 0.6611 | Modest pooled gain; annual gains were inconsistent |
| Six-feature EBM pooled forward AUC | 0.6752 | Highest in this benchmark; weaker development evidence and temporal instability remain |
| SHAP-guided reduction | 12 → 6 features | Retained 90.8148% of grouped mean absolute SHAP importance |
| Combined LGD R² | 0.1414 | Modest explanatory performance, retained as a limitation |

Secondary explanation-audit result: GROUNDED fidelity to supplied formal attribution was **1.0000 on the predefined benchmark contract**. This is not real-world explanation accuracy or causal validation.

## What I Built

### Upstream foundation

This work starts from the MIT-licensed [Jane511/mortgage-credit-risk-pd-lgd-ead](https://github.com/Jane511/mortgage-credit-risk-pd-lgd-ead) project at baseline commit `2502cc8e841ec188bf4568e0d7f97476969d2a27`. Adapted elements include the traditional mortgage credit-risk starting framework, earlier PD/LGD/EAD/EL concepts, and portions of the notebook/framework organization. The upstream contribution is preserved in [LICENSE](LICENSE) and detailed in [NOTICE.md](NOTICE.md).

### Implemented or extended in this repository

- Freddie Mac Release 47 migration and 2006–2023 ingestion/schema validation
- Frozen data, target, loss-sign, and feature contracts
- Official Actual Loss reconciliation: 134/134 records within $0.01
- 2006–2019 development and 2020–2023 forward-benchmark architecture
- Logistic PD, WOE scorecard, Release 47 LGD hurdle, deterministic EL exposure, calibration, O/E, and PSI
- Stress-testing diagnostics, including retention of a failed macro-satellite direction check
- Temporal XGBoost challenger and TreeSHAP attribution of the raw XGBoost margin
- SHAP-guided 12→6 feature selection as a method-inspired adaptation of Schwartz et al. (2025)
- Six-feature, zero-interaction EBM with native raw-logit contributions
- Grounded LLM narrative interface and FREE versus GROUNDED fidelity/stability audit as a method-inspired adaptation of Geng et al. (2026)
- Deterministic explanation audits, public-safe Streamlit demo, automated tests, and public-release validation

This boundary describes an independently extended research package, not an entirely original methodology and not a claim that the upstream foundation was created here.

## Why It Matters for Risk and Model Validation

The central result is not that one algorithm wins. Internal discrimination overstated temporal robustness; calibration and rank ordering changed across years; an additive EBM ranked the pooled forward sample well but remained unstable; and readable language-model output required formal grounding and deterministic audit. The project therefore treats target governance, forward validation, calibration, model attribution, and explanation fidelity as one model-risk chain.

## Architecture

![Public Streamlit dashboard overview](docs/images/dashboard-overview.png)

```mermaid
flowchart LR
    A[Release 47 data] --> B[Schema and target contracts]
    B --> C[PD / LGD / EL baselines]
    C --> D[Temporal validation / O-E / PSI]
    D --> E[XGBoost challenger]
    E --> F[TreeSHAP raw margin]
    F --> G[12 to 6 feature selection]
    G --> H[Additive EBM raw logit]
    H --> I[Grounded narrative audit]
    I --> J[Public Streamlit demo]
```

The current implementation sources of truth are:

| Contract or component | Source of truth |
|---|---|
| Target and Release 47 loss contract | `src/targets.py` |
| Traditional baseline | `src/baselines.py` |
| WOE and scorecard | `src/woe.py`, `src/scorecard.py` |
| XGBoost and temporal validation | `src/challenger.py`, `src/phase3.py` |
| SHAP | `src/explainability.py` |
| EBM | `src/ebm.py` |
| LLM schema, grounding, and audit | `src/llm_*.py` |
| Dashboard | `app.py`, `src/dashboard_*.py`, `pages/` |

## Frozen Research Contract

### Targets and exposure

- **PD target:** `default_12m`, anchored at First Payment Date and observed from the anchor month through month +11.
- **Default event:** 180+ DPD or Zero Balance Code 02, 03, 09, or 15. A later cure does not revoke an observed default.
- **EAD at default:** measured exposure at first default, using Current Actual UPB with Zero Balance Removal UPB as the terminal-zero fallback.
- **Ex-ante EL exposure:** deterministic Original UPB proxy. No fitted EAD ML model is claimed.
- **LGD:** frozen Release 47 Actual Loss divided by EAD-at-default contract, with modelling output clipped to 0–1.10.

Actual Loss uses Zero Balance Removal UPB, signed Net Sales Proceeds, Delinquent Accrued Interest, Total Expenses, MI Recoveries, and Non-MI Recoveries. Recoveries/gains are negative and expenses/losses are positive. See [Target Contract](docs/TARGET_CONTRACT.md) for the field-level contract.

### Comparable evidence and caveats

| Model | Development AUC | Forward pooled AUC | Reading |
|---|---:|---:|---|
| Logistic | 0.820692 | 0.645034 | Strong internal evidence; material forward degradation |
| WOE scorecard | 0.693342 | 0.602167 | Lower discrimination; transparent bins and points |
| Calibrated XGBoost | 0.827657¹ | 0.661144 | Modest pooled gain over Logistic; inconsistent by year |
| Calibrated six-feature EBM | 0.735427¹ | 0.675217 | Highest pooled benchmark AUC; weaker development evidence |

¹ Logistic internal-test evidence and XGBoost/EBM temporal out-of-fold evidence are not identical designs. These development values are not a controlled head-to-head uplift comparison. A supplementary unified temporal comparison is a possible future extension, not part of this frozen study.

For the Phase 2 baseline, 2020–2023 was initially untouched out-of-time data. After Phase 3 it became a previously-opened forward benchmark. Later challenger designs were frozen before forward scoring, but the period is not described as a globally blind holdout.

## Explainability and LLM Boundary

- TreeSHAP explains the **raw XGBoost margin**; it does not directly decompose isotonic-calibrated PD.
- EBM native contributions explain the **raw EBM logit**; they do not directly decompose Platt-calibrated PD.
- Both are model-specific, non-causal, and correlation-sensitive. LTV/CLTV correlation can redistribute attribution, and feature rank changed across forward regimes.
- The LLM does not calculate PD or replace SHAP/EBM. It verbalizes supplied formal attribution under a frozen structured contract.
- GROUNDED = 1.0000 means perfect fidelity to supplied formal attribution under predefined feature-identity, rank, direction, and repeated-run stability metrics. It does not mean 100% accurate real-world credit-risk explanation.

Detailed methods and audit evidence live in [SHAP Methodology](docs/SHAP_METHODOLOGY.md), [EBM Methodology](docs/EBM_METHODOLOGY.md), and [LLM Explanation Audit](docs/LLM_EXPLANATION_AUDIT.md).

## Stress and Known Limitations

The combined LGD hurdle model achieved R² 0.1414. The retained annual macro satellite produced non-economic adverse directions and was not used as the primary stress engine. These failed or weak results are intentionally visible.

Additional limitations include rare defaults, sample-data scope, forward regime shift, pooled metrics masking annual drift, an additive zero-interaction EBM, provider/model drift, and external API reproducibility. None of the evidence establishes statistical superiority, causal feature effects, regulatory approval, deployment readiness for lending, or production underwriting fitness.

## Public Streamlit Demo

The nine-page dashboard presents the frozen research chain, validation, explanations, stress results, and anonymous cases.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Public Demo Mode is the default and needs no Freddie Mac raw data, processed panel, serialized model artifacts, `.env`, API key, or loan identifiers. Optional local scoring is enabled only when all frozen artifacts and manifests are present and hash-valid. A DeepSeek request requires a deployer-supplied secret and an explicit button click; no API call occurs on startup or widget changes.

Cloud deployment: select `123-luk/ai-mortgage-credit-risk-analytics`, branch `main`, entry point `app.py`, Python **3.12**, and leave **Secrets empty**. Public hosting is prepared; a live URL is pending account sign-in and verification.

Install `requirements-research.txt` separately for local scoring or model reproduction. See [Dashboard Guide](docs/DASHBOARD_GUIDE.md#public-deployment-readiness) for deployment steps and verification.

## Reproducing and Validating

Reproduction has three levels:

1. **Public Demo:** tracked aggregate artifacts only; no data or API access.
2. **Model Reproduction:** independently obtained Freddie Mac sample archives plus versioned tools/configuration.
3. **LLM Experiment:** explicit DeepSeek credentials and external API use; never run by default.

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest
python -m tools.validate_public_release
```

Full commands, ordering, and freeze gates are in [Reproducibility Guide](docs/REPRODUCIBILITY.md). CI runs only public-safe tests and release validation; it needs no raw data, model artifacts, credentials, or live API call.

## Repository Structure

```text
app.py                    Streamlit entry point
pages/                    Dashboard pages
src/                      Current contracts, models, audits, dashboard adapters
tools/                    Reproduction and validation entry points
config/                   Frozen modelling and experiment configuration
prompts/                  Versioned FREE and GROUNDED prompt templates
outputs/phase2–phase9/    Frozen aggregate evidence and public demo assets
tests/                    Contract, model, audit, and dashboard tests
docs/                     Methods, reproducibility, release, and career material
```

## Data, Licensing, and Citation

Freddie Mac data is not redistributed. Reproduction users must obtain the sample archives independently and comply with the applicable data terms.

Code is distributed under the [MIT License](LICENSE). The upstream Jane Wu copyright and permission notice are preserved. [NOTICE.md](NOTICE.md) records the upstream baseline, adapted foundation, current package author, and major extensions; [CITATION.cff](CITATION.cff) provides citation metadata for this independently extended research package.

## References

- Schwartz, S., Wang, Q., & Fang, F. (2025). *Enhancing ML Models Interpretability for Credit Scoring*. arXiv:2509.11389.
- Geng, W., Liu, D., Li, L., & Wang, Y. (2026). “Evaluating Large Language Models as Post Hoc Explainability Interfaces for Credit Risk Models.” *Expert Systems*, 43(8), e70351.
- Lundberg, S. M., & Lee, S.-I. (2017). “A Unified Approach to Interpreting Model Predictions.” *NeurIPS*, 30.
- Freddie Mac. *Single-Family Loan-Level Dataset* and Release 47 documentation.

The Schwartz and Geng designs are method-inspired adaptations, not exact replications.

## Further Reading

- [Project One-Pager](docs/PROJECT_ONE_PAGER.md)
- [Validation Framework](docs/VALIDATION_FRAMEWORK.md)
- [Interview Guide](docs/INTERVIEW_GUIDE.md)
- [Frozen v1.0.0 Release Notes](docs/RELEASE_NOTES_v1.0.0.md)
