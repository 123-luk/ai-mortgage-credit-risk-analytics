# Project One-Pager

## AI-Augmented Mortgage Credit Risk Analytics

Built an end-to-end mortgage credit-risk research platform on 699,620 observable Freddie Mac development loans, combining traditional PD/LGD/EAD modelling, temporal validation, explainable ML, and audited grounded LLM explanations.

## Problem

Internal model performance can overstate temporal robustness, black-box explanations can be unstable across regimes, and fluent LLM narratives can diverge from formal model attribution. The project evaluates all three risks in one auditable research chain.

## Dataset

- Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47
- Vintages 2006–2023; performance cutoff 2026-03-31
- Development 2006–2019: 700,000 loans; 699,620 observable; 1,359 defaults
- Forward benchmark 2020–2023

## Research Questions

1. How do traditional models generalize across time?
2. Does XGBoost materially improve forward discrimination?
3. Can SHAP support a smaller glass-box EBM?
4. Does formal attribution grounding improve LLM fidelity and stability?

## Methods

- Release 47 schema validation and 12-month target contract
- Logistic PD, WOE scorecard, LGD hurdle, EAD, and Expected Loss
- Annual and pooled forward validation, calibration, PSI, and stress testing
- Frozen XGBoost challenger and TreeSHAP raw-margin attribution
- SHAP-guided reduction from 12 to 6 features
- Six-feature, zero-interaction EBM with Platt calibration
- Grounded DeepSeek narrative interface and deterministic audit
- 384-call paired FREE versus GROUNDED benchmark

## Key Results

- Logistic AUC: 0.820692 internal → 0.645034 forward pooled
- XGBoost calibrated forward AUC: 0.661144
- EBM calibrated forward AUC: 0.675217
- SHAP selection: 12→6 features; 90.8148% grouped importance retained
- LGD combined R²: 0.1414
- EL: $96.923m on $148.911bn exposure
- Loss reconciliation: 134/134 at $0.01
- FREE risk/protective Grounding@3: 0.5259/0.5278
- GROUNDED identity/rank/direction/stability: 1.0000 within the frozen benchmark

## Architecture

```text
Release 47 → target contract → PD/LGD/EAD/EL → temporal validation
→ XGBoost → TreeSHAP → 12→6 → EBM → formal attribution
→ grounded LLM → fidelity audit → Streamlit dashboard
```

## What Was Added

The upstream MIT-licensed traditional framework was extended with Release 47 migration, 2006–2023 ingestion, the current target/loss contract, forward validation, PSI, stress, XGBoost, SHAP, feature selection, EBM, grounded LLM experiments, the fidelity audit, and the dashboard.

## Key Limitations

Rare defaults, previously-opened forward data after Phase 3, regime shift, modest LGD R², correlated LTV/CLTV, non-causal attribution, additive EBM simplification, an unreliable macro satellite, provider drift, and external API reproducibility.

## Tech Stack

Python, pandas, PyArrow, scikit-learn, statsmodels, XGBoost, SHAP, InterpretML, Pydantic, OpenAI-compatible SDK, DeepSeek, Matplotlib, Streamlit, pytest.

## Demo

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Public Demo Mode requires no raw data, processed panels, model artifacts, or API credentials.
