# Changelog

## v1.0.0 — 2026-09-02

Initial public research release.

### Highlights

- Migrated ingestion and validation to Freddie Mac Release 47 for 2006–2023 sample vintages.
- Defined and validated the 12-month PD, measured-at-default EAD, Actual Loss, LGD, and ex-ante EL contracts.
- Added traditional Logistic and WOE scorecard baselines plus a two-stage LGD model.
- Added temporal/forward validation, calibration, PSI, and historical stress testing.
- Added a frozen XGBoost nonlinear challenger and TreeSHAP attribution.
- Reduced the origination feature set from 12 to 6 through grouped SHAP evidence.
- Added a six-feature, zero-interaction EBM with native additive explanations.
- Added a grounded DeepSeek explanation interface and deterministic semantic audit.
- Added a 384-call FREE versus GROUNDED explanation fidelity and stability benchmark.
- Added a nine-page public-safe Streamlit research dashboard.
- Added public-release validation, reproducibility, research, interview, and career materials.

### Research caveats retained

- Forward discrimination and calibration degrade across regimes.
- LGD explanatory performance remains modest.
- XGBoost annual improvement is inconsistent.
- EBM development evidence is weaker despite the highest pooled forward AUC in this benchmark.
- The macro satellite produced non-economic directions and is not the primary stress engine.
- Formal attribution and LLM narratives are model-specific and non-causal.
