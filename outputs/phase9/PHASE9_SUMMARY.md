# Phase 9 — Streamlit Risk Analytics Dashboard

Status: **PHASE 9 COMPLETE**

## Scope

Phase 9 adds a professional presentation and exploration layer over the frozen Phase 2–8 research.
It does not retrain a model, change the target contract, change feature selection, modify a frozen
prompt, rerun the Phase 8 benchmark, or start Phase 10.

## Architecture

- `app.py` is the Streamlit entry point and uses `st.navigation` / `st.Page`.
- Nine file-backed pages cover overview, risk backbone, validation, XGBoost/SHAP, EBM, LLM audit,
  stress testing, case exploration, and the optional local analyzer.
- `src/dashboard_data.py` centralizes project-relative, schema-validated public asset loading.
- `src/dashboard_components.py` centralizes the compact research UI and safety language.
- `src/dashboard_scoring.py` detects and verifies local freezes, then reuses the frozen formal-model
  scorers and attribution/additivity utilities.
- `src/dashboard_llm.py` exposes only the frozen Phase 7 grounded prompt path and is called only by
  an explicit user action.

## Public demo

The public demo requires no raw Freddie Mac data, processed loan panel, serialized model, `.env`,
API key, or loan identifier. Its 58 manifest-declared assets total 1,324,499 bytes. SHA-256,
project-relative path, and schema checks run before navigation. The dashboard loads only compact
Phase 8 summaries by default and loads a selected canonical case on demand.

## Local live mode

Live mode activates only after all Phase 4 and Phase 6 manifests/specifications/artifacts exist and
match their frozen hashes. The 12-field form uses aggregated development medians and ranges; values
outside the observed range are warned about and never clipped. XGBoost scoring, isotonic calibration,
TreeSHAP grouping/additivity, EBM scoring, Platt calibration, native terms, and raw-logit
reconstruction reuse existing source modules.

## Optional LLM

No API request occurs on startup, navigation, widget changes, or formal-model scoring. A request can
occur only when the user enables the optional control and presses the generation button. The adapter
validates `system_grounded_v3` and model-prompt hashes, reasoning effort `none`, strict JSON schema,
and deterministic audit. Missing credentials and provider failures use sanitized UI messages.

## Validation results

- Dependency: Streamlit 1.62.0 on Python 3.12.2.
- Demo assets: 58 / 58 hashes valid; zero loan-identifier, credential-value, or absolute-dashboard-path hits.
- Streamlit AppTest: 9 / 9 pages passed.
- Headless startup: HTTP 200; server stopped after the smoke test.
- Frozen scoring: XGBoost and EBM prediction parity passed.
- Attribution: TreeSHAP raw-margin and EBM raw-logit additivity passed.
- Tests: 142 passed, 0 failed, 3 existing SHAP pending-deprecation warnings.
- Git safety: diff check passed; LICENSE unchanged; `.env` ignored; no new file over 5 MB.

## Research limitations retained in the UI

- Logistic discrimination and calibration degrade on the 2020–2023 forward benchmark.
- XGBoost improvement is inconsistent across individual forward years.
- The six-feature EBM has lower development performance than calibrated XGBoost despite a higher
  pooled forward AUC in this benchmark.
- LGD explanatory power remains modest (combined R² approximately 0.14).
- The macro satellite produced non-economic adverse directions and is not used as the primary
  stress engine.
- LLM structured validity and benchmark audit success do not guarantee semantic perfection.
- The dashboard is a research tool, not a production underwriting system.
