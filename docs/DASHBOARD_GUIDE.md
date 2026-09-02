# Phase 9 Streamlit Dashboard Guide

## Purpose

The dashboard is a research and model-analysis interface for the frozen Phase 2–8 mortgage credit
risk evidence. It presents PD/LGD/EAD/EL definitions, validation, XGBoost/SHAP, EBM, explanation
audit, stress testing, and anonymized cases. It does not generate a lending decision and is not a
production system.

## Start the dashboard

From the repository root, install the project requirements and run:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses Streamlit's multipage navigation. Public pages load only small tracked CSV,
JSON, Markdown, and PNG assets declared in `outputs/phase9/demo_asset_manifest.json`. The manifest
is validated at startup against project-relative paths and SHA-256 hashes.

## Public demo mode

Public demo mode is the default and remains available without:

- `data/raw/`;
- `data/processed/`;
- model artifacts;
- `.env` or API credentials; or
- loan identifiers and loan-level response archives.

The demo does not load the 384 Phase 8 response files at startup. It loads the compact frozen
summary, bootstrap, stability, completion, and pre-frozen qualitative-subset assets. Canonical
Case A–F reports are loaded only when selected.

## Local live mode

The Live Risk Analyzer becomes available only when both freeze manifests, both final model specs,
the Phase 4 preprocessor/model/isotonic calibrator, and the Phase 6 EBM/Platt bundle exist and match
their frozen hashes. Otherwise the page shows:

> Live model artifacts are not available in this environment. The public demo remains fully available.

The form accepts the 12 Phase 4 origination features. The EBM automatically consumes its frozen
six-feature subset. Values outside the observed development minimum/maximum are warned about but
not clipped. The input contract in `outputs/phase9/demo_feature_ranges.json` is based on aggregate
2006–2019 statistics and is only for UI ranges/defaults; it is not policy.

Scoring reuses the frozen XGBoost and EBM scorer facades, the Phase 5 grouped TreeSHAP logic, and
the Phase 6 native-term raw-logit reconstruction. The dashboard never fits, tunes, or recalibrates
a model.

## Optional DeepSeek explanation

The optional LLM control is off by default. No provider request occurs at startup, page navigation,
form entry, or formal-model scoring. The control appears only after a local score, and a request is
made only after the user enables the control and presses **Generate grounded explanation with
DeepSeek**.

The request uses the exact frozen Phase 7 v3 system prompt and model-specific prompt, reasoning
effort `none`, strict JSON schema output, minimized context, and deterministic audit. Provider
failures are sanitized; credentials, request payloads, and stack traces are not displayed.

## Public Deployment Readiness

The repository is structured for a public Streamlit Community Cloud deployment with `app.py` as
the entry point. Public Demo Mode uses project-relative paths and tracked aggregate assets, requires
no Freddie Mac raw or processed data, and starts without model artifacts or secrets. The tracked
requirements include all imports used by the public application.

`DEEPSEEK_API_KEY` is not required for the public demo. Optional live LLM functionality remains
unavailable unless a deployer explicitly configures that secret; no provider call is made during
startup, navigation, or ordinary widget changes. A deployment should therefore leave the secret
unset unless its operator intentionally enables and accepts responsibility for external API use.

This is a readiness assessment, not a deployment claim. No public URL is asserted in this package.

## Public Deployment Readiness

The repository is structured for a public Streamlit Community Cloud deployment with `app.py` as
the entry point. Public Demo Mode uses project-relative paths and tracked aggregate assets, requires
no Freddie Mac raw or processed data, and starts without model artifacts or secrets. The tracked
requirements include all imports used by the public application.

`DEEPSEEK_API_KEY` is not required for the public demo. Optional live LLM functionality remains
unavailable unless a deployer explicitly configures that secret; no provider call is made during
startup, navigation, or ordinary widget changes. A deployment should therefore leave the secret
unset unless its operator intentionally enables and accepts responsibility for external API use.

This is a readiness assessment, not a deployment claim. No public URL is asserted in this package.

## Interpretation cautions

- Calibrated PD and attribution are produced by formal models; the LLM only verbalizes them.
- SHAP and EBM contributions use different raw-score scales and should not be compared by magnitude.
- Fitted-model associations and population shifts are not causal effects.
- Pooled forward metrics can mask annual discrimination and calibration drift.
- The retained macro satellite produced non-economic adverse directions and is not the primary
  stress engine.
- Historical performance does not guarantee future performance.

## Validation

Run the dashboard-specific and full suites with:

```powershell
python -m pytest tests/test_dashboard.py
python -m pytest
```

The Phase 9 tests cover asset safety/hashes, a public-only mirror without raw data, processed data,
or `.env`, malformed-asset handling, no-artifact fallback, no startup or widget-change API call,
explicit LLM trigger placement, all-page AppTest smoke, range warnings without clipping,
frozen-model prediction parity, SHAP and EBM additivity, frozen prompt hashes, canonical Case A–F
loading, Phase 8 audit counts, decision-language guards, and identifier/credential/path scans.
