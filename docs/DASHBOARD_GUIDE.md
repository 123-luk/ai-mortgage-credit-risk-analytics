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

First install `requirements-research.txt` for local live mode. The Live Risk Analyzer becomes available only when both freeze manifests, both final model specs,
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

The public demo uses the root `app.py` entry point and pinned `requirements.txt` dependencies.
Model and LLM packages are loaded only for local live mode and are installed separately with
`python -m pip install -r requirements-research.txt`. Public pages use only tracked, hash-validated
aggregate assets. No raw data, processed data, model artifacts, `.env`, or API key is needed.

### Streamlit Community Cloud settings

1. Sign in at https://share.streamlit.io/ with an account connected to GitHub.
2. Choose **Create app**, then deploy from the existing GitHub repository.
3. Enter these settings:

| Field | Value |
|---|---|
| Repository | `123-luk/ai-mortgage-credit-risk-analytics` |
| Branch | `main` |
| Main file path | `app.py` |
| Advanced settings → Python version | `3.12` |
| Advanced settings → Secrets | Leave completely empty |

4. Choose a free available app subdomain and deploy. No paid service is required.
5. Verify the overview and all eight navigation pages. Case Explorer should load Case A–F;
   Live Risk Analyzer should display its unavailable-artifacts message.
6. Verify the app is publicly viewable without signing in. Only then copy the assigned
   `https://…streamlit.app/` URL into README **Quick Links** and GitHub **About → Website**.

`DEEPSEEK_API_KEY` stays unset. The public demo never makes a provider call; live scoring and
optional LLM explanations require a separately configured local research environment.
Do not upload model artifacts or Freddie Mac loan-level data to enable them on this public app.

Deployment status: repository-side preparation is complete; a public URL has not yet been
verified. Streamlit account sign-in is still required. This is a research and educational demo,
not a production underwriting system.

### Minimal deployment verification

In a clean checkout and Python 3.12 virtual environment:

```bash
python -m pip install -r requirements.txt pytest
python -m pytest tests/test_public_demo.py tests/test_public_release.py
python -m tools.validate_public_release
python -m streamlit run app.py --server.headless=true
```

The public smoke test checks every manifest asset is tracked and hash-valid, opens all nine pages,
changes the anonymous case selector, and blocks outgoing socket connections. CI runs it in a
separate environment without research dependencies, model artifacts, or credentials.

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
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_dashboard.py
python -m pytest
```

The Phase 9 tests cover asset safety/hashes, a public-only mirror without raw data, processed data,
or `.env`, malformed-asset handling, no-artifact fallback, no startup or widget-change API call,
explicit LLM trigger placement, all-page AppTest smoke, range warnings without clipping,
frozen-model prediction parity, SHAP and EBM additivity, frozen prompt hashes, canonical Case A–F
loading, Phase 8 audit counts, decision-language guards, and identifier/credential/path scans.
