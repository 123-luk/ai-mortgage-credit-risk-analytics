# Reproducibility Guide

This guide separates lightweight public inspection from data-dependent model reproduction and external-API experiments. Commands are run from the repository root with the same active Python interpreter used to install dependencies.

## Level 1 — Public Demo

Level 1 uses only tracked aggregate CSV, JSON, Markdown, and PNG assets. It requires no Freddie Mac data, processed panel, serialized model artifacts, `.env`, or API key.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Validation:

```powershell
python tools/validate_public_release.py
python -m pip install pytest
python -m pytest tests/test_public_demo.py
```

Expected behavior:

- Eight public research pages load from `outputs/phase2/` through `outputs/phase9/`.
- Case A–F reports are anonymous and load on demand.
- Live Risk Analyzer reports that local artifacts are unavailable when the local freeze files do not exist.
- No provider call occurs on startup, navigation, or widget changes.

## Level 2 — Model Reproduction

### Data requirement

Obtain the Freddie Mac Single-Family Loan-Level Dataset Sample archives directly from Freddie Mac. Do not redistribute them through this repository. Place:

```text
data/raw/sample_2006.zip
...
data/raw/sample_2023.zip
```

The expected inner files are `sample_orig_YYYY.txt` and `sample_perf_YYYY.txt`. Release 47 has a 2026-03-31 performance cutoff.

Install the development requirements for verification and testing:

```powershell
python -m pip install -r requirements-dev.txt
```

### Data contract and panels

The supported source-of-truth workflow is command-line based through the versioned tools below.

```powershell
python tools/audit_zip_contents.py
python tools/validate_raw_schema.py --raw-dir data/raw
python tools/build_raw_manifest.py --raw-dir data/raw
python tools/run_ingestion_smoke.py
python tools/build_development_panel.py
python tools/build_oot_panel.py
```

Expected local-only outputs include processed development/forward panels and manifests under `data/processed/`. They are gitignored and must not be published.

### Phase 2 — traditional backbone

```powershell
python tools/run_phase2_target_validation.py
python tools/run_phase2_baselines.py
python tools/freeze_phase2_models.py
```

This stage validates the target contract, reconciles Actual Loss, fits Logistic/WOE/LGD components, and freezes the traditional-model evidence. The record-level loss-reconciliation table is local-only; the public release retains only aggregate reconciliation evidence.

### Phase 3 — forward validation and stress

```powershell
python tools/run_phase3_validation.py
python tools/fetch_phase3_macro.py
python tools/run_phase3_stress.py
```

`fetch_phase3_macro.py` uses external public macro sources and therefore depends on network availability. The historical stress view is primary. The retained macro satellite is diagnostic and produced non-economic directions.

### Phase 4 — XGBoost challenger

```powershell
python tools/run_phase4_development.py
python tools/run_phase4_forward.py
```

Development tuning, preprocessing, calibration, and model specifications are frozen before forward scoring. Do not use 2020–2023 to refit or recalibrate.

### Phase 5 — SHAP and feature selection

```powershell
python tools/run_phase5_development.py
python tools/run_phase5_integrity.py
python tools/run_phase5_forward.py
```

TreeSHAP targets the raw XGBoost margin. The selection manifest freezes six original features before the forward attribution pass.

### Phase 6 — EBM

```powershell
python tools/run_phase6_development.py
python tools/run_phase6_forward.py
```

The final model is the six-feature, zero-interaction EBM-M with downstream Platt calibration. Native terms reconstruct the raw EBM logit.

## Level 3 — LLM Experiment

Level 3 is optional, incurs external API usage, and is never part of public release validation. Configure `DEEPSEEK_API_KEY` locally through `.env` or the process environment. Never commit credentials.

### Phase 7 — grounded analyst

Offline contract checks:

```powershell
python tools/run_phase7_offline.py
python tools/generate_phase7_canonical_cases.py --prepare-only
```

Explicit live checks, each requiring deliberate execution:

```powershell
python tools/run_phase7_connectivity.py
python tools/run_phase7_pilot.py
python tools/generate_phase7_canonical_cases.py
```

### Phase 8 — FREE versus GROUNDED audit

Prepare frozen contexts without calling the provider:

```powershell
python tools/prepare_phase8_benchmark.py
python tools/run_phase8_benchmark.py --synthetic-validation
```

The following commands make live external calls and must never run automatically:

```powershell
python tools/run_phase8_benchmark.py --primary
python tools/run_phase8_benchmark.py --stability
python tools/analyze_phase8_benchmark.py
```

The v1.0.0 release uses the already frozen 384-call benchmark. Public validation does not rerun it.

## Freeze and evidence rules

- Tracked CSV/JSON/Markdown summaries are the source for published metrics.
- Model artifacts and processed panels are local-only.
- Development and forward scoring policies are recorded in each phase freeze manifest.
- Logistic development evidence and XGBoost/EBM temporal out-of-fold evidence are not identical evaluation designs.
- After Phase 3, 2020–2023 is a previously-opened benchmark rather than a globally blind holdout.
- Formal attribution is model-specific and non-causal.

## Final verification

```powershell
python tools/validate_public_release.py
python -m pytest
python -m streamlit run app.py --server.headless true
```

Stop the temporary Streamlit server after confirming an HTTP 200 response.
