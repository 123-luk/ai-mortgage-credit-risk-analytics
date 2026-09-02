# Phase 7 Grounded LLM Risk Analyst — Connectivity Checkpoint

## Current status

The provider-agnostic grounded pipeline, development-only offline validation, DeepSeek connectivity, prompt refinement/freeze, final live development pilot, and canonical Case A–F reports are complete. V2 retained a 47/48 pilot failure as research evidence. Frozen v3 structurally enumerates narrative prose and achieved 48/48 live development audit passes. All 12 frozen canonical reports passed deterministic audit. No forward case was used for prompt development or canonical reporting.

## Frozen configuration

- Provider: DeepSeek
- Requested model: `deepseek-v4-flash`
- Base URL: `https://api.deepseek.com`
- API: Responses
- Structured output: strict JSON Schema
- Reasoning: `none`
- Maximum retries: 2
- Numeric tolerance: `1e-8`
- OpenAI SDK: 3.6.0
- Pydantic: 2.13.5

No API key is stored in config, output, source, test, prompt, or documentation.

## Offline validation

- Development OOF cases: 24
- Seed: 42
- XGBoost-SHAP contexts: 24
- EBM contexts: 24
- Structured Mock runs: 48
- Schema validity: 100%
- Numeric consistency: 100%
- Feature grounding: 100%
- Rank preservation: 100%
- Direction consistency: 100%
- Decision recommendation rate: 0%
- Explicit causal overclaim rate: 0%
- Failed runs: 0
- Retries: 0
- Live API calls during offline validation: 0

The pilot is prompt-development evidence, not a representative portfolio sample. No forward case was used.

## Prompt versions

- `system_grounded_v3`: `02b7b9890ddf957ddb542f01452c61e5f487820d33526c673b3ce6faea7bad06`
- `xgboost_grounded_v1`: `67de6a77be0d4f64ab0ac4a244f29da9167a7bf96484f283c1a73fc02868dbd8`
- `ebm_grounded_v1`: `6484954752e8f3b5e4528d0ea78cf20d024c5037d2f199c5d7a45985e6d15100`
- Output schema: `1c3a56d08c8c6f0b6c76d473fa03987494e2dfa5aa4ca69d9b1b55ce221eb139`
- Config: `69fa5d9f03be9ee0982a7eadfb8ce8d3aaddd91b711686e439aae7c1cc0544ee`

## Completion status

All Phase 7 completion-gate artifacts are present: prompt manifest/changelog, offline validation, live pilot evidence including failures, frozen LLM manifest, Case A–F JSON/Markdown reports, programmatic XGBoost/EBM comparison, API usage, documentation, and tests.

**PHASE 7 COMPLETE.**

## Offline release gate

- Full regression suite: 110 passed
- Known dependency warnings: 3 existing SHAP/Matplotlib pending-deprecation warnings
- `.env` present locally: yes
- `.env` ignored: yes
- Plausible production credential found: no
- Loan identifier found in Phase 7 outputs: no
- Absolute local path found in Phase 7 outputs: no
- Forward-vintage case found in offline validation contexts: no
- LICENSE changed: no

## Synthetic connectivity attempts 1–4

- Authentication: passed
- Returned model: `deepseek-v4-flash`
- Strict JSON Schema: passed
- Reasoning effort: `none`
- Synthetic context only: yes
- Project loan context sent: no
- Retry count: 0
- Latest overall deterministic audit: passed
- Raw structured response stored: no
- Credential value stored: no

The first safe record did not retain individual audit flags. A separately authorized second synthetic request identified one unsupported narrative number plus decision and causal terminology; all structural grounding checks passed. No project context was sent. The v2 prompt/schema contract prohibits narrative digits and constrains limitations to fixed audit-safe enum values. It passed all 48 refreshed offline runs, then passed a separately authorized synthetic validation request across every audit field.

V1/v2 diagnostics were retained. The final v3 synthetic request passed all audit fields with zero retries before any v3 project context was sent.

## v2 live development pilot

- Planned/completed primary calls: 48/48
- XGBoost-SHAP: 23/24 audit pass
- EBM: 24/24 audit pass
- Overall: 47/48 audit pass (97.9167%)
- Schema, numeric, feature, rank, direction, case, and model consistency: 100%
- Unsupported numeric claims: 0
- Causal overclaims: 0
- Decision-language failures: 1 (`LLM-P006`, XGBoost-SHAP risk summary)
- Retries: 0
- Project identifiers, paths, and forward cases sent: 0

Cumulative DeepSeek usage after the v2 pilot: 51 calls, 48 audit-passing responses, 3 audit failures, zero retries, 76,139 input tokens, 27,804 output tokens, and 48,000 cached tokens.

## Frozen v3 live development pilot

- Planned/completed primary calls: 48/48
- XGBoost-SHAP: 24/24 audit pass
- EBM: 24/24 audit pass
- Overall: 48/48 audit pass (100%)
- Schema, numeric, feature, rank, direction, case, and model consistency: 100%
- Unsupported feature and numeric claims: 0
- Decision-language and causal-overclaim flags: 0
- Retries: 0
- Forward cases used: 0
- Freeze manifest: `outputs/phase7/llm_freeze_manifest.json`

## Canonical Case A–F

- Anonymous contexts: 12 (six cases × two models)
- JSON reports: 12
- Markdown reports: 12
- Audit pass: 12/12
- Retries: 1 (Case B EBM)
- XGBoost/EBM comparison: `outputs/phase7/cases/model_explanation_comparison.csv`
- Top-3 overlap count by Case A–F: 2, 2, 0, 0, 1, 2
- Direction agreement rate by Case A–F: 100%, 100%, 100%, 100%, 80%, 80%

## Final API usage

- DeepSeek calls/attempts: 113
- Audit-passing final responses: 109
- Failed attempts or retained audit failures: 4
- Retries: 1
- Input tokens: 166,651
- Output tokens: 54,411
- Cached tokens: 107,392

The totals include all synthetic diagnostics, v2 pilot evidence, v3 pilot, and canonical reports. No dollar cost is inferred.
