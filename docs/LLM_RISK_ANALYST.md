# Phase 7 Grounded LLM Risk Analyst

## Role boundary

The LLM is a model-explanation interface. It does not predict default, calculate or revise PD, replace SHAP, replace EBM, or make a credit decision. Formal XGBoost TreeSHAP or EBM native term attribution is computed first; the LLM only verbalizes a minimized, validated representation of that evidence.

The architecture is provider-agnostic through `LLMProvider.generate_structured(system_prompt, user_context, output_schema)`. Phase 7 formally implements `DeepSeekProvider`; provider-specific SDK calls do not enter context construction, audit logic, or domain schemas. OpenAI, Anthropic, and Gemini providers are not implemented in this phase.

## DeepSeek configuration

The primary provider is DeepSeek through its OpenAI-compatible endpoint. The requested model alias is `deepseek-v4-flash`, base URL is `https://api.deepseek.com`, API style is Responses, and structured output is a strict JSON Schema passed through `text.format`. `reasoning.effort` is `none`: formal models and attributions already supply the risk evidence, so autonomous credit reasoning is neither needed nor permitted.

The installed OpenAI SDK exposes `client.responses.create`, `text`, and `reasoning`. Synthetic v3 validation confirmed DeepSeek authentication, returned-model metadata, strict structured output, `reasoning.effort="none"`, parsing, and token metadata before the frozen v3 project pilot.

## Grounded input and data minimization

`GroundedRiskContext` is strict Pydantic data containing only an anonymous case ID, model identity/version, raw probability, calibrated PD, raw explanation target/score, formal ranked drivers/protective factors, and fixed limitations. XGBoost contexts identify TreeSHAP of `raw_xgboost_margin`; EBM contexts identify native terms of `raw_ebm_logit` and include the intercept.

Freddie Mac Loan Identifiers, paths, ZIP names, monthly histories, disposition/recovery histories, credentials, and unrelated raw fields are rejected. Context is serialized as JSON with sorted keys. Feature values remain data nodes and are never concatenated into an instruction-bearing free-text prompt.

## Structured output and audit

`GroundedRiskExplanation` contains `case_id`, `model_type`, `reported_pd`, `risk_summary`, ordered risk drivers, ordered protective factors, and model limitations. It contains no approval/rejection field.

The deterministic audit checks JSON parsing, Pydantic schema, calibrated-PD equality at `1e-8` absolute tolerance, feature grounding, exact rank order, exact direction, case/model identity, unsupported feature/numeric claims, prohibited decision language, and explicit causal overclaims. A second LLM is not used as the primary audit. These checks establish specific syntactic and grounding properties; they cannot guarantee that every possible sentence is semantically perfect.

Transient timeout, rate-limit, server, empty-output, and malformed-JSON failures use a maximum of two retries. Well-formed grounding failures are recorded rather than repeatedly sampled until a desired narrative appears.

## Prompt versioning

System, XGBoost, and EBM prompts use immutable versioned filenames. Hashes, purpose, and creation timestamp are stored in `outputs/phase7/prompt_manifest.json`. A changed prompt uses a new version and receives a changelog entry; v1/v2 remain preserved. Frozen `system_grounded_v3` enumerates risk summary, direction-specific factor explanations, and limitations in the output schema to prioritize deterministic fidelity over stylistic variety.

## API security

The API key is read only from `DEEPSEEK_API_KEY` in local `.env` or the process environment. `.env` is gitignored; `.env.example` contains an empty key. Credential values are never returned by the environment loader, inserted into a context, recorded in run metadata, printed, or included in sanitized provider errors.

## Offline evidence and limitations

The deterministic seed-42 pilot contains 24 anonymous development OOF cases spanning high-risk defaults, high-risk non-defaults, low-risk defaults/model misses, low-risk non-defaults, median risk, missing DTI, and multiple risk deciles. It is a prompt-development pilot, not a portfolio-representative sample. Forty-eight Mock runs (24 XGBoost-SHAP and 24 EBM) passed every basic audit without live API use. The v2 live development pilot retained one decision-language failure (47/48). Development-only v3 refinement then passed a synthetic gate and all 48 live pilot cases, after which the prompt/schema/config contract was frozen. Twelve Case A–F reports also passed deterministic audit.

Narratives remain prompt- and provider-dependent. Structured output does not eliminate unsupported semantic nuance. SHAP inherits correlated-feature and source-model limitations; EBM terms inherit additive-model, correlation, and temporal-instability limitations. Model/provider aliases may drift. Phase 8, not Phase 7, will formally compare free versus grounded explanations and evaluate broader fidelity/stability.
