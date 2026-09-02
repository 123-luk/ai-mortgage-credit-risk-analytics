# Prompt Changelog

## 2026-09-01 — Initial v1 prompts

| Prompt | Version | SHA-256 | Purpose |
| --- | --- | --- | --- |
| System | `system_grounded_v1` | `82e7463d33304703f6a28b5a7b6a4b1892622459572843c01d231749ad887264` | Global grounding, non-causal and no-decision policy |
| XGBoost | `xgboost_grounded_v1` | `67de6a77be0d4f64ab0ac4a244f29da9167a7bf96484f283c1a73fc02868dbd8` | TreeSHAP raw-margin semantics |
| EBM | `ebm_grounded_v1` | `6484954752e8f3b5e4528d0ea78cf20d024c5037d2f199c5d7a45985e6d15100` | EBM raw-logit term semantics |

Reason: establish the pre-live, offline-tested grounded narrative contract. The prompts were validated with 24 development OOF cases × two attribution types. No 2020–2023 case was used. No prompt refinement has occurred yet; any modification must create a new file such as `system_grounded_v2.md` and record old/new hashes, observed development-pilot failure reason, and change summary here.

## 2026-09-01 — Synthetic connectivity refinement

| Prompt | Version | SHA-256 | Purpose |
| --- | --- | --- | --- |
| System | `system_grounded_v2` | `5275ca4ab8f38dd45662dbc07be3195307e8faa1a506c8d71bbdc6451c7a46c1` | Audit-safe narrative prose and fixed limitations |
| XGBoost | `xgboost_grounded_v1` | `67de6a77be0d4f64ab0ac4a244f29da9167a7bf96484f283c1a73fc02868dbd8` | Unchanged |
| EBM | `ebm_grounded_v1` | `6484954752e8f3b5e4528d0ea78cf20d024c5037d2f199c5d7a45985e6d15100` | Unchanged |

Observed failure: the second synthetic-only DeepSeek response was schema-valid and preserved PD, feature membership, rank, direction, case ID, and model type, but contained one unsupported narrative number plus decision and causal terminology. No project case or forward data was involved.

Change: retain the immutable v1 prompt, select a new v2 system prompt, prohibit digits/numeric claims in narrative prose, prescribe three exact audit-safe limitation strings, and expose those strings as a strict output-schema enum. The revised contract was revalidated on the same 24 development OOF cases × two attribution types: all 48 offline runs passed and no 2020–2023 case was used.

## 2026-09-01 — Development pilot refinement

| Prompt | Version | SHA-256 | Purpose |
| --- | --- | --- | --- |
| System | `system_grounded_v3` | `02b7b9890ddf957ddb542f01452c61e5f487820d33526c673b3ce6faea7bad06` | Fully enumerated, direction-aware narrative contract |
| XGBoost | `xgboost_grounded_v1` | `67de6a77be0d4f64ab0ac4a244f29da9167a7bf96484f283c1a73fc02868dbd8` | Unchanged |
| EBM | `ebm_grounded_v1` | `6484954752e8f3b5e4528d0ea78cf20d024c5037d2f199c5d7a45985e6d15100` | Unchanged |

Observed failure: the v2 live development pilot passed 47 of 48 cases. `LLM-P006` under XGBoost-SHAP was schema-valid and passed numeric, feature, rank, direction, case, model, unsupported-numeric, and causal audits, but its free-form `risk_summary` contained `lending recommendation`, producing one decision-language failure. EBM passed 24 of 24. No forward case was used.

Change: retain v1/v2 unchanged; enumerate the risk summary, enumerate risk-increasing and protective factor explanations, and validate that each explanation matches its formal direction. This deliberately reduces narrative freedom to prioritize deterministic fidelity in a high-stakes domain. The candidate v3 contract passed all 48 refreshed development-only Mock runs and all 105 repository tests. It is not frozen until live v3 validation reaches the predeclared 100% basic-audit target.
