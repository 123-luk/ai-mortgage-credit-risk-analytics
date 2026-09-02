# LLM Method Mapping

## Reference

Geng, W., Liu, D., Li, L., & Wang, Y. (2026). *Evaluating Large Language Models as Post Hoc Explainability Interfaces for Credit Risk Models*. Expert Systems, 43(8), e70351. DOI: 10.1111/exsy.70351.

This project is a method-inspired adaptation, not an exact replication.

## Concept and implementation

Reference concept:

`formal model attribution → LLM explanation interface`

Implemented paths:

`XGBoost → TreeSHAP raw-margin attribution → GroundedRiskContext → DeepSeek → strict structured narrative → deterministic audit`

`EBM → native raw-logit terms → GroundedRiskContext → DeepSeek → strict structured narrative → deterministic audit`

The LLM does not receive borrower records and predict default. It does not correct, rerank, or replace either attribution source. Calibrated PD is copied beside the narrative and is not represented as directly decomposed.

## Adaptation differences

- Freddie Mac mortgage data and the project's frozen `default_12m` target
- Both XGBoost-SHAP and EBM-native attribution sources
- Strict Pydantic input and JSON Schema output
- DeepSeek as the current provider implementation behind a provider abstraction
- `reasoning.effort="none"`
- Data-minimized anonymous contexts
- Deterministic numeric, feature, rank, direction, decision-language, and causal-language audits
- No lending decision or approval/rejection recommendation
- No LLM-as-judge primary audit
- Phase 8 formal free-versus-grounded fidelity/stability benchmark is not implemented in Phase 7

No performance numbers from the reference are copied or claimed as replicated results.
