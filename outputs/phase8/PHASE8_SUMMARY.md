# Phase 8 — LLM Explanation Audit

Phase 8 compares FREE and GROUNDED explanations under the same provider, model alias, schema, cases, and call settings. Only the presence of formal fitted-model attribution differs.

## Completion

- Primary calls retained: 256/256
- Stability calls retained: 128/128
- Planned calls retained: 384/384
- Attempts including technical retries: 386
- Primary strict audit-pass rate: 1.0000
- Input tokens: 556,184
- Output tokens: 146,012
- Dollar cost: not reported

## Main findings

- GROUNDED mean risk/protective Grounding@3: 1.0000 / 1.0000
- FREE mean risk/protective Grounding@3: 0.5259 / 0.5278
- GROUNDED mean direction agreement: 1.0000
- FREE mean direction agreement: 0.7113
- GROUNDED three-run risk/protective Top-3 Jaccard: 1.0000 / 1.0000
- FREE three-run risk/protective Top-3 Jaccard: 0.6615 / 0.6608

## Interpretation guardrail

Grounding and rank results measure agreement with fitted-model attribution, not causal truth, creditworthiness, or a lending decision. Development and forward results, and XGBoost and EBM results, are reported separately. No composite score is used.

See `analysis/primary_summary.csv`, `analysis/paired_effects.csv`, `analysis/stability_metrics.csv`, `plots/`, and `docs/LLM_EXPLANATION_AUDIT.md` for the frozen results.
