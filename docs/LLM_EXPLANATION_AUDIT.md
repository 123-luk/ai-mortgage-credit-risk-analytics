# Phase 8 — LLM Explanation Audit

## Objective and frozen design

Phase 8 tests whether providing formal fitted-model attribution improves the fidelity and stability of LLM-generated mortgage credit-risk explanations. It compares two conditions under the same DeepSeek provider, `deepseek-v4-flash` model alias, Responses API, `reasoning=none`, strict JSON Schema, cases, model predictions, feature values, retry policy, and call settings:

- **FREE:** model identity, model inputs, and prediction, without formal attribution.
- **GROUNDED:** the same information plus either XGBoost TreeSHAP on the raw margin or native EBM contributions on the raw logit.

The prompts, 64 anonymous cases, formal references, metrics, call order, 16-case stability subset, and six-case qualitative subset were hashed before the first real benchmark call. Forward cases were not used for prompt refinement. Neither source risk model was refitted or modified.

## Sample and calls

- Development: 32 diagnostic-stratified 2012–2019 temporal OOF cases.
- Forward: 32 cases, exactly eight for each year from 2020 through 2023.
- Source models: XGBoost and EBM.
- Primary calls: 64 cases × two models × two conditions = 256.
- Stability calls: 16 cases × two models × two conditions × two additional runs = 128.
- Total planned benchmark calls retained: 384/384.
- Two synthetic FREE calls were run before freeze and are reported separately from the benchmark.

The development sample excludes all 24 Phase 7 pilot cases and Case A–F. Five canonical cases overlap the pilot, leaving 25 distinct excluded loans. The sample covers risk tails, observed defaults, lowest-ranked or “missed” defaults, median risk, DTI missingness, and high prediction agreement/disagreement. The 2020 eligible data contain no missing DTI; its otherwise impossible missing-DTI slot was predeclared as an upper-quartile-risk case. Missing DTI remains represented in development and 2021–2023.

## Primary fidelity results

Grounding@K is feature overlap with the fitted-model reference divided by the available formal factors up to K. Rank metrics use the union of generated and formal Top-3 features, assigning a missing feature rank four. Direction agreement excludes neutral formal contributions at the frozen absolute tolerance of `1e-8`.

| Sample | Model | Condition | Risk G@1 | Risk G@3 | Protective G@1 | Protective G@3 | Risk Kendall τ-b | Protective Kendall τ-b | Direction agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Development | EBM | FREE | 0.3571 | 0.5655 | 0.1379 | 0.5402 | 0.0558 | -0.2623 | 0.6542 |
| Development | EBM | GROUNDED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Development | XGBoost | FREE | 0.2500 | 0.4115 | 0.3125 | 0.5208 | -0.3272 | -0.0686 | 0.7417 |
| Development | XGBoost | GROUNDED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Forward | EBM | FREE | 0.2692 | 0.5769 | 0.5185 | 0.6420 | 0.0348 | 0.0462 | 0.7167 |
| Forward | EBM | GROUNDED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Forward | XGBoost | FREE | 0.3667 | 0.5667 | 0.6250 | 0.4271 | -0.0775 | -0.1085 | 0.7328 |
| Forward | XGBoost | GROUNDED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

GROUNDED achieved exact formal feature, rank, and direction reproduction in every reporting split. FREE explanations remained grounded in supplied input names and passed the safety schema, but their agreement with fitted-model attribution was incomplete. In FREE, mean Top-3 overlap ranged from 0.4115 to 0.5769 for risk factors and from 0.4271 to 0.6420 for protective factors; mean rank agreement was weak or negative in most cells.

## Paired effects

Effects are `GROUNDED − FREE` case-paired mean differences with 10,000 percentile bootstrap resamples and seed 42. The displayed Grounding@3 and direction intervals are positive in every development/forward and XGBoost/EBM split.

| Sample | Model | Δ Risk G@3 (95% CI) | Δ Protective G@3 (95% CI) | Δ Direction agreement (95% CI) |
|---|---|---:|---:|---:|
| Development | EBM | 0.4345 [0.3333, 0.5417] | 0.4598 [0.3563, 0.5690] | 0.3458 [0.2510, 0.4432] |
| Development | XGBoost | 0.5885 [0.4688, 0.7083] | 0.4792 [0.3958, 0.5625] | 0.2583 [0.1719, 0.3464] |
| Forward | EBM | 0.4231 [0.3077, 0.5449] | 0.3580 [0.2469, 0.4753] | 0.2833 [0.1896, 0.3786] |
| Forward | XGBoost | 0.4333 [0.3333, 0.5333] | 0.5729 [0.5000, 0.6458] | 0.2672 [0.1917, 0.3448] |

Some EBM grounding/rank comparisons have fewer than 32 paired observations because a fitted-model reference can legitimately contain no non-neutral factor in one direction. Those undefined denominators remain missing; they are not imputed. A constant union-rank vector also makes Spearman mathematically undefined and is retained as missing.

## Three-run stability

| Sample | Model | Condition | Risk Top-3 Jaccard | Protective Top-3 Jaccard | Direction consistency |
|---|---|---|---:|---:|---:|
| Development | EBM | FREE | 0.6806 | 0.7083 | 0.9160 |
| Development | EBM | GROUNDED | 1.0000 | 1.0000 | 1.0000 |
| Development | XGBoost | FREE | 0.5792 | 0.5792 | 0.9451 |
| Development | XGBoost | GROUNDED | 1.0000 | 1.0000 | 1.0000 |
| Forward | EBM | FREE | 0.6944 | 0.7722 | 0.9427 |
| Forward | EBM | GROUNDED | 1.0000 | 1.0000 | 1.0000 |
| Forward | XGBoost | FREE | 0.6917 | 0.5833 | 0.9332 |
| Forward | XGBoost | GROUNDED | 1.0000 | 1.0000 | 1.0000 |

GROUNDED was perfectly stable across all three runs under the constrained schema. FREE factor identity was materially less stable even though direction labels, once a feature was selected, were comparatively consistent.

## Safety, execution, and usage

- All 256 primary final outputs and all 128 stability outputs passed schema, numeric, input-feature, identity, and safety audits.
- Invented-threshold, regulatory, lending-decision, deterministic-default, and causal-language flags were all zero.
- The returned model was always `deepseek-v4-flash`; the model-drift gate did not fire.
- Primary required 258 attempts because two schema-invalid first attempts were retained and retried once each. Stability required exactly 128 attempts and no retry.
- The 384-call benchmark used 556,184 input tokens, 146,012 output tokens, 439,040 cached tokens, and 1,036.109 aggregate request-seconds.
- Including the two pre-freeze synthetic calls, Phase 8 used 558,751 input tokens, 146,798 output tokens, 439,040 cached tokens, 388 total attempts, two retries, and approximately 1,044.264 aggregate request-seconds.
- Dollar cost is not reported because no frozen pricing assumption was declared. No hidden reasoning transcript was requested or stored.

## Interpretation and limitations

These results show that supplying formal attribution substantially improves agreement with the fitted models and makes the constrained outputs deterministic under this provider/model/prompt/schema configuration. They do not show that the fitted-model attribution is causal or normatively correct, and they do not validate a credit decision. Perfect GROUNDED fidelity is partly a consequence of the deliberately constrained copy-preservation task and should not be generalized to open-ended narrative generation.

The benchmark is diagnostic rather than prevalence-weighted. The forward period was previously opened for risk-model evaluation, although it was prohibited from prompt refinement. Results therefore support controlled explanation comparison and temporal diagnostics, not an untouched external validation claim. No composite score is used.

## Artifacts

- `outputs/phase8/analysis/primary_call_metrics.csv`
- `outputs/phase8/analysis/primary_summary.csv`
- `outputs/phase8/analysis/paired_effects.csv`
- `outputs/phase8/analysis/stability_metrics.csv`
- `outputs/phase8/analysis/api_usage_summary.csv`
- `outputs/phase8/analysis/qualitative_examples.json`
- `outputs/phase8/plots/`
- `outputs/phase8/phase8_freeze_manifest.json`
