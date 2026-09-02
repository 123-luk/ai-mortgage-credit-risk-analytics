# v1.0.0 Release Notes

## Highlights

- Complete Freddie Mac Release 47 credit-risk research chain from schema contract to dashboard
- Traditional PD/WOE/LGD/EAD/EL backbone with 134/134 Actual Loss reconciliation
- 2006–2019 development and 2020–2023 forward validation with calibration and PSI
- Frozen XGBoost challenger, TreeSHAP attribution, and 12→6 feature selection
- Six-feature, zero-interaction EBM with native additive explanation
- Grounded DeepSeek risk-narrative interface and deterministic audit
- 384-call FREE versus GROUNDED fidelity and stability benchmark
- Nine-page public-safe Streamlit dashboard

## Key Results

| Result | Value |
|---|---:|
| Logistic internal / forward pooled AUC | 0.820692 / 0.645034 |
| WOE scorecard internal / forward pooled AUC | 0.693342 / 0.602167 |
| XGBoost calibrated forward pooled AUC | 0.661144 |
| EBM calibrated forward pooled AUC | 0.675217 |
| SHAP feature reduction / retained importance | 12→6 / 90.8148% |
| LGD combined R² | 0.141369 |
| Development EAD / EL | $148.911bn / $96.923m |
| FREE risk / protective Grounding@3 | 0.5259 / 0.5278 |
| GROUNDED identity/rank/direction/stability | 1.0000 |

Development comparisons have different evaluation designs; pooled forward results are the more comparable cross-model evidence.

## Dashboard

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Public Mode needs no raw data, processed panel, model artifacts, `.env`, or API key. Local Mode activates only when all frozen artifacts and hashes validate.

## Reproducibility

Three levels are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md): public demo, data-dependent model reproduction, and explicit external-API experiments. Phase 8 is frozen and is not rerun by release validation.

## LLM Audit

Formal models produce PD and attribution; the LLM only verbalizes the attribution. GROUNDED substantially outperformed FREE on fidelity and stability within the benchmark. The 1.0000 result is not causal truth or universal explanation accuracy.

## Limitations

Rare defaults, previously-opened forward data after Phase 3, regime shift, low LGD R², correlated LTV/CLTV, model-specific attribution, additive EBM simplification, failed macro satellite directions, provider/model alias drift, and external API reproducibility.

## Data Notice

Freddie Mac raw data, processed panels, model artifacts, loan identifiers, and credentials are not included. Obtain sample archives directly from Freddie Mac.

## Open-Source Attribution

Open-source lineage, the preserved MIT license, and the scope of independent extensions are documented in [NOTICE.md](../NOTICE.md).

## References

- Schwartz, Wang, and Fang (2025), *Enhancing ML Models Interpretability for Credit Scoring*, arXiv:2509.11389
- Geng et al. (2026), “Evaluating Large Language Models as Post Hoc Explainability Interfaces for Credit Risk Models,” *Expert Systems*, 43(8), e70351, https://doi.org/10.1111/exsy.70351

Both project adaptations are method-inspired rather than exact replications.
