# Case D — xgboost_shap

- Case ID: `Case D`
- Model: `xgboost_shap`
- Calibrated PD: `0`
- Explanation target: `raw_xgboost_margin`

## Risk Summary

The supplied fitted-model attribution identifies the listed factors associated with its estimated score.

## Top Risk Drivers

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `loan_purpose` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |

## Protective Factors

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_interest_rate` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 2 | `credit_score` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 3 | `original_cltv` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 4 | `original_dti` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 5 | `original_loan_term` | `protective` | This supplied feature is associated with a lower fitted-model score. |

## Model Limitations

- This explanation is associational rather than causal.
- This is not a lending decision.
- The calibrated probability is reported separately and is not decomposed by the attribution.
