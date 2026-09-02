# Case F — xgboost_shap

- Case ID: `Case F`
- Model: `xgboost_shap`
- Calibrated PD: `0.000460034469143`
- Explanation target: `raw_xgboost_margin`

## Risk Summary

The supplied fitted-model attribution identifies the listed factors associated with its estimated score.

## Top Risk Drivers

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_dti` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 2 | `loan_purpose` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 3 | `original_loan_term` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 4 | `property_type` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |

## Protective Factors

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_interest_rate` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 2 | `credit_score` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 3 | `original_ltv` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 4 | `original_upb` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 5 | `original_cltv` | `protective` | This supplied feature is associated with a lower fitted-model score. |

## Model Limitations

- This explanation is associational rather than causal.
- This is not a lending decision.
- The calibrated probability is reported separately and is not decomposed by the attribution.
