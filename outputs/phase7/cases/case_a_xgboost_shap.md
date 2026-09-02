# Case A — xgboost_shap

- Case ID: `Case A`
- Model: `xgboost_shap`
- Calibrated PD: `0.0311111137271`
- Explanation target: `raw_xgboost_margin`

## Risk Summary

The supplied fitted-model attribution identifies the listed factors associated with its estimated score.

## Top Risk Drivers

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `credit_score` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 2 | `original_cltv` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 3 | `original_ltv` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 4 | `original_dti` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 5 | `loan_purpose` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |

## Protective Factors

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_interest_rate` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 2 | `channel` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 3 | `original_upb` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 4 | `mi_pct` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 5 | `occupancy_status` | `protective` | This supplied feature is associated with a lower fitted-model score. |

## Model Limitations

- This explanation is associational rather than causal.
- This is not a lending decision.
- The calibrated probability is reported separately and is not decomposed by the attribution.
