# Case F — ebm

- Case ID: `Case F`
- Model: `ebm`
- Calibrated PD: `0.00153873225448`
- Explanation target: `raw_ebm_logit`

## Risk Summary

The supplied fitted-model attribution identifies the listed factors associated with its estimated score.

## Top Risk Drivers

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_dti` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 2 | `original_cltv` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |
| 3 | `original_loan_term` | `risk_increasing` | This supplied feature is associated with a higher fitted-model score. |

## Protective Factors

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_interest_rate` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 2 | `original_ltv` | `protective` | This supplied feature is associated with a lower fitted-model score. |

## Model Limitations

- This explanation is associational rather than causal.
- This is not a lending decision.
- The calibrated probability is reported separately and is not decomposed by the attribution.
