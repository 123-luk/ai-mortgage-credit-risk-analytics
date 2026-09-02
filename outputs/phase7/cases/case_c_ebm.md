# Case C — ebm

- Case ID: `Case C`
- Model: `ebm`
- Calibrated PD: `9.02671216693e-05`
- Explanation target: `raw_ebm_logit`

## Risk Summary

The supplied fitted-model attribution identifies the listed factors associated with its estimated score.

## Top Risk Drivers

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |

## Protective Factors

| Rank | Feature | Direction | Explanation |
| ---: | --- | --- | --- |
| 1 | `original_interest_rate` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 2 | `credit_score` | `protective` | This supplied feature is associated with a lower fitted-model score. |
| 3 | `original_loan_term` | `protective` | This supplied feature is associated with a lower fitted-model score. |

## Model Limitations

- This explanation is associational rather than causal.
- This is not a lending decision.
- The calibrated probability is reported separately and is not decomposed by the attribution.
