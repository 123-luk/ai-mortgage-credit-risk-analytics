# 2015 Target Contract Validation

Target contract: `credit_risk_targets_v1_release_47`

| Metric | Result |
|---|---:|
| Total loans | 50,000 |
| 12m observable loans | 49,980 |
| 12m observation completeness | 99.9600% |
| 12m default loans | 24 |
| 12m default rate among observable | 0.0480% |
| Lifetime/default-trigger loans | 1,221 |
| EAD available among defaulted | 1,221 / 1,221 |
| Credit-event disposition records | 136 |
| Official realized-loss records | 134 |
| Mean EAD, defaulted | $197,640.52 |
| Median EAD, defaulted | $172,515.58 |
| Mean raw LGD | 0.225867 |
| Median raw LGD | 0.159674 |
| LGD < 0 | 14 |
| LGD = 0 | 0 |
| 0 < LGD <= 1 | 117 |
| LGD > 1 | 3 |
| Model-LGD clipped records | 14 |
| Reconciliation pass rate | 100.00% |

Twenty loans are not 12-month observable under the explicit rule; they remain in the processed panel but carry an ineligible/unknown PD target and are excluded from PD fitting.

Result: **PASS**
