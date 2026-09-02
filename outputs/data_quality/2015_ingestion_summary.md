# 2015 Ingestion Smoke Test and Data Quality

Generated (UTC): 2026-08-31T13:51:00+00:00
Schema: `freddie_mac_sflld_release_47_2026_07`

The full 2015 Sample Dataset ZIP was read directly without extraction. Origination was joined to a chunked loan-level performance aggregation; no model was trained.

## Core results

| Metric | Result |
|---|---:|
| `origination_loan_count` | 50000 |
| `performance_row_count` | 3467166 |
| `unique_performance_loans` | 50000 |
| `matched_loans` | 50000 |
| `join_rate_pct` | 100.000000 |
| `aggregated_loan_count` | 50000 |
| `reporting_period_min` | 201501 |
| `reporting_period_max` | 202603 |
| `default_indicator_count` | 1221 |
| `default_rate_pct` | 2.442000 |
| `duplicate_origination_loan_ids` | 0 |
| `duplicate_loan_month_rows` | 0 |
| `origination_without_performance` | 0 |
| `performance_without_origination` | 0 |
| `measured_chunksize_rows` | 131072 |

## Origination missingness

| Field | Missing % |
|---|---:|
| `credit_score` | 0.000000 |
| `original_dti` | 8.040000 |
| `original_ltv` | 0.002000 |
| `original_upb` | 0.000000 |
| `original_interest_rate` | 0.000000 |

## Distribution files

Complete delinquency-status and zero-balance-code distributions are in `2015_code_distributions.csv`; no anomalous records were removed.

## Result

PASS — schema, cutoff, ordering, duplicate, aggregation, and join checks completed.
