# Credit Risk Target Contract

Contract version: `credit_risk_targets_v1_release_47`

Data basis: Freddie Mac Single-Family Loan-Level Dataset, Standard Dataset Sample, Release 47, performance cutoff 2026-03-31.

## 1. Primary PD target

`default_12m` is a binary outcome for an eligible loan over its first 12 scheduled-payment months.

- Anchor: `First Payment Date`, the month in which the first scheduled payment is due.
- Window: anchor month through anchor + 11 calendar months, inclusive.
- Primary default trigger: the earlier of:
  - `Current Loan Delinquency Status >= 06` (180 or more days delinquent); or
  - terminal credit-event `Zero Balance Code` 02, 03, 09, or 15.
- `default_date`: the first monthly reporting period meeting either trigger.
- `default_month_index`: zero-based calendar-month distance from First Payment Date.
- `default_trigger`: `delinquency_threshold`, `terminal_credit_event`, or `both`.
- A later cure does not reverse an observed default.

This changes the upstream implementation. Upstream used `Loan Age` between 0 and 12. Release 47 states that Loan Age resets to the modification first-payment date after modification, and an inclusive 0–12 test can span 13 values. The current contract therefore derives the horizon directly from the immutable origination `First Payment Date`.

`default_90dpd_sensitivity` uses delinquency status 03 or higher, plus the same terminal credit events, over the identical window. It is a robustness target only and is not fitted by the primary PD models.

## 2. Observation completeness and competing termination

`observation_complete_12m` is true when a valid First Payment Date exists and at least one of the following is observed:

1. performance reaches the 12th scheduled-payment month;
2. primary default occurs inside the window; or
3. a terminal Zero Balance event occurs inside the window.

A voluntary payoff/maturity (`Zero Balance Code 01`) inside the window is an observed non-default in the traditional binary baseline. The loan is no longer at risk after its absorbing termination, so it is eligible with target zero. This is an explicit competing-event simplification; competing-risk survival analysis is outside Phase 2.

Loans whose records stop before the horizon without default or a terminal event remain in processed data but have an unknown PD target and are excluded from PD fitting.

## 3. PD population and leakage control

PD eligibility requires `observation_complete_12m`. Missing predictor values do not by themselves exclude a loan; numeric missingness is handled using training-partition medians plus missing indicators, and categorical levels are fitted on the training partition.

The executable whitelist is `PD_FEATURE_WHITELIST` in `src/targets.py`. It contains only origination-time fields: FICO, LTV, CLTV, DTI, Original UPB, original rate, original term, MI percentage, loan purpose, occupancy, channel, and property type.

Performance, outcome, loss, recovery, disposition, delinquency, modification and post-origination balance fields are prohibited. Imputation, one-hot categories and WOE bins are fitted only on the internal training partition. Vintages 2020–2023 are rejected by the development-vintage assertion and cannot enter fitting, feature selection, binning, imputation or threshold selection.

## 4. EAD

`ead_at_default` / `ead_primary` is the Release 47 `Current Actual UPB` on the first primary-default record.

Release 47 defines Current Actual UPB as total ending balance and explicitly states that it already equals interest-bearing UPB plus non-interest-bearing UPB for modified/deferred loans. The upstream implementation added deferred UPB again; that double count has been removed.

If the first default is a terminal credit event and Current Actual UPB is zero, the contract uses `Zero Balance Removal UPB`, which Freddie Mac defines as total UPB immediately before applying the Zero Balance Code. No previous-month proxy is silently substituted. Missing or non-positive EAD makes LGD ineligible.

EAD is measured, not modelled: these are closed-end term loans with no undrawn commitment or CCF in the dataset.

## 5. Actual Loss

For Zero Balance Codes 02, 03, 09 and 15, Freddie Mac Release 47 defines:

```text
Actual Loss = Zero Balance Removal UPB
            + Net Sales Proceeds
            + Delinquent Accrued Interest
            + Total Expenses
            + MI Recoveries
            + Non-MI Recoveries
```

Recoveries/gains are negative; expenses/losses are positive. `Total Expenses` is used once. Legal, maintenance/preservation, taxes/insurance and miscellaneous expenses are its detail, not additional terms.

Official `actual_loss` is the target and reconciliation anchor. It may be null when a defect settlement date is populated or when disposition occurs in the three months before the performance cutoff. Modification costs are explicitly excluded from Freddie Mac Actual Loss. Bankruptcy Cramdown Costs are preserved separately but are not added because they are not a term in the disclosed Release 47 formula.

The reconciliation tolerance is one cent. Phase 2 may not proceed to LGD fitting if fewer than 99% of eligible official Actual Loss records reconcile.

## 6. Aggregation policy

- `DISPOSITION_VALUE`: take the value on the final credit-event disposition record.
- `STOCK_AT_EVENT`: take the balance on the relevant default/zero-balance record.
- `CUMULATIVE_LAST`: take the chronological last cumulative value; never sum it.
- `FLOW_SUM`: sum genuine monthly flow values only.
- `EVENT_FLAG`: preserve the applicable event state/date.
- `DO_NOT_AGGREGATE`: retain for diagnostic use without inclusion in formulas.

`Cumulative Modification Costs` uses `CUMULATIVE_LAST`; monthly values 1,000, 1,500 and 2,000 produce 2,000, not 4,500. `Current Period Modification Costs` is a monthly flow and may be summed for diagnostics. Neither enters official Actual Loss.

The field-by-field executable report is `outputs/phase2/loss_field_contract.csv`.

## 7. LGD

LGD eligibility requires a credit-event disposition, non-null official Actual Loss, and EAD greater than zero.

```text
raw_lgd = official actual_loss / ead_at_default
```

`raw_lgd` is never overwritten or pre-clipped. Negative LGD represents a realized gain, and LGD above 100% remains visible for diagnostics.

For continuity with the upstream traditional hurdle model only:

```text
model_lgd = clip(raw_lgd, 0.00, 1.10)
```

The 110% cap is an upstream modelling convention, not a Freddie Mac rule. `lgd_model_clipped` reports every affected observation.

## 8. Development and holdout populations

- Development vintages: 2006–2019 inclusive.
- Internal development split: stratified 70/30 with random seed 42.
- Untouched forward/OOT holdout: 2020–2023.
- Performance cutoff: 2026-03-31.

Phase 2 produces no 2020–2023 model score, metric, feature decision, threshold choice, imputation statistic or WOE bin.

## 9. Known limitations

- The primary 180-DPD definition is retained for upstream comparability; 90-DPD is reported separately and may produce materially more defaults.
- Early payoff is treated as an observed non-default rather than modelled as a competing risk.
- Cure and re-default dynamics are not modelled.
- Official Actual Loss is nominal and excludes modification costs. Economic discounting and production recovery timing are not the primary Phase 2 target.
- The sample is Freddie Mac's annual random sample, not the full acquisition population.
