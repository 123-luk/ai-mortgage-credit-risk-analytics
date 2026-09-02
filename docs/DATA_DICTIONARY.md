# Freddie Mac SFLLD Data Dictionary

## Contract basis

- Schema version: `freddie_mac_sflld_release_47_2026_07`
- Freddie Mac release: 47, released 2026-07-29 and effective July 2026
- Origination cutoff: 2026-03-31
- Monthly performance cutoff: 2026-03-31
- Delimiter: pipe (`|`)
- Data files contain no header row. Freddie Mac publishes separate header files.
- Current Standard Dataset shape: 31 origination columns and 35 monthly-performance columns.

Official sources:

- Dataset page: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
- General User Guide: https://www.freddiemac.com/fmac-resources/research/pdf/general_user_guide_july_2026.pdf
- File Layout: https://www.freddiemac.com/fmac-resources/research/pdf/file_layout_july_2026.xlsx
- File Headers: https://www.freddiemac.com/fmac-resources/research/docs/file_headers_july_2026.zip
- Disclosure Changes: https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf
- Release Notes: https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf

The executable field contract is in `src/schema.py`. The descriptions below are concise project summaries; the Freddie Mac General User Guide remains authoritative for full definitions and enumerations.

## File naming and organization

| Dataset | Archive | Origination file | Performance file | Granularity |
|---|---|---|---|---|
| Standard Dataset | `historical_data_YYYYQn.zip` | `orig_YYYYQn.txt` | `perf_YYYYQn.txt` | Quarter |
| Sample Dataset | `sample_YYYY.zip` | `sample_orig_YYYY.txt` | `sample_perf_YYYY.txt` | Vintage year |
| Non-Standard Dataset | `historical_data_excl_YYYYQn.zip` | `historical_data_excl_YYYYQn.txt` | `historical_data_excl_time_YYYYQn.txt` | Quarter; no longer refreshed |

The Release 47 public format examples contain 1,000 origination rows with 31 columns and 1,011 performance rows with 35 columns. These are format examples, not the 50,000-loan-per-full-vintage Sample Dataset available through Clarity.

## Upstream versus Release 47 schema diff

| Item | Upstream | Release 47 | Action |
|---|---|---|---|
| Origination columns | 32 | 31 | Real files validated; loader updated |
| Performance columns | 32 | 35 | Real files validated; loader updated |
| Header | No header | No header | Keep; validate against separate official header |
| Delimiter | Pipe | Pipe | Keep |
| Sample performance name | `sample_svcg_YYYY.txt` | `sample_perf_YYYY.txt` | File discovery updated; official names preserved |
| Standard inner names | `historical_data_YYYYQn.txt` / `historical_data_time_YYYYQn.txt` | `orig_YYYYQn.txt` / `perf_YYYYQn.txt` | Modify only if Standard Dataset is later supported |
| Origination positions 1-24 | Existing order | Same positions, several official-name updates | Keep normalized aliases |
| Origination position 25 | Servicer Name | Super Conforming Flag | Servicer moved to performance; old positions 26-31 shift left |
| Origination final fields | Interest Only at 31; MI Cancellation at 32 | Interest Only at 30; VantageScore 4.0 at 31 | Remove MI Cancellation from origination; add VS4 |
| Performance positions 1-32 | Existing order | Same positions with official-name/enumeration updates | Preserve normalized aliases; update semantics |
| Performance position 33 | Absent | MI Cancellation Indicator | Schema validate; selective ingestion not currently required |
| Performance position 34 | Absent | Servicer Name | Schema validate; selective ingestion not currently required |
| Performance position 35 | Absent | Bankruptcy Cramdown Costs | Schema validate; assess LGD relevance before Phase 2 |
| Postal Code | Five-character masked form in prior disclosure | Three-character prefix; `000` unknown | Update validation |
| Delinquency status | Primarily `0`, `1`, ... and `RA` | `00`-`99`, `RA`, `XX`; capped at 99 | Update parsing without numeric coercion of special values |
| Payment deferral current-period value | `Y` | `C` | Update enumeration validation |
| Recoveries/gains | Positive in upstream assumptions | Negative | Loss helpers updated to Release 47 signs |
| Expenses/losses | Negative in upstream assumptions | Positive | Loss helpers updated; aggregate expense used once |
| Actual Loss | Upstream code expects reversed sign | Positive loss; negative gain | Normalized as `actual_loss`; legacy alias retained temporarily |
| Cumulative Modification Costs | Prior behavior | Disclosed in every period after first modification | Aggregation must avoid double counting |

### Release 47 enumeration changes requiring explicit validation

- Number of Borrowers no longer uses leading-zero representations.
- Seller Name and Servicer Name masking value is `OTHER`.
- Super Conforming Flag uses `N` instead of a blank for not super conforming.
- Special Eligibility Program uses null instead of `9` for unavailable/not applicable.
- HARP Indicator uses `N` instead of a blank for non-HARP.
- Mortgage Insurance Cancellation Indicator moved to performance and uses `Y`, `N`, or `7`.
- Current Loan Delinquency Status adds `XX` for unavailable and uses zero-padded numeric strings.
- Estimated LTV uses `999` for unavailable.

## Origination schema

| Pos | Official field | Normalized field | Type | Description | Valid / missing convention | Required |
|---:|---|---|---|---|---|:---:|
| 1 | Classic FICO® | `credit_score` | Numeric(4) | Classic FICO used at origination | 300-850; 9999 unavailable | Yes |
| 2 | First Payment Date | `first_payment_date` | Date(6) | First scheduled payment month | YYYYMM; null unavailable | Yes |
| 3 | First Time Homebuyer Indicator | `first_time_homebuyer_flag` | Alpha(1) | First-time homebuyer indicator | Y/N; 9 unavailable/not applicable | No |
| 4 | Maturity Date | `maturity_date` | Date(6) | Scheduled maturity month | YYYYMM; null unavailable | No |
| 5 | Metropolitan Statistical Area (MSA) Or Metropolitan Division | `msa` | Numeric(5) | MSA/Division code | Official code; null outside/unknown | No |
| 6 | Mortgage Insurance Percentage (MI %) | `mi_pct` | Numeric(3) | MI coverage at acquisition | 0 or 1-55; 999 unavailable | Yes |
| 7 | Number of Units | `number_of_units` | Numeric(2) | Dwelling units | 1-4; 99 unavailable | No |
| 8 | Occupancy Status | `occupancy_status` | Alpha(1) | Primary/investment/second-home status | P/I/S; 9 unavailable | Yes |
| 9 | Original Combined Loan-to-Value (CLTV) | `original_cltv` | Numeric(3) | Combined LTV at origination | Vintage-dependent range; 999 unavailable | Yes |
| 10 | Original Debt-to-Income (DTI) Ratio | `original_dti` | Numeric(3) | Origination DTI | 0-65; 999 unavailable | Yes |
| 11 | Original UPB | `original_upb` | Numeric(12) | Original principal balance | Dollar amount rounded to nearest 1,000 | Yes |
| 12 | Original Loan-to-Value (LTV) | `original_ltv` | Numeric(3) | LTV at origination | Vintage-dependent range; 999 unavailable | Yes |
| 13 | Original Interest Rate | `original_interest_rate` | Numeric(6,3) | Original note rate | Percent; null unavailable | Yes |
| 14 | Channel | `channel` | Alpha(1) | Origination channel | R/B/C/T; 9 unavailable | Yes |
| 15 | Prepayment Penalty Indicator | `ppm_flag` | Alpha(1) | Prepayment-penalty flag | Y/N | No |
| 16 | Amortization Type | `amortization_type` | Alpha(5) | Rate/amortization classification | FRM/ARM | No |
| 17 | Property State | `property_state` | Alpha(2) | State/territory | Two-letter code | No |
| 18 | Property Type | `property_type` | Alpha(2) | Collateral type | CP/CO/PU/SF/MH; 99 unavailable | No |
| 19 | Postal Code | `postal_code` | Alpha(3) | First three ZIP digits | ###; 000 unknown | No |
| 20 | Loan Identifier | `loan_sequence_number` | Alpha Numeric(12) | Masked unique loan identifier | PYYQnXXXXXXX | Yes |
| 21 | Loan Purpose | `loan_purpose` | Alpha(1) | Purchase/refinance purpose | P/C/N/R; 9 unavailable | Yes |
| 22 | Original Loan Term | `original_loan_term` | Numeric(3) | Original term in months | Months | Yes |
| 23 | Number of Borrowers | `number_of_borrowers` | Numeric(2) | Borrower count | 1-10; 99 unavailable | No |
| 24 | Seller Name | `seller_name` | Alpha Numeric(60) | Seller subject to disclosure masking | Name or OTHER | No |
| 25 | Super Conforming Flag | `super_conforming_flag` | Alpha(1) | Super-conforming indicator | Y/N | No |
| 26 | Pre-HARP Loan Sequence Number | `pre_harp_loan_sequence_number` | Alpha Numeric(12) | Linked pre-HARP loan | PYYQnXXXXXXX; null otherwise | No |
| 27 | Special Eligibility Program | `special_eligibility_program` | Alpha Numeric(1) | Freddie Mac program | H/F/R; null unavailable/not applicable | No |
| 28 | HARP Indicator | `harp_indicator` | Alpha(1) | Relief Refinance indicator | Y/N | No |
| 29 | Property Valuation Method | `property_valuation_method` | Numeric(1) | Origination valuation method | 1/2/3/4; 7 unavailable | No |
| 30 | Interest Only (I/O) Indicator | `interest_only_indicator` | Alpha(1) | Interest-only feature | Y/N | No |
| 31 | VantageScore® 4.0 | `vantagescore_4_0` | Numeric(4) | VS4 used at origination | 300-850; 9999 unavailable | No |

## Monthly performance schema

| Pos | Official field | Normalized field | Type | Description | Valid / missing convention | Required |
|---:|---|---|---|---|---|:---:|
| 1 | Loan Identifier | `loan_sequence_number` | Alpha Numeric(12) | Masked unique loan identifier | PYYQnXXXXXXX | Yes |
| 2 | Period | `monthly_reporting_period` | Date(6) | Reporting month | YYYYMM | Yes |
| 3 | Current Actual UPB | `current_actual_upb` | Numeric(12,2) | Current total UPB | Dollar amount; null unavailable | Yes |
| 4 | Current Loan Delinquency Status | `current_loan_delinquency_status` | Alpha Numeric(3) | Current delinquency bucket | 00-99, RA; XX unavailable | Yes |
| 5 | Loan Age | `loan_age` | Numeric(3) | Scheduled payments elapsed | Months | Yes |
| 6 | Remaining Months to Legal Maturity | `remaining_months_to_legal_maturity` | Numeric(3) | Remaining scheduled months | Months | No |
| 7 | Underwriting Defect and Major Servicing Defect Settlement Date | `defect_settlement_date` | Date(6) | Defect settlement month | YYYYMM; null otherwise | No |
| 8 | Modification Flag | `modification_flag` | Alpha(1) | Current/prior modification | Y/P; null not modified | No |
| 9 | Zero Balance Code | `zero_balance_code` | Numeric(2) | Termination reason | 01/02/03/09/15/16/96; null otherwise | Yes |
| 10 | Zero Balance Effective Date | `zero_balance_effective_date` | Date(6) | Termination month | YYYYMM; null otherwise | Yes |
| 11 | Current Interest Rate | `current_interest_rate` | Numeric(8,3) | Current note rate | Percent | No |
| 12 | Current Non-Interest Bearing UPB | `current_non_interest_bearing_upb` | Numeric(12) | Non-interest-bearing current UPB | Dollar amount; null unavailable | Yes |
| 13 | Due Date of Last Paid Installment (DDLPI) | `ddlpi` | Date(6) | Paid-through due date | YYYYMM; null unavailable | No |
| 14 | MI Recoveries | `mi_recoveries` | Numeric(12,2) | Mortgage-insurance recovery | Recovery/gain negative; null N/A | Yes |
| 15 | Net Sales Proceeds | `net_sales_proceeds` | Alpha Numeric(14) | Net property-sale proceeds | Recovery/gain negative; legacy codes possible | Yes |
| 16 | Non MI Recoveries | `non_mi_recoveries` | Numeric(12,2) | Other recovery proceeds | Recovery/gain negative; null N/A | Yes |
| 17 | Total Expenses | `total_expenses` | Numeric(12,2) | Aggregate disposition expenses | Expense/loss positive; null N/A | Yes |
| 18 | Legal Costs | `legal_costs` | Numeric(12,2) | Disposition legal costs | Expense/loss positive; null N/A | Yes |
| 19 | Maintenance and Preservation Costs | `maintenance_preservation_costs` | Numeric(12,2) | Property preservation costs | Expense/loss positive; null N/A | Yes |
| 20 | Taxes and Insurance | `taxes_and_insurance` | Numeric(12,2) | Disposition taxes/insurance | Expense/loss positive; null N/A | Yes |
| 21 | Miscellaneous Expenses | `miscellaneous_expenses` | Numeric(12,2) | Other disposition costs | Expense/loss positive; null N/A | Yes |
| 22 | Actual Loss | `actual_loss` | Numeric(12,2) | Freddie Mac calculated actual loss | Loss positive, gain negative; null for recent/defect cases | Yes |
| 23 | Cumulative Modification Costs | `cumulative_modification_costs` | Numeric(12,2) | Modification costs through period | Repeated each period after first modification | No |
| 24 | Interest Rate Step Indicator | `interest_rate_step_indicator` | Alpha(1) | Latest modification step-rate flag | Y/N; null not modified | No |
| 25 | Payment Deferral Flag | `payment_deferral_flag` | Alpha(1) | Current/prior payment deferral | C/P; null none | No |
| 26 | Estimated Loan-to-Value (ELTV) | `eltv` | Numeric(4) | Estimated current LTV | 1-998; 999 unavailable | No |
| 27 | Zero Balance Removal UPB | `zero_balance_removal_upb` | Numeric(12,2) | UPB removed at termination | Dollar amount; null otherwise | Yes |
| 28 | Delinquent Accrued Interest | `delinquent_accrued_interest` | Numeric(12,2) | Accrued interest at disposition | Expense/loss positive; null N/A | Yes |
| 29 | Delinquency Due to Disaster | `delinquency_due_to_disaster` | Alpha(1) | Disaster-related delinquency | Y; null otherwise | No |
| 30 | Borrower Assistance Plan | `borrower_assistance_plan` | Alpha(1) | Workout-plan type | F/R/T; null none | No |
| 31 | Current Period Modification Costs | `current_period_modification_costs` | Numeric(12,2) | Current-period modification cost | Dollar amount; null none | No |
| 32 | Current Interest Bearing UPB | `current_interest_bearing_upb` | Numeric(12,2) | Interest-bearing current UPB | Dollar amount; null unavailable | No |
| 33 | Mortgage Insurance Cancellation Indicator | `mi_cancellation_indicator` | Alpha(1) | MI cancellation status | Y/N; 7 unavailable/not applicable | No |
| 34 | Servicer Name | `servicer_name` | Alpha Numeric(60) | Servicer subject to masking | Name or OTHER | No |
| 35 | Bankruptcy Cramdown Costs | `bankruptcy_cramdown_costs` | Numeric(12,2) | Court-imposed cramdown costs | Dollar amount; null not applicable | No |

## Selective ingestion policy

Every row must first pass full-file structural validation against all 31 or 35 field positions. Only after that validation may pandas read the subset marked required. Additional Release 47 fields remain in the contract even when they are not selected for modelling.

No field is truncated, shifted, guessed, or silently accepted when a schema mismatch occurs.

## Actual-file validation (2026-08-31)

All 18 user-downloaded archives passed exact-name, two-member, full CRC, and 100-row-per-member validation. Every sampled origination row had 31 fields and every sampled performance row had 35 fields. The requested regime checks for 2006, 2015, 2020, and 2023 also passed key-field sanity checks for identifiers, dates, balances, delinquency status, zero-balance fields, FICO, DTI, LTV, and interest rate.

The validation evidence is in `outputs/data_quality/schema_validation.csv`; the member-level evidence is in `outputs/data_quality/zip_content_audit.csv`. The loader now reads `sample_perf_YYYY.txt` directly from ZIP, enforces the 2026-03 cutoff, selects only required performance columns, and sizes chunks from observed row length within centrally configured memory bounds.

## Phase 2 derived target fields

| Field | Definition |
|---|---|
| `pd_anchor_date` | First Payment Date; start of the 12 scheduled-payment-month window |
| `pd_horizon_end` | Anchor plus 11 calendar months |
| `observation_complete_12m` | Full horizon reached, or absorbing default/termination observed inside it |
| `default_12m` | First 180+ DPD or credit-event code 02/03/09/15 inside the window; null if incomplete |
| `default_90dpd_sensitivity` | 90+ DPD sensitivity over the same window; not the primary target |
| `default_date` | First primary default reporting period |
| `default_month_index` | Zero-based calendar months from First Payment Date to default |
| `default_trigger` | `delinquency_threshold`, `terminal_credit_event`, or `both` |
| `ead_at_default` | Current Actual UPB on first default; Zero Balance Removal UPB fallback for a zero-UPB terminal event |
| `recomputed_actual_loss` | Exact Release 47 disclosed Actual Loss equation |
| `raw_lgd` | Official Actual Loss divided by positive EAD, without clipping |
| `model_lgd` | Upstream-compatible modelling target clipped to [0, 1.10], kept separate |

Current Actual UPB already includes both interest-bearing and non-interest-bearing UPB; deferred UPB is not added a second time. Cumulative Modification Costs uses chronological last, Current Period Modification Costs may be summed, and Bankruptcy Cramdown Costs is preserved but excluded from the official Actual Loss equation.
