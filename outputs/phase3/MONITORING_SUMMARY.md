# Phase 3 Monitoring Summary

## Discrimination

Frozen Statistical Logistic AUC declined from 0.820692 on the Phase 2 internal test to 0.645034 pooled OOT; KS declined from 0.492033 to 0.238362 and Gini from 0.641384 to 0.290068. Yearly AUC was 0.741997 (2020), 0.715055 (2021), 0.691656 (2022), and 0.729042 (2023).

Frozen Scorecard AUC declined from 0.693342 to 0.602167 pooled OOT; KS declined from 0.304714 to 0.167733. OOT grade default rates were non-monotonic: pooled A–H had one adjacent violation; yearly cohorts had one to three violations. Grade boundaries were not changed.

## Calibration

Logistic pooled average predicted PD was 0.294451% versus observed 0.303764% (O/E 1.031630). The pooled calibration intercept was -3.595170 and slope 0.336238, compared with -0.137887 and 0.977256 internally. The near-one pooled O/E therefore does not imply stable calibration across years or ranks: Logistic O/E ranged from 7.310388 in 2020 to 0.324631 in 2023.

Scorecard pooled average predicted PD was 0.176065% versus observed 0.303764% (O/E 1.725293); calibration intercept was -0.137211 and slope 0.885533.

## Stability

Interest-rate PSI was material in every OOT year and peaked at 6.298722 in 2021. DTI PSI ranged from 0.857121 to 1.489742; channel from 1.104177 to 1.201579; Original UPB from 0.300213 to 0.374505. Loan-purpose PSI was 0.531947 in 2022 and 1.121834 in 2023. FICO remained below 0.10; LTV reached 0.120620 in 2023.

Logistic predicted-PD PSI was 0.264029, 0.278823, 0.213224, and 1.046455 for 2020–2023. WOE score PSI stayed below 0.10, as did risk-grade PSI. These classifications use a monitoring convention, not a universal pass/fail rule. Missingness and schema checks did not indicate a comparable ingestion failure; the reported differences are distribution evidence, not asserted economic causes.

## LGD

The pooled realized-loss sample contained 121 loans. Stage 1 positive-loss rate was 87.6033%, AUC 0.571698, and Brier 0.124204. Stage 2 MAE/RMSE/R² were 0.170617/0.252670/-0.291992. Combined MAE/RMSE/R² were 0.157505/0.245513/-0.256428. Actual mean model LGD was 0.181982 versus predicted 0.061833. The small yearly samples (21–45) limit inference; 2021 had no negative/non-positive loss and therefore no defined Stage 1 AUC.

## Expected Loss

Pooled OOT EAD was $59,245,870,000 and frozen-model EL was $1,108,223.28 (EL/EAD 0.001871%). The exposure-weighted PD was 0.397945% and exposure-weighted LGD 1.696759%. On 121 eligible realized dispositions, actual loss was $3,314,848.34 versus $2,429.48 ex-ante expected loss for that conditioned subset. This large ratio is a cohort-level selection/calibration diagnostic; portfolio EL is an expectation and is not a loan-level realized-loss equality target.

## Stress

The Release 47 historical view produced Severe PD×6.492181, LGD×2.252997, and EL×14.626864 versus base; Mild used the documented 33% increment convention and produced EL×3.975324. Historical reverse stress uses the project convention PD×2 and LGD×2 to reach EL×4.

The official-FRED annual vintage satellite had PD pseudo-R² 0.563377 but forward correlation -0.475442. Its adverse scenario coefficients generated falling rather than rising PD/LGD/EL. A macro reverse solution could not reach 4× inside the Base-to-Severe path. These outputs are retained as limitations and are not substituted for the historical stress view.

## Key Findings

- Pooled Logistic discrimination declined by 0.175658 AUC and 0.253671 KS versus internal test.
- Logistic pooled O/E was close to one while yearly O/E and calibration slope showed material instability.
- Interest rate, DTI, channel, Original UPB, and later-vintage purpose distributions materially shifted under the stated PSI convention.
- Frozen LGD underpredicted mean severity on a small OOT realized-loss sample.
- The historical stress method is reproducible on Release 47; the current annual vintage macro satellite is not suitable as a reliable adverse stress engine without a future, separately governed redesign.
