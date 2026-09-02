# Paper Method Mapping

## Reference

Schwartz, S., Wang, Q., & Fang, F. (2025). *Enhancing ML Models Interpretability for Credit Scoring*.

The paper's high-level framework is XGBoost → SHAP → feature selection → EBM / PLTR. This project uses a method-inspired adaptation, not an exact replication.

## Project adaptation

| Method element | Paper framework | This project |
| --- | --- | --- |
| Data | Consumer-credit setting described by the paper | Freddie Mac single-family mortgage sample data |
| Target | Paper-specific credit outcome | Release 47 `default_12m` target contract |
| Time design | Paper design | 2006–2019 development with four expanding temporal OOF folds; previously-opened 2020–2023 forward benchmark |
| Source model | XGBoost | Phase 4 frozen XGBoost raw margin |
| Attribution | SHAP | TreeSHAP with explicit raw-margin additivity checks |
| Feature unit | Paper feature universe | 12 original features; one-hot SHAP grouped back to source variables |
| Selection | Paper-specific result | Smallest development OOF subset reaching 90% grouped SHAP, constrained to 5–10 features |
| Glass-box stage | EBM / PLTR | Phase 6 frozen six-feature EBM-M; PLTR is not implemented |

## Differences and claim boundary

The dataset, target, mortgage product, source feature count, temporal validation structure and selection rule differ. The project therefore does not claim to reproduce the paper's LendingClub results, its 10-feature result, an 88.5% feature reduction, or PLTR results. The observed project reduction is 50% (12 to 6 original features), and that value is specific to the Freddie Mac development OOF attribution evidence.

## Phase 6 observed mapping

The implemented chain is XGBoost → temporal OOF TreeSHAP → frozen six-feature subset → EBM. The EBM uses the same four expanding development folds and never uses 2020–2023 for fitting, interaction selection, calibration selection, or model revision.

EBM-M mean fold AUC was 0.766490 (standard deviation 0.108142). Its pooled 2012–2019 temporal OOF AUC was 0.735427 after Platt calibration, versus 0.827657 for calibrated XGBoost; the difference was -0.092230 while reducing source features from 12 to 6. On the previously-opened forward benchmark, EBM-M AUC was 0.675217 versus 0.661144 for calibrated XGBoost. These designs and periods must be shown beside the numbers: the development comparison is pooled temporal OOF for EBM/XGBoost, while the older Logistic/Scorecard development results use a stratified internal test.

Only ranked Phase 5-supported interaction prefixes were tested. Credit Score × Interest Rate changed mean AUC by -0.001568; adding DTI × Interest Rate changed it by -0.007786. Neither met the pre-registered +0.005 threshold, so the frozen EBM contains zero interactions. This is project evidence, not a reproduction of any performance value in the paper.
