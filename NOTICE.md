# Notice

This repository is an independently extended research implementation based in part on:

> Jane511, `mortgage-credit-risk-pd-lgd-ead`
>
> https://github.com/Jane511/mortgage-credit-risk-pd-lgd-ead
>
> Upstream baseline: `2502cc8e841ec188bf4568e0d7f97476969d2a27`

The upstream project is distributed under the MIT License. Its copyright and permission notice are preserved in [LICENSE](LICENSE).

Current research package author: Ching Chi Lu. [CITATION.cff](CITATION.cff) is the citation metadata for this independently extended research package; it does not replace or narrow the preserved upstream license notice.

The original traditional credit-risk framework, notebook organization, and related concepts were adapted from upstream. This repository is not an exact copy and is not presented as work created entirely from scratch.

## Major Extensions

- Freddie Mac Single-Family Loan-Level Dataset Release 47 schema migration
- 2006–2023 archive ingestion and schema validation
- Frozen 12-month Default, EAD, Actual Loss, and LGD target contract
- Official Actual Loss reconciliation
- 2006–2019 development and 2020–2023 forward benchmark design
- Calibration, PSI, and stress-testing diagnostics
- Frozen XGBoost challenger and temporal development folds
- TreeSHAP explanation and SHAP-guided feature selection
- Six-feature, zero-interaction Explainable Boosting Machine
- Grounded DeepSeek explanation interface with strict structured output
- FREE versus GROUNDED explanation fidelity and stability audit
- Public-safe Streamlit risk analytics dashboard
- Research methodology, reproducibility, validation, and release documentation

The upstream project is acknowledged without diminishing its contribution. The extensions above constitute an independent research implementation built from that starting point.
