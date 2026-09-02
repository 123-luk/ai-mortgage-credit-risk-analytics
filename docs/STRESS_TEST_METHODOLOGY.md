# Stress Test Methodology

## Historical multiplier view

The historical method reproduces upstream notebook 07 on current Release 47 outputs. The calm reference is vintage 2015; GFC vintages are 2006–2009. Severe PD and LGD multipliers are observed GFC-to-calm ratios. Mild is `1 + 0.33 * (severe multiplier - 1)`. The 0.33 fraction is a project scenario assumption. Reverse stress assigns equal square-root shocks to PD and LGD so their product is 4; the 4x target is also a project convention, not an official regulatory threshold.

## Macro data provenance

`tools/fetch_phase3_macro.py` retrieves only official FRED CSV endpoints: UNRATE, CSUSHPINSA, A191RL1Q225SBEA, and MORTGAGE30US. Exact URLs, retrieval timestamp, transformations, counts, and latest observation dates are in `outputs/phase3/stress/macro/fred_provenance.json`. The upstream hand-entered approximation is not used for Phase 3 results.

## Satellite specification

The PD satellite is a portfolio/vintage-level binomial logit on standardized unemployment, HPI YoY, and GDP growth. The LGD satellite uses unemployment and HPI YoY. Mortgage rate is audited but excluded to reproduce the upstream documented specification/sign decision. Both fit only 2006–2019 annual vintages; 2020–2023 are forward diagnostics.

The annual vintage model has only 14 fitting observations and mixes origination composition with macro regimes. It returned non-economic adverse responses and a negative forward correlation. Its Mild/Severe outputs are retained as model-risk evidence, not endorsed stress estimates. The reverse target was not reachable within the configured Base-to-Severe vector, so no extrapolated or hard-coded macro solution was substituted.

Scenario assumptions and rationale are centralized in `config/stress_scenarios.json`.
