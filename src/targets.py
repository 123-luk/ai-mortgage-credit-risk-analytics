"""Versioned credit-risk target and feature contracts for Release 47."""

from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_CONTRACT_VERSION = "credit_risk_targets_v1_release_47"
PRIMARY_DEFAULT_DPD_BUCKET = 6  # 180+ DPD
SENSITIVITY_DEFAULT_DPD_BUCKET = 3  # 90+ DPD
CREDIT_EVENT_ZB_CODES = frozenset({"02", "03", "09", "15"})
PREPAYMENT_ZB_CODE = "01"
LGD_MODEL_FLOOR = 0.0
LGD_MODEL_CAP = 1.10
LOSS_RECONCILIATION_TOLERANCE = 0.01


PD_FEATURE_SPECS = (
    ("credit_score", "origination", "first_payment", "numeric", "training median + missing indicator", "Borrower credit quality"),
    ("original_ltv", "origination", "first_payment", "numeric", "training median + missing indicator", "First-lien leverage"),
    ("original_cltv", "origination", "first_payment", "numeric", "training median + missing indicator", "Combined leverage"),
    ("original_dti", "origination", "first_payment", "numeric", "training median + missing indicator", "Debt service capacity"),
    ("original_upb", "origination", "first_payment", "numeric", "training median + missing indicator", "Original exposure size"),
    ("original_interest_rate", "origination", "first_payment", "numeric", "training median + missing indicator", "Contract rate and risk pricing"),
    ("original_loan_term", "origination", "first_payment", "numeric", "training median + missing indicator", "Contractual maturity"),
    ("mi_pct", "origination", "first_payment", "numeric", "training median + missing indicator", "Mortgage insurance coverage"),
    ("loan_purpose", "origination", "first_payment", "categorical", "training-fitted one-hot; unknown ignored", "Purchase/refinance purpose"),
    ("occupancy_status", "origination", "first_payment", "categorical", "training-fitted one-hot; unknown ignored", "Owner occupancy"),
    ("channel", "origination", "first_payment", "categorical", "training-fitted one-hot; unknown ignored", "Origination channel"),
    ("property_type", "origination", "first_payment", "categorical", "training-fitted one-hot; unknown ignored", "Collateral form"),
)
PD_FEATURE_WHITELIST = tuple(row[0] for row in PD_FEATURE_SPECS)
PD_NUMERIC_FEATURES = tuple(row[0] for row in PD_FEATURE_SPECS if row[3] == "numeric")
PD_CATEGORICAL_FEATURES = tuple(row[0] for row in PD_FEATURE_SPECS if row[3] == "categorical")

FORBIDDEN_PD_FEATURES = frozenset({
    "monthly_reporting_period", "current_actual_upb", "current_loan_delinquency_status",
    "zero_balance_code", "zero_balance_effective_date", "default_period", "default_date",
    "default_trigger", "ever_default", "disposed", "actual_loss", "recomputed_actual_loss",
    "raw_lgd", "model_lgd", "ead_at_default", "modification_flag",
    "cumulative_modification_costs", "current_period_modification_costs",
    "bankruptcy_cramdown_costs", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "delinquent_accrued_interest",
})


LOSS_FIELD_CONTRACT = (
    ("Current Actual UPB", "current_actual_upb", "non-negative", "stock", "STOCK_AT_EVENT", "Default record", "Primary EAD; already includes non-interest-bearing UPB"),
    ("Current Non-Interest Bearing UPB", "current_non_interest_bearing_upb", "non-negative", "stock", "STOCK_AT_EVENT", "Default/final record", "Diagnostic only; do not add again to Current Actual UPB"),
    ("Zero Balance Removal UPB", "zero_balance_removal_upb", "non-negative", "stock", "STOCK_AT_EVENT", "Zero-balance record", "Official pre-zero balance and EAD fallback"),
    ("Net Sales Proceeds", "net_sales_proceeds", "recovery/gain negative", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Signed recovery in Actual Loss formula"),
    ("MI Recoveries", "mi_recoveries", "recovery/gain negative", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Signed insurance recovery in Actual Loss formula"),
    ("Non MI Recoveries", "non_mi_recoveries", "recovery/gain negative", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Signed other recovery in Actual Loss formula"),
    ("Total Expenses", "total_expenses", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Aggregate expense used once in Actual Loss formula"),
    ("Legal Costs", "legal_costs", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Detail reconciles to Total Expenses; not added separately"),
    ("Maintenance and Preservation Costs", "maintenance_preservation_costs", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Detail reconciles to Total Expenses; not added separately"),
    ("Taxes and Insurance", "taxes_and_insurance", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Detail reconciles to Total Expenses; not added separately"),
    ("Miscellaneous Expenses", "miscellaneous_expenses", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Final property-disposition record", "Detail reconciles to Total Expenses; not added separately"),
    ("Delinquent Accrued Interest", "delinquent_accrued_interest", "expense/loss positive", "event flow", "DISPOSITION_VALUE", "Credit-event record", "Signed component in Actual Loss formula"),
    ("Actual Loss", "actual_loss", "loss positive; gain negative", "official calculated target", "DISPOSITION_VALUE", "Final property-disposition record", "Official reconciliation anchor; excludes modification costs"),
    ("Cumulative Modification Costs", "cumulative_modification_costs", "cost positive", "cumulative", "CUMULATIVE_LAST", "Every post-modification record", "Take chronological last; never sum monthly cumulative values"),
    ("Current Period Modification Costs", "current_period_modification_costs", "cost positive", "monthly flow", "FLOW_SUM", "Applicable monthly records", "May sum for diagnostic total; excluded from Actual Loss"),
    ("Bankruptcy Cramdown Costs", "bankruptcy_cramdown_costs", "cost positive", "event flow", "DISPOSITION_VALUE", "Zero-balance record after 2025-09", "Preserve separately; not in official Release 47 Actual Loss formula"),
    ("Underwriting Defect and Major Servicing Defect Settlement Date", "defect_settlement_date", "not applicable", "event date", "EVENT_FLAG", "Credit-event/final record", "Official Actual Loss is null when populated"),
)

AGGREGATION_POLICY = {row[1]: row[4] for row in LOSS_FIELD_CONTRACT}


def assert_pd_feature_whitelist(features) -> None:
    """Reject performance/outcome variables and any unapproved predictor."""
    proposed = tuple(features)
    forbidden = sorted(set(proposed) & FORBIDDEN_PD_FEATURES)
    unknown = sorted(set(proposed) - set(PD_FEATURE_WHITELIST))
    if forbidden or unknown:
        raise ValueError(
            f"PD feature contract violation; forbidden={forbidden}, not_whitelisted={unknown}"
        )


def assert_development_vintages(values, start: int = 2006, end: int = 2019) -> None:
    """Fail if forward/OOT vintages leak into development processing."""
    years = set(pd.to_numeric(pd.Series(values), errors="coerce").dropna().astype(int))
    invalid = sorted(year for year in years if year < start or year > end)
    if invalid:
        raise ValueError(f"Development vintage contract violation: {invalid}")


def yyyymm_to_index(values):
    numeric = pd.to_numeric(values, errors="coerce")
    year = np.floor(numeric / 100)
    month = numeric % 100
    valid = numeric.notna() & month.between(1, 12)
    return (year * 12 + month - 1).where(valid)


def index_to_yyyymm(values):
    values = pd.to_numeric(values, errors="coerce")
    year = np.floor(values / 12)
    month = values % 12 + 1
    return (year * 100 + month).where(values.notna()).astype("Int64")


def apply_target_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Add 12-month observation/default, EAD, loss and LGD targets."""
    out = df.copy()
    first_index = yyyymm_to_index(out["first_payment_date"])
    horizon_end_index = first_index + 11
    default_index = yyyymm_to_index(out["default_period"])
    sensitivity_index = yyyymm_to_index(out["default_90dpd_period"])
    last_index = yyyymm_to_index(out["last_period"])
    termination_index = yyyymm_to_index(out["termination_period"])

    out["pd_anchor_date"] = pd.to_numeric(out["first_payment_date"], errors="coerce").astype("Int64")
    out["pd_horizon_end"] = index_to_yyyymm(horizon_end_index)
    out["default_date"] = pd.to_numeric(out["default_period"], errors="coerce").astype("Int64")
    out["default_month_index"] = (default_index - first_index).astype("Int64")
    primary_in_window = default_index.between(first_index, horizon_end_index)
    sensitivity_in_window = sensitivity_index.between(first_index, horizon_end_index)
    terminal_in_window = termination_index.between(first_index, horizon_end_index)
    complete = first_index.notna() & (
        (last_index >= horizon_end_index) | primary_in_window | terminal_in_window
    )
    out["observation_complete_12m"] = complete.astype(bool)
    out["pd_target_eligible"] = out["observation_complete_12m"]
    out["default_12m"] = primary_in_window.where(complete, pd.NA).astype("boolean")
    out["default_90dpd_sensitivity"] = sensitivity_in_window.where(complete, pd.NA).astype("boolean")
    out["early_payoff_12m"] = (
        out["termination_zb_code"].astype(str).str.zfill(2).eq(PREPAYMENT_ZB_CODE)
        & terminal_in_window & ~primary_in_window
    )

    out["ead_primary"] = pd.to_numeric(out["ead_at_default"], errors="coerce")
    # Deprecated schema alias only. Current code and documentation use
    # ``ead_primary``; retaining equality avoids changing frozen panel schemas.
    out["ead"] = out["ead_primary"]
    out["recomputed_actual_loss"] = recompute_actual_loss(out)
    out["loss_reconciliation_difference"] = (
        out["recomputed_actual_loss"] - pd.to_numeric(out["actual_loss"], errors="coerce")
    )
    eligible_lgd = (
        out["disposed"].fillna(False)
        & pd.to_numeric(out["actual_loss"], errors="coerce").notna()
        & out["ead_primary"].gt(0)
    )
    out["lgd_target_eligible"] = eligible_lgd
    out["raw_lgd"] = (
        pd.to_numeric(out["actual_loss"], errors="coerce") / out["ead_primary"]
    ).where(eligible_lgd)
    out["model_lgd"] = out["raw_lgd"].clip(LGD_MODEL_FLOOR, LGD_MODEL_CAP)
    out["lgd_model_clipped"] = eligible_lgd & out["raw_lgd"].ne(out["model_lgd"])
    # Deprecated schema alias only. ``model_lgd`` is the frozen modelling target.
    out["lgd"] = out["model_lgd"]
    return out


def recompute_actual_loss(df: pd.DataFrame) -> pd.Series:
    """Apply Freddie Mac Release 47's disclosed Actual Loss equation."""
    components = [
        "zero_balance_removal_upb", "net_sales_proceeds",
        "delinquent_accrued_interest", "total_expenses",
        "mi_recoveries", "non_mi_recoveries",
    ]
    numeric = df[components].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    result = numeric.sum(axis=1)
    return result.where(df["disposed"].fillna(False))
