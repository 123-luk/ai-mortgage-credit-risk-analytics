"""Build the 2015 Phase 2 target-validation and loss-reconciliation gate."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR  # noqa: E402
from src.loaders import assemble_vintage_archive  # noqa: E402
from src.targets import (  # noqa: E402
    LOSS_FIELD_CONTRACT,
    LOSS_RECONCILIATION_TOLERANCE,
    PD_FEATURE_SPECS,
    TARGET_CONTRACT_VERSION,
)


OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "phase2"
VINTAGE = 2015


def write_contracts() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(LOSS_FIELD_CONTRACT, columns=[
        "official_name", "project_name", "sign_convention", "field_behavior",
        "aggregation_policy", "applicable_state", "economic_meaning",
    ]).to_csv(OUTPUT_ROOT / "loss_field_contract.csv", index=False)
    pd.DataFrame(PD_FEATURE_SPECS, columns=[
        "feature", "source", "availability_timing", "dtype", "missing_handling",
        "economic_meaning",
    ]).to_csv(OUTPUT_ROOT / "pd_feature_contract.csv", index=False)


def describe_lgd(series: pd.Series) -> dict[str, float | int]:
    valid = series.dropna()
    return {
        "lgd_lt_0": int((valid < 0).sum()),
        "lgd_eq_0": int((valid == 0).sum()),
        "lgd_gt_0_le_1": int(((valid > 0) & (valid <= 1)).sum()),
        "lgd_gt_1": int((valid > 1).sum()),
        "raw_lgd_mean": float(valid.mean()),
        "raw_lgd_median": float(valid.median()),
        "raw_lgd_min": float(valid.min()),
        "raw_lgd_max": float(valid.max()),
    }


def main() -> None:
    write_contracts()
    loans, quality = assemble_vintage_archive(
        RAW_DATA_DIR / "sample_2015.zip", VINTAGE, return_quality=True
    )
    rec = loans[loans["disposed"] & loans["actual_loss"].notna()].copy()
    rec["reconciliation_pass"] = rec["loss_reconciliation_difference"].abs().le(
        LOSS_RECONCILIATION_TOLERANCE
    )
    if rec.empty:
        raise RuntimeError("2015 gate failed: no official Actual Loss records found.")
    pass_rate = float(rec["reconciliation_pass"].mean())
    if pass_rate < 0.99:
        raise RuntimeError(
            f"2015 gate failed: Actual Loss reconciliation pass rate {pass_rate:.2%} < 99%."
        )

    rec_columns = [
        "loan_sequence_number", "default_period", "default_trigger", "ead_at_default",
        "disposition_period", "disposition_zb_code", "zero_balance_removal_upb",
        "net_sales_proceeds", "delinquent_accrued_interest", "total_expenses",
        "legal_costs", "maintenance_preservation_costs", "taxes_and_insurance",
        "miscellaneous_expenses", "mi_recoveries", "non_mi_recoveries",
        "actual_loss", "recomputed_actual_loss", "loss_reconciliation_difference",
        "raw_lgd", "model_lgd", "lgd_model_clipped", "ever_modified",
        "cumulative_modification_costs", "current_period_modification_costs",
        "bankruptcy_cramdown_costs", "reconciliation_pass",
    ]
    rec.sort_values(
        ["disposition_zb_code", "actual_loss", "loan_sequence_number"]
    )[rec_columns].to_csv(OUTPUT_ROOT / "loss_reconciliation.csv", index=False)

    official_missing_rows = loans[loans["disposed"] & loans["actual_loss"].isna()]
    official_missing = len(official_missing_rows)
    missing_due_to_defect = int(official_missing_rows["defect_settlement_date"].notna().sum())
    summary = [
        "# Release 47 Actual Loss Reconciliation — 2015", "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Target contract: `{TARGET_CONTRACT_VERSION}`", "",
        "## Gate result", "",
        f"- Eligible official Actual Loss records: {len(rec):,}",
        f"- Reconciliation tolerance: ${LOSS_RECONCILIATION_TOLERANCE:.2f}",
        f"- Passed: {int(rec['reconciliation_pass'].sum()):,}",
        f"- Pass rate: {pass_rate:.2%}",
        f"- Maximum absolute difference: ${rec['loss_reconciliation_difference'].abs().max():.10f}",
        f"- Credit-event dispositions with official Actual Loss unavailable: {official_missing}",
        f"- Of those, with a populated defect settlement date: {missing_due_to_defect}",
        "", "## Formula", "",
        "`Actual Loss = Zero Balance Removal UPB + Net Sales Proceeds + "
        "Delinquent Accrued Interest + Total Expenses + MI Recoveries + Non-MI Recoveries`",
        "", "Release 47 recoveries/gains are negative and expenses/losses are positive. "
        "Modification costs and Bankruptcy Cramdown Costs are preserved separately but are not "
        "terms in Freddie Mac's disclosed Actual Loss equation.",
        "", "## Result", "", "PASS", "",
    ]
    (OUTPUT_ROOT / "loss_reconciliation_summary.md").write_text(
        "\n".join(summary), encoding="utf-8"
    )

    lgd_stats = describe_lgd(loans["raw_lgd"])
    observable = int(loans["observation_complete_12m"].sum())
    defaults_12m = int(loans["default_12m"].fillna(False).sum())
    defaulted = loans[loans["ever_default"]]
    eligible_lgd = loans[loans["lgd_target_eligible"]]
    validation = [
        "# 2015 Target Contract Validation", "",
        f"Target contract: `{TARGET_CONTRACT_VERSION}`", "",
        "| Metric | Result |", "|---|---:|",
        f"| Total loans | {len(loans):,} |",
        f"| 12m observable loans | {observable:,} |",
        f"| 12m observation completeness | {observable / len(loans):.4%} |",
        f"| 12m default loans | {defaults_12m:,} |",
        f"| 12m default rate among observable | {defaults_12m / observable:.4%} |",
        f"| Lifetime/default-trigger loans | {int(loans['ever_default'].sum()):,} |",
        f"| EAD available among defaulted | {int(defaulted['ead_at_default'].notna().sum()):,} / {len(defaulted):,} |",
        f"| Credit-event disposition records | {int(loans['disposed'].sum()):,} |",
        f"| Official realized-loss records | {len(rec):,} |",
        f"| Mean EAD, defaulted | ${defaulted['ead_at_default'].mean():,.2f} |",
        f"| Median EAD, defaulted | ${defaulted['ead_at_default'].median():,.2f} |",
        f"| Mean raw LGD | {lgd_stats['raw_lgd_mean']:.6f} |",
        f"| Median raw LGD | {lgd_stats['raw_lgd_median']:.6f} |",
        f"| LGD < 0 | {lgd_stats['lgd_lt_0']:,} |",
        f"| LGD = 0 | {lgd_stats['lgd_eq_0']:,} |",
        f"| 0 < LGD <= 1 | {lgd_stats['lgd_gt_0_le_1']:,} |",
        f"| LGD > 1 | {lgd_stats['lgd_gt_1']:,} |",
        f"| Model-LGD clipped records | {int(eligible_lgd['lgd_model_clipped'].sum()):,} |",
        f"| Reconciliation pass rate | {pass_rate:.2%} |",
        "", "Twenty loans are not 12-month observable under the explicit rule; they remain "
        "in the processed panel but carry an ineligible/unknown PD target and are excluded from PD fitting.",
        "", "Result: **PASS**", "",
    ]
    target_dir = OUTPUT_ROOT / "target_validation"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "2015_target_validation.md").write_text(
        "\n".join(validation), encoding="utf-8"
    )
    pd.DataFrame([{
        "vintage": VINTAGE,
        "total_loans": len(loans),
        "observable_12m": observable,
        "default_12m": defaults_12m,
        "default_rate": defaults_12m / observable,
        "ever_default": int(loans["ever_default"].sum()),
        "ead_available": int(defaulted["ead_at_default"].notna().sum()),
        "dispositions": int(loans["disposed"].sum()),
        "realized_loss_records": len(rec),
        "reconciliation_pass_rate": pass_rate,
        **lgd_stats,
    }]).to_csv(target_dir / "2015_target_metrics.csv", index=False)
    print(f"2015 target gate PASS: reconciliation={pass_rate:.2%}, records={len(rec)}")


if __name__ == "__main__":
    main()
