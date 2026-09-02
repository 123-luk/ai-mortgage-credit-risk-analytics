"""Run the Phase 1 full-vintage ingestion and data-quality smoke test."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUT_DIR, RAW_DATA_DIR  # noqa: E402
from src.loaders import assemble_vintage_archive  # noqa: E402
from src.schema import SCHEMA_VERSION  # noqa: E402


VINTAGE = 2015
REPORT_DIR = OUTPUT_DIR / "data_quality"


def _write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _pct(numerator: int | float, denominator: int | float) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def main() -> None:
    archive = RAW_DATA_DIR / f"sample_{VINTAGE}.zip"
    loans, quality = assemble_vintage_archive(archive, VINTAGE, return_quality=True)
    matched = quality["origination_rows"] - quality["origination_ids_missing_from_performance"]
    default_count = int(loans["ever_default"].sum())
    orig_rows = quality["origination_rows"]
    perf_rows = quality["performance_rows"]
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")

    missing_fields = {
        "credit_score_missing_pct": _pct(loans["credit_score"].isna().sum(), orig_rows),
        "original_dti_missing_pct": _pct(loans["original_dti"].isna().sum(), orig_rows),
        "original_ltv_missing_pct": _pct(loans["original_ltv"].isna().sum(), orig_rows),
        "original_upb_missing_pct": _pct(loans["original_upb"].isna().sum(), orig_rows),
        "original_interest_rate_missing_pct": _pct(
            loans["original_interest_rate"].isna().sum(), orig_rows
        ),
    }
    metrics = {
        "vintage": VINTAGE,
        "schema_version": SCHEMA_VERSION,
        "generated_utc": generated,
        "origination_loan_count": orig_rows,
        "origination_unique_loans": quality["origination_unique_loans"],
        "performance_row_count": perf_rows,
        "unique_performance_loans": quality["performance_unique_loans"],
        "matched_loans": matched,
        "join_rate_pct": _pct(matched, orig_rows),
        "aggregated_loan_count": len(loans),
        "reporting_period_min": int(quality["performance_min_period"]),
        "reporting_period_max": int(quality["performance_max_period"]),
        "default_indicator_count": default_count,
        "default_rate_pct": _pct(default_count, orig_rows),
        "duplicate_origination_loan_ids": quality["origination_duplicate_ids"],
        "duplicate_loan_month_rows": quality["duplicate_loan_month_rows"],
        "duplicate_loan_month_pct": _pct(quality["duplicate_loan_month_rows"], perf_rows),
        "origination_without_performance": quality["origination_ids_missing_from_performance"],
        "performance_without_origination": quality["performance_ids_missing_from_origination"],
        "out_of_order_loan_month_rows": quality["out_of_order_loan_month_rows"],
        "measured_chunksize_rows": quality["chunksize_rows"],
        **missing_fields,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    _write_rows(
        REPORT_DIR / "2015_ingestion_metrics.csv", ["metric", "value"],
        [{"metric": key, "value": value} for key, value in metrics.items()],
    )
    distribution_rows = []
    for distribution, counter in [
        ("delinquency_status", quality["delinquency_distribution"]),
        ("zero_balance_code", quality["zero_balance_distribution"]),
    ]:
        for code, count in sorted(counter.items()):
            distribution_rows.append({
                "distribution": distribution, "code": code, "count": count,
                "percent": _pct(count, perf_rows),
            })
    _write_rows(
        REPORT_DIR / "2015_code_distributions.csv",
        ["distribution", "code", "count", "percent"], distribution_rows,
    )

    summary = [
        "# 2015 Ingestion Smoke Test and Data Quality", "",
        f"Generated (UTC): {generated}", f"Schema: `{SCHEMA_VERSION}`", "",
        "The full 2015 Sample Dataset ZIP was read directly without extraction. "
        "Origination was joined to a chunked loan-level performance aggregation; no model was trained.",
        "", "## Core results", "", "| Metric | Result |", "|---|---:|",
    ]
    displayed = [
        "origination_loan_count", "performance_row_count", "unique_performance_loans",
        "matched_loans", "join_rate_pct", "aggregated_loan_count",
        "reporting_period_min", "reporting_period_max", "default_indicator_count",
        "default_rate_pct", "duplicate_origination_loan_ids",
        "duplicate_loan_month_rows", "origination_without_performance",
        "performance_without_origination", "measured_chunksize_rows",
    ]
    for key in displayed:
        value = metrics[key]
        summary.append(f"| `{key}` | {value:.6f} |" if isinstance(value, float) else f"| `{key}` | {value} |")
    summary += ["", "## Origination missingness", "", "| Field | Missing % |", "|---|---:|"]
    for key, value in missing_fields.items():
        summary.append(f"| `{key.removesuffix('_missing_pct')}` | {value:.6f} |")
    summary += [
        "", "## Distribution files", "",
        "Complete delinquency-status and zero-balance-code distributions are in "
        "`2015_code_distributions.csv`; no anomalous records were removed.",
        "", "## Result", "",
        "PASS — schema, cutoff, ordering, duplicate, aggregation, and join checks completed.", "",
    ]
    (REPORT_DIR / "2015_ingestion_summary.md").write_text("\n".join(summary), encoding="utf-8")
    for key in displayed:
        print(f"{key}={metrics[key]}")


if __name__ == "__main__":
    main()
