"""Build the partitioned Release 47 development panel for vintages 2006-2019."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEVELOPMENT_END,
    DEVELOPMENT_START,
    PERFORMANCE_CUTOFF,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from src.loaders import assemble_vintage_archive  # noqa: E402
from src.schema import SCHEMA_VERSION  # noqa: E402
from src.targets import TARGET_CONTRACT_VERSION, assert_development_vintages  # noqa: E402


PANEL_DIR = PROCESSED_DATA_DIR / "development_2006_2019"
MANIFEST_PATH = PROCESSED_DATA_DIR / "development_manifest.json"
DQ_PATH = PROJECT_ROOT / "outputs" / "phase2" / "data_quality" / "development_by_vintage.csv"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pct_missing(frame: pd.DataFrame, column: str) -> float:
    return float(frame[column].isna().mean())


def main() -> None:
    vintages = list(range(DEVELOPMENT_START, DEVELOPMENT_END + 1))
    assert_development_vintages(vintages)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    DQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    built_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    partitions = []
    dq_rows = []
    expected_columns = None

    for vintage in vintages:
        archive = RAW_DATA_DIR / f"sample_{vintage}.zip"
        loans, quality = assemble_vintage_archive(archive, vintage, return_quality=True)
        if set(loans["vintage_year"].unique()) != {vintage}:
            raise RuntimeError(f"Vintage contamination detected while building {vintage}.")
        columns = list(loans.columns)
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise RuntimeError(f"Column contract changed at vintage {vintage}.")

        partition_dir = PANEL_DIR / f"vintage_year={vintage}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        partition_path = partition_dir / "part-000.parquet"
        loans.to_parquet(partition_path, engine="pyarrow", compression="zstd", index=False)
        roundtrip = pd.read_parquet(
            partition_path, engine="pyarrow",
            columns=["loan_sequence_number", "vintage_year", "default_12m"],
        )
        if len(roundtrip) != len(loans) or set(roundtrip["vintage_year"].unique()) != {vintage}:
            raise RuntimeError(f"Parquet round-trip failed for vintage {vintage}.")

        eligible = loans["pd_target_eligible"].fillna(False)
        default_count = int(loans.loc[eligible, "default_12m"].fillna(False).sum())
        ever_default = loans["ever_default"].fillna(False)
        disposed = loans["disposed"].fillna(False)
        partition_rel = partition_path.relative_to(PROJECT_ROOT).as_posix()
        partitions.append({
            "vintage": vintage,
            "source_archive": archive.name,
            "partition": partition_rel,
            "rows": len(loans),
            "columns": len(loans.columns),
            "size_bytes": partition_path.stat().st_size,
            "sha256": file_sha256(partition_path),
        })
        dq_rows.append({
            "vintage": vintage,
            "loans": len(loans),
            "observable_12m": int(eligible.sum()),
            "observation_complete_pct": float(eligible.mean()),
            "default_12m_count": default_count,
            "default_12m_rate": default_count / max(int(eligible.sum()), 1),
            "ever_default_count": int(ever_default.sum()),
            "fico_missing_pct": pct_missing(loans, "credit_score"),
            "dti_missing_pct": pct_missing(loans, "original_dti"),
            "ltv_missing_pct": pct_missing(loans, "original_ltv"),
            "upb_missing_pct": pct_missing(loans, "original_upb"),
            "interest_rate_missing_pct": pct_missing(loans, "original_interest_rate"),
            "ead_available_count": int(loans.loc[ever_default, "ead_at_default"].notna().sum()),
            "ead_availability_pct": float(loans.loc[ever_default, "ead_at_default"].notna().mean()) if ever_default.any() else 0.0,
            "disposition_count": int(disposed.sum()),
            "realized_lgd_count": int(loans["lgd_target_eligible"].sum()),
            "realized_lgd_coverage_pct": float(loans.loc[disposed, "lgd_target_eligible"].mean()) if disposed.any() else 0.0,
            "duplicate_loan_ids": quality["origination_duplicate_ids"],
            "duplicate_loan_month_rows": quality["duplicate_loan_month_rows"],
            "performance_rows": quality["performance_rows"],
        })
        print(
            f"{vintage}: loans={len(loans):,} perf={quality['performance_rows']:,} "
            f"eligible={int(eligible.sum()):,} defaults12={default_count:,} "
            f"loss={int(loans['lgd_target_eligible'].sum()):,}",
            flush=True,
        )

    dq = pd.DataFrame(dq_rows)
    dq.to_csv(DQ_PATH, index=False)
    manifest = {
        "dataset": "Freddie Mac SFLLD Standard Dataset Sample development panel",
        "build_timestamp_utc": built_utc,
        "schema_version": SCHEMA_VERSION,
        "target_contract_version": TARGET_CONTRACT_VERSION,
        "source_vintages": vintages,
        "excluded_forward_holdout_vintages": [2020, 2021, 2022, 2023],
        "performance_cutoff": PERFORMANCE_CUTOFF.isoformat(),
        "storage": "partitioned parquet, zstd compression",
        "pyarrow_version": pyarrow.__version__,
        "row_count": int(sum(item["rows"] for item in partitions)),
        "column_count": len(expected_columns or []),
        "columns": expected_columns,
        "partitions": partitions,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest={MANIFEST_PATH}", flush=True)
    print(f"data_quality={DQ_PATH}", flush=True)
    print(f"rows={manifest['row_count']:,} columns={manifest['column_count']}", flush=True)


if __name__ == "__main__":
    main()
