"""Build the untouched 2020-2023 forward panel and run its data-quality gate.

This command performs ingestion and target construction only.  It deliberately
does not import or invoke any model scoring code.
"""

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

from src.config import OOT_END, OOT_START, PERFORMANCE_CUTOFF, PROCESSED_DATA_DIR, RAW_DATA_DIR  # noqa: E402
from src.loaders import assemble_vintage_archive  # noqa: E402
from src.schema import SCHEMA_VERSION  # noqa: E402
from src.targets import TARGET_CONTRACT_VERSION  # noqa: E402


PANEL_DIR = PROCESSED_DATA_DIR / "oot_2020_2023"
MANIFEST_PATH = PROCESSED_DATA_DIR / "oot_manifest.json"
DEVELOPMENT_MANIFEST = PROCESSED_DATA_DIR / "development_manifest.json"
DQ_DIR = PROJECT_ROOT / "outputs" / "phase3" / "data_quality"
DQ_PATH = DQ_DIR / "oot_by_vintage.csv"
COMPARISON_PATH = DQ_DIR / "development_vs_oot.csv"
FREEZE_MANIFEST = PROJECT_ROOT / "outputs" / "phase3" / "model_freeze_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes() -> dict[str, str]:
    freeze = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    current = {}
    for name, meta in freeze["artifacts"].items():
        path = PROJECT_ROOT / meta["path"]
        actual = sha256_file(path)
        if actual != meta["sha256"]:
            raise RuntimeError(f"Frozen artifact changed before OOT build: {name}")
        current[name] = actual
    return current


def missing_pct(frame: pd.DataFrame, column: str) -> float:
    return float(frame[column].isna().mean())


def quality_row(loans: pd.DataFrame, quality: dict, vintage: int) -> dict:
    eligible = loans["pd_target_eligible"].fillna(False)
    ever_default = loans["ever_default"].fillna(False)
    disposed = loans["disposed"].fillna(False)
    defaults = int(loans.loc[eligible, "default_12m"].fillna(False).sum())
    return {
        "vintage": vintage,
        "total_loans": len(loans),
        "observable_12m_loans": int(eligible.sum()),
        "default_count": defaults,
        "default_rate": defaults / max(int(eligible.sum()), 1),
        "fico_missing_pct": missing_pct(loans, "credit_score"),
        "dti_missing_pct": missing_pct(loans, "original_dti"),
        "ltv_missing_pct": missing_pct(loans, "original_ltv"),
        "upb_missing_pct": missing_pct(loans, "original_upb"),
        "interest_rate_missing_pct": missing_pct(loans, "original_interest_rate"),
        "duplicate_loan_ids": int(loans["loan_sequence_number"].duplicated().sum()),
        "duplicate_loan_month_rows": quality["duplicate_loan_month_rows"],
        "observation_completeness_pct": float(eligible.mean()),
        "ever_default_count": int(ever_default.sum()),
        "ead_covered_defaults": int(loans.loc[ever_default, "ead_at_default"].notna().sum()),
        "ead_coverage_pct": float(loans.loc[ever_default, "ead_at_default"].notna().mean()) if ever_default.any() else 0.0,
        "disposition_count": int(disposed.sum()),
        "realized_lgd_count": int(loans["lgd_target_eligible"].sum()),
        "realized_lgd_coverage_pct": float(loans.loc[disposed, "lgd_target_eligible"].mean()) if disposed.any() else 0.0,
        "performance_rows": quality["performance_rows"],
        "performance_min_period": quality["performance_min_period"],
        "performance_max_period": quality["performance_max_period"],
        "performance_ids_missing_from_origination": quality["performance_ids_missing_from_origination"],
        "origination_ids_missing_from_performance": quality["origination_ids_missing_from_performance"],
    }


def development_comparison(oot: pd.DataFrame) -> pd.DataFrame:
    dev_path = PROJECT_ROOT / "outputs" / "phase2" / "data_quality" / "development_by_vintage.csv"
    dev = pd.read_csv(dev_path)
    rename = {
        "loans": "total_loans",
        "observable_12m": "observable_12m_loans",
        "default_12m_count": "default_count",
        "default_12m_rate": "default_rate",
        "observation_complete_pct": "observation_completeness_pct",
        "ead_available_count": "ead_covered_defaults",
        "ead_availability_pct": "ead_coverage_pct",
    }
    dev = dev.rename(columns=rename)
    columns = [
        "total_loans", "observable_12m_loans", "default_count", "default_rate",
        "fico_missing_pct", "dti_missing_pct", "ltv_missing_pct", "upb_missing_pct",
        "interest_rate_missing_pct", "observation_completeness_pct", "ead_coverage_pct",
        "realized_lgd_coverage_pct",
    ]
    rows = []
    for label, source in [("development_2006_2019", dev), ("oot_2020_2023", oot)]:
        eligible = source["observable_12m_loans"].sum()
        defaults = source["default_count"].sum()
        row = {
            "sample": label,
            "total_loans": int(source["total_loans"].sum()),
            "observable_12m_loans": int(eligible),
            "default_count": int(defaults),
            "default_rate": float(defaults / eligible),
        }
        weights = source["total_loans"].to_numpy()
        for col in columns[4:]:
            row[col] = float((source[col] * weights).sum() / weights.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def validate_gate(dq: pd.DataFrame) -> None:
    expected = list(range(OOT_START, OOT_END + 1))
    if dq["vintage"].tolist() != expected:
        raise RuntimeError("OOT gate failed: incomplete or unordered vintage coverage.")
    if dq["duplicate_loan_ids"].sum() or dq["duplicate_loan_month_rows"].sum():
        raise RuntimeError("OOT gate failed: duplicate loan or loan-month identifiers.")
    if dq["performance_ids_missing_from_origination"].sum():
        raise RuntimeError("OOT gate failed: performance loan IDs absent from origination.")
    if (dq["total_loans"] <= 0).any() or (dq["observable_12m_loans"] <= 0).any():
        raise RuntimeError("OOT gate failed: empty population or no observable 12-month targets.")
    if (dq["default_count"] <= 0).any():
        raise RuntimeError("OOT gate failed: a yearly cohort has no observed defaults.")
    if (dq["observation_completeness_pct"] < 0.95).any():
        raise RuntimeError("OOT gate failed: 12-month observation completeness below 95%.")
    if (dq["upb_missing_pct"] > 0).any():
        raise RuntimeError("OOT gate failed: Original UPB missingness prevents EL scoring.")


def main() -> None:
    if not FREEZE_MANIFEST.is_file():
        raise RuntimeError("Model freeze manifest must exist before OOT is opened.")
    before = artifact_hashes()
    dev_manifest = json.loads(DEVELOPMENT_MANIFEST.read_text(encoding="utf-8"))
    expected_columns = dev_manifest["columns"]
    DQ_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    partitions = []
    dq_rows = []
    for vintage in range(OOT_START, OOT_END + 1):
        archive = RAW_DATA_DIR / f"sample_{vintage}.zip"
        loans, quality = assemble_vintage_archive(archive, vintage, return_quality=True)
        if list(loans.columns) != expected_columns:
            raise RuntimeError(f"OOT schema/column contract differs from development at {vintage}.")
        if set(loans["vintage_year"].unique()) != {vintage}:
            raise RuntimeError(f"OOT vintage contamination detected at {vintage}.")
        partition_dir = PANEL_DIR / f"vintage_year={vintage}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        path = partition_dir / "part-000.parquet"
        loans.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
        check = pd.read_parquet(path, columns=["loan_sequence_number", "vintage_year", "default_12m"])
        if len(check) != len(loans) or set(check["vintage_year"].unique()) != {vintage}:
            raise RuntimeError(f"OOT Parquet round-trip failed at {vintage}.")
        row = quality_row(loans, quality, vintage)
        dq_rows.append(row)
        partitions.append({
            "vintage": vintage,
            "source_archive": archive.name,
            "source_archive_sha256": sha256_file(archive),
            "partition": path.relative_to(PROJECT_ROOT).as_posix(),
            "rows": len(loans),
            "columns": len(loans.columns),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
        print(
            f"{vintage}: loans={row['total_loans']:,} observable={row['observable_12m_loans']:,} "
            f"defaults={row['default_count']:,} lgd={row['realized_lgd_count']:,}", flush=True
        )
    dq = pd.DataFrame(dq_rows)
    dq.to_csv(DQ_PATH, index=False)
    development_comparison(dq).to_csv(COMPARISON_PATH, index=False)
    validate_gate(dq)
    after = artifact_hashes()
    if before != after:
        raise RuntimeError("Frozen artifacts changed during OOT panel construction.")
    manifest = {
        "dataset": "Freddie Mac SFLLD Standard Dataset Sample forward OOT panel",
        "build_timestamp_utc": built,
        "oot_first_opened_utc": built,
        "model_freeze_manifest": FREEZE_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
        "phase2_git_commit": json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))["phase2_git_commit"],
        "schema_version": SCHEMA_VERSION,
        "target_contract_version": TARGET_CONTRACT_VERSION,
        "source_vintages": list(range(OOT_START, OOT_END + 1)),
        "performance_cutoff": PERFORMANCE_CUTOFF.isoformat(),
        "allowed_operations": ["transform", "score", "evaluate"],
        "prohibited_operations": ["fit", "refit", "tune", "select", "rebin", "recalibrate"],
        "data_quality_gate": "passed",
        "pyarrow_version": pyarrow.__version__,
        "row_count": int(dq["total_loans"].sum()),
        "column_count": len(expected_columns),
        "columns": expected_columns,
        "partitions": partitions,
        "frozen_artifact_hashes_before_after": before,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DQ_GATE=PASS manifest={MANIFEST_PATH}")


if __name__ == "__main__":
    main()
