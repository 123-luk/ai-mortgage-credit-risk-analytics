"""Validated, memory-conscious ingestion for Freddie Mac Sample Dataset ZIPs.

Release 47 archives are read directly: raw data is not duplicated on disk.
Origination is small enough to read once; monthly performance is projected to
required columns, streamed in measured chunks, and reduced to one row per loan.
"""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from . import definitions as d
from . import layout
from . import targets
from .config import (
    PERFORMANCE_CHUNK_MAX_ROWS,
    PERFORMANCE_CHUNK_MIN_ROWS,
    PERFORMANCE_CHUNK_TARGET_MIB,
    PERFORMANCE_CUTOFF,
    RAW_DATA_DIR,
    VINTAGE_END,
    VINTAGE_START,
)
from .schema import (
    SAMPLE_ORIGINATION_PATTERN,
    SAMPLE_PERFORMANCE_PATTERN,
    SAMPLE_ZIP_PATTERN,
)


def _rewind(source):
    if hasattr(source, "seek"):
        source.seek(0)


def _first_line(source):
    if hasattr(source, "readline"):
        _rewind(source)
        line = source.readline()
        _rewind(source)
    else:
        with Path(source).open("rb") as fh:
            line = fh.readline()
    return line.decode("latin-1") if isinstance(line, bytes) else line


def _count_columns(source):
    return _first_line(source).rstrip("\r\n").count("|") + 1


def _measured_chunksize(source, selected_columns):
    """Size chunks from observed line bytes and a bounded memory target."""
    if not hasattr(source, "readline"):
        with Path(source).open("rb") as fh:
            lines = [fh.readline() for _ in range(200)]
    else:
        _rewind(source)
        lines = [source.readline() for _ in range(200)]
        _rewind(source)
    lengths = [len(line) for line in lines if line]
    average_raw_bytes = sum(lengths) / max(len(lengths), 1)
    selected_fraction = selected_columns / layout.SVCG_N_COLS
    # Object/string columns require materially more memory than raw text.
    estimated_pandas_bytes = max(512.0, average_raw_bytes * selected_fraction * 8.0)
    target_bytes = PERFORMANCE_CHUNK_TARGET_MIB * 1024 * 1024
    rows = int(target_bytes / estimated_pandas_bytes)
    return max(PERFORMANCE_CHUNK_MIN_ROWS, min(rows, PERFORMANCE_CHUNK_MAX_ROWS))


def load_origination(source):
    """Read and validate a Release 47 origination file (one row per loan)."""
    layout.assert_columns(_count_columns(source), layout.ORIG_N_COLS, "Origination")
    _rewind(source)
    df = pd.read_csv(
        source, sep="|", header=None, names=layout.ORIG_COLUMNS, dtype=str,
        na_values=[""], keep_default_na=True, encoding="latin-1",
    )
    numeric = [
        "credit_score", "mi_pct", "number_of_units", "original_cltv",
        "original_dti", "original_upb", "original_ltv", "original_interest_rate",
        "original_loan_term", "number_of_borrowers", "vantagescore_4_0",
    ]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    sentinel_limits = {
        "credit_score": 9999, "mi_pct": 999, "number_of_units": 99,
        "original_dti": 999, "original_cltv": 999, "original_ltv": 999,
        "number_of_borrowers": 99, "vantagescore_4_0": 9999,
    }
    for column, sentinel in sentinel_limits.items():
        df.loc[df[column] >= sentinel, column] = pd.NA
    if df["loan_sequence_number"].isna().any():
        raise ValueError("Origination contains a missing loan identifier.")
    if df["loan_sequence_number"].duplicated().any():
        raise ValueError("Origination contains duplicate loan identifiers.")
    return df


_SVCG_USECOLS = [
    "loan_sequence_number", "monthly_reporting_period", "current_actual_upb",
    "current_loan_delinquency_status", "loan_age", "defect_settlement_date",
    "modification_flag", "zero_balance_code", "zero_balance_effective_date",
    "current_non_interest_bearing_upb", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "legal_costs",
    "maintenance_preservation_costs", "taxes_and_insurance",
    "miscellaneous_expenses", "actual_loss", "zero_balance_removal_upb",
    "delinquent_accrued_interest", "cumulative_modification_costs",
    "current_period_modification_costs", "bankruptcy_cramdown_costs",
]

_DISPOSITION_VALUE_FIELDS = [
    "mi_recoveries", "net_sales_proceeds", "non_mi_recoveries",
    "total_expenses", "legal_costs", "maintenance_preservation_costs",
    "taxes_and_insurance", "miscellaneous_expenses", "actual_loss",
    "zero_balance_removal_upb", "delinquent_accrued_interest",
    "bankruptcy_cramdown_costs", "defect_settlement_date",
]
_MONEY_FIELDS = [
    field for field in _DISPOSITION_VALUE_FIELDS if field != "defect_settlement_date"
] + ["cumulative_modification_costs", "current_period_modification_costs"]


def _prepare_performance_chunk(df):
    for column in [
        "monthly_reporting_period", "current_actual_upb",
        "current_non_interest_bearing_upb", "loan_age",
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    cutoff = PERFORMANCE_CUTOFF.year * 100 + PERFORMANCE_CUTOFF.month
    if (df["monthly_reporting_period"] > cutoff).any():
        found = int(df.loc[df["monthly_reporting_period"] > cutoff, "monthly_reporting_period"].min())
        raise ValueError(f"Performance period {found} exceeds configured cutoff {cutoff}.")
    df["delinq_num"] = d.parse_delinquency(df["current_loan_delinquency_status"])
    df["credit_event"] = d.is_credit_event(df["zero_balance_code"])
    for column in _MONEY_FIELDS:
        df[column] = d.clean_money(df[column])
    df["delinquency_default_row"] = df["delinq_num"] >= targets.PRIMARY_DEFAULT_DPD_BUCKET
    df["is_default_row"] = df["delinquency_default_row"] | df["credit_event"]
    df["is_90dpd_row"] = (
        (df["delinq_num"] >= targets.SENSITIVITY_DEFAULT_DPD_BUCKET) | df["credit_event"]
    )
    df["is_termination_row"] = df["zero_balance_code"].notna()
    df["ever_modified_row"] = df["modification_flag"].isin(["Y", "P"])
    return df


def summarize_performance(source, chunksize=None, return_quality=False):
    """Stream performance rows and collapse them to one record per loan."""
    layout.assert_columns(_count_columns(source), layout.SVCG_N_COLS, "Performance")
    if chunksize is None:
        chunksize = _measured_chunksize(source, len(_SVCG_USECOLS))
    _rewind(source)
    reader = pd.read_csv(
        source, sep="|", header=None, names=layout.SVCG_COLUMNS,
        usecols=_SVCG_USECOLS, dtype=str, na_values=[""],
        keep_default_na=True, encoding="latin-1", chunksize=chunksize,
    )

    aggregate_parts = []
    default_parts = []
    sensitivity_parts = []
    disposition_parts = []
    termination_parts = []
    last_state_parts = []
    quality = {
        "performance_rows": 0,
        "performance_loan_ids": set(),
        "performance_min_period": None,
        "performance_max_period": None,
        "duplicate_loan_month_rows": 0,
        "out_of_order_loan_month_rows": 0,
        "delinquency_distribution": Counter(),
        "zero_balance_distribution": Counter(),
        "chunksize_rows": chunksize,
    }
    prior_key = None

    for raw in reader:
        df = _prepare_performance_chunk(raw)
        quality["performance_rows"] += len(df)
        quality["performance_loan_ids"].update(
            df["loan_sequence_number"].dropna().unique()
        )
        period_min = df["monthly_reporting_period"].min()
        period_max = df["monthly_reporting_period"].max()
        if pd.notna(period_min):
            quality["performance_min_period"] = (
                period_min if quality["performance_min_period"] is None
                else min(quality["performance_min_period"], period_min)
            )
        if pd.notna(period_max):
            quality["performance_max_period"] = (
                period_max if quality["performance_max_period"] is None
                else max(quality["performance_max_period"], period_max)
            )
        quality["delinquency_distribution"].update(
            df["current_loan_delinquency_status"].fillna("<NULL>").astype(str).str.strip()
        )
        quality["zero_balance_distribution"].update(
            df["zero_balance_code"].fillna("<NULL>").astype(str).str.strip()
        )

        period_key = (
            df["monthly_reporting_period"].fillna(-1).astype("int64")
            .astype(str).str.zfill(6)
        )
        keys = df["loan_sequence_number"].fillna("") + "|" + period_key
        if len(keys):
            quality["duplicate_loan_month_rows"] += int(keys.eq(keys.shift()).sum())
            quality["out_of_order_loan_month_rows"] += int(
                keys.iloc[1:].lt(keys.shift().iloc[1:]).sum()
            )
            if prior_key is not None:
                quality["duplicate_loan_month_rows"] += int(keys.iloc[0] == prior_key)
                quality["out_of_order_loan_month_rows"] += int(keys.iloc[0] < prior_key)
            prior_key = keys.iloc[-1]

        aggregate_parts.append(df.groupby("loan_sequence_number").agg(
            disposed=("credit_event", "max"),
            ever_modified=("ever_modified_row", "max"),
            max_delinq_status=("delinq_num", "max"),
            last_period=("monthly_reporting_period", "max"),
            months_observed=("monthly_reporting_period", "size"),
            current_period_modification_costs=("current_period_modification_costs", "sum"),
        ).reset_index())

        defaults = df[df["is_default_row"]].sort_values(
            ["loan_sequence_number", "monthly_reporting_period"]
        ).groupby("loan_sequence_number", as_index=False).first()
        default_parts.append(defaults[[
            "loan_sequence_number", "monthly_reporting_period", "current_actual_upb",
            "current_non_interest_bearing_upb", "zero_balance_removal_upb",
            "delinquency_default_row", "credit_event",
        ]])
        sensitivity = df[df["is_90dpd_row"]].sort_values(
            ["loan_sequence_number", "monthly_reporting_period"]
        ).groupby("loan_sequence_number", as_index=False).first()
        sensitivity_parts.append(sensitivity[[
            "loan_sequence_number", "monthly_reporting_period"
        ]])
        dispositions = df[df["credit_event"]].sort_values(
            ["loan_sequence_number", "monthly_reporting_period"]
        ).groupby("loan_sequence_number", as_index=False).last()
        disposition_parts.append(dispositions[[
            "loan_sequence_number", "monthly_reporting_period", "zero_balance_code",
            "zero_balance_effective_date", *_DISPOSITION_VALUE_FIELDS,
        ]])
        terminations = df[df["is_termination_row"]].sort_values(
            ["loan_sequence_number", "monthly_reporting_period"]
        ).groupby("loan_sequence_number", as_index=False).last()
        termination_parts.append(terminations[[
            "loan_sequence_number", "monthly_reporting_period", "zero_balance_code",
            "zero_balance_effective_date",
        ]])
        last_state_parts.append(df.sort_values(
            ["loan_sequence_number", "monthly_reporting_period"]
        ).groupby("loan_sequence_number", as_index=False).last()[[
            "loan_sequence_number", "monthly_reporting_period",
            "cumulative_modification_costs",
        ]])

    if not aggregate_parts:
        raise ValueError("Performance file contains no data rows.")
    if quality["out_of_order_loan_month_rows"]:
        raise ValueError(
            "Performance rows are not ordered by loan identifier and period; "
            "duplicate audit is unsafe."
        )

    combined = pd.concat(aggregate_parts, ignore_index=True)
    agg_spec = {
        "disposed": "max", "ever_modified": "max", "max_delinq_status": "max",
        "last_period": "max", "months_observed": "sum",
        "current_period_modification_costs": "sum",
    }
    agg = combined.groupby("loan_sequence_number", as_index=False).agg(agg_spec)

    defaults = pd.concat(default_parts, ignore_index=True).sort_values(
        ["loan_sequence_number", "monthly_reporting_period"]
    ).drop_duplicates("loan_sequence_number", keep="first").rename(columns={
        "monthly_reporting_period": "default_period",
        "current_actual_upb": "upb_at_default",
        "current_non_interest_bearing_upb": "deferred_at_default",
        "zero_balance_removal_upb": "default_zero_balance_removal_upb",
    })
    defaults["default_trigger"] = "delinquency_threshold"
    defaults.loc[defaults["credit_event"], "default_trigger"] = "terminal_credit_event"
    defaults.loc[
        defaults["credit_event"] & defaults["delinquency_default_row"], "default_trigger"
    ] = "both"
    defaults = defaults.drop(columns=["credit_event", "delinquency_default_row"])
    sensitivities = pd.concat(sensitivity_parts, ignore_index=True).sort_values(
        ["loan_sequence_number", "monthly_reporting_period"]
    ).drop_duplicates("loan_sequence_number", keep="first").rename(columns={
        "monthly_reporting_period": "default_90dpd_period",
    })
    dispositions = pd.concat(disposition_parts, ignore_index=True).sort_values(
        ["loan_sequence_number", "monthly_reporting_period"]
    ).drop_duplicates("loan_sequence_number", keep="last").rename(columns={
        "zero_balance_code": "disposition_zb_code",
        "zero_balance_effective_date": "disposition_period",
    })
    dispositions = dispositions.drop(columns=["monthly_reporting_period"])
    dispositions["disposition_period"] = pd.to_numeric(
        dispositions["disposition_period"], errors="coerce"
    )
    terminations = pd.concat(termination_parts, ignore_index=True).sort_values(
        ["loan_sequence_number", "monthly_reporting_period"]
    ).drop_duplicates("loan_sequence_number", keep="last").rename(columns={
        "zero_balance_code": "termination_zb_code",
        "zero_balance_effective_date": "termination_period",
    })[["loan_sequence_number", "termination_zb_code", "termination_period"]]
    terminations["termination_period"] = pd.to_numeric(
        terminations["termination_period"], errors="coerce"
    )
    last_states = pd.concat(last_state_parts, ignore_index=True).sort_values(
        ["loan_sequence_number", "monthly_reporting_period"]
    ).drop_duplicates("loan_sequence_number", keep="last").drop(
        columns=["monthly_reporting_period"]
    )

    out = agg.merge(defaults, on="loan_sequence_number", how="left")
    out = out.merge(sensitivities, on="loan_sequence_number", how="left")
    out = out.merge(dispositions, on="loan_sequence_number", how="left")
    out = out.merge(terminations, on="loan_sequence_number", how="left")
    out = out.merge(last_states, on="loan_sequence_number", how="left")
    out["ever_default"] = out["default_period"].notna()
    upb = out["upb_at_default"].fillna(0)
    upb = upb.where(upb > 0, out["default_zero_balance_removal_upb"])
    out["ead_at_default"] = upb.where(out["ever_default"] & upb.gt(0))

    # Deprecated schema aliases retain byte-compatible regenerated panel columns.
    # They are not current target or loss-definition sources of truth.
    out["expenses"] = out["total_expenses"]
    out["actual_loss_calculation"] = out["actual_loss"]
    quality["performance_unique_loans"] = len(quality.pop("performance_loan_ids"))
    return (out, quality) if return_quality else out


def assemble_vintage(orig_source, perf_source, vintage_year, return_quality=False):
    """Join validated origination and streamed performance for one vintage."""
    orig = load_origination(orig_source)
    perf_result = summarize_performance(perf_source, return_quality=return_quality)
    perf, quality = perf_result if return_quality else (perf_result, None)
    df = orig.merge(perf, on="loan_sequence_number", how="left")
    df["vintage_year"] = vintage_year
    df["ever_default"] = df["ever_default"].fillna(False).astype(bool)
    df["disposed"] = df["disposed"].fillna(False).astype(bool)
    df = targets.apply_target_contract(df)
    # Deprecated schema aliases only. ``default_12m`` and
    # ``default_90dpd_sensitivity`` are the frozen target-contract names.
    df["default_within_12m"] = df["default_12m"]
    df["default_within_12m_90dpd"] = df["default_90dpd_sensitivity"]
    if quality is not None:
        orig_ids = set(orig["loan_sequence_number"])
        perf_ids = set(perf["loan_sequence_number"])
        quality.update({
            "origination_rows": len(orig),
            "origination_unique_loans": orig["loan_sequence_number"].nunique(),
            "origination_duplicate_ids": int(orig["loan_sequence_number"].duplicated().sum()),
            "performance_ids_missing_from_origination": len(perf_ids - orig_ids),
            "origination_ids_missing_from_performance": len(orig_ids - perf_ids),
        })
        return df, quality
    return df


def assemble_vintage_archive(zip_path, vintage_year, return_quality=False):
    """Read the two official members directly from one sample ZIP."""
    zip_path = Path(zip_path)
    expected_zip = SAMPLE_ZIP_PATTERN.replace("YYYY", str(vintage_year))
    if zip_path.name != expected_zip:
        raise ValueError(f"Expected archive {expected_zip}, found {zip_path.name}.")
    orig_name = SAMPLE_ORIGINATION_PATTERN.replace("YYYY", str(vintage_year))
    perf_name = SAMPLE_PERFORMANCE_PATTERN.replace("YYYY", str(vintage_year))
    with ZipFile(zip_path) as archive:
        members = [info.filename for info in archive.infolist() if not info.is_dir()]
        if set(members) != {orig_name, perf_name} or len(members) != 2:
            raise ValueError(
                f"{zip_path.name}: expected exactly {orig_name} and {perf_name}; "
                f"found {members}."
            )
        with archive.open(orig_name) as orig_source, archive.open(perf_name) as perf_source:
            return assemble_vintage(
                orig_source, perf_source, vintage_year, return_quality=return_quality
            )


ALL_VINTAGES = tuple(range(VINTAGE_START, VINTAGE_END + 1))


def _resolve_vintage_sources(data_dir, vintage):
    data_dir = Path(data_dir)
    archive = data_dir / SAMPLE_ZIP_PATTERN.replace("YYYY", str(vintage))
    if archive.is_file():
        return "archive", archive
    orig = data_dir / SAMPLE_ORIGINATION_PATTERN.replace("YYYY", str(vintage))
    perf = data_dir / SAMPLE_PERFORMANCE_PATTERN.replace("YYYY", str(vintage))
    if orig.is_file() and perf.is_file():
        return "extracted", (orig, perf)
    raise FileNotFoundError(
        f"Vintage {vintage}: expected {archive.name}, or extracted {orig.name} "
        f"and {perf.name}, under {data_dir}."
    )


def load_all_vintages(data_dir=RAW_DATA_DIR, vintages=ALL_VINTAGES):
    """Load requested 2006-2023 sample vintages without extracting ZIPs."""
    frames = []
    for vintage in vintages:
        source_type, source = _resolve_vintage_sources(data_dir, vintage)
        if source_type == "archive":
            frames.append(assemble_vintage_archive(source, vintage))
        else:
            frames.append(assemble_vintage(source[0], source[1], vintage))
    return pd.concat(frames, ignore_index=True)
