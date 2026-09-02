"""Fail-fast validation for Freddie Mac Release 47 pipe-delimited files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import BinaryIO, Iterable
import zipfile

from . import schema


LOAN_ID_RE = re.compile(r"^[FA]\d{2}Q[1-4]\d{7}$")
YYYYMM_RE = re.compile(r"^\d{6}$")
DELINQUENCY_RE = re.compile(r"^(?:\d{2}|RA|XX)$")
ZERO_BALANCE_CODES = {"", "01", "02", "03", "09", "15", "16", "96"}


class SchemaValidationError(ValueError):
    """Raised when a raw row cannot be proven to match the schema contract."""


@dataclass(frozen=True)
class FileValidationResult:
    archive_name: str
    vintage: int
    file_type: str
    member_name: str
    rows_checked: int
    delimiter: str
    header_present: bool
    expected_column_count: int
    observed_column_counts: str
    key_field_sanity: str
    validation_status: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _is_yyyymm(value: str, *, max_yyyymm: int | None = None) -> bool:
    if not YYYYMM_RE.fullmatch(value):
        return False
    year, month = int(value[:4]), int(value[4:])
    if not (1900 <= year <= 2100 and 1 <= month <= 12):
        return False
    return max_yyyymm is None or int(value) <= max_yyyymm


def _is_number(value: str, *, minimum: float | None = None, maximum: float | None = None) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    if minimum is not None and number < minimum:
        return False
    if maximum is not None and number > maximum:
        return False
    return True


def _required(value: str, name: str, line_number: int) -> str:
    stripped = value.strip()
    if not stripped:
        raise SchemaValidationError(f"line {line_number}: required field {name} is blank")
    return stripped


def validate_origination_values(values: list[str], line_number: int) -> None:
    credit_score = _required(values[0], "Classic FICO", line_number)
    if not (_is_number(credit_score, minimum=300, maximum=850) or credit_score == "9999"):
        raise SchemaValidationError(f"line {line_number}: implausible Classic FICO {credit_score!r}")

    first_payment = _required(values[1], "First Payment Date", line_number)
    if not _is_yyyymm(first_payment):
        raise SchemaValidationError(f"line {line_number}: invalid First Payment Date {first_payment!r}")

    dti = _required(values[9], "Original DTI", line_number)
    if not (_is_number(dti, minimum=0, maximum=65) or dti == "999"):
        raise SchemaValidationError(f"line {line_number}: implausible Original DTI {dti!r}")

    upb = _required(values[10], "Original UPB", line_number)
    if not _is_number(upb, minimum=0):
        raise SchemaValidationError(f"line {line_number}: invalid Original UPB {upb!r}")

    ltv = _required(values[11], "Original LTV", line_number)
    if not (_is_number(ltv, minimum=1, maximum=998) or ltv == "999"):
        raise SchemaValidationError(f"line {line_number}: implausible Original LTV {ltv!r}")

    rate = _required(values[12], "Original Interest Rate", line_number)
    if not _is_number(rate, minimum=0.001, maximum=25):
        raise SchemaValidationError(f"line {line_number}: implausible Original Interest Rate {rate!r}")

    loan_id = _required(values[19], "Loan Identifier", line_number)
    if not LOAN_ID_RE.fullmatch(loan_id):
        raise SchemaValidationError(f"line {line_number}: invalid Loan Identifier {loan_id!r}")


def validate_performance_values(values: list[str], line_number: int) -> None:
    loan_id = _required(values[0], "Loan Identifier", line_number)
    if not LOAN_ID_RE.fullmatch(loan_id):
        raise SchemaValidationError(f"line {line_number}: invalid Loan Identifier {loan_id!r}")

    period = _required(values[1], "Period", line_number)
    cutoff = int(schema.PERFORMANCE_CUTOFF.strftime("%Y%m"))
    if not _is_yyyymm(period, max_yyyymm=cutoff):
        raise SchemaValidationError(f"line {line_number}: invalid Period {period!r}")

    upb = _required(values[2], "Current Actual UPB", line_number)
    if not _is_number(upb, minimum=0):
        raise SchemaValidationError(f"line {line_number}: invalid Current Actual UPB {upb!r}")

    delinquency = _required(values[3], "Current Loan Delinquency Status", line_number)
    if not DELINQUENCY_RE.fullmatch(delinquency):
        raise SchemaValidationError(
            f"line {line_number}: invalid delinquency status {delinquency!r}"
        )

    zero_balance = values[8].strip()
    if zero_balance not in ZERO_BALANCE_CODES:
        raise SchemaValidationError(f"line {line_number}: unknown Zero Balance Code {zero_balance!r}")

    zero_balance_date = values[9].strip()
    if zero_balance_date and not _is_yyyymm(zero_balance_date, max_yyyymm=cutoff):
        raise SchemaValidationError(
            f"line {line_number}: invalid Zero Balance Effective Date {zero_balance_date!r}"
        )


def _decode_rows(stream: BinaryIO, max_rows: int) -> Iterable[tuple[int, str]]:
    for line_number, raw_line in enumerate(stream, start=1):
        if line_number > max_rows:
            break
        try:
            line = raw_line.decode("latin-1").rstrip("\r\n")
        except UnicodeDecodeError as exc:  # pragma: no cover - latin-1 is total
            raise SchemaValidationError(f"line {line_number}: decode failure") from exc
        if not line:
            raise SchemaValidationError(f"line {line_number}: unexpected blank row")
        yield line_number, line


def validate_member(
    stream: BinaryIO,
    *,
    archive_name: str,
    vintage: int,
    member_name: str,
    file_schema: schema.FileSchema,
    max_rows: int = 100,
) -> FileValidationResult:
    expected_count = file_schema.expected_column_count
    observed_counts: set[int] = set()
    rows_checked = 0
    header_present = False

    for line_number, line in _decode_rows(stream, max_rows):
        if schema.DELIMITER not in line:
            raise SchemaValidationError(
                f"{archive_name}/{member_name} line {line_number}: pipe delimiter not found"
            )
        values = line.split(schema.DELIMITER)
        observed_counts.add(len(values))
        if len(values) != expected_count:
            raise SchemaValidationError(
                f"{archive_name}/{member_name} line {line_number}: "
                f"expected {expected_count} columns, found {len(values)}"
            )
        if line_number == 1:
            first_official = file_schema.fields[0].official_name.casefold()
            header_present = values[0].strip().casefold() == first_official
            if header_present:
                raise SchemaValidationError(
                    f"{archive_name}/{member_name}: unexpected header row"
                )
        if file_schema.file_type == "origination":
            validate_origination_values(values, line_number)
        elif file_schema.file_type == "monthly_performance":
            validate_performance_values(values, line_number)
        else:  # pragma: no cover - contract controls file types
            raise SchemaValidationError(f"Unsupported file type: {file_schema.file_type}")
        rows_checked += 1

    if rows_checked == 0:
        raise SchemaValidationError(f"{archive_name}/{member_name}: no rows found")

    return FileValidationResult(
        archive_name=archive_name,
        vintage=vintage,
        file_type=file_schema.file_type,
        member_name=member_name,
        rows_checked=rows_checked,
        delimiter=schema.DELIMITER,
        header_present=header_present,
        expected_column_count=expected_count,
        observed_column_counts=",".join(str(value) for value in sorted(observed_counts)),
        key_field_sanity="pass",
        validation_status="pass",
    )


def validate_archive_sample(
    archive_path: Path, vintage: int, *, max_rows: int = 100
) -> tuple[FileValidationResult, FileValidationResult]:
    expected_archive = schema.SAMPLE_ZIP_PATTERN.replace("YYYY", str(vintage))
    if archive_path.name != expected_archive:
        raise SchemaValidationError(
            f"Expected archive {expected_archive}, found {archive_path.name}"
        )
    orig_member = schema.SAMPLE_ORIGINATION_PATTERN.replace("YYYY", str(vintage))
    perf_member = schema.SAMPLE_PERFORMANCE_PATTERN.replace("YYYY", str(vintage))

    try:
        with zipfile.ZipFile(archive_path) as archive:
            file_names = sorted(
                entry.filename for entry in archive.infolist() if not entry.is_dir()
            )
            expected_names = sorted((orig_member, perf_member))
            if file_names != expected_names:
                raise SchemaValidationError(
                    f"{archive_path.name}: expected {expected_names}, found {file_names}"
                )
            with archive.open(orig_member) as stream:
                orig_result = validate_member(
                    stream,
                    archive_name=archive_path.name,
                    vintage=vintage,
                    member_name=orig_member,
                    file_schema=schema.ORIGINATION_SCHEMA,
                    max_rows=max_rows,
                )
            with archive.open(perf_member) as stream:
                perf_result = validate_member(
                    stream,
                    archive_name=archive_path.name,
                    vintage=vintage,
                    member_name=perf_member,
                    file_schema=schema.PERFORMANCE_SCHEMA,
                    max_rows=max_rows,
                )
    except zipfile.BadZipFile as exc:
        raise SchemaValidationError(f"Invalid ZIP archive: {archive_path.name}") from exc

    return orig_result, perf_result
