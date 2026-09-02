"""Build a reproducible manifest for Freddie Mac Sample Dataset archives.

The script records relative archive metadata only. It never extracts, renames,
modifies, or hashes user credentials, and it fails if the expected vintage set or
archive contents are incomplete.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, schema  # noqa: E402


ARCHIVE_RE = re.compile(r"sample_(\d{4})\.zip")
MANIFEST_FIELDS = (
    "file_name",
    "file_type",
    "vintage",
    "size_bytes",
    "modified_time",
    "archive_status",
    "expected_origination_file",
    "expected_performance_file",
    "schema_version",
    "validation_status",
)


class ManifestError(ValueError):
    """Raised when raw archive coverage or structure is unsafe to ingest."""


def inspect_archive(path: Path, *, check_crc: bool = True) -> dict[str, object]:
    match = ARCHIVE_RE.fullmatch(path.name)
    if not match:
        raise ManifestError(f"Unexpected archive name: {path.name}")
    vintage = int(match.group(1))
    expected_orig = schema.SAMPLE_ORIGINATION_PATTERN.replace("YYYY", str(vintage))
    expected_perf = schema.SAMPLE_PERFORMANCE_PATTERN.replace("YYYY", str(vintage))

    try:
        with zipfile.ZipFile(path) as archive:
            actual_files = sorted(
                entry.filename for entry in archive.infolist() if not entry.is_dir()
            )
            expected_files = sorted((expected_orig, expected_perf))
            if actual_files != expected_files:
                raise ManifestError(
                    f"{path.name}: expected {expected_files}, found {actual_files}"
                )
            bad_member = archive.testzip() if check_crc else None
            if bad_member is not None:
                raise ManifestError(f"{path.name}: CRC failure in {bad_member}")
    except zipfile.BadZipFile as exc:
        raise ManifestError(f"Invalid ZIP archive: {path.name}") from exc

    stat = path.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    return {
        "file_name": path.name,
        "file_type": "freddie_mac_standard_sample_archive",
        "vintage": vintage,
        "size_bytes": stat.st_size,
        "modified_time": modified,
        "archive_status": "valid",
        "expected_origination_file": expected_orig,
        "expected_performance_file": expected_perf,
        "schema_version": schema.SCHEMA_VERSION,
        "validation_status": "archive_validated_schema_pending",
    }


def build_manifest(raw_dir: Path, *, check_crc: bool = True) -> list[dict[str, object]]:
    archives = sorted(raw_dir.glob("*.zip"))
    rows = [inspect_archive(path, check_crc=check_crc) for path in archives]

    actual_years = [int(row["vintage"]) for row in rows]
    expected_years = list(range(config.VINTAGE_START, config.VINTAGE_END + 1))
    if len(actual_years) != len(set(actual_years)):
        raise ManifestError(f"Duplicate vintages found: {actual_years}")
    if actual_years != expected_years:
        missing = sorted(set(expected_years) - set(actual_years))
        unexpected = sorted(set(actual_years) - set(expected_years))
        raise ManifestError(
            f"Vintage coverage mismatch; missing={missing}, unexpected={unexpected}"
        )
    return rows


def write_manifest(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument(
        "--output", type=Path, default=config.PROJECT_ROOT / "data" / "raw_manifest.csv"
    )
    parser.add_argument(
        "--skip-crc", action="store_true", help="Skip full CRC reads (not recommended)."
    )
    args = parser.parse_args()

    rows = build_manifest(args.raw_dir, check_crc=not args.skip_crc)
    write_manifest(rows, args.output)
    total_bytes = sum(int(row["size_bytes"]) for row in rows)
    print(f"wrote {args.output}")
    print(f"archives={len(rows)} vintages={rows[0]['vintage']}-{rows[-1]['vintage']}")
    print(f"compressed_bytes={total_bytes}")


if __name__ == "__main__":
    main()
