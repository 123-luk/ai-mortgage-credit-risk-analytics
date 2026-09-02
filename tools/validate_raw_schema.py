"""Validate small row samples from every Freddie Mac Sample archive."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, schema  # noqa: E402
from src.schema_validation import FileValidationResult, validate_archive_sample  # noqa: E402


RESULT_FIELDS = tuple(FileValidationResult.__dataclass_fields__)


def update_manifest(manifest_path: Path, validation_status: str) -> None:
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    if not fieldnames or "validation_status" not in fieldnames:
        raise ValueError(f"Manifest lacks validation_status: {manifest_path}")
    for row in rows:
        row["validation_status"] = validation_status
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument("--max-rows", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.OUTPUT_DIR / "data_quality" / "schema_validation.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=config.PROJECT_ROOT / "data" / "raw_manifest.csv",
    )
    args = parser.parse_args()
    if args.max_rows < 5 or args.max_rows > 1000:
        raise ValueError("max_rows must be between 5 and 1000")

    results: list[FileValidationResult] = []
    for vintage in range(config.VINTAGE_START, config.VINTAGE_END + 1):
        archive = args.raw_dir / schema.SAMPLE_ZIP_PATTERN.replace("YYYY", str(vintage))
        orig_result, perf_result = validate_archive_sample(
            archive, vintage, max_rows=args.max_rows
        )
        results.extend((orig_result, perf_result))
        print(
            f"{archive.name}: orig={orig_result.observed_column_counts} "
            f"perf={perf_result.observed_column_counts} PASS"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(result.to_dict() for result in results)

    status = f"release_47_schema_validated_{args.max_rows}_rows"
    update_manifest(args.manifest, status)
    print(f"wrote {args.output}")
    print(f"updated {args.manifest}: {status}")


if __name__ == "__main__":
    main()
