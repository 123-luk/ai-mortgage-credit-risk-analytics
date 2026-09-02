"""Write a machine-readable audit of official Sample Dataset ZIP members."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUT_DIR, RAW_DATA_DIR, VINTAGE_END, VINTAGE_START  # noqa: E402
from src.schema import (  # noqa: E402
    SAMPLE_ORIGINATION_PATTERN,
    SAMPLE_PERFORMANCE_PATTERN,
    SAMPLE_ZIP_PATTERN,
)


FIELDS = [
    "archive_name", "vintage", "member_role", "actual_member_name",
    "compressed_size_bytes", "uncompressed_size_bytes", "crc32_hex",
    "archive_crc_status", "naming_status",
]


def main() -> None:
    rows = []
    for vintage in range(VINTAGE_START, VINTAGE_END + 1):
        archive_name = SAMPLE_ZIP_PATTERN.replace("YYYY", str(vintage))
        archive_path = RAW_DATA_DIR / archive_name
        expected = {
            "origination": SAMPLE_ORIGINATION_PATTERN.replace("YYYY", str(vintage)),
            "performance": SAMPLE_PERFORMANCE_PATTERN.replace("YYYY", str(vintage)),
        }
        try:
            with ZipFile(archive_path) as archive:
                members = {info.filename: info for info in archive.infolist() if not info.is_dir()}
                if set(members) != set(expected.values()):
                    raise ValueError(
                        f"{archive_name}: expected {sorted(expected.values())}, found {sorted(members)}"
                    )
                bad_member = archive.testzip()
                if bad_member:
                    raise ValueError(f"{archive_name}: CRC failure in {bad_member}")
                for role, member_name in expected.items():
                    info = members[member_name]
                    rows.append({
                        "archive_name": archive_name,
                        "vintage": vintage,
                        "member_role": role,
                        "actual_member_name": member_name,
                        "compressed_size_bytes": info.compress_size,
                        "uncompressed_size_bytes": info.file_size,
                        "crc32_hex": f"{info.CRC:08X}",
                        "archive_crc_status": "pass",
                        "naming_status": "official_sample_name_pass",
                    })
        except (BadZipFile, FileNotFoundError) as exc:
            raise SystemExit(f"ZIP audit failed: {archive_name}: {exc}") from exc

    output = OUTPUT_DIR / "data_quality" / "zip_content_audit.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output}")
    print(f"archives={len(rows) // 2} members={len(rows)} crc=PASS naming=PASS")


if __name__ == "__main__":
    main()
