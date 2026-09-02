"""Central project configuration.

Business choices live here. Freddie Mac file-shape metadata lives separately in
``src.schema`` so that changing a development/OOT window cannot silently change
the schema contract used to validate raw files.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

VINTAGE_START = 2006
VINTAGE_END = 2023
DEVELOPMENT_START = 2006
DEVELOPMENT_END = 2019
OOT_START = 2020
OOT_END = 2023
PERFORMANCE_CUTOFF = date(2026, 3, 31)
RANDOM_SEED = 42

# Streaming is sized from observed line length at runtime. These bounds keep a
# performance chunk conservative on an ordinary laptop while avoiding thousands
# of tiny reads. The target refers to the approximate in-memory pandas footprint,
# not compressed ZIP bytes.
PERFORMANCE_CHUNK_TARGET_MIB = 64
PERFORMANCE_CHUNK_MIN_ROWS = 25_000
PERFORMANCE_CHUNK_MAX_ROWS = 250_000
SCHEMA_VALIDATION_SAMPLE_ROWS = 100


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = RAW_DATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR
    output_dir: Path = OUTPUT_DIR
    vintage_start: int = VINTAGE_START
    vintage_end: int = VINTAGE_END
    development_start: int = DEVELOPMENT_START
    development_end: int = DEVELOPMENT_END
    oot_start: int = OOT_START
    oot_end: int = OOT_END
    performance_cutoff: date = PERFORMANCE_CUTOFF
    random_seed: int = RANDOM_SEED
    performance_chunk_target_mib: int = PERFORMANCE_CHUNK_TARGET_MIB
    performance_chunk_min_rows: int = PERFORMANCE_CHUNK_MIN_ROWS
    performance_chunk_max_rows: int = PERFORMANCE_CHUNK_MAX_ROWS

    def validate(self) -> None:
        """Fail if modelling windows overlap incorrectly or exceed project scope."""
        if not (
            self.vintage_start
            <= self.development_start
            <= self.development_end
            < self.oot_start
            <= self.oot_end
            <= self.vintage_end
        ):
            raise ValueError("Development/OOT windows must be ordered and non-overlapping.")


CONFIG = ProjectConfig()
CONFIG.validate()
