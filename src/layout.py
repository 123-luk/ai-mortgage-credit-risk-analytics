"""Compatibility view of the versioned Release 47 schema contract.

Raw files are pipe-delimited and have no header. The authoritative field
metadata lives in :mod:`src.schema`; this module retains compatibility constants
for existing pipeline modules without maintaining a second, divergent layout.
"""

from .schema import ORIGINATION_SCHEMA, PERFORMANCE_SCHEMA


ORIG_COLUMNS = list(ORIGINATION_SCHEMA.normalized_field_order)
SVCG_COLUMNS = list(PERFORMANCE_SCHEMA.normalized_field_order)
ORIG_N_COLS = ORIGINATION_SCHEMA.expected_column_count  # Release 47: 31
SVCG_N_COLS = PERFORMANCE_SCHEMA.expected_column_count  # Release 47: 35


def assert_columns(n_found, expected, kind):
    """Stop before assigning names when a no-header file has the wrong width."""
    if n_found != expected:
        raise ValueError(
            f"{kind} file has {n_found} columns but the Release 47 layout expects "
            f"{expected}. STOP: do not guess a mapping; re-check the official "
            "Freddie Mac file layout and release version."
        )
