"""Release 47 ingestion normalization helpers.

The frozen target, EAD, Actual Loss, and LGD definitions live in
`src.targets`. This module is intentionally limited to raw performance-field
normalization used by `src.loaders`; it does not define an alternative risk
target or regulatory overlay.
"""

import numpy as np
import pandas as pd


CREDIT_EVENT_ZB_CODES = frozenset({"02", "03", "09", "15"})


def parse_delinquency(series):
    """Parse Freddie Mac delinquency text without treating unknowns as current."""
    values = series.astype(str).str.strip().str.upper()
    values = values.replace({"R": "99", "RA": "99"})
    return pd.to_numeric(values, errors="coerce")


def clean_money(series):
    """Convert Release 47 money fields to numeric, preserving unknowns as NaN."""
    values = series.astype(str).str.strip()
    values = values.replace({"": np.nan, "C": np.nan, "U": np.nan})
    return pd.to_numeric(values, errors="coerce")


def is_credit_event(zb_code_series):
    """Identify the frozen credit-event Zero Balance Codes 02/03/09/15."""
    values = zb_code_series.astype(str).str.strip().str.zfill(2)
    return values.isin(CREDIT_EVENT_ZB_CODES)
