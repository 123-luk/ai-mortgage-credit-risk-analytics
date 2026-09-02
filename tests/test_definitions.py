import unittest

import numpy as np
import pandas as pd

from src.definitions import clean_money, is_credit_event, parse_delinquency


class Release47IngestionDefinitionsTests(unittest.TestCase):
    def test_delinquency_parser_handles_reo_and_unknown_codes(self):
        parsed = parse_delinquency(pd.Series(["0", "6", "R", "RA", "XX", " "]))
        self.assertEqual(parsed.iloc[:4].tolist(), [0.0, 6.0, 99.0, 99.0])
        self.assertTrue(parsed.iloc[4:].isna().all())

    def test_money_cleaner_preserves_unknowns_as_missing(self):
        cleaned = clean_money(pd.Series(["12.50", "-3", "C", "U", ""]))
        self.assertEqual(cleaned.iloc[:2].tolist(), [12.5, -3.0])
        self.assertTrue(np.isnan(cleaned.iloc[2:]).all())

    def test_credit_event_contract_uses_frozen_zero_balance_codes(self):
        events = is_credit_event(pd.Series(["2", "03", "09", "15", "01", "16"]))
        self.assertEqual(events.tolist(), [True, True, True, True, False, False])


if __name__ == "__main__":
    unittest.main()
