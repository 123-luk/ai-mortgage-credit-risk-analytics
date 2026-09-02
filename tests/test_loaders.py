import io
import unittest

from src import schema
from src.loaders import assemble_vintage, load_origination, summarize_performance


def stream(rows):
    return io.BytesIO(("\n".join("|".join(row) for row in rows) + "\n").encode("latin-1"))


def origination_row():
    row = [""] * schema.EXPECTED_ORIGINATION_COLUMN_COUNT
    row[0], row[1], row[9] = "9999", "201502", "999"
    row[10], row[11], row[12] = "200000", "80", "4.250"
    row[19] = "F15Q10000001"
    return row


def performance_row(period, delinquency="00", zero_balance=""):
    row = [""] * schema.EXPECTED_PERFORMANCE_COLUMN_COUNT
    row[0], row[1], row[2], row[3], row[4] = (
        "F15Q10000001", str(period), "190000.00", delinquency, "1"
    )
    row[8], row[9], row[11] = zero_balance, (str(period) if zero_balance else ""), "0"
    if zero_balance:
        row[26] = "185000.00"
    return row


class LoaderTests(unittest.TestCase):
    def test_origination_parser_applies_missing_sentinels(self):
        result = load_origination(stream([origination_row()]))
        self.assertEqual(len(result), 1)
        self.assertTrue(result.loc[0, "credit_score"] != result.loc[0, "credit_score"])
        self.assertTrue(result.loc[0, "original_dti"] != result.loc[0, "original_dti"])

    def test_performance_parser_aggregates_chunks(self):
        rows = [performance_row(201501), performance_row(201502, "06")]
        result, quality = summarize_performance(stream(rows), chunksize=1, return_quality=True)
        self.assertEqual(len(result), 1)
        self.assertTrue(bool(result.loc[0, "ever_default"]))
        self.assertEqual(int(result.loc[0, "months_observed"]), 2)
        self.assertEqual(quality["duplicate_loan_month_rows"], 0)

    def test_loader_smoke_tiny_synthetic_fixture(self):
        perf = [performance_row(201501), performance_row(201502, "06", "09")]
        result, quality = assemble_vintage(
            stream([origination_row()]), stream(perf), 2015, return_quality=True
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(quality["performance_rows"], 2)
        self.assertEqual(quality["performance_ids_missing_from_origination"], 0)
        self.assertEqual(result.loc[0, "vintage_year"], 2015)


if __name__ == "__main__":
    unittest.main()
