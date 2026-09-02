import io
import unittest

from src import schema
from src.schema_validation import SchemaValidationError, validate_member


def origination_values():
    values = [""] * schema.EXPECTED_ORIGINATION_COLUMN_COUNT
    values[0] = "750"
    values[1] = "201502"
    values[9] = "35"
    values[10] = "200000"
    values[11] = "80"
    values[12] = "4.250"
    values[19] = "F15Q10000001"
    return values


class SchemaValidationTests(unittest.TestCase):
    def validate_orig(self, values):
        raw = ("|".join(values) + "\n").encode("latin-1")
        return validate_member(
            io.BytesIO(raw), archive_name="sample_2015.zip", vintage=2015,
            member_name="sample_orig_2015.txt",
            file_schema=schema.ORIGINATION_SCHEMA, max_rows=1,
        )

    def test_schema_valid_case(self):
        result = self.validate_orig(origination_values())
        self.assertEqual(result.validation_status, "pass")
        self.assertEqual(result.observed_column_counts, "31")

    def test_schema_invalid_column_count(self):
        with self.assertRaisesRegex(SchemaValidationError, "expected 31 columns"):
            self.validate_orig(origination_values()[:-1])

    def test_missing_required_field(self):
        values = origination_values()
        values[19] = ""
        with self.assertRaisesRegex(SchemaValidationError, "required field Loan Identifier"):
            self.validate_orig(values)

    def test_malformed_row(self):
        with self.assertRaisesRegex(SchemaValidationError, "pipe delimiter not found"):
            validate_member(
                io.BytesIO(b"not-a-pipe-record\n"), archive_name="sample_2015.zip",
                vintage=2015, member_name="sample_orig_2015.txt",
                file_schema=schema.ORIGINATION_SCHEMA, max_rows=1,
            )


if __name__ == "__main__":
    unittest.main()
