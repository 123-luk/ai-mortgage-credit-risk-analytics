"""Versioned Freddie Mac SFLLD schema contract.

Authority: Freddie Mac Release 47 documentation effective July 2026. This module
describes what the official files look like. It deliberately does not contain
development/OOT modelling choices; those live in :mod:`src.config`.

Compatibility views in ``src.layout`` and ``src.loaders`` are derived from this
contract so the official field order remains authoritative.
"""

from dataclasses import dataclass
from datetime import date


SCHEMA_VERSION = "freddie_mac_sflld_release_47_2026_07"
FREDDIE_MAC_RELEASE = 47
RELEASE_DATE = date(2026, 7, 29)
EFFECTIVE_MONTH = "2026-07"
ORIGINATION_CUTOFF = date(2026, 3, 31)
PERFORMANCE_CUTOFF = date(2026, 3, 31)
DELIMITER = "|"
HAS_HEADER_ROW = False

# Release 47 contains complete calendar vintages through 2025 and a partial 2026
# vintage through the origination cutoff. Project modelling uses only 2006-2023.
AVAILABLE_FULL_VINTAGE_RANGE = (1999, 2025)
AVAILABLE_PARTIAL_VINTAGE = 2026

OFFICIAL_SOURCES = {
    "dataset_page": "https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset",
    "general_user_guide": "https://www.freddiemac.com/fmac-resources/research/pdf/general_user_guide_july_2026.pdf",
    "file_layout": "https://www.freddiemac.com/fmac-resources/research/pdf/file_layout_july_2026.xlsx",
    "file_headers": "https://www.freddiemac.com/fmac-resources/research/docs/file_headers_july_2026.zip",
    "disclosure_changes": "https://www.freddiemac.com/fmac-resources/research/pdf/disclosure-changes-summary.pdf",
    "release_notes": "https://www.freddiemac.com/fmac-resources/research/pdf/release_notes.pdf",
    "release_47_format_samples": "https://www.freddiemac.com/fmac-resources/research/docs/release-47-sample-files.zip",
    "terms": "https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf",
}

STANDARD_ZIP_PATTERN = "historical_data_YYYYQn.zip"
STANDARD_ORIGINATION_PATTERN = "orig_YYYYQn.txt"
STANDARD_PERFORMANCE_PATTERN = "perf_YYYYQn.txt"
SAMPLE_ZIP_PATTERN = "sample_YYYY.zip"
SAMPLE_ORIGINATION_PATTERN = "sample_orig_YYYY.txt"
SAMPLE_PERFORMANCE_PATTERN = "sample_perf_YYYY.txt"


@dataclass(frozen=True)
class FieldSpec:
    position: int
    official_name: str
    normalized_name: str
    data_type: str
    max_length: int
    description: str
    valid_values: str = "See General User Guide"
    missing_value: str = "Null when unavailable/not applicable unless otherwise stated"
    required_for_project: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileSchema:
    file_type: str
    fields: tuple[FieldSpec, ...]

    @property
    def expected_column_count(self) -> int:
        return len(self.fields)

    @property
    def official_field_order(self) -> tuple[str, ...]:
        return tuple(field.official_name for field in self.fields)

    @property
    def normalized_field_order(self) -> tuple[str, ...]:
        return tuple(field.normalized_name for field in self.fields)

    @property
    def required_project_fields(self) -> frozenset[str]:
        return frozenset(
            field.normalized_name for field in self.fields if field.required_for_project
        )

    def validate_contract(self) -> None:
        expected_positions = list(range(1, len(self.fields) + 1))
        actual_positions = [field.position for field in self.fields]
        if actual_positions != expected_positions:
            raise ValueError(f"{self.file_type}: field positions are not contiguous.")
        normalized = self.normalized_field_order
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"{self.file_type}: normalized field names are not unique.")


F = FieldSpec

ORIGINATION_SCHEMA = FileSchema(
    file_type="origination",
    fields=(
        F(1, "Classic FICO®", "credit_score", "Numeric", 4, "Classic FICO score used at origination.", "300-850", "9999", True, ("classic_fico",)),
        F(2, "First Payment Date", "first_payment_date", "Date", 6, "First scheduled payment month.", "YYYYMM", "Null", True),
        F(3, "First Time Homebuyer Indicator", "first_time_homebuyer_flag", "Alpha", 1, "Whether a borrower is a first-time homebuyer.", "Y, N, 9", "9", False, ("first_time_homebuyer_indicator",)),
        F(4, "Maturity Date", "maturity_date", "Date", 6, "Scheduled maturity month.", "YYYYMM", "Null", False),
        F(5, "Metropolitan Statistical Area (MSA) Or Metropolitan Division", "msa", "Numeric", 5, "MSA or Metropolitan Division code.", "Official geographic code", "Null", False),
        F(6, "Mortgage Insurance Percentage (MI %)", "mi_pct", "Numeric", 3, "Mortgage insurance coverage at acquisition.", "0 or 1-55", "999", True),
        F(7, "Number of Units", "number_of_units", "Numeric", 2, "Dwelling-unit count.", "1-4", "99", False),
        F(8, "Occupancy Status", "occupancy_status", "Alpha", 1, "Property occupancy classification.", "P, I, S", "9", True),
        F(9, "Original Combined Loan-to-Value (CLTV)", "original_cltv", "Numeric", 3, "Combined LTV at origination.", "Vintage-dependent percentage range", "999", True),
        F(10, "Original Debt-to-Income (DTI) Ratio", "original_dti", "Numeric", 3, "Borrower DTI at origination.", "0-65", "999", True),
        F(11, "Original UPB", "original_upb", "Numeric", 12, "Original unpaid principal balance.", "Dollar amount, rounded to nearest 1,000", "Null", True),
        F(12, "Original Loan-to-Value (LTV)", "original_ltv", "Numeric", 3, "LTV at origination.", "Vintage-dependent percentage range", "999", True),
        F(13, "Original Interest Rate", "original_interest_rate", "Numeric - 6,3", 6, "Original note interest rate.", "Percent", "Null", True),
        F(14, "Channel", "channel", "Alpha", 1, "Origination channel.", "R, B, C, T", "9", True),
        F(15, "Prepayment Penalty Indicator", "ppm_flag", "Alpha", 1, "Whether a prepayment penalty applies.", "Y, N", "Null", False, ("prepayment_penalty_indicator",)),
        F(16, "Amortization Type", "amortization_type", "Alpha", 5, "Fixed- or adjustable-rate classification.", "FRM, ARM", "Null", False),
        F(17, "Property State", "property_state", "Alpha", 2, "State or territory abbreviation.", "US state/territory code", "Null", False),
        F(18, "Property Type", "property_type", "Alpha", 2, "Collateral property classification.", "CP, CO, PU, SF, MH", "99", False),
        F(19, "Postal Code", "postal_code", "Alpha", 3, "First three digits of property postal code.", "###", "000", False),
        F(20, "Loan Identifier", "loan_sequence_number", "Alpha Numeric - PYYQnXXXXXXX", 12, "Unique masked loan identifier.", "PYYQnXXXXXXX", "Null", True, ("loan_identifier",)),
        F(21, "Loan Purpose", "loan_purpose", "Alpha", 1, "Purchase/refinance purpose.", "P, C, N, R", "9", True),
        F(22, "Original Loan Term", "original_loan_term", "Numeric", 3, "Original scheduled term in months.", "Months", "Null", True),
        F(23, "Number of Borrowers", "number_of_borrowers", "Numeric", 2, "Borrower count at origination.", "1-10", "99", False),
        F(24, "Seller Name", "seller_name", "Alpha Numeric", 60, "Seller name subject to disclosure masking.", "Seller name or OTHER", "Null", False),
        F(25, "Super Conforming Flag", "super_conforming_flag", "Alpha", 1, "Super-conforming mortgage indicator.", "Y, N", "Null", False),
        F(26, "Pre-HARP Loan Sequence Number", "pre_harp_loan_sequence_number", "Alpha Numeric - PYYQnXXXXXXX", 12, "Identifier of the pre-HARP loan.", "PYYQnXXXXXXX", "Null", False),
        F(27, "Special Eligibility Program", "special_eligibility_program", "Alpha Numeric", 1, "Freddie Mac special-program indicator.", "H, F, R", "Null", False, ("program_indicator",)),
        F(28, "HARP Indicator", "harp_indicator", "Alpha", 1, "Relief Refinance indicator.", "Y, N", "Null", False),
        F(29, "Property Valuation Method", "property_valuation_method", "Numeric", 1, "Valuation method used at origination.", "1, 2, 3, 4, 7", "7", False),
        F(30, "Interest Only (I/O) Indicator", "interest_only_indicator", "Alpha", 1, "Interest-only feature indicator.", "Y, N", "Null", False),
        F(31, "VantageScore® 4.0", "vantagescore_4_0", "Numeric", 4, "VantageScore 4.0 used at origination.", "300-850", "9999", False, ("vantagescore4",)),
    ),
)

PERFORMANCE_SCHEMA = FileSchema(
    file_type="monthly_performance",
    fields=(
        F(1, "Loan Identifier", "loan_sequence_number", "Alpha Numeric - PYYQnXXXXXXX", 12, "Unique masked loan identifier.", "PYYQnXXXXXXX", "Null", True, ("loan_identifier",)),
        F(2, "Period", "monthly_reporting_period", "Date", 6, "Monthly reporting period.", "YYYYMM", "Null", True, ("period",)),
        F(3, "Current Actual UPB", "current_actual_upb", "Numeric - 12,2", 12, "Current total UPB.", "Dollar amount", "Null", True),
        F(4, "Current Loan Delinquency Status", "current_loan_delinquency_status", "Alpha Numeric", 3, "Current delinquency bucket.", "00-99, RA, XX", "XX", True),
        F(5, "Loan Age", "loan_age", "Numeric", 3, "Scheduled payments elapsed.", "Months", "Null", True),
        F(6, "Remaining Months to Legal Maturity", "remaining_months_to_legal_maturity", "Numeric", 3, "Months remaining to legal maturity.", "Months", "Null", False),
        F(7, "Underwriting Defect and Major Servicing Defect Settlement Date", "defect_settlement_date", "Date", 6, "Defect settlement month.", "YYYYMM", "Null", False),
        F(8, "Modification Flag", "modification_flag", "Alpha", 1, "Current/prior modification indicator.", "Y, P", "Null", False),
        F(9, "Zero Balance Code", "zero_balance_code", "Numeric", 2, "Reason the balance reached zero.", "01, 02, 03, 09, 15, 16, 96", "Null", True),
        F(10, "Zero Balance Effective Date", "zero_balance_effective_date", "Date", 6, "Termination-event month.", "YYYYMM", "Null", True),
        F(11, "Current Interest Rate", "current_interest_rate", "Numeric - 8,3", 8, "Interest rate in the reporting period.", "Percent", "Null", False),
        F(12, "Current Non-Interest Bearing UPB", "current_non_interest_bearing_upb", "Numeric", 12, "Non-interest-bearing portion of current UPB.", "Dollar amount", "Null", True, ("current_deferred_upb",)),
        F(13, "Due Date of Last Paid Installment (DDLPI)", "ddlpi", "Date", 6, "Paid-through due date.", "YYYYMM", "Null", False),
        F(14, "MI Recoveries", "mi_recoveries", "Numeric - 12,2", 12, "Mortgage-insurance recovery amount.", "Recovery/gain is negative", "Null", True),
        F(15, "Net Sales Proceeds", "net_sales_proceeds", "Alpha-Numeric", 14, "Net proceeds from property sale.", "Recovery/gain is negative; legacy codes may occur", "Null", True),
        F(16, "Non MI Recoveries", "non_mi_recoveries", "Numeric - 12,2", 12, "Non-MI recovery amount.", "Recovery/gain is negative", "Null", True),
        F(17, "Total Expenses", "total_expenses", "Numeric - 12,2", 12, "Aggregate disposition expenses.", "Expense/loss is positive", "Null", True, ("expenses",)),
        F(18, "Legal Costs", "legal_costs", "Numeric - 12,2", 12, "Legal costs associated with disposition.", "Expense/loss is positive", "Null", True),
        F(19, "Maintenance and Preservation Costs", "maintenance_preservation_costs", "Numeric - 12,2", 12, "Property maintenance and preservation costs.", "Expense/loss is positive", "Null", True),
        F(20, "Taxes and Insurance", "taxes_and_insurance", "Numeric - 12,2", 12, "Taxes and insurance associated with disposition.", "Expense/loss is positive", "Null", True),
        F(21, "Miscellaneous Expenses", "miscellaneous_expenses", "Numeric - 12,2", 12, "Other disposition expenses.", "Expense/loss is positive", "Null", True),
        F(22, "Actual Loss", "actual_loss", "Numeric - 12,2", 12, "Freddie Mac calculated actual loss.", "Loss positive; gain negative", "Null, including recent dispositions", True, ("actual_loss_calculation",)),
        F(23, "Cumulative Modification Costs", "cumulative_modification_costs", "Numeric - 12,2", 12, "Cumulative modification costs through the period.", "Dollar amount", "Null", False, ("modification_cost",)),
        F(24, "Interest Rate Step Indicator", "interest_rate_step_indicator", "Alpha", 1, "Whether the latest modification has a step rate.", "Y, N", "Null", False, ("step_modification_flag",)),
        F(25, "Payment Deferral Flag", "payment_deferral_flag", "Alpha", 1, "Current/prior payment deferral indicator.", "C, P", "Null", False, ("deferred_payment_plan",)),
        F(26, "Estimated Loan-to-Value (ELTV)", "eltv", "Numeric", 4, "Estimated current LTV.", "1-998", "999", False),
        F(27, "Zero Balance Removal UPB", "zero_balance_removal_upb", "Numeric - 12,2", 12, "UPB removed at zero-balance event.", "Dollar amount", "Null", True),
        F(28, "Delinquent Accrued Interest", "delinquent_accrued_interest", "Numeric - 12,2", 12, "Accrued interest at disposition.", "Expense/loss is positive", "Null", True),
        F(29, "Delinquency Due to Disaster", "delinquency_due_to_disaster", "Alpha", 1, "Disaster-related delinquency indicator.", "Y", "Null", False),
        F(30, "Borrower Assistance Plan", "borrower_assistance_plan", "Alpha", 1, "Borrower workout-plan type.", "F, R, T", "Null", False, ("borrower_assistance_status_code",)),
        F(31, "Current Period Modification Costs", "current_period_modification_costs", "Numeric - 12,2", 12, "Modification cost for the current period.", "Dollar amount", "Null", False, ("current_month_modification_cost",)),
        F(32, "Current Interest Bearing UPB", "current_interest_bearing_upb", "Numeric - 12,2", 12, "Interest-bearing portion of current UPB.", "Dollar amount", "Null", False, ("interest_bearing_upb",)),
        F(33, "Mortgage Insurance Cancellation Indicator", "mi_cancellation_indicator", "Alpha", 1, "Whether mortgage insurance has been cancelled.", "Y, N, 7", "7 or Null", False),
        F(34, "Servicer Name", "servicer_name", "Alpha Numeric", 60, "Servicer name subject to disclosure masking.", "Servicer name or OTHER", "Null", False),
        F(35, "Bankruptcy Cramdown Costs", "bankruptcy_cramdown_costs", "Numeric - 12,2", 12, "Court-imposed bankruptcy cramdown costs.", "Dollar amount", "Null when not applicable", False),
    ),
)

ORIGINATION_SCHEMA.validate_contract()
PERFORMANCE_SCHEMA.validate_contract()

EXPECTED_ORIGINATION_COLUMN_COUNT = ORIGINATION_SCHEMA.expected_column_count
EXPECTED_PERFORMANCE_COLUMN_COUNT = PERFORMANCE_SCHEMA.expected_column_count
REQUIRED_ORIGINATION_FIELDS = ORIGINATION_SCHEMA.required_project_fields
REQUIRED_PERFORMANCE_FIELDS = PERFORMANCE_SCHEMA.required_project_fields

# Release 47 sign convention. The legacy model assumes the opposite convention
# and must not process Release 47 files until its loss formula is explicitly adapted.
RECOVERIES_AND_GAINS_SIGN = "negative"
EXPENSES_AND_LOSSES_SIGN = "positive"
