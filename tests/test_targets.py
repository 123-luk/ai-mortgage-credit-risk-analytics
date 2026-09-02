import io
import unittest

import pandas as pd

from src import schema
from src.loaders import assemble_vintage
from src.targets import (
    assert_development_vintages,
    assert_pd_feature_whitelist,
    apply_target_contract,
)


def stream(rows):
    return io.BytesIO(("\n".join("|".join(row) for row in rows) + "\n").encode("latin-1"))


def origination_row():
    row = [""] * schema.EXPECTED_ORIGINATION_COLUMN_COUNT
    row[0], row[1], row[9], row[10] = "750", "202001", "35", "200000"
    row[11], row[12], row[19] = "80", "4.250", "F20Q10000001"
    return row


def performance_row(
    period, delinquency="00", zero_balance="", upb="190000", deferred="0",
    zero_removal="", cumulative_mod="", current_mod="", bankruptcy="",
):
    row = [""] * schema.EXPECTED_PERFORMANCE_COLUMN_COUNT
    row[0], row[1], row[2], row[3], row[4] = (
        "F20Q10000001", str(period), upb, delinquency, "1"
    )
    row[8] = zero_balance
    row[9] = str(period) if zero_balance else ""
    row[11] = deferred
    row[22] = cumulative_mod
    row[26] = zero_removal
    row[30] = current_mod
    row[34] = bankruptcy
    return row


def contract_frame(**overrides):
    base = {
        "first_payment_date": 202001,
        "default_period": pd.NA,
        "default_90dpd_period": pd.NA,
        "last_period": 202012,
        "termination_period": pd.NA,
        "termination_zb_code": pd.NA,
        "ead_at_default": pd.NA,
        "disposed": False,
        "actual_loss": pd.NA,
        "zero_balance_removal_upb": pd.NA,
        "net_sales_proceeds": pd.NA,
        "delinquent_accrued_interest": pd.NA,
        "total_expenses": pd.NA,
        "mi_recoveries": pd.NA,
        "non_mi_recoveries": pd.NA,
    }
    base.update(overrides)
    return pd.DataFrame([base])


class TargetContractTests(unittest.TestCase):
    def test_no_default_complete_12m(self):
        out = apply_target_contract(contract_frame())
        self.assertTrue(bool(out.loc[0, "observation_complete_12m"]))
        self.assertFalse(bool(out.loc[0, "default_12m"]))

    def test_incomplete_12m_is_ineligible(self):
        out = apply_target_contract(contract_frame(last_period=202006))
        self.assertFalse(bool(out.loc[0, "observation_complete_12m"]))
        self.assertTrue(pd.isna(out.loc[0, "default_12m"]))

    def test_early_payoff_completes_binary_outcome(self):
        out = apply_target_contract(contract_frame(
            last_period=202006, termination_period=202006, termination_zb_code="01"
        ))
        self.assertTrue(bool(out.loc[0, "observation_complete_12m"]))
        self.assertTrue(bool(out.loc[0, "early_payoff_12m"]))
        self.assertFalse(bool(out.loc[0, "default_12m"]))

    def test_default_date_and_12m_boundary(self):
        out = apply_target_contract(contract_frame(
            default_period=202012, default_90dpd_period=202010, ead_at_default=150000
        ))
        self.assertTrue(bool(out.loc[0, "default_12m"]))
        self.assertTrue(bool(out.loc[0, "default_90dpd_sensitivity"]))
        self.assertEqual(out.loc[0, "default_month_index"], 11)
        self.assertEqual(out.loc[0, "default_date"], 202012)

    def test_loss_lgd_and_clipping_are_separate(self):
        out = apply_target_contract(contract_frame(
            disposed=True, ead_at_default=100, actual_loss=120,
            zero_balance_removal_upb=100, net_sales_proceeds=-10,
            delinquent_accrued_interest=5, total_expenses=30,
            mi_recoveries=-3, non_mi_recoveries=-2,
            bankruptcy_cramdown_costs=999,
        ))
        self.assertEqual(out.loc[0, "recomputed_actual_loss"], 120)
        self.assertEqual(out.loc[0, "raw_lgd"], 1.2)
        self.assertEqual(out.loc[0, "model_lgd"], 1.1)
        self.assertTrue(bool(out.loc[0, "lgd_model_clipped"]))

    def test_negative_and_zero_raw_lgd_are_preserved(self):
        frames = pd.concat([
            contract_frame(disposed=True, ead_at_default=100, actual_loss=-10),
            contract_frame(disposed=True, ead_at_default=100, actual_loss=0),
        ], ignore_index=True)
        out = apply_target_contract(frames)
        self.assertEqual(out.loc[0, "raw_lgd"], -0.1)
        self.assertEqual(out.loc[0, "model_lgd"], 0.0)
        self.assertEqual(out.loc[1, "raw_lgd"], 0.0)

    def test_zero_ead_protects_division(self):
        out = apply_target_contract(contract_frame(disposed=True, ead_at_default=0, actual_loss=0))
        self.assertFalse(bool(out.loc[0, "lgd_target_eligible"]))
        self.assertTrue(pd.isna(out.loc[0, "raw_lgd"]))

    def test_event_month_ead_and_default_triggers(self):
        rows = [
            performance_row(202001, "03", upb="195000", deferred="10000"),
            performance_row(202002, "06", upb="190000", deferred="10000"),
        ]
        out = assemble_vintage(stream([origination_row()]), stream(rows), 2019)
        self.assertEqual(out.loc[0, "default_90dpd_period"], 202001)
        self.assertEqual(out.loc[0, "default_period"], 202002)
        self.assertEqual(out.loc[0, "default_trigger"], "delinquency_threshold")
        self.assertEqual(out.loc[0, "ead_at_default"], 190000)

    def test_terminal_credit_event_uses_zero_balance_removal(self):
        row = performance_row(
            202001, "00", "09", upb="0", deferred="0", zero_removal="185000",
            bankruptcy="250",
        )
        out = assemble_vintage(stream([origination_row()]), stream([row]), 2019)
        self.assertEqual(out.loc[0, "default_trigger"], "terminal_credit_event")
        self.assertEqual(out.loc[0, "ead_at_default"], 185000)
        self.assertEqual(out.loc[0, "bankruptcy_cramdown_costs"], 250)

    def test_terminal_event_without_balance_has_missing_ead(self):
        row = performance_row(202001, "00", "09", upb="0", deferred="0")
        out = assemble_vintage(stream([origination_row()]), stream([row]), 2019)
        self.assertTrue(pd.isna(out.loc[0, "ead_at_default"]))

    def test_cumulative_modification_cost_uses_last_not_sum(self):
        rows = [
            performance_row(202001, cumulative_mod="1000", current_mod="1000"),
            performance_row(202002, cumulative_mod="1500", current_mod="500"),
            performance_row(202003, cumulative_mod="2000", current_mod="500"),
        ]
        out = assemble_vintage(stream([origination_row()]), stream(rows), 2019)
        self.assertEqual(out.loc[0, "cumulative_modification_costs"], 2000)
        self.assertEqual(out.loc[0, "current_period_modification_costs"], 2000)

    def test_pd_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, "feature contract violation"):
            assert_pd_feature_whitelist(["credit_score", "actual_loss"])

    def test_oot_vintage_rejected_from_development(self):
        with self.assertRaisesRegex(ValueError, "vintage contract violation"):
            assert_development_vintages([2006, 2019, 2020])


if __name__ == "__main__":
    unittest.main()
