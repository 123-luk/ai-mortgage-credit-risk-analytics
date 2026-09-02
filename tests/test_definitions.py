import unittest

import pandas as pd

from src.definitions import economic_loss, net_recovery, realised_loss


class Release47LossSignTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "ead": [100.0],
            "zero_balance_removal_upb": [100.0],
            "delinquent_accrued_interest": [10.0],
            "total_expenses": [5.0],
            "net_sales_proceeds": [-30.0],
            "mi_recoveries": [-10.0],
            "non_mi_recoveries": [-5.0],
            "original_interest_rate": [4.0],
            "months_to_resolution": [0.0],
        })

    def test_release47_signed_components(self):
        self.assertEqual(net_recovery(self.frame).iloc[0], 40.0)
        self.assertEqual(realised_loss(self.frame).iloc[0], 70.0)

    def test_zero_month_economic_loss_equals_nominal(self):
        self.assertEqual(
            economic_loss(self.frame).iloc[0], realised_loss(self.frame).iloc[0]
        )


if __name__ == "__main__":
    unittest.main()
