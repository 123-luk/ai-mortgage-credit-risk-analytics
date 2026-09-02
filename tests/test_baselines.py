import unittest

import numpy as np
import pandas as pd

from src.baselines import build_pd_pipeline
from src.targets import (
    PD_CATEGORICAL_FEATURES,
    PD_FEATURE_WHITELIST,
    PD_NUMERIC_FEATURES,
)
from src.woe import fit_woe


class BaselineLeakageTests(unittest.TestCase):
    def training_frame(self):
        rows = []
        for index, dti in enumerate([10.0, 20.0, np.nan, 30.0]):
            row = {}
            for feature in PD_NUMERIC_FEATURES:
                row[feature] = float(700 + index) if feature == "credit_score" else 50.0
            row["original_dti"] = dti
            for feature in PD_CATEGORICAL_FEATURES:
                row[feature] = "A" if index < 2 else "B"
            rows.append(row)
        return pd.DataFrame(rows)[list(PD_FEATURE_WHITELIST)]

    def test_numeric_imputation_is_fit_on_training_only(self):
        train = self.training_frame()
        model = build_pd_pipeline().fit(train, [0, 1, 0, 1])
        numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
        dti_index = list(PD_NUMERIC_FEATURES).index("original_dti")
        self.assertEqual(numeric.named_steps["impute"].statistics_[dti_index], 20.0)
        test = train.iloc[[0]].copy()
        test["original_dti"] = 999.0
        self.assertEqual(len(model.predict_proba(test)), 1)

    def test_unknown_category_is_accepted_without_refit(self):
        train = self.training_frame()
        model = build_pd_pipeline().fit(train, [0, 1, 0, 1])
        test = train.iloc[[0]].copy()
        test["channel"] = "UNSEEN"
        self.assertEqual(len(model.predict_proba(test)), 1)

    def test_woe_missing_is_explicit_bin(self):
        table, _, _ = fit_woe(
            pd.Series([10.0, 20.0, np.nan, 30.0, 40.0]),
            pd.Series([0, 0, 1, 0, 1]), "dti", max_bins=2,
        )
        self.assertIn("MISSING", set(table["bin"]))


if __name__ == "__main__":
    unittest.main()
