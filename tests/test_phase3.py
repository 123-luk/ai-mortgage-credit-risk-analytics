import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import scorecard
from src.baselines import build_pd_pipeline
from src.phase3 import (
    FrozenScorer,
    apply_psi_spec,
    assert_oot_scoring_frame,
    numeric_psi_spec,
    psi_value,
    scenario_expected_loss,
    select_satellite_training_window,
    verify_frozen_artifacts,
)
from src.targets import PD_FEATURE_WHITELIST, assert_development_vintages
from tools.run_phase3_stress import validate_config


def synthetic_pd_frame(years):
    n = len(years)
    return pd.DataFrame({
        "vintage_year": years,
        "credit_score": [620, 660, 700, 740, 680, 720][:n],
        "original_ltv": [90, 80, 70, 60, 85, 75][:n],
        "original_cltv": [90, 80, 70, 60, 85, 75][:n],
        "original_dti": [45, 40, 35, 30, 42, 32][:n],
        "original_upb": [100000, 150000, 200000, 250000, 175000, 225000][:n],
        "original_interest_rate": [7, 6, 5, 4, 6.5, 4.5][:n],
        "original_loan_term": [360] * n,
        "mi_pct": [0, 12, 0, 0, 6, 0][:n],
        "loan_purpose": ["P", "C", "N", "P", "C", "P"][:n],
        "occupancy_status": ["P"] * n,
        "channel": ["R", "B", "C", "R", "B", "C"][:n],
        "property_type": ["SF"] * n,
    })


def test_oot_vintages_cannot_enter_development_fit_contract():
    with pytest.raises(ValueError):
        assert_development_vintages([2006, 2019, 2020])
    assert_oot_scoring_frame(pd.DataFrame({"vintage_year": [2020, 2023]}))
    with pytest.raises(ValueError):
        assert_oot_scoring_frame(pd.DataFrame({"vintage_year": [2019, 2020]}))


def test_frozen_scorer_is_prediction_only():
    assert not hasattr(FrozenScorer(None, None, None), "fit")


def test_frozen_artifact_hash_mismatch_fails(tmp_path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"frozen")
    import hashlib
    expected = hashlib.sha256(b"frozen").hexdigest()
    manifest = {"artifacts": {"model": {"path": "model.joblib", "sha256": expected}}}
    assert verify_frozen_artifacts(tmp_path, manifest)["model"] == expected
    artifact.write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        verify_frozen_artifacts(tmp_path, manifest)


def test_development_psi_bins_are_reused_for_oot():
    development = pd.Series([1, 2, 3, 4, 5, 6, np.nan])
    oot = pd.Series([0, 2, 7, np.nan])
    spec = numeric_psi_spec(development, max_bins=3)
    original_edges = list(spec["edges"])
    reference = apply_psi_spec(development, spec)
    comparison = apply_psi_spec(oot, spec)
    value, detail = psi_value(reference, comparison)
    assert spec["edges"] == original_edges
    assert value >= 0
    assert "MISSING" in set(detail["bin"])


def test_oot_transform_keeps_training_imputation_statistics():
    train = synthetic_pd_frame([2006, 2007, 2008, 2009, 2010, 2011])
    target = np.array([1, 0, 0, 1, 0, 0])
    model = build_pd_pipeline(PD_FEATURE_WHITELIST).fit(train[list(PD_FEATURE_WHITELIST)], target)
    imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
    before = imputer.statistics_.copy()
    oot = synthetic_pd_frame([2020, 2021])
    oot.loc[0, "credit_score"] = np.nan
    first = model.predict_proba(oot[list(PD_FEATURE_WHITELIST)])[:, 1]
    second = model.predict_proba(oot[list(PD_FEATURE_WHITELIST)])[:, 1]
    np.testing.assert_array_equal(imputer.statistics_, before)
    np.testing.assert_allclose(first, second)


def test_score_scaling_is_identical_and_deterministic():
    factor, offset = scorecard.scaling_params(600, 50, 20)
    assert factor == pytest.approx(20 / np.log(2))
    logits = np.array([-2.0, 0.0, 2.0])
    np.testing.assert_allclose(
        scorecard.score_from_logit(logits, factor, offset),
        scorecard.score_from_logit(logits, factor, offset),
    )


def test_stress_config_and_calculation_are_deterministic():
    config = json.loads((Path(__file__).parents[1] / "config" / "stress_scenarios.json").read_text())
    validate_config(config)
    assert scenario_expected_loss(1000, 0.02, 0.4) == pytest.approx(8.0)
    assert scenario_expected_loss(1000, 0.02, 0.4) == scenario_expected_loss(1000, 0.02, 0.4)
    with pytest.raises(ValueError):
        scenario_expected_loss(1000, 1.2, 0.4)


def test_no_future_macro_information_in_training_window():
    panel = pd.DataFrame({
        "sample": ["development", "development", "forward_oot", "forward_oot"],
        "year": [2006, 2019, 2020, 2023],
        "value": [1, 2, 3, 4],
    })
    selected = select_satellite_training_window(panel, 2006, 2019)
    assert set(selected["year"]) == {2006, 2019}
    assert selected["sample"].eq("development").all()
