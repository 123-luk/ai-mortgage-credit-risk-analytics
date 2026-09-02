import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.challenger import (
    FrozenXGBoostScorer,
    assert_development_calibration_frame,
    assert_development_tuning_frame,
    assert_spec_hash,
    assert_xgboost_feature_contract,
    build_xgboost_preprocessor,
    class_weight_value,
    temporal_split,
    validate_search_config,
    validate_temporal_folds,
)
from src.phase3 import apply_psi_spec, numeric_psi_spec
from src.targets import PD_FEATURE_WHITELIST


def feature_frame(years, categories=None):
    n = len(years)
    categories = categories or ["R"] * n
    return pd.DataFrame({
        "vintage_year": years, "pd_target_eligible": [True] * n,
        "default_12m": ([0, 1] * ((n + 1) // 2))[:n],
        "credit_score": np.linspace(620, 760, n), "original_ltv": np.linspace(95, 60, n),
        "original_cltv": np.linspace(97, 62, n), "original_dti": np.linspace(45, 25, n),
        "original_upb": np.linspace(100000, 300000, n),
        "original_interest_rate": np.linspace(7, 4, n), "original_loan_term": [360] * n,
        "mi_pct": [0] * n, "loan_purpose": ["P"] * n, "occupancy_status": ["P"] * n,
        "channel": categories, "property_type": ["SF"] * n,
    })


def test_only_frozen_twelve_features_are_accepted():
    assert_xgboost_feature_contract(PD_FEATURE_WHITELIST)
    with pytest.raises(ValueError):
        assert_xgboost_feature_contract(PD_FEATURE_WHITELIST[:-1])


def test_performance_feature_is_rejected():
    with pytest.raises(ValueError):
        assert_xgboost_feature_contract([*PD_FEATURE_WHITELIST[:-1], "actual_loss"])


def test_temporal_fold_boundaries_and_no_future_training():
    folds = json.loads((Path(__file__).parents[1] / "config" / "xgboost_search.json").read_text())["temporal_folds"]
    validate_temporal_folds(folds)
    frame = feature_frame(list(range(2006, 2020)))
    train, validation = temporal_split(frame, folds[-1])
    assert train["vintage_year"].max() == 2017
    assert validation["vintage_year"].min() == 2018
    assert train["vintage_year"].max() < validation["vintage_year"].min()


def test_preprocessing_is_fit_on_training_categories_and_unknown_safe():
    train = feature_frame([2006, 2007, 2008, 2009], ["R", "B", "R", "B"])
    validation = feature_frame([2012, 2013], ["NEW", "R"])
    preprocessor = build_xgboost_preprocessor().fit(train[list(PD_FEATURE_WHITELIST)])
    encoder = preprocessor.named_transformers_["categorical"]
    channel_index = list(preprocessor.transformers_[1][2]).index("channel")
    assert "NEW" not in encoder.categories_[channel_index]
    transformed = preprocessor.transform(validation[list(PD_FEATURE_WHITELIST)])
    assert transformed.shape[0] == 2


def test_forward_years_rejected_from_tuning_and_calibration():
    frame = feature_frame([2019, 2020])
    with pytest.raises(ValueError):
        assert_development_tuning_frame(frame)
    with pytest.raises(ValueError):
        assert_development_calibration_frame(frame)


def test_hyperparameter_config_validation_and_weight_candidates():
    config = json.loads((Path(__file__).parents[1] / "config" / "xgboost_search.json").read_text())
    validate_search_config(config)
    ratio = 90 / 10
    assert class_weight_value("one", 90, 10) == 1
    assert class_weight_value("sqrt_ratio", 90, 10) == pytest.approx(ratio ** .5)
    assert class_weight_value("quarter_ratio", 90, 10) == pytest.approx(.25 * ratio)
    assert class_weight_value("half_ratio", 90, 10) == pytest.approx(.5 * ratio)
    assert class_weight_value("full_ratio", 90, 10) == pytest.approx(ratio)


def test_final_spec_hash_is_immutable(tmp_path):
    import hashlib
    spec = tmp_path / "spec.json"
    spec.write_text('{"frozen":true}', encoding="utf-8")
    expected = hashlib.sha256(spec.read_bytes()).hexdigest()
    assert_spec_hash(spec, expected)
    spec.write_text('{"frozen":false}', encoding="utf-8")
    with pytest.raises(RuntimeError):
        assert_spec_hash(spec, expected)


def test_forward_scorer_exposes_no_fit_method():
    assert not hasattr(FrozenXGBoostScorer(None, None, None), "fit")
    source = (Path(__file__).parents[1] / "tools" / "run_phase4_forward.py").read_text(encoding="utf-8")
    assert ".fit(" not in source


def test_xgboost_psi_bins_are_development_fixed():
    development = pd.Series([.001, .002, .003, .004, .005, .006])
    forward = pd.Series([.0001, .003, .02])
    spec = numeric_psi_spec(development, max_bins=3)
    edges = list(spec["edges"])
    apply_psi_spec(forward, spec)
    assert spec["edges"] == edges


def test_small_xgboost_prediction_reproducibility():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    params = dict(
        n_estimators=10, max_depth=2, learning_rate=.1, objective="binary:logistic",
        eval_metric="auc", tree_method="hist", random_state=42, n_jobs=1,
    )
    first = XGBClassifier(**params).fit(X, y).predict_proba(X)[:, 1]
    second = XGBClassifier(**params).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(first, second)
