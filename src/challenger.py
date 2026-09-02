"""Development-only XGBoost challenger contracts, metrics, and freeze guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from .metrics import ks
from .phase3 import calibration_intercept_slope
from .targets import (
    PD_CATEGORICAL_FEATURES,
    PD_FEATURE_WHITELIST,
    PD_NUMERIC_FEATURES,
    assert_development_vintages,
    assert_pd_feature_whitelist,
)


RANDOM_STATE = 42
FORWARD_YEARS = frozenset(range(2020, 2024))


def assert_xgboost_feature_contract(features) -> None:
    """Require exactly the frozen Phase 2 information set, in frozen order."""
    assert_pd_feature_whitelist(features)
    if tuple(features) != tuple(PD_FEATURE_WHITELIST):
        raise ValueError("Primary XGBoost requires the exact ordered Phase 2 12-feature contract.")


def assert_development_tuning_frame(frame: pd.DataFrame) -> None:
    assert_development_vintages(frame["vintage_year"])
    if not frame["pd_target_eligible"].fillna(False).all():
        raise ValueError("XGBoost tuning frame contains target-ineligible loans.")
    if frame["default_12m"].isna().any():
        raise ValueError("XGBoost tuning frame contains missing 12-month targets.")


def assert_development_calibration_frame(frame: pd.DataFrame) -> None:
    years = set(pd.to_numeric(frame["vintage_year"], errors="coerce").dropna().astype(int))
    if not years or any(year < 2006 or year > 2019 for year in years):
        raise ValueError(f"Calibration may use only 2006-2019 development years; found {sorted(years)}")


def build_xgboost_preprocessor(features=PD_FEATURE_WHITELIST) -> ColumnTransformer:
    assert_xgboost_feature_contract(features)
    return ColumnTransformer(
        [
            ("numeric", "passthrough", list(PD_NUMERIC_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                list(PD_CATEGORICAL_FEATURES),
            ),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def validate_temporal_folds(folds) -> None:
    previous_validation_end = None
    for expected, fold in enumerate(folds, start=1):
        if fold["fold"] != expected:
            raise ValueError("Temporal fold numbering must be consecutive.")
        if not (
            2006 <= fold["train_start"] <= fold["train_end"]
            < fold["validation_start"] <= fold["validation_end"] <= 2019
        ):
            raise ValueError(f"Invalid or leaking temporal fold: {fold}")
        if fold["train_start"] != 2006:
            raise ValueError("Temporal CV must use an expanding window beginning in 2006.")
        if previous_validation_end is not None and fold["validation_start"] <= previous_validation_end:
            raise ValueError("Temporal validation windows overlap or move backward.")
        previous_validation_end = fold["validation_end"]


def temporal_split(frame: pd.DataFrame, fold: dict):
    assert_development_tuning_frame(frame)
    train = frame[frame["vintage_year"].between(fold["train_start"], fold["train_end"])].copy()
    validation = frame[frame["vintage_year"].between(fold["validation_start"], fold["validation_end"])].copy()
    if train.empty or validation.empty:
        raise ValueError("Temporal fold produced an empty train or validation sample.")
    if train["vintage_year"].max() >= validation["vintage_year"].min():
        raise RuntimeError("Future year entered temporal training fold.")
    return train, validation


def class_weight_value(strategy: str, negatives: int, positives: int) -> float:
    if positives <= 0 or negatives <= 0:
        raise ValueError("Class weighting requires both classes.")
    ratio = negatives / positives
    values = {
        "one": 1.0,
        "sqrt_ratio": ratio ** 0.5,
        "quarter_ratio": 0.25 * ratio,
        "half_ratio": 0.5 * ratio,
        "full_ratio": ratio,
    }
    if strategy not in values:
        raise ValueError(f"Unknown class-weight strategy: {strategy}")
    return float(values[strategy])


def validate_search_config(config: dict) -> None:
    if config.get("random_state") != RANDOM_STATE:
        raise ValueError("Phase 4 random_state must be 42.")
    if config.get("objective") != "binary:logistic" or config.get("eval_metric") != "auc":
        raise ValueError("Unexpected XGBoost objective/evaluation metric.")
    validate_temporal_folds(config["temporal_folds"])
    ids = [candidate["candidate_id"] for candidate in config["candidates"]]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Candidate IDs must be non-empty and unique.")
    allowed = {
        "candidate_id", "weight_strategy", "max_depth", "min_child_weight",
        "learning_rate", "n_estimators", "subsample", "colsample_bytree",
        "reg_alpha", "reg_lambda",
    }
    for candidate in config["candidates"]:
        if set(candidate) != allowed:
            raise ValueError(f"Invalid candidate schema: {candidate['candidate_id']}")
        class_weight_value(candidate["weight_strategy"], 10, 2)


def challenger_metrics(y_true, probabilities) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    auc = float(roc_auc_score(y, p))
    intercept, slope = calibration_intercept_slope(y, p)
    expected = float(p.sum())
    return {
        "auc": auc,
        "pr_auc": float(average_precision_score(y, p)),
        "baseline_pr_auc": float(y.mean()),
        "ks": float(ks(y, p)),
        "gini": 2 * auc - 1,
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "loan_count": len(y),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
        "mean_predicted_pd": float(p.mean()),
        "expected_defaults": expected,
        "observed_expected_ratio": float(y.sum() / expected) if expected > 0 else np.nan,
    }


class PlattCalibrator:
    """Logistic calibration on the raw probability log-odds."""

    def __init__(self):
        self.model = LogisticRegression(C=np.inf, max_iter=2000, random_state=RANDOM_STATE)

    @staticmethod
    def _x(probabilities):
        p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1 - 1e-8)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, probabilities, y):
        self.model.fit(self._x(probabilities), np.asarray(y, dtype=int))
        return self

    def predict(self, probabilities):
        return self.model.predict_proba(self._x(probabilities))[:, 1]


class IdentityCalibrator:
    def fit(self, probabilities, y):
        return self

    def predict(self, probabilities):
        return np.asarray(probabilities, dtype=float)


class FrozenXGBoostScorer:
    """Transform-and-predict facade; intentionally has no fit method."""

    def __init__(self, preprocessor, model, calibrator):
        self.preprocessor = preprocessor
        self.model = model
        self.calibrator = calibrator

    def score(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        years = set(pd.to_numeric(frame["vintage_year"], errors="coerce").dropna().astype(int))
        if not years or not years.issubset(FORWARD_YEARS):
            raise ValueError(f"Forward scorer accepts only 2020-2023; found {sorted(years)}")
        X = self.preprocessor.transform(frame[list(PD_FEATURE_WHITELIST)])
        raw = self.model.predict_proba(X)[:, 1]
        return raw, self.calibrator.predict(raw)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_spec_hash(path: Path, expected_hash: str) -> None:
    if sha256_file(path) != expected_hash:
        raise RuntimeError("Frozen XGBoost final specification changed after freeze.")
