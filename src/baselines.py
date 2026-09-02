"""Leakage-safe traditional PD and LGD baseline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .metrics import ks
from .targets import (
    PD_CATEGORICAL_FEATURES,
    PD_FEATURE_WHITELIST,
    PD_NUMERIC_FEATURES,
    assert_development_vintages,
    assert_pd_feature_whitelist,
)


RANDOM_STATE = 42


def development_split(frame, target="default_12m", test_size=0.30):
    """Create the reproducible internal split after enforcing vintage isolation."""
    assert_development_vintages(frame["vintage_year"])
    eligible = frame[frame["pd_target_eligible"] & frame[target].notna()].copy()
    train, test = train_test_split(
        eligible, test_size=test_size, stratify=eligible[target].astype(int),
        random_state=RANDOM_STATE,
    )
    return train, test


def build_pd_pipeline(features=PD_FEATURE_WHITELIST):
    assert_pd_feature_whitelist(features)
    numeric = [feature for feature in features if feature in PD_NUMERIC_FEATURES]
    categorical = [feature for feature in features if feature in PD_CATEGORICAL_FEATURES]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", preprocessing),
        ("logit", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def calibration_intercept_slope(y_true, probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1 - 1e-8)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    calibration = LogisticRegression(C=np.inf, max_iter=2000).fit(
        logit, np.asarray(y_true, dtype=int)
    )
    return float(calibration.intercept_[0]), float(calibration.coef_[0, 0])


def binary_metrics(y_true, probabilities):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    auc = float(roc_auc_score(y, p))
    intercept, slope = calibration_intercept_slope(y, p)
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": float(ks(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "n": len(y),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
    }


def fit_grade_edges(training_scores, n_grades=8):
    quantiles = np.linspace(0, 1, n_grades + 1)
    edges = np.unique(np.quantile(np.asarray(training_scores), quantiles))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def apply_grade_edges(scores, edges):
    count = len(edges) - 1
    labels = list("ABCDEFGHIJ")[:count][::-1]
    return pd.cut(scores, bins=edges, labels=labels, include_lowest=True).astype(
        pd.CategoricalDtype(sorted(labels), ordered=True)
    )


class TwoStageLGDBaseline:
    """P(raw LGD > 0) times conditional model LGD severity."""

    features = ("original_ltv", "credit_score", "original_upb", "vintage_year")

    def __init__(self):
        numeric = list(self.features)
        preprocessor = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        self.stage1 = Pipeline([
            ("preprocess", preprocessor),
            ("logit", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ])
        self.stage2 = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("linear", LinearRegression()),
        ])

    def fit(self, frame):
        X = frame[list(self.features)]
        positive = frame["raw_lgd"].gt(0).astype(int)
        if positive.nunique() != 2:
            raise ValueError("LGD Stage 1 requires both positive- and non-positive-loss loans.")
        self.stage1.fit(X, positive)
        self.stage2.fit(X.loc[positive.astype(bool)], frame.loc[positive.astype(bool), "model_lgd"])
        return self

    def predict_components(self, frame):
        X = frame[list(self.features)]
        p_loss = self.stage1.predict_proba(X)[:, 1]
        severity = np.clip(self.stage2.predict(X), 0.0, 1.10)
        return p_loss, severity, np.clip(p_loss * severity, 0.0, 1.10)

    def evaluate(self, frame):
        positive = frame["raw_lgd"].gt(0).astype(int)
        p_loss, severity, combined = self.predict_components(frame)
        positive_mask = positive.astype(bool).values
        actual_model_lgd = frame["model_lgd"].to_numpy(dtype=float)
        stage2_actual = actual_model_lgd[positive_mask]
        stage2_pred = severity[positive_mask]
        return {
            "stage1_n": len(frame),
            "stage1_positive_rate": float(positive.mean()),
            "stage1_auc": float(roc_auc_score(positive, p_loss)),
            "stage1_brier": float(brier_score_loss(positive, p_loss)),
            "stage2_n": int(positive.sum()),
            "stage2_mae": float(mean_absolute_error(stage2_actual, stage2_pred)),
            "stage2_rmse": float(mean_squared_error(stage2_actual, stage2_pred) ** 0.5),
            "stage2_r2": float(r2_score(stage2_actual, stage2_pred)),
            "combined_mae": float(mean_absolute_error(actual_model_lgd, combined)),
            "combined_rmse": float(mean_squared_error(actual_model_lgd, combined) ** 0.5),
            "combined_r2": float(r2_score(actual_model_lgd, combined)),
        }
