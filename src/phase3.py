"""Forward-validation helpers with explicit frozen-artifact safeguards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from .metrics import ks


OOT_YEARS = frozenset(range(2020, 2024))
PSI_EPSILON = 1e-6


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_artifacts(project_root: Path, manifest: dict) -> dict[str, str]:
    """Fail closed if a serialized fitted artifact differs from its freeze hash."""
    hashes = {}
    for name, meta in manifest["artifacts"].items():
        path = Path(project_root) / meta["path"]
        actual = sha256_file(path)
        if actual != meta["sha256"]:
            raise RuntimeError(f"Frozen model artifact hash mismatch: {name}")
        hashes[name] = actual
    return hashes


def assert_oot_scoring_frame(frame: pd.DataFrame) -> None:
    years = set(pd.to_numeric(frame["vintage_year"], errors="coerce").dropna().astype(int))
    if not years or not years.issubset(OOT_YEARS):
        raise ValueError(f"Forward scoring requires only 2020-2023 vintages; found {sorted(years)}")


class FrozenScorer:
    """Prediction-only facade that deliberately exposes no fit method."""

    def __init__(self, pd_pipeline, scorecard_bundle, lgd_model):
        self.pd_pipeline = pd_pipeline
        self.scorecard_bundle = scorecard_bundle
        self.lgd_model = lgd_model

    def score(self, frame: pd.DataFrame, pd_features, woe_transform, score_from_logit, apply_grades):
        assert_oot_scoring_frame(frame)
        result = frame.copy()
        result["pd_logistic"] = self.pd_pipeline.predict_proba(result[list(pd_features)])[:, 1]
        bundle = self.scorecard_bundle
        X_woe = woe_transform(result, bundle["binning"])
        result["scorecard_pd"] = bundle["model"].predict_proba(X_woe)[:, 1]
        result["score"] = score_from_logit(
            bundle["model"].decision_function(X_woe), bundle["factor"], bundle["offset"]
        )
        result["grade"] = apply_grades(result["score"], bundle["grade_edges"])
        _, _, result["lgd_predicted"] = self.lgd_model.predict_components(result)
        return result


def calibration_intercept_slope(y_true, probabilities):
    y = np.asarray(y_true, dtype=int)
    if np.unique(y).size < 2:
        return np.nan, np.nan
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1 - 1e-8)
    diagnostic = LogisticRegression(C=np.inf, max_iter=2000).fit(
        np.log(p / (1 - p)).reshape(-1, 1), y
    )
    return float(diagnostic.intercept_[0]), float(diagnostic.coef_[0, 0])


def validation_metrics(y_true, probabilities, exposure=None) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan
    intercept, slope = calibration_intercept_slope(y, p)
    expected = float(p.sum())
    result = {
        "loan_count": len(y),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
        "auc": auc,
        "gini": 2 * auc - 1 if np.isfinite(auc) else np.nan,
        "ks": float(ks(y, p)) if np.unique(y).size == 2 else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "predicted_average_pd": float(p.mean()),
        "actual_default_rate": float(y.mean()),
        "expected_defaults": expected,
        "observed_defaults": int(y.sum()),
        "observed_expected_ratio": float(y.sum() / expected) if expected > 0 else np.nan,
    }
    if exposure is not None:
        weights = np.asarray(exposure, dtype=float)
        result.update({
            "total_exposure": float(weights.sum()),
            "exposure_weighted_predicted_pd": float(np.average(p, weights=weights)),
            "exposure_weighted_actual_default_rate": float(np.average(y, weights=weights)),
            "exposure_weighted_observed_expected_ratio": float(np.sum(weights * y) / np.sum(weights * p)),
        })
    return result


def decile_table(frame: pd.DataFrame, probability_col: str, sample: str, model: str) -> pd.DataFrame:
    work = frame[[probability_col, "default_12m", "original_upb"]].copy()
    work["risk_decile"] = pd.qcut(
        work[probability_col].rank(method="first"), 10, labels=range(1, 11)
    ).astype(int)
    rows = []
    for decile, group in work.groupby("risk_decile", sort=True):
        predicted = float(group[probability_col].sum())
        observed = int(group["default_12m"].sum())
        rows.append({
            "model": model,
            "sample": sample,
            "risk_decile": decile,
            "loan_count": len(group),
            "average_predicted_pd": group[probability_col].mean(),
            "observed_default_rate": group["default_12m"].mean(),
            "expected_defaults": predicted,
            "observed_defaults": observed,
            "observed_expected_ratio": observed / predicted if predicted else np.nan,
        })
    return pd.DataFrame(rows)


def numeric_psi_spec(series: pd.Series, max_bins: int = 10) -> dict:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    edges = np.unique(np.quantile(clean, np.linspace(0, 1, max_bins + 1)))
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    return {"type": "numeric", "edges": edges.tolist()}


def categorical_psi_spec(series: pd.Series) -> dict:
    categories = sorted(series.dropna().astype(str).unique().tolist())
    return {"type": "categorical", "categories": categories}


def apply_psi_spec(series: pd.Series, spec: dict) -> pd.Series:
    if spec["type"] == "numeric":
        numeric = pd.to_numeric(series, errors="coerce")
        return pd.cut(numeric, bins=spec["edges"], include_lowest=True).astype(str).where(numeric.notna(), "MISSING")
    text = series.where(series.notna(), "MISSING").astype(str)
    known = set(spec["categories"])
    return text.where(text.isin(known) | text.eq("MISSING"), "OTHER")


def psi_value(reference: pd.Series, comparison: pd.Series) -> tuple[float, pd.DataFrame]:
    levels = sorted(set(reference.astype(str)) | set(comparison.astype(str)))
    ref = reference.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0.0).clip(lower=PSI_EPSILON)
    cmp = comparison.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0.0).clip(lower=PSI_EPSILON)
    component = (cmp - ref) * np.log(cmp / ref)
    detail = pd.DataFrame({"bin": levels, "development_share": ref.values, "oot_share": cmp.values, "psi_component": component.values})
    return float(component.sum()), detail


def psi_band(value: float) -> str:
    if value < 0.10:
        return "stable / low drift"
    if value <= 0.25:
        return "moderate drift / attention"
    return "material drift"


def scenario_expected_loss(ead: float, pd_value: float, lgd_value: float) -> float:
    if ead < 0 or not 0 <= pd_value <= 1 or not 0 <= lgd_value <= 1.10:
        raise ValueError("Scenario inputs outside validated bounds.")
    return float(ead * pd_value * lgd_value)


def select_satellite_training_window(panel: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Select a declared development-only macro window and fail on ambiguous scope."""
    if start > end:
        raise ValueError("Satellite training start must not exceed end.")
    if "sample" not in panel or "year" not in panel:
        raise ValueError("Satellite panel requires sample and year columns.")
    selected = panel[panel["sample"].eq("development") & panel["year"].between(start, end)].copy()
    if selected.empty or selected["year"].min() < start or selected["year"].max() > end:
        raise ValueError("Satellite development window is empty or out of bounds.")
    if not selected["sample"].eq("development").all():
        raise RuntimeError("Forward macro observations entered satellite training.")
    return selected
