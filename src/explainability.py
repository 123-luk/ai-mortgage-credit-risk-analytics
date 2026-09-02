"""SHAP contracts for the frozen Phase 4 XGBoost challenger.

The module keeps feature selection development-only and treats TreeSHAP values as
attributions of the raw XGBoost margin, never the downstream calibrated PD.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .challenger import sha256_file
from .targets import PD_CATEGORICAL_FEATURES, PD_FEATURE_WHITELIST, PD_NUMERIC_FEATURES


EXPLANATION_TARGET = "raw_xgboost_margin"
DEVELOPMENT_YEARS = frozenset(range(2006, 2020))
FORWARD_YEARS = frozenset(range(2020, 2024))
ADDITIVITY_TOLERANCE = 1e-4


def verify_source_artifacts(project_root: Path, freeze: dict, phase4_commit: str, shap_version: str) -> dict:
    """Recompute every frozen source hash and return a trackable integrity record."""
    root = Path(project_root)
    expected = {"final_model_spec": freeze["final_model_spec_sha256"]}
    actual = {
        "final_model_spec": sha256_file(root / freeze["final_model_spec"]),
    }
    for name, metadata in freeze["artifacts"].items():
        expected[name] = metadata["sha256"]
        actual[name] = sha256_file(root / metadata["path"])
    mismatches = {name: {"expected": expected[name], "actual": value} for name, value in actual.items() if value != expected[name]}
    if mismatches:
        raise RuntimeError(f"Frozen Phase 4 source artifact hash mismatch: {mismatches}")
    return {
        "integrity_version": "phase5_source_model_integrity_v1",
        "phase4_commit": phase4_commit,
        "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "shap_version": shap_version,
        "explanation_target": EXPLANATION_TARGET,
        "verified": True,
        "hashes": {
            "model": actual["xgboost_model"],
            "preprocessor": actual["preprocessor"],
            "calibrator": actual["calibrator"],
            "final_spec": actual["final_model_spec"],
        },
    }


def transformed_feature_mapping(preprocessor) -> pd.DataFrame:
    """Map every fitted ColumnTransformer output to exactly one frozen source feature."""
    names = list(preprocessor.get_feature_names_out())
    rows = []
    for position, transformed in enumerate(names):
        if transformed.startswith("numeric__"):
            original = transformed.removeprefix("numeric__")
            kind = "numeric"
        elif transformed.startswith("categorical__"):
            token = transformed.removeprefix("categorical__")
            matches = [feature for feature in PD_CATEGORICAL_FEATURES if token == feature or token.startswith(feature + "_")]
            if len(matches) != 1:
                raise ValueError(f"Categorical transformed column has ambiguous mapping: {transformed} -> {matches}")
            original = matches[0]
            kind = "categorical_one_hot"
        else:
            raise ValueError(f"Unknown transformed-column prefix: {transformed}")
        if original not in PD_FEATURE_WHITELIST:
            raise ValueError(f"Transformed column is outside frozen feature contract: {transformed}")
        if kind == "numeric" and original not in PD_NUMERIC_FEATURES:
            raise ValueError(f"Numeric transformed column mapped to a non-numeric feature: {transformed}")
        rows.append({
            "transformed_position": position,
            "transformed_feature": transformed,
            "original_feature": original,
            "mapping_type": kind,
        })
    mapping = pd.DataFrame(rows)
    validate_feature_mapping(mapping, len(names))
    return mapping


def validate_feature_mapping(mapping: pd.DataFrame, transformed_count: int | None = None) -> None:
    required = {"transformed_position", "transformed_feature", "original_feature"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Feature mapping missing columns: {sorted(required - set(mapping.columns))}")
    if mapping.empty or mapping["transformed_feature"].isna().any() or mapping["original_feature"].isna().any():
        raise ValueError("Feature mapping contains an unmapped transformed column.")
    if mapping["transformed_feature"].duplicated().any() or mapping["transformed_position"].duplicated().any():
        raise ValueError("A transformed column is mapped more than once.")
    if transformed_count is not None and len(mapping) != transformed_count:
        raise ValueError("Feature mapping does not cover every transformed column.")
    if set(mapping["original_feature"]) != set(PD_FEATURE_WHITELIST):
        missing = sorted(set(PD_FEATURE_WHITELIST) - set(mapping["original_feature"]))
        extra = sorted(set(mapping["original_feature"]) - set(PD_FEATURE_WHITELIST))
        raise ValueError(f"Original-feature mapping contract mismatch; missing={missing}, extra={extra}")


def grouped_local_shap(values, mapping: pd.DataFrame, features: Iterable[str] = PD_FEATURE_WHITELIST) -> np.ndarray:
    """Sum dummy-column SHAP values to source-feature local attributions."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(mapping):
        raise ValueError("SHAP matrix width does not match transformed feature mapping.")
    grouped = np.zeros((array.shape[0], len(tuple(features))), dtype=float)
    for target, feature in enumerate(features):
        positions = mapping.loc[mapping["original_feature"].eq(feature), "transformed_position"].to_numpy(int)
        grouped[:, target] = array[:, positions].sum(axis=1)
    return grouped


def grouped_global_importance(values, mapping: pd.DataFrame) -> pd.DataFrame:
    """Aggregate global importance as sum(mean(abs(dummy SHAP))) per source feature."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(mapping):
        raise ValueError("SHAP matrix width does not match transformed feature mapping.")
    transformed = mapping.copy()
    transformed["mean_abs_shap"] = np.mean(np.abs(array), axis=0)
    transformed["mean_signed_shap"] = np.mean(array, axis=0)
    grouped = transformed.groupby("original_feature", sort=False).agg(
        mean_abs_shap=("mean_abs_shap", "sum"),
        mean_signed_shap=("mean_signed_shap", "sum"),
    ).reindex(PD_FEATURE_WHITELIST).reset_index()
    local = grouped_local_shap(array, mapping)
    grouped["median_abs_shap"] = np.median(np.abs(local), axis=0)
    return grouped


def assert_tree_shap_additivity(base_values, shap_values, raw_margins, tolerance: float = ADDITIVITY_TOLERANCE) -> float:
    values = np.asarray(shap_values, dtype=float)
    margins = np.asarray(raw_margins, dtype=float).reshape(-1)
    base = np.asarray(base_values, dtype=float)
    if base.ndim == 0:
        reconstructed = float(base) + values.sum(axis=1)
    else:
        reconstructed = base.reshape(-1) + values.sum(axis=1)
    if reconstructed.shape != margins.shape:
        raise ValueError("Additivity arrays have incompatible shapes.")
    error = float(np.max(np.abs(reconstructed - margins))) if len(margins) else 0.0
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(f"TreeSHAP additivity failed: max_abs_error={error}, tolerance={tolerance}")
    return error


def assert_development_only_years(years) -> list[int]:
    observed = sorted(set(pd.to_numeric(pd.Series(years), errors="coerce").dropna().astype(int)))
    if not observed or not set(observed).issubset(DEVELOPMENT_YEARS):
        raise ValueError(f"SHAP feature selection accepts only 2006-2019 development data; found {observed}")
    return observed


def select_original_features(
    importance: pd.DataFrame,
    years,
    threshold: float = 0.90,
    minimum: int = 5,
    maximum: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply the frozen deterministic development-only cumulative-importance rule."""
    assert_development_only_years(years)
    if not (0 < threshold <= 1) or minimum < 1 or maximum < minimum:
        raise ValueError("Invalid SHAP selection rule parameters.")
    required = {"original_feature", "mean_abs_shap"}
    if not required.issubset(importance.columns):
        raise ValueError("Importance table lacks original_feature/mean_abs_shap.")
    ranked = importance.copy()
    if set(ranked["original_feature"]) != set(PD_FEATURE_WHITELIST) or len(ranked) != len(PD_FEATURE_WHITELIST):
        raise ValueError("Selection requires exactly the frozen 12 original features.")
    ranked = ranked.sort_values(["mean_abs_shap", "original_feature"], ascending=[False, True]).reset_index(drop=True)
    total = float(ranked["mean_abs_shap"].sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Selection requires positive finite total SHAP importance.")
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["share_of_total"] = ranked["mean_abs_shap"] / total
    ranked["cumulative_share"] = ranked["share_of_total"].cumsum()
    threshold_k = int(np.searchsorted(ranked["cumulative_share"].to_numpy(), threshold, side="left") + 1)
    selected_k = max(minimum, min(maximum, threshold_k))
    ranked["selected"] = ranked["rank"].le(selected_k)
    return ranked, ranked.loc[ranked["selected"], "original_feature"].tolist()


def write_frozen_selection(path: Path, payload: dict) -> str:
    """Create a selection manifest once; subsequent calls cannot alter its content."""
    destination = Path(path)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if destination.exists():
        existing = destination.read_text(encoding="utf-8")
        if existing != serialized:
            raise RuntimeError("Frozen SHAP feature selection manifest cannot be modified.")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(serialized, encoding="utf-8")
    return sha256_file(destination)


def require_frozen_selection_for_forward(path: Path, years) -> str:
    observed = sorted(set(pd.to_numeric(pd.Series(years), errors="coerce").dropna().astype(int)))
    if not observed or not set(observed).issubset(FORWARD_YEARS):
        raise ValueError(f"Forward SHAP accepts only 2020-2023; found {observed}")
    selection = Path(path)
    if not selection.exists():
        raise RuntimeError("Forward SHAP is prohibited until shap_feature_selection.json is frozen.")
    return sha256_file(selection)


def selection_freeze_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
