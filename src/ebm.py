"""Contracts and utilities for the Phase 6 glass-box EBM challenger."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier

from .challenger import FORWARD_YEARS, challenger_metrics, validate_temporal_folds
from .targets import FORBIDDEN_PD_FEATURES, assert_development_vintages


RANDOM_STATE = 42
PHASE5_SELECTION_SHA256 = "de350a20589fa5c682037c1ad76b2436043f43f17d4d1b97d75cd97154c43048"
PRIMARY_EBM_FEATURES = (
    "original_interest_rate",
    "credit_score",
    "original_cltv",
    "original_dti",
    "original_ltv",
    "original_loan_term",
)
EXCLUDED_PHASE5_FEATURES = frozenset({
    "original_upb", "property_type", "channel", "loan_purpose", "mi_pct", "occupancy_status",
})
LEGAL_INTERACTION_PAIRS = (
    ("credit_score", "original_interest_rate"),
    ("original_dti", "original_interest_rate"),
    ("original_ltv", "original_interest_rate"),
    ("original_dti", "original_loan_term"),
)
MISSING_POLICY = "native_separate_bin"
ADDITIVITY_TOLERANCE = 1e-10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_phase5_selection(path: Path) -> dict:
    """Verify both the immutable hash and exact ordered six-feature contract."""
    actual_hash = sha256_file(path)
    if actual_hash != PHASE5_SELECTION_SHA256:
        raise RuntimeError(
            f"Phase 5 selection manifest hash mismatch: {actual_hash} != {PHASE5_SELECTION_SHA256}"
        )
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = tuple(manifest.get("selected_original_features", ()))
    if selected != PRIMARY_EBM_FEATURES:
        raise RuntimeError(f"Phase 5 selected feature contract mismatch: {selected}")
    if manifest.get("selected_count") != 6:
        raise RuntimeError("Phase 5 selected feature count must equal six.")
    return deepcopy(manifest)


def assert_primary_ebm_feature_contract(features) -> None:
    proposed = tuple(features)
    forbidden = sorted(set(proposed) & FORBIDDEN_PD_FEATURES)
    excluded = sorted(set(proposed) & EXCLUDED_PHASE5_FEATURES)
    if forbidden or excluded or proposed != PRIMARY_EBM_FEATURES:
        raise ValueError(
            "Primary EBM requires the exact ordered Phase 5 six-feature contract; "
            f"forbidden={forbidden}, excluded={excluded}, received={proposed}"
        )


def assert_development_ebm_frame(frame: pd.DataFrame) -> None:
    assert_development_vintages(frame["vintage_year"])
    eligibility = (
        frame["observation_complete_12m"] if "observation_complete_12m" in frame
        else frame["pd_target_eligible"]
    )
    if not eligibility.fillna(False).all():
        raise ValueError("EBM development frame contains observation-incomplete loans.")
    if frame["default_12m"].isna().any():
        raise ValueError("EBM development frame contains missing 12-month targets.")


def temporal_split(frame: pd.DataFrame, fold: dict):
    assert_development_ebm_frame(frame)
    train = frame[frame["vintage_year"].between(fold["train_start"], fold["train_end"])].copy()
    validation = frame[
        frame["vintage_year"].between(fold["validation_start"], fold["validation_end"])
    ].copy()
    if train.empty or validation.empty:
        raise ValueError("Temporal fold produced an empty EBM train or validation sample.")
    if train["vintage_year"].max() >= validation["vintage_year"].min():
        raise RuntimeError("Future year entered an EBM temporal training fold.")
    return train, validation


def canonical_pair(pair) -> tuple[str, str]:
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError(f"Invalid pairwise interaction: {pair}")
    return tuple(pair)


def validate_interactions(interactions, *, primary: bool = False) -> tuple[tuple[str, str], ...]:
    pairs = tuple(canonical_pair(pair) for pair in interactions)
    if primary and pairs:
        raise ValueError("Primary EBM-M must have zero interactions.")
    if len(pairs) > 2:
        raise ValueError("EBM-I may contain at most two pairwise interactions.")
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate EBM interaction pair.")
    for index, pair in enumerate(pairs):
        if pair not in LEGAL_INTERACTION_PAIRS:
            raise ValueError(f"Interaction is not supported by Phase 5 evidence: {pair}")
        if pair != LEGAL_INTERACTION_PAIRS[index]:
            raise ValueError("EBM interactions must be a Phase 5-ranked prefix.")
    return pairs


def validate_search_config(config: dict) -> None:
    if config.get("random_state") != RANDOM_STATE:
        raise ValueError("Phase 6 random_state must be 42.")
    if tuple(config.get("primary_features", ())) != PRIMARY_EBM_FEATURES:
        raise ValueError("Phase 6 config changed the frozen primary feature contract.")
    if config.get("missing_policy", {}).get("method") != MISSING_POLICY:
        raise ValueError("Phase 6 must use InterpretML native separate missing bins.")
    validate_temporal_folds(config["temporal_folds"])
    common = config["common_parameters"]
    if common.get("interactions") != 0 or common.get("missing") != "separate":
        raise ValueError("Primary EBM-M must have zero interactions and native separate missing bins.")
    ids = [candidate["candidate_id"] for candidate in config["candidates"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("EBM candidate IDs must be non-empty and unique.")
    allowed = {
        "candidate_id", "max_bins", "max_leaves", "learning_rate",
        "min_samples_leaf", "outer_bags", "smoothing_rounds",
    }
    if any(set(candidate) != allowed for candidate in config["candidates"]):
        raise ValueError("Unsupported EBM candidate parameter detected.")
    policy = config["interaction_policy"]
    if policy["maximum_pairs"] != 2 or policy["tested_prefixes"] != [0, 1, 2]:
        raise ValueError("Interaction search must remain limited to ranked prefixes 0, 1, and 2.")
    if tuple(map(tuple, policy["eligible_pairs_in_phase5_rank_order"])) != LEGAL_INTERACTION_PAIRS:
        raise ValueError("Interaction candidates changed from the frozen Phase 5-supported list.")
    validate_interactions(policy["eligible_pairs_in_phase5_rank_order"][:2])


def ebm_parameters(candidate: dict, config: dict, interactions=()) -> dict:
    pairs = validate_interactions(interactions, primary=not interactions)
    common = dict(config["common_parameters"])
    common["interactions"] = [list(pair) for pair in pairs] if pairs else 0
    params = {key: value for key, value in candidate.items() if key != "candidate_id"}
    params.update(common)
    params.update({
        "feature_names": list(PRIMARY_EBM_FEATURES),
        "feature_types": ["continuous"] * len(PRIMARY_EBM_FEATURES),
        "random_state": config["random_state"],
        "n_jobs": config["n_jobs"],
    })
    return params


def build_ebm(candidate: dict, config: dict, interactions=()) -> ExplainableBoostingClassifier:
    return ExplainableBoostingClassifier(**ebm_parameters(candidate, config, interactions))


def native_missing_audit(frame: pd.DataFrame) -> dict:
    assert_primary_ebm_feature_contract(PRIMARY_EBM_FEATURES)
    counts = frame[list(PRIMARY_EBM_FEATURES)].isna().sum().astype(int).to_dict()
    return {
        "policy": MISSING_POLICY,
        "interpret_parameter": "separate",
        "rows_deleted_for_missing": 0,
        "forward_statistics_used": False,
        "missing_counts": counts,
    }


def term_contributions(model: ExplainableBoostingClassifier, frame: pd.DataFrame) -> pd.DataFrame:
    values = np.asarray(model.eval_terms(frame[list(PRIMARY_EBM_FEATURES)]), dtype=float)
    return pd.DataFrame(values, columns=list(model.term_names_), index=frame.index)


def reconstruct_raw_score(model: ExplainableBoostingClassifier, frame: pd.DataFrame):
    contributions = term_contributions(model, frame)
    intercept = float(np.ravel(model.intercept_)[0])
    reconstructed = intercept + contributions.sum(axis=1).to_numpy(float)
    raw_score = np.asarray(model.decision_function(frame[list(PRIMARY_EBM_FEATURES)]), dtype=float)
    error = float(np.max(np.abs(reconstructed - raw_score))) if len(raw_score) else 0.0
    if error > ADDITIVITY_TOLERANCE:
        raise RuntimeError(f"EBM raw-score additivity failed: max_abs_error={error}")
    return intercept, contributions, reconstructed, raw_score, error


def interaction_acceptance(main_summary: dict, variant_summary: dict, policy: dict) -> tuple[bool, dict]:
    evidence = {
        "mean_auc_improvement": float(variant_summary["auc_mean"] - main_summary["auc_mean"]),
        "auc_std_ratio": float(variant_summary["auc_std"] / main_summary["auc_std"])
        if main_summary["auc_std"] > 0 else np.inf,
        "brier_ratio": float(variant_summary["brier_mean"] / main_summary["brier_mean"]),
        "absolute_calibration_intercept_increase": float(
            abs(variant_summary["calibration_intercept_mean"])
            - abs(main_summary["calibration_intercept_mean"])
        ),
    }
    checks = {
        "auc_improvement_pass": evidence["mean_auc_improvement"] >= policy["minimum_mean_auc_improvement"],
        "auc_dispersion_pass": evidence["auc_std_ratio"] <= policy["maximum_auc_std_ratio"],
        "brier_pass": evidence["brier_ratio"] <= policy["maximum_brier_ratio"],
        "calibration_intercept_pass": evidence["absolute_calibration_intercept_increase"]
        <= policy["maximum_absolute_calibration_intercept_increase"],
    }
    evidence.update(checks)
    return all(checks.values()), evidence


def assert_spec_hash(path: Path, expected_hash: str) -> None:
    if sha256_file(path) != expected_hash:
        raise RuntimeError("Frozen EBM specification changed after freeze.")


class FrozenEBMScorer:
    """Prediction-only facade for a frozen EBM; deliberately exposes no fit."""

    def __init__(self, model, calibrator, calibration_method: str):
        self.model = model
        self.calibrator = calibrator
        self.calibration_method = calibration_method

    def score(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        years = set(pd.to_numeric(frame["vintage_year"], errors="coerce").dropna().astype(int))
        if not years or not years.issubset(FORWARD_YEARS):
            raise ValueError(f"EBM forward scorer accepts only 2020-2023; found {sorted(years)}")
        assert_primary_ebm_feature_contract(PRIMARY_EBM_FEATURES)
        raw = self.model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)])[:, 1]
        if self.calibration_method == "isotonic":
            calibrated = self.calibrator.predict(np.asarray(raw))
        else:
            calibrated = self.calibrator.predict(raw)
        return np.asarray(raw), np.asarray(calibrated)


def ebm_metrics(y_true, probabilities) -> dict:
    return challenger_metrics(y_true, probabilities)
