"""Local-only adapters around the frozen Phase 4 and Phase 6 scorers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import streamlit as st

from .config import PROJECT_ROOT
from .targets import PD_FEATURE_WHITELIST

if TYPE_CHECKING:
    from xgboost import XGBClassifier
    from .challenger import FrozenXGBoostScorer
    from .ebm import FrozenEBMScorer


LIVE_UNAVAILABLE_MESSAGE = (
    "Live model artifacts are not available in this environment. "
    "The public demo remains fully available."
)


@dataclass(frozen=True)
class LiveArtifactStatus:
    available: bool
    missing: tuple[str, ...]
    hash_mismatches: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def live_artifact_status(project_root: Path = PROJECT_ROOT) -> LiveArtifactStatus:
    root = Path(project_root)
    phase4 = root / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
    phase6 = root / "outputs" / "phase6" / "ebm_freeze_manifest.json"
    selection = root / "outputs" / "phase5" / "shap_feature_selection.json"
    fixed = [
        phase4, root / "outputs" / "phase4" / "final_model_spec.json",
        selection, phase6, root / "outputs" / "phase6" / "final_ebm_spec.json",
    ]
    missing = [str(path.relative_to(root)) for path in fixed if not path.is_file()]
    mismatches: list[str] = []
    if missing:
        return LiveArtifactStatus(False, tuple(missing), ())

    try:
        xgb_manifest = json.loads(phase4.read_text(encoding="utf-8"))
        ebm_manifest = json.loads(phase6.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError):
        return LiveArtifactStatus(False, (), (
            str(phase4.relative_to(root)), str(phase6.relative_to(root)),
        ))
    entries = list(xgb_manifest["artifacts"].values()) + [ebm_manifest["artifact"]]
    for entry in entries:
        path = root / entry["path"]
        if not path.is_file():
            missing.append(entry["path"])
        elif _sha256(path) != entry["sha256"]:
            mismatches.append(entry["path"])
    for manifest, spec_key, hash_key in [
        (xgb_manifest, "final_model_spec", "final_model_spec_sha256"),
        (ebm_manifest, "final_model_spec", "final_model_spec_sha256"),
    ]:
        path = root / manifest[spec_key]
        if path.is_file() and _sha256(path) != manifest[hash_key]:
            mismatches.append(manifest[spec_key])
    if _sha256(selection) != ebm_manifest.get("phase5_selection_sha256"):
        mismatches.append(str(selection.relative_to(root)))
    return LiveArtifactStatus(not (missing or mismatches), tuple(missing), tuple(mismatches))


@dataclass(frozen=True)
class FrozenDashboardModels:
    xgb_scorer: FrozenXGBoostScorer
    xgb_model: XGBClassifier
    mapping: pd.DataFrame
    ebm_scorer: FrozenEBMScorer
    ebm_model: object


@st.cache_resource(show_spinner=False)
def load_frozen_dashboard_models(project_root_text: str = str(PROJECT_ROOT)) -> FrozenDashboardModels:
    root = Path(project_root_text)
    status = live_artifact_status(root)
    if not status.available:
        raise FileNotFoundError(LIVE_UNAVAILABLE_MESSAGE)
    import joblib
    from xgboost import XGBClassifier
    from .challenger import FrozenXGBoostScorer
    from .ebm import FrozenEBMScorer
    from .explainability import transformed_feature_mapping

    artifacts = root / "data" / "processed" / "model_artifacts"
    preprocessor = joblib.load(artifacts / "xgboost_preprocessor.joblib")
    calibration_bundle = joblib.load(artifacts / "xgboost_calibrator.joblib")
    model = XGBClassifier()
    model.load_model(artifacts / "xgboost_pd.json")
    xgb_scorer = FrozenXGBoostScorer(preprocessor, model, calibration_bundle["calibrator"])
    ebm_bundle = joblib.load(artifacts / "ebm_pd.joblib")
    ebm_scorer = FrozenEBMScorer(
        ebm_bundle["model"], ebm_bundle["calibrator"], ebm_bundle["calibration_method"]
    )
    return FrozenDashboardModels(
        xgb_scorer=xgb_scorer, xgb_model=model,
        mapping=transformed_feature_mapping(preprocessor),
        ebm_scorer=ebm_scorer, ebm_model=ebm_bundle["model"],
    )


def validate_live_inputs(values: dict, ranges: dict) -> tuple[pd.DataFrame, tuple[str, ...]]:
    missing = set(PD_FEATURE_WHITELIST) - set(values)
    if missing:
        raise ValueError(f"Missing live analyzer features: {sorted(missing)}")
    warnings: list[str] = []
    row: dict[str, object] = {}
    for feature, spec in ranges["numeric"].items():
        value = float(values[feature])
        row[feature] = value
        if value < float(spec["min"]) or value > float(spec["max"]):
            warnings.append(
                "Value is outside the development-data reference range. "
                f"{feature}={value:g} is outside the observed development range "
                f"[{spec['min']:g}, {spec['max']:g}]."
            )
    for feature, spec in ranges["categorical"].items():
        value = str(values[feature])
        row[feature] = value
        if value not in spec["allowed_values"]:
            warnings.append(f"{feature}={value!r} was not observed in development data.")
    return pd.DataFrame([row], columns=list(PD_FEATURE_WHITELIST)), tuple(warnings)


def _ranked(items: list[dict]) -> tuple[list[dict], list[dict]]:
    risk = sorted((item for item in items if item["contribution"] > 0), key=lambda x: -x["contribution"])
    protective = sorted((item for item in items if item["contribution"] < 0), key=lambda x: x["contribution"])
    return risk[:5], protective[:5]


def score_live_case(frame: pd.DataFrame, models: FrozenDashboardModels) -> dict:
    """Score one input through the frozen formal models; never fit or recalibrate."""
    if len(frame) != 1:
        raise ValueError("Live analyzer accepts exactly one input row.")
    from xgboost import DMatrix
    from .ebm import PRIMARY_EBM_FEATURES, reconstruct_raw_score
    from .explainability import assert_tree_shap_additivity, grouped_local_shap

    scoring_frame = frame.copy()
    # The frozen facades require an allowed forward-scoring year for their guard;
    # vintage is not a model input and is not presented as an observed outcome.
    scoring_frame["vintage_year"] = 2023
    xgb_raw, xgb_calibrated = models.xgb_scorer.score(scoring_frame)
    transformed = models.xgb_scorer.preprocessor.transform(frame[list(PD_FEATURE_WHITELIST)])
    import shap  # Heavy import is local-mode only.

    explainer = shap.TreeExplainer(
        models.xgb_model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    shap_values = np.asarray(explainer.shap_values(transformed, check_additivity=True), dtype=float)
    grouped = grouped_local_shap(shap_values, models.mapping)[0]
    margin = float(models.xgb_model.get_booster().predict(DMatrix(transformed), output_margin=True)[0])
    shap_additivity_error = assert_tree_shap_additivity(
        explainer.expected_value, shap_values, np.asarray([margin])
    )
    xgb_items = [
        {
            "feature": feature,
            "value": None if pd.isna(frame.iloc[0][feature]) else frame.iloc[0][feature],
            "contribution": float(value),
        }
        for feature, value in zip(PD_FEATURE_WHITELIST, grouped)
    ]
    xgb_risk, xgb_protective = _ranked(xgb_items)

    ebm_frame = frame[list(PRIMARY_EBM_FEATURES)]
    ebm_scoring_frame = ebm_frame.copy()
    ebm_scoring_frame["vintage_year"] = 2023
    ebm_raw, ebm_calibrated = models.ebm_scorer.score(ebm_scoring_frame)
    intercept, term_frame, reconstructed, raw_score, additivity_error = reconstruct_raw_score(
        models.ebm_model, ebm_frame
    )
    ebm_items = [
        {
            "feature": feature, "value": frame.iloc[0][feature],
            "contribution": float(term_frame.iloc[0][feature]),
        }
        for feature in PRIMARY_EBM_FEATURES
    ]
    ebm_risk, ebm_protective = _ranked(ebm_items)
    return {
        "xgboost": {
            "raw_probability": float(xgb_raw[0]), "calibrated_pd": float(xgb_calibrated[0]),
            "raw_score": margin, "risk_drivers": xgb_risk,
            "protective_factors": xgb_protective,
            "additivity_error": float(shap_additivity_error),
        },
        "ebm": {
            "raw_probability": float(ebm_raw[0]), "calibrated_pd": float(ebm_calibrated[0]),
            "raw_score": float(raw_score[0]), "intercept": float(intercept),
            "risk_drivers": ebm_risk, "protective_factors": ebm_protective,
            "reconstructed_raw_score": float(reconstructed[0]),
            "additivity_error": float(additivity_error),
        },
    }
