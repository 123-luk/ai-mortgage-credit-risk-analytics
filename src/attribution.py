"""Validated structured attribution records for downstream, non-API consumers."""

from __future__ import annotations

from copy import deepcopy
import math


EXPLANATION_TARGET = "raw_xgboost_margin"
EBM_EXPLANATION_TARGET = "raw_ebm_logit"
DRIVER_DIRECTIONS = frozenset({"risk_increasing", "protective"})


def validate_attribution_record(record: dict) -> dict:
    """Validate an XGBoost-SHAP or EBM attribution and return a defensive copy."""
    if record.get("model_type") == "ebm":
        return validate_ebm_attribution_record(record)
    if record.get("model_type", "xgboost_shap") != "xgboost_shap":
        raise ValueError(f"Unsupported attribution model_type: {record.get('model_type')}")
    required = {
        "model_version", "calibrated_pd", "raw_model_probability", "raw_model_margin",
        "risk_grade", "top_risk_drivers", "protective_factors", "explanation_target",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"Attribution record missing fields: {missing}")
    if record["explanation_target"] != EXPLANATION_TARGET:
        raise ValueError("Attributions must be labelled as raw XGBoost margin explanations.")
    for field in ["calibrated_pd", "raw_model_probability"]:
        value = float(record[field])
        if not math.isfinite(value) or value < 0 or value > 1:
            raise ValueError(f"{field} must be a finite probability in [0, 1].")
    if not math.isfinite(float(record["raw_model_margin"])):
        raise ValueError("raw_model_margin must be finite.")
    for collection, expected_direction in [("top_risk_drivers", "risk_increasing"), ("protective_factors", "protective")]:
        if not isinstance(record[collection], list):
            raise ValueError(f"{collection} must be a list.")
        for driver in record[collection]:
            if not {"feature", "value", "shap_value", "direction"}.issubset(driver):
                raise ValueError(f"Invalid driver schema in {collection}.")
            if driver["direction"] not in DRIVER_DIRECTIONS or driver["direction"] != expected_direction:
                raise ValueError(f"Invalid direction in {collection}.")
            shap_value = float(driver["shap_value"])
            if not math.isfinite(shap_value):
                raise ValueError("Driver shap_value must be finite.")
            if expected_direction == "risk_increasing" and shap_value <= 0:
                raise ValueError("Risk-increasing drivers require positive raw-margin SHAP values.")
            if expected_direction == "protective" and shap_value >= 0:
                raise ValueError("Protective factors require negative raw-margin SHAP values.")
    prohibited = {"calibrated_pd_shap_values", "calibrated_pd_contributions"}
    if prohibited & set(record):
        raise ValueError("Calibrated PD must not be labelled as directly decomposed by TreeSHAP.")
    return deepcopy(record)


def _validate_ebm_contribution(item: dict, expected_kind: str) -> None:
    required = {"term", "contribution", "direction"}
    if expected_kind == "feature":
        required.add("value")
    if not required.issubset(item):
        raise ValueError(f"Invalid EBM {expected_kind} contribution schema.")
    value = float(item["contribution"])
    if not math.isfinite(value):
        raise ValueError("EBM contributions must be finite.")
    expected_direction = "risk_increasing" if value > 0 else "protective"
    if value == 0:
        expected_direction = "neutral"
    if item["direction"] != expected_direction:
        raise ValueError("EBM contribution direction does not match its raw-logit sign.")


def validate_ebm_attribution_record(record: dict) -> dict:
    """Validate a local explanation whose additive target is the raw EBM logit."""
    required = {
        "model_type", "model_version", "calibrated_pd", "raw_pd", "raw_logit",
        "intercept", "feature_contributions", "interaction_contributions",
        "top_risk_drivers", "protective_factors", "explanation_target",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"EBM attribution record missing fields: {missing}")
    if record["model_type"] != "ebm" or record["explanation_target"] != EBM_EXPLANATION_TARGET:
        raise ValueError("EBM attributions must be labelled as raw EBM logit explanations.")
    for field in ["calibrated_pd", "raw_pd"]:
        value = float(record[field])
        if not math.isfinite(value) or value < 0 or value > 1:
            raise ValueError(f"{field} must be a finite probability in [0, 1].")
    for field in ["raw_logit", "intercept"]:
        if not math.isfinite(float(record[field])):
            raise ValueError(f"{field} must be finite.")
    for item in record["feature_contributions"]:
        _validate_ebm_contribution(item, "feature")
    for item in record["interaction_contributions"]:
        _validate_ebm_contribution(item, "interaction")
    total = float(record["intercept"]) + sum(
        float(item["contribution"])
        for collection in ["feature_contributions", "interaction_contributions"]
        for item in record[collection]
    )
    if not math.isclose(total, float(record["raw_logit"]), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("EBM intercept and term contributions do not reconstruct raw_logit.")
    prohibited = {"calibrated_pd_contributions", "calibrated_pd_term_contributions"}
    if prohibited & set(record):
        raise ValueError("Calibrated EBM probability must not be labelled as an additive target.")
    return deepcopy(record)
