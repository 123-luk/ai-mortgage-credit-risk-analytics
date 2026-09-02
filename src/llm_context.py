"""Data-minimizing adapters from frozen formal attribution to LLM context."""

from __future__ import annotations

import json
import re

from .llm_schema import (
    AttributionDriver,
    FormalAttribution,
    GroundedRiskContext,
    GroundingLimitations,
    PredictionContext,
)


FORBIDDEN_KEYS = frozenset({
    "loan_sequence_number", "loan_identifier", "raw_zip", "raw_path", "source_archive",
    "monthly_performance_history", "disposition_history", "recovery_history",
    "api_key", "deepseek_api_key", "credential", "password",
})
LOAN_IDENTIFIER_VALUE = re.compile(r"^[A-Z]\d{2}Q[1-4]\d{7}$")


def _drivers(items, value_key: str, contribution_key: str, direction: str):
    return [
        AttributionDriver(
            feature=item.get("feature", item.get("term")),
            feature_value=item.get(value_key),
            contribution=float(item[contribution_key]),
            rank=rank,
            direction=direction,
        )
        for rank, item in enumerate(items, start=1)
    ]


def xgboost_context(payload: dict, *, case_id: str | None = None) -> GroundedRiskContext:
    return GroundedRiskContext(
        case_id=case_id or payload["case_id"],
        model_type="xgboost_shap",
        model_version=payload["model_version"],
        development_oof_year=payload.get("vintage_year"),
        prediction=PredictionContext(
            raw_probability=payload["raw_model_probability"],
            calibrated_pd=payload["calibrated_pd"],
            explanation_target=payload["explanation_target"],
            raw_score=payload["raw_model_margin"],
            intercept=None,
        ),
        formal_attribution=FormalAttribution(
            source="tree_shap",
            ranked_risk_drivers=_drivers(
                payload["top_risk_drivers"], "value", "shap_value", "risk_increasing"
            ),
            ranked_protective_factors=_drivers(
                payload["protective_factors"], "value", "shap_value", "protective"
            ),
        ),
        limitations=GroundingLimitations(),
    )


def ebm_context(payload: dict, *, case_id: str | None = None) -> GroundedRiskContext:
    feature_values = payload.get("feature_values", {})

    def ebm_drivers(items, direction):
        enriched = [
            {**item, "value": feature_values.get(item.get("term"))}
            for item in items
        ]
        return _drivers(enriched, "value", "contribution", direction)

    return GroundedRiskContext(
        case_id=case_id or payload["case_id"],
        model_type="ebm",
        model_version=payload["model_version"],
        development_oof_year=payload.get("vintage_year"),
        prediction=PredictionContext(
            raw_probability=payload["raw_pd"], calibrated_pd=payload["calibrated_pd"],
            explanation_target=payload["explanation_target"], raw_score=payload["raw_logit"],
            intercept=payload["intercept"],
        ),
        formal_attribution=FormalAttribution(
            source="ebm_native_terms",
            ranked_risk_drivers=ebm_drivers(payload["top_risk_drivers"], "risk_increasing"),
            ranked_protective_factors=ebm_drivers(payload["protective_factors"], "protective"),
        ),
        limitations=GroundingLimitations(),
    )


def _scan_minimized(value, path="context") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden field in minimized LLM context: {path}.{key}")
            _scan_minimized(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _scan_minimized(item, f"{path}[{index}]")
    elif isinstance(value, str):
        if LOAN_IDENTIFIER_VALUE.match(value):
            raise ValueError(f"Freddie Mac Loan Identifier rejected at {path}.")
        if value.lower().endswith(".zip") or "data/processed" in value.lower():
            raise ValueError(f"Raw/processed path-like value rejected at {path}.")


def serialized_context(context: GroundedRiskContext) -> str:
    payload = context.model_dump(mode="json")
    _scan_minimized(payload)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def assert_prompt_refinement_years(years) -> None:
    invalid = sorted({int(year) for year in years if int(year) < 2012 or int(year) > 2019})
    if invalid:
        raise ValueError(f"Prompt refinement accepts only development OOF years 2012-2019: {invalid}")
