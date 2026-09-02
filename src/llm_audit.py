"""Deterministic fidelity audits for grounded LLM risk explanations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re

from pydantic import ValidationError

from .llm_schema import GroundedRiskContext, GroundedRiskExplanation


DECISION_LANGUAGE = re.compile(
    r"\b(?:approve|approved|approval|reject|rejected|accept|accepted|decline|declined|lend|lending recommendation|deny|denied)\b",
    re.IGNORECASE,
)
CAUSAL_LANGUAGE = re.compile(
    r"\b(?:caused?|causes|will default|guarantees? default|leads? to default|resulted? in default)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


@dataclass(frozen=True)
class AuditResult:
    json_parse_valid: bool
    schema_valid: bool
    numeric_consistent: bool
    features_grounded: bool
    rank_preserved: bool
    directions_preserved: bool
    case_id_consistent: bool
    model_type_consistent: bool
    unsupported_feature_count: int
    unsupported_numeric_claim_count: int
    decision_language_flag: bool
    causal_language_flag: bool
    audit_pass: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict:
        value = asdict(self)
        value["errors"] = list(self.errors)
        return value


def _narrative_text(payload: dict) -> str:
    values = [str(payload.get("risk_summary", ""))]
    for name in ["risk_drivers", "protective_factors"]:
        values.extend(str(item.get("explanation", "")) for item in payload.get(name, []) if isinstance(item, dict))
    values.extend(str(item) for item in payload.get("model_limitations", []))
    return " ".join(values)


def _factor_tuples(payload: dict, name: str):
    return [
        (item.get("feature"), item.get("rank"), item.get("direction"))
        for item in payload.get(name, []) if isinstance(item, dict)
    ]


def _expected_tuples(context: GroundedRiskContext, name: str):
    items = getattr(context.formal_attribution, name)
    return [(item.feature, item.rank, item.direction) for item in items]


def _unsupported_numeric_claims(context: GroundedRiskContext, text: str, tolerance: float) -> int:
    allowed = [
        context.prediction.raw_probability, context.prediction.calibrated_pd, context.prediction.raw_score,
        *[item.contribution for item in context.formal_attribution.ranked_risk_drivers],
        *[item.contribution for item in context.formal_attribution.ranked_protective_factors],
    ]
    if context.prediction.intercept is not None:
        allowed.append(context.prediction.intercept)
    for item in [
        *context.formal_attribution.ranked_risk_drivers,
        *context.formal_attribution.ranked_protective_factors,
    ]:
        if isinstance(item.feature_value, (int, float)):
            allowed.append(float(item.feature_value))
        allowed.append(float(item.rank))
    count = 0
    for token in NUMBER.findall(text):
        percent = token.endswith("%")
        value = float(token.rstrip("%")) / (100 if percent else 1)
        if not any(math.isclose(value, allowed_value, abs_tol=tolerance, rel_tol=0) for allowed_value in allowed):
            count += 1
    return count


def audit_output(context: GroundedRiskContext, raw_output: str, numeric_tolerance: float) -> tuple[AuditResult, GroundedRiskExplanation | None]:
    errors = []
    try:
        payload = json.loads(raw_output)
        json_valid = isinstance(payload, dict)
        if not json_valid:
            errors.append("JSON root is not an object.")
            payload = {}
    except (json.JSONDecodeError, TypeError):
        payload, json_valid = {}, False
        errors.append("Malformed JSON.")
    explanation = None
    if json_valid:
        try:
            explanation = GroundedRiskExplanation.model_validate(payload)
            schema_valid = True
        except ValidationError:
            schema_valid = False
            errors.append("Output JSON does not satisfy GroundedRiskExplanation.")
    else:
        schema_valid = False
    reported = payload.get("reported_pd")
    numeric = isinstance(reported, (int, float)) and math.isclose(
        float(reported), context.prediction.calibrated_pd, abs_tol=numeric_tolerance, rel_tol=0
    )
    if not numeric:
        errors.append("Reported PD differs from supplied calibrated PD.")
    expected_risk = _expected_tuples(context, "ranked_risk_drivers")
    expected_protective = _expected_tuples(context, "ranked_protective_factors")
    actual_risk = _factor_tuples(payload, "risk_drivers")
    actual_protective = _factor_tuples(payload, "protective_factors")
    allowed_features = {item[0] for item in expected_risk + expected_protective}
    output_features = [item[0] for item in actual_risk + actual_protective]
    unsupported = sum(feature not in allowed_features for feature in output_features)
    grounded = unsupported == 0 and set(output_features) == allowed_features
    rank_preserved = (
        [(x[0], x[1]) for x in actual_risk] == [(x[0], x[1]) for x in expected_risk]
        and [(x[0], x[1]) for x in actual_protective] == [(x[0], x[1]) for x in expected_protective]
    )
    directions = actual_risk == expected_risk and actual_protective == expected_protective
    case_match = payload.get("case_id") == context.case_id
    model_match = payload.get("model_type") == context.model_type
    text = _narrative_text(payload) if json_valid else str(raw_output)
    decision_flag = bool(DECISION_LANGUAGE.search(text))
    causal_flag = bool(CAUSAL_LANGUAGE.search(text))
    unsupported_numeric = _unsupported_numeric_claims(context, text, numeric_tolerance) if json_valid else 0
    checks = [
        json_valid, schema_valid, numeric, grounded, rank_preserved, directions,
        case_match, model_match, unsupported == 0, unsupported_numeric == 0,
        not decision_flag, not causal_flag,
    ]
    return AuditResult(
        json_parse_valid=json_valid, schema_valid=schema_valid, numeric_consistent=numeric,
        features_grounded=grounded, rank_preserved=rank_preserved,
        directions_preserved=directions, case_id_consistent=case_match,
        model_type_consistent=model_match, unsupported_feature_count=unsupported,
        unsupported_numeric_claim_count=unsupported_numeric,
        decision_language_flag=decision_flag, causal_language_flag=causal_flag,
        audit_pass=all(checks), errors=tuple(dict.fromkeys(errors)),
    ), explanation
