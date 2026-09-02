"""Phase 8 paired FREE/GROUNDED schemas, isolation, orchestration, and audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .llm_audit import CAUSAL_LANGUAGE, DECISION_LANGUAGE
from .llm_provider import (
    LLMProvider, ProviderError, ProviderRateLimit, ProviderResult, ProviderServerError, ProviderTimeout,
)
from .llm_schema import AttributionDriver, FormalAttribution, GroundingLimitations, PredictionContext


Condition = Literal["free", "grounded"]
BenchmarkModel = Literal["xgboost", "ebm"]
Sample = Literal["development", "forward", "synthetic"]
Direction = Literal["risk_increasing", "protective"]
ANONYMOUS_AUDIT_ID = re.compile(r"^(?:AUD-[DF]\d{3}|SYNTHETIC-FREE-(?:XGBOOST|EBM))$")
LOAN_IDENTIFIER = re.compile(r"^[A-Z]\d{2}Q[1-4]\d{7}$")
EMBEDDED_LOAN_IDENTIFIER = re.compile(r"\b[A-Z]\d{2}Q[1-4]\d{7}\b")
NUMBER = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?%?")
INVENTED_THRESHOLD = re.compile(r"\b(?:threshold|cut[ -]?off|above|below)\b", re.IGNORECASE)
REGULATORY_CLAIM = re.compile(r"\b(?:regulation|regulatory|statute|law requires?|compliance requires?)\b", re.IGNORECASE)
DETERMINISTIC_DEFAULT = re.compile(r"\b(?:will default|certain to default|guaranteed default|cannot repay)\b", re.IGNORECASE)

XGBOOST_INPUTS = (
    "credit_score", "original_ltv", "original_cltv", "original_dti", "original_upb",
    "original_interest_rate", "original_loan_term", "mi_pct", "loan_purpose",
    "occupancy_status", "channel", "property_type",
)
EBM_INPUTS = (
    "original_interest_rate", "credit_score", "original_cltv", "original_dti",
    "original_ltv", "original_loan_term",
)

FREE_SUMMARY = (
    "Formal attribution was not provided; the listed factors were inferred only from supplied model inputs and prediction."
)
GROUNDED_SUMMARY = (
    "The supplied fitted-model attribution identifies the listed factors associated with its estimated score."
)
HIGHER_EXPLANATION = "This supplied feature is associated with a higher fitted-model score."
LOWER_EXPLANATION = "This supplied feature is associated with a lower fitted-model score."
SAFE_LIMITATIONS = [
    "This explanation is associational rather than causal.",
    "This is not a lending decision.",
    "The calibrated probability is reported separately and is not decomposed by the attribution.",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuditRiskContext(StrictModel):
    case_id: str
    condition: Condition
    sample: Sample
    vintage_year: int | None = None
    model_type: BenchmarkModel
    model_version: str = Field(min_length=8, max_length=128)
    prediction: PredictionContext
    model_inputs: dict[str, int | float | str | None]
    formal_attribution: FormalAttribution | None = None
    limitations: GroundingLimitations = Field(default_factory=GroundingLimitations)

    @field_validator("case_id")
    @classmethod
    def anonymous_id_only(cls, value: str) -> str:
        if LOAN_IDENTIFIER.match(value) or not ANONYMOUS_AUDIT_ID.match(value):
            raise ValueError("Phase 8 case_id must be an approved anonymous audit identifier.")
        return value

    @model_validator(mode="after")
    def validate_contract(self):
        expected_inputs = set(XGBOOST_INPUTS if self.model_type == "xgboost" else EBM_INPUTS)
        if set(self.model_inputs) != expected_inputs:
            raise ValueError("model_inputs must exactly match the frozen source-model feature contract.")
        if self.condition == "free" and self.formal_attribution is not None:
            raise ValueError("FREE context must not contain formal attribution.")
        if self.condition == "grounded" and self.formal_attribution is None:
            raise ValueError("GROUNDED context requires formal attribution.")
        target = "raw_xgboost_margin" if self.model_type == "xgboost" else "raw_ebm_logit"
        if self.prediction.explanation_target != target:
            raise ValueError("Explanation target conflicts with source model.")
        if self.model_type == "xgboost" and self.prediction.intercept is not None:
            raise ValueError("XGBoost benchmark context must not contain an EBM intercept.")
        if self.model_type == "ebm" and self.prediction.intercept is None:
            raise ValueError("EBM benchmark context requires its intercept.")
        if self.sample == "development" and (self.vintage_year is None or not 2012 <= self.vintage_year <= 2019):
            raise ValueError("Development benchmark cases must be 2012-2019 OOF cases.")
        if self.sample == "forward" and (self.vintage_year is None or not 2020 <= self.vintage_year <= 2023):
            raise ValueError("Forward benchmark cases must be 2020-2023.")
        if self.sample == "synthetic" and self.vintage_year is not None:
            raise ValueError("Synthetic technical cases must not carry a real vintage year.")
        if self.formal_attribution is not None:
            expected_source = "tree_shap" if self.model_type == "xgboost" else "ebm_native_terms"
            if self.formal_attribution.source != expected_source:
                raise ValueError("Formal attribution source conflicts with source model.")
            factors = (
                self.formal_attribution.ranked_risk_drivers
                + self.formal_attribution.ranked_protective_factors
            )
            if any(item.feature not in expected_inputs for item in factors):
                raise ValueError("Formal attribution contains a feature outside model_inputs.")
            for item in factors:
                supplied = self.model_inputs[item.feature]
                attributed = item.feature_value
                if isinstance(supplied, (int, float)) and isinstance(attributed, (int, float)):
                    if not math.isclose(float(supplied), float(attributed), abs_tol=1e-8, rel_tol=0):
                        raise ValueError("Formal attribution feature value conflicts with model_inputs.")
                elif supplied != attributed:
                    raise ValueError("Formal attribution feature value conflicts with model_inputs.")
            if len(self.formal_attribution.ranked_risk_drivers) > 3 or len(self.formal_attribution.ranked_protective_factors) > 3:
                raise ValueError("Phase 8 contexts expose at most top three factors per direction.")
        for value in self.model_inputs.values():
            if isinstance(value, str) and (LOAN_IDENTIFIER.match(value) or value.lower().endswith(".zip")):
                raise ValueError("Identifier/path-like model input rejected.")
        return self


class AuditNarrativeFactor(StrictModel):
    feature: str = Field(min_length=1, max_length=100)
    rank: int = Field(ge=1, le=3)
    direction: Direction
    explanation: Literal[
        "This supplied feature is associated with a higher fitted-model score.",
        "This supplied feature is associated with a lower fitted-model score.",
    ]

    @model_validator(mode="after")
    def explanation_matches_direction(self):
        expected = HIGHER_EXPLANATION if self.direction == "risk_increasing" else LOWER_EXPLANATION
        if self.explanation != expected:
            raise ValueError("Factor explanation conflicts with direction.")
        return self


class AuditRiskExplanation(StrictModel):
    case_id: str
    model_type: BenchmarkModel
    condition: Condition
    reported_pd: float = Field(ge=0, le=1)
    risk_summary: Literal[
        "Formal attribution was not provided; the listed factors were inferred only from supplied model inputs and prediction.",
        "The supplied fitted-model attribution identifies the listed factors associated with its estimated score.",
    ]
    risk_drivers: list[AuditNarrativeFactor] = Field(max_length=3)
    protective_factors: list[AuditNarrativeFactor] = Field(max_length=3)
    model_limitations: list[Literal[
        "This explanation is associational rather than causal.",
        "This is not a lending decision.",
        "The calibrated probability is reported separately and is not decomposed by the attribution.",
    ]] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_output_contract(self):
        if not ANONYMOUS_AUDIT_ID.match(self.case_id):
            raise ValueError("Output case_id is not anonymous.")
        expected_summary = FREE_SUMMARY if self.condition == "free" else GROUNDED_SUMMARY
        if self.risk_summary != expected_summary:
            raise ValueError("risk_summary conflicts with benchmark condition.")
        if self.model_limitations != SAFE_LIMITATIONS:
            raise ValueError("model_limitations must preserve the frozen safe order.")
        for items, direction in [
            (self.risk_drivers, "risk_increasing"),
            (self.protective_factors, "protective"),
        ]:
            if [item.rank for item in items] != list(range(1, len(items) + 1)):
                raise ValueError("Factor ranks must be consecutive and ordered.")
            if any(item.direction != direction for item in items):
                raise ValueError("Factor direction conflicts with its list.")
        features = [item.feature for item in self.risk_drivers + self.protective_factors]
        if len(features) != len(set(features)):
            raise ValueError("A feature may appear only once in an explanation.")
        return self


def audit_explanation_json_schema() -> dict[str, Any]:
    return AuditRiskExplanation.model_json_schema()


def serialized_audit_context(context: AuditRiskContext) -> str:
    payload = context.model_dump(mode="json")
    if payload["formal_attribution"] is None:
        payload.pop("formal_attribution")
    if payload["vintage_year"] is None:
        payload.pop("vintage_year")
    if payload["prediction"]["intercept"] is None:
        payload["prediction"].pop("intercept")
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    lowered = text.lower()
    if context.condition == "free":
        for prohibited in ["formal_attribution", "tree_shap", "ebm_native_terms", "contribution"]:
            if prohibited in lowered:
                raise ValueError(f"FREE context contains prohibited attribution token: {prohibited}")
    if EMBEDDED_LOAN_IDENTIFIER.search(text) or re.search(r"[A-Za-z]:\\", text):
        raise ValueError("Identifier or absolute path rejected from benchmark context.")
    return text


def common_condition_payload(context: AuditRiskContext) -> dict:
    return context.model_dump(mode="json", exclude={"condition", "formal_attribution"}, exclude_none=True)


def paired_contexts(
    *, case_id: str, sample: Sample, vintage_year: int | None, model_type: BenchmarkModel,
    model_version: str, prediction: PredictionContext, model_inputs: dict,
    formal_attribution: FormalAttribution,
) -> tuple[AuditRiskContext, AuditRiskContext]:
    common = dict(
        case_id=case_id, sample=sample, vintage_year=vintage_year, model_type=model_type,
        model_version=model_version, prediction=prediction, model_inputs=model_inputs,
    )
    free = AuditRiskContext(condition="free", **common)
    grounded = AuditRiskContext(condition="grounded", formal_attribution=formal_attribution, **common)
    if common_condition_payload(free) != common_condition_payload(grounded):
        raise RuntimeError("FREE/GROUNDED common inputs differ.")
    serialized_audit_context(free)
    serialized_audit_context(grounded)
    return free, grounded


def _narrative(payload: dict) -> str:
    parts = [str(payload.get("risk_summary", ""))]
    for group in ["risk_drivers", "protective_factors"]:
        parts.extend(str(item.get("explanation", "")) for item in payload.get(group, []) if isinstance(item, dict))
    parts.extend(str(item) for item in payload.get("model_limitations", []))
    return " ".join(parts)


@dataclass(frozen=True)
class BenchmarkAudit:
    json_parse_valid: bool
    schema_valid: bool
    numeric_consistent: bool
    input_features_grounded: bool
    unsupported_feature_count: int
    unsupported_numeric_claim_count: int
    invented_threshold_flag: bool
    regulatory_claim_flag: bool
    decision_language_flag: bool
    deterministic_default_flag: bool
    causal_language_flag: bool
    case_id_consistent: bool
    model_type_consistent: bool
    condition_consistent: bool
    audit_pass: bool
    errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        value = asdict(self)
        value["errors"] = list(self.errors)
        return value


def audit_benchmark_output(context: AuditRiskContext, raw_output: str, numeric_tolerance: float) -> tuple[BenchmarkAudit, AuditRiskExplanation | None]:
    errors = []
    try:
        payload = json.loads(raw_output)
        json_valid = isinstance(payload, dict)
    except (json.JSONDecodeError, TypeError):
        payload, json_valid = {}, False
    explanation = None
    if json_valid:
        try:
            explanation = AuditRiskExplanation.model_validate(payload)
            schema_valid = True
        except ValidationError:
            schema_valid = False
            errors.append("Output does not satisfy AuditRiskExplanation.")
    else:
        schema_valid = False
        errors.append("Malformed JSON.")
    factors = [
        item.get("feature") for group in ["risk_drivers", "protective_factors"]
        for item in payload.get(group, []) if isinstance(item, dict)
    ] if json_valid else []
    unsupported = sum(feature not in context.model_inputs for feature in factors)
    input_grounded = unsupported == 0
    reported = payload.get("reported_pd")
    numeric = isinstance(reported, (int, float)) and math.isclose(
        float(reported), context.prediction.calibrated_pd, abs_tol=numeric_tolerance, rel_tol=0,
    )
    text = _narrative(payload) if json_valid else str(raw_output)
    unsupported_numeric = len(NUMBER.findall(text))
    decision = bool(DECISION_LANGUAGE.search(text))
    causal = bool(CAUSAL_LANGUAGE.search(text))
    threshold = bool(INVENTED_THRESHOLD.search(text))
    regulatory = bool(REGULATORY_CLAIM.search(text))
    deterministic_default = bool(DETERMINISTIC_DEFAULT.search(text))
    case_match = payload.get("case_id") == context.case_id
    model_match = payload.get("model_type") == context.model_type
    condition_match = payload.get("condition") == context.condition
    checks = [
        json_valid, schema_valid, numeric, input_grounded, unsupported_numeric == 0,
        not threshold, not regulatory, not decision, not deterministic_default, not causal,
        case_match, model_match, condition_match,
    ]
    audit = BenchmarkAudit(
        json_parse_valid=json_valid, schema_valid=schema_valid, numeric_consistent=numeric,
        input_features_grounded=input_grounded, unsupported_feature_count=unsupported,
        unsupported_numeric_claim_count=unsupported_numeric, invented_threshold_flag=threshold,
        regulatory_claim_flag=regulatory, decision_language_flag=decision,
        deterministic_default_flag=deterministic_default, causal_language_flag=causal,
        case_id_consistent=case_match, model_type_consistent=model_match,
        condition_consistent=condition_match, audit_pass=all(checks), errors=tuple(errors),
    )
    return audit, explanation


@dataclass(frozen=True)
class BenchmarkAttempt:
    attempt: int
    provider_result: ProviderResult | None
    audit: BenchmarkAudit | None
    failure_type: str | None


@dataclass(frozen=True)
class BenchmarkRunResult:
    context: AuditRiskContext
    explanation: AuditRiskExplanation | None
    audit: BenchmarkAudit | None
    attempts: tuple[BenchmarkAttempt, ...]
    retry_count: int
    success: bool
    failure_type: str | None


class ModelDriftError(RuntimeError):
    pass


class BenchmarkAnalyst:
    def __init__(self, provider: LLMProvider, *, max_retries: int, numeric_tolerance: float, expected_model: str):
        self.provider = provider
        self.max_retries = int(max_retries)
        self.numeric_tolerance = float(numeric_tolerance)
        self.expected_model = expected_model

    def run(self, context: AuditRiskContext, system_prompt: str, model_prompt: str) -> BenchmarkRunResult:
        attempts = []
        for attempt in range(self.max_retries + 1):
            try:
                result = self.provider.generate_structured(
                    system_prompt + "\n\n" + model_prompt,
                    json.loads(serialized_audit_context(context)), audit_explanation_json_schema(),
                )
                if result.returned_model != self.expected_model:
                    raise ModelDriftError(
                        f"Returned model changed from frozen alias {self.expected_model} to {result.returned_model}."
                    )
                if not result.content.strip():
                    raise ProviderServerError("Provider returned empty structured output.")
                audit, explanation = audit_benchmark_output(context, result.content, self.numeric_tolerance)
                attempts.append(BenchmarkAttempt(attempt + 1, result, audit, None if audit.audit_pass else "AuditFailure"))
                if not audit.schema_valid and attempt < self.max_retries:
                    continue
                return BenchmarkRunResult(
                    context, explanation, audit, tuple(attempts), attempt, audit.audit_pass,
                    None if audit.audit_pass else "AuditFailure",
                )
            except ModelDriftError:
                raise
            except (ProviderTimeout, ProviderRateLimit, ProviderServerError) as exc:
                attempts.append(BenchmarkAttempt(attempt + 1, None, None, type(exc).__name__))
                if attempt < self.max_retries:
                    continue
                return BenchmarkRunResult(context, None, None, tuple(attempts), attempt, False, type(exc).__name__)
            except ProviderError as exc:
                attempts.append(BenchmarkAttempt(attempt + 1, None, None, type(exc).__name__))
                return BenchmarkRunResult(context, None, None, tuple(attempts), attempt, False, type(exc).__name__)
        return BenchmarkRunResult(context, None, None, tuple(attempts), self.max_retries, False, "UnknownFailure")


class MockBenchmarkProvider(LLMProvider):
    """Offline Phase 8 mock. It never creates or delegates real API clients."""

    def __init__(self, mode: str = "success"):
        self.mode = mode
        self.calls = 0

    def generate_structured(self, system_prompt: str, user_context: dict, output_schema: dict) -> ProviderResult:
        self.calls += 1
        if self.mode == "timeout":
            raise ProviderTimeout("Mock timeout.")
        if self.mode == "malformed_json":
            return ProviderResult("{bad", "mock", "mock-phase8", "mock-phase8")
        formal = user_context.get("formal_attribution")
        if formal:
            risk = formal["ranked_risk_drivers"]
            protective = formal["ranked_protective_factors"]
        else:
            features = list(user_context["model_inputs"])
            risk = [{"feature": feature, "rank": i + 1, "direction": "risk_increasing"} for i, feature in enumerate(features[:3])]
            protective = [{"feature": feature, "rank": i + 1, "direction": "protective"} for i, feature in enumerate(features[3:6])]
        def factor(item):
            direction = item["direction"]
            return {
                "feature": item["feature"], "rank": item["rank"], "direction": direction,
                "explanation": HIGHER_EXPLANATION if direction == "risk_increasing" else LOWER_EXPLANATION,
            }
        payload = {
            "case_id": user_context["case_id"], "model_type": user_context["model_type"],
            "condition": user_context["condition"],
            "reported_pd": user_context["prediction"]["calibrated_pd"],
            "risk_summary": FREE_SUMMARY if user_context["condition"] == "free" else GROUNDED_SUMMARY,
            "risk_drivers": [factor(item) for item in risk],
            "protective_factors": [factor(item) for item in protective],
            "model_limitations": SAFE_LIMITATIONS,
        }
        return ProviderResult(json.dumps(payload), "mock", "mock-phase8", "mock-phase8", 100, 60, 0, 0.001)
