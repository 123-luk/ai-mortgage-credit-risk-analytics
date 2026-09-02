"""Strict Pydantic schemas for grounded risk-explanation inputs and outputs."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


ModelType = Literal["xgboost_shap", "ebm"]
Direction = Literal["risk_increasing", "protective"]
SafeLimitation = Literal[
    "This explanation is associational rather than causal.",
    "This is not a lending decision.",
    "The calibrated probability is reported separately and is not decomposed by the attribution.",
]
SafeRiskSummary = Literal[
    "The supplied fitted-model attribution identifies the listed factors associated with its estimated score."
]
SafeFactorExplanation = Literal[
    "This supplied feature is associated with a higher fitted-model score.",
    "This supplied feature is associated with a lower fitted-model score.",
]
ANONYMOUS_CASE_RE = re.compile(r"^(?:LLM-P\d{3}|Case [A-F]|SYNTHETIC-CONNECTIVITY)$")
LOAN_IDENTIFIER_RE = re.compile(r"^[A-Z]\d{2}Q[1-4]\d{7}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AttributionDriver(StrictModel):
    feature: str = Field(min_length=1, max_length=100)
    feature_value: int | float | str | None
    contribution: float
    rank: int = Field(ge=1)
    direction: Direction

    @field_validator("contribution")
    @classmethod
    def finite_contribution(cls, value: float) -> float:
        if not math.isfinite(value) or value == 0:
            raise ValueError("Formal attribution contribution must be finite and non-zero.")
        return value

    @model_validator(mode="after")
    def direction_matches_sign(self):
        expected = "risk_increasing" if self.contribution > 0 else "protective"
        if self.direction != expected:
            raise ValueError("Formal attribution direction must match contribution sign.")
        return self


class PredictionContext(StrictModel):
    raw_probability: float = Field(ge=0, le=1)
    calibrated_pd: float = Field(ge=0, le=1)
    explanation_target: Literal["raw_xgboost_margin", "raw_ebm_logit"]
    raw_score: float
    intercept: float | None = None

    @field_validator("raw_score", "intercept")
    @classmethod
    def finite_scores(cls, value):
        if value is not None and not math.isfinite(value):
            raise ValueError("Raw score/intercept must be finite.")
        return value


class FormalAttribution(StrictModel):
    source: Literal["tree_shap", "ebm_native_terms"]
    ranked_risk_drivers: list[AttributionDriver]
    ranked_protective_factors: list[AttributionDriver]

    @model_validator(mode="after")
    def ordered_and_directional(self):
        for items, direction in [
            (self.ranked_risk_drivers, "risk_increasing"),
            (self.ranked_protective_factors, "protective"),
        ]:
            if [item.rank for item in items] != list(range(1, len(items) + 1)):
                raise ValueError("Formal attribution ranks must be consecutive and ordered from one.")
            if any(item.direction != direction for item in items):
                raise ValueError("Formal attribution list contains an inconsistent direction.")
            if len({item.feature for item in items}) != len(items):
                raise ValueError("Formal attribution list contains duplicate features.")
        return self


class GroundingLimitations(StrictModel):
    explanation_is_model_based: Literal[True] = True
    not_causal: Literal[True] = True
    not_credit_decision: Literal[True] = True
    calibrated_probability_not_directly_decomposed: Literal[True] = True


class GroundedRiskContext(StrictModel):
    case_id: str
    model_type: ModelType
    model_version: str = Field(min_length=8, max_length=128)
    development_oof_year: int | None = Field(default=None, ge=2012, le=2019)
    prediction: PredictionContext
    formal_attribution: FormalAttribution
    limitations: GroundingLimitations = Field(default_factory=GroundingLimitations)

    @field_validator("case_id")
    @classmethod
    def anonymous_case_only(cls, value: str) -> str:
        if LOAN_IDENTIFIER_RE.match(value) or not ANONYMOUS_CASE_RE.match(value):
            raise ValueError("case_id must be an approved anonymous identifier.")
        return value

    @model_validator(mode="after")
    def model_semantics_match(self):
        expected = {
            "xgboost_shap": ("raw_xgboost_margin", "tree_shap"),
            "ebm": ("raw_ebm_logit", "ebm_native_terms"),
        }[self.model_type]
        actual = (self.prediction.explanation_target, self.formal_attribution.source)
        if actual != expected:
            raise ValueError(f"Attribution semantics do not match model_type: {actual} != {expected}")
        if self.model_type == "xgboost_shap" and self.prediction.intercept is not None:
            raise ValueError("XGBoost context must not relabel a SHAP base value as EBM intercept.")
        if self.model_type == "ebm" and self.prediction.intercept is None:
            raise ValueError("EBM context requires its raw-logit intercept.")
        return self


class NarrativeFactor(StrictModel):
    feature: str = Field(min_length=1, max_length=100)
    rank: int = Field(ge=1)
    direction: Direction
    explanation: SafeFactorExplanation


class GroundedRiskExplanation(StrictModel):
    case_id: str
    model_type: ModelType
    reported_pd: float = Field(ge=0, le=1)
    risk_summary: SafeRiskSummary
    risk_drivers: list[NarrativeFactor]
    protective_factors: list[NarrativeFactor]
    model_limitations: list[SafeLimitation] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def output_lists_are_well_formed(self):
        for items, direction in [
            (self.risk_drivers, "risk_increasing"),
            (self.protective_factors, "protective"),
        ]:
            if [item.rank for item in items] != list(range(1, len(items) + 1)):
                raise ValueError("Narrative ranks must be consecutive and ordered from one.")
            if any(item.direction != direction for item in items):
                raise ValueError("Narrative factor direction conflicts with its collection.")
            expected_explanation = {
                "risk_increasing": "This supplied feature is associated with a higher fitted-model score.",
                "protective": "This supplied feature is associated with a lower fitted-model score.",
            }[direction]
            if any(item.explanation != expected_explanation for item in items):
                raise ValueError("Narrative factor explanation conflicts with its direction.")
        expected_limitations = [
            "This explanation is associational rather than causal.",
            "This is not a lending decision.",
            "The calibrated probability is reported separately and is not decomposed by the attribution.",
        ]
        if self.model_limitations != expected_limitations:
            raise ValueError("Model limitations must use the frozen audit-safe wording and order.")
        if any(re.search(r"[0-9]", value) for value in self.model_limitations):
            raise ValueError("Narrative limitations must not contain numeric claims.")
        return self


def grounded_explanation_json_schema() -> dict[str, Any]:
    return GroundedRiskExplanation.model_json_schema()
