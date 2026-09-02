"""Grounded structured-generation orchestration and bounded retry policy."""

from __future__ import annotations

from dataclasses import dataclass

from .llm_audit import AuditResult, audit_output
from .llm_provider import (
    LLMProvider, ProviderError, ProviderRateLimit, ProviderResult,
    ProviderServerError, ProviderTimeout,
)
from .llm_schema import GroundedRiskContext, GroundedRiskExplanation, grounded_explanation_json_schema


@dataclass(frozen=True)
class PipelineResult:
    context: GroundedRiskContext
    provider_result: ProviderResult | None
    explanation: GroundedRiskExplanation | None
    audit: AuditResult | None
    retry_count: int
    success: bool
    failure_type: str | None


class GroundedRiskAnalyst:
    def __init__(self, provider: LLMProvider, config: dict, system_prompt: str, model_prompts: dict[str, str]):
        self.provider = provider
        self.max_retries = int(config["max_retries"])
        self.numeric_tolerance = float(config["numeric_tolerance"])
        self.system_prompt = system_prompt
        self.model_prompts = model_prompts

    def run(self, context: GroundedRiskContext) -> PipelineResult:
        prompt = self.system_prompt + "\n\n" + self.model_prompts[context.model_type]
        last_provider_result = None
        for attempt in range(self.max_retries + 1):
            try:
                provider_result = self.provider.generate_structured(
                    prompt, context.model_dump(mode="json"), grounded_explanation_json_schema()
                )
                last_provider_result = provider_result
                if not provider_result.content.strip():
                    raise ProviderServerError("Provider returned empty structured output.")
            except (ProviderTimeout, ProviderRateLimit, ProviderServerError) as exc:
                if attempt < self.max_retries:
                    continue
                return PipelineResult(
                    context, None, None, None, attempt, False, type(exc).__name__
                )
            except ProviderError as exc:
                return PipelineResult(context, None, None, None, attempt, False, type(exc).__name__)
            audit, explanation = audit_output(context, provider_result.content, self.numeric_tolerance)
            if not audit.json_parse_valid and attempt < self.max_retries:
                continue
            return PipelineResult(
                context, provider_result, explanation, audit, attempt,
                bool(audit.audit_pass), None if audit.audit_pass else "AuditFailure",
            )
        return PipelineResult(context, last_provider_result, None, None, self.max_retries, False, "UnknownFailure")
