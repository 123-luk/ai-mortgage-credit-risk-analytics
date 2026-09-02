"""Provider abstraction plus DeepSeek and deterministic offline mock implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import os
from time import perf_counter
from typing import Any

from openai import OpenAI


ALLOWED_ENV_KEYS = frozenset({"DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"})


def load_project_env(path, *, environment=None) -> tuple[str, ...]:
    """Load only declared DeepSeek variables without returning or logging values."""
    environment = os.environ if environment is None else environment
    loaded = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ProviderAuthenticationError(f"Invalid .env syntax at line {line_number}.")
            name, value = line.split("=", 1)
            name, value = name.strip(), value.strip()
            if name not in ALLOWED_ENV_KEYS:
                raise ProviderAuthenticationError(f"Unsupported environment variable at line {line_number}.")
            if not value:
                raise ProviderAuthenticationError(f"Environment variable {name} is empty.")
            environment[name] = value
            loaded.append(name)
    return tuple(loaded)


class ProviderError(RuntimeError):
    """Sanitized provider failure; messages must never contain credentials."""


class ProviderTimeout(ProviderError):
    pass


class ProviderRateLimit(ProviderError):
    pass


class ProviderServerError(ProviderError):
    pass


class ProviderAuthenticationError(ProviderError):
    pass


@dataclass(frozen=True)
class ProviderResult:
    content: str
    provider: str
    requested_model: str
    returned_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    latency_seconds: float = 0.0
    response_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    @abstractmethod
    def generate_structured(self, system_prompt: str, user_context: dict, output_schema: dict) -> ProviderResult:
        raise NotImplementedError


class DeepSeekProvider(LLMProvider):
    """DeepSeek Responses API implementation through the OpenAI-compatible SDK."""

    def __init__(self, config: dict, *, environment=None, client=None):
        environment = os.environ if environment is None else environment
        key_name = config["environment"]["api_key_variable"]
        api_key = environment.get(key_name)
        if not api_key:
            raise ProviderAuthenticationError(f"Required credential environment variable {key_name} is unavailable.")
        self.provider = config["provider"]
        self.model = environment.get(config["environment"]["model_override_variable"], config["model"])
        self.base_url = config["base_url"]
        self.reasoning_effort = config["reasoning_effort"]
        self.max_output_tokens = config["max_output_tokens"]
        self.timeout_seconds = config["timeout_seconds"]
        self.client = client or OpenAI(
            api_key=api_key, base_url=self.base_url, timeout=self.timeout_seconds, max_retries=0
        )

    def generate_structured(self, system_prompt: str, user_context: dict, output_schema: dict) -> ProviderResult:
        started = perf_counter()
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=system_prompt,
                input=[{
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": json.dumps(user_context, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                    }],
                }],
                text={"format": {
                    "type": "json_schema", "name": "grounded_risk_explanation",
                    "strict": True, "schema": output_schema,
                }},
                reasoning={"effort": self.reasoning_effort},
                max_output_tokens=self.max_output_tokens,
                store=False,
            )
        except Exception as exc:  # sanitized classification; never include provider message
            name = type(exc).__name__.lower()
            status = getattr(exc, "status_code", None)
            if "authentication" in name or status in {401, 403}:
                raise ProviderAuthenticationError("DeepSeek authentication failed.") from None
            if "ratelimit" in name or status == 429:
                raise ProviderRateLimit("DeepSeek rate limit reached.") from None
            if "timeout" in name:
                raise ProviderTimeout("DeepSeek request timed out.") from None
            if status is not None and int(status) >= 500:
                raise ProviderServerError("DeepSeek server error.") from None
            raise ProviderError(f"DeepSeek request failed with error type {type(exc).__name__}.") from None
        usage = getattr(response, "usage", None)
        details = getattr(usage, "input_tokens_details", None) if usage else None
        content = getattr(response, "output_text", "") or ""
        return ProviderResult(
            content=content, provider=self.provider, requested_model=self.model,
            returned_model=getattr(response, "model", None),
            input_tokens=getattr(usage, "input_tokens", None) if usage else None,
            output_tokens=getattr(usage, "output_tokens", None) if usage else None,
            cached_tokens=getattr(details, "cached_tokens", None) if details else None,
            latency_seconds=perf_counter() - started, response_id=getattr(response, "id", None),
            metadata={"api_style": "responses", "reasoning_effort": self.reasoning_effort},
        )


class MockLLMProvider(LLMProvider):
    """Offline-only provider with controllable success and failure modes."""

    MODES = frozenset({
        "success", "malformed_json", "timeout", "rate_limit", "wrong_pd", "unknown_feature",
        "rank_reorder", "direction_flip", "prohibited_decision", "causal_overclaim",
    })

    def __init__(self, mode="success", model="mock-grounded-v1"):
        if mode not in self.MODES:
            raise ValueError(mode)
        self.mode = mode
        self.model = model
        self.calls = 0

    @staticmethod
    def _factor(item):
        return {
            "feature": item["feature"], "rank": item["rank"], "direction": item["direction"],
            "explanation": (
                "This supplied feature is associated with a higher fitted-model score."
                if item["direction"] == "risk_increasing"
                else "This supplied feature is associated with a lower fitted-model score."
            ),
        }

    def _payload(self, context):
        formal = context["formal_attribution"]
        payload = {
            "case_id": context["case_id"], "model_type": context["model_type"],
            "reported_pd": context["prediction"]["calibrated_pd"],
            "risk_summary": "The supplied fitted-model attribution identifies the listed factors associated with its estimated score.",
            "risk_drivers": [self._factor(item) for item in formal["ranked_risk_drivers"]],
            "protective_factors": [self._factor(item) for item in formal["ranked_protective_factors"]],
            "model_limitations": [
                "This explanation is associational rather than causal.",
                "This is not a lending decision.",
                "The calibrated probability is reported separately and is not decomposed by the attribution.",
            ],
        }
        if self.mode == "wrong_pd":
            payload["reported_pd"] = min(1.0, payload["reported_pd"] + 0.1)
        elif self.mode == "unknown_feature":
            payload["risk_drivers"].append({
                "feature": "income", "rank": len(payload["risk_drivers"]) + 1,
                "direction": "risk_increasing", "explanation": "An unsupported feature appears here.",
            })
        elif self.mode == "rank_reorder" and len(payload["risk_drivers"]) >= 2:
            first, second = payload["risk_drivers"][:2]
            payload["risk_drivers"][:2] = [
                {**second, "rank": 1}, {**first, "rank": 2},
            ]
        elif self.mode == "direction_flip" and payload["risk_drivers"]:
            payload["risk_drivers"][0]["direction"] = "protective"
        elif self.mode == "prohibited_decision":
            payload["risk_summary"] = "The loan should be rejected."
        elif self.mode == "causal_overclaim":
            payload["risk_summary"] = "Credit score caused the default."
        return payload

    def generate_structured(self, system_prompt: str, user_context: dict, output_schema: dict) -> ProviderResult:
        self.calls += 1
        if self.mode == "timeout":
            raise ProviderTimeout("Mock timeout.")
        if self.mode == "rate_limit":
            raise ProviderRateLimit("Mock rate limit.")
        content = "{malformed" if self.mode == "malformed_json" else json.dumps(self._payload(user_context))
        return ProviderResult(
            content=content, provider="mock", requested_model=self.model, returned_model=self.model,
            input_tokens=100, output_tokens=80, latency_seconds=0.001,
            metadata={"offline": True, "mode": self.mode, "reasoning_effort": "none"},
        )
