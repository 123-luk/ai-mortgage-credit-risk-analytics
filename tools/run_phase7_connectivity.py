"""One synthetic DeepSeek connectivity call; no project loan context is sent."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_provider import DeepSeekProvider, load_project_env  # noqa: E402
from src.llm_risk_analyst import GroundedRiskAnalyst  # noqa: E402
from src.llm_schema import (  # noqa: E402
    AttributionDriver, FormalAttribution, GroundedRiskContext, GroundingLimitations, PredictionContext,
)
from src.prompts import load_llm_config, load_prompt_bundle  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase7" / "connectivity"
USAGE_PATH = PROJECT_ROOT / "outputs" / "phase7" / "api_usage_summary.csv"
USAGE_FIELDS = [
    "provider", "model", "calls", "successful_calls", "failed_calls", "retry_count",
    "input_tokens", "output_tokens", "cached_tokens",
]


def append_safe_history(record: dict) -> None:
    path = OUT / "synthetic_connectivity_attempts.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    history.append(record)
    path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def update_api_usage(record: dict) -> None:
    rows = []
    if USAGE_PATH.exists():
        with USAGE_PATH.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    target = next((row for row in rows if row["provider"] == "deepseek"), None)
    if target is None:
        target = {field: 0 for field in USAGE_FIELDS}
        target.update({"provider": "deepseek", "model": record["requested_model"]})
        rows.insert(0, target)
    target["model"] = record["requested_model"]
    for field in ["calls", "successful_calls", "failed_calls", "retry_count", "input_tokens", "output_tokens", "cached_tokens"]:
        target[field] = int(target.get(field) or 0)
    target["calls"] += 1
    target["successful_calls"] += int(record["audit_pass"])
    target["failed_calls"] += int(not record["audit_pass"])
    target["retry_count"] += int(record["retry_count"] or 0)
    for field in ["input_tokens", "output_tokens", "cached_tokens"]:
        target[field] += int(record[field] or 0)
    with USAGE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=USAGE_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, 0) for field in USAGE_FIELDS} for row in rows)


def synthetic_context() -> GroundedRiskContext:
    return GroundedRiskContext(
        case_id="SYNTHETIC-CONNECTIVITY", model_type="ebm", model_version="synthetic-v1",
        development_oof_year=None,
        prediction=PredictionContext(
            raw_probability=0.02, calibrated_pd=0.015, explanation_target="raw_ebm_logit",
            raw_score=-3.891820298, intercept=-4.0,
        ),
        formal_attribution=FormalAttribution(
            source="ebm_native_terms",
            ranked_risk_drivers=[AttributionDriver(
                feature="synthetic_feature_a", feature_value=10.0, contribution=0.2,
                rank=1, direction="risk_increasing",
            )],
            ranked_protective_factors=[AttributionDriver(
                feature="synthetic_feature_b", feature_value=20.0, contribution=-0.091820298,
                rank=1, direction="protective",
            )],
        ), limitations=GroundingLimitations(),
    )


def main() -> None:
    config = load_llm_config(PROJECT_ROOT)
    prompts = load_prompt_bundle(PROJECT_ROOT, config)
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise SystemExit("[LOCAL CONFIGURATION REQUIRED] Project .env is unavailable.")
    loaded_names = load_project_env(env_path)
    provider = DeepSeekProvider(config)
    # Connectivity is deliberately a single API attempt. Pilot retries remain
    # governed by the frozen configuration only after this gate succeeds.
    connectivity_config = {**config, "max_retries": 0}
    analyst = GroundedRiskAnalyst(
        provider, connectivity_config, prompts["system"]["content"],
        {"xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"]},
    )
    result = analyst.run(synthetic_context())
    OUT.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "credential_variables_loaded": list(loaded_names), "credential_values_recorded": False,
        "provider": config["provider"], "requested_model": config["model"],
        "returned_model": result.provider_result.returned_model if result.provider_result else None,
        "base_url": config["base_url"], "api_style": config["api_style"],
        "structured_output": config["structured_output"], "reasoning_effort": config["reasoning_effort"],
        "authentication_success": result.provider_result is not None,
        "schema_valid": result.audit.schema_valid if result.audit else False,
        "audit_pass": result.audit.audit_pass if result.audit else False,
        "audit": result.audit.to_dict() if result.audit else None,
        "failure_type": result.failure_type, "retry_count": result.retry_count,
        "input_tokens": result.provider_result.input_tokens if result.provider_result else None,
        "output_tokens": result.provider_result.output_tokens if result.provider_result else None,
        "cached_tokens": result.provider_result.cached_tokens if result.provider_result else None,
        "latency_seconds": result.provider_result.latency_seconds if result.provider_result else None,
        "synthetic_context_only": True, "structured_output_recorded": False,
        "chain_of_thought_requested_or_stored": False,
    }
    (OUT / "synthetic_connectivity.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    append_safe_history(record)
    update_api_usage(record)
    if not result.success:
        raise SystemExit(f"[CONNECTIVITY CHECK FAILED] Synthetic connectivity failed: {result.failure_type}")
    print("SYNTHETIC_CONNECTIVITY_PASS")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
