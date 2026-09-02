"""Prepare and, when authorized, generate frozen Case A-F DeepSeek reports."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_context import ebm_context, serialized_context, xgboost_context  # noqa: E402
from src.llm_provider import DeepSeekProvider, load_project_env  # noqa: E402
from src.llm_risk_analyst import GroundedRiskAnalyst  # noqa: E402
from src.llm_schema import GroundedRiskContext  # noqa: E402
from src.prompts import load_llm_config, load_prompt_bundle  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase7"
CASE_OUT = OUT / "cases"
CONTEXT_OUT = CASE_OUT / "contexts"
USAGE_PATH = OUT / "api_usage_summary.csv"
USAGE_FIELDS = [
    "provider", "model", "calls", "successful_calls", "failed_calls", "retry_count",
    "input_tokens", "output_tokens", "cached_tokens",
]


def load_freeze(config: dict, prompts: dict) -> dict:
    freeze = json.loads((OUT / "llm_freeze_manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "prompt_manifest.json").read_text(encoding="utf-8"))
    checks = [
        freeze["freeze_gate_passed"],
        freeze["provider"] == config["provider"],
        freeze["requested_model"] == config["model"],
        freeze["system_prompt"]["sha256"] == prompts["system"]["sha256"],
        freeze["xgboost_prompt"]["sha256"] == prompts["xgboost_shap"]["sha256"],
        freeze["ebm_prompt"]["sha256"] == prompts["ebm"]["sha256"],
        freeze["output_schema_sha256"] == manifest["output_schema"]["sha256"],
        freeze["config_sha256"] == manifest["config_sha256"],
    ]
    if not all(checks):
        raise SystemExit("Frozen LLM contract does not match the active configuration.")
    return freeze


def build_contexts() -> list[GroundedRiskContext]:
    CONTEXT_OUT.mkdir(parents=True, exist_ok=True)
    contexts = []
    for letter in "abcdef":
        xgb_payload = json.loads(
            (PROJECT_ROOT / "outputs" / "phase5" / "local" / f"case_{letter}.json").read_text(encoding="utf-8")
        )
        ebm_payload = json.loads(
            (PROJECT_ROOT / "outputs" / "phase6" / "explainability" / "local" / f"case_{letter}.json").read_text(encoding="utf-8")
        )
        contexts.extend([xgboost_context(xgb_payload), ebm_context(ebm_payload)])
    contexts = sorted(contexts, key=lambda item: (item.model_type != "xgboost_shap", item.case_id))
    for context in contexts:
        path = CONTEXT_OUT / f"{context.case_id.lower().replace(' ', '_')}_{context.model_type}.json"
        path.write_text(serialized_context(context) + "\n", encoding="utf-8")
    return contexts


def write_comparison(contexts: list[GroundedRiskContext]) -> None:
    by_case = {(item.case_id, item.model_type): item for item in contexts}
    rows = []
    for case_id in [f"Case {letter}" for letter in "ABCDEF"]:
        xgb = by_case[(case_id, "xgboost_shap")]
        ebm = by_case[(case_id, "ebm")]
        xgb_top = [item.feature for item in xgb.formal_attribution.ranked_risk_drivers[:3]]
        ebm_top = [item.feature for item in ebm.formal_attribution.ranked_risk_drivers[:3]]
        overlap = sorted(set(xgb_top) & set(ebm_top))
        xgb_direction = {
            item.feature: item.direction for item in
            xgb.formal_attribution.ranked_risk_drivers + xgb.formal_attribution.ranked_protective_factors
        }
        ebm_direction = {
            item.feature: item.direction for item in
            ebm.formal_attribution.ranked_risk_drivers + ebm.formal_attribution.ranked_protective_factors
        }
        compared = sorted(set(xgb_direction) & set(ebm_direction))
        agreed = [feature for feature in compared if xgb_direction[feature] == ebm_direction[feature]]
        rows.append({
            "case_id": case_id,
            "xgboost_top_3": " | ".join(xgb_top), "ebm_top_3": " | ".join(ebm_top),
            "top_3_overlap": " | ".join(overlap), "top_3_overlap_count": len(overlap),
            "top_3_jaccard": len(overlap) / len(set(xgb_top) | set(ebm_top)) if xgb_top or ebm_top else 1.0,
            "direction_features_compared": len(compared), "direction_agreement_count": len(agreed),
            "direction_agreement_rate": len(agreed) / len(compared) if compared else None,
        })
    pd.DataFrame(rows).to_csv(CASE_OUT / "model_explanation_comparison.csv", index=False)


def update_api_usage(row: dict) -> None:
    with USAGE_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    target = next(item for item in rows if item["provider"] == "deepseek")
    for field in ["calls", "successful_calls", "failed_calls", "retry_count", "input_tokens", "output_tokens", "cached_tokens"]:
        target[field] = int(target.get(field) or 0)
    attempts = int(row["retry_count"] or 0) + 1
    passed = int(bool(row["audit_pass"]))
    target["calls"] += attempts
    target["successful_calls"] += passed
    target["failed_calls"] += attempts - passed
    target["retry_count"] += int(row["retry_count"] or 0)
    for field in ["input_tokens", "output_tokens", "cached_tokens"]:
        target[field] += int(row[field] or 0)
    with USAGE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=USAGE_FIELDS)
        writer.writeheader()
        writer.writerows({field: item.get(field, 0) for field in USAGE_FIELDS} for item in rows)


def markdown_report(context: GroundedRiskContext, explanation) -> str:
    lines = [
        f"# {context.case_id} — {context.model_type}", "",
        f"- Case ID: `{context.case_id}`", f"- Model: `{context.model_type}`",
        f"- Calibrated PD: `{explanation.reported_pd:.12g}`",
        f"- Explanation target: `{context.prediction.explanation_target}`", "",
        "## Risk Summary", "", explanation.risk_summary, "", "## Top Risk Drivers", "",
        "| Rank | Feature | Direction | Explanation |", "| ---: | --- | --- | --- |",
    ]
    lines.extend(
        f"| {item.rank} | `{item.feature}` | `{item.direction}` | {item.explanation} |"
        for item in explanation.risk_drivers
    )
    lines.extend(["", "## Protective Factors", "", "| Rank | Feature | Direction | Explanation |", "| ---: | --- | --- | --- |"])
    lines.extend(
        f"| {item.rank} | `{item.feature}` | `{item.direction}` | {item.explanation} |"
        for item in explanation.protective_factors
    )
    lines.extend(["", "## Model Limitations", ""])
    lines.extend(f"- {item}" for item in explanation.model_limitations)
    return "\n".join(lines) + "\n"


def run_live(contexts: list[GroundedRiskContext], config: dict, prompts: dict, freeze: dict) -> None:
    load_project_env(PROJECT_ROOT / ".env")
    analyst = GroundedRiskAnalyst(
        DeepSeekProvider(config), config, prompts["system"]["content"],
        {"xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"]},
    )
    audit_path = CASE_OUT / "canonical_live_audits.csv"
    rows = []
    for index, context in enumerate(contexts, start=1):
        stem = f"{context.case_id.lower().replace(' ', '_')}_{context.model_type}"
        json_path = CASE_OUT / f"{stem}.json"
        if json_path.exists():
            existing = json.loads(json_path.read_text(encoding="utf-8"))
            row = existing["run_metadata"]
            if row.get("freeze_timestamp_utc") != freeze["freeze_timestamp_utc"]:
                raise SystemExit(f"Existing canonical output has a stale freeze: {json_path.name}")
            rows.append(row)
            pd.DataFrame(rows).to_csv(audit_path, index=False)
            print(f"CANONICAL_RESUME_SKIP {index}/12 {context.case_id} {context.model_type}", flush=True)
            continue
        result = analyst.run(context)
        provider_result = result.provider_result
        row = {
            "case_id": context.case_id, "model_type": context.model_type,
            "provider": config["provider"], "requested_model": config["model"],
            "returned_model": provider_result.returned_model if provider_result else None,
            "freeze_timestamp_utc": freeze["freeze_timestamp_utc"],
            "system_prompt_version": prompts["system"]["version"],
            "system_prompt_hash": prompts["system"]["sha256"],
            "model_prompt_version": prompts[context.model_type]["version"],
            "model_prompt_hash": prompts[context.model_type]["sha256"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "input_tokens": provider_result.input_tokens if provider_result else None,
            "output_tokens": provider_result.output_tokens if provider_result else None,
            "cached_tokens": provider_result.cached_tokens if provider_result else None,
            "latency_seconds": provider_result.latency_seconds if provider_result else None,
            "retry_count": result.retry_count, "failure_type": result.failure_type,
            **(result.audit.to_dict() if result.audit else {"audit_pass": False}),
        }
        json_path.write_text(json.dumps({
            "run_metadata": row, "context": context.model_dump(mode="json"),
            "structured_output": result.explanation.model_dump(mode="json") if result.explanation else None,
            "audit": result.audit.to_dict() if result.audit else None,
        }, indent=2) + "\n", encoding="utf-8")
        if result.explanation:
            (CASE_OUT / f"{stem}.md").write_text(markdown_report(context, result.explanation), encoding="utf-8")
        rows.append(row)
        pd.DataFrame(rows).to_csv(audit_path, index=False)
        update_api_usage(row)
        print(f"CANONICAL_PROGRESS {index}/12 {context.case_id} {context.model_type} audit_pass={row['audit_pass']} retries={row['retry_count']}", flush=True)
    table = pd.DataFrame(rows)
    print(table.groupby("model_type")["audit_pass"].agg(["count", "sum", "mean"]).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    CASE_OUT.mkdir(parents=True, exist_ok=True)
    config = load_llm_config(PROJECT_ROOT)
    prompts = load_prompt_bundle(PROJECT_ROOT, config)
    freeze = load_freeze(config, prompts)
    contexts = build_contexts()
    write_comparison(contexts)
    if args.prepare_only:
        print(f"CANONICAL_CONTEXTS_PREPARED={len(contexts)}")
        return
    run_live(contexts, config, prompts, freeze)


if __name__ == "__main__":
    main()
