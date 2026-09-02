"""Run the frozen development pilot against DeepSeek after connectivity approval."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_provider import DeepSeekProvider, load_project_env  # noqa: E402
from src.llm_risk_analyst import GroundedRiskAnalyst  # noqa: E402
from src.llm_schema import GroundedRiskContext  # noqa: E402
from src.prompts import load_llm_config, load_prompt_bundle  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase7"
CONTEXT_DIR = OUT / "offline_validation" / "contexts"
USAGE_PATH = OUT / "api_usage_summary.csv"
USAGE_FIELDS = [
    "provider", "model", "calls", "successful_calls", "failed_calls", "retry_count",
    "input_tokens", "output_tokens", "cached_tokens",
]


def update_api_usage(row: dict) -> None:
    with USAGE_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    target = next(item for item in rows if item["provider"] == "deepseek")
    for field in ["calls", "successful_calls", "failed_calls", "retry_count", "input_tokens", "output_tokens", "cached_tokens"]:
        target[field] = int(target.get(field) or 0)
    attempts = int(row["retry_count"] or 0) + 1
    target["calls"] += attempts
    target["successful_calls"] += int(bool(row["audit_pass"]))
    target["failed_calls"] += attempts - int(bool(row["audit_pass"]))
    target["retry_count"] += int(row["retry_count"] or 0)
    for field in ["input_tokens", "output_tokens", "cached_tokens"]:
        target[field] += int(row[field] or 0)
    with USAGE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=USAGE_FIELDS)
        writer.writeheader()
        writer.writerows({field: item.get(field, 0) for field in USAGE_FIELDS} for item in rows)


def persist_audits(rows: list[dict], audit_path: Path) -> None:
    pd.DataFrame(rows).to_csv(audit_path, index=False)


def main() -> None:
    connectivity = OUT / "connectivity" / "synthetic_connectivity.json"
    if not connectivity.exists() or not json.loads(connectivity.read_text(encoding="utf-8"))["audit_pass"]:
        raise SystemExit("[CONNECTIVITY CHECK REQUIRED] Synthetic connectivity has not passed.")
    config = load_llm_config(PROJECT_ROOT)
    prompts = load_prompt_bundle(PROJECT_ROOT, config)
    manifest = json.loads((OUT / "prompt_manifest.json").read_text(encoding="utf-8"))
    run_dir = OUT / "pilot" / prompts["system"]["version"]
    run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = run_dir / "development_live_pilot_audits.csv"
    load_project_env(PROJECT_ROOT / ".env")
    provider = DeepSeekProvider(config)
    analyst = GroundedRiskAnalyst(
        provider, config, prompts["system"]["content"],
        {"xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"]},
    )
    rows = []
    # Required order: all XGBoost-SHAP contexts, then all EBM contexts.
    paths = sorted(CONTEXT_DIR.glob("*_xgboost_shap.json")) + sorted(CONTEXT_DIR.glob("*_ebm.json"))
    if len(paths) != 48:
        raise SystemExit(f"Expected 48 frozen pilot contexts, found {len(paths)}.")
    for index, path in enumerate(paths, start=1):
        context = GroundedRiskContext.model_validate_json(path.read_text(encoding="utf-8"))
        output_path = run_dir / f"{context.case_id}_{context.model_type}.json"
        if output_path.exists():
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            existing_row = existing["run_metadata"]
            current_hashes = (
                prompts["system"]["sha256"], prompts[context.model_type]["sha256"],
                manifest["output_schema"]["sha256"], manifest["config_sha256"],
            )
            existing_hashes = (
                existing_row.get("system_prompt_hash"), existing_row.get("model_prompt_hash"),
                existing_row.get("output_schema_hash"), existing_row.get("config_hash"),
            )
            if existing_hashes != current_hashes:
                raise SystemExit(f"Existing pilot output has a stale contract: {output_path.name}")
            rows.append(existing_row)
            persist_audits(rows, audit_path)
            print(f"RESUME_SKIP {index}/48 {context.case_id} {context.model_type}", flush=True)
            continue
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        result = analyst.run(context)
        provider_result = result.provider_result
        row = {
            "case_id": context.case_id, "model_type": context.model_type, "provider": config["provider"],
            "requested_model": config["model"], "returned_model": provider_result.returned_model if provider_result else None,
            "system_prompt_version": prompts["system"]["version"],
            "system_prompt_hash": prompts["system"]["sha256"],
            "model_prompt_version": prompts[context.model_type]["version"],
            "model_prompt_hash": prompts[context.model_type]["sha256"],
            "output_schema_hash": manifest["output_schema"]["sha256"],
            "config_hash": manifest["config_sha256"], "timestamp_utc": timestamp,
            "input_tokens": provider_result.input_tokens if provider_result else None,
            "output_tokens": provider_result.output_tokens if provider_result else None,
            "cached_tokens": provider_result.cached_tokens if provider_result else None,
            "latency_seconds": provider_result.latency_seconds if provider_result else None,
            "retry_count": result.retry_count, "failure_type": result.failure_type,
            **(result.audit.to_dict() if result.audit else {
                "json_parse_valid": False, "schema_valid": False, "numeric_consistent": False,
                "features_grounded": False, "rank_preserved": False, "directions_preserved": False,
                "case_id_consistent": False, "model_type_consistent": False,
                "unsupported_feature_count": 0, "unsupported_numeric_claim_count": 0,
                "decision_language_flag": False, "causal_language_flag": False,
                "audit_pass": False, "errors": [result.failure_type],
            }),
        }
        output_path.write_text(json.dumps({
            "run_metadata": row,
            "structured_output": result.explanation.model_dump(mode="json") if result.explanation else None,
            "audit": result.audit.to_dict() if result.audit else None,
        }, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
        persist_audits(rows, audit_path)
        update_api_usage(row)
        print(
            f"PILOT_PROGRESS {index}/48 {context.case_id} {context.model_type} "
            f"audit_pass={row['audit_pass']} retries={row['retry_count']}", flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv(audit_path, index=False)
    print(table.groupby("model_type")["audit_pass"].agg(["count", "sum", "mean"]).to_string())


if __name__ == "__main__":
    main()
