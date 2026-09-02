"""Run authorized Phase 8 synthetic, primary, or stability DeepSeek calls with resume gates."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.challenger import sha256_file  # noqa: E402
from src.llm_benchmark import (  # noqa: E402
    AuditRiskContext, BenchmarkAnalyst, ModelDriftError,
)
from src.llm_provider import DeepSeekProvider, load_project_env  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase8"
CANDIDATE_PATH = OUT / "benchmark_candidate_manifest.json"
FREEZE_PATH = OUT / "phase8_freeze_manifest.json"
FREEZE_HASH_PATH = OUT / "phase8_freeze_manifest.sha256"
START_MARKER = OUT / "benchmark_started.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def llm_config() -> tuple[dict, dict]:
    audit = read_json(PROJECT_ROOT / "config" / "llm_audit.json")
    provider = read_json(PROJECT_ROOT / audit["provider_config"])
    checks = [
        audit["provider"] == provider["provider"], audit["model"] == provider["model"],
        audit["api_style"] == provider["api_style"], audit["reasoning_effort"] == provider["reasoning_effort"],
    ]
    if not all(checks):
        raise RuntimeError("Phase 8 and provider configurations disagree.")
    return audit, provider


def verify_candidate(candidate: dict) -> None:
    if candidate["status"] != "awaiting_two_call_synthetic_free_validation":
        raise RuntimeError("Unexpected Phase 8 candidate status.")
    direct = {
        "shared_output_schema_sha256": OUT / "audit_output_schema.json",
        "audit_config_sha256": PROJECT_ROOT / "config" / "llm_audit.json",
        "benchmark_cases_sha256": OUT / "benchmark_cases.csv",
        "formal_reference_sha256": OUT / "formal_reference_attributions.csv",
        "primary_schedule_sha256": OUT / "primary_call_schedule.csv",
        "stability_subset_sha256": OUT / "stability_subset.json",
        "stability_schedule_sha256": OUT / "stability_call_schedule.csv",
        "qualitative_subset_sha256": OUT / "qualitative_subset.json",
        "metric_manifest_sha256": OUT / "metric_manifest.json",
    }
    for key, path in direct.items():
        if sha256_file(path) != candidate[key]:
            raise RuntimeError(f"Frozen Phase 8 input changed: {path.relative_to(PROJECT_ROOT)}")
    for group in ("free_prompts", "grounded_prompts"):
        for relative, expected in candidate[group].items():
            if sha256_file(PROJECT_ROOT / relative) != expected:
                raise RuntimeError(f"Frozen Phase 8 prompt changed: {relative}")
    for relative, expected in candidate["source_prediction_files"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise RuntimeError(f"Frozen source prediction file changed: {relative}")
    source_models = {
        "xgboost": PROJECT_ROOT / "data" / "processed" / "model_artifacts" / "xgboost_pd.json",
        "ebm": PROJECT_ROOT / "data" / "processed" / "model_artifacts" / "ebm_pd.joblib",
    }
    for model_type, path in source_models.items():
        if sha256_file(path) != candidate["source_model_hashes"][model_type]:
            raise RuntimeError(f"Frozen source model changed: {model_type}")
    if len(candidate["synthetic_contexts"]) != 2:
        raise RuntimeError("Candidate manifest must freeze exactly two synthetic contexts.")
    for relative, expected in candidate["synthetic_contexts"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise RuntimeError(f"Synthetic validation context changed: {relative}")
    hashes = read_json(OUT / "context_hashes.json")
    if hashes["aggregate_sha256"] != candidate["context_hash_aggregate_sha256"]:
        raise RuntimeError("Context aggregate hash differs from the candidate manifest.")
    for relative, expected in hashes["contexts"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise RuntimeError(f"Frozen benchmark context changed: {relative}")


def verify_freeze() -> dict:
    if not FREEZE_PATH.exists() or not FREEZE_HASH_PATH.exists():
        raise RuntimeError("Phase 8 FREE prompts have not passed synthetic validation and frozen.")
    expected = FREEZE_HASH_PATH.read_text(encoding="utf-8").split()[0]
    if sha256_file(FREEZE_PATH) != expected:
        raise RuntimeError("Phase 8 freeze manifest hash does not match its sidecar.")
    freeze = read_json(FREEZE_PATH)
    if freeze["status"] != "frozen_for_benchmark" or not freeze["synthetic_free_validation"]["passed"]:
        raise RuntimeError("Phase 8 freeze gate is not passed.")
    candidate_view = {**freeze, "status": "awaiting_two_call_synthetic_free_validation"}
    verify_candidate(candidate_view)
    return freeze


def prompt_texts(manifest: dict, condition: str, model_type: str) -> tuple[str, str, dict]:
    if condition == "free":
        system_path = "prompts/system_free_v1.md"
        model_path = f"prompts/{model_type}_free_v1.md"
        hashes = manifest["free_prompts"]
    else:
        system_path = "prompts/system_grounded_v3.md"
        model_path = f"prompts/{model_type}_grounded_v1.md"
        hashes = manifest["grounded_prompts"]
    return (
        (PROJECT_ROOT / system_path).read_text(encoding="utf-8"),
        (PROJECT_ROOT / model_path).read_text(encoding="utf-8"),
        {"system_path": system_path, "system_sha256": hashes[system_path],
         "model_path": model_path, "model_sha256": hashes[model_path]},
    )


def attempt_payload(attempt) -> dict:
    provider = asdict(attempt.provider_result) if attempt.provider_result else None
    audit = attempt.audit.to_dict() if attempt.audit else None
    return {"attempt": attempt.attempt, "provider_result": provider, "audit": audit, "failure_type": attempt.failure_type}


def run_payload(result, *, phase: str, run: int, sequence: int, prompt_meta: dict, freeze_timestamp: str | None) -> dict:
    final_provider = next(
        (attempt.provider_result for attempt in reversed(result.attempts) if attempt.provider_result is not None), None,
    )
    metadata = {
        "phase": phase, "run": run, "sequence": sequence, "case_id": result.context.case_id,
        "sample": result.context.sample, "vintage_year": result.context.vintage_year,
        "model_type": result.context.model_type, "condition": result.context.condition,
        "provider": final_provider.provider if final_provider else "deepseek",
        "requested_model": final_provider.requested_model if final_provider else None,
        "returned_model": final_provider.returned_model if final_provider else None,
        "timestamp_utc": utc_now(), "freeze_timestamp_utc": freeze_timestamp,
        **prompt_meta,
        "input_tokens": sum(item.provider_result.input_tokens or 0 for item in result.attempts if item.provider_result),
        "output_tokens": sum(item.provider_result.output_tokens or 0 for item in result.attempts if item.provider_result),
        "cached_tokens": sum(item.provider_result.cached_tokens or 0 for item in result.attempts if item.provider_result),
        "latency_seconds": sum(item.provider_result.latency_seconds for item in result.attempts if item.provider_result),
        "retry_count": result.retry_count, "attempt_count": len(result.attempts),
        "success": result.success, "failure_type": result.failure_type,
        **(result.audit.to_dict() if result.audit else {"audit_pass": False}),
    }
    return {
        "run_metadata": metadata,
        "structured_output": result.explanation.model_dump(mode="json") if result.explanation else None,
        "audit": result.audit.to_dict() if result.audit else None,
        "attempts": [attempt_payload(item) for item in result.attempts],
    }


def provider_runner(provider_config: dict, audit_config: dict) -> BenchmarkAnalyst:
    load_project_env(PROJECT_ROOT / ".env")
    return BenchmarkAnalyst(
        DeepSeekProvider(provider_config), max_retries=audit_config["max_retries"],
        numeric_tolerance=audit_config["numeric_tolerance"], expected_model=audit_config["model"],
    )


def synthetic_validation() -> None:
    if FREEZE_PATH.exists():
        verify_freeze()
        print("PHASE8_SYNTHETIC_ALREADY_FROZEN")
        return
    candidate = read_json(CANDIDATE_PATH)
    verify_candidate(candidate)
    audit_config, provider_config = llm_config()
    runner = provider_runner(provider_config, audit_config)
    result_dir = OUT / "synthetic_validation" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    contexts = sorted((OUT / "synthetic_validation" / "contexts").glob("*.json"))
    if len(contexts) != 2:
        raise RuntimeError(f"Expected two synthetic FREE contexts, found {len(contexts)}.")
    for sequence, context_path in enumerate(contexts, start=1):
        context = AuditRiskContext.model_validate_json(context_path.read_text(encoding="utf-8"))
        if context.sample != "synthetic" or context.condition != "free":
            raise RuntimeError("Synthetic validation may use only synthetic FREE contexts.")
        output_path = result_dir / f"{context.case_id}_{context.model_type}.json"
        if output_path.exists():
            existing = read_json(output_path)
            rows.append(existing["run_metadata"])
            continue
        system_prompt, model_prompt, prompt_meta = prompt_texts(candidate, "free", context.model_type)
        try:
            result = runner.run(context, system_prompt, model_prompt)
        except ModelDriftError as exc:
            write_json(OUT / "model_drift_gate.json", {"timestamp_utc": utc_now(), "phase": "synthetic", "error": str(exc)})
            raise SystemExit("MODEL_DRIFT_GATE_STOPPED_SYNTHETIC_VALIDATION") from None
        payload = run_payload(
            result, phase="synthetic_free_validation", run=0, sequence=sequence,
            prompt_meta=prompt_meta, freeze_timestamp=None,
        )
        write_json(output_path, payload)
        rows.append(payload["run_metadata"])
        pd.DataFrame(rows).to_csv(OUT / "synthetic_validation" / "synthetic_validation_audits.csv", index=False)
        print(f"SYNTHETIC_PROGRESS {sequence}/2 {context.model_type} audit_pass={result.success}", flush=True)
    table = pd.DataFrame(rows)
    passed = len(table) == 2 and bool(table["audit_pass"].fillna(False).all())
    if not passed:
        raise SystemExit("SYNTHETIC_FREE_VALIDATION_FAILED; benchmark remains unfrozen.")
    freeze = {
        **candidate,
        "manifest_version": "phase8_benchmark_freeze_v1",
        "status": "frozen_for_benchmark",
        "freeze_timestamp_utc": utc_now(),
        "synthetic_free_validation": {
            "passed": True, "planned_primary_calls": 2,
            "actual_attempts_including_retries": int(table["attempt_count"].sum()),
            "xgboost_passed": bool(table.loc[table["model_type"].eq("xgboost"), "audit_pass"].all()),
            "ebm_passed": bool(table.loc[table["model_type"].eq("ebm"), "audit_pass"].all()),
            "audit_file": "outputs/phase8/synthetic_validation/synthetic_validation_audits.csv",
            "audit_file_sha256": sha256_file(OUT / "synthetic_validation" / "synthetic_validation_audits.csv"),
        },
        "first_real_benchmark_call_started": False,
    }
    write_json(FREEZE_PATH, freeze)
    FREEZE_HASH_PATH.write_text(f"{sha256_file(FREEZE_PATH)}  phase8_freeze_manifest.json\n", encoding="utf-8")
    print("PHASE8_SYNTHETIC_FREE_VALIDATION_PASSED_AND_FROZEN")


def scheduled_calls(phase: str) -> None:
    freeze = verify_freeze()
    audit_config, provider_config = llm_config()
    schedule_path = OUT / ("primary_call_schedule.csv" if phase == "primary" else "stability_call_schedule.csv")
    schedule = pd.read_csv(schedule_path).sort_values("sequence")
    expected = 256 if phase == "primary" else 128
    if len(schedule) != expected:
        raise RuntimeError(f"Expected {expected} {phase} calls, found {len(schedule)}.")
    if phase == "stability":
        primary_outputs = list((OUT / "primary" / "results").glob("*.json"))
        if len(primary_outputs) != 256:
            raise RuntimeError("All 256 primary calls must be retained before stability calls begin.")
    runner = provider_runner(provider_config, audit_config)
    result_dir = OUT / phase / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    audit_path = OUT / phase / f"{phase}_live_audits.csv"
    for _, item in schedule.iterrows():
        sequence, run = int(item["sequence"]), int(item["run"])
        context_path = OUT / "contexts" / f"{item['case_id']}_{item['model_type']}_{item['condition']}.json"
        context = AuditRiskContext.model_validate_json(context_path.read_text(encoding="utf-8"))
        output_path = result_dir / f"run{run}_{sequence:03d}_{context.case_id}_{context.model_type}_{context.condition}.json"
        if output_path.exists():
            existing = read_json(output_path)
            if existing["run_metadata"].get("freeze_timestamp_utc") != freeze["freeze_timestamp_utc"]:
                raise RuntimeError(f"Existing output has a stale freeze: {output_path.name}")
            rows.append(existing["run_metadata"])
            pd.DataFrame(rows).to_csv(audit_path, index=False)
            print(f"{phase.upper()}_RESUME_SKIP {sequence}/{expected}", flush=True)
            continue
        system_prompt, model_prompt, prompt_meta = prompt_texts(freeze, context.condition, context.model_type)
        if not START_MARKER.exists():
            write_json(START_MARKER, {
                "first_real_benchmark_call_utc": utc_now(), "phase": phase, "run": run,
                "sequence": sequence, "freeze_manifest_sha256": sha256_file(FREEZE_PATH),
                "post_start_change_policy": "Stop and fully rerun every affected call while preserving prior outputs.",
            })
        try:
            result = runner.run(context, system_prompt, model_prompt)
        except ModelDriftError as exc:
            write_json(OUT / "model_drift_gate.json", {
                "timestamp_utc": utc_now(), "phase": phase, "run": run, "sequence": sequence,
                "case_id": context.case_id, "model_type": context.model_type,
                "condition": context.condition, "error": str(exc),
            })
            raise SystemExit(f"MODEL_DRIFT_GATE_STOPPED_{phase.upper()}") from None
        payload = run_payload(
            result, phase=phase, run=run, sequence=sequence,
            prompt_meta=prompt_meta, freeze_timestamp=freeze["freeze_timestamp_utc"],
        )
        write_json(output_path, payload)
        rows.append(payload["run_metadata"])
        pd.DataFrame(rows).to_csv(audit_path, index=False)
        print(
            f"{phase.upper()}_PROGRESS {sequence}/{expected} {context.case_id} {context.model_type} "
            f"{context.condition} audit_pass={result.success} retries={result.retry_count}", flush=True,
        )
    table = pd.DataFrame(rows)
    print(f"PHASE8_{phase.upper()}_CALLS_COMPLETE rows={len(table)} attempts={int(table['attempt_count'].sum())}")
    print(table.groupby(["model_type", "condition"])["audit_pass"].agg(["count", "sum", "mean"]).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic-validation", action="store_true")
    group.add_argument("--primary", action="store_true")
    group.add_argument("--stability", action="store_true")
    args = parser.parse_args()
    if args.synthetic_validation:
        synthetic_validation()
    elif args.primary:
        scheduled_calls("primary")
    else:
        scheduled_calls("stability")


if __name__ == "__main__":
    main()
