"""Build the 24-case development OOF pilot and run 48 offline mock explanations."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from xgboost import DMatrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ebm import PRIMARY_EBM_FEATURES, reconstruct_raw_score, sha256_file  # noqa: E402
from src.explainability import grouped_local_shap  # noqa: E402
from src.llm_context import (  # noqa: E402
    assert_prompt_refinement_years, ebm_context, serialized_context, xgboost_context,
)
from src.llm_provider import MockLLMProvider  # noqa: E402
from src.llm_risk_analyst import GroundedRiskAnalyst  # noqa: E402
from src.llm_schema import grounded_explanation_json_schema  # noqa: E402
from src.prompts import load_llm_config, load_prompt_bundle, prompt_manifest, sha256_bytes  # noqa: E402
from src.targets import PD_FEATURE_WHITELIST  # noqa: E402
from tools.run_phase5_development import load_development, rebuild_fold_models  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase7"
CONTEXT_DIR = OUT / "offline_validation" / "contexts"
RESULT_DIR = OUT / "offline_validation" / "results"
PHASE4_OOF = PROJECT_ROOT / "data" / "processed" / "phase4_selected_oof_predictions.parquet"
PHASE6_OOF = PROJECT_ROOT / "data" / "processed" / "phase6_ebm_oof_predictions.parquet"
PHASE4_SPEC = PROJECT_ROOT / "outputs" / "phase4" / "final_model_spec.json"
PHASE4_FREEZE = PROJECT_ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
PHASE6_FREEZE = PROJECT_ROOT / "outputs" / "phase6" / "ebm_freeze_manifest.json"
EBM_CV = PROJECT_ROOT / "data" / "processed" / "phase6_work" / "cv_models" / "main_compact"
PILOT_MAP = PROJECT_ROOT / "data" / "processed" / "phase7_pilot_internal_map.parquet"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_dirs() -> None:
    for path in [CONTEXT_DIR, RESULT_DIR, OUT / "pilot", OUT / "cases"]:
        path.mkdir(parents=True, exist_ok=True)
    joblib_temp = PROJECT_ROOT / "data" / "processed" / "phase7_joblib_temp"
    joblib_temp.mkdir(parents=True, exist_ok=True)
    os.environ["JOBLIB_TEMP_FOLDER"] = str(joblib_temp)


def load_joined_oof(frame: pd.DataFrame) -> pd.DataFrame:
    xgb = pd.read_parquet(PHASE4_OOF).rename(columns={
        "raw_probability": "xgb_raw_pd", "calibrated_probability": "xgb_calibrated_pd",
    })
    ebm = pd.read_parquet(PHASE6_OOF).rename(columns={
        "raw_probability": "ebm_raw_pd", "calibrated_probability": "ebm_calibrated_pd",
    })
    keys = ["loan_sequence_number", "vintage_year", "default_12m", "fold"]
    joined = xgb.merge(
        ebm[keys + ["ebm_raw_pd", "ebm_calibrated_pd"]], on=keys, how="inner", validate="one_to_one"
    ).merge(
        frame[["loan_sequence_number", "original_dti"]], on="loan_sequence_number",
        how="left", validate="one_to_one",
    )
    if len(joined) != 399_815 or set(joined["vintage_year"].astype(int)) - set(range(2012, 2020)):
        raise RuntimeError("Phase 7 pilot source is not the complete 2012-2019 development OOF universe.")
    joined["risk_decile"] = pd.qcut(
        joined["xgb_raw_pd"].rank(method="first"), 10, labels=range(1, 11)
    ).astype(int)
    joined["missing_dti"] = joined["original_dti"].isna()
    return joined


def select_pilot(joined: pd.DataFrame, seed: int) -> pd.DataFrame:
    work = joined.copy()
    rng = np.random.default_rng(seed)
    work["tie_break"] = rng.random(len(work))
    used = set()
    selected = []

    def take(category, candidates, sort_columns, ascending, count=4):
        available = candidates[~candidates["loan_sequence_number"].isin(used)].sort_values(
            sort_columns + ["tie_break"], ascending=ascending + [True]
        ).head(count)
        if len(available) != count:
            raise RuntimeError(f"Insufficient OOF pilot candidates for {category}.")
        for _, row in available.iterrows():
            used.add(row["loan_sequence_number"])
            selected.append((category, row))

    take("high-risk true default", work[work["default_12m"].eq(1)], ["xgb_raw_pd"], [False])
    take("high-risk non-default", work[work["default_12m"].eq(0)], ["xgb_raw_pd"], [False])
    take("low-risk default/model miss", work[work["default_12m"].eq(1)], ["xgb_raw_pd"], [True])
    take("low-risk non-default", work[work["default_12m"].eq(0)], ["xgb_raw_pd"], [True])
    median = float(work["xgb_raw_pd"].median())
    middle = work.assign(median_distance=(work["xgb_raw_pd"] - median).abs())
    take("median risk", middle, ["median_distance"], [True])
    missing = work[work["missing_dti"]].copy()
    missing["decile_distance"] = (missing["risk_decile"] - 5.5).abs()
    take("missing DTI", missing, ["decile_distance", "risk_decile"], [False, True])
    result = pd.DataFrame([row.to_dict() | {"pilot_category": category} for category, row in selected])
    result.insert(0, "case_id", [f"LLM-P{index:03d}" for index in range(1, len(result) + 1)])
    if len(result) != 24 or result["loan_sequence_number"].duplicated().any():
        raise RuntimeError("Pilot must contain 24 unique development OOF cases.")
    assert_prompt_refinement_years(result["vintage_year"])
    return result


def xgb_context_for_case(bundle, position: int, pilot_row: pd.Series, model_hash: str):
    raw = bundle.preprocessor.transform(bundle.validation.iloc[[position]][list(PD_FEATURE_WHITELIST)])
    explainer = shap.TreeExplainer(
        bundle.model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    values = np.asarray(explainer.shap_values(raw, check_additivity=True), dtype=float)
    grouped = grouped_local_shap(values, bundle.mapping)[0]
    margin = float(bundle.model.get_booster().predict(DMatrix(raw), output_margin=True)[0])
    if not np.isclose(expit(margin), pilot_row["xgb_raw_pd"], atol=2e-7, rtol=2e-6):
        raise RuntimeError("Selected XGBoost pilot probability does not match frozen OOF evidence.")
    features = bundle.validation.iloc[position]
    items = [
        {
            "feature": feature,
            "value": None if pd.isna(features[feature]) else (
                float(features[feature]) if isinstance(features[feature], (int, float, np.integer, np.floating))
                else str(features[feature])
            ),
            "shap_value": float(value),
        }
        for feature, value in zip(PD_FEATURE_WHITELIST, grouped)
    ]
    positive = [
        {**item, "direction": "risk_increasing"}
        for item in sorted((x for x in items if x["shap_value"] > 0), key=lambda x: -x["shap_value"])[:5]
    ]
    protective = [
        {**item, "direction": "protective"}
        for item in sorted((x for x in items if x["shap_value"] < 0), key=lambda x: x["shap_value"])[:5]
    ]
    payload = {
        "case_id": pilot_row["case_id"], "vintage_year": int(pilot_row["vintage_year"]),
        "model_version": model_hash, "raw_model_probability": float(pilot_row["xgb_raw_pd"]),
        "calibrated_pd": float(pilot_row["xgb_calibrated_pd"]), "raw_model_margin": margin,
        "explanation_target": "raw_xgboost_margin", "top_risk_drivers": positive,
        "protective_factors": protective,
    }
    return xgboost_context(payload)


def ebm_context_for_case(frame_row: pd.Series, pilot_row: pd.Series, model, calibrator, model_hash: str):
    X = pd.DataFrame([frame_row[list(PRIMARY_EBM_FEATURES)].to_dict()])
    intercept, term_frame, _, raw_score, _ = reconstruct_raw_score(model, X)
    raw_pd = float(expit(raw_score[0]))
    if not np.isclose(raw_pd, pilot_row["ebm_raw_pd"], atol=1e-12, rtol=1e-9):
        raise RuntimeError("Selected EBM pilot probability does not match frozen OOF evidence.")
    calibrated = float(calibrator.predict([raw_pd])[0])
    items = [
        {
            "term": term, "contribution": float(value),
            "direction": "risk_increasing" if value > 0 else "protective",
        }
        for term, value in term_frame.iloc[0].items() if value != 0
    ]
    payload = {
        "case_id": pilot_row["case_id"], "vintage_year": int(pilot_row["vintage_year"]),
        "model_version": model_hash, "raw_pd": raw_pd, "calibrated_pd": calibrated,
        "raw_logit": float(raw_score[0]), "intercept": intercept,
        "explanation_target": "raw_ebm_logit",
        "feature_values": {
            feature: None if pd.isna(frame_row[feature]) else float(frame_row[feature])
            for feature in PRIMARY_EBM_FEATURES
        },
        "top_risk_drivers": sorted(
            (item for item in items if item["contribution"] > 0), key=lambda x: -x["contribution"]
        )[:5],
        "protective_factors": sorted(
            (item for item in items if item["contribution"] < 0), key=lambda x: x["contribution"]
        )[:5],
    }
    return ebm_context(payload)


def build_contexts(frame: pd.DataFrame, pilot: pd.DataFrame):
    phase4_spec = json.loads(PHASE4_SPEC.read_text(encoding="utf-8"))
    phase4_freeze = json.loads(PHASE4_FREEZE.read_text(encoding="utf-8"))
    xgb_calibrator = joblib.load(
        PROJECT_ROOT / phase4_freeze["artifacts"]["calibrator"]["path"]
    )["calibrator"]
    bundles = rebuild_fold_models(frame, phase4_spec, xgb_calibrator)
    bundle_by_fold = {bundle.fold: bundle for bundle in bundles}
    phase6_freeze = json.loads(PHASE6_FREEZE.read_text(encoding="utf-8"))
    ebm_bundle = joblib.load(PROJECT_ROOT / phase6_freeze["artifact"]["path"])
    xgb_hash = phase4_freeze["artifacts"]["xgboost_model"]["sha256"]
    ebm_hash = phase6_freeze["artifact"]["sha256"]
    contexts = []
    internal_rows = []
    indexed_frame = frame.set_index("loan_sequence_number", drop=False)
    for _, pilot_row in pilot.iterrows():
        loan_id = pilot_row["loan_sequence_number"]
        bundle = bundle_by_fold[int(pilot_row["fold"])]
        positions = np.flatnonzero(bundle.validation["loan_sequence_number"].to_numpy() == loan_id)
        if len(positions) != 1:
            raise RuntimeError("Pilot case did not map uniquely to its XGBoost validation fold.")
        frame_row = indexed_frame.loc[loan_id]
        xgb = xgb_context_for_case(bundle, int(positions[0]), pilot_row, xgb_hash)
        ebm_model = joblib.load(EBM_CV / f"fold_{int(pilot_row['fold'])}.joblib")
        ebm = ebm_context_for_case(
            frame_row, pilot_row, ebm_model, ebm_bundle["calibrator"], ebm_hash
        )
        for context in [xgb, ebm]:
            serialized_context(context)
            suffix = "xgboost_shap" if context.model_type == "xgboost_shap" else "ebm"
            write_json(CONTEXT_DIR / f"{context.case_id}_{suffix}.json", context.model_dump(mode="json"))
            contexts.append(context)
        internal_rows.append({
            "case_id": pilot_row["case_id"], "loan_sequence_number": loan_id,
            "fold": int(pilot_row["fold"]), "position": int(positions[0]),
        })
    pd.DataFrame(internal_rows).to_parquet(PILOT_MAP, index=False)
    return contexts


def run_mock_pipeline(contexts, config, prompts):
    analyst = GroundedRiskAnalyst(
        MockLLMProvider("success"), config, prompts["system"]["content"],
        {"xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"]},
    )
    rows = []
    for context in contexts:
        started = utc_now()
        result = analyst.run(context)
        prompt_item = prompts[context.model_type]
        record = {
            "case_id": context.case_id, "model_type": context.model_type,
            "provider": result.provider_result.provider,
            "requested_model": result.provider_result.requested_model,
            "prompt_version": prompt_item["version"], "prompt_hash": prompt_item["sha256"],
            "timestamp_utc": started, "input_tokens": result.provider_result.input_tokens,
            "output_tokens": result.provider_result.output_tokens,
            "latency_seconds": result.provider_result.latency_seconds,
            "parse_status": "valid" if result.audit.json_parse_valid else "invalid",
            "audit_status": "pass" if result.audit.audit_pass else "fail",
            "retry_count": result.retry_count, "failure_type": result.failure_type,
            **result.audit.to_dict(),
        }
        write_json(RESULT_DIR / f"{context.case_id}_{context.model_type}.json", {
            "run_metadata": record,
            "structured_output": result.explanation.model_dump(mode="json") if result.explanation else None,
            "audit": result.audit.to_dict(),
        })
        rows.append(record)
    result_table = pd.DataFrame(rows)
    result_table.to_csv(OUT / "offline_validation" / "offline_run_audits.csv", index=False)
    return result_table


def main() -> None:
    ensure_dirs()
    config = load_llm_config(PROJECT_ROOT)
    prompts = load_prompt_bundle(PROJECT_ROOT, config)
    manifest = prompt_manifest(PROJECT_ROOT, config)
    schema_bytes = json.dumps(
        grounded_explanation_json_schema(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    manifest["output_schema"] = {
        "name": "GroundedRiskExplanation", "sha256": sha256_bytes(schema_bytes),
    }
    manifest["generated_utc"] = utc_now()
    write_json(OUT / "prompt_manifest.json", manifest)
    frame = load_development()
    joined = load_joined_oof(frame)
    pilot = select_pilot(joined, config["pilot_seed"])
    contexts = build_contexts(frame, pilot)
    audits = run_mock_pipeline(contexts, config, prompts)
    public_pilot = pilot[[
        "case_id", "pilot_category", "fold", "vintage_year", "default_12m", "risk_decile",
        "missing_dti", "xgb_raw_pd", "xgb_calibrated_pd", "ebm_raw_pd", "ebm_calibrated_pd",
    ]].copy()
    public_pilot.insert(1, "sample_role", "prompt-development pilot; not portfolio representative")
    public_pilot.to_csv(OUT / "pilot" / "development_pilot_cases.csv", index=False)
    summary = {
        "validation_version": "phase7_offline_v1", "completed_utc": utc_now(),
        "development_oof_only": True, "forward_cases_used": 0, "pilot_seed": config["pilot_seed"],
        "pilot_cases": len(public_pilot), "structured_pipeline_runs": len(audits),
        "xgboost_shap_runs": int(audits["model_type"].eq("xgboost_shap").sum()),
        "ebm_runs": int(audits["model_type"].eq("ebm").sum()),
        "schema_validity_rate": float(audits["schema_valid"].mean()),
        "numeric_consistency_rate": float(audits["numeric_consistent"].mean()),
        "feature_grounding_rate": float(audits["features_grounded"].mean()),
        "rank_preservation_rate": float(audits["rank_preserved"].mean()),
        "direction_consistency_rate": float(audits["directions_preserved"].mean()),
        "decision_recommendation_rate": float(audits["decision_language_flag"].mean()),
        "causal_overclaim_rate": float(audits["causal_language_flag"].mean()),
        "audit_pass_rate": float(audits["audit_pass"].mean()),
        "failed_runs": int((~audits["audit_pass"]).sum()),
        "retry_count": int(audits["retry_count"].sum()),
        "live_api_calls": 0,
    }
    write_json(OUT / "offline_validation" / "offline_summary.json", summary)
    usage_path = OUT / "api_usage_summary.csv"
    deepseek_usage = {"provider": "deepseek", "model": config["model"], "calls": 0, "successful_calls": 0, "failed_calls": 0, "retry_count": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    if usage_path.exists():
        existing_usage = pd.read_csv(usage_path)
        existing_deepseek = existing_usage.loc[existing_usage["provider"] == "deepseek"]
        if len(existing_deepseek) == 1:
            deepseek_usage.update(existing_deepseek.iloc[0].to_dict())
    pd.DataFrame([
        deepseek_usage,
        {"provider": "mock", "model": "mock-grounded-v1", "calls": len(audits), "successful_calls": int(audits["audit_pass"].sum()), "failed_calls": int((~audits["audit_pass"]).sum()), "retry_count": int(audits["retry_count"].sum()), "input_tokens": int(audits["input_tokens"].sum()), "output_tokens": int(audits["output_tokens"].sum()), "cached_tokens": 0},
    ]).to_csv(usage_path, index=False)
    print("PHASE7_OFFLINE_COMPLETE")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing values detected.*", category=UserWarning)
        main()
