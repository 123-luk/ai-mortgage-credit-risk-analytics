"""Explicit, local-only DeepSeek explanation adapter for the dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import PROJECT_ROOT
from .llm_context import ebm_context, xgboost_context
from .llm_provider import DeepSeekProvider, ProviderError, load_project_env
from .llm_risk_analyst import GroundedRiskAnalyst
from .prompts import load_llm_config, load_prompt_bundle


def deepseek_key_available(project_root: Path = PROJECT_ROOT) -> bool:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return True
    env_path = Path(project_root) / ".env"
    if not env_path.is_file():
        return False
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return False
    for raw in lines:
        line = raw.strip()
        if line.startswith("DEEPSEEK_API_KEY=") and line.split("=", 1)[1].strip():
            return True
    return False


def validate_frozen_prompt_contract(project_root: Path = PROJECT_ROOT) -> dict:
    root = Path(project_root)
    config = load_llm_config(root)
    prompts = load_prompt_bundle(root, config)
    freeze = json.loads((root / "outputs" / "phase7" / "llm_freeze_manifest.json").read_text(encoding="utf-8"))
    checks = {
        "system": freeze["system_prompt"]["sha256"] == prompts["system"]["sha256"],
        "xgboost_shap": freeze["xgboost_prompt"]["sha256"] == prompts["xgboost_shap"]["sha256"],
        "ebm": freeze["ebm_prompt"]["sha256"] == prompts["ebm"]["sha256"],
        "reasoning_none": config["reasoning_effort"] == "none",
        "strict_schema": config["structured_output"] == "json_schema",
    }
    return {"valid": all(checks.values()), "checks": checks, "config": config, "prompts": prompts}


def _live_context(model_type: str, result: dict, values: dict, project_root: Path):
    root = Path(project_root)
    if model_type == "xgboost":
        manifest = json.loads(
            (root / "outputs" / "phase4" / "xgboost_freeze_manifest.json").read_text(encoding="utf-8")
        )
        payload = {
            "case_id": "Live Input", "model_version": manifest["artifacts"]["xgboost_model"]["sha256"],
            "raw_model_probability": result["raw_probability"],
            "calibrated_pd": result["calibrated_pd"], "raw_model_margin": result["raw_score"],
            "explanation_target": "raw_xgboost_margin",
            "top_risk_drivers": [
                {"feature": item["feature"], "value": values[item["feature"]], "shap_value": item["contribution"]}
                for item in result["risk_drivers"]
            ],
            "protective_factors": [
                {"feature": item["feature"], "value": values[item["feature"]], "shap_value": item["contribution"]}
                for item in result["protective_factors"]
            ],
        }
        return xgboost_context(payload)
    if model_type == "ebm":
        manifest = json.loads(
            (root / "outputs" / "phase6" / "ebm_freeze_manifest.json").read_text(encoding="utf-8")
        )
        payload = {
            "case_id": "Live Input", "model_version": manifest["artifact"]["sha256"],
            "raw_pd": result["raw_probability"], "calibrated_pd": result["calibrated_pd"],
            "raw_logit": result["raw_score"], "intercept": result["intercept"],
            "explanation_target": "raw_ebm_logit",
            "feature_values": {feature: values[feature] for feature in values if feature in {
                "original_interest_rate", "credit_score", "original_cltv", "original_dti",
                "original_ltv", "original_loan_term",
            }},
            "top_risk_drivers": [
                {"term": item["feature"], "contribution": item["contribution"]}
                for item in result["risk_drivers"]
            ],
            "protective_factors": [
                {"term": item["feature"], "contribution": item["contribution"]}
                for item in result["protective_factors"]
            ],
        }
        return ebm_context(payload)
    raise ValueError("Unknown live explanation model.")


def generate_deepseek_explanation(
    model_type: str, result: dict, values: dict, project_root: Path = PROJECT_ROOT
) -> dict:
    """Make one explicit provider request; callers must place this behind a button."""
    root = Path(project_root)
    contract = validate_frozen_prompt_contract(root)
    if not contract["valid"]:
        return {"success": False, "message": "The frozen Phase 7 prompt contract did not validate."}
    if not os.environ.get("DEEPSEEK_API_KEY") and (root / ".env").is_file():
        try:
            load_project_env(root / ".env")
        except ProviderError:
            return {"success": False, "message": "DeepSeek credentials could not be loaded."}
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return {
            "success": False,
            "message": "DeepSeek API is not configured. Model scoring and formal attribution remain available.",
        }
    config, prompts = contract["config"], contract["prompts"]
    context = _live_context(model_type, result, values, root)
    try:
        analyst = GroundedRiskAnalyst(
            DeepSeekProvider(config), config, prompts["system"]["content"],
            {
                "xgboost_shap": prompts["xgboost_shap"]["content"],
                "ebm": prompts["ebm"]["content"],
            },
        )
        pipeline = analyst.run(context)
    except Exception:
        return {"success": False, "message": "DeepSeek could not complete the explanation request."}
    if not pipeline.success or pipeline.explanation is None:
        return {"success": False, "message": "The generated explanation did not pass the frozen audit."}
    return {
        "success": True,
        "explanation": pipeline.explanation.model_dump(mode="json"),
        "audit": pipeline.audit.to_dict() if pipeline.audit else None,
    }
