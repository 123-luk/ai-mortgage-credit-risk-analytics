"""Validated, public-safe data access for the Phase 9 Streamlit dashboard.

Only small, tracked Phase 2--8 outputs are loaded here. Raw loan data, processed
loan-level data, model artifacts, credentials, and Freddie Mac identifiers are
outside this module's public-demo contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

from .config import PROJECT_ROOT


PHASE9_DIR = PROJECT_ROOT / "outputs" / "phase9"
MANIFEST_PATH = PHASE9_DIR / "demo_asset_manifest.json"
FEATURE_RANGES_PATH = PHASE9_DIR / "demo_feature_ranges.json"

_FORBIDDEN_PUBLIC_PARTS = {
    ".env", "raw", "processed", "model_artifacts", "loan_sequence_number",
}


@dataclass(frozen=True)
class ManifestValidation:
    ok: bool
    checked: int
    missing: tuple[str, ...]
    hash_mismatches: tuple[str, ...]
    unsafe_paths: tuple[str, ...]

    @property
    def message(self) -> str:
        if self.ok:
            return f"Validated {self.checked} public demo assets."
        parts = []
        if self.missing:
            parts.append("missing: " + ", ".join(self.missing))
        if self.hash_mismatches:
            parts.append("hash mismatch: " + ", ".join(self.hash_mismatches))
        if self.unsafe_paths:
            parts.append("unsafe path: " + ", ".join(self.unsafe_paths))
        return "; ".join(parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_path(relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Dashboard assets must use project-relative paths: {relative}")
    resolved = (PROJECT_ROOT / candidate).resolve()
    if PROJECT_ROOT.resolve() not in resolved.parents and resolved != PROJECT_ROOT.resolve():
        raise ValueError(f"Dashboard asset escapes the project root: {relative}")
    return resolved


def _assert_public_path(relative: str) -> None:
    lowered = {part.lower() for part in Path(relative).parts}
    if lowered & _FORBIDDEN_PUBLIC_PARTS or relative.lower().endswith((".joblib", ".zip", ".parquet")):
        raise ValueError(f"Sensitive or non-demo asset rejected: {relative}")


@st.cache_data(show_spinner=False)
def load_demo_manifest() -> dict:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("manifest_version") != "phase9_demo_assets_v1":
        raise ValueError("Unsupported Phase 9 demo asset manifest version.")
    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("Phase 9 demo asset manifest has no assets.")
    required = {"path", "type", "phase", "description", "required", "sha256"}
    for asset in assets:
        missing = required - set(asset)
        if missing:
            raise ValueError(f"Demo asset entry is missing fields: {sorted(missing)}")
        _assert_public_path(str(asset["path"]))
    return payload


def validate_demo_assets(manifest: dict | None = None) -> ManifestValidation:
    manifest = manifest or load_demo_manifest()
    missing: list[str] = []
    mismatches: list[str] = []
    unsafe: list[str] = []
    checked = 0
    for asset in manifest["assets"]:
        relative = str(asset["path"])
        try:
            _assert_public_path(relative)
            path = _project_path(relative)
        except ValueError:
            unsafe.append(relative)
            continue
        if not path.is_file():
            if bool(asset["required"]):
                missing.append(relative)
            continue
        checked += 1
        expected = str(asset["sha256"])
        if expected and _sha256(path) != expected:
            mismatches.append(relative)
    return ManifestValidation(
        ok=not (missing or mismatches or unsafe), checked=checked,
        missing=tuple(missing), hash_mismatches=tuple(mismatches), unsafe_paths=tuple(unsafe),
    )


def _read_csv(relative: str, required: Iterable[str]) -> pd.DataFrame:
    _assert_public_path(relative)
    frame = pd.read_csv(_project_path(relative))
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{relative} is missing required columns: {sorted(missing)}")
    return frame


def _read_json(relative: str):
    _assert_public_path(relative)
    return json.loads(_project_path(relative).read_text(encoding="utf-8"))


def _read_text(relative: str) -> str:
    _assert_public_path(relative)
    return _project_path(relative).read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_phase2_summary() -> dict[str, object]:
    return {
        "pd_metrics": _read_csv("outputs/phase2/pd/logistic_metrics.csv", ["metric", "value"]),
        "model_comparison": _read_csv("outputs/phase2/pd/model_comparison.csv", ["model", "auc", "ks"]),
        "lgd_metrics": _read_csv("outputs/phase2/lgd/lgd_metrics.csv", ["metric", "value"]),
        "expected_loss": _read_csv(
            "outputs/phase2/expected_loss/portfolio_summary.csv",
            ["portfolio", "loans", "total_ead", "total_expected_loss"],
        ),
        "loss_reconciliation_summary": _read_text("outputs/phase2/loss_reconciliation_summary.md"),
    }


@st.cache_data(show_spinner=False)
def load_phase3_validation() -> dict[str, pd.DataFrame]:
    return {
        "metrics": _read_csv(
            "outputs/phase3/validation/pd_oot_metrics.csv",
            ["model", "sample", "auc", "ks", "calibration_slope", "observed_expected_ratio"],
        ),
        "internal_vs_oot": _read_csv(
            "outputs/phase3/validation/pd_internal_vs_oot.csv",
            ["model", "sample", "auc", "ks", "calibration_slope"],
        ),
        "psi": _read_csv(
            "outputs/phase3/stability/psi_by_feature_year.csv",
            ["feature", "oot_year", "psi", "monitoring_band"],
        ),
    }


@st.cache_data(show_spinner=False)
def load_phase4_models() -> dict[str, pd.DataFrame]:
    return {
        "forward": _read_csv(
            "outputs/phase4/forward/xgboost_forward_metrics.csv",
            ["model", "sample", "auc", "ks", "calibration_slope"],
        ),
        "development": _read_csv(
            "outputs/phase4/development/development_model_comparison.csv",
            ["model", "auc", "ks"],
        ),
    }


@st.cache_data(show_spinner=False)
def load_phase5_shap() -> dict[str, pd.DataFrame]:
    return {
        "importance": _read_csv(
            "outputs/phase5/global/original_feature_importance.csv",
            ["original_feature", "mean_abs_shap", "rank", "cumulative_share", "selected"],
        ),
        "dependence": _read_csv(
            "outputs/phase5/diagnostics/dependence_summary.csv",
            ["feature", "spearman_value_vs_shap", "association_language", "causal_claim"],
        ),
        "fold_stability": _read_csv(
            "outputs/phase5/stability/shap_rank_correlations.csv",
            ["fold_a", "fold_b", "spearman_rank_correlation"],
        ),
        "forward_drift": _read_csv(
            "outputs/phase5/forward/shap_rank_drift.csv",
            ["year", "original_feature", "rank", "spearman_vs_development"],
        ),
    }


@st.cache_data(show_spinner=False)
def load_phase6_ebm() -> dict[str, pd.DataFrame]:
    return {
        "comparison": _read_csv(
            "outputs/phase6/MODEL_COMPARISON.csv",
            ["model", "sample", "auc", "ks", "feature_count", "interpretability_level"],
        ),
        "forward": _read_csv(
            "outputs/phase6/forward/ebm_forward_metrics.csv",
            ["model", "sample", "auc", "ks", "calibration_slope"],
        ),
        "importance": _read_csv(
            "outputs/phase6/explainability/global/ebm_term_importance.csv",
            ["rank", "term", "importance", "contribution_range"],
        ),
        "comparison_shapes": _read_csv(
            "outputs/phase6/explainability/shap_vs_ebm.csv",
            ["feature", "direction_agreement", "comparison_scale_note"],
        ),
    }


@st.cache_data(show_spinner=False)
def load_phase7_cases() -> pd.DataFrame:
    return _read_csv(
        "outputs/phase7/cases/model_explanation_comparison.csv",
        ["case_id", "xgboost_top_3", "ebm_top_3", "top_3_jaccard"],
    )


@st.cache_data(show_spinner=False)
def load_case_outcomes() -> pd.DataFrame:
    return _read_csv(
        "outputs/phase5/local/local_cases.csv",
        ["case_id", "vintage_year", "actual_outcome", "calibrated_pd"],
    )


@st.cache_data(show_spinner=False)
def load_phase7_case(case_id: str, model_type: str) -> dict:
    if case_id not in {f"Case {letter}" for letter in "ABCDEF"}:
        raise ValueError("Unknown canonical case.")
    if model_type not in {"xgboost_shap", "ebm"}:
        raise ValueError("Unknown canonical model type.")
    letter = case_id[-1].lower()
    payload = _read_json(f"outputs/phase7/cases/case_{letter}_{model_type}.json")
    if payload.get("context", {}).get("case_id") != case_id:
        raise ValueError("Canonical case ID mismatch.")
    if payload.get("context", {}).get("model_type") != model_type:
        raise ValueError("Canonical model type mismatch.")
    return payload


@st.cache_data(show_spinner=False)
def load_phase8_audit() -> dict:
    primary = _read_csv(
        "outputs/phase8/analysis/primary_summary.csv",
        ["sample", "model_type", "condition", "risk_grounding_at_3", "direction_agreement"],
    )
    paired = _read_csv(
        "outputs/phase8/analysis/paired_effects.csv",
        ["sample", "model_type", "metric", "mean_difference", "ci_lower", "ci_upper"],
    )
    stability = _read_csv(
        "outputs/phase8/analysis/stability_metrics.csv",
        ["case_id", "condition", "risk_top3_mean_pairwise_jaccard"],
    )
    call_columns = [
        "requested_model", "returned_model", "audit_pass",
        "unsupported_feature_count", "unsupported_numeric_claim_count",
        "invented_threshold_flag", "regulatory_claim_flag",
        "decision_language_flag", "deterministic_default_flag", "causal_language_flag",
    ]
    calls = pd.concat([
        _read_csv("outputs/phase8/analysis/primary_call_metrics.csv", call_columns),
        _read_csv("outputs/phase8/analysis/stability_call_metrics.csv", call_columns),
    ], ignore_index=True)
    safety_columns = call_columns[3:]
    safety_violations = int(calls[safety_columns].fillna(0).astype(float).to_numpy().sum())
    model_drift = int((calls["requested_model"] != calls["returned_model"]).sum())
    completion = _read_json("outputs/phase8/analysis/completion_gate.json")
    versioned_summary = _read_text("outputs/phase8/PHASE8_SUMMARY.md")
    return {
        "primary": primary, "paired": paired, "stability": stability,
        "completion": completion, "versioned_summary": versioned_summary,
        "audit_counts": {
            "responses": int(len(calls)),
            "passed": int(calls["audit_pass"].fillna(False).astype(bool).sum()),
            "safety_violations": safety_violations,
            "model_drift": model_drift,
        },
    }


@st.cache_data(show_spinner=False)
def load_phase8_qualitative_examples() -> list[dict]:
    payload = _read_json("outputs/phase8/analysis/qualitative_examples.json")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Phase 8 qualitative examples are empty.")
    required = {"case_id", "sample", "model_type", "condition", "audit_pass"}
    if any(required - set(item) for item in payload):
        raise ValueError("Phase 8 qualitative example schema mismatch.")
    return payload


@st.cache_data(show_spinner=False)
def load_stress_results() -> dict[str, pd.DataFrame]:
    return {
        "historical": _read_csv(
            "outputs/phase3/stress/historical/historical_stress_summary.csv",
            ["scenario", "base_el", "stressed_el", "pd_multiplier", "lgd_multiplier"],
        ),
        "macro_satellite": _read_csv(
            "outputs/phase3/stress/stress_summary.csv",
            ["Scenario", "Base EL", "Stressed EL", "solution_status"],
        ),
    }


@st.cache_data(show_spinner=False)
def load_demo_feature_ranges() -> dict:
    payload = json.loads(FEATURE_RANGES_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "phase9_demo_feature_ranges_v1":
        raise ValueError("Unsupported Phase 9 feature-range contract.")
    if len(payload.get("numeric", {})) != 8 or len(payload.get("categorical", {})) != 4:
        raise ValueError("Phase 9 feature-range contract must contain all 12 Phase 4 features.")
    return payload


@st.cache_data(show_spinner=False)
def load_reproducibility() -> dict:
    return {
        "xgboost_freeze": _read_json("outputs/phase4/xgboost_freeze_manifest.json"),
        "ebm_freeze": _read_json("outputs/phase6/ebm_freeze_manifest.json"),
        "llm_freeze": _read_json("outputs/phase8/phase8_freeze_manifest.json"),
    }


def load_ebm_shape(feature: str) -> pd.DataFrame:
    allowed = {
        "original_interest_rate", "credit_score", "original_cltv", "original_dti",
        "original_ltv", "original_loan_term",
    }
    if feature not in allowed:
        raise ValueError("Unknown EBM feature.")
    return _read_csv(
        f"outputs/phase6/explainability/global/shape_{feature}.csv",
        ["feature_value", "score"],
    )
