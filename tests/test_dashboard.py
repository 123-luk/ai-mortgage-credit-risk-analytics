"""Phase 9 dashboard contracts, scoring parity, and Streamlit smoke tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from unittest.mock import patch

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src import dashboard_data
from src.dashboard_data import (
    load_case_outcomes, load_demo_feature_ranges, load_demo_manifest, load_ebm_shape,
    load_phase2_summary, load_phase3_validation, load_phase4_models, load_phase5_shap,
    load_phase6_ebm, load_phase7_case, load_phase7_cases, load_phase8_audit,
    load_phase8_qualitative_examples, load_reproducibility, load_stress_results,
    validate_demo_assets,
)
from src.dashboard_llm import validate_frozen_prompt_contract
from src.dashboard_scoring import (
    LIVE_UNAVAILABLE_MESSAGE, live_artifact_status, load_frozen_dashboard_models,
    score_live_case, validate_live_inputs,
)
from src.ebm import PRIMARY_EBM_FEATURES
from src.targets import PD_FEATURE_WHITELIST


PAGES = [
    "pages/01_credit_risk_backbone.py", "pages/02_model_validation.py",
    "pages/03_xgboost_shap.py", "pages/04_ebm.py",
    "pages/05_llm_explanation_audit.py", "pages/06_stress_testing.py",
    "pages/07_case_explorer.py", "pages/08_live_risk_analyzer.py",
]


DATA_LOADERS = [
    load_phase2_summary, load_phase3_validation, load_phase4_models, load_phase5_shap,
    load_phase6_ebm, load_phase7_cases, load_case_outcomes, load_phase8_audit,
    load_phase8_qualitative_examples, load_stress_results, load_reproducibility,
]


def _median_input():
    ranges = load_demo_feature_ranges()
    values = {feature: spec["median"] for feature, spec in ranges["numeric"].items()}
    values.update({feature: spec["default"] for feature, spec in ranges["categorical"].items()})
    frame, warnings = validate_live_inputs(values, ranges)
    assert not warnings
    return ranges, values, frame


def test_demo_manifest_is_complete_public_safe_and_hash_valid():
    manifest = load_demo_manifest()
    validation = validate_demo_assets(manifest)
    assert validation.ok, validation.message
    assert validation.checked == len(manifest["assets"])
    serialized = json.dumps(manifest).lower()
    for forbidden in ["data/raw", "data/processed", ".env", ".joblib", ".parquet", ".zip"]:
        assert forbidden not in serialized
    assert all(not Path(asset["path"]).is_absolute() for asset in manifest["assets"])


def test_public_data_layer_works_without_raw_processed_or_env(tmp_path, monkeypatch):
    """Build a minimal public mirror containing only manifest-declared demo assets."""
    manifest = load_demo_manifest()
    for asset in manifest["assets"]:
        source = PROJECT_ROOT / asset["path"]
        target = tmp_path / asset["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    manifest_target = tmp_path / "outputs" / "phase9" / "demo_asset_manifest.json"
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "outputs" / "phase9" / "demo_asset_manifest.json", manifest_target)

    assert not (tmp_path / "data" / "raw").exists()
    assert not (tmp_path / "data" / "processed").exists()
    assert not (tmp_path / ".env").exists()

    monkeypatch.setattr(dashboard_data, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(dashboard_data, "MANIFEST_PATH", manifest_target)
    monkeypatch.setattr(
        dashboard_data, "FEATURE_RANGES_PATH",
        tmp_path / "outputs" / "phase9" / "demo_feature_ranges.json",
    )
    for loader in [load_demo_manifest, load_demo_feature_ranges, *DATA_LOADERS]:
        loader.clear()
    mirrored = load_demo_manifest()
    assert validate_demo_assets(mirrored).ok
    for loader in DATA_LOADERS:
        assert loader() is not None
    for model_type in ["xgboost_shap", "ebm"]:
        assert load_phase7_case("Case A", model_type)["structured_output"]
    for feature in load_phase6_ebm()["importance"]["term"]:
        assert not load_ebm_shape(feature).empty


def test_malformed_public_csv_has_clear_schema_error(tmp_path, monkeypatch):
    bad = tmp_path / "outputs" / "phase2" / "pd" / "logistic_metrics.csv"
    bad.parent.mkdir(parents=True)
    bad.write_text("wrong_column\n1\n", encoding="utf-8")
    monkeypatch.setattr(dashboard_data, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="missing required columns"):
        dashboard_data._read_csv(
            "outputs/phase2/pd/logistic_metrics.csv", ["metric", "value"]
        )


def test_public_mode_survives_absent_local_artifacts(tmp_path):
    status = live_artifact_status(tmp_path)
    assert not status.available
    assert status.missing
    assert LIVE_UNAVAILABLE_MESSAGE == (
        "Live model artifacts are not available in this environment. "
        "The public demo remains fully available."
    )


def test_live_mode_requires_every_frozen_artifact_and_selection_manifest(tmp_path):
    release_status = live_artifact_status()
    if not release_status.available:
        assert any(path.endswith("xgboost_preprocessor.joblib") for path in release_status.missing)
        assert any(path.endswith("xgboost_calibrator.joblib") for path in release_status.missing)
        assert any(path.endswith("ebm_pd.joblib") for path in release_status.missing)
    incomplete = live_artifact_status(tmp_path)
    assert not incomplete.available
    assert "outputs\\phase5\\shap_feature_selection.json" in incomplete.missing or (
        "outputs/phase5/shap_feature_selection.json" in incomplete.missing
    )


def test_feature_ranges_warn_without_clipping():
    ranges, values, _ = _median_input()
    values["credit_score"] = ranges["numeric"]["credit_score"]["min"] - 1
    frame, warnings = validate_live_inputs(values, ranges)
    assert frame.loc[0, "credit_score"] == 299.0
    assert any("credit_score" in warning for warning in warnings)
    assert tuple(frame.columns) == tuple(PD_FEATURE_WHITELIST)


def test_live_predictions_match_frozen_scorers_and_ebm_additivity():
    if not live_artifact_status().available:
        with pytest.raises(FileNotFoundError, match="public demo remains fully available"):
            load_frozen_dashboard_models()
        return
    _, _, frame = _median_input()
    models = load_frozen_dashboard_models()
    result = score_live_case(frame, models)
    guarded = frame.copy()
    guarded["vintage_year"] = 2023
    xgb_raw, xgb_calibrated = models.xgb_scorer.score(guarded)
    ebm_guarded = frame[list(PRIMARY_EBM_FEATURES)].copy()
    ebm_guarded["vintage_year"] = 2023
    ebm_raw, ebm_calibrated = models.ebm_scorer.score(ebm_guarded)
    assert np.isclose(result["xgboost"]["raw_probability"], xgb_raw[0])
    assert np.isclose(result["xgboost"]["calibrated_pd"], xgb_calibrated[0])
    assert np.isclose(result["ebm"]["raw_probability"], ebm_raw[0])
    assert np.isclose(result["ebm"]["calibrated_pd"], ebm_calibrated[0])
    assert result["ebm"]["additivity_error"] < 1e-10
    assert result["xgboost"]["additivity_error"] < 1e-5
    assert np.isclose(result["ebm"]["raw_score"], result["ebm"]["reconstructed_raw_score"])


def test_frozen_v3_prompt_contract():
    contract = validate_frozen_prompt_contract()
    assert contract["valid"]
    assert contract["config"]["reasoning_effort"] == "none"
    assert contract["config"]["structured_output"] == "json_schema"
    assert contract["prompts"]["system"]["version"] == "system_grounded_v3"


def test_canonical_cases_and_phase8_audit_load_without_large_response_sets():
    for letter in "ABCDEF":
        case_id = f"Case {letter}"
        for model_type in ["xgboost_shap", "ebm"]:
            payload = load_phase7_case(case_id, model_type)
            assert payload["run_metadata"]["audit_pass"] is True
            assert payload["structured_output"]["case_id"] == case_id
    audit = load_phase8_audit()
    assert audit["completion"]["planned_calls"] == 384
    assert audit["completion"]["all_384_retained"] is True
    assert len(audit["primary"]) == 8
    assert audit["audit_counts"] == {
        "responses": 384, "passed": 384, "safety_violations": 0, "model_drift": 0,
    }


def test_app_source_has_explicit_llm_button_and_no_startup_provider_call():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    button_at = source.index('st.button("Generate grounded explanation with DeepSeek")')
    call_at = source.index("generate_deepseek_explanation(", button_at)
    assert call_at > button_at
    with patch("src.dashboard_llm.DeepSeekProvider") as provider:
        startup = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        assert not provider.called
    assert not startup.exception
    assert all("Generate grounded explanation" not in button.label for button in startup.button)


def test_widget_changes_do_not_call_provider():
    with patch("src.dashboard_llm.DeepSeekProvider") as provider:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        app.switch_page("pages/08_live_risk_analyzer.py").run(timeout=30)
        if not live_artifact_status().available:
            assert not app.number_input
            assert not app.exception
            assert not provider.called
            return
        assert app.number_input
        app.number_input[0].set_value(app.number_input[0].value + 1).run(timeout=30)
        assert not provider.called


def test_all_streamlit_pages_smoke_without_provider_calls():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
    assert not app.exception
    for page in PAGES:
        app.switch_page(page).run(timeout=30)
        assert not app.exception, page
        assert app.title, page


def test_dashboard_has_no_prohibited_decision_outputs():
    sources = [
        PROJECT_ROOT / "app.py", PROJECT_ROOT / "src" / "dashboard_components.py",
        PROJECT_ROOT / "docs" / "DASHBOARD_GUIDE.md",
    ]
    rendered_source = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    for phrase in ["Recommended Decision", "Approve", "Reject", "Accept", "Decline"]:
        assert re.search(rf"\b{re.escape(phrase)}\b", rendered_source, re.IGNORECASE) is None


def test_public_assets_expose_no_identifiers_credentials_or_absolute_paths():
    manifest = load_demo_manifest()
    forbidden = re.compile(
        r"loan_sequence_number|deepseek_api_key|[A-Za-z]:[\\/]", re.IGNORECASE
    )
    for asset in manifest["assets"]:
        path = PROJECT_ROOT / asset["path"]
        if path.suffix.lower() in {".csv", ".json", ".md", ".txt"}:
            assert forbidden.search(path.read_text(encoding="utf-8", errors="replace")) is None, asset["path"]


def test_dashboard_source_contains_no_local_absolute_path_or_secret_literal():
    paths = [PROJECT_ROOT / "app.py", PROJECT_ROOT / "docs" / "DASHBOARD_GUIDE.md"]
    paths.extend((PROJECT_ROOT / "src").glob("dashboard_*.py"))
    source = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    # A drive letter starts at a word boundary; the final s in https:// does not.
    assert re.search(r"\b[A-Za-z]:[\\/]", source) is None
    assert re.search(
        r"^\s*DEEPSEEK_API_KEY\s*=\s*['\"][^'\"]+", source, re.MULTILINE
    ) is None
