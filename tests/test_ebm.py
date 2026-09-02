import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.attribution import validate_attribution_record
from src.ebm import (
    LEGAL_INTERACTION_PAIRS,
    MISSING_POLICY,
    PHASE5_SELECTION_SHA256,
    PRIMARY_EBM_FEATURES,
    FrozenEBMScorer,
    assert_development_ebm_frame,
    assert_primary_ebm_feature_contract,
    assert_spec_hash,
    build_ebm,
    native_missing_audit,
    reconstruct_raw_score,
    temporal_split,
    validate_interactions,
    validate_search_config,
    verify_phase5_selection,
)


ROOT = Path(__file__).resolve().parents[1]


def frame(years):
    n = len(years)
    rng = np.random.default_rng(42)
    result = pd.DataFrame({
        "vintage_year": years,
        "observation_complete_12m": True,
        "pd_target_eligible": True,
        "default_12m": ([0, 1] * ((n + 1) // 2))[:n],
        "original_interest_rate": np.linspace(3.0, 8.0, n),
        "credit_score": np.linspace(580, 800, n),
        "original_cltv": np.linspace(60, 120, n),
        "original_dti": rng.normal(35, 8, n),
        "original_ltv": np.linspace(55, 115, n),
        "original_loan_term": ([180, 360] * ((n + 1) // 2))[:n],
    })
    return result


def tiny_config():
    config = json.loads((ROOT / "config" / "ebm_search.json").read_text(encoding="utf-8"))
    config["n_jobs"] = 1
    config["common_parameters"].update({
        "validation_size": 0,
        "early_stopping_rounds": 0,
        "max_rounds": 30,
        "smoothing_rounds": 0,
    })
    config["candidates"] = [{
        "candidate_id": "test", "max_bins": 16, "max_leaves": 2,
        "learning_rate": 0.05, "min_samples_leaf": 2, "outer_bags": 1,
        "smoothing_rounds": 0,
    }]
    return config


def fitted_tiny_model():
    data = frame(list(range(2006, 2020)) * 4)
    model = build_ebm(tiny_config()["candidates"][0], tiny_config())
    return model.fit(data[list(PRIMARY_EBM_FEATURES)], data["default_12m"]), data


def test_phase5_selection_hash_and_exact_feature_set():
    path = ROOT / "outputs" / "phase5" / "shap_feature_selection.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PHASE5_SELECTION_SHA256
    manifest = verify_phase5_selection(path)
    assert tuple(manifest["selected_original_features"]) == PRIMARY_EBM_FEATURES


def test_primary_ebm_accepts_exactly_six_features():
    assert_primary_ebm_feature_contract(PRIMARY_EBM_FEATURES)
    with pytest.raises(ValueError, match="exact ordered"):
        assert_primary_ebm_feature_contract(PRIMARY_EBM_FEATURES[:-1])


def test_excluded_feature_is_rejected():
    with pytest.raises(ValueError, match="excluded"):
        assert_primary_ebm_feature_contract([*PRIMARY_EBM_FEATURES[:-1], "original_upb"])


def test_temporal_folds_match_phase4_and_never_train_on_forward():
    ebm_config = json.loads((ROOT / "config" / "ebm_search.json").read_text(encoding="utf-8"))
    xgb_config = json.loads((ROOT / "config" / "xgboost_search.json").read_text(encoding="utf-8"))
    assert ebm_config["temporal_folds"] == xgb_config["temporal_folds"]
    data = frame(list(range(2006, 2020)))
    train, validation = temporal_split(data, ebm_config["temporal_folds"][-1])
    assert train["vintage_year"].max() == 2017
    assert validation["vintage_year"].min() == 2018


def test_forward_years_are_rejected_from_fit_frame():
    with pytest.raises(ValueError, match="vintage contract"):
        assert_development_ebm_frame(frame([2019, 2020]))


def test_missing_dti_uses_native_separate_bin_without_row_deletion():
    data = frame([2006, 2007, 2008])
    data.loc[1, "original_dti"] = np.nan
    audit = native_missing_audit(data)
    assert audit["policy"] == MISSING_POLICY
    assert audit["missing_counts"]["original_dti"] == 1
    assert audit["rows_deleted_for_missing"] == 0
    assert audit["forward_statistics_used"] is False


def test_interactions_are_ranked_phase5_prefixes_and_limited_to_two():
    assert validate_interactions(LEGAL_INTERACTION_PAIRS[:2]) == LEGAL_INTERACTION_PAIRS[:2]
    with pytest.raises(ValueError, match="at most two"):
        validate_interactions(LEGAL_INTERACTION_PAIRS[:3])
    with pytest.raises(ValueError, match="ranked prefix"):
        validate_interactions([LEGAL_INTERACTION_PAIRS[1]])
    with pytest.raises(ValueError, match="not supported"):
        validate_interactions([("credit_score", "original_upb")])


def test_primary_ebm_m_has_zero_interactions():
    config = json.loads((ROOT / "config" / "ebm_search.json").read_text(encoding="utf-8"))
    validate_search_config(config)
    assert config["common_parameters"]["interactions"] == 0
    with pytest.raises(ValueError, match="zero interactions"):
        validate_interactions(LEGAL_INTERACTION_PAIRS[:1], primary=True)


def test_final_spec_is_immutable_after_freeze(tmp_path):
    spec = tmp_path / "ebm_spec.json"
    spec.write_text('{"frozen":true}', encoding="utf-8")
    expected = hashlib.sha256(spec.read_bytes()).hexdigest()
    assert_spec_hash(spec, expected)
    spec.write_text('{"frozen":false}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        assert_spec_hash(spec, expected)


def test_ebm_local_terms_reconstruct_raw_score():
    model, data = fitted_tiny_model()
    _, _, reconstructed, raw, error = reconstruct_raw_score(model, data.iloc[:8])
    np.testing.assert_allclose(reconstructed, raw, atol=1e-10, rtol=0)
    assert error <= 1e-10


def test_calibrated_probability_is_not_an_additive_target():
    record = {
        "model_type": "ebm", "model_version": "hash", "calibrated_pd": 0.02,
        "raw_pd": 0.03, "raw_logit": -3.0, "intercept": -3.2,
        "feature_contributions": [{
            "term": "credit_score", "value": 620, "contribution": 0.2,
            "direction": "risk_increasing",
        }],
        "interaction_contributions": [], "top_risk_drivers": [], "protective_factors": [],
        "explanation_target": "raw_ebm_logit",
        "calibrated_pd_contributions": [0.01],
    }
    with pytest.raises(ValueError, match="must not be labelled"):
        validate_attribution_record(record)


def test_ebm_attribution_schema_is_supported():
    record = {
        "model_type": "ebm", "model_version": "hash", "calibrated_pd": 0.02,
        "raw_pd": 0.03, "raw_logit": -3.0, "intercept": -3.2,
        "feature_contributions": [{
            "term": "credit_score", "value": 620, "contribution": 0.2,
            "direction": "risk_increasing",
        }],
        "interaction_contributions": [], "top_risk_drivers": [], "protective_factors": [],
        "explanation_target": "raw_ebm_logit",
    }
    assert validate_attribution_record(record)["model_type"] == "ebm"


def test_forward_scorer_has_no_fit_and_rejects_development_years():
    scorer = FrozenEBMScorer(None, None, "none")
    assert not hasattr(scorer, "fit")
    with pytest.raises(ValueError, match="only 2020-2023"):
        scorer.score(frame([2019]))
    source = (ROOT / "tools" / "run_phase6_forward.py").read_text(encoding="utf-8")
    assert ".fit(" not in source


def test_frozen_manifest_sidecar_matches_and_precedes_forward_contract():
    manifest = ROOT / "outputs" / "phase6" / "ebm_freeze_manifest.json"
    sidecar = ROOT / "outputs" / "phase6" / "ebm_freeze_manifest.sha256"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == sidecar.read_text().split()[0]
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["forward_scoring_policy"].startswith("Only after this freeze")
    assert payload["feature_contract"] == list(PRIMARY_EBM_FEATURES)


def test_small_ebm_predictions_are_deterministic():
    first, data = fitted_tiny_model()
    second = build_ebm(tiny_config()["candidates"][0], tiny_config()).fit(
        data[list(PRIMARY_EBM_FEATURES)], data["default_12m"]
    )
    np.testing.assert_array_equal(
        first.predict_proba(data[list(PRIMARY_EBM_FEATURES)]),
        second.predict_proba(data[list(PRIMARY_EBM_FEATURES)]),
    )


def test_phase6_modules_do_not_import_llm_or_api_frameworks():
    paths = [
        ROOT / "src" / "ebm.py", ROOT / "src" / "attribution.py",
        ROOT / "tools" / "run_phase6_development.py", ROOT / "tools" / "run_phase6_forward.py",
    ]
    prohibited = {"openai", "anthropic", "langchain", "streamlit", "transformers", "torch"}
    imported = set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0].lower() for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0].lower())
    assert not imported & prohibited
