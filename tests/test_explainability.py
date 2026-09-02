import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
from xgboost import DMatrix, XGBClassifier

from src.attribution import validate_attribution_record
from src.challenger import build_xgboost_preprocessor, validate_temporal_folds
from src.explainability import (
    ADDITIVITY_TOLERANCE,
    assert_tree_shap_additivity,
    grouped_global_importance,
    grouped_local_shap,
    require_frozen_selection_for_forward,
    select_original_features,
    transformed_feature_mapping,
    verify_source_artifacts,
    write_frozen_selection,
)
from src.targets import PD_CATEGORICAL_FEATURES, PD_FEATURE_WHITELIST, PD_NUMERIC_FEATURES


ROOT = Path(__file__).resolve().parents[1]


def example_frame(rows=40):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({feature: rng.normal(size=rows) for feature in PD_NUMERIC_FEATURES})
    categories = {
        "loan_purpose": ["P", "C", "N"],
        "occupancy_status": ["P", "I", "S"],
        "channel": ["R", "B", "C", "T"],
        "property_type": ["SF", "CO", "PU"],
    }
    for feature in PD_CATEGORICAL_FEATURES:
        values = categories[feature]
        frame[feature] = [values[index % len(values)] for index in range(rows)]
    return frame[list(PD_FEATURE_WHITELIST)]


def importance_table(values=None):
    if values is None:
        values = np.arange(12, 0, -1, dtype=float)
    return pd.DataFrame({"original_feature": PD_FEATURE_WHITELIST, "mean_abs_shap": values})


def valid_attribution():
    return {
        "model_version": "hash",
        "calibrated_pd": 0.02,
        "raw_model_probability": 0.25,
        "raw_model_margin": -1.1,
        "risk_grade": "not_assigned_phase5",
        "top_risk_drivers": [{"feature": "credit_score", "value": 600, "shap_value": 0.4, "direction": "risk_increasing"}],
        "protective_factors": [{"feature": "original_dti", "value": 20, "shap_value": -0.2, "direction": "protective"}],
        "explanation_target": "raw_xgboost_margin",
    }


def test_source_xgboost_artifact_hashes_match_manifest_or_are_publicly_absent():
    freeze_path = ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    missing = [item["path"] for item in freeze["artifacts"].values() if not (ROOT / item["path"]).exists()]
    if missing:
        assert all(Path(path).parts[:3] == ("data", "processed", "model_artifacts") for path in missing)
        return
    record = verify_source_artifacts(ROOT, freeze, "phase4", shap.__version__)
    assert record["verified"] is True
    assert record["hashes"]["model"] == freeze["artifacts"]["xgboost_model"]["sha256"]


def test_tree_shap_additivity_on_raw_margin():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(int)
    model = XGBClassifier(n_estimators=8, max_depth=2, learning_rate=0.1, random_state=42, n_jobs=1).fit(X, y)
    explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(X[:20], check_additivity=True)
    margins = model.get_booster().predict(DMatrix(X[:20]), output_margin=True)
    assert assert_tree_shap_additivity(explainer.expected_value, values, margins) < ADDITIVITY_TOLERANCE


def test_every_transformed_feature_maps_exactly_once():
    preprocessor = build_xgboost_preprocessor().fit(example_frame())
    mapping = transformed_feature_mapping(preprocessor)
    assert len(mapping) == len(preprocessor.get_feature_names_out())
    assert mapping["transformed_feature"].is_unique
    assert mapping["transformed_position"].is_unique
    assert set(mapping["original_feature"]) == set(PD_FEATURE_WHITELIST)


def test_numeric_feature_mapping_is_exact():
    preprocessor = build_xgboost_preprocessor().fit(example_frame())
    mapping = transformed_feature_mapping(preprocessor)
    numeric = mapping[mapping["mapping_type"].eq("numeric")]
    assert tuple(numeric["original_feature"]) == tuple(PD_NUMERIC_FEATURES)
    assert numeric.groupby("original_feature").size().eq(1).all()


def test_grouped_local_shap_equals_dummy_sum():
    preprocessor = build_xgboost_preprocessor().fit(example_frame())
    mapping = transformed_feature_mapping(preprocessor)
    values = np.arange(3 * len(mapping), dtype=float).reshape(3, len(mapping))
    grouped = grouped_local_shap(values, mapping)
    for index, feature in enumerate(PD_FEATURE_WHITELIST):
        positions = mapping.loc[mapping["original_feature"].eq(feature), "transformed_position"]
        assert np.allclose(grouped[:, index], values[:, positions].sum(axis=1))


def test_grouped_global_importance_is_sum_of_dummy_mean_abs():
    preprocessor = build_xgboost_preprocessor().fit(example_frame())
    mapping = transformed_feature_mapping(preprocessor)
    rng = np.random.default_rng(42)
    values = rng.normal(size=(17, len(mapping)))
    grouped = grouped_global_importance(values, mapping).set_index("original_feature")
    for feature in PD_FEATURE_WHITELIST:
        positions = mapping.loc[mapping["original_feature"].eq(feature), "transformed_position"]
        expected = np.mean(np.abs(values[:, positions]), axis=0).sum()
        assert grouped.loc[feature, "mean_abs_shap"] == pytest.approx(expected)


def test_selector_rejects_forward_years():
    with pytest.raises(ValueError, match="2006-2019"):
        select_original_features(importance_table(), [2019, 2020])


def test_temporal_shap_fold_boundaries_are_expanding_and_nonleaking():
    config = json.loads((ROOT / "config" / "xgboost_search.json").read_text(encoding="utf-8"))
    validate_temporal_folds(config["temporal_folds"])
    assert [(fold["train_end"], fold["validation_start"]) for fold in config["temporal_folds"]] == [
        (2011, 2012), (2013, 2014), (2015, 2016), (2017, 2018)
    ]


def test_selection_is_deterministic():
    first, selected_first = select_original_features(importance_table(), range(2006, 2020))
    second, selected_second = select_original_features(importance_table(), range(2006, 2020))
    pd.testing.assert_frame_equal(first, second)
    assert selected_first == selected_second


def test_ninety_percent_cumulative_rule_selects_smallest_k():
    values = np.array([40, 25, 15, 10, 5, 2, 1, 0.8, 0.6, 0.4, 0.1, 0.1])
    ranked, selected = select_original_features(importance_table(values), range(2006, 2020))
    k = len(selected)
    assert ranked.loc[k - 1, "cumulative_share"] >= 0.90
    assert k == 5 or ranked.loc[k - 2, "cumulative_share"] < 0.90


def test_minimum_five_features_is_enforced():
    values = np.array([1000, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    _, selected = select_original_features(importance_table(values), range(2006, 2020))
    assert len(selected) == 5


def test_maximum_ten_features_is_enforced():
    ranked, selected = select_original_features(importance_table(np.ones(12)), range(2006, 2020))
    assert len(selected) == 10
    assert ranked.loc[ranked["selected"], "cumulative_share"].iloc[-1] < 0.90


def test_forward_shap_requires_selection_freeze(tmp_path):
    missing = tmp_path / "selection.json"
    with pytest.raises(RuntimeError, match="prohibited"):
        require_frozen_selection_for_forward(missing, [2020, 2021])


def test_forward_shap_cannot_modify_frozen_selection(tmp_path):
    path = tmp_path / "selection.json"
    original = {"selected_original_features": ["credit_score"]}
    original_hash = write_frozen_selection(path, original)
    with pytest.raises(RuntimeError, match="cannot be modified"):
        write_frozen_selection(path, {"selected_original_features": ["original_ltv"]})
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hash
    assert require_frozen_selection_for_forward(path, [2020, 2023]) == original_hash


def test_local_explanations_are_anonymized_development_oof_cases():
    local_dir = ROOT / "outputs" / "phase5" / "local"
    payloads = [json.loads((local_dir / f"case_{letter}.json").read_text(encoding="utf-8")) for letter in "abcdef"]
    assert {payload["case_id"] for payload in payloads} == {f"Case {letter.upper()}" for letter in "abcdef"}
    assert all(payload["source"] == "development_temporal_oof_validation" for payload in payloads)
    assert all(2012 <= payload["vintage_year"] <= 2019 for payload in payloads)
    assert all("loan_sequence_number" not in payload and "loan_sequence_number" not in payload["raw_features"] for payload in payloads)


def test_calibrated_pd_is_not_labelled_as_shap_decomposed():
    record = valid_attribution()
    record["calibrated_pd_shap_values"] = [0.1]
    with pytest.raises(ValueError, match="must not be labelled"):
        validate_attribution_record(record)


def test_attribution_schema_validation_accepts_raw_margin_record():
    validated = validate_attribution_record(valid_attribution())
    assert validated["explanation_target"] == "raw_xgboost_margin"
    assert validated is not valid_attribution()


def test_phase5_modules_have_no_ebm_or_external_model_api_imports():
    paths = [
        ROOT / "src" / "explainability.py", ROOT / "src" / "attribution.py",
        ROOT / "tools" / "run_phase5_integrity.py", ROOT / "tools" / "run_phase5_development.py",
        ROOT / "tools" / "run_phase5_forward.py",
    ]
    prohibited = {"interpret", "interpretml", "openai", "anthropic", "langchain", "streamlit"}
    imported = set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0].lower() for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0].lower())
    assert not (imported & prohibited)


def test_frozen_selection_manifest_precedes_forward_and_excludes_forward_data():
    selection_path = ROOT / "outputs" / "phase5" / "shap_feature_selection.json"
    forward_path = ROOT / "outputs" / "phase5" / "forward" / "forward_shap_run.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    forward = json.loads(forward_path.read_text(encoding="utf-8"))
    assert selection["selection_rule"]["forward_years_excluded"] == [2020, 2021, 2022, 2023]
    assert forward["forward_used_for_selection"] is False
    assert forward["selection_manifest_sha256_before"] == forward["selection_manifest_sha256_after"]
    assert selection["selected_original_features"] == forward["selected_features"]
