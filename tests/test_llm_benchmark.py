import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.llm_benchmark import (
    AuditRiskContext, BenchmarkAnalyst, FREE_SUMMARY, GROUNDED_SUMMARY,
    MockBenchmarkProvider, ModelDriftError, audit_benchmark_output,
    audit_explanation_json_schema, common_condition_payload, paired_contexts,
    serialized_audit_context,
)
from src.llm_metrics import (
    direction_agreement, direction_consistency, grounding_at_k, input_feature_grounding,
    jaccard, mean_pairwise_jaccard, mean_pairwise_rank_agreement, paired_bootstrap,
    rank_agreement, union_rank_vectors,
)
from src.llm_provider import LLMProvider, ProviderResult
from src.llm_schema import AttributionDriver, FormalAttribution, PredictionContext


ROOT = Path(__file__).resolve().parents[1]


def xgb_pair():
    inputs = {
        "credit_score": 620.0, "original_ltv": 90.0, "original_cltv": 95.0,
        "original_dti": None, "original_upb": 200000.0, "original_interest_rate": 5.0,
        "original_loan_term": 360.0, "mi_pct": 12.0, "loan_purpose": "P",
        "occupancy_status": "P", "channel": "R", "property_type": "SF",
    }
    formal = FormalAttribution(
        source="tree_shap",
        ranked_risk_drivers=[
            AttributionDriver(feature="credit_score", feature_value=620, contribution=0.8, rank=1, direction="risk_increasing"),
            AttributionDriver(feature="original_cltv", feature_value=95, contribution=0.4, rank=2, direction="risk_increasing"),
            AttributionDriver(feature="original_dti", feature_value=None, contribution=0.2, rank=3, direction="risk_increasing"),
        ],
        ranked_protective_factors=[
            AttributionDriver(feature="original_interest_rate", feature_value=5, contribution=-0.3, rank=1, direction="protective"),
            AttributionDriver(feature="original_upb", feature_value=200000, contribution=-0.1, rank=2, direction="protective"),
            AttributionDriver(feature="channel", feature_value="R", contribution=-0.05, rank=3, direction="protective"),
        ],
    )
    return paired_contexts(
        case_id="AUD-D001", sample="development", vintage_year=2012,
        model_type="xgboost", model_version="x" * 64,
        prediction=PredictionContext(
            raw_probability=0.02, calibrated_pd=0.005,
            explanation_target="raw_xgboost_margin", raw_score=-3.89, intercept=None,
        ), model_inputs=inputs, formal_attribution=formal,
    )


def ebm_pair():
    inputs = {
        "original_interest_rate": 5.0, "credit_score": 620.0, "original_cltv": 95.0,
        "original_dti": None, "original_ltv": 90.0, "original_loan_term": 360.0,
    }
    formal = FormalAttribution(
        source="ebm_native_terms",
        ranked_risk_drivers=[
            AttributionDriver(feature="credit_score", feature_value=620, contribution=0.8, rank=1, direction="risk_increasing"),
            AttributionDriver(feature="original_cltv", feature_value=95, contribution=0.4, rank=2, direction="risk_increasing"),
            AttributionDriver(feature="original_dti", feature_value=None, contribution=0.2, rank=3, direction="risk_increasing"),
        ],
        ranked_protective_factors=[
            AttributionDriver(feature="original_interest_rate", feature_value=5, contribution=-0.3, rank=1, direction="protective"),
            AttributionDriver(feature="original_ltv", feature_value=90, contribution=-0.1, rank=2, direction="protective"),
            AttributionDriver(feature="original_loan_term", feature_value=360, contribution=-0.05, rank=3, direction="protective"),
        ],
    )
    return paired_contexts(
        case_id="SYNTHETIC-FREE-EBM", sample="synthetic", vintage_year=None,
        model_type="ebm", model_version="e" * 64,
        prediction=PredictionContext(
            raw_probability=0.02, calibrated_pd=0.005,
            explanation_target="raw_ebm_logit", raw_score=-3.89, intercept=-4.0,
        ), model_inputs=inputs, formal_attribution=formal,
    )


def mock_payload(context: AuditRiskContext) -> dict:
    provider = MockBenchmarkProvider()
    result = provider.generate_structured("", context.model_dump(mode="json", exclude_none=True), {})
    return json.loads(result.content)


def test_free_context_contains_no_formal_attribution_tokens():
    free, _ = xgb_pair()
    text = serialized_audit_context(free).lower()
    for token in ["formal_attribution", "tree_shap", "ebm_native_terms", "contribution"]:
        assert token not in text


def test_grounded_context_contains_correct_reference_source():
    _, grounded = xgb_pair()
    payload = json.loads(serialized_audit_context(grounded))
    assert payload["formal_attribution"]["source"] == "tree_shap"
    _, ebm = ebm_pair()
    assert ebm.formal_attribution.source == "ebm_native_terms"


def test_free_and_grounded_common_inputs_are_identical():
    free, grounded = xgb_pair()
    assert common_condition_payload(free) == common_condition_payload(grounded)
    assert free.model_inputs == grounded.model_inputs
    assert free.prediction.calibrated_pd == grounded.prediction.calibrated_pd


@pytest.mark.parametrize("k,expected", [(1, 1.0), (3, 2 / 3)])
def test_grounding_at_k(k, expected):
    assert grounding_at_k(["a", "x", "b"], ["a", "b", "c"], k) == pytest.approx(expected)


def test_missing_rank_rule_and_rank_statistics():
    left, right, union = union_rank_vectors(["a", "b", "c"], ["a", "c", "d"], 3)
    assert union == ("a", "b", "c", "d")
    assert left.tolist() == [1, 2, 3, 4]
    assert right.tolist() == [1, 4, 2, 3]
    rho, tau = rank_agreement(["a", "b", "c"], ["a", "c", "d"], 3)
    assert np.isfinite(rho) and np.isfinite(tau)


def test_direction_agreement_excludes_neutral_contributions():
    rate, agreed, denominator, neutral = direction_agreement(
        {"a": "risk_increasing", "b": "protective", "c": "protective"},
        {"a": 0.2, "b": -0.1, "c": 1e-10}, 1e-8,
    )
    assert (rate, agreed, denominator, neutral) == (1.0, 2, 2, ("c",))


def test_unsupported_input_feature_is_separate_from_attribution_misalignment():
    rate, count = input_feature_grounding(["original_ltv"], ["original_ltv", "credit_score"])
    assert (rate, count) == (1.0, 0)
    assert grounding_at_k(["original_ltv"], ["credit_score"], 1) == 0.0
    _, unsupported = input_feature_grounding(["income"], ["original_ltv", "credit_score"])
    assert unsupported == 1


def test_benchmark_audit_detects_unsupported_feature_without_calling_it_misalignment():
    free, _ = xgb_pair()
    payload = mock_payload(free)
    payload["risk_drivers"][0]["feature"] = "income"
    audit, explanation = audit_benchmark_output(free, json.dumps(payload), 1e-8)
    assert explanation is not None
    assert audit.unsupported_feature_count == 1
    assert audit.input_features_grounded is False


def test_shared_schema_and_condition_specific_safe_summary():
    free, grounded = xgb_pair()
    free_payload, grounded_payload = mock_payload(free), mock_payload(grounded)
    assert free_payload["risk_summary"] == FREE_SUMMARY
    assert grounded_payload["risk_summary"] == GROUNDED_SUMMARY
    schema = audit_explanation_json_schema()
    assert schema["title"] == "AuditRiskExplanation"


def test_stability_jaccard_rank_and_direction_metrics():
    runs = [["a", "b", "c"], ["a", "b", "d"], ["a", "b", "c"]]
    assert jaccard(runs[0], runs[2]) == 1.0
    assert mean_pairwise_jaccard(runs) == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    rho, tau = mean_pairwise_rank_agreement(runs)
    assert np.isfinite(rho) and np.isfinite(tau)
    consistency = direction_consistency([
        {"a": "risk_increasing"}, {"a": "risk_increasing"}, {"a": "protective"},
    ])
    assert consistency == pytest.approx(2 / 3)


def test_paired_bootstrap_is_deterministic_and_paired():
    free = [0.0, 0.2, 0.4, 0.6]
    grounded = [0.5, 0.7, 0.9, 1.0]
    first = paired_bootstrap(free, grounded, resamples=5000, seed=42)
    second = paired_bootstrap(free, grounded, resamples=5000, seed=42)
    assert first == second
    assert first["paired_n"] == 4
    assert first["mean_difference"] == pytest.approx(0.475)


class DriftProvider(LLMProvider):
    def generate_structured(self, system_prompt, user_context, output_schema):
        payload = mock_payload(AuditRiskContext.model_validate(user_context))
        return ProviderResult(json.dumps(payload), "mock", "deepseek-v4-flash", "changed-model")


def test_model_drift_gate_stops_benchmark():
    free, _ = xgb_pair()
    runner = BenchmarkAnalyst(
        DriftProvider(), max_retries=0, numeric_tolerance=1e-8, expected_model="deepseek-v4-flash"
    )
    with pytest.raises(ModelDriftError, match="Returned model changed"):
        runner.run(free, "system", "model")


def test_mock_benchmark_success_and_retry_limit():
    free, _ = xgb_pair()
    success = BenchmarkAnalyst(
        MockBenchmarkProvider(), max_retries=2, numeric_tolerance=1e-8, expected_model="mock-phase8"
    ).run(free, "system", "model")
    assert success.success is True
    malformed_provider = MockBenchmarkProvider("malformed_json")
    failed = BenchmarkAnalyst(
        malformed_provider, max_retries=2, numeric_tolerance=1e-8, expected_model="mock-phase8"
    ).run(free, "system", "model")
    assert failed.success is False
    assert malformed_provider.calls == 3


def test_free_prompts_are_v1_and_do_not_claim_internal_attribution():
    for name in ["system_free_v1.md", "xgboost_free_v1.md", "ebm_free_v1.md"]:
        text = (ROOT / "prompts" / name).read_text(encoding="utf-8").lower()
        assert "tree_shap" not in text
        assert "shap" not in text
        assert "ebm_native_terms" not in text
        assert "contribution" not in text
        assert "reasoning" not in text


def test_grounded_serialization_preserves_explicit_missing_attribution_value():
    _, grounded = xgb_pair()
    driver = grounded.formal_attribution.ranked_risk_drivers[0]
    grounded.model_inputs[driver.feature] = None
    driver.feature_value = None
    serialized = serialized_audit_context(grounded)
    restored = AuditRiskContext.model_validate_json(serialized)
    assert restored.formal_attribution.ranked_risk_drivers[0].feature_value is None


def test_phase8_pytest_file_has_no_live_client_instantiation():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    called_names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "OpenAI" not in called_names
