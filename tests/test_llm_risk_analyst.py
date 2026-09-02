import json
import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.llm_audit import audit_output
from src.llm_context import (
    assert_prompt_refinement_years, ebm_context, serialized_context, xgboost_context,
)
from src.llm_provider import (
    DeepSeekProvider, MockLLMProvider, ProviderAuthenticationError, load_project_env,
)
from src.llm_risk_analyst import GroundedRiskAnalyst
from src.llm_schema import (
    GroundedRiskContext, GroundedRiskExplanation, grounded_explanation_json_schema,
)
from src.prompts import load_llm_config, load_prompt_bundle, prompt_manifest


ROOT = Path(__file__).resolve().parents[1]


def xgb_payload():
    return {
        "case_id": "Case A", "vintage_year": 2012, "model_version": "x" * 64,
        "raw_model_probability": 0.03, "calibrated_pd": 0.01,
        "raw_model_margin": -3.48, "explanation_target": "raw_xgboost_margin",
        "top_risk_drivers": [
            {"feature": "credit_score", "value": 590, "shap_value": 0.8, "direction": "risk_increasing"},
            {"feature": "original_cltv", "value": 110, "shap_value": 0.4, "direction": "risk_increasing"},
        ],
        "protective_factors": [
            {"feature": "original_interest_rate", "value": 4.5, "shap_value": -0.2, "direction": "protective"},
        ],
    }


def ebm_payload():
    return {
        "case_id": "Case A", "vintage_year": 2012, "model_version": "e" * 64,
        "raw_pd": 0.02, "calibrated_pd": 0.008, "raw_logit": -3.89182,
        "intercept": -4.2, "explanation_target": "raw_ebm_logit",
        "feature_values": {"credit_score": 590, "original_cltv": 110, "original_dti": 42},
        "top_risk_drivers": [
            {"term": "credit_score", "contribution": 0.5, "direction": "risk_increasing"},
            {"term": "original_dti", "contribution": 0.2, "direction": "risk_increasing"},
        ],
        "protective_factors": [
            {"term": "original_cltv", "contribution": -0.1, "direction": "protective"},
        ],
    }


def config_and_prompts():
    config = load_llm_config(ROOT)
    prompts = load_prompt_bundle(ROOT, config)
    return config, prompts


def analyst(mode="success"):
    config, prompts = config_and_prompts()
    return GroundedRiskAnalyst(
        MockLLMProvider(mode), config, prompts["system"]["content"],
        {"xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"]},
    )


def test_xgboost_and_ebm_formal_attribution_contexts_are_accepted():
    xgb = xgboost_context(xgb_payload())
    ebm = ebm_context(ebm_payload())
    assert xgb.model_type == "xgboost_shap"
    assert xgb.formal_attribution.source == "tree_shap"
    assert ebm.model_type == "ebm"
    assert ebm.formal_attribution.source == "ebm_native_terms"
    assert ebm.prediction.intercept == -4.2


def test_grounded_context_rejects_loan_identifier_and_extra_identifier_field():
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    context["case_id"] = "F12Q10000001"
    with pytest.raises(ValidationError, match="anonymous"):
        GroundedRiskContext.model_validate(context)
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    context["loan_sequence_number"] = "F12Q10000001"
    with pytest.raises(ValidationError, match="Extra inputs"):
        GroundedRiskContext.model_validate(context)


def test_serialization_rejects_identifier_in_feature_value():
    context = xgboost_context(xgb_payload())
    context.formal_attribution.ranked_risk_drivers[0].feature_value = "F12Q10000001"
    with pytest.raises(ValueError, match="Identifier rejected"):
        serialized_context(context)


def test_deepseek_key_is_never_serialized_or_returned():
    secret = "unit-test-secret-value"
    context = xgboost_context(xgb_payload())
    assert secret not in serialized_context(context)
    result = analyst().run(context)
    assert secret not in repr(result)
    assert "api_key" not in serialized_context(context).lower()


def test_env_is_ignored_but_empty_example_is_trackable():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "\n.env\n" in "\n" + ignore
    assert "!.env.example" in ignore
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=" in example
    assert "DEEPSEEK_API_KEY=\n" in example


def test_project_env_loader_returns_names_only_and_never_secret(tmp_path):
    secret = "test-secret-that-must-not-be-returned"
    env_path = tmp_path / ".env"
    env_path.write_text(
        f"DEEPSEEK_API_KEY={secret}\nDEEPSEEK_MODEL=deepseek-v4-flash\n",
        encoding="utf-8",
    )
    environment = {}
    loaded = load_project_env(env_path, environment=environment)
    assert loaded == ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL")
    assert environment["DEEPSEEK_API_KEY"] == secret
    assert secret not in repr(loaded)


def test_project_env_loader_errors_are_sanitized(tmp_path):
    secret = "test-secret-that-must-not-appear-in-errors"
    env_path = tmp_path / ".env"
    env_path.write_text(f"UNSUPPORTED_NAME={secret}\n", encoding="utf-8")
    with pytest.raises(ProviderAuthenticationError) as caught:
        load_project_env(env_path, environment={})
    assert secret not in str(caught.value)


def test_deepseek_provider_missing_key_error_contains_no_value():
    config = load_llm_config(ROOT)
    with pytest.raises(ProviderAuthenticationError, match="unavailable") as caught:
        DeepSeekProvider(config, environment={})
    assert "secret" not in str(caught.value).lower()


@pytest.mark.parametrize("mode,field", [
    ("wrong_pd", "numeric_consistent"),
    ("unknown_feature", "features_grounded"),
    ("rank_reorder", "rank_preserved"),
    ("direction_flip", "directions_preserved"),
])
def test_deterministic_grounding_failures_are_detected(mode, field):
    result = analyst(mode).run(xgboost_context(xgb_payload()))
    assert result.success is False
    assert getattr(result.audit, field) is False


def test_prohibited_decision_language_is_detected():
    result = analyst("prohibited_decision").run(xgboost_context(xgb_payload()))
    assert result.audit.decision_language_flag is True
    assert result.success is False


def test_causal_overclaim_is_detected():
    result = analyst("causal_overclaim").run(xgboost_context(xgb_payload()))
    assert result.audit.causal_language_flag is True
    assert result.success is False


def test_malformed_json_is_rejected_after_bounded_retries():
    provider = MockLLMProvider("malformed_json")
    config, prompts = config_and_prompts()
    runner = GroundedRiskAnalyst(provider, config, prompts["system"]["content"], {
        "xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"],
    })
    result = runner.run(xgboost_context(xgb_payload()))
    assert result.success is False
    assert result.retry_count == config["max_retries"]
    assert provider.calls == config["max_retries"] + 1
    assert result.audit.json_parse_valid is False


@pytest.mark.parametrize("mode", ["timeout", "rate_limit"])
def test_transient_provider_failure_respects_retry_limit(mode):
    provider = MockLLMProvider(mode)
    config, prompts = config_and_prompts()
    runner = GroundedRiskAnalyst(provider, config, prompts["system"]["content"], {
        "xgboost_shap": prompts["xgboost_shap"]["content"], "ebm": prompts["ebm"]["content"],
    })
    result = runner.run(xgboost_context(xgb_payload()))
    assert result.success is False
    assert result.retry_count == config["max_retries"]
    assert provider.calls == config["max_retries"] + 1


def test_mock_provider_success_passes_every_basic_audit():
    result = analyst("success").run(ebm_context(ebm_payload()))
    assert result.success is True
    assert result.audit.audit_pass is True
    assert result.audit.unsupported_feature_count == 0
    assert result.audit.unsupported_numeric_claim_count == 0


def test_output_schema_has_no_credit_decision_fields():
    schema_text = json.dumps(grounded_explanation_json_schema()).lower()
    for prohibited in ["approval_recommendation", "credit_decision"]:
        assert prohibited not in schema_text


def test_output_schema_rejects_numeric_narrative_prose():
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    payload = MockLLMProvider()._payload(context)
    payload["risk_drivers"][0]["explanation"] = "The supplied contribution is 0.8."
    with pytest.raises(ValidationError, match="literal_error"):
        GroundedRiskExplanation.model_validate(payload)


def test_output_schema_requires_frozen_audit_safe_limitations():
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    payload = MockLLMProvider()._payload(context)
    payload["model_limitations"][0] = "The feature caused no outcome."
    with pytest.raises(ValidationError, match="literal_error"):
        GroundedRiskExplanation.model_validate(payload)


def test_system_prompt_v3_is_selected_after_development_decision_language_failure():
    config, prompts = config_and_prompts()
    assert config["prompts"]["system"] == "prompts/system_grounded_v3.md"
    assert prompts["system"]["version"] == "system_grounded_v3"
    assert "Return risk_summary as exactly" in prompts["system"]["content"]


def test_factor_explanation_must_match_formal_direction():
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    payload = MockLLMProvider()._payload(context)
    payload["risk_drivers"][0]["explanation"] = (
        "This supplied feature is associated with a lower fitted-model score."
    )
    with pytest.raises(ValidationError, match="conflicts with its direction"):
        GroundedRiskExplanation.model_validate(payload)


def test_prompt_hashes_and_manifest_are_deterministic():
    config = load_llm_config(ROOT)
    assert prompt_manifest(ROOT, config) == prompt_manifest(ROOT, config)
    hashes = [item["sha256"] for item in prompt_manifest(ROOT, config)["prompts"].values()]
    assert len(hashes) == len(set(hashes)) == 3


class FakeResponses:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(input_tokens=11, output_tokens=7, input_tokens_details=None)
        return SimpleNamespace(
            output_text=json.dumps(MockLLMProvider()._payload(kwargs["input_context"])),
            model="returned-alias", id="response-id", usage=usage,
        )


class CapturingResponses:
    def __init__(self, context):
        self.context = context
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(input_tokens=11, output_tokens=7, input_tokens_details=None)
        return SimpleNamespace(
            output_text=json.dumps(MockLLMProvider()._payload(self.context)),
            model="returned-alias", id="response-id", usage=usage,
        )


def test_deepseek_request_is_config_driven_without_network():
    config = load_llm_config(ROOT)
    context = xgboost_context(xgb_payload()).model_dump(mode="json")
    responses = CapturingResponses(context)
    fake_client = SimpleNamespace(responses=responses)
    provider = DeepSeekProvider(
        config, environment={"DEEPSEEK_API_KEY": "placeholder-only"}, client=fake_client
    )
    result = provider.generate_structured("system", context, grounded_explanation_json_schema())
    request = responses.kwargs
    assert request["model"] == config["model"]
    assert provider.base_url == config["base_url"]
    assert request["reasoning"] == {"effort": config["reasoning_effort"]}
    assert request["text"]["format"]["type"] == "json_schema"
    assert request["text"]["format"]["strict"] is True
    assert request["store"] is False
    assert "placeholder-only" not in json.dumps(request)
    assert result.returned_model == "returned-alias"


def test_forward_cases_are_rejected_from_prompt_refinement():
    assert_prompt_refinement_years([2012, 2019])
    with pytest.raises(ValueError, match="only development OOF"):
        assert_prompt_refinement_years([2019, 2020])


def test_pytest_uses_no_live_api_client():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    called_names = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "OpenAI" not in called_names


def test_v3_live_pilot_meets_the_freeze_gate():
    audit_path = ROOT / "outputs" / "phase7" / "pilot" / "system_grounded_v3" / "development_live_pilot_audits.csv"
    with audit_path.open("r", encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 48
    assert all(row["audit_pass"] == "True" for row in records)
    assert sum(int(row["retry_count"]) for row in records) == 0


def test_freeze_manifest_matches_active_v3_contract():
    freeze = json.loads((ROOT / "outputs" / "phase7" / "llm_freeze_manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "outputs" / "phase7" / "prompt_manifest.json").read_text(encoding="utf-8"))
    assert freeze["freeze_gate_passed"] is True
    assert freeze["system_prompt"]["sha256"] == manifest["prompts"]["system"]["sha256"]
    assert freeze["output_schema_sha256"] == manifest["output_schema"]["sha256"]
    assert freeze["config_sha256"] == manifest["config_sha256"]


def test_canonical_contexts_are_anonymous_and_schema_valid():
    paths = sorted((ROOT / "outputs" / "phase7" / "cases" / "contexts").glob("*.json"))
    contexts = [GroundedRiskContext.model_validate_json(path.read_text(encoding="utf-8")) for path in paths]
    assert len(contexts) == 12
    assert {item.case_id for item in contexts} == {f"Case {letter}" for letter in "ABCDEF"}
    assert {item.model_type for item in contexts} == {"xgboost_shap", "ebm"}
    serialized = "\n".join(item.model_dump_json() for item in contexts).lower()
    assert "loan_sequence_number" not in serialized
    assert "data/processed" not in serialized


def test_canonical_case_reports_are_complete_and_audited():
    case_dir = ROOT / "outputs" / "phase7" / "cases"
    json_paths = sorted(case_dir.glob("case_*.json"))
    markdown_paths = sorted(case_dir.glob("case_*.md"))
    assert len(json_paths) == len(markdown_paths) == 12
    for path in json_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        GroundedRiskExplanation.model_validate(record["structured_output"])
        assert record["audit"]["audit_pass"] is True
        assert record["run_metadata"]["freeze_timestamp_utc"]
    for path in markdown_paths:
        report = path.read_text(encoding="utf-8")
        for heading in ["## Risk Summary", "## Top Risk Drivers", "## Protective Factors", "## Model Limitations"]:
            assert heading in report


def test_canonical_comparison_is_programmatic_and_complete():
    path = ROOT / "outputs" / "phase7" / "cases" / "model_explanation_comparison.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {row["case_id"] for row in rows} == {f"Case {letter}" for letter in "ABCDEF"}
    assert all(0 <= float(row["direction_agreement_rate"]) <= 1 for row in rows)
