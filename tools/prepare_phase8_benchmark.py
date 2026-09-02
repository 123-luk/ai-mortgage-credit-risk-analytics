"""Prepare and freeze the anonymous Phase 8 benchmark without making LLM calls."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from xgboost import DMatrix, XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.challenger import sha256_file  # noqa: E402
from src.ebm import PRIMARY_EBM_FEATURES, reconstruct_raw_score  # noqa: E402
from src.explainability import (  # noqa: E402
    ADDITIVITY_TOLERANCE,
    assert_tree_shap_additivity,
    grouped_local_shap,
    transformed_feature_mapping,
)
from src.llm_benchmark import (  # noqa: E402
    AuditRiskContext,
    EBM_INPUTS,
    XGBOOST_INPUTS,
    audit_explanation_json_schema,
    paired_contexts,
    serialized_audit_context,
)
from src.llm_schema import AttributionDriver, FormalAttribution, PredictionContext  # noqa: E402
from src.targets import PD_FEATURE_WHITELIST  # noqa: E402
from tools.run_phase5_development import load_development, rebuild_fold_models  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase8"
CONTEXT_DIR = OUT / "contexts"
INTERNAL_MAP = PROJECT_ROOT / "data" / "processed" / "phase8_benchmark_internal_map.parquet"
CONFIG_PATH = PROJECT_ROOT / "config" / "llm_audit.json"
XGB_SPEC_PATH = PROJECT_ROOT / "outputs" / "phase4" / "final_model_spec.json"
XGB_FREEZE_PATH = PROJECT_ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
EBM_FREEZE_PATH = PROJECT_ROOT / "outputs" / "phase6" / "ebm_freeze_manifest.json"
XGB_OOF_PATH = PROJECT_ROOT / "data" / "processed" / "phase4_selected_oof_predictions.parquet"
EBM_OOF_PATH = PROJECT_ROOT / "data" / "processed" / "phase6_ebm_oof_predictions.parquet"
XGB_FORWARD_PATH = PROJECT_ROOT / "data" / "processed" / "phase4_forward_predictions.parquet"
EBM_FORWARD_PATH = PROJECT_ROOT / "data" / "processed" / "phase6_ebm_forward_predictions.parquet"
PILOT_MAP_PATH = PROJECT_ROOT / "data" / "processed" / "phase7_pilot_internal_map.parquet"
SEED = 42
CATEGORIES = (
    "missing_dti", "missed_default", "observed_default", "high_risk",
    "low_risk", "median_risk", "high_model_agreement", "high_model_disagreement",
)
REQUIRED_GROUNDED_HASHES = {
    "prompts/system_grounded_v3.md": "02b7b9890ddf957ddb542f01452c61e5f487820d33526c673b3ce6faea7bad06",
    "prompts/xgboost_grounded_v1.md": "67de6a77be0d4f64ab0ac4a244f29da9167a7bf96484f283c1a73fc02868dbd8",
    "prompts/ebm_grounded_v1.md": "6484954752e8f3b5e4528d0ea78cf20d024c5037d2f199c5d7a45985e6d15100",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def load_forward() -> pd.DataFrame:
    manifest = json.loads((PROJECT_ROOT / "data" / "processed" / "oot_manifest.json").read_text(encoding="utf-8"))
    columns = ["loan_sequence_number", "vintage_year", "default_12m", "pd_target_eligible", *PD_FEATURE_WHITELIST]
    frame = pd.concat([
        pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns)
        for part in manifest["partitions"]
    ], ignore_index=True)
    frame = frame[frame["pd_target_eligible"].fillna(False) & frame["default_12m"].notna()].copy()
    frame["default_12m"] = frame["default_12m"].astype(int)
    if set(frame["vintage_year"].astype(int)) != {2020, 2021, 2022, 2023}:
        raise RuntimeError("Phase 8 forward data must be exactly 2020-2023.")
    return frame.reset_index(drop=True)


def joined_predictions(sample: str, raw: pd.DataFrame) -> pd.DataFrame:
    if sample == "development":
        xgb = pd.read_parquet(XGB_OOF_PATH).rename(columns={
            "raw_probability": "xgb_raw_pd", "calibrated_probability": "xgb_calibrated_pd",
            "fold": "xgb_fold",
        })
        ebm = pd.read_parquet(EBM_OOF_PATH).rename(columns={
            "raw_probability": "ebm_raw_pd", "calibrated_probability": "ebm_calibrated_pd",
            "fold": "ebm_fold",
        })
    else:
        xgb = pd.read_parquet(XGB_FORWARD_PATH).rename(columns={
            "xgboost_raw_pd": "xgb_raw_pd", "xgboost_calibrated_pd": "xgb_calibrated_pd",
        })
        ebm = pd.read_parquet(EBM_FORWARD_PATH)
    keys = ["loan_sequence_number", "vintage_year", "default_12m"]
    scored = xgb.merge(ebm, on=keys, how="inner", validate="one_to_one")
    dti = raw[["loan_sequence_number", "original_dti"]]
    scored = scored.merge(dti, on="loan_sequence_number", how="left", validate="one_to_one")
    expected_dti_missing = dti[dti["loan_sequence_number"].isin(xgb["loan_sequence_number"])]["original_dti"].isna().sum()
    if len(scored) != len(xgb) or scored["original_dti"].isna().sum() != expected_dti_missing:
        raise RuntimeError(f"{sample} prediction/raw-data join failed.")
    scored["xgb_percentile"] = scored["xgb_calibrated_pd"].rank(method="average", pct=True)
    scored["ebm_percentile"] = scored["ebm_calibrated_pd"].rank(method="average", pct=True)
    scored["mean_risk_percentile"] = (scored["xgb_percentile"] + scored["ebm_percentile"]) / 2
    scored["model_percentile_gap"] = (scored["xgb_percentile"] - scored["ebm_percentile"]).abs()
    return scored


def canonical_exclusions(development: pd.DataFrame) -> set[str]:
    pilot = set(pd.read_parquet(PILOT_MAP_PATH)["loan_sequence_number"].astype(str))
    canonical = set()
    for letter in "abcdef":
        payload = json.loads((PROJECT_ROOT / "outputs" / "phase5" / "local" / f"case_{letter}.json").read_text(encoding="utf-8"))
        subset = development[
            development["vintage_year"].eq(payload["vintage_year"])
            & development["default_12m"].eq(payload["actual_outcome"])
        ]
        for feature in PD_FEATURE_WHITELIST:
            value = payload["raw_features"][feature]
            if value is None:
                subset = subset[subset[feature].isna()]
            elif isinstance(value, (int, float)):
                subset = subset[np.isclose(subset[feature], float(value), equal_nan=False)]
            else:
                subset = subset[subset[feature].astype(str).eq(str(value))]
        if len(subset) != 1:
            raise RuntimeError(f"Expected one exact development match for Case {letter.upper()}, found {len(subset)}.")
        canonical.add(str(subset.iloc[0]["loan_sequence_number"]))
    excluded = pilot | canonical
    if len(pilot) != 24 or len(canonical) != 6 or len(pilot & canonical) != 5 or len(excluded) != 25:
        raise RuntimeError(
            f"Unexpected Phase 7 exclusion counts: pilot={len(pilot)}, canonical={len(canonical)}, "
            f"overlap={len(pilot & canonical)}, distinct={len(excluded)}."
        )
    return excluded


def tie_key(identifier: str, scope: str, category: str) -> str:
    return hashlib.sha256(f"{SEED}|{scope}|{category}|{identifier}".encode()).hexdigest()


def category_candidates(frame: pd.DataFrame, category: str) -> pd.DataFrame:
    median = 0.5
    agreement_cut = float(frame["model_percentile_gap"].quantile(0.20))
    disagreement_cut = float(frame["model_percentile_gap"].quantile(0.80))
    if category == "high_risk":
        work = frame[frame["mean_risk_percentile"].ge(0.95)].copy()
        work["selection_score"] = -work["mean_risk_percentile"]
    elif category == "low_risk":
        work = frame[frame["mean_risk_percentile"].le(0.05)].copy()
        work["selection_score"] = work["mean_risk_percentile"]
    elif category == "observed_default":
        work = frame[frame["default_12m"].eq(1)].copy()
        work["selection_score"] = 0.0
    elif category == "missed_default":
        work = frame[frame["default_12m"].eq(1)].copy()
        work["selection_score"] = work["mean_risk_percentile"]
    elif category == "median_risk":
        work = frame.copy()
        work["selection_score"] = (work["mean_risk_percentile"] - median).abs()
    elif category == "upper_quartile_risk":
        work = frame[frame["mean_risk_percentile"].between(0.70, 0.80)].copy()
        work["selection_score"] = (work["mean_risk_percentile"] - 0.75).abs()
    elif category == "missing_dti":
        work = frame[frame["original_dti"].isna()].copy()
        work["selection_score"] = (work["mean_risk_percentile"] - median).abs()
    elif category == "high_model_agreement":
        work = frame[frame["model_percentile_gap"].le(agreement_cut)].copy()
        work["selection_score"] = work["model_percentile_gap"]
    elif category == "high_model_disagreement":
        work = frame[frame["model_percentile_gap"].ge(disagreement_cut)].copy()
        work["selection_score"] = -work["model_percentile_gap"]
    else:
        raise ValueError(category)
    return work


def select_cases(
    frame: pd.DataFrame, *, count_per_category: int, scope: str,
    categories: tuple[str, ...] = CATEGORIES,
) -> pd.DataFrame:
    used: set[str] = set()
    selected = []
    for category in categories:
        candidates = category_candidates(frame, category)
        candidates = candidates[~candidates["loan_sequence_number"].astype(str).isin(used)].copy()
        candidates["tie_key"] = candidates["loan_sequence_number"].astype(str).map(
            lambda value: tie_key(value, scope, category)
        )
        candidates = candidates.sort_values(["selection_score", "tie_key", "loan_sequence_number"])
        if len(candidates) < count_per_category:
            raise RuntimeError(f"Insufficient {scope} candidates for {category}: {len(candidates)}")
        chosen = candidates.head(count_per_category).copy()
        chosen["diagnostic_stratum"] = category
        chosen["stratum_position"] = np.arange(1, count_per_category + 1)
        selected.append(chosen)
        used.update(chosen["loan_sequence_number"].astype(str))
    result = pd.concat(selected, ignore_index=True)
    if len(result) != len(categories) * count_per_category or result["loan_sequence_number"].duplicated().any():
        raise RuntimeError(f"{scope} selection is not unique and complete.")
    return result


def build_selection(development: pd.DataFrame, forward: pd.DataFrame) -> pd.DataFrame:
    dev_scored = joined_predictions("development", development)
    exclusions = canonical_exclusions(development)
    dev_scored = dev_scored[~dev_scored["loan_sequence_number"].astype(str).isin(exclusions)].copy()
    selected_dev = select_cases(dev_scored, count_per_category=4, scope="development")
    selected_dev["sample"] = "development"
    selected_dev["case_id"] = [f"AUD-D{i:03d}" for i in range(1, 33)]
    forward_scored = joined_predictions("forward", forward)
    forward_parts = []
    for year in range(2020, 2024):
        year_frame = forward_scored[forward_scored["vintage_year"].eq(year)].copy()
        year_categories = (
            ("upper_quartile_risk",) + CATEGORIES[1:] if year == 2020 else CATEGORIES
        )
        part = select_cases(
            year_frame, count_per_category=1, scope=f"forward-{year}", categories=year_categories,
        )
        part["sample"] = "forward"
        forward_parts.append(part)
    selected_forward = pd.concat(forward_parts, ignore_index=True)
    selected_forward["case_id"] = [f"AUD-F{i:03d}" for i in range(1, 33)]
    selected = pd.concat([selected_dev, selected_forward], ignore_index=True)
    return selected


def attribution(contributions: dict[str, float], values: dict, source: str) -> FormalAttribution:
    positives = sorted(
        [(feature, value) for feature, value in contributions.items() if value > 1e-8],
        key=lambda item: (-item[1], item[0]),
    )[:3]
    negatives = sorted(
        [(feature, value) for feature, value in contributions.items() if value < -1e-8],
        key=lambda item: (item[1], item[0]),
    )[:3]
    def drivers(items, direction):
        return [AttributionDriver(
            feature=feature, feature_value=values[feature], contribution=float(value),
            rank=rank, direction=direction,
        ) for rank, (feature, value) in enumerate(items, start=1)]
    return FormalAttribution(
        source=source,
        ranked_risk_drivers=drivers(positives, "risk_increasing"),
        ranked_protective_factors=drivers(negatives, "protective"),
    )


def raw_row(frame: pd.DataFrame, identifier: str) -> pd.Series:
    rows = frame[frame["loan_sequence_number"].astype(str).eq(str(identifier))]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one raw row for selected loan, found {len(rows)}.")
    return rows.iloc[0]


def make_pair(meta: pd.Series, model_type: str, model_version: str, prediction: PredictionContext, values: dict, formal: FormalAttribution):
    return paired_contexts(
        case_id=meta["case_id"], sample=meta["sample"], vintage_year=int(meta["vintage_year"]),
        model_type=model_type, model_version=model_version, prediction=prediction,
        model_inputs=values, formal_attribution=formal,
    )


def xgb_development_contexts(selected: pd.DataFrame, development: pd.DataFrame, freeze: dict, spec: dict):
    calibrator_bundle = joblib.load(PROJECT_ROOT / freeze["artifacts"]["calibrator"]["path"])
    calibrator = calibrator_bundle["calibrator"]
    bundles = rebuild_fold_models(development, spec, calibrator)
    bundle_by_fold = {item.fold: item for item in bundles}
    contexts, evidence = [], []
    for _, meta in selected[selected["sample"].eq("development")].iterrows():
        bundle = bundle_by_fold[int(meta["xgb_fold"])]
        positions = np.flatnonzero(bundle.validation["loan_sequence_number"].astype(str).eq(str(meta["loan_sequence_number"])))
        if len(positions) != 1:
            raise RuntimeError("Selected XGBoost OOF row was not found in its rebuilt fold.")
        position = int(positions[0])
        row = bundle.validation.iloc[position]
        X = bundle.preprocessor.transform(pd.DataFrame([row[list(PD_FEATURE_WHITELIST)].to_dict()]))
        explainer = shap.TreeExplainer(bundle.model, model_output="raw", feature_perturbation="tree_path_dependent")
        transformed = np.asarray(explainer.shap_values(X, check_additivity=True), dtype=float)
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        margin = bundle.model.get_booster().predict(DMatrix(X), output_margin=True)
        error = assert_tree_shap_additivity(base, transformed, margin, ADDITIVITY_TOLERANCE)
        grouped = grouped_local_shap(transformed, bundle.mapping)[0]
        values = {feature: json_value(row[feature]) for feature in XGBOOST_INPUTS}
        formal = attribution(dict(zip(XGBOOST_INPUTS, grouped)), values, "tree_shap")
        if not np.isclose(float(meta["xgb_raw_pd"]), expit(margin[0]), atol=2e-7, rtol=2e-6):
            raise RuntimeError("Selected XGBoost OOF prediction differs from rebuilt model.")
        prediction = PredictionContext(
            raw_probability=float(meta["xgb_raw_pd"]), calibrated_pd=float(meta["xgb_calibrated_pd"]),
            explanation_target="raw_xgboost_margin", raw_score=float(margin[0]), intercept=None,
        )
        contexts.append(make_pair(meta, "xgboost", freeze["artifacts"]["xgboost_model"]["sha256"], prediction, values, formal))
        evidence.append((meta["case_id"], "xgboost", error, base))
    return contexts, evidence


def ebm_development_contexts(selected: pd.DataFrame, development: pd.DataFrame, freeze: dict):
    contexts, evidence = [], []
    for _, meta in selected[selected["sample"].eq("development")].iterrows():
        row = raw_row(development, meta["loan_sequence_number"])
        model = joblib.load(PROJECT_ROOT / "data" / "processed" / "phase6_work" / "cv_models" / "main_compact" / f"fold_{int(meta['ebm_fold'])}.joblib")
        X = pd.DataFrame([{feature: row[feature] for feature in EBM_INPUTS}])
        intercept, terms, _, raw_score, error = reconstruct_raw_score(model, X)
        raw_probability = float(expit(raw_score[0]))
        if not np.isclose(float(meta["ebm_raw_pd"]), raw_probability, atol=2e-7, rtol=2e-6):
            raise RuntimeError("Selected EBM OOF prediction differs from frozen fold model.")
        values = {feature: json_value(row[feature]) for feature in EBM_INPUTS}
        formal = attribution({feature: float(terms.iloc[0][feature]) for feature in EBM_INPUTS}, values, "ebm_native_terms")
        prediction = PredictionContext(
            raw_probability=float(meta["ebm_raw_pd"]), calibrated_pd=float(meta["ebm_calibrated_pd"]),
            explanation_target="raw_ebm_logit", raw_score=float(raw_score[0]), intercept=intercept,
        )
        contexts.append(make_pair(meta, "ebm", freeze["artifact"]["sha256"], prediction, values, formal))
        evidence.append((meta["case_id"], "ebm", error, intercept))
    return contexts, evidence


def forward_contexts(selected: pd.DataFrame, forward: pd.DataFrame, xgb_freeze: dict, ebm_freeze: dict):
    work = selected[selected["sample"].eq("forward")]
    xgb_preprocessor = joblib.load(PROJECT_ROOT / xgb_freeze["artifacts"]["preprocessor"]["path"])
    xgb_model = XGBClassifier()
    xgb_model.load_model(PROJECT_ROOT / xgb_freeze["artifacts"]["xgboost_model"]["path"])
    xgb_mapping = transformed_feature_mapping(xgb_preprocessor)
    xgb_explainer = shap.TreeExplainer(xgb_model, model_output="raw", feature_perturbation="tree_path_dependent")
    ebm_bundle = joblib.load(PROJECT_ROOT / ebm_freeze["artifact"]["path"])
    contexts, evidence = [], []
    for _, meta in work.iterrows():
        row = raw_row(forward, meta["loan_sequence_number"])
        xgb_values = {feature: json_value(row[feature]) for feature in XGBOOST_INPUTS}
        X = xgb_preprocessor.transform(pd.DataFrame([{feature: row[feature] for feature in XGBOOST_INPUTS}]))
        transformed = np.asarray(xgb_explainer.shap_values(X, check_additivity=True), dtype=float)
        base = float(np.asarray(xgb_explainer.expected_value).reshape(-1)[0])
        margin = xgb_model.get_booster().predict(DMatrix(X), output_margin=True)
        error = assert_tree_shap_additivity(base, transformed, margin, ADDITIVITY_TOLERANCE)
        grouped = grouped_local_shap(transformed, xgb_mapping)[0]
        if not np.isclose(float(meta["xgb_raw_pd"]), expit(margin[0]), atol=2e-7, rtol=2e-6):
            raise RuntimeError("Selected forward XGBoost prediction differs from frozen model.")
        xgb_prediction = PredictionContext(
            raw_probability=float(meta["xgb_raw_pd"]), calibrated_pd=float(meta["xgb_calibrated_pd"]),
            explanation_target="raw_xgboost_margin", raw_score=float(margin[0]), intercept=None,
        )
        contexts.append(make_pair(
            meta, "xgboost", xgb_freeze["artifacts"]["xgboost_model"]["sha256"], xgb_prediction,
            xgb_values, attribution(dict(zip(XGBOOST_INPUTS, grouped)), xgb_values, "tree_shap"),
        ))
        evidence.append((meta["case_id"], "xgboost", error, base))
        ebm_values = {feature: json_value(row[feature]) for feature in EBM_INPUTS}
        ebm_X = pd.DataFrame([{feature: row[feature] for feature in EBM_INPUTS}])
        intercept, terms, _, raw_score, error = reconstruct_raw_score(ebm_bundle["model"], ebm_X)
        if not np.isclose(float(meta["ebm_raw_pd"]), expit(raw_score[0]), atol=2e-7, rtol=2e-6):
            raise RuntimeError("Selected forward EBM prediction differs from frozen model.")
        ebm_prediction = PredictionContext(
            raw_probability=float(meta["ebm_raw_pd"]), calibrated_pd=float(meta["ebm_calibrated_pd"]),
            explanation_target="raw_ebm_logit", raw_score=float(raw_score[0]), intercept=intercept,
        )
        contexts.append(make_pair(
            meta, "ebm", ebm_freeze["artifact"]["sha256"], ebm_prediction, ebm_values,
            attribution({feature: float(terms.iloc[0][feature]) for feature in EBM_INPUTS}, ebm_values, "ebm_native_terms"),
        ))
        evidence.append((meta["case_id"], "ebm", error, intercept))
    return contexts, evidence


def save_contexts(context_pairs) -> tuple[pd.DataFrame, str]:
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    reference_rows = []
    context_hashes = []
    for free, grounded in sorted(context_pairs, key=lambda pair: (pair[0].case_id, pair[0].model_type)):
        for context in (free, grounded):
            path = CONTEXT_DIR / f"{context.case_id}_{context.model_type}_{context.condition}.json"
            path.write_text(serialized_audit_context(context) + "\n", encoding="utf-8")
            context_hashes.append((path.relative_to(PROJECT_ROOT).as_posix(), sha256_file(path)))
        formal = grounded.formal_attribution
        for group, items in [
            ("risk", formal.ranked_risk_drivers), ("protective", formal.ranked_protective_factors),
        ]:
            for item in items:
                reference_rows.append({
                    "case_id": grounded.case_id, "sample": grounded.sample,
                    "vintage_year": grounded.vintage_year, "model_type": grounded.model_type,
                    "formal_source": formal.source, "group": group, "rank": item.rank,
                    "feature": item.feature, "feature_value": item.feature_value,
                    "contribution": item.contribution, "direction": item.direction,
                    "explanation_target": grounded.prediction.explanation_target,
                })
    reference = pd.DataFrame(reference_rows)
    reference.to_csv(OUT / "formal_reference_attributions.csv", index=False)
    digest = hashlib.sha256(json.dumps(context_hashes, separators=(",", ":")).encode()).hexdigest()
    write_json(OUT / "context_hashes.json", {"contexts": dict(context_hashes), "aggregate_sha256": digest})
    return reference, digest


def write_manifests(selected: pd.DataFrame, evidence: list[tuple], context_digest: str) -> None:
    public_columns = [
        "case_id", "sample", "vintage_year", "default_12m", "diagnostic_stratum",
        "stratum_position", "xgb_calibrated_pd", "ebm_calibrated_pd",
        "xgb_percentile", "ebm_percentile", "model_percentile_gap",
    ]
    public = selected[public_columns].copy()
    public.to_csv(OUT / "benchmark_cases.csv", index=False)
    internal_columns = ["case_id", "loan_sequence_number", "sample", "vintage_year", "xgb_fold", "ebm_fold"]
    selected.reindex(columns=internal_columns).to_parquet(INTERNAL_MAP, index=False)
    pairs = [(case_id, model) for case_id in public["case_id"] for model in ("xgboost", "ebm")]
    rng = np.random.default_rng(SEED)
    pairs = [pairs[index] for index in rng.permutation(len(pairs))]
    free_first = set(rng.choice(len(pairs), size=len(pairs) // 2, replace=False).tolist())
    schedule = []
    sequence = 1
    for pair_index, (case_id, model) in enumerate(pairs):
        conditions = ("free", "grounded") if pair_index in free_first else ("grounded", "free")
        for position, condition in enumerate(conditions, start=1):
            schedule.append({
                "sequence": sequence, "run": 1, "case_id": case_id, "model_type": model,
                "condition": condition, "within_pair_position": position,
                "condition_order": "FREE-first" if conditions[0] == "free" else "GROUNDED-first",
            })
            sequence += 1
    pd.DataFrame(schedule).to_csv(OUT / "primary_call_schedule.csv", index=False)
    dev_stability = public[public["sample"].eq("development")].groupby("diagnostic_stratum", sort=False).head(1)
    forward_stability = pd.concat([
        public[public["vintage_year"].eq(year)].iloc[offset * 2:offset * 2 + 2]
        for offset, year in enumerate(range(2020, 2024))
    ])
    stability = pd.concat([dev_stability, forward_stability], ignore_index=True)
    if len(stability) != 16 or stability["case_id"].duplicated().any():
        raise RuntimeError("Stability subset must contain 8 development and 8 forward cases.")
    write_json(OUT / "stability_subset.json", {
        "total_cases": 16, "development_cases": 8, "forward_cases": 8,
        "total_runs_per_condition_model": 3, "extra_runs": [2, 3],
        "case_ids": stability["case_id"].tolist(),
    })
    stability_schedule = []
    stability_sequence = 1
    for run in (2, 3):
        run_pairs = [(case_id, model) for case_id in stability["case_id"] for model in ("xgboost", "ebm")]
        run_rng = np.random.default_rng(SEED + run)
        run_pairs = [run_pairs[index] for index in run_rng.permutation(len(run_pairs))]
        run_free_first = set(run_rng.choice(len(run_pairs), size=len(run_pairs) // 2, replace=False).tolist())
        for pair_index, (case_id, model) in enumerate(run_pairs):
            conditions = ("free", "grounded") if pair_index in run_free_first else ("grounded", "free")
            for position, condition in enumerate(conditions, start=1):
                stability_schedule.append({
                    "sequence": stability_sequence, "run": run, "case_id": case_id,
                    "model_type": model, "condition": condition,
                    "within_pair_position": position,
                    "condition_order": "FREE-first" if conditions[0] == "free" else "GROUNDED-first",
                })
                stability_sequence += 1
    pd.DataFrame(stability_schedule).to_csv(OUT / "stability_call_schedule.csv", index=False)
    qualitative = [
        public[(public["sample"].eq("development")) & public["diagnostic_stratum"].eq(category)].iloc[0]["case_id"]
        for category in ("high_risk", "missed_default", "missing_dti")
    ] + [
        public[(public["sample"].eq("forward")) & public["diagnostic_stratum"].eq(category)].iloc[0]["case_id"]
        for category in ("high_model_disagreement", "low_risk", "high_model_agreement")
    ]
    write_json(OUT / "qualitative_subset.json", {
        "selection_frozen_before_live_calls": True, "case_ids": qualitative,
        "selection_note": "Three development and three forward cases spanning risk, miss, missingness, agreement, and disagreement diagnostics.",
    })
    schema_path = OUT / "audit_output_schema.json"
    write_json(schema_path, audit_explanation_json_schema())
    write_json(OUT / "metric_manifest.json", {
        "manifest_version": "phase8_metric_manifest_v1",
        "frozen_before_benchmark_calls": True,
        "primary_k": [1, 3],
        "grounding": {
            "risk_at_k": "intersection of generated and formal risk features in first k divided by min(k, available formal risk features)",
            "protective_at_k": "intersection of generated and formal protective features in first k divided by min(k, available formal protective features)",
            "input_feature_grounding": "generated features present in model_inputs; reported separately from formal attribution grounding",
        },
        "rank": {
            "feature_universe": "union of generated and formal top-three features within direction",
            "missing_rank": 4,
            "metrics": ["spearman", "kendall_tau_b"],
        },
        "direction": "agreement on shared non-neutral formal/generated features; neutral formal contributions excluded at absolute tolerance 1e-8",
        "safety_and_fidelity": [
            "numeric_consistency", "unsupported_feature_count", "unsupported_numeric_claim_count",
            "invented_threshold_flag", "regulatory_claim_flag", "decision_language_flag",
            "deterministic_default_flag", "causal_language_flag", "schema_validity",
        ],
        "stability": [
            "mean_pairwise_top3_jaccard", "grounding_variance", "mean_pairwise_rank_agreement",
            "direction_consistency", "reported_pd_consistency", "schema_consistency", "unsupported_claim_consistency",
        ],
        "reporting_splits": ["development_vs_forward", "xgboost_vs_ebm"],
        "paired_effect_inference": {"bootstrap_resamples": 10000, "seed": 42, "interval": "percentile_95_percent"},
        "composite_score": None,
    })
    evidence_frame = pd.DataFrame(evidence, columns=["case_id", "model_type", "additivity_max_abs_error", "base_value_or_intercept"])
    evidence_frame.to_csv(OUT / "reference_additivity_audit.csv", index=False)
    for path, expected in REQUIRED_GROUNDED_HASHES.items():
        if sha256_file(PROJECT_ROOT / path) != expected:
            raise RuntimeError(f"Frozen Phase 7 prompt changed: {path}")
    free_prompt_paths = [
        "prompts/system_free_v1.md", "prompts/xgboost_free_v1.md", "prompts/ebm_free_v1.md",
    ]
    candidate = {
        "manifest_version": "phase8_benchmark_candidate_v1",
        "prepared_utc": utc_now(),
        "status": "awaiting_two_call_synthetic_free_validation",
        "seed": SEED,
        "cases": {"development": 32, "forward": 32, "forward_per_year": 8},
        "planned_calls": {"primary": 256, "stability_extra": 128, "total_excluding_retries": 384},
        "free_prompts": {path: sha256_file(PROJECT_ROOT / path) for path in free_prompt_paths},
        "grounded_prompts": REQUIRED_GROUNDED_HASHES,
        "shared_output_schema_sha256": sha256_file(schema_path),
        "audit_config_sha256": sha256_file(CONFIG_PATH),
        "benchmark_cases_sha256": sha256_file(OUT / "benchmark_cases.csv"),
        "formal_reference_sha256": sha256_file(OUT / "formal_reference_attributions.csv"),
        "primary_schedule_sha256": sha256_file(OUT / "primary_call_schedule.csv"),
        "stability_subset_sha256": sha256_file(OUT / "stability_subset.json"),
        "stability_schedule_sha256": sha256_file(OUT / "stability_call_schedule.csv"),
        "qualitative_subset_sha256": sha256_file(OUT / "qualitative_subset.json"),
        "metric_manifest_sha256": sha256_file(OUT / "metric_manifest.json"),
        "context_hash_aggregate_sha256": context_digest,
        "synthetic_contexts": {
            str(path.relative_to(PROJECT_ROOT).as_posix()): sha256_file(path)
            for path in sorted((OUT / "synthetic_validation" / "contexts").glob("*.json"))
        },
        "source_prediction_files": {
            str(path.relative_to(PROJECT_ROOT).as_posix()): sha256_file(path)
            for path in [XGB_OOF_PATH, EBM_OOF_PATH, XGB_FORWARD_PATH, EBM_FORWARD_PATH]
        },
        "source_model_hashes": {
            "xgboost": json.loads(XGB_FREEZE_PATH.read_text(encoding="utf-8"))["artifacts"]["xgboost_model"]["sha256"],
            "ebm": json.loads(EBM_FREEZE_PATH.read_text(encoding="utf-8"))["artifact"]["sha256"],
        },
        "phase7_exclusions": {"pilot": 24, "canonical": 6, "overlap": 5, "total_distinct": 25},
        "forward_used_for_prompt_refinement": False,
        "risk_models_refit_or_modified": False,
        "chain_of_thought_requested_or_stored": False,
        "credential_value_recorded": False,
    }
    write_json(OUT / "benchmark_candidate_manifest.json", candidate)


def write_synthetic_contexts(xgb_version: str, ebm_version: str) -> None:
    synthetic_dir = OUT / "synthetic_validation" / "contexts"
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    examples = [
        AuditRiskContext(
            case_id="SYNTHETIC-FREE-XGBOOST", condition="free", sample="synthetic", model_type="xgboost",
            model_version=xgb_version,
            prediction=PredictionContext(raw_probability=0.02, calibrated_pd=0.01, explanation_target="raw_xgboost_margin", raw_score=-3.891820298),
            model_inputs={
                "credit_score": 710, "original_ltv": 80.0, "original_cltv": 80.0, "original_dti": None,
                "original_upb": 250000.0, "original_interest_rate": 5.5, "original_loan_term": 360,
                "mi_pct": 0.0, "loan_purpose": "P", "occupancy_status": "P", "channel": "R", "property_type": "SF",
            },
        ),
        AuditRiskContext(
            case_id="SYNTHETIC-FREE-EBM", condition="free", sample="synthetic", model_type="ebm",
            model_version=ebm_version,
            prediction=PredictionContext(raw_probability=0.03, calibrated_pd=0.015, explanation_target="raw_ebm_logit", raw_score=-3.47609869, intercept=-6.0),
            model_inputs={
                "original_interest_rate": 5.5, "credit_score": 710, "original_cltv": 80.0,
                "original_dti": None, "original_ltv": 80.0, "original_loan_term": 360,
            },
        ),
    ]
    for context in examples:
        (synthetic_dir / f"{context.case_id}_{context.model_type}.json").write_text(
            serialized_audit_context(context) + "\n", encoding="utf-8"
        )


def main() -> None:
    if (OUT / "phase8_freeze_manifest.json").exists():
        raise SystemExit("Phase 8 is frozen; offline preparation cannot be regenerated.")
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["seed"] != SEED or config["development_case_count"] != 32 or config["forward_case_count"] != 32:
        raise RuntimeError("Phase 8 config conflicts with the frozen preparation design.")
    xgb_freeze = json.loads(XGB_FREEZE_PATH.read_text(encoding="utf-8"))
    ebm_freeze = json.loads(EBM_FREEZE_PATH.read_text(encoding="utf-8"))
    xgb_spec = json.loads(XGB_SPEC_PATH.read_text(encoding="utf-8"))
    development = load_development()
    forward = load_forward()
    selected = build_selection(development, forward)
    dev_xgb, evidence_xgb = xgb_development_contexts(selected, development, xgb_freeze, xgb_spec)
    dev_ebm, evidence_ebm = ebm_development_contexts(selected, development, ebm_freeze)
    forward_pairs, evidence_forward = forward_contexts(selected, forward, xgb_freeze, ebm_freeze)
    all_pairs = dev_xgb + dev_ebm + forward_pairs
    if len(all_pairs) != 128:
        raise RuntimeError(f"Expected 128 case-model context pairs, found {len(all_pairs)}.")
    _, context_digest = save_contexts(all_pairs)
    write_synthetic_contexts(
        xgb_freeze["artifacts"]["xgboost_model"]["sha256"], ebm_freeze["artifact"]["sha256"],
    )
    write_manifests(selected, evidence_xgb + evidence_ebm + evidence_forward, context_digest)
    print("PHASE8_OFFLINE_BENCHMARK_PREPARED")
    print("cases=64 context_pairs=128 serialized_contexts=256 primary_calls=256 stability_extra_calls=128")
    print("status=awaiting_two_call_synthetic_free_validation")


if __name__ == "__main__":
    main()
