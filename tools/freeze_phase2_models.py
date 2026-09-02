"""Rebuild and freeze Phase 2 fitted artifacts before opening forward OOT data."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import scorecard, transform  # noqa: E402
from src.baselines import RANDOM_STATE, fit_grade_edges  # noqa: E402
from src.config import (  # noqa: E402
    DEVELOPMENT_END,
    DEVELOPMENT_START,
    OOT_END,
    OOT_START,
    PERFORMANCE_CUTOFF,
)
from src.schema import SCHEMA_VERSION  # noqa: E402
from src.targets import PD_FEATURE_SPECS, PD_FEATURE_WHITELIST, TARGET_CONTRACT_VERSION  # noqa: E402
from tools.run_phase2_baselines import (  # noqa: E402
    SCORECARD_FEATURES,
    fit_lgd,
    fit_pd,
    fit_scorecard,
    load_development,
)


ARTIFACT_DIR = PROJECT_ROOT / "data" / "processed" / "model_artifacts"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "phase3" / "model_freeze_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isneginf(value):
            return "-Infinity"
        if np.isposinf(value):
            return "Infinity"
        if np.isnan(value):
            return None
        return float(value)
    return value


def canonical_hash(value) -> str:
    payload = json.dumps(json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def pipeline_details(model):
    preprocess = model.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    categorical = preprocess.named_transformers_["categorical"]
    return {
        "numeric_imputation_strategy": "median with missing indicator, fitted on internal training split only",
        "numeric_imputation_statistics": json_value(numeric.named_steps["impute"].statistics_),
        "numeric_missing_indicator_indices": json_value(numeric.named_steps["impute"].indicator_.features_),
        "numeric_scaler_mean": json_value(numeric.named_steps["scale"].mean_),
        "numeric_scaler_scale": json_value(numeric.named_steps["scale"].scale_),
        "categorical_imputation_strategy": "most_frequent, fitted on internal training split only",
        "categorical_imputation_statistics": json_value(categorical.named_steps["impute"].statistics_),
        "categorical_encoding": "one-hot; handle_unknown=ignore; fitted on internal training split only",
        "categorical_levels": [json_value(levels) for levels in categorical.named_steps["onehot"].categories_],
    }


def estimator_spec(pipeline, final_step):
    estimator = pipeline.named_steps[final_step]
    return {
        "features": list(pipeline.feature_names_in_),
        "coefficients": json_value(estimator.coef_),
        "intercept": json_value(estimator.intercept_),
    }


def dump_artifact(name: str, value) -> Path:
    path = ARTIFACT_DIR / name
    joblib.dump(value, path, compress=3)
    return path


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = load_development()
    pd_model, train, test, pd_metrics = fit_pd(frame)
    score_model, binning, _, score_metrics = fit_scorecard(frame, train, test)
    lgd_model, lgd_metrics = fit_lgd(frame)

    X_train_woe = transform.transform_to_woe(train, binning)
    factor, offset = scorecard.scaling_params(base_points=600, base_odds=50, pdo=20)
    train_scores = scorecard.score_from_logit(
        score_model.decision_function(X_train_woe), factor, offset
    )
    grade_edges = fit_grade_edges(train_scores, n_grades=8)
    score_bundle = {
        "model": score_model,
        "binning": binning,
        "features": tuple(SCORECARD_FEATURES),
        "factor": factor,
        "offset": offset,
        "base_points": 600,
        "base_odds_good_to_bad": 50,
        "pdo": 20,
        "grade_edges": grade_edges,
    }

    artifacts = {
        "pd_preprocessing": dump_artifact("pd_preprocessing.joblib", pd_model.named_steps["preprocess"]),
        "pd_logistic": dump_artifact("pd_logistic.joblib", pd_model.named_steps["logit"]),
        "pd_pipeline": dump_artifact("pd_pipeline.joblib", pd_model),
        "woe_bins": dump_artifact("woe_bins.joblib", binning),
        "scorecard_model": dump_artifact("scorecard_model.joblib", score_model),
        "scorecard_bundle": dump_artifact("scorecard_bundle.joblib", score_bundle),
        "lgd_hurdle": dump_artifact("lgd_hurdle.joblib", lgd_model),
    }
    artifact_rows = {
        key: {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for key, path in artifacts.items()
    }

    pd_logit = pd_model.named_steps["logit"]
    pd_terms = list(pd_model.named_steps["preprocess"].get_feature_names_out())
    lgd_stage1 = lgd_model.stage1
    lgd_stage2 = lgd_model.stage2
    manifest = {
        "manifest_version": "phase3_model_freeze_v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase2_git_commit": git_head(),
        "schema_version": SCHEMA_VERSION,
        "target_contract_version": TARGET_CONTRACT_VERSION,
        "performance_cutoff": PERFORMANCE_CUTOFF.isoformat(),
        "development_vintages": [DEVELOPMENT_START, DEVELOPMENT_END],
        "forward_oot_vintages": [OOT_START, OOT_END],
        "random_seed": RANDOM_STATE,
        "holdout_policy": "2020-2023 may only be transformed, scored and evaluated; never fit, refit, tuned, binned or selected",
        "pd_feature_whitelist": list(PD_FEATURE_WHITELIST),
        "pd_feature_contract": [list(row) for row in PD_FEATURE_SPECS],
        "preprocessing": pipeline_details(pd_model),
        "pd_statistical_logistic": {
            "model": "sklearn LogisticRegression(max_iter=2000, random_state=42)",
            "internal_split": "stratified random 70/30 within eligible 2006-2019; random_state=42",
            "operating_threshold": float(train["default_12m"].astype(int).mean()),
            "transformed_terms": pd_terms,
            "coefficients": json_value(pd_logit.coef_[0]),
            "intercept": float(pd_logit.intercept_[0]),
            "phase2_internal_test_metrics": json_value(pd_metrics),
        },
        "woe_scorecard": {
            "features": list(SCORECARD_FEATURES),
            "bins_fit_scope": "internal development training split only",
            "missing_bin": "MISSING",
            "unknown_category_woe": 0.0,
            "max_bins": 5,
            "laplace_smoothing": 0.5,
            "woe_bins_fingerprint_sha256": canonical_hash(binning),
            "coefficients": json_value(score_model.coef_[0]),
            "intercept": float(score_model.intercept_[0]),
            "score_scaling": {
                "base_points": 600,
                "base_odds_good_to_bad": 50,
                "pdo": 20,
                "factor": float(factor),
                "offset": float(offset),
                "grade_edges": json_value(grade_edges),
                "grade_order": list("ABCDEFGH"),
            },
            "phase2_internal_test_metrics": json_value(score_metrics),
        },
        "lgd_hurdle": {
            "eligible_population": "disposed loans with non-null official Actual Loss and positive observed EAD",
            "features": list(lgd_model.features),
            "stage1": {
                "target": "1(raw_lgd > 0)",
                "model": "LogisticRegression(max_iter=2000, random_state=42)",
                **estimator_spec(lgd_stage1, "logit"),
            },
            "stage2": {
                "target": "model_lgd conditional on raw_lgd > 0",
                "model": "LinearRegression",
                "features": list(lgd_stage2.feature_names_in_),
                "coefficients": json_value(lgd_stage2.named_steps["linear"].coef_),
                "intercept": float(lgd_stage2.named_steps["linear"].intercept_),
            },
            "prediction": "P(raw_lgd>0) times clipped conditional severity; combined clipped to [0,1.10]",
            "raw_lgd": "official Actual Loss / observed EAD at default",
            "model_lgd_clip": [0.0, 1.10],
            "phase2_internal_test_metrics": json_value(lgd_metrics),
        },
        "ead_definition": "observed Current Actual UPB at first default, with Zero Balance Removal UPB fallback",
        "el_exposure_proxy": "Original UPB at origination/prediction anchor; deterministic and not a fitted EAD model",
        "expected_loss_definition": "frozen statistical PD * frozen combined LGD * Original UPB",
        "metric_definitions": {
            "auc": "ROC area under curve; count-weighted loan-level discrimination",
            "gini": "2*AUC-1",
            "ks": "maximum absolute separation of empirical score distributions for default/non-default",
            "brier": "mean squared error of predicted probability",
            "calibration_intercept_slope": "unpenalized logistic recalibration of outcome on logit(predicted probability)",
            "observed_expected_ratio": "sum(observed defaults)/sum(predicted PD)",
            "exposure_weighted_calibration": "Original-UPB-weighted observed default rate and predicted PD",
            "psi": "sum((OOT share-development share)*ln(OOT share/development share)); development-fitted bins only",
        },
        "artifacts": artifact_rows,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"phase2_commit={manifest['phase2_git_commit']}")
    print(f"manifest={MANIFEST_PATH}")
    for name, meta in artifact_rows.items():
        print(f"{name} {meta['sha256']} {meta['size_bytes']}")


if __name__ == "__main__":
    main()
