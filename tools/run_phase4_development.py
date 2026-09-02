"""Development-only XGBoost search, calibration selection, final fit, and freeze.

This module intentionally has no reference to the forward/OOT panel or manifest.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier
import xgboost


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import scorecard, transform  # noqa: E402
from src.baselines import development_split  # noqa: E402
from src.challenger import (  # noqa: E402
    IdentityCalibrator,
    PlattCalibrator,
    assert_development_calibration_frame,
    assert_development_tuning_frame,
    assert_xgboost_feature_contract,
    build_xgboost_preprocessor,
    challenger_metrics,
    class_weight_value,
    sha256_file,
    temporal_split,
    validate_search_config,
)
from src.targets import PD_FEATURE_WHITELIST  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase4"
CONFIG_PATH = PROJECT_ROOT / "config" / "xgboost_search.json"
DEV_MANIFEST = PROJECT_ROOT / "data" / "processed" / "development_manifest.json"
LOCAL = PROJECT_ROOT / "data" / "processed"
TUNING_PREDICTIONS = LOCAL / "phase4_tuning_predictions"
OOF_PATH = LOCAL / "phase4_selected_oof_predictions.parquet"
DEV_SCORES_PATH = LOCAL / "phase4_development_predictions.parquet"
ARTIFACT_DIR = LOCAL / "model_artifacts"
FINAL_SPEC_PATH = OUT / "final_model_spec.json"
FREEZE_PATH = OUT / "xgboost_freeze_manifest.json"
EXPECTED_LOANS = 699_620
EXPECTED_DEFAULTS = 1_359


def ensure_dirs() -> None:
    for name in ["cv", "tuning", "development", "calibration", "diagnostics"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    TUNING_PREDICTIONS.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()


def load_development() -> pd.DataFrame:
    manifest = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
    columns = [
        "loan_sequence_number", "vintage_year", "pd_target_eligible", "default_12m",
        *PD_FEATURE_WHITELIST,
    ]
    frame = pd.concat([
        pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns)
        for part in manifest["partitions"]
    ], ignore_index=True)
    eligible = frame[frame["pd_target_eligible"] & frame["default_12m"].notna()].copy()
    eligible["default_12m"] = eligible["default_12m"].astype(int)
    assert_development_tuning_frame(eligible)
    if len(eligible) != EXPECTED_LOANS or int(eligible["default_12m"].sum()) != EXPECTED_DEFAULTS:
        raise RuntimeError(
            f"Phase 2 universe mismatch: loans={len(eligible)}, defaults={int(eligible['default_12m'].sum())}"
        )
    return eligible


def candidate_params(candidate: dict, config: dict, scale_pos_weight: float, n_estimators=None, early_stopping=True):
    params = {
        key: candidate[key]
        for key in [
            "max_depth", "min_child_weight", "learning_rate", "n_estimators",
            "subsample", "colsample_bytree", "reg_alpha", "reg_lambda",
        ]
    }
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    params.update({
        "objective": config["objective"], "eval_metric": config["eval_metric"],
        "tree_method": config["tree_method"], "random_state": config["random_state"],
        "n_jobs": config["n_jobs"], "scale_pos_weight": float(scale_pos_weight),
        "verbosity": 0,
    })
    if early_stopping:
        params["early_stopping_rounds"] = config["early_stopping_rounds"]
    return params


def run_temporal_search(frame: pd.DataFrame, config: dict):
    rows = []
    for fold in config["temporal_folds"]:
        train, validation = temporal_split(frame, fold)
        preprocessor = build_xgboost_preprocessor()
        X_train = preprocessor.fit_transform(train[list(PD_FEATURE_WHITELIST)])
        X_validation = preprocessor.transform(validation[list(PD_FEATURE_WHITELIST)])
        y_train = train["default_12m"].to_numpy(int)
        y_validation = validation["default_12m"].to_numpy(int)
        negatives, positives = int((y_train == 0).sum()), int(y_train.sum())
        print(
            f"fold={fold['fold']} train={len(train):,}/{positives:,} "
            f"validation={len(validation):,}/{int(y_validation.sum()):,}", flush=True,
        )
        for candidate in config["candidates"]:
            weight = class_weight_value(candidate["weight_strategy"], negatives, positives)
            model = XGBClassifier(**candidate_params(candidate, config, weight))
            model.fit(X_train, y_train, eval_set=[(X_validation, y_validation)], verbose=False)
            probability = model.predict_proba(X_validation)[:, 1]
            metrics = challenger_metrics(y_validation, probability)
            best_iteration = int(model.best_iteration)
            row = {
                "candidate_id": candidate["candidate_id"], "weight_strategy": candidate["weight_strategy"],
                "fold": fold["fold"], "train_years": f"{fold['train_start']}-{fold['train_end']}",
                "validation_years": f"{fold['validation_start']}-{fold['validation_end']}",
                "preprocessor_fit_years": f"{train['vintage_year'].min()}-{train['vintage_year'].max()}",
                "train_loans": len(train), "validation_loans": len(validation),
                "train_defaults": positives, "validation_defaults": int(y_validation.sum()),
                "scale_pos_weight": weight, "best_iteration": best_iteration,
                **metrics,
            }
            rows.append(row)
            candidate_dir = TUNING_PREDICTIONS / candidate["candidate_id"]
            candidate_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "loan_sequence_number": validation["loan_sequence_number"].to_numpy(),
                "vintage_year": validation["vintage_year"].to_numpy(),
                "default_12m": y_validation,
                "raw_probability": probability,
                "fold": fold["fold"],
            }).to_parquet(candidate_dir / f"fold_{fold['fold']}.parquet", index=False)
            print(
                f"  {candidate['candidate_id']}: auc={metrics['auc']:.6f} "
                f"pr={metrics['pr_auc']:.6f} ks={metrics['ks']:.6f} best={best_iteration}", flush=True,
            )
    fold_results = pd.DataFrame(rows)
    fold_results.to_csv(OUT / "tuning" / "candidate_fold_metrics.csv", index=False)
    metric_columns = ["auc", "pr_auc", "ks", "gini", "brier", "calibration_intercept", "calibration_slope", "best_iteration"]
    summary_rows = []
    for (candidate_id, strategy), group in fold_results.groupby(["candidate_id", "weight_strategy"]):
        row = {"candidate_id": candidate_id, "weight_strategy": strategy}
        for metric in metric_columns:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=0)
            row[f"{metric}_min"] = group[metric].min()
            row[f"{metric}_max"] = group[metric].max()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(
        ["auc_mean", "ks_mean", "auc_std", "candidate_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    summary.insert(0, "selection_rank", np.arange(1, len(summary) + 1))
    summary.to_csv(OUT / "tuning" / "candidate_summary.csv", index=False)
    selected_id = summary.iloc[0]["candidate_id"]
    selected_folds = fold_results[fold_results["candidate_id"].eq(selected_id)].copy()
    cv = selected_folds.rename(columns={
        "fold": "Fold", "train_years": "Train Years", "validation_years": "Validation Years",
        "train_loans": "Train Loans", "validation_loans": "Validation Loans",
        "train_defaults": "Train Defaults", "validation_defaults": "Validation Defaults",
        "auc": "AUC", "pr_auc": "PR-AUC", "ks": "KS", "gini": "Gini",
        "brier": "Brier", "best_iteration": "Best Iteration",
    })[[
        "Fold", "Train Years", "Validation Years", "Train Loans", "Validation Loans",
        "Train Defaults", "Validation Defaults", "AUC", "PR-AUC", "KS", "Gini",
        "Brier", "Best Iteration",
    ]]
    numeric = ["AUC", "PR-AUC", "KS", "Gini", "Brier", "Best Iteration"]
    aggregates = []
    for label, function in [("Mean", "mean"), ("Std", "std"), ("Min", "min"), ("Max", "max")]:
        row = {column: getattr(cv[column], function)(ddof=0) if function == "std" else getattr(cv[column], function)() for column in numeric}
        row.update({"Fold": label, "Train Years": "", "Validation Years": "", "Train Loans": np.nan, "Validation Loans": np.nan, "Train Defaults": np.nan, "Validation Defaults": np.nan})
        aggregates.append(row)
    cv = pd.concat([cv, pd.DataFrame(aggregates)], ignore_index=True)
    cv.to_csv(OUT / "cv" / "xgboost_temporal_cv.csv", index=False)
    oof = pd.concat([
        pd.read_parquet(TUNING_PREDICTIONS / selected_id / f"fold_{fold['fold']}.parquet")
        for fold in config["temporal_folds"]
    ], ignore_index=True).sort_values(["vintage_year", "loan_sequence_number"])
    oof.to_parquet(OOF_PATH, index=False)
    return fold_results, summary, selected_id, selected_folds, oof


def calibration_candidate(method: str):
    if method == "none":
        return IdentityCalibrator()
    if method == "platt":
        return PlattCalibrator()
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    raise ValueError(method)


def calibrator_fit(calibrator, method, probabilities, y):
    calibrator.fit(np.asarray(probabilities), np.asarray(y, dtype=int))
    return calibrator


def calibrator_predict(calibrator, method, probabilities):
    if method == "isotonic":
        return calibrator.predict(np.asarray(probabilities))
    return calibrator.predict(probabilities)


def select_calibration(oof: pd.DataFrame, config: dict):
    assert_development_calibration_frame(oof)
    cal_config = config["calibration"]
    fit = oof[oof["vintage_year"].between(*cal_config["fit_years"])]
    selection = oof[oof["vintage_year"].between(*cal_config["selection_years"])]
    rows, order = [], {name: i for i, name in enumerate(cal_config["candidates"])}
    for method in cal_config["candidates"]:
        calibrator = calibrator_fit(calibration_candidate(method), method, fit["raw_probability"], fit["default_12m"])
        probability = calibrator_predict(calibrator, method, selection["raw_probability"])
        rows.append({"method": method, "fit_years": "2012-2017", "selection_years": "2018-2019", "method_order": order[method], **challenger_metrics(selection["default_12m"], probability)})
    evidence = pd.DataFrame(rows)
    evidence["absolute_calibration_intercept"] = evidence["calibration_intercept"].abs()
    evidence = evidence.sort_values(["brier", "absolute_calibration_intercept", "method_order"]).reset_index(drop=True)
    evidence.insert(0, "selection_rank", np.arange(1, len(evidence) + 1))
    evidence.to_csv(OUT / "calibration" / "calibration_selection.csv", index=False)
    selected_method = evidence.iloc[0]["method"]
    final_calibrator = calibrator_fit(calibration_candidate(selected_method), selected_method, oof["raw_probability"], oof["default_12m"])
    oof = oof.copy()
    oof["calibrated_probability"] = calibrator_predict(final_calibrator, selected_method, oof["raw_probability"])
    metrics = pd.DataFrame([
        {"model": "XGBoost Raw", **challenger_metrics(oof["default_12m"], oof["raw_probability"])},
        {"model": "XGBoost Calibrated", **challenger_metrics(oof["default_12m"], oof["calibrated_probability"])},
    ])
    metrics.to_csv(OUT / "development" / "xgboost_oof_metrics.csv", index=False)
    oof.to_parquet(OOF_PATH, index=False)
    return selected_method, final_calibrator, evidence, oof, metrics


def calibration_plot(oof: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    maximum = 0.0
    for label, column in [("Raw", "raw_probability"), ("Calibrated", "calibrated_probability")]:
        work = oof[[column, "default_12m"]].copy()
        work["decile"] = pd.qcut(work[column].rank(method="first"), 10, labels=False)
        table = work.groupby("decile").agg(predicted=(column, "mean"), observed=("default_12m", "mean"))
        ax.plot(table["predicted"], table["observed"], marker="o", label=label)
        maximum = max(maximum, table.to_numpy().max())
    ax.plot([0, maximum], [0, maximum], "--", color="grey", label="45° reference")
    ax.set(xlabel="Predicted PD", ylabel="Observed default rate", title="Development temporal OOF calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / "development_oof_calibration.png", dpi=160)
    plt.close(fig)


def traditional_development_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    freeze = json.loads((PROJECT_ROOT / "outputs" / "phase3" / "model_freeze_manifest.json").read_text(encoding="utf-8"))
    pd_pipeline = joblib.load(PROJECT_ROOT / freeze["artifacts"]["pd_pipeline"]["path"])
    score_bundle = joblib.load(PROJECT_ROOT / freeze["artifacts"]["scorecard_bundle"]["path"])
    _, test = development_split(frame)
    y = test["default_12m"].astype(int)
    logistic_probability = pd_pipeline.predict_proba(test[list(PD_FEATURE_WHITELIST)])[:, 1]
    X_woe = transform.transform_to_woe(test, score_bundle["binning"])
    score_probability = score_bundle["model"].predict_proba(X_woe)[:, 1]
    return pd.DataFrame([
        {"model": "Logistic", "development_evidence": "Phase 2 stratified internal test", **challenger_metrics(y, logistic_probability)},
        {"model": "WOE Scorecard", "development_evidence": "Phase 2 stratified internal test", **challenger_metrics(y, score_probability)},
    ])


def native_importance(model, preprocessor) -> pd.DataFrame:
    feature_names = list(preprocessor.get_feature_names_out())
    booster = model.get_booster()
    rows = []
    for importance_type in ["gain", "weight", "cover"]:
        values = booster.get_score(importance_type=importance_type)
        for index, name in enumerate(feature_names):
            rows.append({
                "transformed_feature": name, "importance_type": importance_type,
                "importance": float(values.get(f"f{index}", 0.0)),
                "note": "Native XGBoost importance; not equivalent to SHAP attribution",
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "diagnostics" / "native_feature_importance.csv", index=False)
    return result


def main() -> None:
    ensure_dirs()
    assert_xgboost_feature_contract(PD_FEATURE_WHITELIST)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_search_config(config)
    frame = load_development()
    defaults = int(frame["default_12m"].sum())
    pd.DataFrame([{
        "sample": "development_2006_2019", "loans": len(frame), "defaults": defaults,
        "non_defaults": len(frame) - defaults, "prevalence": defaults / len(frame),
        "target": "default_12m", "features": len(PD_FEATURE_WHITELIST),
    }]).to_csv(OUT / "development" / "development_universe.csv", index=False)

    fold_results, candidate_summary, selected_id, selected_folds, oof = run_temporal_search(frame, config)
    selected_method, calibrator, calibration_evidence, oof, xgb_oof_metrics = select_calibration(oof, config)
    calibration_plot(oof)
    selected_candidate = next(item for item in config["candidates"] if item["candidate_id"] == selected_id)
    final_tree_count = int(np.median(selected_folds["best_iteration"].to_numpy() + 1))
    full_weight = class_weight_value(
        selected_candidate["weight_strategy"], len(frame) - defaults, defaults
    )
    final_parameters = candidate_params(
        selected_candidate, config, full_weight, n_estimators=final_tree_count, early_stopping=False
    )
    spec = {
        "spec_version": "phase4_xgboost_final_spec_v1",
        "created_before_forward_scoring_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase3_commit": git_head(),
        "development_vintages": [2006, 2019],
        "forward_benchmark_vintages": [2020, 2023],
        "forward_benchmark_label": "previously-opened forward benchmark",
        "target": "default_12m",
        "features": list(PD_FEATURE_WHITELIST),
        "preprocessing": {
            "numeric": "passthrough with NaN preserved for XGBoost native missing handling; no missing indicators",
            "categorical": "training-fitted one-hot encoding with handle_unknown=ignore",
            "fit_scope": "current temporal training fold during CV; all 2006-2019 for final model",
        },
        "hyperparameters": final_parameters,
        "selected_candidate_id": selected_id,
        "class_weight_strategy": selected_candidate["weight_strategy"],
        "scale_pos_weight_full_development": full_weight,
        "tree_count_rule": "integer median of development temporal-fold best_iteration + 1",
        "tree_count": final_tree_count,
        "calibration_method": selected_method,
        "calibration_selection": "fit 2012-2017 OOF; select on 2018-2019 OOF by Brier, then absolute intercept, then declared method order; refit selected method on all 2012-2019 OOF",
        "selection_rule": config["selection_rule"],
        "selected_temporal_cv": selected_folds.to_dict(orient="records"),
        "search_config_sha256": sha256_file(CONFIG_PATH),
        "random_state": 42,
        "prohibited_forward_use_before_freeze": ["fit", "refit", "tune", "early stopping", "feature selection", "class-weight selection", "calibration selection"],
    }
    FINAL_SPEC_PATH.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    spec_hash = sha256_file(FINAL_SPEC_PATH)
    print(f"FINAL_SPEC_FROZEN sha256={spec_hash} candidate={selected_id} calibration={selected_method}", flush=True)

    preprocessor_one = build_xgboost_preprocessor()
    X_all_one = preprocessor_one.fit_transform(frame[list(PD_FEATURE_WHITELIST)])
    y_all = frame["default_12m"].to_numpy(int)
    model_one = XGBClassifier(**final_parameters).fit(X_all_one, y_all, verbose=False)
    raw_one = model_one.predict_proba(X_all_one)[:, 1]
    calibrated_one = calibrator_predict(calibrator, selected_method, raw_one)

    preprocessor_two = build_xgboost_preprocessor()
    X_all_two = preprocessor_two.fit_transform(frame[list(PD_FEATURE_WHITELIST)])
    model_two = XGBClassifier(**final_parameters).fit(X_all_two, y_all, verbose=False)
    raw_two = model_two.predict_proba(X_all_two)[:, 1]
    prediction_hash_one = hashlib.sha256(np.asarray(raw_one, dtype=np.float64).tobytes()).hexdigest()
    prediction_hash_two = hashlib.sha256(np.asarray(raw_two, dtype=np.float64).tobytes()).hexdigest()
    if prediction_hash_one != prediction_hash_two or not np.array_equal(raw_one, raw_two):
        raise RuntimeError("Repeated final development fits are not prediction-deterministic.")

    preprocessor_path = ARTIFACT_DIR / "xgboost_preprocessor.joblib"
    model_path = ARTIFACT_DIR / "xgboost_pd.json"
    repeat_model_path = ARTIFACT_DIR / "xgboost_pd_repeat.json"
    calibrator_path = ARTIFACT_DIR / "xgboost_calibrator.joblib"
    joblib.dump(preprocessor_one, preprocessor_path, compress=3)
    model_one.save_model(model_path)
    model_two.save_model(repeat_model_path)
    joblib.dump({"method": selected_method, "calibrator": calibrator}, calibrator_path, compress=3)
    model_hash, repeat_model_hash = sha256_file(model_path), sha256_file(repeat_model_path)
    if model_hash != repeat_model_hash:
        raise RuntimeError("Repeated final XGBoost native model hashes differ.")

    development_scores = pd.DataFrame({
        "loan_sequence_number": frame["loan_sequence_number"].to_numpy(),
        "vintage_year": frame["vintage_year"].to_numpy(), "default_12m": y_all,
        "xgboost_raw_pd": raw_one, "xgboost_calibrated_pd": calibrated_one,
    })
    development_scores.to_parquet(DEV_SCORES_PATH, index=False)
    final_development = pd.DataFrame([
        {"model": "XGBoost Raw final in-sample diagnostic", **challenger_metrics(y_all, raw_one)},
        {"model": "XGBoost Calibrated final in-sample diagnostic", **challenger_metrics(y_all, calibrated_one)},
    ])
    final_development.to_csv(OUT / "development" / "final_fit_diagnostics.csv", index=False)
    traditional = traditional_development_metrics(frame)
    development_comparison = pd.concat([
        traditional,
        xgb_oof_metrics.assign(development_evidence="2012-2019 temporal out-of-fold"),
    ], ignore_index=True)
    development_comparison.to_csv(OUT / "development" / "development_model_comparison.csv", index=False)
    native_importance(model_one, preprocessor_one)

    artifacts = {
        "preprocessor": preprocessor_path,
        "xgboost_model": model_path,
        "xgboost_repeat_model": repeat_model_path,
        "calibrator": calibrator_path,
    }
    freeze = {
        "manifest_version": "phase4_xgboost_freeze_v1",
        "XGBOOST_FREEZE_TIMESTAMP": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase3_commit": git_head(), "xgboost_version": xgboost.__version__,
        "final_model_spec": FINAL_SPEC_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "final_model_spec_sha256": spec_hash, "feature_contract": list(PD_FEATURE_WHITELIST),
        "selected_candidate": selected_id, "calibration_method": selected_method,
        "prediction_reproducibility": {
            "exact_array_equal": True, "first_prediction_sha256": prediction_hash_one,
            "second_prediction_sha256": prediction_hash_two, "native_model_hashes_equal": True,
        },
        "artifacts": {
            name: {"path": path.relative_to(PROJECT_ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in artifacts.items()
        },
        "forward_scoring_policy": "After this timestamp, 2020-2023 may be transformed/scored/evaluated once; no XGBoost fit/refit/tuning/calibration changes.",
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(f"XGBOOST_FROZEN timestamp={freeze['XGBOOST_FREEZE_TIMESTAMP']} model_sha256={model_hash}")
    print(candidate_summary.head(7)[["selection_rank", "candidate_id", "auc_mean", "ks_mean", "pr_auc_mean", "brier_mean"]].to_string(index=False))
    print(development_comparison[["model", "development_evidence", "auc", "pr_auc", "ks", "brier", "calibration_intercept", "calibration_slope"]].to_string(index=False))


if __name__ == "__main__":
    main()
