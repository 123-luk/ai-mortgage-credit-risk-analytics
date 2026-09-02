"""Development-only Phase 6 EBM search, explanations, final fit, and freeze.

This module intentionally never reads the 2020-2023 forward manifest or panel.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
import interpret
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attribution import validate_attribution_record  # noqa: E402
from src.challenger import IdentityCalibrator, PlattCalibrator  # noqa: E402
from src.ebm import (  # noqa: E402
    ADDITIVITY_TOLERANCE,
    LEGAL_INTERACTION_PAIRS,
    PHASE5_SELECTION_SHA256,
    PRIMARY_EBM_FEATURES,
    assert_development_ebm_frame,
    ebm_metrics,
    interaction_acceptance,
    native_missing_audit,
    reconstruct_raw_score,
    sha256_file,
    temporal_split,
    validate_interactions,
    validate_search_config,
    verify_phase5_selection,
)


OUT = PROJECT_ROOT / "outputs" / "phase6"
CONFIG_PATH = PROJECT_ROOT / "config" / "ebm_search.json"
SELECTION_PATH = PROJECT_ROOT / "outputs" / "phase5" / "shap_feature_selection.json"
DEV_MANIFEST = PROJECT_ROOT / "data" / "processed" / "development_manifest.json"
PROCESSED = PROJECT_ROOT / "data" / "processed"
WORK = PROCESSED / "phase6_work"
CV_MODELS = WORK / "cv_models"
ARTIFACT_PATH = PROCESSED / "model_artifacts" / "ebm_pd.joblib"
OOF_PATH = PROCESSED / "phase6_ebm_oof_predictions.parquet"
DEV_PREDICTIONS = PROCESSED / "phase6_ebm_development_predictions.parquet"
SPEC_PATH = OUT / "final_ebm_spec.json"
FREEZE_PATH = OUT / "ebm_freeze_manifest.json"
EXPECTED_LOANS = 699_620
EXPECTED_DEFAULTS = 1_359


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=json_default) + "\n", encoding="utf-8")


def ensure_dirs() -> None:
    for name in [
        "cv", "tuning", "development", "calibration", "explainability/global",
        "explainability/local", "explainability/comparisons", "sensitivity", "forward", "stability",
    ]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    CV_MODELS.mkdir(parents=True, exist_ok=True)
    joblib_temp = WORK / "joblib_temp"
    joblib_temp.mkdir(parents=True, exist_ok=True)
    os.environ["JOBLIB_TEMP_FOLDER"] = str(joblib_temp)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_development() -> pd.DataFrame:
    manifest = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
    columns = [
        "loan_sequence_number", "vintage_year", "observation_complete_12m",
        "pd_target_eligible", "default_12m", *PRIMARY_EBM_FEATURES,
    ]
    frame = pd.concat([
        pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns)
        for part in manifest["partitions"]
    ], ignore_index=True)
    eligible = frame[
        frame["observation_complete_12m"].fillna(False) & frame["default_12m"].notna()
    ].copy()
    eligible["default_12m"] = eligible["default_12m"].astype(int)
    assert_development_ebm_frame(eligible)
    if len(eligible) != EXPECTED_LOANS or int(eligible["default_12m"].sum()) != EXPECTED_DEFAULTS:
        raise RuntimeError(
            f"Phase 6 universe mismatch: loans={len(eligible)}, defaults={int(eligible['default_12m'].sum())}"
        )
    return eligible


def write_integrity(frame: pd.DataFrame, selection: dict) -> dict:
    audit = native_missing_audit(frame)
    record = {
        "integrity_version": "phase6_selection_integrity_v1",
        "verified_at_utc": utc_now(),
        "selection_manifest": "outputs/phase5/shap_feature_selection.json",
        "selection_manifest_sha256": sha256_file(SELECTION_PATH),
        "expected_selection_manifest_sha256": PHASE5_SELECTION_SHA256,
        "hash_matches": True,
        "selected_features": list(PRIMARY_EBM_FEATURES),
        "selected_features_match": selection["selected_original_features"] == list(PRIMARY_EBM_FEATURES),
        "development_years": [2006, 2019],
        "loans": len(frame),
        "defaults": int(frame["default_12m"].sum()),
        "observation_complete_12m_required": True,
        "missing_policy": audit,
        "interpret_version": interpret.__version__,
        "forward_data_accessed": False,
    }
    write_json(OUT / "selection_integrity.json", record)
    return record


def model_params(candidate: dict, config: dict, features, interactions=()) -> dict:
    pairs = validate_interactions(interactions, primary=not interactions) if tuple(features) == PRIMARY_EBM_FEATURES else ()
    common = dict(config["common_parameters"])
    common["interactions"] = [list(pair) for pair in pairs] if pairs else 0
    params = {key: value for key, value in candidate.items() if key != "candidate_id"}
    params.update(common)
    params.update({
        "feature_names": list(features), "feature_types": ["continuous"] * len(features),
        "random_state": config["random_state"], "n_jobs": config["n_jobs"],
    })
    return params


def fit_model(train: pd.DataFrame, features, candidate: dict, config: dict, interactions=()):
    model = ExplainableBoostingClassifier(**model_params(candidate, config, features, interactions))
    # InterpretML explicitly warns that its built-in plot omits the separate missing bin.
    # Phase 6 records and exports that bin manually, so this expected warning is suppressed.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing values detected.*", category=UserWarning)
        model.fit(train[list(features)], train["default_12m"].to_numpy(int))
    return model


def run_variant(frame, config, candidate, variant_id, features=PRIMARY_EBM_FEATURES, interactions=()):
    rows, predictions = [], []
    model_dir = CV_MODELS / variant_id
    model_dir.mkdir(parents=True, exist_ok=True)
    for fold in config["temporal_folds"]:
        train, validation = temporal_split(frame, fold)
        print(
            f"{variant_id} fold={fold['fold']} train={len(train):,}/{int(train['default_12m'].sum()):,} "
            f"validation={len(validation):,}/{int(validation['default_12m'].sum()):,}", flush=True,
        )
        model = fit_model(train, features, candidate, config, interactions)
        probability = model.predict_proba(validation[list(features)])[:, 1]
        metrics = ebm_metrics(validation["default_12m"], probability)
        rows.append({
            "variant_id": variant_id, "candidate_id": candidate["candidate_id"],
            "interaction_count": len(interactions), "interactions": " | ".join(" x ".join(x) for x in interactions),
            "fold": fold["fold"], "train_years": f"{fold['train_start']}-{fold['train_end']}",
            "validation_years": f"{fold['validation_start']}-{fold['validation_end']}",
            "train_loans": len(train), "train_defaults": int(train["default_12m"].sum()),
            "validation_loans": len(validation), "validation_defaults": int(validation["default_12m"].sum()),
            **metrics,
        })
        predictions.append(pd.DataFrame({
            "loan_sequence_number": validation["loan_sequence_number"].to_numpy(),
            "vintage_year": validation["vintage_year"].to_numpy(),
            "default_12m": validation["default_12m"].to_numpy(int),
            "raw_probability": probability,
            "fold": fold["fold"],
        }))
        joblib.dump(model, model_dir / f"fold_{fold['fold']}.joblib")
        print(f"  auc={metrics['auc']:.6f} ks={metrics['ks']:.6f} brier={metrics['brier']:.8f}", flush=True)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


SUMMARY_METRICS = [
    "auc", "pr_auc", "ks", "gini", "brier", "calibration_intercept", "calibration_slope",
]


def summarize_folds(folds: pd.DataFrame) -> dict:
    result = {}
    for metric in SUMMARY_METRICS:
        result[f"{metric}_mean"] = float(folds[metric].mean())
        result[f"{metric}_std"] = float(folds[metric].std(ddof=0))
        result[f"{metric}_min"] = float(folds[metric].min())
        result[f"{metric}_max"] = float(folds[metric].max())
    return result


def write_primary_cv(folds: pd.DataFrame) -> None:
    cv = folds.rename(columns={
        "fold": "Fold", "train_years": "Train Years", "validation_years": "Validation Years",
        "train_loans": "Train Loans", "train_defaults": "Train Defaults",
        "validation_loans": "Validation Loans", "validation_defaults": "Validation Defaults",
        "auc": "AUC", "pr_auc": "PR-AUC", "ks": "KS", "gini": "Gini", "brier": "Brier",
        "calibration_intercept": "Calibration Intercept", "calibration_slope": "Calibration Slope",
    })
    columns = [
        "Fold", "Train Years", "Validation Years", "Train Loans", "Train Defaults",
        "Validation Loans", "Validation Defaults", "AUC", "PR-AUC", "KS", "Gini", "Brier",
        "Calibration Intercept", "Calibration Slope",
    ]
    cv = cv[columns]
    numeric = ["AUC", "PR-AUC", "KS", "Gini", "Brier", "Calibration Intercept", "Calibration Slope"]
    aggregates = []
    for label, method in [("Mean", "mean"), ("Std", "std"), ("Min", "min"), ("Max", "max")]:
        row = {name: getattr(cv[name], method)(ddof=0) if method == "std" else getattr(cv[name], method)() for name in numeric}
        row.update({"Fold": label, "Train Years": "", "Validation Years": ""})
        aggregates.append(row)
    pd.concat([cv, pd.DataFrame(aggregates)], ignore_index=True).to_csv(
        OUT / "cv" / "ebm_temporal_cv.csv", index=False
    )


def tune_main(frame, config):
    all_folds, oof_by_candidate = [], {}
    for candidate in config["candidates"]:
        folds, oof = run_variant(frame, config, candidate, f"main_{candidate['candidate_id']}")
        all_folds.append(folds)
        oof_by_candidate[candidate["candidate_id"]] = oof
    fold_table = pd.concat(all_folds, ignore_index=True)
    fold_table.to_csv(OUT / "tuning" / "candidate_fold_metrics.csv", index=False)
    rows = []
    for candidate_id, group in fold_table.groupby("candidate_id"):
        rows.append({"candidate_id": candidate_id, **summarize_folds(group)})
    summary = pd.DataFrame(rows).sort_values(
        ["auc_mean", "ks_mean", "auc_std", "candidate_id"], ascending=[False, False, True, True]
    ).reset_index(drop=True)
    summary.insert(0, "selection_rank", np.arange(1, len(summary) + 1))
    summary.to_csv(OUT / "tuning" / "candidate_summary.csv", index=False)
    selected_id = str(summary.iloc[0]["candidate_id"])
    selected_candidate = next(item for item in config["candidates"] if item["candidate_id"] == selected_id)
    selected_folds = fold_table[fold_table["candidate_id"].eq(selected_id)].copy()
    write_primary_cv(selected_folds)
    return selected_candidate, selected_folds, oof_by_candidate[selected_id], summary


def select_interactions(frame, config, candidate, main_folds, main_oof):
    policy = config["interaction_policy"]
    main_summary = summarize_folds(main_folds)
    summaries = [{
        "variant_id": "EBM-M", "interaction_count": 0, "interactions": "",
        "eligible_for_final": True, **main_summary,
    }]
    folds_all = [main_folds.assign(variant_id="EBM-M")]
    oofs = {0: main_oof}
    for count in [1, 2]:
        pairs = LEGAL_INTERACTION_PAIRS[:count]
        variant_id = f"EBM-I{count}"
        folds, oof = run_variant(frame, config, candidate, variant_id, interactions=pairs)
        summary = summarize_folds(folds)
        accepted, evidence = interaction_acceptance(main_summary, summary, policy)
        summaries.append({
            "variant_id": variant_id, "interaction_count": count,
            "interactions": " | ".join(" x ".join(x) for x in pairs),
            "eligible_for_final": accepted, **summary, **evidence,
        })
        folds_all.append(folds)
        oofs[count] = oof
    evidence_table = pd.DataFrame(summaries)
    evidence_table.to_csv(OUT / "tuning" / "interaction_selection.csv", index=False)
    pd.concat(folds_all, ignore_index=True).to_csv(OUT / "cv" / "ebm_interaction_temporal_cv.csv", index=False)
    accepted = evidence_table[evidence_table["eligible_for_final"] & evidence_table["interaction_count"].gt(0)]
    selected_count = int(accepted["interaction_count"].max()) if not accepted.empty else 0
    return LEGAL_INTERACTION_PAIRS[:selected_count], oofs[selected_count], evidence_table


def calibration_candidate(method: str):
    if method == "none":
        return IdentityCalibrator()
    if method == "platt":
        return PlattCalibrator()
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    raise ValueError(method)


def calibrator_predict(calibrator, method, probabilities):
    if method == "isotonic":
        return calibrator.predict(np.asarray(probabilities))
    return calibrator.predict(probabilities)


def select_calibration(oof: pd.DataFrame, config: dict):
    cal = config["calibration"]
    fit = oof[oof["vintage_year"].between(*cal["fit_years"])]
    selection = oof[oof["vintage_year"].between(*cal["selection_years"])]
    rows, order = [], {name: index for index, name in enumerate(cal["candidates"])}
    for method in cal["candidates"]:
        calibrator = calibration_candidate(method).fit(fit["raw_probability"], fit["default_12m"])
        probability = calibrator_predict(calibrator, method, selection["raw_probability"])
        metrics = ebm_metrics(selection["default_12m"], probability)
        rows.append({"method": method, "method_order": order[method], **metrics})
    evidence = pd.DataFrame(rows)
    evidence["absolute_calibration_intercept"] = evidence["calibration_intercept"].abs()
    evidence = evidence.sort_values(["brier", "absolute_calibration_intercept", "method_order"]).reset_index(drop=True)
    evidence.insert(0, "selection_rank", np.arange(1, len(evidence) + 1))
    evidence.to_csv(OUT / "calibration" / "calibration_selection.csv", index=False)
    method = str(evidence.iloc[0]["method"])
    calibrator = calibration_candidate(method).fit(oof["raw_probability"], oof["default_12m"])
    scored = oof.copy()
    scored["calibrated_probability"] = calibrator_predict(calibrator, method, scored["raw_probability"])
    metrics = pd.DataFrame([
        {"model": "Final EBM Raw", **ebm_metrics(scored["default_12m"], scored["raw_probability"])},
        {"model": "Final EBM Calibrated", **ebm_metrics(scored["default_12m"], scored["calibrated_probability"])},
    ])
    metrics.to_csv(OUT / "development" / "ebm_oof_metrics.csv", index=False)
    scored.to_parquet(OOF_PATH, index=False)
    calibration_deciles(scored)
    return method, calibrator, evidence, scored, metrics


def calibration_deciles(scored: pd.DataFrame) -> None:
    rows = []
    for label, column in [("Raw", "raw_probability"), ("Calibrated", "calibrated_probability")]:
        work = scored[[column, "default_12m"]].copy()
        work["risk_decile"] = pd.qcut(work[column].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        table = work.groupby("risk_decile").agg(
            loans=("default_12m", "size"), defaults=("default_12m", "sum"),
            predicted_pd=(column, "mean"), observed_default_rate=("default_12m", "mean"),
        ).reset_index()
        table.insert(0, "model", label)
        rows.append(table)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT / "calibration" / "development_oof_calibration_deciles.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, group in result.groupby("model"):
        ax.plot(group["predicted_pd"], group["observed_default_rate"], marker="o", label=label)
    maximum = result[["predicted_pd", "observed_default_rate"]].to_numpy().max()
    ax.plot([0, maximum], [0, maximum], "--", color="grey", label="45° reference")
    ax.set(title="EBM development temporal OOF calibration", xlabel="Predicted PD", ylabel="Observed default rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / "development_oof_calibration.png", dpi=160)
    plt.close(fig)


def run_sensitivity(frame, config, candidate):
    rows = []
    for variant, dropped in [("EBM-S1 drop LTV", "original_ltv"), ("EBM-S2 drop CLTV", "original_cltv")]:
        features = tuple(feature for feature in PRIMARY_EBM_FEATURES if feature != dropped)
        folds, _ = run_variant(frame, config, candidate, variant.replace(" ", "_"), features=features)
        rows.append({"variant": variant, "dropped_feature": dropped, "feature_count": len(features), **summarize_folds(folds)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "sensitivity" / "ltv_cltv_sensitivity.csv", index=False)
    return result


def global_explanations(model, frame):
    explanation = model.explain_global(name="Final frozen EBM")
    contributions = np.asarray(model.eval_terms(frame[list(PRIMARY_EBM_FEATURES)]), dtype=float)
    importances = np.asarray(model.term_importances(), dtype=float)
    rows = []
    main_shape_summaries = {}
    global_dir = OUT / "explainability" / "global"
    for index, term_name in enumerate(model.term_names_):
        term_values = contributions[:, index]
        rows.append({
            "term": term_name, "term_type": "main_effect" if len(model.term_features_[index]) == 1 else "interaction",
            "importance": importances[index], "score_min": float(np.min(term_values)),
            "score_max": float(np.max(term_values)), "contribution_range": float(np.ptp(term_values)),
            "mean_abs_contribution": float(np.mean(np.abs(term_values))),
        })
        data = explanation.data(index)
        if len(model.term_features_[index]) != 1:
            continue
        feature = term_name
        names = np.asarray(data["names"], dtype=float)
        scores = np.asarray(data["scores"], dtype=float)
        if len(names) == len(scores) + 1:
            coordinates = (names[:-1] + names[1:]) / 2
        elif len(names) == len(scores):
            coordinates = names
        else:
            raise RuntimeError(
                f"Unexpected EBM shape coordinate lengths for {feature}: names={len(names)}, scores={len(scores)}"
            )
        pd.DataFrame({"feature_value": coordinates, "score": scores}).to_csv(global_dir / f"shape_{feature}.csv", index=False)
        missing_score = float(np.asarray(model.term_scores_[index])[0])
        direction_rho = float(spearmanr(coordinates, scores).statistic) if len(np.unique(scores)) > 1 else 0.0
        largest_jump_index = int(np.argmax(np.abs(np.diff(scores)))) if len(scores) > 1 else 0
        main_shape_summaries[feature] = {
            "spearman_value_vs_score": direction_rho,
            "overall_direction": "higher values associated with higher EBM risk contribution" if direction_rho > 0 else "higher values associated with lower EBM risk contribution",
            "largest_absolute_adjacent_score_change": float(np.max(np.abs(np.diff(scores)))) if len(scores) > 1 else 0.0,
            "approximate_turning_region": float(coordinates[largest_jump_index]),
            "protective_score_min": float(scores.min()), "risk_score_max": float(scores.max()),
            "missing_bin_score": missing_score,
        }
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(coordinates, scores, linewidth=1.8)
        ax.axhline(0, color="grey", linestyle="--", linewidth=1)
        ax.set(title=f"EBM main effect: {feature}", xlabel=feature, ylabel="Raw-logit contribution")
        fig.tight_layout()
        fig.savefig(global_dir / f"shape_{feature}.png", dpi=160)
        plt.close(fig)
    importance = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    importance.to_csv(global_dir / "ebm_term_importance.csv", index=False)
    write_json(global_dir / "shape_interpretation.json", main_shape_summaries)
    return importance, main_shape_summaries, contributions


def shap_vs_ebm(frame, model, shape_summaries):
    shap_summary = pd.read_csv(PROJECT_ROOT / "outputs" / "phase5" / "diagnostics" / "dependence_summary.csv").set_index("feature")
    sample = frame.sample(n=min(50_000, len(frame)), random_state=42)
    term_values = pd.DataFrame(
        model.eval_terms(sample[list(PRIMARY_EBM_FEATURES)]), columns=model.term_names_, index=sample.index
    )
    rows = []
    for feature in PRIMARY_EBM_FEATURES:
        ebm_rho = float(spearmanr(sample[feature], term_values[feature], nan_policy="omit").statistic)
        shap_rho = float(shap_summary.loc[feature, "spearman_value_vs_shap"])
        direction_agreement = np.sign(ebm_rho) == np.sign(shap_rho)
        rows.append({
            "feature": feature, "xgboost_shap_spearman": shap_rho, "ebm_spearman": ebm_rho,
            "direction_agreement": bool(direction_agreement),
            "shap_approximate_jump_location": shap_summary.loc[feature, "approximate_jump_location"],
            "ebm_approximate_turning_region": shape_summaries[feature]["approximate_turning_region"],
            "threshold_region_agreement": "descriptively similar" if direction_agreement else "materially different direction",
            "comparison_scale_note": "rank/direction/shape only; raw contribution magnitudes are not compared",
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "explainability" / "shap_vs_ebm.csv", index=False)
    result.to_csv(OUT / "explainability" / "comparisons" / "shap_vs_ebm.csv", index=False)
    return result


def match_case(frame: pd.DataFrame, payload: dict) -> pd.Series:
    subset = frame[
        frame["vintage_year"].eq(payload["vintage_year"])
        & frame["default_12m"].eq(payload["actual_outcome"])
    ]
    for feature in PRIMARY_EBM_FEATURES:
        value = payload["raw_features"][feature]
        subset = subset[subset[feature].isna()] if value is None else subset[np.isclose(subset[feature], float(value), equal_nan=False)]
    if subset.empty:
        raise RuntimeError(f"Could not match anonymous {payload['case_id']} to development data.")
    return subset.iloc[0]


def local_explanations(frame, oof, calibrator, calibration_method, interactions, model_hash):
    rows = []
    local_dir = OUT / "explainability" / "local"
    for letter in "abcdef":
        shap_payload = json.loads((PROJECT_ROOT / "outputs" / "phase5" / "local" / f"case_{letter}.json").read_text(encoding="utf-8"))
        case = match_case(frame, shap_payload)
        fold = int(shap_payload["fold"])
        variant_id = f"EBM-I{len(interactions)}" if interactions else f"main_{json.loads(SPEC_PATH.read_text(encoding='utf-8'))['selected_candidate_id']}"
        model = joblib.load(CV_MODELS / variant_id / f"fold_{fold}.joblib")
        X = pd.DataFrame([case[list(PRIMARY_EBM_FEATURES)].to_dict()])
        intercept, term_frame, reconstructed, raw_score, error = reconstruct_raw_score(model, X)
        raw_pd = float(expit(raw_score[0]))
        calibrated_pd = float(calibrator_predict(calibrator, calibration_method, [raw_pd])[0])
        feature_items, interaction_items = [], []
        for term_name, contribution in term_frame.iloc[0].items():
            item = {
                "term": term_name, "contribution": float(contribution),
                "direction": "risk_increasing" if contribution > 0 else "protective" if contribution < 0 else "neutral",
            }
            if " & " in term_name:
                interaction_items.append(item)
            else:
                item["value"] = None if pd.isna(case[term_name]) else float(case[term_name])
                feature_items.append(item)
        positives = sorted(feature_items + interaction_items, key=lambda x: x["contribution"], reverse=True)
        negatives = sorted(feature_items + interaction_items, key=lambda x: x["contribution"])
        record = {
            "case_id": shap_payload["case_id"], "source": "development_temporal_oof_validation",
            "fold": fold, "vintage_year": int(case["vintage_year"]), "actual_outcome": int(case["default_12m"]),
            "model_type": "ebm", "model_version": model_hash, "calibrated_pd": calibrated_pd,
            "raw_pd": raw_pd, "raw_logit": float(raw_score[0]), "intercept": intercept,
            "feature_values": {feature: None if pd.isna(case[feature]) else float(case[feature]) for feature in PRIMARY_EBM_FEATURES},
            "feature_contributions": feature_items, "interaction_contributions": interaction_items,
            "top_risk_drivers": [x for x in positives if x["contribution"] > 0][:3],
            "protective_factors": [x for x in negatives if x["contribution"] < 0][:3],
            "reconstructed_raw_score": float(reconstructed[0]), "additivity_max_abs_error": error,
            "explanation_target": "raw_ebm_logit",
            "calibration_note": "Calibration is reported beside, but is not the target of, the additive decomposition.",
        }
        validate_attribution_record(record)
        write_json(local_dir / f"case_{letter}.json", record)
        labels = [item["term"] for item in feature_items + interaction_items]
        values = [item["contribution"] for item in feature_items + interaction_items]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        order = np.argsort(values)
        ax.barh(np.asarray(labels)[order], np.asarray(values)[order], color=["#b44" if np.asarray(values)[i] > 0 else "#3973ac" for i in order])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(title=f"{record['case_id']} EBM raw-logit contributions", xlabel="Contribution")
        fig.tight_layout()
        fig.savefig(local_dir / f"case_{letter}_contributions.png", dpi=160)
        plt.close(fig)
        shap_values = shap_payload["grouped_original_feature_shap"]
        shap_positive = [name for name, value in sorted(shap_values.items(), key=lambda x: x[1], reverse=True) if value > 0][:3]
        ebm_positive = [item["term"] for item in positives if item["contribution"] > 0][:3]
        selected_common = set(PRIMARY_EBM_FEATURES)
        direction_matches = sum(
            np.sign(shap_values[name]) == np.sign(next(item["contribution"] for item in feature_items if item["term"] == name))
            for name in selected_common
        )
        rows.append({
            "case_id": record["case_id"], "actual_outcome": record["actual_outcome"],
            "shap_top_3_risk_drivers": " | ".join(shap_positive), "ebm_top_3_risk_drivers": " | ".join(ebm_positive),
            "top_3_agreement_count": len(set(shap_positive) & set(ebm_positive)),
            "selected_feature_direction_agreement_count": direction_matches,
            "selected_feature_count": len(PRIMARY_EBM_FEATURES),
            "major_disagreement": "none" if direction_matches >= 5 else "review feature-level direction differences",
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT / "explainability" / "comparisons" / "local_shap_vs_ebm.csv", index=False)
    return comparison


def main() -> None:
    ensure_dirs()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_search_config(config)
    selection = verify_phase5_selection(SELECTION_PATH)
    frame = load_development()
    integrity = write_integrity(frame, selection)
    if ARTIFACT_PATH.exists() and SPEC_PATH.exists() and OOF_PATH.exists() and not FREEZE_PATH.exists():
        print("resuming post-fit explanation and freeze stage", flush=True)
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        bundle = joblib.load(ARTIFACT_PATH)
        final_model = bundle["model"]
        calibrator = bundle["calibrator"]
        calibration_method = bundle["calibration_method"]
        interactions = tuple(map(tuple, bundle["interactions"]))
        scored_oof = pd.read_parquet(OOF_PATH)
        model_hash = sha256_file(ARTIFACT_PATH)
        importance, shapes, _ = global_explanations(final_model, frame)
        shape_comparison = shap_vs_ebm(frame, final_model, shapes)
        local_comparison = local_explanations(
            frame, scored_oof, calibrator, calibration_method, interactions, model_hash
        )
        freeze = {
            "manifest_version": "phase6_ebm_freeze_v1", "EBM_FREEZE_TIMESTAMP": utc_now(),
            "phase5_selection_sha256": PHASE5_SELECTION_SHA256, "interpret_version": interpret.__version__,
            "final_model_spec": "outputs/phase6/final_ebm_spec.json", "final_model_spec_sha256": sha256_file(SPEC_PATH),
            "feature_contract": list(PRIMARY_EBM_FEATURES), "selected_variant": spec["selected_final_variant"],
            "interactions": [list(pair) for pair in interactions], "calibration_method": calibration_method,
            "random_state": config["random_state"], "development_metrics": spec["development_oof_metrics"],
            "artifact": {"path": "data/processed/model_artifacts/ebm_pd.joblib", "size_bytes": ARTIFACT_PATH.stat().st_size, "sha256": model_hash},
            "prediction_reproducibility": {"repeated_score_array_equal": np.array_equal(
                final_model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)].iloc[:10_000])[:, 1],
                final_model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)].iloc[:10_000])[:, 1],
            )},
            "forward_scoring_policy": "Only after this freeze may 2020-2023 be scored; fit/refit/tuning/recalibration are prohibited.",
        }
        write_json(FREEZE_PATH, freeze)
        print("PHASE6_DEVELOPMENT_FROZEN")
        print(json.dumps({
            "resumed_after_completed_fit": True, "variant": spec["selected_final_variant"],
            "artifact_sha256": model_hash, "shape_agreement": int(shape_comparison["direction_agreement"].sum()),
            "local_cases": len(local_comparison), "term_count": len(importance),
        }, indent=2, default=json_default))
        return
    selected_candidate, main_folds, main_oof, tuning = tune_main(frame, config)
    interactions, selected_oof, interaction_evidence = select_interactions(
        frame, config, selected_candidate, main_folds, main_oof
    )
    sensitivity = run_sensitivity(frame, config, selected_candidate)
    calibration_method, calibrator, calibration_evidence, scored_oof, development_metrics = select_calibration(
        selected_oof, config
    )
    selected_variant = f"EBM-I{len(interactions)}" if interactions else "EBM-M"
    spec = {
        "spec_version": "phase6_ebm_final_spec_v1", "created_before_forward_scoring_utc": utc_now(),
        "phase5_commit": git_head(), "phase5_selection_sha256": PHASE5_SELECTION_SHA256,
        "development_vintages": [2006, 2019], "forward_benchmark_vintages": [2020, 2023],
        "forward_benchmark_label": "previously-opened forward benchmark", "target": "default_12m",
        "primary_glass_box_model": "EBM-M", "selected_final_variant": selected_variant,
        "features": list(PRIMARY_EBM_FEATURES), "missing_policy": integrity["missing_policy"],
        "selected_candidate_id": selected_candidate["candidate_id"],
        "hyperparameters": model_params(selected_candidate, config, PRIMARY_EBM_FEATURES, interactions),
        "class_weighting": "unweighted", "interactions": [list(pair) for pair in interactions],
        "interaction_selection_rule": config["interaction_policy"],
        "interaction_selection_evidence": interaction_evidence.to_dict(orient="records"),
        "calibration_method": calibration_method, "calibration_policy": config["calibration"],
        "development_oof_metrics": development_metrics.to_dict(orient="records"),
        "random_state": config["random_state"], "search_config_sha256": sha256_file(CONFIG_PATH),
        "forward_use_before_freeze": False,
    }
    write_json(SPEC_PATH, spec)
    print(f"final fit variant={selected_variant} candidate={selected_candidate['candidate_id']}", flush=True)
    final_model = fit_model(frame, PRIMARY_EBM_FEATURES, selected_candidate, config, interactions)
    raw = final_model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)])[:, 1]
    calibrated = calibrator_predict(calibrator, calibration_method, raw)
    pd.DataFrame({
        "vintage_year": frame["vintage_year"].to_numpy(), "default_12m": frame["default_12m"].to_numpy(),
        "ebm_raw_pd": raw, "ebm_calibrated_pd": calibrated,
    }).to_parquet(DEV_PREDICTIONS, index=False)
    bundle = {
        "model": final_model, "calibrator": calibrator, "calibration_method": calibration_method,
        "features": list(PRIMARY_EBM_FEATURES), "interactions": [list(pair) for pair in interactions],
        "model_type": "interpretable_additive_boosting_model", "spec_path": "outputs/phase6/final_ebm_spec.json",
    }
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    model_hash = sha256_file(ARTIFACT_PATH)
    importance, shapes, _ = global_explanations(final_model, frame)
    shape_comparison = shap_vs_ebm(frame, final_model, shapes)
    local_comparison = local_explanations(
        frame, scored_oof, calibrator, calibration_method, interactions, model_hash
    )
    prediction_repeat_equal = np.array_equal(
        final_model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)].iloc[:10_000])[:, 1],
        final_model.predict_proba(frame[list(PRIMARY_EBM_FEATURES)].iloc[:10_000])[:, 1],
    )
    freeze = {
        "manifest_version": "phase6_ebm_freeze_v1", "EBM_FREEZE_TIMESTAMP": utc_now(),
        "phase5_selection_sha256": PHASE5_SELECTION_SHA256, "interpret_version": interpret.__version__,
        "final_model_spec": "outputs/phase6/final_ebm_spec.json", "final_model_spec_sha256": sha256_file(SPEC_PATH),
        "feature_contract": list(PRIMARY_EBM_FEATURES), "selected_variant": selected_variant,
        "interactions": [list(pair) for pair in interactions], "calibration_method": calibration_method,
        "random_state": config["random_state"], "development_metrics": development_metrics.to_dict(orient="records"),
        "artifact": {"path": "data/processed/model_artifacts/ebm_pd.joblib", "size_bytes": ARTIFACT_PATH.stat().st_size, "sha256": model_hash},
        "prediction_reproducibility": {"repeated_score_array_equal": prediction_repeat_equal},
        "forward_scoring_policy": "Only after this freeze may 2020-2023 be scored; fit/refit/tuning/recalibration are prohibited.",
    }
    write_json(FREEZE_PATH, freeze)
    print("PHASE6_DEVELOPMENT_FROZEN")
    print(json.dumps({
        "candidate": selected_candidate["candidate_id"], "interactions": interactions,
        "calibration": calibration_method, "artifact_sha256": model_hash,
        "tuning": tuning.to_dict(orient="records"), "sensitivity": sensitivity.to_dict(orient="records"),
        "shape_agreement": int(shape_comparison["direction_agreement"].sum()),
        "local_cases": len(local_comparison), "term_count": len(importance),
    }, indent=2, default=json_default))


if __name__ == "__main__":
    main()
