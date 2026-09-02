"""Prediction-only scoring of the frozen Phase 6 EBM on 2020-2023."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ebm import (  # noqa: E402
    FrozenEBMScorer,
    PRIMARY_EBM_FEATURES,
    assert_spec_hash,
    ebm_metrics,
    sha256_file,
)


OUT = PROJECT_ROOT / "outputs" / "phase6"
PROCESSED = PROJECT_ROOT / "data" / "processed"
FREEZE_PATH = OUT / "ebm_freeze_manifest.json"
FREEZE_HASH_PATH = OUT / "ebm_freeze_manifest.sha256"
FORWARD_MANIFEST = PROCESSED / "oot_manifest.json"
FORWARD_PREDICTIONS = PROCESSED / "phase6_ebm_forward_predictions.parquet"
PHASE4_COMPARISON = PROJECT_ROOT / "outputs" / "phase4" / "MODEL_COMPARISON.csv"
EBM_DEV_METRICS = OUT / "development" / "ebm_oof_metrics.csv"


def ensure_dirs() -> None:
    for name in ["forward", "stability", "calibration", "development"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def verify_freeze(freeze: dict) -> str:
    expected_manifest_hash = FREEZE_HASH_PATH.read_text(encoding="utf-8").split()[0]
    if sha256_file(FREEZE_PATH) != expected_manifest_hash:
        raise RuntimeError("Frozen EBM manifest hash does not match its sidecar.")
    assert_spec_hash(PROJECT_ROOT / freeze["final_model_spec"], freeze["final_model_spec_sha256"])
    artifact = PROJECT_ROOT / freeze["artifact"]["path"]
    actual = sha256_file(artifact)
    if actual != freeze["artifact"]["sha256"]:
        raise RuntimeError("Frozen EBM artifact changed after development freeze.")
    if tuple(freeze["feature_contract"]) != PRIMARY_EBM_FEATURES:
        raise RuntimeError("Frozen EBM feature contract changed.")
    return actual


def load_forward() -> pd.DataFrame:
    manifest = json.loads(FORWARD_MANIFEST.read_text(encoding="utf-8"))
    columns = [
        "loan_sequence_number", "vintage_year", "observation_complete_12m",
        "pd_target_eligible", "default_12m", *PRIMARY_EBM_FEATURES,
    ]
    frame = pd.concat([
        pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns)
        for part in manifest["partitions"]
    ], ignore_index=True)
    frame = frame[
        frame["observation_complete_12m"].fillna(False) & frame["default_12m"].notna()
    ].copy()
    frame["default_12m"] = frame["default_12m"].astype(int)
    if set(frame["vintage_year"].astype(int)) != {2020, 2021, 2022, 2023}:
        raise RuntimeError("Forward benchmark must contain exactly 2020-2023.")
    return frame


def sample_groups(frame):
    for year in range(2020, 2024):
        yield str(year), frame[frame["vintage_year"].eq(year)]
    yield "Forward pooled", frame


def forward_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, column in [("EBM-M Raw", "ebm_raw_pd"), ("EBM-M Calibrated", "ebm_calibrated_pd")]:
        for sample, group in sample_groups(scored):
            rows.append({"model": model, "sample": sample, **ebm_metrics(group["default_12m"], group[column])})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "forward" / "ebm_forward_metrics.csv", index=False)
    return result


def calibration_outputs(scored: pd.DataFrame) -> None:
    rows = []
    for model, column in [("Raw", "ebm_raw_pd"), ("Calibrated", "ebm_calibrated_pd")]:
        for sample, group in sample_groups(scored):
            work = group[[column, "default_12m"]].copy()
            work["risk_decile"] = pd.qcut(
                work[column].rank(method="first"), 10, labels=range(1, 11)
            ).astype(int)
            table = work.groupby("risk_decile").agg(
                loans=("default_12m", "size"), defaults=("default_12m", "sum"),
                predicted_pd=(column, "mean"), observed_default_rate=("default_12m", "mean"),
            ).reset_index()
            table.insert(0, "sample", sample)
            table.insert(0, "model", model)
            rows.append(table)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT / "calibration" / "forward_calibration_deciles.csv", index=False)
    pooled = result[result["sample"].eq("Forward pooled")]
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, group in pooled.groupby("model"):
        ax.plot(group["predicted_pd"], group["observed_default_rate"], marker="o", label=label)
    maximum = pooled[["predicted_pd", "observed_default_rate"]].to_numpy().max()
    ax.plot([0, maximum], [0, maximum], "--", color="grey", label="45° reference")
    ax.set(title="Frozen EBM forward calibration", xlabel="Predicted PD", ylabel="Observed default rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / "forward_calibration.png", dpi=160)
    plt.close(fig)


def term_stability(model, scored: pd.DataFrame) -> pd.DataFrame:
    development = pd.read_csv(OUT / "explainability" / "global" / "ebm_term_importance.csv")
    rows = []
    for _, item in development.iterrows():
        rows.append({
            "sample": "Development", "year": "2006-2019", "term": item["term"],
            "mean_absolute_contribution": item["mean_abs_contribution"],
        })
    for year in range(2020, 2024):
        group = scored[scored["vintage_year"].eq(year)]
        values = np.asarray(model.eval_terms(group[list(PRIMARY_EBM_FEATURES)]), dtype=float)
        for index, term in enumerate(model.term_names_):
            rows.append({
                "sample": str(year), "year": year, "term": term,
                "mean_absolute_contribution": float(np.mean(np.abs(values[:, index]))),
            })
    result = pd.DataFrame(rows)
    result["rank"] = result.groupby("sample")["mean_absolute_contribution"].rank(
        method="first", ascending=False
    ).astype(int)
    result.to_csv(OUT / "stability" / "ebm_term_stability.csv", index=False)
    return result


MODEL_META = {
    "Logistic": (12, 0, "Linear Statistical", "raw"),
    "WOE Scorecard": (9, 0, "Traditional Scorecard", "raw"),
    "XGBoost Raw": (12, "many implicit tree interactions", "Black-box Tree Ensemble", "raw"),
    "XGBoost Calibrated": (12, "many implicit tree interactions", "Black-box Tree Ensemble", "isotonic"),
    "EBM-M Raw": (6, 0, "Glass-box Additive", "raw"),
    "EBM-M Calibrated": (6, 0, "Glass-box Additive", "platt"),
}


def model_comparison(ebm_forward: pd.DataFrame) -> pd.DataFrame:
    phase4 = pd.read_csv(PHASE4_COMPARISON)
    ebm_dev = pd.read_csv(EBM_DEV_METRICS).replace({
        "Final EBM Raw": "EBM-M Raw", "Final EBM Calibrated": "EBM-M Calibrated"
    })
    ebm_dev.insert(1, "sample", "Development")
    ebm_dev.insert(2, "evaluation_design", "2012-2019 temporal out-of-fold")
    ebm_forward = ebm_forward.copy()
    ebm_forward.insert(2, "evaluation_design", "previously-opened forward benchmark; frozen scoring only")
    common = [
        "model", "sample", "evaluation_design", "loan_count", "defaults", "default_rate",
        "auc", "pr_auc", "baseline_pr_auc", "ks", "gini", "brier",
        "calibration_intercept", "calibration_slope", "mean_predicted_pd",
        "expected_defaults", "observed_expected_ratio",
    ]
    result = pd.concat([phase4[common], ebm_dev[common], ebm_forward[common]], ignore_index=True)
    result["feature_count"] = result["model"].map(lambda x: MODEL_META[x][0])
    result["interaction_count"] = result["model"].map(lambda x: MODEL_META[x][1])
    result["interpretability_level"] = result["model"].map(lambda x: MODEL_META[x][2])
    result["calibration_method"] = result["model"].map(lambda x: MODEL_META[x][3])
    result.to_csv(OUT / "MODEL_COMPARISON.csv", index=False)
    return result


def frontier(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_META:
        dev = comparison[(comparison["model"].eq(model)) & comparison["sample"].eq("Development")].iloc[0]
        forward = comparison[(comparison["model"].eq(model)) & comparison["sample"].eq("Forward pooled")].iloc[0]
        rows.append({
            "model": model, "feature_count": MODEL_META[model][0], "model_type": MODEL_META[model][2],
            "development_auc": dev["auc"], "forward_auc": forward["auc"],
            "development_brier": dev["brier"], "forward_brier": forward["brier"],
            "development_calibration_slope": dev["calibration_slope"],
            "forward_calibration_slope": forward["calibration_slope"],
            "interaction_complexity": MODEL_META[model][1], "calibration_method": MODEL_META[model][3],
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "development" / "performance_interpretability_frontier.csv", index=False)
    ebm = result[result["model"].eq("EBM-M Calibrated")].iloc[0]
    xgb = result[result["model"].eq("XGBoost Calibrated")].iloc[0]
    pd.DataFrame([{
        "comparison": "EBM-M Calibrated vs XGBoost Calibrated",
        "original_candidate_features": 12, "ebm_features": 6, "feature_reduction_fraction": 0.5,
        "development_auc_delta_ebm_minus_xgboost": ebm["development_auc"] - xgb["development_auc"],
        "development_auc_ratio_ebm_over_xgboost": ebm["development_auc"] / xgb["development_auc"],
        "forward_auc_delta_ebm_minus_xgboost": ebm["forward_auc"] - xgb["forward_auc"],
        "forward_auc_ratio_ebm_over_xgboost": ebm["forward_auc"] / xgb["forward_auc"],
    }]).to_csv(OUT / "development" / "parsimony_result.csv", index=False)
    return result


def stability_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    models = ["Logistic", "XGBoost Calibrated", "EBM-M Calibrated"]
    result = comparison[
        comparison["model"].isin(models)
        & comparison["sample"].isin(["2020", "2021", "2022", "2023", "Forward pooled"])
    ][[
        "model", "sample", "auc", "ks", "calibration_slope", "observed_expected_ratio", "brier"
    ]].copy()
    result.to_csv(OUT / "stability" / "model_forward_stability.csv", index=False)
    return result


def main() -> None:
    ensure_dirs()
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    before = verify_freeze(freeze)
    bundle = joblib.load(PROJECT_ROOT / freeze["artifact"]["path"])
    scorer = FrozenEBMScorer(bundle["model"], bundle["calibrator"], bundle["calibration_method"])
    frame = load_forward()
    raw, calibrated = scorer.score(frame)
    scored = frame.copy()
    scored["ebm_raw_pd"] = raw
    scored["ebm_calibrated_pd"] = calibrated
    scored[[
        "loan_sequence_number", "vintage_year", "default_12m", "ebm_raw_pd", "ebm_calibrated_pd",
    ]].to_parquet(FORWARD_PREDICTIONS, index=False)
    metrics = forward_metrics(scored)
    calibration_outputs(scored)
    terms = term_stability(bundle["model"], scored)
    comparison = model_comparison(metrics)
    front = frontier(comparison)
    stability = stability_comparison(comparison)
    after = verify_freeze(freeze)
    if before != after:
        raise RuntimeError("Frozen EBM changed during forward scoring.")
    print("PHASE6_FORWARD_COMPLETE")
    print(metrics[[
        "model", "sample", "auc", "pr_auc", "ks", "gini", "brier",
        "calibration_intercept", "calibration_slope", "mean_predicted_pd",
        "default_rate", "observed_expected_ratio",
    ]].to_string(index=False))
    print(f"term_stability_rows={len(terms)} frontier_rows={len(front)} stability_rows={len(stability)}")


if __name__ == "__main__":
    main()
