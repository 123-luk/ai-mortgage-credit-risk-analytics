"""Score the frozen challenger on the previously-opened 2020-2023 benchmark.

This module is prediction-only: it never calls fit, early stopping, calibration
selection, feature selection, or hyperparameter selection.
"""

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
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.challenger import (  # noqa: E402
    FrozenXGBoostScorer,
    assert_spec_hash,
    challenger_metrics,
    sha256_file,
)
from src.phase3 import apply_psi_spec, numeric_psi_spec, psi_band, psi_value  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase4"
PROCESSED = PROJECT_ROOT / "data" / "processed"
FREEZE_PATH = OUT / "xgboost_freeze_manifest.json"
FORWARD_MANIFEST = PROCESSED / "oot_manifest.json"
FORWARD_PREDICTIONS = PROCESSED / "phase4_forward_predictions.parquet"
DEVELOPMENT_PREDICTIONS = PROCESSED / "phase4_development_predictions.parquet"
PHASE3_FORWARD_SCORES = PROCESSED / "oot_2020_2023_scores.parquet"


def ensure_dirs() -> None:
    for name in ["forward", "stability", "diagnostics", "calibration"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def verify_freeze(freeze: dict) -> dict[str, str]:
    assert_spec_hash(PROJECT_ROOT / freeze["final_model_spec"], freeze["final_model_spec_sha256"])
    hashes = {}
    for name, meta in freeze["artifacts"].items():
        path = PROJECT_ROOT / meta["path"]
        actual = sha256_file(path)
        if actual != meta["sha256"]:
            raise RuntimeError(f"Frozen XGBoost artifact changed: {name}")
        hashes[name] = actual
    return hashes


def load_forward() -> pd.DataFrame:
    manifest = json.loads(FORWARD_MANIFEST.read_text(encoding="utf-8"))
    frame = pd.concat([
        pd.read_parquet(PROJECT_ROOT / part["partition"])
        for part in manifest["partitions"]
    ], ignore_index=True)
    frame = frame[frame["pd_target_eligible"] & frame["default_12m"].notna()].copy()
    frame["default_12m"] = frame["default_12m"].astype(int)
    years = set(frame["vintage_year"].astype(int))
    if years != {2020, 2021, 2022, 2023}:
        raise RuntimeError(f"Forward benchmark coverage mismatch: {sorted(years)}")
    return frame


def sample_groups(frame: pd.DataFrame):
    for year in range(2020, 2024):
        yield str(year), frame[frame["vintage_year"].eq(year)]
    yield "Forward pooled", frame


def forward_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, column in [
        ("XGBoost Raw", "xgboost_raw_pd"),
        ("XGBoost Calibrated", "xgboost_calibrated_pd"),
    ]:
        for sample, group in sample_groups(scored):
            rows.append({"model": model, "sample": sample, **challenger_metrics(group["default_12m"], group[column])})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "forward" / "xgboost_forward_metrics.csv", index=False)
    return result


def calibration_outputs(scored: pd.DataFrame) -> None:
    rows = []
    fig, ax = plt.subplots(figsize=(7, 5))
    maximum = 0.0
    for model, column in [("Raw", "xgboost_raw_pd"), ("Calibrated", "xgboost_calibrated_pd")]:
        work = scored[[column, "default_12m"]].copy()
        work["risk_decile"] = pd.qcut(work[column].rank(method="first"), 10, labels=range(1, 11)).astype(int)
        table = work.groupby("risk_decile").agg(
            loans=("default_12m", "size"), predicted_pd=(column, "mean"),
            observed_default_rate=("default_12m", "mean"), defaults=("default_12m", "sum"),
        ).reset_index()
        table.insert(0, "model", model)
        rows.append(table)
        ax.plot(table["predicted_pd"], table["observed_default_rate"], marker="o", label=model)
        maximum = max(maximum, table[["predicted_pd", "observed_default_rate"]].to_numpy().max())
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT / "calibration" / "forward_calibration_deciles.csv", index=False)
    ax.plot([0, maximum], [0, maximum], "--", color="grey", label="45° reference")
    ax.set(xlabel="Predicted PD", ylabel="Observed default rate", title="Previously-opened forward benchmark calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / "forward_calibration.png", dpi=160)
    plt.close(fig)


def baseline_forward_metrics() -> pd.DataFrame:
    scored = pd.read_parquet(PHASE3_FORWARD_SCORES)
    rows = []
    for model, column in [("Logistic", "pd_logistic"), ("WOE Scorecard", "scorecard_pd")]:
        for sample, group in sample_groups(scored):
            rows.append({"model": model, "sample": sample, **challenger_metrics(group["default_12m"].astype(int), group[column])})
    return pd.DataFrame(rows)


def model_comparison(xgb_forward: pd.DataFrame) -> pd.DataFrame:
    development = pd.read_csv(OUT / "development" / "development_model_comparison.csv")
    development_rows = development.copy()
    development_rows.insert(1, "sample", "Development")
    development_rows.insert(2, "evaluation_design", development_rows.pop("development_evidence"))
    baseline = baseline_forward_metrics()
    forward = pd.concat([baseline, xgb_forward], ignore_index=True)
    forward.insert(2, "evaluation_design", "previously-opened forward benchmark; frozen scoring only")
    common = [
        "model", "sample", "evaluation_design", "loan_count", "defaults", "default_rate",
        "auc", "pr_auc", "baseline_pr_auc", "ks", "gini", "brier",
        "calibration_intercept", "calibration_slope", "mean_predicted_pd",
        "expected_defaults", "observed_expected_ratio",
    ]
    result = pd.concat([development_rows[common], forward[common]], ignore_index=True)
    result.to_csv(OUT / "MODEL_COMPARISON.csv", index=False)
    return result


def degradation(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ["Logistic", "WOE Scorecard", "XGBoost Raw", "XGBoost Calibrated"]:
        dev = comparison[(comparison["model"].eq(model)) & comparison["sample"].eq("Development")].iloc[0]
        forward = comparison[(comparison["model"].eq(model)) & comparison["sample"].eq("Forward pooled")].iloc[0]
        rows.append({
            "model": model, "development_evaluation_design": dev["evaluation_design"],
            "development_auc": dev["auc"], "forward_auc": forward["auc"], "auc_change": forward["auc"] - dev["auc"],
            "development_ks": dev["ks"], "forward_ks": forward["ks"], "ks_change": forward["ks"] - dev["ks"],
            "development_pr_auc": dev["pr_auc"], "forward_pr_auc": forward["pr_auc"], "pr_auc_change": forward["pr_auc"] - dev["pr_auc"],
            "development_calibration_intercept": dev["calibration_intercept"], "forward_calibration_intercept": forward["calibration_intercept"],
            "development_calibration_slope": dev["calibration_slope"], "forward_calibration_slope": forward["calibration_slope"],
            "comparison_caveat": "Traditional development uses a stratified random internal test; XGBoost uses temporal OOF evidence, so changes are descriptive rather than like-for-like causal estimates.",
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "forward" / "performance_degradation.csv", index=False)
    return result


def pd_stability(scored: pd.DataFrame) -> pd.DataFrame:
    development = pd.read_parquet(DEVELOPMENT_PREDICTIONS)
    rows = []
    for label, dev_col, forward_col in [
        ("XGBoost Raw PD", "xgboost_raw_pd", "xgboost_raw_pd"),
        ("XGBoost Calibrated PD", "xgboost_calibrated_pd", "xgboost_calibrated_pd"),
    ]:
        spec = numeric_psi_spec(development[dev_col])
        reference = apply_psi_spec(development[dev_col], spec)
        for year in range(2020, 2024):
            comparison = apply_psi_spec(scored.loc[scored["vintage_year"].eq(year), forward_col], spec)
            value, _ = psi_value(reference, comparison)
            rows.append({
                "model_score": label, "year": year, "psi": value, "monitoring_band": psi_band(value),
                "bin_source": "final 2006-2019 development predictions only",
            })
    result = pd.DataFrame(rows)
    logistic = pd.read_csv(PROJECT_ROOT / "outputs" / "phase3" / "stability" / "score_psi.csv")
    logistic = logistic[logistic["score_measure"].eq("Logistic predicted PD")].rename(columns={"oot_year": "year", "psi": "logistic_pd_psi"})
    comparison = result.merge(logistic[["year", "logistic_pd_psi"]], on="year", how="left")
    comparison.to_csv(OUT / "stability" / "xgboost_pd_psi.csv", index=False)
    return comparison


def rare_event_diagnostics(scored: pd.DataFrame):
    work = scored.sort_values("xgboost_raw_pd", ascending=False).reset_index(drop=True).copy()
    n, total_defaults = len(work), int(work["default_12m"].sum())
    work["risk_decile"] = np.minimum((np.arange(n) * 10 // n) + 1, 10)
    rows, cumulative = [], 0
    for decile, group in work.groupby("risk_decile", sort=True):
        defaults = int(group["default_12m"].sum())
        cumulative += defaults
        share = defaults / total_defaults
        rows.append({
            "risk_decile": decile, "loans": len(group), "defaults": defaults,
            "default_rate": group["default_12m"].mean(), "predicted_pd": group["xgboost_raw_pd"].mean(),
            "share_of_total_defaults": share, "cumulative_capture_rate": cumulative / total_defaults,
            "lift": group["default_12m"].mean() / work["default_12m"].mean(),
        })
    deciles = pd.DataFrame(rows)
    deciles.to_csv(OUT / "diagnostics" / "forward_risk_deciles.csv", index=False)
    capture_rows = []
    for percentile in [1, 5, 10]:
        count = int(np.ceil(n * percentile / 100))
        top = work.iloc[:count]
        defaults = int(top["default_12m"].sum())
        capture = defaults / total_defaults
        capture_rows.append({
            "top_risk_percent": percentile, "loans": count, "defaults": defaults,
            "default_capture_rate": capture, "lift": capture / (percentile / 100),
            "selection_basis": "frozen raw XGBoost PD rank",
        })
    capture = pd.DataFrame(capture_rows)
    capture.to_csv(OUT / "diagnostics" / "top_risk_capture.csv", index=False)
    return deciles, capture


def comparison_chart(comparison: pd.DataFrame) -> None:
    forward = comparison[comparison["sample"].isin(["2020", "2021", "2022", "2023", "Forward pooled"])]
    pivot = forward.pivot(index="sample", columns="model", values="auc").reindex(["2020", "2021", "2022", "2023", "Forward pooled"])
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set(title="Forward ROC-AUC by frozen model", ylabel="ROC-AUC", xlabel="Sample", ylim=(0.5, 0.9))
    ax.legend(fontsize=8)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(OUT / "diagnostics" / "forward_auc_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    before = verify_freeze(freeze)
    preprocessor = joblib.load(PROJECT_ROOT / freeze["artifacts"]["preprocessor"]["path"])
    model = XGBClassifier()
    model.load_model(PROJECT_ROOT / freeze["artifacts"]["xgboost_model"]["path"])
    calibrator_bundle = joblib.load(PROJECT_ROOT / freeze["artifacts"]["calibrator"]["path"])
    scorer = FrozenXGBoostScorer(preprocessor, model, calibrator_bundle["calibrator"])
    frame = load_forward()
    raw, calibrated = scorer.score(frame)
    scored = frame.copy()
    scored["xgboost_raw_pd"] = raw
    scored["xgboost_calibrated_pd"] = calibrated
    scored[[
        "loan_sequence_number", "vintage_year", "default_12m", "xgboost_raw_pd", "xgboost_calibrated_pd",
    ]].to_parquet(FORWARD_PREDICTIONS, index=False)
    metrics = forward_metrics(scored)
    calibration_outputs(scored)
    comparison = model_comparison(metrics)
    degradation(comparison)
    stability = pd_stability(scored)
    _, capture = rare_event_diagnostics(scored)
    comparison_chart(comparison)
    after = verify_freeze(freeze)
    if before != after:
        raise RuntimeError("Frozen XGBoost spec/artifacts changed during forward scoring.")
    print("forward_metrics")
    print(metrics[["model", "sample", "auc", "pr_auc", "ks", "brier", "calibration_intercept", "calibration_slope", "mean_predicted_pd", "default_rate", "observed_expected_ratio"]].to_string(index=False))
    print("stability")
    print(stability.to_string(index=False))
    print("capture")
    print(capture.to_string(index=False))


if __name__ == "__main__":
    main()
