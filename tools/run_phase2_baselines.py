"""Fit Release 47 traditional PD, scorecard, LGD, EAD and EL baselines."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import metrics, scorecard, transform, woe  # noqa: E402
from src.baselines import (  # noqa: E402
    RANDOM_STATE,
    TwoStageLGDBaseline,
    apply_grade_edges,
    binary_metrics,
    build_pd_pipeline,
    development_split,
    fit_grade_edges,
)
from src.targets import (  # noqa: E402
    LGD_MODEL_CAP,
    PD_FEATURE_WHITELIST,
    assert_development_vintages,
    assert_pd_feature_whitelist,
)


OUT = PROJECT_ROOT / "outputs" / "phase2"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "development_manifest.json"
SCORES_PATH = PROJECT_ROOT / "data" / "processed" / "phase2_development_scores.parquet"
SCORECARD_FEATURES = [
    "credit_score", "original_ltv", "original_cltv", "original_dti",
    "original_interest_rate", "original_loan_term", "loan_purpose",
    "occupancy_status", "channel",
]


def load_development() -> pd.DataFrame:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = [PROJECT_ROOT / item["partition"] for item in manifest["partitions"]]
    columns = list(dict.fromkeys([
        "loan_sequence_number", "vintage_year", "pd_target_eligible", "default_12m",
        "observation_complete_12m", "ever_default", "lgd_target_eligible",
        "raw_lgd", "model_lgd", "ead_at_default", *PD_FEATURE_WHITELIST,
    ]))
    frame = pd.concat(
        [pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True
    )
    assert_development_vintages(frame["vintage_year"])
    if len(frame) != manifest["row_count"]:
        raise RuntimeError("Development row count does not match manifest.")
    return frame


def ensure_dirs() -> None:
    for name in ["pd", "scorecard", "lgd", "ead", "expected_loss"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def save_metrics(metrics_dict, path: Path) -> None:
    pd.DataFrame([{"metric": key, "value": value} for key, value in metrics_dict.items()]).to_csv(
        path, index=False
    )


def fit_pd(frame):
    assert_pd_feature_whitelist(PD_FEATURE_WHITELIST)
    train, test = development_split(frame)
    model = build_pd_pipeline()
    model.fit(train[list(PD_FEATURE_WHITELIST)], train["default_12m"].astype(int))
    train_probability = model.predict_proba(train[list(PD_FEATURE_WHITELIST)])[:, 1]
    test_probability = model.predict_proba(test[list(PD_FEATURE_WHITELIST)])[:, 1]
    result = binary_metrics(test["default_12m"].astype(int), test_probability)
    threshold = float(train["default_12m"].astype(int).mean())
    tn, fp, fn, tp = confusion_matrix(
        test["default_12m"].astype(int), test_probability >= threshold
    ).ravel()
    result.update({
        "train_n": len(train), "train_defaults": int(train["default_12m"].sum()),
        "test_n": len(test), "test_defaults": int(test["default_12m"].sum()),
        "operating_threshold_train_prevalence": threshold,
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "random_state": RANDOM_STATE,
    })
    save_metrics(result, OUT / "pd" / "logistic_metrics.csv")
    metrics.calibration_table(
        test["default_12m"].astype(int), test_probability
    ).to_csv(OUT / "pd" / "logistic_calibration.csv", index=False)
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["logit"].coef_[0]
    pd.DataFrame({
        "term": ["intercept", *feature_names],
        "coefficient": [model.named_steps["logit"].intercept_[0], *coefficients],
    }).to_csv(OUT / "pd" / "logistic_coefficients.csv", index=False)
    return model, train, test, result


def fit_scorecard(frame, train, test):
    assert_pd_feature_whitelist(SCORECARD_FEATURES)
    y_train = train["default_12m"].astype(int)
    y_test = test["default_12m"].astype(int)
    binning, iv_summary, woe_tables = woe.fit_binning(
        train, SCORECARD_FEATURES, y_train, max_bins=5
    )
    X_train = transform.transform_to_woe(train, binning)
    X_test = transform.transform_to_woe(test, binning)
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    test_probability = model.predict_proba(X_test)[:, 1]
    result = binary_metrics(y_test, test_probability)
    result.update({"train_n": len(train), "test_n": len(test), "features": len(SCORECARD_FEATURES)})
    save_metrics(result, OUT / "scorecard" / "scorecard_metrics.csv")
    iv_summary.to_csv(OUT / "scorecard" / "iv_summary.csv", index=False)
    woe_tables.to_csv(OUT / "scorecard" / "woe_tables.csv", index=False)
    coefficients = pd.Series(model.coef_[0], index=SCORECARD_FEATURES)
    pd.DataFrame({
        "term": ["intercept", *SCORECARD_FEATURES],
        "coefficient": [model.intercept_[0], *coefficients.values],
    }).to_csv(OUT / "scorecard" / "scorecard_coefficients.csv", index=False)

    factor, offset = scorecard.scaling_params(base_points=600, base_odds=50, pdo=20)
    points = scorecard.scorecard_points(
        binning, woe_tables, coefficients, model.intercept_[0], factor, offset
    )
    points.to_csv(OUT / "scorecard" / "scorecard_points.csv", index=False)
    train_scores = scorecard.score_from_logit(model.decision_function(X_train), factor, offset)
    grade_edges = fit_grade_edges(train_scores, n_grades=8)

    eligible = frame[frame["pd_target_eligible"] & frame["default_12m"].notna()].copy()
    X_all = transform.transform_to_woe(eligible, binning)
    eligible["scorecard_pd"] = model.predict_proba(X_all)[:, 1]
    eligible["score"] = scorecard.score_from_logit(model.decision_function(X_all), factor, offset)
    eligible["grade"] = apply_grade_edges(eligible["score"], grade_edges)
    master = scorecard.master_scale(
        eligible, "grade", "scorecard_pd", "default_12m", "original_upb", score_col="score"
    )
    master.to_csv(OUT / "scorecard" / "rating_master_scale.csv", index=False)
    eligible.groupby("grade", observed=True).agg(
        loans=("loan_sequence_number", "size"),
        score_min=("score", "min"), score_max=("score", "max"),
        score_mean=("score", "mean"), predicted_pd=("scorecard_pd", "mean"),
        observed_default_rate=("default_12m", "mean"),
    ).reset_index().to_csv(OUT / "scorecard" / "score_distribution.csv", index=False)
    pd.DataFrame([{
        "base_points": 600, "base_odds_good_to_bad": 50, "pdo": 20,
        "factor": factor, "offset": offset, "score_min": eligible["score"].min(),
        "score_max": eligible["score"].max(),
    }]).to_csv(OUT / "scorecard" / "scaling.csv", index=False)
    return model, binning, eligible[["loan_sequence_number", "scorecard_pd", "score", "grade"]], result


def fit_lgd(frame):
    eligible = frame[frame["lgd_target_eligible"]].copy()
    positive = eligible["raw_lgd"].gt(0).astype(int)
    train, test = train_test_split(
        eligible, test_size=0.30, stratify=positive, random_state=RANDOM_STATE
    )
    model = TwoStageLGDBaseline().fit(train)
    result = model.evaluate(test)
    result.update({
        "eligible_n": len(eligible), "train_n": len(train), "test_n": len(test),
        "raw_lgd_lt_0": int((eligible["raw_lgd"] < 0).sum()),
        "raw_lgd_eq_0": int((eligible["raw_lgd"] == 0).sum()),
        "raw_lgd_gt_0_le_1": int(((eligible["raw_lgd"] > 0) & (eligible["raw_lgd"] <= 1)).sum()),
        "raw_lgd_gt_1": int((eligible["raw_lgd"] > 1).sum()),
        "model_lgd_clipped_n": int(eligible["raw_lgd"].ne(eligible["model_lgd"]).sum()),
        "model_cap": LGD_MODEL_CAP,
    })
    save_metrics(result, OUT / "lgd" / "lgd_metrics.csv")
    eligible["raw_lgd"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).rename(
        "value"
    ).to_csv(OUT / "lgd" / "raw_lgd_distribution.csv")
    return model, result


def build_ead_el(frame, pd_model, scorecard_scores, lgd_model):
    eligible = frame[frame["pd_target_eligible"] & frame["default_12m"].notna()].copy()
    eligible["pd_logistic"] = pd_model.predict_proba(
        eligible[list(PD_FEATURE_WHITELIST)]
    )[:, 1]
    eligible = eligible.merge(scorecard_scores, on="loan_sequence_number", how="left")
    _, _, eligible["lgd_predicted"] = lgd_model.predict_components(eligible)
    eligible["ead_for_el"] = pd.to_numeric(eligible["original_upb"], errors="coerce")
    if eligible["ead_for_el"].isna().any() or (eligible["ead_for_el"] <= 0).any():
        raise RuntimeError("EL exposure contains missing/non-positive Original UPB.")
    eligible["expected_loss"] = (
        eligible["pd_logistic"] * eligible["lgd_predicted"] * eligible["ead_for_el"]
    )
    observed_ead = frame.loc[frame["ever_default"] & frame["ead_at_default"].notna(), "ead_at_default"]
    pd.DataFrame([{
        "ead_definition": "measured Current Actual UPB at first default; Zero Balance Removal UPB fallback",
        "observed_default_ead_count": len(observed_ead),
        "observed_default_ead_mean": observed_ead.mean(),
        "observed_default_ead_median": observed_ead.median(),
        "el_exposure_definition": "deterministic Original UPB at prediction anchor; not an ML EAD model",
        "el_exposure_count": len(eligible),
        "el_exposure_mean": eligible["ead_for_el"].mean(),
        "el_exposure_median": eligible["ead_for_el"].median(),
    }]).to_csv(OUT / "ead" / "ead_summary.csv", index=False)
    pd.DataFrame({
        "observed_ead_at_default": observed_ead.describe(
            percentiles=[.01, .05, .25, .5, .75, .95, .99]
        ),
        "deterministic_ead_for_el": eligible["ead_for_el"].describe(
            percentiles=[.01, .05, .25, .5, .75, .95, .99]
        ),
    }).to_csv(OUT / "ead" / "ead_distribution.csv")

    def portfolio_row(group, label):
        ead = group["ead_for_el"]
        return {
            "portfolio": label,
            "loans": len(group),
            "total_ead": ead.sum(),
            "average_pd": group["pd_logistic"].mean(),
            "exposure_weighted_pd": np.average(group["pd_logistic"], weights=ead),
            "average_lgd": group["lgd_predicted"].mean(),
            "exposure_weighted_lgd": np.average(group["lgd_predicted"], weights=ead),
            "total_expected_loss": group["expected_loss"].sum(),
            "el_over_ead": group["expected_loss"].sum() / ead.sum(),
        }

    portfolio = pd.DataFrame([portfolio_row(eligible, "development_2006_2019")])
    by_vintage = pd.DataFrame([
        portfolio_row(group, str(vintage))
        for vintage, group in eligible.groupby("vintage_year", sort=True)
    ])
    portfolio.to_csv(OUT / "expected_loss" / "portfolio_summary.csv", index=False)
    by_vintage.to_csv(OUT / "expected_loss" / "by_vintage.csv", index=False)
    eligible[[
        "loan_sequence_number", "vintage_year", "default_12m", "pd_logistic",
        "scorecard_pd", "score", "grade", "lgd_predicted", "ead_for_el",
        "expected_loss",
    ]].to_parquet(SCORES_PATH, engine="pyarrow", compression="zstd", index=False)
    return portfolio.iloc[0].to_dict(), eligible


def main() -> None:
    ensure_dirs()
    frame = load_development()
    pd_model, train, test, pd_result = fit_pd(frame)
    score_model, binning, scorecard_scores, score_result = fit_scorecard(frame, train, test)
    lgd_model, lgd_result = fit_lgd(frame)
    el_result, scored = build_ead_el(frame, pd_model, scorecard_scores, lgd_model)
    pd.DataFrame([
        {"model": "Statistical Logistic", **{key: pd_result[key] for key in ["auc", "gini", "ks", "brier", "calibration_intercept", "calibration_slope"]}},
        {"model": "WOE Logistic Scorecard", **{key: score_result[key] for key in ["auc", "gini", "ks", "brier", "calibration_intercept", "calibration_slope"]}},
    ]).to_csv(OUT / "pd" / "model_comparison.csv", index=False)
    summary = [
        "# Phase 2 Traditional Baseline Summary", "",
        f"Development loans: {len(frame):,}; PD-eligible: {len(scored):,}.", "",
        "| Model | AUC | Gini | KS | Brier | Calibration intercept | Calibration slope |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Statistical Logistic | {pd_result['auc']:.6f} | {pd_result['gini']:.6f} | {pd_result['ks']:.6f} | {pd_result['brier']:.8f} | {pd_result['calibration_intercept']:.6f} | {pd_result['calibration_slope']:.6f} |",
        f"| WOE Logistic Scorecard | {score_result['auc']:.6f} | {score_result['gini']:.6f} | {score_result['ks']:.6f} | {score_result['brier']:.8f} | {score_result['calibration_intercept']:.6f} | {score_result['calibration_slope']:.6f} |",
        "", "No champion is declared in Phase 2.", "",
        f"LGD eligible: {lgd_result['eligible_n']:,}; Stage 1 AUC: {lgd_result['stage1_auc']:.6f}; Stage 2 R²: {lgd_result['stage2_r2']:.6f}; combined R²: {lgd_result['combined_r2']:.6f}.",
        "", f"Total EAD: ${el_result['total_ead']:,.2f}; Total expected loss: ${el_result['total_expected_loss']:,.2f}; EL/EAD: {el_result['el_over_ead']:.6%}.",
        "", "EAD for EL is deterministic Original UPB, not a fitted EAD model. 2020–2023 were not loaded or scored.", "",
    ]
    (OUT / "BASELINE_SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"PD AUC={pd_result['auc']:.6f} scorecard AUC={score_result['auc']:.6f}")
    print(f"LGD eligible={lgd_result['eligible_n']} combined_R2={lgd_result['combined_r2']:.6f}")
    print(f"EL={el_result['total_expected_loss']:.2f} EAD={el_result['total_ead']:.2f}")


if __name__ == "__main__":
    main()
