"""Score frozen Phase 2 models on forward OOT and build validation/stability outputs."""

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
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import scorecard, transform  # noqa: E402
from src.baselines import apply_grade_edges  # noqa: E402
from src.phase3 import (  # noqa: E402
    FrozenScorer,
    assert_oot_scoring_frame,
    categorical_psi_spec,
    decile_table,
    numeric_psi_spec,
    apply_psi_spec,
    psi_band,
    psi_value,
    validation_metrics,
    verify_frozen_artifacts,
)
from src.targets import PD_CATEGORICAL_FEATURES, PD_FEATURE_WHITELIST, PD_NUMERIC_FEATURES  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase3"
PROCESSED = PROJECT_ROOT / "data" / "processed"
FREEZE_PATH = OUT / "model_freeze_manifest.json"
OOT_MANIFEST_PATH = PROCESSED / "oot_manifest.json"
SCORES_PATH = PROCESSED / "oot_2020_2023_scores.parquet"


def ensure_dirs() -> None:
    for name in ["validation", "calibration", "stability", "lgd", "expected_loss"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def load_manifest_frame(path: Path, columns=None) -> pd.DataFrame:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return pd.concat(
        [pd.read_parquet(PROJECT_ROOT / row["partition"], columns=columns) for row in manifest["partitions"]],
        ignore_index=True,
    )


def sample_groups(frame: pd.DataFrame):
    for year in range(2020, 2024):
        yield str(year), frame[frame["vintage_year"] == year]
    yield "OOT pooled", frame


def plot_calibration(deciles: pd.DataFrame, model_slug: str) -> None:
    pooled = deciles[(deciles["model"] == model_slug) & (deciles["sample"] == "OOT pooled")]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(pooled["average_predicted_pd"], pooled["observed_default_rate"], marker="o", label="OOT deciles")
    maximum = max(pooled["average_predicted_pd"].max(), pooled["observed_default_rate"].max())
    ax.plot([0, maximum], [0, maximum], linestyle="--", color="grey", label="45° reference")
    ax.set(xlabel="Average predicted PD", ylabel="Observed default rate", title=f"{model_slug} OOT calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / f"{model_slug.lower().replace(' ', '_')}_calibration.png", dpi=160)
    plt.close(fig)


def plot_lift(frame: pd.DataFrame) -> None:
    work = frame.sort_values("pd_logistic", ascending=False).copy()
    work["population_share"] = np.arange(1, len(work) + 1) / len(work)
    total_defaults = work["default_12m"].sum()
    work["cumulative_default_share"] = work["default_12m"].cumsum() / total_defaults
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(work["population_share"], work["cumulative_default_share"], label="Frozen Logistic")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random")
    ax.set(xlabel="Population share (highest risk first)", ylabel="Cumulative default share", title="OOT cumulative gains")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration" / "logistic_cumulative_gains.png", dpi=160)
    plt.close(fig)


def pd_validation(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows, deciles = [], []
    for model, probability in [("Logistic", "pd_logistic"), ("Scorecard", "scorecard_pd")]:
        for sample, group in sample_groups(scored):
            row = validation_metrics(group["default_12m"].astype(int), group[probability], group["original_upb"])
            metric_rows.append({"model": model, "sample": sample, **row})
            deciles.append(decile_table(group, probability, sample, model))
    metrics = pd.DataFrame(metric_rows)
    decile = pd.concat(deciles, ignore_index=True)
    metrics.to_csv(OUT / "validation" / "pd_oot_metrics.csv", index=False)
    decile.to_csv(OUT / "calibration" / "pd_risk_deciles.csv", index=False)
    plot_calibration(decile, "Logistic")
    plot_calibration(decile, "Scorecard")
    plot_lift(scored)
    return metrics, decile


def internal_vs_oot(oot_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, path in [
        ("Logistic", PROJECT_ROOT / "outputs" / "phase2" / "pd" / "logistic_metrics.csv"),
        ("Scorecard", PROJECT_ROOT / "outputs" / "phase2" / "scorecard" / "scorecard_metrics.csv"),
    ]:
        internal = pd.read_csv(path).set_index("metric")["value"]
        base = {key: float(internal[key]) for key in ["auc", "gini", "ks", "brier", "calibration_intercept", "calibration_slope"]}
        rows.append({"model": model, "sample": "Internal Test", **base})
        for _, record in oot_metrics[oot_metrics["model"] == model].iterrows():
            rows.append({"model": model, "sample": record["sample"], **{key: record[key] for key in base}})
    result = pd.DataFrame(rows)
    for model in result["model"].unique():
        mask = result["model"].eq(model)
        base = result.loc[mask & result["sample"].eq("Internal Test")].iloc[0]
        result.loc[mask, "auc_change_vs_internal"] = result.loc[mask, "auc"] - base["auc"]
        result.loc[mask, "auc_degradation_pct"] = (base["auc"] - result.loc[mask, "auc"]) / base["auc"]
        result.loc[mask, "ks_change_vs_internal"] = result.loc[mask, "ks"] - base["ks"]
        result.loc[mask, "ks_degradation_pct"] = (base["ks"] - result.loc[mask, "ks"]) / base["ks"]
        result.loc[mask, "calibration_intercept_change"] = result.loc[mask, "calibration_intercept"] - base["calibration_intercept"]
        result.loc[mask, "calibration_slope_change"] = result.loc[mask, "calibration_slope"] - base["calibration_slope"]
    result.to_csv(OUT / "validation" / "pd_internal_vs_oot.csv", index=False)
    return result


def scorecard_stability(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grade_rows, distribution_rows = [], []
    for sample, group in sample_groups(scored):
        for grade, grade_group in group.groupby("grade", observed=True, sort=True):
            expected = grade_group["scorecard_pd"].sum()
            observed = int(grade_group["default_12m"].sum())
            grade_rows.append({
                "sample": sample, "grade": str(grade), "loans": len(grade_group),
                "score_mean": grade_group["score"].mean(), "predicted_pd": grade_group["scorecard_pd"].mean(),
                "observed_default_rate": grade_group["default_12m"].mean(),
                "expected_defaults": expected, "observed_defaults": observed,
                "observed_expected_ratio": observed / expected if expected else np.nan,
            })
        distribution_rows.append({
            "sample": sample, "loans": len(group), "score_mean": group["score"].mean(),
            "score_std": group["score"].std(), "score_p01": group["score"].quantile(.01),
            "score_p25": group["score"].quantile(.25), "score_median": group["score"].median(),
            "score_p75": group["score"].quantile(.75), "score_p99": group["score"].quantile(.99),
        })
    grades = pd.DataFrame(grade_rows)
    monotonic = []
    for sample, group in grades.groupby("sample", sort=False):
        ordered = group.sort_values("grade")
        rates = ordered["observed_default_rate"].to_numpy()
        violations = int(np.sum(np.diff(rates) < 0))
        monotonic.append({"sample": sample, "grade_order": "A (best) to H (worst)", "adjacent_monotonicity_violations": violations, "monotonic_observed_default_rate": violations == 0})
    grades.merge(pd.DataFrame(monotonic), on="sample", how="left").to_csv(OUT / "validation" / "scorecard_grade_validation.csv", index=False)
    distribution = pd.DataFrame(distribution_rows)
    distribution.to_csv(OUT / "validation" / "scorecard_score_distribution.csv", index=False)
    return grades, pd.DataFrame(monotonic)


def safe_lgd_metrics(model, group: pd.DataFrame) -> dict:
    positive = group["raw_lgd"].gt(0).astype(int)
    p_loss, severity, combined = model.predict_components(group)
    pos = positive.astype(bool).to_numpy()
    actual = group["model_lgd"].to_numpy(float)
    stage2_actual, stage2_pred = actual[pos], severity[pos]
    return {
        "stage1_sample_size": len(group),
        "stage1_positive_loss_rate": positive.mean(),
        "stage1_auc": roc_auc_score(positive, p_loss) if positive.nunique() == 2 else np.nan,
        "stage1_brier": brier_score_loss(positive, p_loss),
        "stage2_sample_size": int(pos.sum()),
        "stage2_mae": mean_absolute_error(stage2_actual, stage2_pred) if pos.any() else np.nan,
        "stage2_rmse": mean_squared_error(stage2_actual, stage2_pred) ** .5 if pos.any() else np.nan,
        "stage2_r2": r2_score(stage2_actual, stage2_pred) if pos.sum() >= 2 else np.nan,
        "combined_mae": mean_absolute_error(actual, combined),
        "combined_rmse": mean_squared_error(actual, combined) ** .5,
        "combined_r2": r2_score(actual, combined) if len(actual) >= 2 else np.nan,
        "actual_mean_lgd": actual.mean(),
        "predicted_mean_lgd": combined.mean(),
    }


def lgd_validation(full_oot: pd.DataFrame, model) -> pd.DataFrame:
    eligible = full_oot[full_oot["lgd_target_eligible"]].copy()
    rows, raw_rows = [], []
    for sample, group in sample_groups(eligible):
        rows.append({"sample": sample, **safe_lgd_metrics(model, group)})
        raw = group["raw_lgd"]
        raw_rows.append({
            "sample": sample, "sample_size": len(group), "raw_lgd_lt_0": int(raw.lt(0).sum()),
            "raw_lgd_eq_0": int(raw.eq(0).sum()), "raw_lgd_gt_0_le_1": int((raw.gt(0) & raw.le(1)).sum()),
            "raw_lgd_gt_1": int(raw.gt(1).sum()), "raw_lgd_mean": raw.mean(), "raw_lgd_median": raw.median(),
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "lgd" / "lgd_oot_metrics.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(OUT / "lgd" / "raw_lgd_distribution.csv", index=False)
    return result


def expected_loss(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = scored.copy()
    work["ead_for_el"] = work["original_upb"].astype(float)
    work["expected_loss"] = work["pd_logistic"] * work["lgd_predicted"] * work["ead_for_el"]
    rows, realized_rows = [], []
    for sample, group in sample_groups(work):
        ead = group["ead_for_el"]
        el = group["expected_loss"]
        rows.append({
            "sample": sample, "loans": len(group), "total_ead": ead.sum(),
            "average_predicted_pd": group["pd_logistic"].mean(), "exposure_weighted_predicted_pd": np.average(group["pd_logistic"], weights=ead),
            "average_predicted_lgd": group["lgd_predicted"].mean(), "exposure_weighted_predicted_lgd": np.average(group["lgd_predicted"], weights=ead),
            "total_expected_loss": el.sum(), "el_over_ead": el.sum() / ead.sum(),
        })
        realized = group[group["lgd_target_eligible"] & group["actual_loss"].notna()]
        predicted = realized["expected_loss"].sum()
        actual = realized["actual_loss"].sum()
        realized_rows.append({
            "sample": sample, "realized_subset_loans": len(realized), "predicted_expected_loss": predicted,
            "realized_actual_loss": actual, "realized_to_expected_ratio": actual / predicted if predicted else np.nan,
            "realized_minus_expected": actual - predicted,
            "interpretation": "cohort-level diagnostic only; ex-ante portfolio EL is not a loan-level realized-loss forecast",
        })
    summary, comparison = pd.DataFrame(rows), pd.DataFrame(realized_rows)
    summary.to_csv(OUT / "expected_loss" / "oot_expected_loss.csv", index=False)
    comparison.to_csv(OUT / "expected_loss" / "realized_loss_comparison.csv", index=False)
    return summary, comparison


def stability(development: pd.DataFrame, oot: pd.DataFrame, dev_scores: pd.DataFrame, oot_scores: pd.DataFrame):
    dev_eligible = development[development["pd_target_eligible"] & development["default_12m"].notna()].copy()
    feature_rows, detail_rows = [], []
    specs = {}
    for feature in PD_FEATURE_WHITELIST:
        spec = numeric_psi_spec(dev_eligible[feature]) if feature in PD_NUMERIC_FEATURES else categorical_psi_spec(dev_eligible[feature])
        specs[feature] = spec
        ref = apply_psi_spec(dev_eligible[feature], spec)
        for year in range(2020, 2024):
            comparison = oot_scores.loc[oot_scores["vintage_year"].eq(year), feature]
            cmp = apply_psi_spec(comparison, spec)
            value, detail = psi_value(ref, cmp)
            feature_rows.append({"feature": feature, "oot_year": year, "psi": value, "monitoring_band": psi_band(value), "bin_source": "development_2006_2019_only"})
            detail.insert(0, "oot_year", year)
            detail.insert(0, "feature", feature)
            detail_rows.append(detail)
    feature_psi = pd.DataFrame(feature_rows)
    feature_psi.to_csv(OUT / "stability" / "psi_by_feature_year.csv", index=False)
    pd.concat(detail_rows, ignore_index=True).to_csv(OUT / "stability" / "psi_bin_detail.csv", index=False)
    (OUT / "stability" / "psi_feature_bins.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")

    score_rows = []
    for metric, column, numeric in [("Logistic predicted PD", "pd_logistic", True), ("WOE Score", "score", True), ("Risk Grade", "grade", False)]:
        spec = numeric_psi_spec(dev_scores[column]) if numeric else categorical_psi_spec(dev_scores[column])
        ref = apply_psi_spec(dev_scores[column], spec)
        for year in range(2020, 2024):
            cmp = apply_psi_spec(oot_scores.loc[oot_scores["vintage_year"].eq(year), column], spec)
            value, _ = psi_value(ref, cmp)
            score_rows.append({"score_measure": metric, "oot_year": year, "psi": value, "monitoring_band": psi_band(value), "bin_source": "development_2006_2019_only"})
    score_psi = pd.DataFrame(score_rows)
    score_psi.to_csv(OUT / "stability" / "score_psi.csv", index=False)

    max_psi = feature_psi.groupby("feature")["psi"].max().sort_values(ascending=False)
    selected = list(dict.fromkeys([*max_psi.head(5).index, "credit_score", "original_ltv", "original_dti", "original_interest_rate"]))
    distribution_rows = []
    for feature in selected:
        for sample, series in [("development_2006_2019", dev_eligible[feature]), *[(str(year), oot_scores.loc[oot_scores["vintage_year"].eq(year), feature]) for year in range(2020, 2024)]]:
            numeric = pd.to_numeric(series, errors="coerce")
            distribution_rows.append({
                "feature": feature, "sample": sample, "count": len(series), "missing_pct": series.isna().mean(),
                "mean": numeric.mean() if feature in PD_NUMERIC_FEATURES else np.nan,
                "median": numeric.median() if feature in PD_NUMERIC_FEATURES else np.nan,
                "p05": numeric.quantile(.05) if feature in PD_NUMERIC_FEATURES else np.nan,
                "p25": numeric.quantile(.25) if feature in PD_NUMERIC_FEATURES else np.nan,
                "p75": numeric.quantile(.75) if feature in PD_NUMERIC_FEATURES else np.nan,
                "p95": numeric.quantile(.95) if feature in PD_NUMERIC_FEATURES else np.nan,
                "psi": feature_psi.loc[(feature_psi["feature"].eq(feature)) & (feature_psi["oot_year"].astype(str).eq(sample)), "psi"].squeeze() if sample != "development_2006_2019" else 0.0,
            })
        if feature in PD_NUMERIC_FEATURES:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for label, series in [("development", dev_eligible[feature]), *[(str(y), oot_scores.loc[oot_scores["vintage_year"].eq(y), feature]) for y in range(2020, 2024)]]:
                ax.hist(pd.to_numeric(series, errors="coerce").dropna(), bins=30, density=True, histtype="step", label=label)
            ax.set(title=f"Development vs OOT: {feature}", xlabel=feature, ylabel="Density")
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT / "stability" / f"distribution_{feature}.png", dpi=150)
            plt.close(fig)
    distributions = pd.DataFrame(distribution_rows)
    distributions.to_csv(OUT / "stability" / "feature_distribution_summary.csv", index=False)
    return feature_psi, score_psi, distributions


def vintage_stability(development: pd.DataFrame, dev_scores: pd.DataFrame, oot_scores: pd.DataFrame) -> pd.DataFrame:
    dev_columns = ["loan_sequence_number", "vintage_year", "default_12m", "credit_score", "original_ltv", "original_dti", "original_interest_rate", "original_upb"]
    dev = development[development["pd_target_eligible"] & development["default_12m"].notna()][dev_columns]
    dev = dev.merge(dev_scores[["loan_sequence_number", "pd_logistic", "score"]], on="loan_sequence_number", how="inner")
    oot = oot_scores[dev_columns + ["pd_logistic", "score"]]
    combined = pd.concat([dev, oot], ignore_index=True)
    rows = []
    for year, group in combined.groupby("vintage_year", sort=True):
        expected = group["pd_logistic"].sum()
        regime = "GFC-related" if year <= 2009 else "COVID" if year == 2020 else "Post-COVID" if year >= 2021 else "Development-other"
        rows.append({
            "vintage": year, "regime_label_descriptive_only": regime, "loan_count": len(group),
            "default_rate": group["default_12m"].mean(), "average_predicted_pd": group["pd_logistic"].mean(),
            "exposure_weighted_pd": np.average(group["pd_logistic"], weights=group["original_upb"]),
            "observed_expected_ratio": group["default_12m"].sum() / expected if expected else np.nan,
            "average_fico": group["credit_score"].mean(), "average_ltv": group["original_ltv"].mean(),
            "average_dti": group["original_dti"].mean(), "average_mortgage_rate": group["original_interest_rate"].mean(),
            "score_mean": group["score"].mean(), "score_p10": group["score"].quantile(.1), "score_median": group["score"].median(), "score_p90": group["score"].quantile(.9),
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "stability" / "vintage_2006_2023.csv", index=False)
    return result


def main() -> None:
    ensure_dirs()
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    before = verify_frozen_artifacts(PROJECT_ROOT, freeze)
    full_oot = load_manifest_frame(OOT_MANIFEST_PATH)
    assert_oot_scoring_frame(full_oot)
    eligible = full_oot[full_oot["pd_target_eligible"] & full_oot["default_12m"].notna()].copy()
    pd_pipeline = joblib.load(PROJECT_ROOT / freeze["artifacts"]["pd_pipeline"]["path"])
    score_bundle = joblib.load(PROJECT_ROOT / freeze["artifacts"]["scorecard_bundle"]["path"])
    lgd_model = joblib.load(PROJECT_ROOT / freeze["artifacts"]["lgd_hurdle"]["path"])
    scorer = FrozenScorer(pd_pipeline, score_bundle, lgd_model)
    scored = scorer.score(eligible, PD_FEATURE_WHITELIST, transform.transform_to_woe, scorecard.score_from_logit, apply_grade_edges)
    scored["risk_rank"] = scored["pd_logistic"].rank(method="first", ascending=False).astype(int)
    scored.to_parquet(SCORES_PATH, engine="pyarrow", compression="zstd", index=False)

    pd_metrics, _ = pd_validation(scored)
    internal = internal_vs_oot(pd_metrics)
    grades, monotonic = scorecard_stability(scored)
    lgd = lgd_validation(full_oot, lgd_model)
    el, realized = expected_loss(scored)

    dev_columns = list(dict.fromkeys(["loan_sequence_number", "vintage_year", "pd_target_eligible", "default_12m", *PD_FEATURE_WHITELIST]))
    development = load_manifest_frame(PROCESSED / "development_manifest.json", columns=dev_columns)
    dev_scores = pd.read_parquet(PROCESSED / "phase2_development_scores.parquet")
    feature_psi, score_psi, _ = stability(development, scored, dev_scores, scored)
    vintage_stability(development, dev_scores, scored)
    after = verify_frozen_artifacts(PROJECT_ROOT, freeze)
    if before != after:
        raise RuntimeError("Frozen artifacts changed during OOT scoring.")
    print(f"scored={len(scored):,} defaults={int(scored['default_12m'].sum()):,}")
    print(pd_metrics[pd_metrics["sample"].eq("OOT pooled")][["model", "auc", "ks", "brier", "calibration_intercept", "calibration_slope", "observed_expected_ratio"]].to_string(index=False))
    print("top_feature_psi")
    print(feature_psi.sort_values("psi", ascending=False).head(10).to_string(index=False))
    print("lgd_pooled")
    print(lgd[lgd["sample"].eq("OOT pooled")].to_string(index=False))
    print("el_pooled")
    print(el[el["sample"].eq("OOT pooled")].to_string(index=False))


if __name__ == "__main__":
    main()
