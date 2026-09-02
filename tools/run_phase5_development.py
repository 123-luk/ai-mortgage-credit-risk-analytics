"""Development-only temporal OOF TreeSHAP analysis and feature-selection freeze."""

from __future__ import annotations

from dataclasses import dataclass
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
import shap
from scipy.special import expit
from scipy.stats import spearmanr
from xgboost import DMatrix, XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attribution import validate_attribution_record  # noqa: E402
from src.challenger import build_xgboost_preprocessor, sha256_file  # noqa: E402
from src.explainability import (  # noqa: E402
    ADDITIVITY_TOLERANCE,
    EXPLANATION_TARGET,
    assert_tree_shap_additivity,
    grouped_local_shap,
    select_original_features,
    selection_freeze_timestamp,
    transformed_feature_mapping,
    verify_source_artifacts,
    write_frozen_selection,
)
from src.targets import PD_FEATURE_WHITELIST, PD_NUMERIC_FEATURES  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase5"
PROCESSED = PROJECT_ROOT / "data" / "processed"
DEV_MANIFEST = PROCESSED / "development_manifest.json"
PHASE4_FREEZE = PROJECT_ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
PHASE4_SPEC = PROJECT_ROOT / "outputs" / "phase4" / "final_model_spec.json"
PHASE4_OOF = PROCESSED / "phase4_selected_oof_predictions.parquet"
PHASE4_NATIVE = PROJECT_ROOT / "outputs" / "phase4" / "diagnostics" / "native_feature_importance.csv"
INTEGRITY_PATH = OUT / "source_model_integrity.json"
SELECTION_PATH = OUT / "shap_feature_selection.json"
SELECTION_HASH_PATH = OUT / "shap_feature_selection.sha256"
RANDOM_STATE = 42
BATCH_SIZE = 5_000
PLOT_SAMPLE_PER_FOLD = 12_500
INTERACTION_SAMPLE_SIZE = 2_500


@dataclass
class FoldBundle:
    fold: int
    train_years: str
    validation_years: str
    validation: pd.DataFrame
    preprocessor: object
    model: XGBClassifier
    mapping: pd.DataFrame
    raw_probability: np.ndarray
    calibrated_probability: np.ndarray
    raw_margin: np.ndarray


def ensure_dirs() -> None:
    for name in ["development", "global", "stability", "diagnostics", "local", "interactions", "forward"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()


def load_development() -> pd.DataFrame:
    manifest = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))
    columns = list(PD_FEATURE_WHITELIST) + [
        "loan_sequence_number", "vintage_year", "pd_target_eligible", "default_12m",
    ]
    frame = pd.concat(
        [pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns) for part in manifest["partitions"]],
        ignore_index=True,
    )
    eligible = frame[frame["pd_target_eligible"].fillna(False) & frame["default_12m"].notna()].copy()
    years = set(eligible["vintage_year"].astype(int))
    if not years or min(years) != 2006 or max(years) != 2019 or any(year >= 2020 for year in years):
        raise RuntimeError(f"Development SHAP frame violates the 2006-2019 boundary: {sorted(years)}")
    return eligible.reset_index(drop=True)


def _fold_model_params(spec: dict, fold_spec: dict) -> dict:
    params = dict(spec["hyperparameters"])
    params["n_estimators"] = int(fold_spec["best_iteration"]) + 1
    params["scale_pos_weight"] = float(fold_spec["scale_pos_weight"])
    params.pop("early_stopping_rounds", None)
    return params


def rebuild_fold_models(frame: pd.DataFrame, spec: dict, calibrator) -> list[FoldBundle]:
    phase4_reference = pd.read_parquet(PHASE4_OOF)
    bundles = []
    for fold_spec in spec["selected_temporal_cv"]:
        fold = int(fold_spec["fold"])
        train_start, train_end = map(int, fold_spec["train_years"].split("-"))
        val_start, val_end = map(int, fold_spec["validation_years"].split("-"))
        train = frame[frame["vintage_year"].between(train_start, train_end)].copy()
        validation = frame[frame["vintage_year"].between(val_start, val_end)].copy().reset_index(drop=True)
        if train["vintage_year"].max() >= validation["vintage_year"].min():
            raise RuntimeError("Temporal SHAP fold contains future leakage.")
        preprocessor = build_xgboost_preprocessor()
        X_train = preprocessor.fit_transform(train[list(PD_FEATURE_WHITELIST)])
        X_validation = preprocessor.transform(validation[list(PD_FEATURE_WHITELIST)])
        model = XGBClassifier(**_fold_model_params(spec, fold_spec))
        model.fit(X_train, train["default_12m"].to_numpy(int), verbose=False)
        raw = model.predict_proba(X_validation)[:, 1]
        margin = model.get_booster().predict(DMatrix(X_validation), output_margin=True)
        if not np.allclose(raw, expit(margin), atol=2e-7, rtol=2e-6):
            raise RuntimeError(f"Fold {fold} raw probability does not match logistic(raw margin).")
        reference = phase4_reference[phase4_reference["fold"].eq(fold)][
            ["loan_sequence_number", "raw_probability"]
        ]
        audit = validation[["loan_sequence_number"]].assign(rebuilt_raw=raw).merge(
            reference, on="loan_sequence_number", how="left", validate="one_to_one"
        )
        max_diff = float(np.max(np.abs(audit["rebuilt_raw"] - audit["raw_probability"])))
        if audit["raw_probability"].isna().any() or max_diff > 2e-7:
            raise RuntimeError(f"Fold {fold} reconstruction differs from frozen Phase 4 OOF predictions: {max_diff}")
        calibrated = np.asarray(calibrator.predict(raw), dtype=float)
        mapping = transformed_feature_mapping(preprocessor)
        bundles.append(FoldBundle(
            fold=fold,
            train_years=fold_spec["train_years"],
            validation_years=fold_spec["validation_years"],
            validation=validation,
            preprocessor=preprocessor,
            model=model,
            mapping=mapping,
            raw_probability=raw,
            calibrated_probability=calibrated,
            raw_margin=margin,
        ))
        print(
            f"rebuilt fold={fold} train={fold_spec['train_years']} validation={fold_spec['validation_years']} "
            f"rows={len(validation):,} transformed={len(mapping)} phase4_max_probability_diff={max_diff:.3e}",
            flush=True,
        )
    return bundles


def select_local_cases(bundles: list[FoldBundle]) -> dict[tuple[int, int], str]:
    records = []
    for bundle in bundles:
        records.append(pd.DataFrame({
            "fold": bundle.fold,
            "position": np.arange(len(bundle.validation)),
            "actual": bundle.validation["default_12m"].to_numpy(int),
            "raw_probability": bundle.raw_probability,
            "missing_dti": bundle.validation["original_dti"].isna().to_numpy(),
        }))
    cases = pd.concat(records, ignore_index=True)
    used: set[tuple[int, int]] = set()
    chosen: dict[tuple[int, int], str] = {}

    def choose(label: str, candidates: pd.DataFrame, sort_column: str, ascending: bool) -> None:
        available = candidates[~candidates.apply(lambda row: (int(row["fold"]), int(row["position"])) in used, axis=1)]
        if available.empty:
            raise RuntimeError(f"No eligible development OOF observation for {label}.")
        row = available.sort_values([sort_column, "fold", "position"], ascending=[ascending, True, True]).iloc[0]
        key = (int(row["fold"]), int(row["position"]))
        used.add(key)
        chosen[key] = label

    choose("Case A", cases[cases["actual"].eq(1)], "raw_probability", False)
    choose("Case B", cases[cases["actual"].eq(0)], "raw_probability", False)
    choose("Case C", cases[cases["actual"].eq(1)], "raw_probability", True)
    choose("Case D", cases[cases["actual"].eq(0)], "raw_probability", True)
    median_probability = float(cases["raw_probability"].median())
    median_candidates = cases.assign(distance=(cases["raw_probability"] - median_probability).abs())
    choose("Case E", median_candidates, "distance", True)
    missing = cases[cases["missing_dti"]].assign(distance=lambda x: (x["raw_probability"] - median_probability).abs())
    choose("Case F", missing, "distance", True)
    return chosen


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def save_local_case(
    bundle: FoldBundle,
    position: int,
    case_id: str,
    grouped_values: np.ndarray,
    base_value: float,
    additivity_error: float,
    model_hash: str,
) -> dict:
    raw_features = {feature: _json_value(bundle.validation.iloc[position][feature]) for feature in PD_FEATURE_WHITELIST}
    contributions = [
        {"feature": feature, "value": raw_features[feature], "shap_value": float(value)}
        for feature, value in zip(PD_FEATURE_WHITELIST, grouped_values)
    ]
    positive = sorted((item for item in contributions if item["shap_value"] > 0), key=lambda x: -x["shap_value"])[:5]
    protective = sorted((item for item in contributions if item["shap_value"] < 0), key=lambda x: x["shap_value"])[:5]
    risk_drivers = [{**item, "direction": "risk_increasing"} for item in positive]
    protective_factors = [{**item, "direction": "protective"} for item in protective]
    record = {
        "model_version": model_hash,
        "calibrated_pd": float(bundle.calibrated_probability[position]),
        "raw_model_probability": float(bundle.raw_probability[position]),
        "raw_model_margin": float(bundle.raw_margin[position]),
        "risk_grade": "not_assigned_phase5",
        "top_risk_drivers": risk_drivers,
        "protective_factors": protective_factors,
        "explanation_target": EXPLANATION_TARGET,
    }
    validate_attribution_record(record)
    payload = {
        "case_id": case_id,
        "source": "development_temporal_oof_validation",
        "fold": bundle.fold,
        "vintage_year": int(bundle.validation.iloc[position]["vintage_year"]),
        "actual_outcome": int(bundle.validation.iloc[position]["default_12m"]),
        "raw_features": raw_features,
        "shap_base_value": float(base_value),
        "grouped_original_feature_shap": {feature: float(value) for feature, value in zip(PD_FEATURE_WHITELIST, grouped_values)},
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "additivity_max_abs_error": float(additivity_error),
        **record,
        "calibration_note": "Calibrated PD is reported beside the explanation; TreeSHAP decomposes only the raw XGBoost margin.",
    }
    (OUT / "local" / f"{case_id.lower().replace(' ', '_')}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    explanation = shap.Explanation(
        values=np.asarray(grouped_values),
        base_values=float(base_value),
        feature_names=list(PD_FEATURE_WHITELIST),
    )
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    fig.suptitle(f"{case_id}: development OOF raw-margin attribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "local" / f"{case_id.lower().replace(' ', '_')}_waterfall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "case_id": case_id,
        "fold": bundle.fold,
        "vintage_year": int(bundle.validation.iloc[position]["vintage_year"]),
        "actual_outcome": int(bundle.validation.iloc[position]["default_12m"]),
        "raw_model_probability": float(bundle.raw_probability[position]),
        "calibrated_pd": float(bundle.calibrated_probability[position]),
        "raw_model_margin": float(bundle.raw_margin[position]),
        "base_value": float(base_value),
        "additivity_error": float(additivity_error),
        "top_risk_drivers": " | ".join(item["feature"] for item in risk_drivers),
        "top_protective_drivers": " | ".join(item["feature"] for item in protective_factors),
        "explanation_target": EXPLANATION_TARGET,
    }


def run_oof_shap(bundles: list[FoldBundle], local_cases: dict[tuple[int, int], str], model_hash: str):
    fold_original_rows = []
    transformed_accumulators = []
    pooled_grouped_abs = [[] for _ in PD_FEATURE_WHITELIST]
    representative_shap = []
    representative_features = []
    local_rows = []
    additivity_rows = []
    for bundle in bundles:
        X = bundle.preprocessor.transform(bundle.validation[list(PD_FEATURE_WHITELIST)])
        explainer = shap.TreeExplainer(
            bundle.model, model_output="raw", feature_perturbation="tree_path_dependent"
        )
        # SHAP 0.52 initializes this value lazily on the first explanation call.
        # Read it after shap_values() and require it to remain stable by batch.
        base_value = None
        transformed_sum_abs = np.zeros(X.shape[1], dtype=np.float64)
        transformed_sum_signed = np.zeros(X.shape[1], dtype=np.float64)
        grouped_abs = np.empty((len(bundle.validation), len(PD_FEATURE_WHITELIST)), dtype=np.float32)
        rng = np.random.default_rng(RANDOM_STATE + bundle.fold)
        sample_size = min(PLOT_SAMPLE_PER_FOLD, len(bundle.validation))
        sample_positions = np.sort(rng.choice(len(bundle.validation), size=sample_size, replace=False))
        sample_mask = np.zeros(len(bundle.validation), dtype=bool)
        sample_mask[sample_positions] = True
        fold_max_error = 0.0
        for start in range(0, len(bundle.validation), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(bundle.validation))
            X_batch = X[start:stop]
            values = np.asarray(explainer.shap_values(X_batch, check_additivity=True), dtype=np.float64)
            current_base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            if base_value is None:
                base_value = current_base
            elif not np.isclose(base_value, current_base, atol=1e-12, rtol=0):
                raise RuntimeError(f"Fold {bundle.fold} TreeSHAP base value changed across batches.")
            error = assert_tree_shap_additivity(
                current_base, values, bundle.raw_margin[start:stop], ADDITIVITY_TOLERANCE
            )
            fold_max_error = max(fold_max_error, error)
            transformed_sum_abs += np.abs(values).sum(axis=0)
            transformed_sum_signed += values.sum(axis=0)
            grouped = grouped_local_shap(values, bundle.mapping)
            grouped_abs[start:stop] = np.abs(grouped).astype(np.float32)
            in_sample = sample_mask[start:stop]
            if in_sample.any():
                representative_shap.append(grouped[in_sample].astype(np.float32))
                representative_features.append(
                    bundle.validation.iloc[start:stop].loc[in_sample, list(PD_FEATURE_WHITELIST)].reset_index(drop=True)
                )
            for position in range(start, stop):
                key = (bundle.fold, position)
                if key in local_cases:
                    row_error = assert_tree_shap_additivity(
                        current_base, values[position - start:position - start + 1],
                        bundle.raw_margin[position:position + 1], ADDITIVITY_TOLERANCE,
                    )
                    local_rows.append(save_local_case(
                        bundle, position, local_cases[key], grouped[position - start], current_base,
                        row_error, model_hash,
                    ))
        mapping = bundle.mapping.copy()
        mapping["fold"] = bundle.fold
        mapping["validation_rows"] = len(bundle.validation)
        mapping["sum_abs_shap"] = transformed_sum_abs
        mapping["sum_signed_shap"] = transformed_sum_signed
        mapping["mean_abs_shap"] = transformed_sum_abs / len(bundle.validation)
        mapping["mean_signed_shap"] = transformed_sum_signed / len(bundle.validation)
        transformed_accumulators.append(mapping)
        for index, feature in enumerate(PD_FEATURE_WHITELIST):
            columns = bundle.mapping.loc[bundle.mapping["original_feature"].eq(feature), "transformed_position"].to_numpy(int)
            fold_original_rows.append({
                "fold": bundle.fold,
                "train_years": bundle.train_years,
                "validation_years": bundle.validation_years,
                "validation_rows": len(bundle.validation),
                "original_feature": feature,
                "mean_abs_shap": float(transformed_sum_abs[columns].sum() / len(bundle.validation)),
                "mean_signed_shap": float(transformed_sum_signed[columns].sum() / len(bundle.validation)),
                "median_abs_grouped_local_shap": float(np.median(grouped_abs[:, index])),
            })
            pooled_grouped_abs[index].append(grouped_abs[:, index].copy())
        additivity_rows.append({
            "fold": bundle.fold,
            "rows_checked": len(bundle.validation),
            "tolerance": ADDITIVITY_TOLERANCE,
            "max_abs_error": fold_max_error,
            "passed": fold_max_error <= ADDITIVITY_TOLERANCE,
            "explanation_target": EXPLANATION_TARGET,
        })
        print(f"TreeSHAP fold={bundle.fold} rows={len(bundle.validation):,} max_additivity_error={fold_max_error:.3e}", flush=True)

    fold_original = pd.DataFrame(fold_original_rows)
    fold_original["rank"] = fold_original.groupby("fold")["mean_abs_shap"].rank(method="first", ascending=False).astype(int)
    fold_original.to_csv(OUT / "development" / "shap_importance_by_fold.csv", index=False)
    transformed = pd.concat(transformed_accumulators, ignore_index=True)
    transformed.to_csv(OUT / "development" / "transformed_shap_importance_by_fold.csv", index=False)
    total_rows = int(sum(len(bundle.validation) for bundle in bundles))
    pooled_transformed = transformed.groupby(["transformed_feature", "original_feature"], as_index=False).agg(
        sum_abs_shap=("sum_abs_shap", "sum"), sum_signed_shap=("sum_signed_shap", "sum")
    )
    pooled_transformed["mean_abs_shap"] = pooled_transformed["sum_abs_shap"] / total_rows
    pooled_transformed["mean_signed_shap"] = pooled_transformed["sum_signed_shap"] / total_rows
    pooled_transformed = pooled_transformed.sort_values(["mean_abs_shap", "transformed_feature"], ascending=[False, True]).reset_index(drop=True)
    pooled_transformed["rank"] = np.arange(1, len(pooled_transformed) + 1)
    pooled_transformed.to_csv(OUT / "global" / "transformed_feature_importance.csv", index=False)
    pooled = pooled_transformed.groupby("original_feature", as_index=False).agg(
        mean_abs_shap=("mean_abs_shap", "sum"), mean_signed_shap=("mean_signed_shap", "sum")
    ).set_index("original_feature").reindex(PD_FEATURE_WHITELIST).reset_index()
    pooled["median_abs_grouped_local_shap"] = [
        float(np.median(np.concatenate(values))) for values in pooled_grouped_abs
    ]
    pooled = pooled.sort_values(["mean_abs_shap", "original_feature"], ascending=[False, True]).reset_index(drop=True)
    pooled["rank"] = np.arange(1, len(pooled) + 1)
    pooled["share_of_total"] = pooled["mean_abs_shap"] / pooled["mean_abs_shap"].sum()
    pooled["cumulative_share"] = pooled["share_of_total"].cumsum()
    pooled.to_csv(OUT / "development" / "shap_importance_oof.csv", index=False)
    pd.DataFrame(additivity_rows).to_csv(OUT / "diagnostics" / "tree_shap_additivity.csv", index=False)
    local = pd.DataFrame(local_rows).sort_values("case_id")
    local.to_csv(OUT / "local" / "local_cases.csv", index=False)
    return (
        fold_original,
        pooled,
        pooled_transformed,
        np.vstack(representative_shap),
        pd.concat(representative_features, ignore_index=True),
        pd.DataFrame(additivity_rows),
        local,
    )


def global_plots(pooled: pd.DataFrame, transformed: pd.DataFrame, sample_shap: np.ndarray) -> None:
    ordered = pooled.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered["original_feature"], ordered["mean_abs_shap"], color="#2f6f9f")
    ax.set(title="Development temporal OOF grouped TreeSHAP importance", xlabel="Mean |SHAP| on raw margin")
    fig.tight_layout()
    fig.savefig(OUT / "global" / "original_feature_shap_bar.png", dpi=160)
    plt.close(fig)

    top = transformed.head(20).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["transformed_feature"], top["mean_abs_shap"], color="#52796f")
    ax.set(title="Development OOF transformed-column TreeSHAP importance", xlabel="Mean |SHAP| on raw margin")
    fig.tight_layout()
    fig.savefig(OUT / "global" / "transformed_feature_shap_bar.png", dpi=160)
    plt.close(fig)

    shap.summary_plot(sample_shap, features=None, feature_names=list(PD_FEATURE_WHITELIST), max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    fig.suptitle("Representative development OOF grouped TreeSHAP beeswarm", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "global" / "original_feature_shap_beeswarm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def stability_outputs(fold_importance: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranks = fold_importance.pivot(index="original_feature", columns="fold", values="rank")
    values = fold_importance.pivot(index="original_feature", columns="fold", values="mean_abs_shap")
    result = pd.DataFrame(index=ranks.index)
    for fold in sorted(ranks.columns):
        result[f"fold_{fold}_rank"] = ranks[fold]
        result[f"fold_{fold}_importance"] = values[fold]
    result["mean_rank"] = ranks.mean(axis=1)
    result["rank_std"] = ranks.std(axis=1, ddof=0)
    result["importance_mean"] = values.mean(axis=1)
    result["importance_std"] = values.std(axis=1, ddof=0)
    result["importance_cv"] = result["importance_std"] / result["importance_mean"].replace(0, np.nan)
    result["stability_label"] = np.where(
        (result["mean_rank"] <= 4) & (result["rank_std"] <= 2), "Stable High Importance",
        np.where((result["mean_rank"] >= 9) & (result["rank_std"] <= 2), "Stable Low Importance", "Temporally Unstable Importance"),
    )
    result = result.reset_index().sort_values(["mean_rank", "original_feature"])
    result.to_csv(OUT / "stability" / "shap_rank_stability.csv", index=False)
    rows = []
    for left in sorted(ranks.columns):
        for right in sorted(ranks.columns):
            rho, pvalue = spearmanr(ranks[left], ranks[right])
            rows.append({"fold_a": left, "fold_b": right, "spearman_rank_correlation": rho, "p_value": pvalue})
    correlations = pd.DataFrame(rows)
    correlations.to_csv(OUT / "stability" / "shap_rank_correlations.csv", index=False)
    return result, correlations


def native_vs_shap(pooled: pd.DataFrame, final_mapping: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    native_source = pd.read_csv(PHASE4_NATIVE)
    native_source = native_source[native_source["importance_type"].eq("gain")].copy()
    if native_source.empty or native_source["transformed_feature"].duplicated().any():
        raise RuntimeError("Phase 4 native gain importance must contain one row per transformed feature.")
    native = native_source.merge(
        final_mapping[["transformed_feature", "original_feature"]], on="transformed_feature", how="left", validate="one_to_one"
    )
    if native["original_feature"].isna().any():
        raise RuntimeError("Phase 4 native importance contains an unmapped transformed feature.")
    native = native.groupby("original_feature", as_index=False)["importance"].sum()
    native["native_gain_rank"] = native["importance"].rank(method="first", ascending=False).astype(int)
    comparison = pooled[["original_feature", "mean_abs_shap", "rank"]].rename(columns={"rank": "grouped_shap_rank"}).merge(
        native, on="original_feature", how="left", validate="one_to_one"
    )
    comparison["absolute_rank_difference"] = (comparison["grouped_shap_rank"] - comparison["native_gain_rank"]).abs()
    rho, pvalue = spearmanr(comparison["grouped_shap_rank"], comparison["native_gain_rank"])
    comparison["overall_spearman"] = rho
    comparison["overall_spearman_p_value"] = pvalue
    comparison["interpretation_note"] = "Native gain importance is not equivalent to SHAP attribution."
    comparison = comparison.sort_values(["absolute_rank_difference", "original_feature"], ascending=[False, True])
    comparison.to_csv(OUT / "diagnostics" / "native_vs_shap.csv", index=False)
    return comparison, float(rho)


def dependence_outputs(pooled: pd.DataFrame, sample_shap: np.ndarray, sample_features: pd.DataFrame) -> pd.DataFrame:
    numerical = [feature for feature in pooled.sort_values("rank")["original_feature"] if feature in PD_NUMERIC_FEATURES][:6]
    rows = []
    for feature in numerical:
        index = list(PD_FEATURE_WHITELIST).index(feature)
        x = pd.to_numeric(sample_features[feature], errors="coerce")
        y = pd.Series(sample_shap[:, index], index=x.index)
        valid = x.notna() & y.notna()
        x_valid, y_valid = x[valid], y[valid]
        rho, pvalue = spearmanr(x_valid, y_valid)
        bins = pd.qcut(x_valid, q=10, duplicates="drop")
        medians = pd.DataFrame({"x": x_valid, "shap": y_valid}).groupby(bins, observed=True).agg(
            median_x=("x", "median"), median_shap=("shap", "median"), count=("shap", "size")
        ).reset_index(drop=True)
        jumps = medians["median_shap"].diff().abs()
        jump_index = int(jumps.idxmax()) if jumps.notna().any() else 0
        threshold_location = float(medians.loc[jump_index, "median_x"]) if len(medians) else np.nan
        association = (
            "higher values associated with higher raw model risk score" if rho > 0.10 else
            "higher values associated with lower raw model risk score" if rho < -0.10 else
            "weak or mixed monotonic association with raw model risk score"
        )
        rows.append({
            "feature": feature, "sample_rows": int(valid.sum()), "spearman_value_vs_shap": rho,
            "p_value": pvalue, "association_language": association,
            "largest_decile_median_shap_jump": float(jumps.max()) if jumps.notna().any() else np.nan,
            "approximate_jump_location": threshold_location,
            "causal_claim": False,
        })
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x_valid, y_valid, s=5, alpha=0.10, color="#355070", rasterized=True)
        ax.plot(medians["median_x"], medians["median_shap"], color="#c44536", marker="o", linewidth=2, label="decile median")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(title=f"OOF SHAP dependence: {feature}", xlabel=feature, ylabel="Grouped SHAP on raw margin")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "global" / f"dependence_{feature}.png", dpi=160)
        plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "diagnostics" / "dependence_summary.csv", index=False)
    return result


def correlation_output(frame: pd.DataFrame) -> pd.DataFrame:
    correlation = frame[list(PD_NUMERIC_FEATURES)].corr(method="spearman")
    rows = []
    for left in PD_NUMERIC_FEATURES:
        for right in PD_NUMERIC_FEATURES:
            rows.append({"feature_a": left, "feature_b": right, "spearman_correlation": correlation.loc[left, right], "absolute_correlation": abs(correlation.loc[left, right])})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "diagnostics" / "feature_correlation.csv", index=False)
    return result


def interaction_output(frame: pd.DataFrame, freeze: dict, final_mapping: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    positions = np.sort(rng.choice(len(frame), size=min(INTERACTION_SAMPLE_SIZE, len(frame)), replace=False))
    sample = frame.iloc[positions]
    preprocessor = joblib.load(PROJECT_ROOT / freeze["artifacts"]["preprocessor"]["path"])
    model = XGBClassifier()
    model.load_model(PROJECT_ROOT / freeze["artifacts"]["xgboost_model"]["path"])
    X = preprocessor.transform(sample[list(PD_FEATURE_WHITELIST)])
    explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
    pairs = [(left, right) for i, left in enumerate(PD_FEATURE_WHITELIST) for right in PD_FEATURE_WHITELIST[i + 1:]]
    totals = {pair: 0.0 for pair in pairs}
    positions_by_feature = {
        feature: final_mapping.loc[final_mapping["original_feature"].eq(feature), "transformed_position"].to_numpy(int)
        for feature in PD_FEATURE_WHITELIST
    }
    for start in range(0, len(sample), 250):
        values = np.asarray(explainer.shap_interaction_values(X[start:start + 250]), dtype=np.float64)
        for pair in pairs:
            left, right = positions_by_feature[pair[0]], positions_by_feature[pair[1]]
            totals[pair] += float(np.abs(values[:, left][:, :, right]).sum())
    result = pd.DataFrame([
        {"feature_a": pair[0], "feature_b": pair[1], "mean_abs_interaction": total / len(sample)}
        for pair, total in totals.items()
    ]).sort_values(["mean_abs_interaction", "feature_a", "feature_b"], ascending=[False, True, True]).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    result["sample_rows"] = len(sample)
    result["sample_scope"] = "deterministic development-only sample; final frozen raw XGBoost"
    result.head(20).to_csv(OUT / "interactions" / "top_pairwise_interactions.csv", index=False)
    return result.head(20)


def freeze_selection(
    ranked: pd.DataFrame,
    selected: list[str],
    fold_importance: pd.DataFrame,
    stability: pd.DataFrame,
    spec: dict,
    integrity: dict,
) -> tuple[str, pd.DataFrame]:
    selected_k = len(selected)
    fold_detail = fold_importance.copy()
    fold_detail["within_selected_k"] = fold_detail["rank"].le(selected_k)
    frequency = fold_detail.groupby("original_feature", as_index=False)["within_selected_k"].mean().rename(
        columns={"within_selected_k": "top_k_frequency"}
    )
    selection_stability = stability.merge(frequency, on="original_feature", how="left")
    selection_stability["selected"] = selection_stability["original_feature"].isin(selected)
    selection_stability["selected_stability_flag"] = np.where(
        selection_stability["selected"] & selection_stability["stability_label"].eq("Temporally Unstable Importance"),
        "temporally unstable selected feature", "not flagged",
    )
    selection_stability.to_csv(OUT / "development" / "selected_feature_stability.csv", index=False)
    achieved = float(ranked.loc[ranked["selected"], "cumulative_share"].iloc[-1])
    payload = {
        "manifest_version": "phase5_shap_feature_selection_v1",
        "source_model_hash": integrity["hashes"]["model"],
        "phase4_commit": integrity["phase4_commit"],
        "shap_version": shap.__version__,
        "explanation_target": EXPLANATION_TARGET,
        "development_years": [2006, 2019],
        "temporal_folds": [
            {"fold": int(row["fold"]), "train_years": row["train_years"], "validation_years": row["validation_years"]}
            for row in spec["selected_temporal_cv"]
        ],
        "ranking_basis": "pooled 2012-2019 temporal OOF grouped sum(mean(abs(transformed-column SHAP)))",
        "grouped_feature_ranking": ranked[["rank", "original_feature", "mean_abs_shap", "share_of_total", "cumulative_share", "selected"]].to_dict(orient="records"),
        "selection_rule": {
            "cumulative_importance_threshold": 0.90,
            "minimum_selected_features": 5,
            "maximum_selected_features": 10,
            "deterministic_tie_break": "original_feature ascending",
            "forward_years_excluded": [2020, 2021, 2022, 2023],
        },
        "selected_original_features": selected,
        "excluded_original_features": [feature for feature in ranked["original_feature"] if feature not in selected],
        "selected_count": selected_k,
        "achieved_cumulative_shap_share": achieved,
        "feature_reduction_fraction": 1 - selected_k / len(PD_FEATURE_WHITELIST),
        "threshold_reached_within_maximum": achieved >= 0.90,
        "freeze_timestamp_utc": selection_freeze_timestamp(),
        "forward_shap_policy": "2020-2023 may be used only after this file is hashed, solely for attribution stability diagnostics; it cannot change this manifest.",
    }
    selection_hash = write_frozen_selection(SELECTION_PATH, payload)
    SELECTION_HASH_PATH.write_text(selection_hash + "  shap_feature_selection.json\n", encoding="utf-8")
    return selection_hash, selection_stability


def main() -> None:
    ensure_dirs()
    freeze = json.loads(PHASE4_FREEZE.read_text(encoding="utf-8"))
    spec = json.loads(PHASE4_SPEC.read_text(encoding="utf-8"))
    integrity = verify_source_artifacts(PROJECT_ROOT, freeze, git_head(), shap.__version__)
    recorded_integrity = json.loads(INTEGRITY_PATH.read_text(encoding="utf-8"))
    if not recorded_integrity.get("verified") or recorded_integrity["hashes"] != integrity["hashes"]:
        raise RuntimeError("Recorded Phase 5 source integrity does not match current frozen artifacts.")
    final_preprocessor = joblib.load(PROJECT_ROOT / freeze["artifacts"]["preprocessor"]["path"])
    final_mapping = transformed_feature_mapping(final_preprocessor)
    final_mapping.to_csv(OUT / "feature_mapping.csv", index=False)
    calibrator_bundle = joblib.load(PROJECT_ROOT / freeze["artifacts"]["calibrator"]["path"])
    frame = load_development()
    bundles = rebuild_fold_models(frame, spec, calibrator_bundle["calibrator"])
    local_cases = select_local_cases(bundles)
    fold_importance, pooled, transformed, sample_shap, sample_features, additivity, local = run_oof_shap(
        bundles, local_cases, integrity["hashes"]["model"]
    )
    global_plots(pooled, transformed, sample_shap)
    stability, correlations = stability_outputs(fold_importance)
    native_comparison, native_rho = native_vs_shap(pooled, final_mapping)
    dependence = dependence_outputs(pooled, sample_shap, sample_features)
    correlation = correlation_output(frame)
    interactions = interaction_output(frame, freeze, final_mapping)
    ranked, selected = select_original_features(pooled, frame["vintage_year"], threshold=0.90, minimum=5, maximum=10)
    ranked.to_csv(OUT / "global" / "original_feature_importance.csv", index=False)
    selection_hash, selection_stability = freeze_selection(ranked, selected, fold_importance, stability, spec, recorded_integrity)
    diagnostics = {
        "development_oof_rows": int(sum(len(bundle.validation) for bundle in bundles)),
        "representative_plot_rows": int(len(sample_shap)),
        "interaction_sample_rows": int(min(INTERACTION_SAMPLE_SIZE, len(frame))),
        "maximum_additivity_error": float(additivity["max_abs_error"].max()),
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "native_vs_shap_spearman": native_rho,
        "selection_manifest_sha256": selection_hash,
        "selected_features": selected,
        "forward_data_used_for_selection": False,
    }
    (OUT / "development" / "development_shap_run.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    main()
