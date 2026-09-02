"""Post-freeze 2020-2023 TreeSHAP attribution-stability diagnostics only."""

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
import shap
from scipy.stats import spearmanr
from xgboost import DMatrix, XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.challenger import sha256_file  # noqa: E402
from src.explainability import (  # noqa: E402
    ADDITIVITY_TOLERANCE,
    EXPLANATION_TARGET,
    assert_tree_shap_additivity,
    grouped_local_shap,
    require_frozen_selection_for_forward,
    transformed_feature_mapping,
    verify_source_artifacts,
)
from src.targets import PD_FEATURE_WHITELIST  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase5"
FORWARD_OUT = OUT / "forward"
FREEZE_PATH = PROJECT_ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
FORWARD_MANIFEST = PROJECT_ROOT / "data" / "processed" / "oot_manifest.json"
SELECTION_PATH = OUT / "shap_feature_selection.json"
INTEGRITY_PATH = OUT / "source_model_integrity.json"
MAX_SAMPLE_PER_YEAR = 12_500
RANDOM_STATE = 42
BATCH_SIZE = 5_000


def load_forward_after_freeze() -> tuple[pd.DataFrame, str]:
    manifest = json.loads(FORWARD_MANIFEST.read_text(encoding="utf-8"))
    selection_hash = require_frozen_selection_for_forward(SELECTION_PATH, manifest["source_vintages"])
    columns = list(PD_FEATURE_WHITELIST) + ["vintage_year", "pd_target_eligible", "default_12m"]
    frame = pd.concat(
        [pd.read_parquet(PROJECT_ROOT / part["partition"], columns=columns) for part in manifest["partitions"]],
        ignore_index=True,
    )
    eligible = frame[frame["pd_target_eligible"].fillna(False) & frame["default_12m"].notna()].copy()
    years = sorted(set(eligible["vintage_year"].astype(int)))
    require_frozen_selection_for_forward(SELECTION_PATH, years)
    if years != [2020, 2021, 2022, 2023]:
        raise RuntimeError(f"Forward attribution expected 2020-2023, found {years}")
    return eligible.reset_index(drop=True), selection_hash


def representative_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    samples = []
    for year in range(2020, 2024):
        cohort = frame[frame["vintage_year"].eq(year)]
        rng = np.random.default_rng(RANDOM_STATE + year)
        size = min(MAX_SAMPLE_PER_YEAR, len(cohort))
        positions = np.sort(rng.choice(len(cohort), size=size, replace=False))
        samples.append(cohort.iloc[positions].copy())
    return pd.concat(samples, ignore_index=True)


def main() -> None:
    FORWARD_OUT.mkdir(parents=True, exist_ok=True)
    selection_before = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    frozen_selected = tuple(selection_before["selected_original_features"])
    frame, selection_hash_before = load_forward_after_freeze()
    sample = representative_by_year(frame)
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    integrity = json.loads(INTEGRITY_PATH.read_text(encoding="utf-8"))
    current = verify_source_artifacts(PROJECT_ROOT, freeze, integrity["phase4_commit"], shap.__version__)
    if current["hashes"] != integrity["hashes"]:
        raise RuntimeError("Frozen source model changed before forward SHAP.")
    preprocessor = joblib.load(PROJECT_ROOT / freeze["artifacts"]["preprocessor"]["path"])
    mapping = transformed_feature_mapping(preprocessor)
    model = XGBClassifier()
    model.load_model(PROJECT_ROOT / freeze["artifacts"]["xgboost_model"]["path"])
    explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
    development = pd.DataFrame(selection_before["grouped_feature_ranking"]).rename(
        columns={"rank": "development_rank", "share_of_total": "development_share", "mean_abs_shap": "development_mean_abs_shap"}
    )
    rows = []
    additivity_rows = []
    for year in range(2020, 2024):
        cohort = sample[sample["vintage_year"].eq(year)].reset_index(drop=True)
        X = preprocessor.transform(cohort[list(PD_FEATURE_WHITELIST)])
        sum_abs = np.zeros(X.shape[1], dtype=np.float64)
        sum_signed = np.zeros(X.shape[1], dtype=np.float64)
        max_error = 0.0
        base_value = None
        for start in range(0, len(cohort), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(cohort))
            X_batch = X[start:stop]
            values = np.asarray(explainer.shap_values(X_batch, check_additivity=True), dtype=np.float64)
            current_base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            if base_value is None:
                base_value = current_base
            elif not np.isclose(base_value, current_base, atol=1e-12, rtol=0):
                raise RuntimeError("Forward TreeSHAP base value changed across batches.")
            margins = model.get_booster().predict(DMatrix(X_batch), output_margin=True)
            max_error = max(max_error, assert_tree_shap_additivity(current_base, values, margins, ADDITIVITY_TOLERANCE))
            sum_abs += np.abs(values).sum(axis=0)
            sum_signed += values.sum(axis=0)
        transformed = mapping.copy()
        transformed["mean_abs_shap"] = sum_abs / len(cohort)
        transformed["mean_signed_shap"] = sum_signed / len(cohort)
        grouped = transformed.groupby("original_feature", as_index=False).agg(
            mean_abs_shap=("mean_abs_shap", "sum"), mean_signed_shap=("mean_signed_shap", "sum")
        )
        grouped = grouped.sort_values(["mean_abs_shap", "original_feature"], ascending=[False, True]).reset_index(drop=True)
        grouped["rank"] = np.arange(1, len(grouped) + 1)
        grouped["share_of_total"] = grouped["mean_abs_shap"] / grouped["mean_abs_shap"].sum()
        grouped.insert(0, "year", year)
        grouped.insert(1, "sample_rows", len(cohort))
        rows.append(grouped)
        additivity_rows.append({
            "year": year, "sample_rows": len(cohort), "max_abs_error": max_error,
            "tolerance": ADDITIVITY_TOLERANCE, "passed": max_error <= ADDITIVITY_TOLERANCE,
            "explanation_target": EXPLANATION_TARGET,
        })
        print(f"forward TreeSHAP year={year} sample={len(cohort):,} max_additivity_error={max_error:.3e}", flush=True)
    yearly = pd.concat(rows, ignore_index=True)
    yearly.to_csv(FORWARD_OUT / "shap_importance_by_year.csv", index=False)
    drift = yearly.merge(
        development[["original_feature", "development_rank", "development_share", "development_mean_abs_shap"]],
        on="original_feature", how="left", validate="many_to_one",
    )
    year_correlations = {}
    for year, cohort in drift.groupby("year"):
        rho, pvalue = spearmanr(cohort["development_rank"], cohort["rank"])
        year_correlations[int(year)] = (float(rho), float(pvalue))
    drift["spearman_vs_development"] = drift["year"].map(lambda year: year_correlations[int(year)][0])
    drift["spearman_p_value"] = drift["year"].map(lambda year: year_correlations[int(year)][1])
    drift["rank_shift_vs_development"] = drift["rank"] - drift["development_rank"]
    drift["importance_share_shift"] = drift["share_of_total"] - drift["development_share"]
    drift["explanation_drift_flag"] = (
        drift["rank_shift_vs_development"].abs().ge(3) | drift["importance_share_shift"].abs().ge(0.05)
    )
    drift["use_for_feature_selection"] = False
    drift["interpretation_note"] = "Attribution drift is associative model behavior, not evidence of causal change."
    drift.to_csv(FORWARD_OUT / "shap_rank_drift.csv", index=False)
    pd.DataFrame(additivity_rows).to_csv(FORWARD_OUT / "tree_shap_additivity_by_year.csv", index=False)

    pivot = yearly.pivot(index="original_feature", columns="year", values="rank")
    pivot = pivot.loc[development.sort_values("development_rank")["original_feature"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis_r", vmin=1, vmax=12)
    ax.set_xticks(range(len(pivot.columns)), labels=pivot.columns)
    ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
    ax.set(title="Forward grouped TreeSHAP rank by year", xlabel="Year", ylabel="Development-ranked feature")
    fig.colorbar(image, ax=ax, label="Rank (1 = highest)")
    fig.tight_layout()
    fig.savefig(FORWARD_OUT / "shap_rank_by_year.png", dpi=160)
    plt.close(fig)

    selection_hash_after = sha256_file(SELECTION_PATH)
    selection_after = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if selection_hash_before != selection_hash_after or frozen_selected != tuple(selection_after["selected_original_features"]):
        raise RuntimeError("Forward SHAP modified the frozen feature-selection manifest.")
    summary = {
        "forward_scope": [2020, 2023],
        "eligible_forward_rows": len(frame),
        "representative_rows": len(sample),
        "rows_per_year": {str(year): int((sample["vintage_year"] == year).sum()) for year in range(2020, 2024)},
        "selection_manifest_sha256_before": selection_hash_before,
        "selection_manifest_sha256_after": selection_hash_after,
        "selected_features_unchanged": True,
        "selected_features": list(frozen_selected),
        "rank_spearman_vs_development": {str(year): value[0] for year, value in year_correlations.items()},
        "maximum_additivity_error": max(row["max_abs_error"] for row in additivity_rows),
        "forward_used_for_selection": False,
        "explanation_target": EXPLANATION_TARGET,
    }
    (FORWARD_OUT / "forward_shap_run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
