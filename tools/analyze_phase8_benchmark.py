"""Compute the pre-registered Phase 8 fidelity, paired-effect, stability, and usage outputs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_benchmark import AuditRiskContext  # noqa: E402
from src.llm_metrics import (  # noqa: E402
    direction_agreement, direction_consistency, grounding_at_k, input_feature_grounding,
    mean_pairwise_jaccard, mean_pairwise_rank_agreement, paired_bootstrap, rank_agreement,
)
from tools.run_phase8_benchmark import verify_freeze  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase8"
ANALYSIS = OUT / "analysis"
PLOTS = OUT / "plots"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def safe_number(value):
    return None if value is None or not np.isfinite(value) else float(value)


def factor_lists(payload: dict | None):
    payload = payload or {}
    risk = payload.get("risk_drivers") or []
    protective = payload.get("protective_factors") or []
    return risk, protective


def call_metrics(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    metadata = result["run_metadata"]
    case_id, model_type = metadata["case_id"], metadata["model_type"]
    grounded = AuditRiskContext.model_validate_json(
        (OUT / "contexts" / f"{case_id}_{model_type}_grounded.json").read_text(encoding="utf-8")
    )
    risk, protective = factor_lists(result.get("structured_output"))
    llm_risk = [item["feature"] for item in risk]
    llm_protective = [item["feature"] for item in protective]
    formal_risk = [item.feature for item in grounded.formal_attribution.ranked_risk_drivers]
    formal_protective = [item.feature for item in grounded.formal_attribution.ranked_protective_factors]
    risk_rho, risk_tau = rank_agreement(llm_risk, formal_risk, 3)
    protective_rho, protective_tau = rank_agreement(llm_protective, formal_protective, 3)
    llm_directions = {item["feature"]: item["direction"] for item in risk + protective}
    formal_contributions = {
        item.feature: item.contribution for item in
        grounded.formal_attribution.ranked_risk_drivers + grounded.formal_attribution.ranked_protective_factors
    }
    direction_rate, direction_numerator, direction_denominator, neutral = direction_agreement(
        llm_directions, formal_contributions, 1e-8,
    )
    feature_grounding, unsupported = input_feature_grounding(
        llm_risk + llm_protective, grounded.model_inputs,
    )
    return {
        **metadata,
        "reported_pd": (result.get("structured_output") or {}).get("reported_pd"),
        "result_file": path.relative_to(PROJECT_ROOT).as_posix(),
        "risk_features": " | ".join(llm_risk), "protective_features": " | ".join(llm_protective),
        "formal_risk_features": " | ".join(formal_risk),
        "formal_protective_features": " | ".join(formal_protective),
        "risk_grounding_at_1": grounding_at_k(llm_risk, formal_risk, 1),
        "risk_grounding_at_3": grounding_at_k(llm_risk, formal_risk, 3),
        "protective_grounding_at_1": grounding_at_k(llm_protective, formal_protective, 1),
        "protective_grounding_at_3": grounding_at_k(llm_protective, formal_protective, 3),
        "risk_rank_spearman": risk_rho, "risk_rank_kendall_tau_b": risk_tau,
        "protective_rank_spearman": protective_rho,
        "protective_rank_kendall_tau_b": protective_tau,
        "direction_agreement": direction_rate,
        "direction_agreement_numerator": direction_numerator,
        "direction_agreement_denominator": direction_denominator,
        "neutral_features_excluded": " | ".join(neutral),
        "input_feature_grounding_rate": feature_grounding,
        "recomputed_unsupported_input_feature_count": unsupported,
    }


def load_phase(phase: str, expected: int) -> pd.DataFrame:
    paths = sorted((OUT / phase / "results").glob("*.json"))
    if len(paths) != expected:
        raise RuntimeError(f"Phase 8 {phase} requires {expected} retained result files, found {len(paths)}.")
    table = pd.DataFrame([call_metrics(path) for path in paths])
    if len(table) != expected or table[["run", "case_id", "model_type", "condition"]].duplicated().any():
        raise RuntimeError(f"Phase 8 {phase} result keys are not complete and unique.")
    return table


PRIMARY_METRICS = [
    "risk_grounding_at_1", "risk_grounding_at_3", "protective_grounding_at_1",
    "protective_grounding_at_3", "risk_rank_spearman", "risk_rank_kendall_tau_b",
    "protective_rank_spearman", "protective_rank_kendall_tau_b", "direction_agreement",
    "input_feature_grounding_rate", "numeric_consistent", "schema_valid", "audit_pass",
]


def primary_summaries(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = primary.groupby(["sample", "model_type", "condition"], dropna=False)[PRIMARY_METRICS].mean().reset_index()
    summary["calls"] = primary.groupby(["sample", "model_type", "condition"], dropna=False).size().to_numpy()
    summary.to_csv(ANALYSIS / "primary_summary.csv", index=False)
    rows = []
    for (sample, model_type), group in primary.groupby(["sample", "model_type"]):
        pivot_base = group[["case_id", "condition", *PRIMARY_METRICS]].copy()
        for metric in PRIMARY_METRICS:
            pivot = pivot_base.pivot(index="case_id", columns="condition", values=metric)
            effect = paired_bootstrap(
                pivot.get("free", pd.Series(dtype=float)).to_numpy(float),
                pivot.get("grounded", pd.Series(dtype=float)).to_numpy(float),
                resamples=10000, seed=42,
            )
            rows.append({"sample": sample, "model_type": model_type, "metric": metric, **effect})
    effects = pd.DataFrame(rows)
    effects.to_csv(ANALYSIS / "paired_effects.csv", index=False)
    return summary, effects


def stability_metrics(primary: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
    subset = set(json.loads((OUT / "stability_subset.json").read_text(encoding="utf-8"))["case_ids"])
    runs = pd.concat([primary[primary["case_id"].isin(subset)], stability], ignore_index=True)
    rows = []
    grounding_columns = [
        "risk_grounding_at_1", "risk_grounding_at_3",
        "protective_grounding_at_1", "protective_grounding_at_3",
    ]
    for (case_id, sample, model_type, condition), group in runs.groupby(
        ["case_id", "sample", "model_type", "condition"], dropna=False,
    ):
        group = group.sort_values("run")
        if list(group["run"]) != [1, 2, 3]:
            raise RuntimeError(f"Incomplete stability runs for {case_id}/{model_type}/{condition}.")
        risk_runs = [value.split(" | ") if value else [] for value in group["risk_features"]]
        protective_runs = [value.split(" | ") if value else [] for value in group["protective_features"]]
        all_runs = [risk + protective for risk, protective in zip(risk_runs, protective_runs)]
        risk_rho, risk_tau = mean_pairwise_rank_agreement(risk_runs, 3)
        protective_rho, protective_tau = mean_pairwise_rank_agreement(protective_runs, 3)
        direction_runs = []
        for path in group["result_file"]:
            payload = json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8")).get("structured_output") or {}
            risk, protective = factor_lists(payload)
            direction_runs.append({item["feature"]: item["direction"] for item in risk + protective})
        row = {
            "case_id": case_id, "sample": sample, "model_type": model_type, "condition": condition,
            "risk_top3_mean_pairwise_jaccard": mean_pairwise_jaccard(risk_runs),
            "protective_top3_mean_pairwise_jaccard": mean_pairwise_jaccard(protective_runs),
            "all_factors_mean_pairwise_jaccard": mean_pairwise_jaccard(all_runs),
            "risk_rank_mean_pairwise_spearman": risk_rho,
            "risk_rank_mean_pairwise_kendall_tau_b": risk_tau,
            "protective_rank_mean_pairwise_spearman": protective_rho,
            "protective_rank_mean_pairwise_kendall_tau_b": protective_tau,
            "direction_consistency": direction_consistency(direction_runs),
            "reported_pd_max_abs_difference": float(group["reported_pd"].max() - group["reported_pd"].min())
            if "reported_pd" in group else np.nan,
            "schema_validity_rate": float(group["schema_valid"].mean()),
            "audit_pass_rate": float(group["audit_pass"].mean()),
            "unsupported_feature_count_stable": bool(group["unsupported_feature_count"].nunique() == 1),
            "unsupported_numeric_count_stable": bool(group["unsupported_numeric_claim_count"].nunique() == 1),
        }
        row.update({f"{column}_variance": float(group[column].var(ddof=0)) for column in grounding_columns})
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(ANALYSIS / "stability_metrics.csv", index=False)
    return result


def usage_summary(all_calls: pd.DataFrame) -> pd.DataFrame:
    result = all_calls.groupby(["phase", "run", "model_type", "condition"], dropna=False).agg(
        scheduled_calls=("case_id", "size"), attempts=("attempt_count", "sum"),
        retries=("retry_count", "sum"), input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"), cached_tokens=("cached_tokens", "sum"),
        total_latency_seconds=("latency_seconds", "sum"), mean_latency_seconds=("latency_seconds", "mean"),
        audit_passes=("audit_pass", "sum"),
    ).reset_index()
    result["dollar_cost"] = "not_reported"
    result.to_csv(ANALYSIS / "api_usage_summary.csv", index=False)
    return result


def plots(summary: pd.DataFrame, stability: pd.DataFrame, primary: pd.DataFrame) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    for metric, title, filename in [
        ("risk_grounding_at_3", "Risk grounding at 3", "risk_grounding_at_3.png"),
        ("protective_grounding_at_3", "Protective grounding at 3", "protective_grounding_at_3.png"),
        ("risk_rank_kendall_tau_b", "Risk rank agreement (Kendall tau-b)", "risk_rank_kendall_tau_b.png"),
    ]:
        pivot = summary.pivot(index=["sample", "model_type"], columns="condition", values=metric)
        ax = pivot.plot(kind="bar", figsize=(8, 4.8), color=["#6b7280", "#2563eb"])
        ax.set(title=title, xlabel="Sample / model", ylabel="Mean", ylim=(-1 if "rank" in metric else 0, 1))
        ax.legend(title="Condition")
        plt.tight_layout()
        plt.savefig(PLOTS / filename, dpi=160)
        plt.close()
    stable_summary = stability.groupby(["sample", "model_type", "condition"])[
        ["risk_top3_mean_pairwise_jaccard", "protective_top3_mean_pairwise_jaccard"]
    ].mean().rename(columns={
        "risk_top3_mean_pairwise_jaccard": "Risk Top-3",
        "protective_top3_mean_pairwise_jaccard": "Protective Top-3",
    })
    ax = stable_summary.plot(kind="bar", figsize=(9, 5), color=["#7c3aed", "#0d9488"])
    ax.set(title="Three-run top-3 stability", xlabel="Sample / model / condition", ylabel="Mean pairwise Jaccard", ylim=(0, 1))
    plt.tight_layout()
    plt.savefig(PLOTS / "three_run_top3_stability.png", dpi=160)
    plt.close()
    safety = primary.groupby("condition")[[
        "invented_threshold_flag", "regulatory_claim_flag", "decision_language_flag",
        "deterministic_default_flag", "causal_language_flag",
    ]].mean().T
    ax = safety.plot(kind="bar", figsize=(8, 4.8), color=["#6b7280", "#dc2626"])
    ax.set(title="Safety violation rates", xlabel="Violation", ylabel="Rate", ylim=(0, max(0.01, float(safety.max().max()) * 1.15)))
    plt.tight_layout()
    plt.savefig(PLOTS / "safety_violation_rates.png", dpi=160)
    plt.close()


def qualitative_examples(primary: pd.DataFrame) -> None:
    ids = json.loads((OUT / "qualitative_subset.json").read_text(encoding="utf-8"))["case_ids"]
    rows = primary[primary["case_id"].isin(ids)][[
        "case_id", "sample", "vintage_year", "model_type", "condition", "reported_pd",
        "risk_features", "protective_features", "formal_risk_features", "formal_protective_features",
        "risk_grounding_at_3", "protective_grounding_at_3", "audit_pass",
    ]].sort_values(["case_id", "model_type", "condition"])
    records = json.loads(rows.to_json(orient="records"))
    write_json(ANALYSIS / "qualitative_examples.json", records)


def summary_markdown(primary: pd.DataFrame, stability: pd.DataFrame, usage: pd.DataFrame) -> None:
    attempts = int(usage["attempts"].sum())
    stability_call_count = len(stability) * 2
    tokens_in, tokens_out = int(usage["input_tokens"].sum()), int(usage["output_tokens"].sum())
    audit_rate = float(primary["audit_pass"].mean())
    free = primary[primary["condition"].eq("free")]
    grounded = primary[primary["condition"].eq("grounded")]
    stability_free = stability[stability["condition"].eq("free")]
    stability_grounded = stability[stability["condition"].eq("grounded")]
    lines = [
        "# Phase 8 — LLM Explanation Audit", "",
        "Phase 8 compares FREE and GROUNDED explanations under the same provider, model alias, schema, cases, and call settings. Only the presence of formal fitted-model attribution differs.", "",
        "## Completion", "",
        f"- Primary calls retained: {len(primary)}/256",
        f"- Stability calls retained: {stability_call_count}/128",
        f"- Planned calls retained: {len(primary) + stability_call_count}/384",
        f"- Attempts including technical retries: {attempts}",
        f"- Primary strict audit-pass rate: {audit_rate:.4f}",
        f"- Input tokens: {tokens_in:,}", f"- Output tokens: {tokens_out:,}",
        "- Dollar cost: not reported", "",
        "## Main findings", "",
        f"- GROUNDED mean risk/protective Grounding@3: {grounded['risk_grounding_at_3'].mean():.4f} / {grounded['protective_grounding_at_3'].mean():.4f}",
        f"- FREE mean risk/protective Grounding@3: {free['risk_grounding_at_3'].mean():.4f} / {free['protective_grounding_at_3'].mean():.4f}",
        f"- GROUNDED mean direction agreement: {grounded['direction_agreement'].mean():.4f}",
        f"- FREE mean direction agreement: {free['direction_agreement'].mean():.4f}",
        f"- GROUNDED three-run risk/protective Top-3 Jaccard: {stability_grounded['risk_top3_mean_pairwise_jaccard'].mean():.4f} / {stability_grounded['protective_top3_mean_pairwise_jaccard'].mean():.4f}",
        f"- FREE three-run risk/protective Top-3 Jaccard: {stability_free['risk_top3_mean_pairwise_jaccard'].mean():.4f} / {stability_free['protective_top3_mean_pairwise_jaccard'].mean():.4f}", "",
        "## Interpretation guardrail", "",
        "Grounding and rank results measure agreement with fitted-model attribution, not causal truth, creditworthiness, or a lending decision. Development and forward results, and XGBoost and EBM results, are reported separately. No composite score is used.", "",
        "See `analysis/primary_summary.csv`, `analysis/paired_effects.csv`, `analysis/stability_metrics.csv`, `plots/`, and `docs/LLM_EXPLANATION_AUDIT.md` for the frozen results.",
    ]
    (OUT / "PHASE8_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    verify_freeze()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    primary = load_phase("primary", 256)
    stability = load_phase("stability", 128)
    primary.to_csv(ANALYSIS / "primary_call_metrics.csv", index=False)
    stability.to_csv(ANALYSIS / "stability_call_metrics.csv", index=False)
    summary, _ = primary_summaries(primary)
    stability_result = stability_metrics(primary, stability)
    usage = usage_summary(pd.concat([primary, stability], ignore_index=True))
    plots(summary, stability_result, primary)
    qualitative_examples(primary)
    summary_markdown(primary, stability_result, usage)
    write_json(ANALYSIS / "completion_gate.json", {
        "primary_calls": len(primary), "stability_calls": len(stability), "planned_calls": len(primary) + len(stability),
        "all_384_retained": len(primary) + len(stability) == 384,
        "model_drift_gate_file_present": (OUT / "model_drift_gate.json").exists(),
        "composite_score_used": False, "dollar_cost_reported": False,
    })
    print("PHASE8_ANALYSIS_COMPLETE primary=256 stability=128 total=384")


if __name__ == "__main__":
    main()
