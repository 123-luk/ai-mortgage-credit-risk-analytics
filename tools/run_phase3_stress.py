"""Rebuild historical and official-FRED macro satellite stress tests for Phase 3."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase3 import select_satellite_training_window  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "phase3" / "stress"
HIST = OUT / "historical"
MACRO = OUT / "macro"
CONFIG_PATH = PROJECT_ROOT / "config" / "stress_scenarios.json"
DEV_MANIFEST = PROJECT_ROOT / "data" / "processed" / "development_manifest.json"
OOT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "oot_manifest.json"


def load_panel(manifest_path: Path, columns) -> pd.DataFrame:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return pd.concat([
        pd.read_parquet(PROJECT_ROOT / row["partition"], columns=columns)
        for row in manifest["partitions"]
    ], ignore_index=True)


def validate_config(config: dict) -> None:
    if set(config["scenarios"]) != {"Base", "Mild", "Severe"}:
        raise ValueError("Stress config must define Base, Mild, and Severe.")
    required = {"unemployment", "hpi_yoy", "gdp_growth", "mortgage_rate", "source", "rationale"}
    for name, row in config["scenarios"].items():
        if required - set(row):
            raise ValueError(f"Scenario {name} missing {sorted(required - set(row))}")
    if config["reverse_stress"]["target_el_multiple"] <= 1:
        raise ValueError("Reverse-stress target must exceed one.")


def historical_stress(dev: pd.DataFrame, oot: pd.DataFrame, config: dict, base: dict) -> pd.DataFrame:
    rule = config["historical_multiplier"]
    eligible = dev[dev["pd_target_eligible"] & dev["default_12m"].notna()]
    calm = eligible[eligible["vintage_year"].eq(rule["calm_reference_vintage"])]
    gfc = eligible[eligible["vintage_year"].isin(rule["gfc_vintages"])]
    covid = oot[oot["pd_target_eligible"] & oot["default_12m"].notna() & oot["vintage_year"].eq(rule["covid_vintage"])]
    dev_lgd, oot_lgd = dev[dev["lgd_target_eligible"]], oot[oot["lgd_target_eligible"]]
    calm_lgd = dev_lgd.loc[dev_lgd["vintage_year"].eq(rule["calm_reference_vintage"]), "model_lgd"].mean()
    gfc_lgd = dev_lgd.loc[dev_lgd["vintage_year"].isin(rule["gfc_vintages"]), "model_lgd"].mean()
    covid_lgd = oot_lgd.loc[oot_lgd["vintage_year"].eq(rule["covid_vintage"]), "model_lgd"].mean()
    pd_severe = gfc["default_12m"].mean() / calm["default_12m"].mean()
    lgd_severe = gfc_lgd / calm_lgd
    fraction = rule["mild_fraction_of_gfc_increment"]
    pd_mild, lgd_mild = 1 + (pd_severe - 1) * fraction, 1 + (lgd_severe - 1) * fraction
    pd_covid = covid["default_12m"].mean() / calm["default_12m"].mean()
    lgd_covid = covid_lgd / calm_lgd
    reverse_each = config["reverse_stress"]["target_el_multiple"] ** .5
    assumptions = [
        ("Base", 1.0, 1.0, "Frozen Phase 2 portfolio", "data-derived"),
        ("Mild", pd_mild, lgd_mild, rule["rationale"], "project scenario assumption"),
        ("Severe", pd_severe, lgd_severe, "Observed 2006-2009 GFC relative to 2015 calm", "data-derived"),
        ("COVID observed", pd_covid, lgd_covid, "Observed 2020 OOT cohort", "data-derived"),
        ("Reverse Stress", reverse_each, reverse_each, config["reverse_stress"]["rationale"], "project scenario assumption"),
    ]
    rows = []
    for scenario, pd_mult, lgd_mult, source, kind in assumptions:
        stressed_el = base["el"] * pd_mult * lgd_mult
        rows.append({
            "scenario": scenario, "reference_period": "2015 calm vs 2006-2009 GFC",
            "pd_multiplier": pd_mult, "lgd_multiplier": lgd_mult, "base_pd": base["pd"],
            "stressed_pd": min(base["pd"] * pd_mult, 1.0), "base_lgd": base["lgd"],
            "stressed_lgd": min(base["lgd"] * lgd_mult, 1.10), "portfolio_ead": base["ead"],
            "base_el": base["el"], "stressed_el": stressed_el,
            "el_increase_pct": (stressed_el / base["el"] - 1) * 100,
            "el_over_ead": stressed_el / base["ead"], "source_or_rationale": source,
            "assumption_type": kind,
        })
    result = pd.DataFrame(rows)
    result.to_csv(HIST / "historical_stress_summary.csv", index=False)
    pd.DataFrame([{
        "calm_reference_vintage": rule["calm_reference_vintage"],
        "gfc_vintages": ",".join(map(str, rule["gfc_vintages"])),
        "calm_default_rate": calm["default_12m"].mean(), "gfc_default_rate": gfc["default_12m"].mean(),
        "calm_realized_model_lgd": calm_lgd, "gfc_realized_model_lgd": gfc_lgd,
        "mild_fraction": fraction, "reverse_target_el_multiple": config["reverse_stress"]["target_el_multiple"],
    }]).to_csv(HIST / "historical_multiplier_evidence.csv", index=False)
    return result


def build_vintage_panel(dev: pd.DataFrame, oot: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, frame in [("development", dev), ("forward_oot", oot)]:
        eligible = frame[frame["pd_target_eligible"] & frame["default_12m"].notna()]
        lgd = frame[frame["lgd_target_eligible"]]
        for year, group in eligible.groupby("vintage_year"):
            severity = lgd[lgd["vintage_year"].eq(year)]
            rows.append({
                "sample": sample, "year": int(year), "loans": len(group),
                "defaults": int(group["default_12m"].sum()), "default_rate": group["default_12m"].mean(),
                "lgd_n": len(severity), "mean_model_lgd": severity["model_lgd"].mean(),
            })
    return pd.DataFrame(rows).merge(macro, on="year", how="left", validate="many_to_one")


def fit_satellite(train: pd.DataFrame, target: str, features: list[str], weight: str):
    data = train.dropna(subset=[target, weight, *features]).copy()
    means, scales = data[features].mean(), data[features].std(ddof=0)
    if (scales == 0).any():
        raise RuntimeError("Satellite feature has zero development-period variance.")
    X = sm.add_constant((data[features] - means) / scales, has_constant="add")
    model = sm.GLM(
        data[target].clip(1e-6, 1 - 1e-6), X, family=sm.families.Binomial(),
        freq_weights=data[weight],
    ).fit()
    return model, means, scales, data


def predict(model, means, scales, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    X = sm.add_constant((frame[features] - means) / scales, has_constant="add")
    return np.asarray(model.predict(X), dtype=float)


def coefficient_table(model, name: str) -> pd.DataFrame:
    return pd.DataFrame({
        "model": name, "variable": model.params.index,
        "coefficient_standardized": model.params.values, "standard_error": model.bse.values,
        "z_value": model.tvalues.values, "p_value": model.pvalues.values,
    })


def solve_reverse(config, pd_fit, lgd_fit, base_pd_sat, base_lgd_sat):
    pd_model, pd_means, pd_scales, pd_features = pd_fit
    lgd_model, lgd_means, lgd_scales, lgd_features = lgd_fit
    base, severe = config["scenarios"]["Base"], config["scenarios"]["Severe"]
    target = config["reverse_stress"]["target_el_multiple"]

    def at(scale):
        macro = {key: base[key] + scale * (severe[key] - base[key]) for key in ["unemployment", "hpi_yoy", "gdp_growth", "mortgage_rate"]}
        frame = pd.DataFrame([macro])
        pm = predict(pd_model, pd_means, pd_scales, frame, pd_features)[0] / base_pd_sat
        lm = predict(lgd_model, lgd_means, lgd_scales, frame, lgd_features)[0] / base_lgd_sat
        return pm * lm, macro, pm, lm

    if at(1.0)[0] < target:
        return None
    low, high = 0.0, 1.0
    for _ in range(80):
        mid = (low + high) / 2
        if at(mid)[0] < target:
            low = mid
        else:
            high = mid
    uplift, macro, pm, lm = at(high)
    return {"scale_base_to_severe": high, "el_multiple": uplift, "macro": macro, "pd_multiplier": pm, "lgd_multiplier": lm}


def macro_stress(panel: pd.DataFrame, config: dict, base: dict):
    spec = config["macro_satellite"]
    train = select_satellite_training_window(panel, spec["fit_start"], spec["fit_end"])
    if set(train["year"]) != set(range(spec["fit_start"], spec["fit_end"] + 1)):
        raise RuntimeError("Satellite fit window is incomplete or contains future years.")
    pf, lf = spec["pd_features"], spec["lgd_features"]
    pd_model, pd_means, pd_scales, pd_train = fit_satellite(train, "default_rate", pf, "loans")
    lgd_model, lgd_means, lgd_scales, lgd_train = fit_satellite(train, "mean_model_lgd", lf, "lgd_n")
    pd.concat([
        coefficient_table(pd_model, "PD vintage satellite"),
        coefficient_table(lgd_model, "LGD vintage satellite"),
    ], ignore_index=True).to_csv(MACRO / "satellite_coefficients.csv", index=False)

    fitted = panel.copy()
    fitted["pd_satellite_prediction"] = predict(pd_model, pd_means, pd_scales, fitted, pf)
    fitted["lgd_satellite_prediction"] = predict(lgd_model, lgd_means, lgd_scales, fitted, lf)
    fitted["pd_residual"] = fitted["default_rate"] - fitted["pd_satellite_prediction"]
    fitted["lgd_residual"] = fitted["mean_model_lgd"] - fitted["lgd_satellite_prediction"]
    fitted.to_csv(MACRO / "satellite_fit_and_residuals.csv", index=False)
    oot = fitted[fitted["sample"].eq("forward_oot")]
    diagnostics = {
        "model_level": "portfolio/vintage-level satellite; not loan-level PD",
        "fit_period": [int(pd_train["year"].min()), int(pd_train["year"].max())],
        "fit_vintages": int(len(pd_train)),
        "pd_pseudo_r2": float(1 - pd_model.deviance / pd_model.null_deviance),
        "pd_forward_rmse": float(np.sqrt(np.mean(oot["pd_residual"] ** 2))),
        "pd_forward_correlation": float(oot[["default_rate", "pd_satellite_prediction"]].corr().iloc[0, 1]),
        "lgd_fit_vintages": int(len(lgd_train)),
        "lgd_pseudo_r2": float(1 - lgd_model.deviance / lgd_model.null_deviance),
        "lgd_forward_rmse": float(np.sqrt(np.nanmean(oot["lgd_residual"] ** 2))),
        "mortgage_rate_use": spec["mortgage_rate_policy"],
        "limitations": ["Only 14 annual development observations", "Vintage aggregates mix composition and macro effects", "2020 forbearance is a structural break", "Associative, not causal"],
    }
    (MACRO / "satellite_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    base_frame = pd.DataFrame([config["scenarios"]["Base"]])
    base_pd_sat = predict(pd_model, pd_means, pd_scales, base_frame, pf)[0]
    base_lgd_sat = predict(lgd_model, lgd_means, lgd_scales, base_frame, lf)[0]
    rows = []
    for name, assumption in config["scenarios"].items():
        frame = pd.DataFrame([assumption])
        pm = predict(pd_model, pd_means, pd_scales, frame, pf)[0] / base_pd_sat
        lm = predict(lgd_model, lgd_means, lgd_scales, frame, lf)[0] / base_lgd_sat
        stressed_el = base["el"] * pm * lm
        rows.append(stress_row(name, assumption, base, pm, lm, stressed_el))
    reverse = solve_reverse(
        config, (pd_model, pd_means, pd_scales, pf), (lgd_model, lgd_means, lgd_scales, lf),
        base_pd_sat, base_lgd_sat,
    )
    if reverse is None:
        reverse = {
            "status": "not_reached_within_base_to_severe_path",
            "target_el_multiple": config["reverse_stress"]["target_el_multiple"],
            "reason": "The fitted macro satellite does not reach 4x base EL without moving beyond the configured Severe vector.",
        }
        rows.append({
            "Scenario": "Reverse Stress", "Portfolio EAD": base["ead"], "Base PD": base["pd"],
            "Stressed PD": np.nan, "Base LGD": base["lgd"], "Stressed LGD": np.nan,
            "Base EL": base["el"], "Stressed EL": np.nan, "EL Increase %": np.nan,
            "EL / EAD": np.nan, "unemployment": np.nan, "hpi_yoy": np.nan,
            "gdp_growth": np.nan, "mortgage_rate_audited_not_used": np.nan,
            "pd_multiplier": np.nan, "lgd_multiplier": np.nan,
            "assumption_source": config["reverse_stress"]["source"],
            "assumption_rationale": config["reverse_stress"]["rationale"],
            "solution_status": reverse["status"],
        })
    else:
        reverse["status"] = "solved_within_base_to_severe_path"
        rev_assumption = {**reverse["macro"], "source": config["reverse_stress"]["source"], "rationale": config["reverse_stress"]["rationale"]}
        row = stress_row("Reverse Stress", rev_assumption, base, reverse["pd_multiplier"], reverse["lgd_multiplier"], base["el"] * reverse["el_multiple"])
        row["solution_status"] = reverse["status"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "stress_summary.csv", index=False)
    (OUT / "reverse_stress_solution.json").write_text(json.dumps(reverse, indent=2), encoding="utf-8")
    return summary, diagnostics


def stress_row(name, assumption, base, pm, lm, stressed_el):
    return {
        "Scenario": name, "Portfolio EAD": base["ead"], "Base PD": base["pd"],
        "Stressed PD": min(base["pd"] * pm, 1.0), "Base LGD": base["lgd"],
        "Stressed LGD": min(base["lgd"] * lm, 1.10), "Base EL": base["el"],
        "Stressed EL": stressed_el, "EL Increase %": (stressed_el / base["el"] - 1) * 100,
        "EL / EAD": stressed_el / base["ead"], "unemployment": assumption["unemployment"],
        "hpi_yoy": assumption["hpi_yoy"], "gdp_growth": assumption["gdp_growth"],
        "mortgage_rate_audited_not_used": assumption["mortgage_rate"], "pd_multiplier": pm,
        "lgd_multiplier": lm, "assumption_source": assumption["source"],
        "assumption_rationale": assumption["rationale"], "solution_status": "calculated",
    }


def charts(summary: pd.DataFrame) -> None:
    for column, label, filename in [
        ("Stressed PD", "PD", "pd_scenarios.png"),
        ("Stressed LGD", "LGD", "lgd_scenarios.png"),
        ("Stressed EL", "Expected Loss ($)", "expected_loss_scenarios.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(summary["Scenario"], summary[column], color=["#4c78a8", "#f2cf5b", "#e45756", "#b279a2"])
        ax.set(title=f"Phase 3 {label} stress scenarios", ylabel=label)
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    MACRO.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_config(config)
    columns = ["vintage_year", "pd_target_eligible", "default_12m", "lgd_target_eligible", "model_lgd"]
    dev, oot = load_panel(DEV_MANIFEST, columns), load_panel(OOT_MANIFEST, columns)
    phase2 = pd.read_csv(PROJECT_ROOT / "outputs" / "phase2" / "expected_loss" / "portfolio_summary.csv").iloc[0]
    base = {
        "ead": float(phase2["total_ead"]), "pd": float(phase2["exposure_weighted_pd"]),
        "lgd": float(phase2["exposure_weighted_lgd"]), "el": float(phase2["total_expected_loss"]),
    }
    historical = historical_stress(dev, oot, config, base)
    macro = pd.read_csv(MACRO / "fred_macro_annual.csv")
    if not set(range(2006, 2024)).issubset(set(macro.dropna()["year"].astype(int))):
        raise RuntimeError("Official FRED annual macro has a required 2006-2023 coverage gap.")
    panel = build_vintage_panel(dev, oot, macro)
    panel.to_csv(MACRO / "macro_vintage_panel.csv", index=False)
    summary, diagnostics = macro_stress(panel, config, base)
    charts(summary)
    print("historical")
    print(historical[["scenario", "pd_multiplier", "lgd_multiplier", "stressed_el", "el_increase_pct"]].to_string(index=False))
    print("macro")
    print(summary[["Scenario", "Stressed PD", "Stressed LGD", "Stressed EL", "EL Increase %"]].to_string(index=False))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
