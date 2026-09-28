"""Phase 9 Streamlit Risk Analytics Dashboard."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from src.dashboard_components import (
    apply_dashboard_style, footer, fmt_money, fmt_pct, metric_row, note, page_header,
    safety_banner, table,
)
from src.dashboard_data import (
    load_case_outcomes, load_demo_feature_ranges, load_demo_manifest, load_ebm_shape,
    load_phase2_summary, load_phase3_validation, load_phase4_models, load_phase5_shap,
    load_phase6_ebm, load_phase7_case, load_phase7_cases, load_phase8_audit,
    load_phase8_qualitative_examples, load_reproducibility, load_stress_results,
    validate_demo_assets,
)
from src.dashboard_scoring import (
    LIVE_UNAVAILABLE_MESSAGE, live_artifact_status, load_frozen_dashboard_models,
    score_live_case, validate_live_inputs,
)


def configure_page() -> None:
    st.set_page_config(
        page_title="Mortgage Credit Risk Analytics", page_icon=":material/analytics:", layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_dashboard_style()


def _finish() -> None:
    footer()


def project_overview() -> None:
    page_header(
        "Phase 9 · Public demo", "AI-Augmented Mortgage Credit Risk Analytics",
        "Freddie Mac Single-Family Loan-Level Dataset Sample, Release 47 · 2006–2023",
    )
    safety_banner()
    st.markdown(
        "This research dashboard follows **699,620 development loans** from vintages 2006–2019 "
        "and a frozen forward benchmark from 2020–2023. The target is default within 12 months."
    )
    st.caption("From traditional credit-risk modelling to explainable ML and grounded LLM narratives.")
    metric_row([
        ("Logistic internal AUC", "0.8207", "stratified internal test"),
        ("Logistic forward AUC", "0.6450", "pooled 2020–2023"),
        ("XGBoost forward AUC", "0.6611", "calibrated, pooled"),
        ("EBM forward AUC", "0.6752", "pooled"),
    ])
    st.subheader("Research pipeline")
    st.markdown(
        "**Release 47 ingestion → 12-month target → PD / LGD / EAD / EL backbone → forward validation "
        "→ XGBoost + SHAP → six-feature EBM → grounded LLM explanation audit → stress testing.**"
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Explainability compression")
        st.metric("SHAP feature set", "12 → 6", "50% fewer original features")
        st.caption("The retained six features account for 90.8148% of development mean absolute SHAP importance.")
    with right:
        st.markdown("#### Explanation fidelity")
        st.metric("Grounded Grounding@3", "1.0000", "risk and protective factors")
        st.caption("FREE prompts were approximately 0.53, within the frozen Phase 8 benchmark.")
    note(
        "This is a retrospective research and model-analysis environment. Results do not establish "
        "production readiness and do not produce a lending decision."
    )
    with st.expander("About & reproducibility"):
        frozen = load_reproducibility()
        st.markdown(
            "- Data release: **Freddie Mac SFLLD Sample, Release 47**\n"
            "- Performance cutoff: **2026-03-31**\n"
            "- Development / forward: **2006–2019 / 2020–2023**\n"
            "- Phase 8 source commit: `c6448ae9598d00869f2e7849fe41bd9837369e09`"
        )
        st.caption(
            "Freeze lineage · Phase 3: " + frozen["xgboost_freeze"]["phase3_commit"]
            + " · Phase 5 selection: " + frozen["ebm_freeze"]["phase5_selection_sha256"]
        )
        st.caption(
            "Model hashes · XGBoost: " + frozen["llm_freeze"]["source_model_hashes"]["xgboost"]
            + " · EBM: " + frozen["llm_freeze"]["source_model_hashes"]["ebm"]
        )
    _finish()


def credit_risk_backbone() -> None:
    page_header("Phase 2", "Credit Risk Backbone", "Definitions, reconciliation, and expected-loss components")
    safety_banner()
    phase2 = load_phase2_summary()
    portfolio = phase2["expected_loss"].iloc[0]
    st.subheader("Core identity")
    st.latex(r"EL = PD \times LGD \times EAD")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Loans", f"{int(portfolio['loans']):,}")
    c2.metric("EAD proxy", fmt_money(portfolio["total_ead"]))
    c3.metric("Expected loss", fmt_money(portfolio["total_expected_loss"]))
    c4.metric("EL / EAD", fmt_pct(portfolio["el_over_ead"], 3))
    st.markdown("#### Frozen definitions")
    st.markdown(
        "- **Default:** 180+ days past due or a terminal credit event within 12 months from First Payment Date.\n"
        "- **PD:** probability of the frozen 12-month default outcome.\n"
        "- **LGD:** modeled loss severity on eligible default/disposition observations.\n"
        "- **EAD:** UPB at default for realized-loss analysis; Original UPB is the ex-ante EL exposure proxy.\n"
        "- **Actual Loss:** Release 47 field convention—recoveries and gains are negative; expenses and losses are positive."
    )
    st.success("Release 47 actual-loss reconciliation: 134 / 134 eligible observations within $0.01 tolerance.")
    with st.expander("Release 47 reconciliation formula"):
        st.markdown(phase2["loss_reconciliation_summary"])
    comparison = phase2["model_comparison"].copy()
    comparison.columns = [column.replace("_", " ").title() for column in comparison.columns]
    st.subheader("PD evidence")
    table(comparison.round(4))
    lgd = phase2["lgd_metrics"].set_index("metric")["value"]
    metric_row([
        ("LGD Stage 1 AUC", f"{lgd['stage1_auc']:.4f}", None),
        ("Combined LGD MAE", f"{lgd['combined_mae']:.4f}", None),
        ("Combined LGD RMSE", f"{lgd['combined_rmse']:.4f}", None),
        ("Combined LGD R²", f"{lgd['combined_r2']:.4f}", "modest explanatory power"),
    ])
    note("Original UPB is an exposure proxy for ex-ante EL, not a substitute for EAD observed at default.")
    _finish()


def model_validation() -> None:
    page_header("Phase 3–6", "Model Validation", "Internal evidence, annual forward behavior, calibration, and population shift")
    safety_banner()
    phase3, phase4, phase6 = load_phase3_validation(), load_phase4_models(), load_phase6_ebm()
    metric_row([
        ("Internal logistic AUC", "0.8207", None),
        ("Forward pooled logistic AUC", "0.6450", "−0.1757"),
        ("Forward pooled XGBoost AUC", "0.6611", "+0.0161 vs logistic"),
        ("Forward pooled EBM AUC", "0.6752", "+0.0302 vs logistic"),
    ])
    st.subheader("Annual and pooled forward metrics")
    logistic = phase3["metrics"].query("model == 'Logistic'").copy()
    logistic["series"] = "Logistic"
    xgb = phase4["forward"].query("model == 'XGBoost Calibrated'").copy()
    xgb["series"] = "XGBoost calibrated"
    ebm = phase6["forward"].query("model == 'EBM-M Calibrated'").copy()
    ebm["series"] = "EBM calibrated"
    annual = pd.concat([
        logistic.rename(columns={"sample": "period"}),
        xgb.rename(columns={"sample": "period"}), ebm.rename(columns={"sample": "period"}),
    ], ignore_index=True)
    annual["predicted_pd"] = annual["predicted_average_pd"].fillna(annual["mean_predicted_pd"])
    annual["observed_rate"] = annual["actual_default_rate"].fillna(annual["default_rate"])
    annual_display = annual[[
        "series", "period", "auc", "ks", "calibration_slope", "predicted_pd",
        "observed_rate", "observed_expected_ratio",
    ]].copy()
    annual_display["predicted_pd"] = annual_display["predicted_pd"].map(lambda value: fmt_pct(value, 4))
    annual_display["observed_rate"] = annual_display["observed_rate"].map(lambda value: fmt_pct(value, 4))
    table(annual_display.round(4), height=410)
    st.caption("A pooled statistic can mask materially different year-specific discrimination and calibration.")
    st.subheader("Population Stability Index")
    psi = phase3["psi"].copy()
    selected = st.multiselect(
        "Features", sorted(psi["feature"].unique()),
        default=[feature for feature in [
            "original_interest_rate", "original_dti", "channel", "loan_purpose", "original_upb",
            "credit_score", "original_ltv",
        ] if feature in set(psi["feature"])],
    )
    table(psi[psi["feature"].isin(selected)].round(4), height=360)
    note(
        "PSI and attribution drift describe population shift and fitted-model behavior. They are not "
        "evidence that a feature caused a change in credit outcomes."
    )
    _finish()


def xgboost_shap() -> None:
    page_header("Phase 4–5", "XGBoost & SHAP", "Nonlinear challenger performance and formal attribution diagnostics")
    safety_banner()
    phase4, phase5 = load_phase4_models(), load_phase5_shap()
    metric_row([
        ("XGBoost forward pooled AUC", "0.6611", None),
        ("Logistic forward pooled AUC", "0.6450", "+0.0161 challenger difference"),
        ("Selected SHAP share", "90.8148%", "six features"),
        ("Feature reduction", "50%", "12 → 6"),
    ])
    st.caption("Pooled improvement was not consistent in every forward year.")
    importance = phase5["importance"].copy().sort_values("rank")
    st.subheader("Global development importance")
    st.bar_chart(importance.set_index("original_feature")["mean_abs_shap"], horizontal=True)
    table(importance[["rank", "original_feature", "mean_abs_shap", "cumulative_share", "selected"]].round(4))
    st.subheader("Dependence view")
    selected = importance.query("selected == True")["original_feature"].tolist()  # noqa: E712
    feature = st.selectbox("SHAP dependence feature", selected)
    image_path = PROJECT_ROOT / "outputs" / "phase5" / "global" / f"dependence_{feature}.png"
    if image_path.is_file():
        st.image(str(image_path), caption=f"{feature}: fitted-model association, not a causal effect")
    dependence = phase5["dependence"].query("feature == @feature")
    table(dependence.round(4))
    fold_mean = phase5["fold_stability"].query("fold_a != fold_b")["spearman_rank_correlation"].mean()
    forward = phase5["forward_drift"]
    st.subheader("Attribution stability")
    metric_row([
        ("Mean cross-fold rank correlation", f"{fold_mean:.3f}", "development folds"),
        ("2020 rank correlation", f"{forward.query('year == 2020')['spearman_vs_development'].iloc[0]:.3f}", "vs development"),
    ])
    yearly_rank = (
        forward.groupby("year", as_index=False)["spearman_vs_development"].first()
        .rename(columns={"spearman_vs_development": "rank_correlation_vs_development"})
    )
    rate_shift = forward.query("original_feature == 'original_interest_rate'")[[
        "year", "development_rank", "rank", "rank_shift_vs_development",
        "development_share", "share_of_total", "explanation_drift_flag",
    ]].rename(columns={"rank": "forward_rank"})
    left, right = st.columns(2)
    with left:
        st.markdown("#### Development vs forward rank correlation")
        table(yearly_rank.round(4))
    with right:
        st.markdown("#### Interest-rate attribution regime shift")
        table(rate_shift.round(4))
    note("Interest-rate regime changes coincide with attribution-rank shifts; this is descriptive model behavior, not causation.")
    _finish()


def ebm_page() -> None:
    page_header("Phase 6", "Explainable Boosting Machine", "A six-feature, zero-interaction glass-box model")
    safety_banner()
    st.latex(r"\operatorname{logit}(PD_{raw}) = \beta_0 + \sum_{j=1}^{6} f_j(x_j)")
    phase6 = load_phase6_ebm()
    metric_row([
        ("EBM forward pooled AUC", "0.6752", None),
        ("XGBoost forward pooled AUC", "0.6611", "+0.0141 EBM difference"),
        ("Features", "6", None),
        ("Interactions", "0", "frozen EBM-M"),
    ])
    st.caption("EBM was lower on development evidence but higher on the pooled forward benchmark; neither is universally superior.")
    st.subheader("Performance and interpretability evidence")
    comparison = phase6["comparison"]
    model_names = ["WOE Scorecard", "Logistic", "XGBoost Calibrated", "EBM-M Calibrated"]
    tradeoff_rows = []
    for model_name in model_names:
        development = comparison.query("model == @model_name and sample == 'Development'").iloc[0]
        forward = comparison.query("model == @model_name and sample == 'Forward pooled'").iloc[0]
        tradeoff_rows.append({
            "model": model_name,
            "model_type": forward["interpretability_level"],
            "feature_count": int(forward["feature_count"]),
            "development_auc": development["auc"],
            "forward_auc": forward["auc"],
            "forward_ks": forward["ks"],
            "calibration": forward["calibration_method"],
            "interpretability_category": forward["interpretability_level"],
        })
    table(pd.DataFrame(tradeoff_rows).round(4))
    st.subheader("Native additive shape")
    feature = st.selectbox("EBM feature", phase6["importance"].sort_values("rank")["term"].tolist())
    shape = load_ebm_shape(feature)
    st.line_chart(shape, x="feature_value", y="score")
    st.caption("Shape score is a raw-logit contribution. It is not a causal effect or a policy threshold.")
    table(phase6["comparison_shapes"].query("feature == @feature"))
    _finish()


def _phase8_summary_value(text: str, label: str) -> str:
    match = re.search(rf"{re.escape(label)}:\s*([^\r\n]+)", text)
    if not match:
        raise ValueError(f"Frozen Phase 8 summary is missing metric: {label}")
    return match.group(1).strip()


def llm_audit() -> None:
    page_header("Phase 7–8", "LLM Explanation Audit", "Grounded versus attribution-free explanation fidelity")
    safety_banner()
    st.info("The LLM does not predict risk. Formal models produce the PD and attribution; the LLM only verbalizes them.")
    audit = load_phase8_audit()
    summary = audit["versioned_summary"]
    grounded = _phase8_summary_value(summary, "GROUNDED mean risk/protective Grounding@3")
    free = _phase8_summary_value(summary, "FREE mean risk/protective Grounding@3")
    direction = _phase8_summary_value(summary, "FREE mean direction agreement")
    stability = _phase8_summary_value(summary, "FREE three-run risk/protective Top-3 Jaccard")
    metric_row([
        ("Grounded risk / protective G@3", grounded, None),
        ("Free risk / protective G@3", free, None),
        ("Free direction agreement", direction, None),
        ("Free three-run Top-3 Jaccard", stability, None),
    ])
    st.subheader("Architecture")
    st.markdown(
        "**Formal model → formal attribution → minimized structured context → frozen v3 prompt → strict JSON schema "
        "→ deterministic semantic audit.** The FREE condition omits formal attribution as the benchmark control."
    )
    st.subheader("Live benchmark cells")
    table(audit["primary"].round(4), height=360)
    effects = audit["paired"]
    focus = effects[effects["metric"].isin(["risk_grounding_at_3", "protective_grounding_at_3", "direction_agreement"])]
    table(focus[["sample", "model_type", "metric", "mean_difference", "ci_lower", "ci_upper"]].round(4), height=360)
    st.success("All displayed GROUNDED − FREE bootstrap intervals are above zero within this frozen benchmark.")
    st.subheader("Safety and retention gates")
    counts = audit["audit_counts"]
    metric_row([
        ("Final retained calls", f"{counts['responses']} / {audit['completion']['planned_calls']}", None),
        ("Final audit pass", f"{counts['passed']} / {counts['responses']}", None),
        ("Safety flags", f"{counts['safety_violations']}", None),
        ("Model drift flags", f"{counts['model_drift']}", None),
    ])
    note("Structured validity and a passed audit reduce specific failure modes; they do not imply semantic perfection.")
    _finish()


def stress_testing() -> None:
    page_header("Phase 3", "Stress Testing", "Historical primary view and retained macro-satellite limitation")
    safety_banner()
    stress = load_stress_results()
    historical = stress["historical"]
    lookup = historical.set_index("scenario")["stressed_el"]
    metric_row([
        ("Base EL", fmt_money(lookup["Base"]), None),
        ("Mild EL", fmt_money(lookup["Mild"]), None),
        ("Severe EL", fmt_money(lookup["Severe"]), None),
        ("Reverse-stress EL", fmt_money(lookup["Reverse Stress"]), "4× project convention"),
    ])
    st.subheader("Historical primary stress view")
    display = historical[[
        "scenario", "reference_period", "base_pd", "stressed_pd", "base_lgd", "stressed_lgd",
        "pd_multiplier", "lgd_multiplier", "stressed_el", "el_increase_pct", "assumption_type",
    ]].copy()
    for column in ["base_pd", "stressed_pd", "base_lgd", "stressed_lgd"]:
        display[column] = display[column].map(lambda value: fmt_pct(value, 3))
    display["stressed_el"] = display["stressed_el"].map(fmt_money)
    display["el_increase_pct"] = display["el_increase_pct"].map(lambda value: f"{value:.1f}%")
    table(display.round(4))
    st.caption("Mild is an illustrative project assumption; reverse stress uses a project convention, not a regulatory threshold.")
    st.subheader("Macro satellite diagnostic — retained limitation")
    st.error(
        "The annual macro satellite generated non-economic adverse directions (lower modeled PD/LGD/EL) and "
        "could not reach the reverse-stress target on the Base-to-Severe path. It is not the primary stress engine."
    )
    table(stress["macro_satellite"].round(4))
    _finish()


def _render_factors(title: str, items: list[dict]) -> None:
    st.markdown(f"#### {title}")
    if not items:
        st.caption("No factor with this direction was retained in the formal attribution.")
        return
    factors = pd.DataFrame(items)
    if {"feature", "contribution"}.issubset(factors.columns):
        st.bar_chart(factors, x="feature", y="contribution", horizontal=True)
    table(factors)


def case_explorer() -> None:
    page_header("Phase 7–8", "Case Explorer", "Canonical cases and pre-frozen qualitative audit examples")
    safety_banner()
    cases = load_phase7_cases()
    case_id = st.selectbox("Canonical case", cases["case_id"].tolist())
    outcome = load_case_outcomes().query("case_id == @case_id").iloc[0]
    st.caption(
        f"Development vintage {int(outcome['vintage_year'])} · actual 12-month default outcome: "
        f"{int(outcome['actual_outcome'])}"
    )
    tabs = st.tabs(["XGBoost + SHAP", "EBM"])
    for tab, model_type, label in zip(tabs, ["xgboost_shap", "ebm"], ["XGBoost + SHAP", "EBM"]):
        with tab:
            payload = load_phase7_case(case_id, model_type)
            context, report = payload["context"], payload["structured_output"]
            prediction = context["prediction"]
            metric_row([
                ("Calibrated PD", fmt_pct(prediction["calibrated_pd"], 4), None),
                ("Raw probability", fmt_pct(prediction["raw_probability"], 4), None),
                ("Explanation scale", prediction["explanation_target"], None),
            ])
            formal = context["formal_attribution"]
            _render_factors("Formal risk drivers", formal["ranked_risk_drivers"])
            _render_factors("Formal protective factors", formal["ranked_protective_factors"])
            st.markdown("#### Frozen grounded report")
            st.write(report["risk_summary"])
            for limitation in report["model_limitations"]:
                st.caption("• " + limitation)
            st.caption(f"{label} contribution magnitudes are shown only on their own formal explanation scale.")
    st.divider()
    st.subheader("Pre-frozen Phase 8 qualitative examples")
    st.caption("The six-case subset was frozen before primary benchmark results; it is not a post-hoc selection.")
    qualitative = pd.DataFrame(load_phase8_qualitative_examples())
    selected_id = st.selectbox("Audit example", qualitative["case_id"].drop_duplicates().tolist())
    table(qualitative.query("case_id == @selected_id"))
    _finish()


def _render_live_result(model_name: str, result: dict) -> None:
    st.markdown(f"### {model_name}")
    metric_row([
        ("Calibrated PD", fmt_pct(result["calibrated_pd"], 4), None),
        ("Raw probability", fmt_pct(result["raw_probability"], 4), None),
        ("Raw explanation score", f"{result['raw_score']:.5f}", None),
    ])
    _render_factors("Risk-increasing attribution", result["risk_drivers"])
    _render_factors("Protective attribution", result["protective_factors"])


def live_risk_analyzer() -> None:
    page_header("Local mode", "Live Risk Analyzer", "Frozen XGBoost and EBM scoring with no refit or recalibration")
    safety_banner()
    status = live_artifact_status()
    if not status.available:
        st.info(LIVE_UNAVAILABLE_MESSAGE)
        _finish()
        return
    from src.dashboard_llm import deepseek_key_available, generate_deepseek_explanation

    st.success("All frozen local artifacts and manifest hashes validated.")
    ranges = load_demo_feature_ranges()
    st.caption("Input ranges and defaults come from 2006–2019 aggregate statistics; they are not policy limits.")
    values: dict[str, object] = {}
    with st.form("live_case_form"):
        numeric_columns = st.columns(2)
        for index, (feature, spec) in enumerate(ranges["numeric"].items()):
            step = 1000.0 if feature == "original_upb" else 1.0
            if feature == "original_interest_rate":
                step = 0.125
            values[feature] = numeric_columns[index % 2].number_input(
                feature, value=float(spec["median"]), step=step,
                help=f"Observed development range: {spec['min']:g} to {spec['max']:g}",
            )
        categorical_columns = st.columns(2)
        for index, (feature, spec) in enumerate(ranges["categorical"].items()):
            default_index = spec["allowed_values"].index(spec["default"])
            values[feature] = categorical_columns[index % 2].selectbox(
                feature, spec["allowed_values"], index=default_index,
            )
        submitted = st.form_submit_button("Score with frozen models", type="primary")
    if submitted:
        frame, warnings = validate_live_inputs(values, ranges)
        for warning in warnings:
            st.warning(warning)
        try:
            with st.spinner("Scoring frozen formal models…"):
                models = load_frozen_dashboard_models()
                st.session_state["live_result"] = score_live_case(frame, models)
                st.session_state["live_values"] = values
        except Exception:
            st.session_state.pop("live_result", None)
            st.session_state.pop("live_values", None)
            st.error("Frozen model scoring could not be completed in this environment.")
    result = st.session_state.get("live_result")
    if result:
        left, right = st.columns(2)
        with left:
            _render_live_result("XGBoost + SHAP", result["xgboost"])
            st.caption(f"TreeSHAP raw-margin additivity residual: {result['xgboost']['additivity_error']:.3e}")
        with right:
            _render_live_result("EBM", result["ebm"])
            st.caption(f"EBM raw-logit additivity residual: {result['ebm']['additivity_error']:.3e}")
        st.info("PD and attribution come from the formal models. The optional LLM does not alter either value.")
        enabled = st.toggle("Enable optional DeepSeek explanation", value=False)
        if enabled:
            if not deepseek_key_available():
                st.info("DeepSeek API is not configured. Model scoring and formal attribution remain available.")
            else:
                model_type = st.selectbox("Explanation model", ["xgboost", "ebm"])
                if st.button("Generate grounded explanation with DeepSeek"):
                    with st.spinner("Generating and auditing one grounded explanation…"):
                        generated = generate_deepseek_explanation(
                            model_type, result[model_type], st.session_state["live_values"]
                        )
                    if generated["success"]:
                        st.success("The explanation passed the frozen deterministic audit.")
                        st.json(generated["explanation"])
                    else:
                        st.error(generated["message"])
    _finish()


def main() -> None:
    configure_page()
    pages = [
        st.Page("pages/00_project_overview.py", title="Project Overview", default=True),
        st.Page("pages/01_credit_risk_backbone.py", title="Credit Risk Backbone"),
        st.Page("pages/02_model_validation.py", title="Model Validation"),
        st.Page("pages/03_xgboost_shap.py", title="XGBoost & SHAP"),
        st.Page("pages/04_ebm.py", title="EBM"),
        st.Page("pages/05_llm_explanation_audit.py", title="LLM Explanation Audit"),
        st.Page("pages/06_stress_testing.py", title="Stress Testing"),
        st.Page("pages/07_case_explorer.py", title="Case Explorer"),
        st.Page("pages/08_live_risk_analyzer.py", title="Live Risk Analyzer"),
    ]
    navigation = st.navigation(pages, position="sidebar", expanded=True)
    assets_ready = False
    asset_message = "Demo asset manifest could not be validated. Some public views may be unavailable."
    with st.sidebar:
        st.caption("Phase 9 · frozen evidence")
        live = live_artifact_status()
        st.write("**Mode:** " + ("Public demo + local live" if live.available else "Public demo"))
        try:
            validation = validate_demo_assets(load_demo_manifest())
            if validation.ok:
                st.caption(validation.message)
                assets_ready = True
            else:
                asset_message = "Demo asset validation warning: " + validation.message
                st.warning(asset_message)
        except Exception:
            st.warning(asset_message)
    if not assets_ready:
        st.warning(asset_message)
        st.stop()
    navigation.run()


if __name__ == "__main__":
    main()
