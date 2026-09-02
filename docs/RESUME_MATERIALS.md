# Resume Materials

Use only the bullets that fit the role. Evidence references are for verification and should not be copied into the résumé.

## 中文 — Quant / Risk

- 基于 Freddie Mac Release 47 构建覆盖约 70 万笔开发期按揭贷款的 PD/LGD/EAD/EL 研究框架，完成 12 个月违约定义、134/134 Actual Loss 核对及 2006–2019 开发、2020–2023 前瞻验证。
- 对 Logistic、WOE Scorecard、XGBoost 与六特征 EBM 开展时序验证；识别 Logistic AUC 从 0.8207 降至前瞻 pooled 0.6450，并保留年度校准漂移、PSI 与 LGD R² 约 0.14 的模型风险证据。
- 以 TreeSHAP 将 12 个发放时特征缩减至 6 个并保留 90.8148% 分组重要性，构建零交互 glass-box EBM，在该前瞻基准取得 0.6752 pooled AUC。

## 中文 — FinTech / Data

- 将 Freddie Mac 2006–2023 样本数据迁移至 Release 47 schema，建立 ZIP 直读、字段/主键/截止日校验及可追溯 manifest 的分区数据管道。
- 设计 grounded LLM 风险解释接口，使 DeepSeek 仅转述 XGBoost-SHAP/EBM 正式归因；在 384 次冻结实验中将 Grounding@3 从 FREE 约 0.53 提升至 1.00，并通过严格 JSON 与确定性审计。
- 开发 9 页 Streamlit 风险分析平台，以约 1.3 MB 版本化聚合资产支持无需原始数据、模型文件或 API key 的公开演示，并提供可选冻结模型本地评分。

## English — Quant / Risk

- Built a PD/LGD/EAD/EL research framework on ~700k Freddie Mac Release 47 development loans, including a frozen 12-month default contract, 134/134 Actual Loss reconciliation, and 2006–2019 development versus 2020–2023 forward validation.
- Benchmarked Logistic, WOE Scorecard, XGBoost, and a six-feature EBM across time; documented Logistic AUC degradation from 0.8207 internal to 0.6450 pooled forward alongside annual calibration drift, PSI, and modest LGD R² (~0.14).
- Used TreeSHAP evidence to reduce 12 origination features to 6 while retaining 90.8148% of grouped importance; the zero-interaction glass-box EBM achieved 0.6752 pooled forward AUC in this benchmark.

## English — FinTech / Data

- Migrated 2006–2023 Freddie Mac sample ingestion to the Release 47 schema with ZIP-direct processing, schema/key/cutoff validation, partitioned panels, and hash-based lineage manifests.
- Built an audited grounded-LLM explanation interface that verbalizes formal XGBoost-SHAP or EBM attribution; across 384 frozen calls, GROUNDED Grounding@3 reached 1.00 versus ~0.53 FREE under strict JSON and deterministic checks.
- Delivered a nine-page Streamlit risk analytics platform whose ~1.3 MB versioned public assets run without raw data, model artifacts, or an API key, with optional hash-validated local scoring.

## Evidence Map

| Bullet evidence | Frozen source |
|---|---|
| 700,000 / 699,620 / 1,359 | `outputs/phase3/data_quality/development_vs_oot.csv`; `outputs/phase4/development/development_universe.csv` |
| Target contract | `docs/TARGET_CONTRACT.md`; `outputs/phase2/target_validation_summary.md` |
| 134/134 reconciliation | `outputs/phase2/loss_reconciliation_summary.md` |
| Logistic/Scorecard/EBM metrics | `outputs/phase6/MODEL_COMPARISON.csv` |
| XGBoost forward metrics | `outputs/phase4/forward/xgboost_forward_metrics.csv` |
| Calibration and PSI | `outputs/phase3/validation/pd_oot_metrics.csv`; `outputs/phase3/stability/psi_by_feature_year.csv` |
| LGD R² | `outputs/phase2/lgd/lgd_metrics.csv` |
| SHAP 12→6 and 90.8148% | `outputs/phase5/global/original_feature_importance.csv`; `outputs/phase5/shap_feature_selection.json` |
| EBM six features / zero interactions | `outputs/phase6/ebm_freeze_manifest.json` |
| 384 LLM calls and audit | `outputs/phase8/analysis/completion_gate.json`; `outputs/phase8/analysis/primary_summary.csv` |
| Public asset size and page tests | `outputs/phase9/dashboard_validation.json`; `tests/test_dashboard.py` |

## Language guardrails

Do not describe the project as production-grade, bank-grade, regulatory-approved, state-of-the-art, industry-leading, or a production underwriting engine. Do not convert rare-event AUC or grounding metrics into “accuracy.”
