# Environment

## Verified runtime

The final package was validated on 2026-09-02 with Python 3.12.2.

| Package | Version |
|---|---:|
| pandas | 2.2.3 |
| numpy | 2.2.0 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.0 |
| pyarrow | 25.0.1 |
| xgboost | 3.4.1 |
| shap | 0.52.0 |
| interpret | 0.7.8 |
| matplotlib | 3.11.1 |
| statsmodels | 0.15.0 |
| openai | 3.6.0 |
| pydantic | 2.13.5 |
| streamlit | 1.62.0 |
| joblib | 1.6.0 |
| pytest | 9.1.1 |

## Portable commands

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m pytest
```

Use `python -m ...` so installation and execution resolve through the same interpreter. On the verified host, the bare `streamlit` command resolved to an obsolete Python 3.8 installation; the final validation therefore used the explicit Python 3.12 runtime. No local absolute runtime path is required by the repository.

## Optional environments

Install `requirements-dev.txt` for the test suite. DeepSeek credentials are optional and are required only for explicitly requested Phase 7/8 or live dashboard LLM calls.
