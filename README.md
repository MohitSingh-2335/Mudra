# Mudra

Strict purged chronological evaluation across `34,991` hourly `BTC/USDT` rows shows naive hourly forecasting cannot beat `~0.14%` round-trip execution costs (persistence wins RMSE at `$398.77`; directional accuracy plateaus at `53.26%`).  
Mudra pairs that negative research result with a FastAPI, Neon PostgreSQL, and 4-layer LangGraph + MCP + ChromaDB MLOps platform.

[![CI/CD Pipeline](https://github.com/MohitSingh-2335/Mudra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MohitSingh-2335/Mudra/actions/workflows/ci.yml)
[![Tests Passing](https://img.shields.io/badge/pytest-136%20passed-00C087?logo=pytest&logoColor=white)](https://github.com/MohitSingh-2335/Mudra)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)

[Live Dashboard](https://mudra-trading.streamlit.app) · [Architecture & Decisions](docs/TECH_DECISIONS.md) · [Model Ledger](docs/reports/model_evolution_ledger.md) · [Experiment CSVs](data/results/)

![Model Benchmark Comparison](docs/images/model_benchmark_comparison.png)

*Visual Proof:* [Chronological Split](docs/images/chronological_split_proof.png) · Model 1 TreeSHAP ([Classifier](docs/images/shap_classifier_summary.png) | [Regressor](docs/images/shap_regressor_summary.png) | [CSV](artifacts/shap_feature_importance.csv)) · [Fee-Hurdle Backtest](docs/images/backtest_performance.png) · [Live Neon Reconciliation](docs/images/ground_truth_reconciliation.png)

---

## Results & Verification

| Model / Baseline | Role | Features & Calibration | RMSE (USD) | Return MAE | Dir. Acc | Log-Loss | Details |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Naive Persistence** | Baseline | $\hat{P}_{t+1} = P_t$ | **`$398.77`** | **`0.003218`** *(M3 window: `0.003198`)* | `50.39%` | `0.6931` | [Ledger](docs/reports/model_evolution_ledger.md) |
| **Model 1 (`xgb_onnx_v1.0.0`)** | Active | `39` Clf / `26` Reg (`.pkl` XGBoost) | `$399.47` | `0.003221` | **`53.26%`** | `0.6914` | [M1 Card](docs/models/model_1_xgb_v1.md) |
| **Model 2 (`xgb_v2.0.0`)** | Shadow | `36` features (raw prices pruned) | `$401.12` | `0.003222` | `52.07%` | `0.6926` | [M2 Card](docs/models/model_2_xgb_v2.md) |
| **Model 3 (`lgbm_v3.0.0`)** | Shadow | `29` stationary + Platt sigmoid | `$400.22` | `0.003220` | `52.89%` | **`0.6913`** | [M3 Card](docs/models/model_3_lgbm_v3.md) |
| **Amazon Chronos-2** | Zero-Shot | Last `500h` (`amazon/chronos-2`) | `$322.65` *(vs `$310.06` naive)* | — | `49.60%` | — | [Phase 2](docs/reports/foundation_model_zero_shot_evaluation.md) |
| **Google TimesFM 2.5** | Zero-Shot | Last `500h` (`timesfm-2.5-200m`) | `$314.65` *(vs `$310.06` naive)* | — | `48.60%` | — | [Phase 2](docs/reports/foundation_model_zero_shot_evaluation.md) |
| **Salesforce Moirai 2.0** | Zero-Shot | Last `500h` (`moirai-2.0-R-small`) | `$316.35` *(vs `$310.06` naive)* | — | `49.20%` | — | [Phase 2](docs/reports/foundation_model_zero_shot_evaluation.md) |

| Check | Scope | Proof |
| :--- | :--- | :--- |
| **ML Causality & Data** | `34,991` rows (`27,991` train / `1h` purge / `6,998` eval; 1 halt row excluded in memory), `TimeSeriesSplit(gap=1)`, no fabricated `0.50` fallback features | [`src/feature_engineering.py`](src/feature_engineering.py) · [`data/results/`](data/results/) |
| **Automated Tests** | `136 passed` (hermetic offline `pytest`: auth/CORS, causality, SHA-256 loading, protective `-3.5%` stop-loss, RAG/MCP isolation) | `pytest tests/ -q` |
| **Backend & CI Runtime** | Fail-closed `FastAPI` (`Bearer MUDRA_API_TOKEN`, strict CORS), read-only public `Streamlit`, 8-table `Neon PostgreSQL` (`0.25 CU`, single `cron-job.org` `:01 UTC` dispatch), Docker build in CI | [`src/api.py`](src/api.py) · [`src/database.py`](src/database.py) · [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

---

## Architecture

- **ML Serving & SHA-256 Integrity:** Loads dual XGBoost/LightGBM regressor + classifier pairs with fail-closed SHA-256 checks, `TimeSeriesSplit(gap=1)` training boundaries, and missing order-flow guards ([`src/model_loader.py`](src/model_loader.py), [`src/feature_engineering.py`](src/feature_engineering.py)).
- **FastAPI & Read-Only UI:** Authenticated prediction/analysis endpoints fail closed (`503`/`401`) without `MUDRA_API_TOKEN`, while public Streamlit stays read-only with no ingestion, trading, or keyed LLM calls ([`src/api.py`](src/api.py), [`app.py`](app.py)).
- **8-Table Neon Telemetry Store:** Persists hourly candles, multi-model predictions, `T+1h` reconciliations, TreeSHAP post-mortems, council audits, advisory-locked paper ledger, API telemetry, and model registry ([`src/database.py`](src/database.py)).
- **4-Layer `src/ai/` Agent Stack:** `google-genai` structured post-mortems ([`src/ai/llm.py`](src/ai/llm.py)), FastMCP `stdio` funding/news/error tools ([`src/ai/mcp_client.py`](src/ai/mcp_client.py), [`src/mcp_server.py`](src/mcp_server.py)), dual Gemini `768`-dim / CPU ONNX MiniLM `384`-dim RAG ([`src/ai/rag.py`](src/ai/rag.py)), and a 2-node LangGraph risk council ([`src/ai/workflow.py`](src/ai/workflow.py)).
- **Zero-Cost Runtime:** Lean [`requirements.txt`](requirements.txt) powers [`Dockerfile`](Dockerfile) (`streamlit run app.py` on port `8501`) and `workflow_dispatch` hourly runs ([`.github/workflows/hourly_worker.yml`](.github/workflows/hourly_worker.yml)); training, data-fetch, and test deps live in [`requirements-dev.txt`](requirements-dev.txt).

---

## Quick Start

```bash
git clone https://github.com/MohitSingh-2335/Mudra.git && cd Mudra
pip install -r requirements.txt      # Runtime (Streamlit, FastAPI, worker, Docker)
pip install -r requirements-dev.txt  # Adds training, data-fetch & pytest tools
pytest tests/ -q                     # 136 passed (offline isolated)
uvicorn src.api:app --port 8000      # FastAPI (/health public; protected routes require MUDRA_API_TOKEN)
streamlit run app.py                 # Read-only dashboard at http://localhost:8501
python scripts/run_hourly_worker.py  # Single ingestion, inference, T+1h reconciliation & audit cycle
```

---

## Documentation

- **Architecture & Decisions:** [TECH_DECISIONS.md](docs/TECH_DECISIONS.md)
- **Model Cards & Notebook:** [Model Evolution Ledger](docs/reports/model_evolution_ledger.md) · [M1 `xgb_onnx_v1.0.0`](docs/models/model_1_xgb_v1.md) · [M2 `xgb_v2.0.0`](docs/models/model_2_xgb_v2.md) · [M3 `lgbm_v3.0.0`](docs/models/model_3_lgbm_v3.md) · [Model 3 Notebook](models/model-3.ipynb)
- **Experiment Reports & CSVs:** [Phase 1 Classical](docs/reports/classical_model_backtesting.md) · [Phase 2 Zero-Shot](docs/reports/foundation_model_zero_shot_evaluation.md) · [Phase 3A Fear & Greed](docs/reports/fear_greed_feature_evaluation.md) · [Phase 3B On-Chain](docs/reports/onchain_metrics_evaluation.md) · [`model_comparison_backtest.csv`](data/results/model_comparison_backtest.csv) · [`walk_forward_validation.csv`](data/results/walk_forward_validation.csv) · [`zero_shot_chronos_results.csv`](data/results/zero_shot_chronos_results.csv) · [`zero_shot_timesfm_results.csv`](data/results/zero_shot_timesfm_results.csv) · [`zero_shot_moirai_results.csv`](data/results/zero_shot_moirai_results.csv)
- **Incident Post-Mortems:** [2026-12-02 Neon Egress (`-87.3%`)](docs/incidents/2026-12-02-neon-network-egress.md) · [2026-11-25 Windows Teardown](docs/incidents/2026-11-25-windows-cuda-teardown.md) · [2026-11-25 Parity & Dual RAG](docs/incidents/2026-11-25-feature-parity-and-dual-rag.md) · [2026-11-24 DB, TreeSHAP & SDK](docs/incidents/2026-11-24-postgres-sync-treesap-and-sdk.md) · [2026-10-13 Cloud Feed, RAM & Causality](docs/incidents/2026-10-13-cloud-feed-ram-and-causality.md) · [2026-10-09 Leakage & SVC Timeout](docs/incidents/2026-10-09-leakage-and-svc-timeout.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md) (`v0.1.0` through `2026-12-31` hardening)

---

## Limitations

- **Negative Hourly Edge:** Under `~0.14%` (`0.13995%`) round-trip friction in [`config.py`](config.py), live hourly forecasts stay sub-hurdle (`max |pred_ret| < 0.05%`), keeping the paper ledger in cash (`HOLD`).
- **Model ID & Split Reuse:** `xgb_onnx_v1.0.0` is retained as an immutable Postgres telemetry key; active M1 artifacts are SHA-256 verified `joblib` `.pkl` files for native TreeSHAP (`onnxruntime` is used only for local CPU MiniLM RAG embeddings). The `6,998`-hour holdout split has been reused across Model 1–3 evaluations.
- **Backtest Provenance:** The archived [`backtest_performance.png`](docs/images/backtest_performance.png) ends at `-17.66%` (`~$8,234` vs `-45.41%` BTC buy-and-hold), while the local untracked 125-trade equity curve (`data/results/backtest_equity_curve.csv`) ends at `$8,079.39` (`-19.21%`). Historical `0.20%`-fee `0.50` sweeps lost `-94.01%` over `1,359` XGBoost trades ([`model_comparison_backtest.csv`](data/results/model_comparison_backtest.csv)) and `-92.47%` over `1,196` trades ([Phase 3A](docs/reports/fear_greed_feature_evaluation.md)).
- **Simulation-Only Scope:** Virtual `$10,000` paper ledger only (no real-money exchange API keys, order-book depth, or GPU deep learning in production); Model 4 remains deferred until clean post-Nov-25 telemetry matures (`168h+`).

---

## License & Contact

Licensed under the [MIT License](LICENSE). Academic research and software engineering project; all paper-trading logs represent virtual simulation rather than financial advice.

Contact: `2335mohitsingh@gmail.com` · [GitHub](https://github.com/MohitSingh-2335) · [LinkedIn](https://www.linkedin.com/in/mohit-singh-172548253/)
