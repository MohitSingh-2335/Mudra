# Mudra — Bitcoin 1-Hour ML Forecasting & Autonomous MLOps Platform

**Can tabular GBDTs or zero-shot time-series foundation models forecast next-hour `BTC/USDT` returns cleanly enough to beat exchange transaction costs?**  
Across **34,990 hours** of Binance market data under a strict leak-free chronological split, Bonferroni multiple-comparison correction, and walk-forward validation, **the honest answer is no**: persistence wins on price RMSE (`$398.77`), directional accuracy plateaus at **53.26%**, and **`~0.14%` round-trip execution friction** erases naive hourly trading edge. Mudra pairs that documented negative result with an autonomous 24/7 Neon PostgreSQL evaluation loop, `T+1h` per-row TreeSHAP Gemini post-mortems, and a 4-layer `src/ai/` LangGraph + MCP + ChromaDB stack.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mudra-trading.streamlit.app)
[![CI/CD Pipeline](https://github.com/MohitSingh-2335/Mudra/actions/workflows/ci.yml/badge.svg)](https://github.com/MohitSingh-2335/Mudra/actions/workflows/ci.yml)
[![Hourly Worker](https://github.com/MohitSingh-2335/Mudra/actions/workflows/hourly_worker.yml/badge.svg)](https://github.com/MohitSingh-2335/Mudra/actions/workflows/hourly_worker.yml)
[![Tests Passing](https://img.shields.io/badge/pytest-101%20passed-00C087?logo=pytest&logoColor=white)](https://github.com/MohitSingh-2335/Mudra)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-8A2BE2)](https://langchain-ai.github.io/langgraph/)
[![PostgreSQL](https://img.shields.io/badge/Database-Neon%20PostgreSQL-00E599?logo=postgresql&logoColor=white)](https://neon.tech/)

**Live Dashboard (`v1.2.1`):** [`https://mudra-trading.streamlit.app`](https://mudra-trading.streamlit.app) · **Repository:** [`https://github.com/MohitSingh-2335/Mudra.git`](https://github.com/MohitSingh-2335/Mudra.git) · **Author:** Mohit Singh

---

## 1. System Architecture: ML Engine & 4-Layer AI (`src/ai/`)

```mermaid
flowchart LR
    Cron["GitHub Actions :15 UTC Cron\nscripts/run_hourly_worker.py"] --> Ingest["Market & Macro Ingestion\nBinance Vision c[9] + FnG + On-Chain"]
    Ingest --> Feat["Causal Feature Pipeline\nsrc/feature_engineering.py\n& SHA-256 Loader"]
    Feat --> Models["Multi-Model Inference\nM1 (Active) + M2/M3 (Shadow)"]
    Models --> Reconcile["T+1h Ground Truth + TreeSHAP\nsrc/explainability.py -> Gemini Post-Mortem"]
    Models --> Council["4-Layer src/ai/ Stack\nMCP stdio · Gemini/MiniLM RAG · LangGraph · Gemini"]
    Reconcile --> DB["Neon Serverless PostgreSQL\n8 Production Audit Tables"]
    Council --> DB
    DB --> Apps["Streamlit Dashboard & FastAPI\napp.py · src/api.py"]
```

- **ML Inference & Integrity ([`src/model_loader.py`](src/model_loader.py), [`src/feature_engineering.py`](src/feature_engineering.py)):** Runs dual XGBoost/LightGBM regressor + classifier pairs (`M1` active, `M2`/`M3` shadow) with fail-closed SHA-256 checks before `joblib` loading and causal feature/NaN guards.
- **Layer 1 — Structured LLM Post-Mortems ([`src/ai/llm.py`](src/ai/llm.py)):** Uses `google-genai` fallback (`gemini-3.1-flash-lite` chain), Pydantic output schemas (`HourlyPostmortemOutput`, `MarketAnalystReport`), HTTP `429` cooldowns, LangSmith tracing, and `api_telemetry` tracking.
- **Layer 2 — Real FastMCP `stdio` Client ([`src/ai/mcp_client.py`](src/ai/mcp_client.py), [`src/mcp_server.py`](src/mcp_server.py)):** Fetches Deribit/Kraken perpetual funding rates and CryptoCompare/RSS headlines (`6s` timeout) concurrently ahead of Neon error lookups (`8s` timeout).
- **Layer 3 — Hybrid Dual-Collection RAG ([`src/ai/rag.py`](src/ai/rag.py)):** Indexes `T+1h` Neon outcomes with `gemini-embedding-001` (`768`-dim, `mudra_rag_gemini_v1`) and switches cleanly to CPU ONNX MiniLM (`384`-dim, `mudra_rag_minilm_v1`) during 15-minute `429` cooldowns without mixing vector dimensions.
- **Layer 4 — 2-Node LangGraph Council ([`src/ai/workflow.py`](src/ai/workflow.py)):** `StateGraph` (`strategist_node -> risk_critic_node`) enforcing fee-hurdle and `3.8%` volatility vetoes (`use_llm=False` in automated hourly jobs; `use_llm=True` with multi-model consensus in interactive UI/API runs).
- **8-Table Neon PostgreSQL Store ([`src/database.py`](src/database.py)):** `market_ticks`, `model_predictions`, `reconciliations`, `hourly_postmortems` (Gemini diagnosis JSON + per-row TreeSHAP drivers), `council_audits`, `paper_portfolio` (advisory-locked), `api_telemetry`, and `model_registry`.

---

## 2. Empirical ML Verdict & Research Benchmarks

To eliminate lookahead bias from shuffled `train_test_split` crypto benchmarks, Mudra enforces strict chronological partitioning with a **1-hour purge buffer** and `D-1` day-lagged macro/on-chain joins:

```text
CLEAN DATASET (34,990 Validated 1-Hour BTC/USDT Candles, 2022-07-08 to 2026-07-06):
├── Train Partition (80% — 27,991 Hours) : 2022-07-08 13:00 UTC -> 2025-09-17 17:00 UTC
├── Purge Buffer    (1-Hour Target Guard): 2025-09-17 18:00 UTC (excluded)
└── Holdout Test    (20% — 6,998 Hours)  : 2025-09-17 19:00 UTC -> 2026-07-06 08:00 UTC
```

- **Regression & Direction Ceiling (6,998-Hour Holdout):** Naive Persistence wins RMSE (`$398.77`, MAE `0.003198`). Model 1 hits **53.26%** accuracy (`0.6914` log-loss vs. `0.6931` coin flip); stationary LightGBM Model 3 leads log-loss (**0.6913**) and rank correlation (**+0.0211** Spearman IC, `p = 0.0772`); zero-shot foundation models scored **48.60%–49.60%**.
- **Execution Friction Floor (`~0.14%` Round-Trip):** Configured with `0.05%` taker fee + `0.02%` slippage per side (`0.13995%` round-trip hurdle in [`config.py`](config.py)). Unfiltered hourly signals lost **-92.47%** over 1,196 trades, while live forecasts stay sub-hurdle (`max |pred_ret| < 0.05%`), keeping paper trading in cash (`HOLD`).

![Model Benchmark Comparison](docs/images/model_benchmark_comparison.png)

| Model / Baseline | Role | Features & Calibration | Regressor RMSE (USD) | Return MAE | Dir. Accuracy | Log-Loss | Details |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Naive Persistence** | Baseline | $\hat{P}_{t+1} = P_t$ | **$398.77** | **0.003198** | 50.39% | 0.6931 | [Model Evolution Ledger](docs/reports/model_evolution_ledger.md) |
| **Model 1 (`xgb_onnx_v1.0.0`)** | Active Production | 39 Clf / 26 Reg (`.pkl` XGBoost; legacy ID) | $399.47 | 0.003221 | **53.26%** | 0.6914 | [Model 1 Card](docs/models/model_1_xgb_v1.md) |
| **Model 2 (`xgb_v2.0.0`)** | Live Shadow | 36 features (raw price levels pruned) | $401.12 | 0.003222 | 52.07% | 0.6926 | [Model 2 Card](docs/models/model_2_xgb_v2.md) |
| **Model 3 (`lgbm_v3.0.0`)** | Shadow Candidate | 29 strictly stationary + Platt sigmoid | $400.22 | 0.003220 | 52.89% | **0.6913** | [Model 3 Card](docs/models/model_3_lgbm_v3.md) |
| **Amazon Chronos-2** | Zero-Shot TSFM | Rolling 1-step (`amazon/chronos-2`) | $322.65 *(subset vs $310.06 naive)* | — | 49.60% | — | [Foundation Eval](docs/reports/foundation_model_zero_shot_evaluation.md) |
| **Google TimesFM 2.5** | Zero-Shot TSFM | Rolling 1-step (`timesfm-2.5-200m`) | $314.65 *(subset vs $310.06 naive)* | — | 48.60% | — | [Foundation Eval](docs/reports/foundation_model_zero_shot_evaluation.md) |
| **Salesforce Moirai 2.0** | Zero-Shot TSFM | Rolling 1-step (`moirai-2.0-R-small`) | $316.35 *(subset vs $310.06 naive)* | — | 49.20% | — | [Foundation Eval](docs/reports/foundation_model_zero_shot_evaluation.md) |

### TreeSHAP Attribution, Fee-Hurdle Backtest & Live Neon Proof

| Classifier Feature Importance (Direction) | Regressor Feature Importance (Return) |
| :---: | :---: |
| ![TreeSHAP Classifier Feature Importance](docs/images/shap_classifier_summary.png) | ![TreeSHAP Regressor Feature Importance](docs/images/shap_regressor_summary.png) |

*TreeSHAP holdout attribution (`v1_39features`): order flow (`taker_buy_ratio`), intra-candle volatility, and short momentum drive signal; Model 2 and Model 3 strip drifting dollar scales into scale-invariant ratios and log z-scores.*

![Holdout Strategy Backtest Performance](docs/images/backtest_performance.png)

*6,998-hour holdout backtest (`$10,000` start): unfiltered hourly trading loses `-92.47%` under fees across 1,196 trades, while hurdle gating preserves capital (`-17.66%` vs. `-45.41%` BTC buy-and-hold).*

![Live Ground Truth Reconciliation](docs/images/ground_truth_reconciliation.png)

*Live trailing `T+1h` reconciliation from Neon PostgreSQL (`market_ticks` vs. `reconciliations`): green indicates directional hits (`UP`/`DOWN`) and red indicates misses.*

---

## 3. Scope, Documentation & Quick Start

### Scope & What Mudra Does Not Cover
- **Included:** Virtual `$10,000` paper ledger (`~0.14%` friction hurdle), 1-hour Binance/Coinbase candles, CPU XGBoost/LightGBM (`M1` active, `M2`/`M3` shadow), and `T+1h` Neon audit + Gemini/MiniLM RAG.
- **Not included:** No real-money exchange execution or API keys, no order-book depth/liquidation heatmaps, no GPU deep learning in production, and **no Model 4 yet** (waiting for clean post-Nov-25 derivatives and news hours past `168h+`).

### Documentation Guide (What Each File Contains)
- **Design Decisions ([`docs/TECH_DECISIONS.md`](docs/TECH_DECISIONS.md)):** Why Mudra chose Neon PostgreSQL, FastMCP `stdio`, dual Gemini/MiniLM RAG, LangGraph, and CPU GBDTs over SQLite or LSTMs *(excludes CI/Docker files)*.
- **Models & Promotion Gates ([`Model Evolution Ledger`](docs/reports/model_evolution_ledger.md), [M1](docs/models/model_1_xgb_v1.md), [M2](docs/models/model_2_xgb_v2.md), [M3](docs/models/model_3_lgbm_v3.md)):** Feature lists, hyperparameters, SHA-256 digests, and the 5 promotion gates explaining why M1 stays active and M2/M3 stay in shadow testing.
- **Experiment Reports ([Phase 1](docs/reports/classical_model_backtesting.md), [Phase 2](docs/reports/foundation_model_zero_shot_evaluation.md), [Phase 3A](docs/reports/fear_greed_feature_evaluation.md), [Phase 3B](docs/reports/onchain_metrics_evaluation.md)):** Empirical negative results showing why OHLCV sweeps failed Bonferroni tests, zero-shot TSFMs scored `48.6%–49.6%`, and daily FNG/on-chain worsened walk-forward returns (`-0.32%` / `-1.82%`).
- **Production Incident Post-Mortems (`docs/incidents/`):** `6` problem -> root-cause -> verified-fix notes: [Leakage/SVC](docs/incidents/2026-10-09-leakage-and-svc-timeout.md), [Geo-Block/RAM/Causality](docs/incidents/2026-10-13-cloud-feed-ram-and-causality.md), [Neon Triggers/TreeSHAP/SDK](docs/incidents/2026-11-24-postgres-sync-treesap-and-sdk.md), [Parity & Dual RAG](docs/incidents/2026-11-25-feature-parity-and-dual-rag.md), [Windows DLL Crash](docs/incidents/2026-11-25-windows-cuda-teardown.md), and [Neon 5.53 GB Egress (`-87.3%`)](docs/incidents/2026-12-02-neon-network-egress.md).
- **Release History ([`CHANGELOG.md`](CHANGELOG.md)):** Milestone summary (`v0.1.0` -> `v1.2.1`) and known limits *(small code cleanups live only in Git commits)*.

### Quick Start & Layout
```bash
git clone https://github.com/MohitSingh-2335/Mudra.git
cd Mudra

pip install -r requirements.txt
pytest tests/ -q                     # 101 passed (causality, SHA-256, engine, DB, AI layers)
streamlit run app.py                 # Dashboard at http://localhost:8501
uvicorn src.api:app --port 8000      # FastAPI service (/health, /predict, /explain, /analyze, /agents/trade)
python scripts/run_hourly_worker.py  # Single ingestion, M1/M2/M3 inference, T+1h reconciliation & audit cycle
```

```text
Mudra/
├── README.md, CHANGELOG.md, app.py, config.py, Dockerfile, docker-compose.yml, requirements.txt
├── .github/workflows/      # ci.yml (pytest + Docker), hourly_worker.yml (:15 UTC), keep_streamlit_awake.yml
├── artifacts/models/       # SHA-256 verified M1/M2/M3 pickles & JSON manifests
├── data/                   # Cleaned 34,990-row dataset, backtest & zero-shot CSV results
├── docs/                   # TECH_DECISIONS.md, models/, reports/, incidents/, images/
├── scripts/                # run_hourly_worker.py, run_pipeline.py, migrate_db.py, generate_readme_figures.py
├── src/                    # engine.py, feature_engineering.py, data_preprocessing.py, database.py,
│                           # model_loader.py, explainability.py, backtesting.py, api.py, mcp_server.py
│   └── ai/                 # 4-layer agent stack: llm.py, mcp_client.py, rag.py, workflow.py
└── tests/                  # 101 automated unit & integration tests (pytest)
```

---

## License & Disclaimer

Licensed under the [MIT License](LICENSE). Mudra is an academic research and software engineering project; all paper-trading logs represent virtual simulation rather than financial advice.
