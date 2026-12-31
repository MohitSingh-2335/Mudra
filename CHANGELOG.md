# Changelog

Start-to-end versioned milestone and incident history for Mudra (`2025-07` -> `2026-12-31`).  
Small chores, formatting edits, and minor single-file cleanups live only in Git commit history.

---

## [Unreleased] - 2026-12-31

### Hardened
- **Temporal, Order-Flow & Access Controls:** Consolidated purged temporal split/CV guards, missing order-flow handling (skips inference instead of fabricating `0.50` fallback ratios, preserving protective exits), fail-closed FastAPI Bearer `MUDRA_API_TOKEN` auth with explicit `MUDRA_CORS_ALLOWED_ORIGINS`, read-only public Streamlit UI, and per-call RAG embedding permissions onto `main`.
- **Hermetic Offline Pytest (`tests/conftest.py`):** Added pre-import isolation for secret files, temp SQLite/Chroma/MLflow directories, outbound sockets/HTTP, and MCP `stdio` subprocesses using the tracked `tests/fixtures/BTCUSDT-1H.csv` fixture (`136 passed`).

### Changed
- **Scheduler, Links & Dependencies:** Removed the redundant `schedule:` (`:15 UTC`) cron from `.github/workflows/hourly_worker.yml` (external `cron-job.org` `:01 UTC` -> `workflow_dispatch` only for Neon `0.25 CU`); allow-listed the `5` report-linked CSVs under `data/results/` in `.gitignore`; split offline training/data-fetch/test packages into `requirements-dev.txt` (removing unused `scipy`) and pointed `ci.yml` at it while keeping `Dockerfile` and the hourly worker on lean `requirements.txt`.
- **Artifacts & Documentation Sync:** Restored original Model 1 TreeSHAP plots and CSV from `5090c2e`, copied `models/model-3.ipynb` from `model-3`, updated README badges (`CI/CD` pinned to `main`, `Hourly Worker` removed, `pytest` `136 passed`), documented `xgb_onnx_v1.0.0` as an immutable Postgres telemetry key for SHA-256 verified `.pkl` artifacts, and corrected dataset counts (`34,991` rows), canonical naive MAE (`0.003218` vs M3 window `0.003198`), last-500h zero-shot window, and backtest CSV attributions.

---

## [1.2.1] - 2026-12-02

### Fixed
- **ChromaDB RAG Sync & Diagnostics ([`src/ai/rag.py`](src/ai/rag.py), [`app.py`](app.py)):** Projected Neon RAG fetches onto `11` needed columns, capped cold-start Gemini indexing at `80` predictions (`40`-item batches under Google's `100` embeddings/min free-tier quota) while mirroring `150` rows locally into free ONNX MiniLM, added `1800s` periodic re-sync, removed fake hash fallback outside `pytest`, silenced Chroma `0.5.3` `posthog.capture()` log errors, and surfaced ChromaDB/Neon failures explicitly in Tab 4.
- **Windows Entrypoint Preload, Schema Routing & App Version ([`config.py`](config.py), [`scripts/run_pipeline.py`](scripts/run_pipeline.py), [`src/api.py`](src/api.py), [`src/engine.py`](src/engine.py), [`app.py`](app.py)):** Preloaded `src` (`onnxruntime`) before `numpy`/`pandas`/`shap` across standalone scripts and core modules (`run_pipeline.py`, `api.py`, `engine.py`, `backtesting.py`, `explainability.py`, `model_training.py`, `ai/workflow.py`) to eliminate Windows `0xC0000005` startup crashes, routed registered models' `regressor_features` explicitly in both `app.py` and the shadow prediction loop in `src/engine.py`, and shared `APP_VERSION` (`1.2.1`) across `config.py`, the Streamlit sidebar footer, and FastAPI (`100/100` tests passing).

---

## [1.2.0] - 2026-12-02

### Improved
- Cut combined Neon PostgreSQL UI refresh payload by **-87.3%** (`1,788.8 KB` -> `226.6 KB`) by pruning market-tick feature fetches (`500` -> `5` rows), tightening chart limits (`150` / `168`), omitting unused `feature_snapshot` blobs in [`get_latest_hourly_postmortems`](src/database.py), and aggregating 24h telemetry in SQL `GROUP BY` ([Neon Egress Incident](docs/incidents/2026-12-02-neon-network-egress.md)).
- Raised Streamlit DB cache TTL (`60s` -> `1800s`) and removed `current_price` from `fetch_cloud_database_state()` cache keys so Neon scales to zero cleanly when idle.

### Added
- Unit tests for projected post-mortems, SQL `GROUP BY` telemetry, and sidebar breakdown summaries (`96/96` passing).

---

## [1.1.0] - 2026-11-25

### Added
- Hybrid dual-collection RAG ([`src/ai/rag.py`](src/ai/rag.py)) using `768`-dim `gemini-embedding-001` (`mudra_rag_gemini_v1`) primary search with automatic `15`-minute `429` cooldown fallback to CPU ONNX `local_minilm` (`mudra_rag_minilm_v1`).

### Fixed
- Preserved raw Binance `taker_buy_base_volume` (`c[9]`), enabled live `D-1` macro joins, fixed `lgbm_v3.0.0` `sma_10` window parity (`sma_10_true_dist_pct`), persisted `T`-aligned MCP snapshots onto `market_ticks`, cleaned `4` synthetic pre-Oct test rows from Neon `paper_portfolio`, and enforced `--require-postgres` in hourly cron ([Feature Parity & Dual RAG Incident](docs/incidents/2026-11-25-feature-parity-and-dual-rag.md)).
- Resolved Windows native teardown (`0xC0000409`) and DLL access violations (`0xC0000005`) via CPU booster restoration in `load_verified_model()` and `src` pre-imports ([Windows Teardown Incident](docs/incidents/2026-11-25-windows-cuda-teardown.md)).

### Improved
- Completed Model 1/2 manifest metrics, restored wrapped ground-truth HTML table in [`app.py`](app.py), regenerated README proof plots, and removed legacy compatibility shims and duplicate assets.

---

## [1.0.0] - 2026-11-24

### Added
- Multi-model registry and live shadow evaluation ([Model 2](docs/models/model_2_xgb_v2.md), [Model 3 LightGBM + Platt](docs/models/model_3_lgbm_v3.md)), 8-table Neon PostgreSQL persistence, FastMCP `stdio` server, modular 4-layer `src/ai/` LangGraph council, SHA-256 model loading, FastAPI service, and 24/7 GitHub Actions hourly worker.
- Per-row TreeSHAP drivers (`CalibratedClassifierCV` unwrapping), `UNEXPLAINED_OR_MISSING_SIGNAL` Gemini guard, and rolling 24h `api_telemetry` tracking ([Model Evolution Ledger](docs/reports/model_evolution_ledger.md), [Architecture Decisions](docs/TECH_DECISIONS.md)).

### Fixed
- Fixed Neon reconciliation trigger equation errors on shadow models, descending `get_portfolio_history()` sort bug showing stale dates, Streamlit Cloud SQLite `< 3.35.0` hook (`pysqlite3`), and `httpx`/`pydantic`/`google-genai` SDK conflicts ([DB, TreeSHAP & SDK Incident](docs/incidents/2026-11-24-postgres-sync-treesap-and-sdk.md)).

---

## [0.3.0] - 2026-10-18

### Fixed
- Resolved US Streamlit Cloud Binance geo-blocks (`data-api.binance.vision` + Coinbase fallback), Python 3.14 wheel build hangs (pinned Python 3.11), and Windows OpenMP DLL collisions + `1.2 GB` idle PyTorch RAM bloat ([Cloud Feed, RAM & Causality Incident](docs/incidents/2026-10-13-cloud-feed-ram-and-causality.md)).
- Fixed forming-candle leakage, TreeSHAP zero-padding, `close_lag_1` overwrite, stale-feed inference execution, `D-1` macro/on-chain causality (`bfill()` removed), strict `T+1h` reconciliation matching, and `--force` double-trade deduplication with PostgreSQL advisory locks.

---

## [0.2.0] - 2026-10-09

### Fixed
- Replaced leaked `train_test_split(..., shuffle=True)` with strict chronological `80/20` splits + 1-hour purge buffer, reframed targets from raw dollar price to fractional return, dropped `StandardScaler` from tree models, and replaced `45+`-minute `SVC` CPU lockups with GPU/hist XGBoost (`1.5s`) ([Leakage & SVC Incident](docs/incidents/2026-10-09-leakage-and-svc-timeout.md)).

### Evaluated
- Documented negative results across Phase 1 Classical Backtesting, Phase 2 Zero-Shot Foundation Models (`Chronos-2`, `TimesFM 2.5`, `Moirai 2.0`), Phase 3A Fear & Greed, and Phase 3B On-Chain metrics ([Phase 1](docs/reports/classical_model_backtesting.md), [Phase 2](docs/reports/foundation_model_zero_shot_evaluation.md)).

---

## [0.1.0] - 2025-07-31

### Added
- Initial `BTC/USDT` time-series ML notebook and Streamlit prototype (`8047550`).

---

### Known Limitations
- None of the tested `1h` models overcome `~0.14%` round-trip exchange friction reliably, so automated paper execution stays in `HOLD` cash preservation rather than forcing negative-expectancy trades.
- Clean post-fix live telemetry (`taker_buy_base_volume`, `Model 3` `sma_10` parity, and `T`-aligned derivatives/news snapshots) began accumulating on `2026-11-25` and needs `168h+` before production promotion decisions.
