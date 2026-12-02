# Changelog

Versioned release history for Mudra from initial baseline to live autonomous production.  
Minor chores, formatting tweaks, and single-test cleanups live only in Git history.

---

## [1.2.0] - 2026-12-02

### Improved
- Reduced combined Neon PostgreSQL UI refresh payload by **-87.3%** (`1,788.8 KB` -> `226.6 KB`) by slicing market-tick feature fetches (`500` -> `5` rows), tightening history chart windows (`150` / `168` rows), excluding unused `feature_snapshot` blobs in [`get_latest_hourly_postmortems`](src/database.py), and aggregating 24h telemetry in SQL `GROUP BY` ([Neon Egress Incident](docs/incidents/2026-12-02-neon-network-egress.md)).
- Raised Streamlit DB cache TTL (`60s` -> `1800s`) and removed `current_price` from `fetch_cloud_database_state()` cache keys so Neon scales to zero cleanly when idle.

### Added
- Unit tests covering projected post-mortems, SQL `GROUP BY` telemetry aggregation, and sidebar telemetry summaries (`96/96` passing).

---

## [1.1.0] - 2026-11-25

### Added
- Hybrid dual-collection RAG ([`src/ai/rag.py`](src/ai/rag.py)) combining `768`-dim `gemini-embedding-001` (`mudra_rag_gemini_v1`) primary search with automatic `15`-minute `429` cooldown fallback to CPU ONNX `local_minilm` (`mudra_rag_minilm_v1`), plus live countdown badge in Tab 4.

### Fixed
- Preserved raw Binance `taker_buy_base_volume` (`c[9]`), enabled live `D-1` macro enrichment, fixed `lgbm_v3.0.0` `sma_10` window parity (`sma_10_true_dist_pct`), persisted `T`-aligned MCP snapshots onto `market_ticks`, cleaned `4` pre-Oct test trades from Neon `paper_portfolio`, and enforced `--require-postgres` in the hourly cron ([Feature Parity & Dual RAG Incident](docs/incidents/2026-11-25-feature-parity-and-dual-rag.md)).
- Fixed Windows native teardown and OpenMP/ONNX DLL exit crashes by moving CPU booster patching into `load_verified_model()` and pre-loading `src` in the figure script ([Windows Teardown Incident](docs/incidents/2026-11-25-windows-cuda-teardown.md)).

### Improved
- Completed Model 1/2 manifest holdout metrics, restored the wrapped ground-truth HTML table in [`app.py`](app.py), regenerated all README proof charts, and removed redundant legacy wrappers/duplicates.

---

## [1.0.0] - 2026-11-21

### Added
- Multi-model registry and live shadow evaluation ([Model 2](docs/models/model_2_xgb_v2.md), [Model 3 LightGBM + Platt](docs/models/model_3_lgbm_v3.md)), 8-table Neon PostgreSQL store, FastMCP `stdio` server, 2-node LangGraph council, SHA-256 artifact verification, FastAPI service, and GitHub Actions hourly cron.
- Per-row TreeSHAP + structured Gemini post-mortems (`hourly_postmortems`) and chronological Phase 1–3 research evaluations ([Model Evolution Ledger](docs/reports/model_evolution_ledger.md), [Architecture Decisions](docs/TECH_DECISIONS.md)).

---

## [0.1.0] - 2025-07-31

### Added
- Initial `BTC/USDT` time-series ML baseline and Streamlit prototype (`8047550`).

---

### Known Limitations
- None of the tested `1h` models overcome `~0.14%` round-trip exchange friction reliably, so automated paper execution remains in `HOLD` cash preservation rather than forcing negative-expectancy trades.
- Clean post-fix live telemetry (`taker_buy_base_volume`, `Model 3` `sma_10` parity, and `T`-aligned derivatives/news snapshots) began accumulating on `2026-11-25` and needs `168h+` before promotion decisions.
