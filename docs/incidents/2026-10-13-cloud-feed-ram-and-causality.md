# Incident Report — Cloud Feed Geo-Block, OpenMP RAM & Live Causality (`2026-10-13`)

**Status:** Resolved across [`app.py`](../../app.py), [`src/data_preprocessing.py`](../../src/data_preprocessing.py), [`src/feature_engineering.py`](../../src/feature_engineering.py), and [`src/engine.py`](../../src/engine.py).

---

## 1. Cloud Infrastructure Failures
1. **US AWS Geo-Restriction:** Running Binance.com API calls on US Streamlit Cloud nodes raised location restriction errors (`eligibility / restricted location`). Added `data-api.binance.vision` + US-accessible **Coinbase public candle fallback** and neutral `taker_buy_ratio = 0.50` fallback when order-flow columns are absent.
2. **Python 3.14 Build Stall & `1.2 GB` OpenMP Collision:** Streamlit Cloud defaulted to Python 3.14 (lacking prebuilt wheels for `pandas`/`xgboost`/`pyarrow`), and local PyTorch sentence embeddings collided with `vcomp140.dll` OpenMP while consuming `~1.2 GB` idle RAM. Pinned **Python 3.11** + [`packages.txt`](../../packages.txt) (`libgomp1`) and dropped PyTorch embeddings (`<80 MB` idle RAM, `-3 GB` wheel footprint).

---

## 2. Live Causality & Inference Fixes
- **Forming-Candle & Stale Inference Guards (`app.py`):** Excluded unclosed current-hour candles, suppressed predictions on `< 35` rows or stale replay data (`check_feed_staleness()`), and stopped TreeSHAP zero-padding and `close_lag_1` overwrites with current `close`.
- **`D-1` Alternative Data Causality ([`src/data_preprocessing.py`](../../src/data_preprocessing.py)):** Shifted daily Fear & Greed and Blockchain.com on-chain joins strictly to day `D-1` and removed all `bfill()` calls that leaked future metrics backward.
- **Strict `T+1h` Reconciliation & Idempotency ([`src/engine.py`](../../src/engine.py)):** Matched delayed reconciliations to `prior.timestamp + 1h` (never grading against arbitrary later closes) and guarded paper orders with PostgreSQL advisory locks against `--force` duplicates (`62/62` tests passing at completion).
- **Known limitation:** Coinbase fallback lacks taker buy order-flow breakdown (`taker_buy_ratio` remains neutral `None`/fallback during Binance outages).
