# Phase 3A Report — Fear & Greed Sentiment Evaluation (BTC/USDT, 1H)

**Verdict:** Negative result for hourly direction alpha (`+0.16 pp` on SVC; worse XGBoost RMSE). Retained only as daily `D-1` macro context for the AI council.

---

## 1. Question & Setup
Does adding the daily crypto Fear & Greed Index (`fng_value` + 3-day mean `fng_mean_3d`, shifted `D-1` to prevent intraday lookahead) improve `1h` forecasting or post-fee backtest returns over Phase 1?

- **Pipeline Wiring:** Implemented via [`merge_fear_greed`](../../src/data_preprocessing.py) and [`src/feature_engineering.py`](../../src/feature_engineering.py), keeping all Phase 1 models, split boundaries, and `0.10%`/side backtest fees identical.

---

## 2. Measured Results

- **Holdout Model Impact:** `SVC` moved `52.26% -> 52.42%` (`+0.16 pp`, within noise); `XGBoost` price-equivalent RMSE worsened (`$403.92 -> $421.86` vs `$398.79` naive).
- **Threshold Sweep (`LogReg` `0.50–0.70`):**
  - Low/mid thresholds lost heavily (`0.50`: `1,196` trades, **`-92.47%`**; `0.60`: `183` trades, `-28.13%` vs `-45.59%` Buy & Hold).
  - Top single-split outlier (`0.68`: `+4.62%`, `87.5%` win rate, `n=8` trades) gave `p=0.0352`, failing Bonferroni correction (`0.05 / 9 = 0.0056`).
- **5-Window Walk-Forward Test:** Beat Buy & Hold in only **1 of 5 windows** (`mean -0.32%`, `std 1.21%`).

---

## 3. Decision & Known Limits
- **Why it failed:** Daily sentiment updates once every `24` hours; repeating one daily number across `24` hourly candles carries almost zero hour-to-hour signal.
- **Decision:** Rejected as a standalone `1h` alpha source, kept lagged `D-1` FNG in [`src/data_preprocessing.py`](../../src/data_preprocessing.py) solely as macro regime context for Gemini post-mortems and LangGraph RAG queries.
