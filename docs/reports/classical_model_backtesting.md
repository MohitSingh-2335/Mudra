# Phase 1 Report — Classical ML Backtesting (BTC/USDT, 1H)

**Verdict:** No fee-surviving edge found. Confirms why Model 1 trades only above the exchange friction hurdle.

---

## 1. Question & Setup
Can classical classifiers (`LogisticRegression`, `SVC`, `XGBoost`) predicting next-hour `BTC/USDT` direction beat Buy & Hold after exchange fees on a strict chronological split?

- **Data & Split:** Chronological split on [`data/processed/featured_btc_data.csv`](../../data/processed/featured_btc_data.csv) (never random `train_test_split`, which leaks adjacent hourly returns). `SVC`/`SVR` capped at latest `15,000` training rows.
- **Target Fix:** Regressors on raw close price lost to naive persistence (`$398.63` RMSE), so targets were reframed as fractional returns (`Target_Return`) and binary direction (`Target_Movement`).
- **Historical Backtest Fees:** Simulated at `0.10%` per side (`0.20%` round trip, Binance VIP-0 baseline). *(Live config later updated to `0.07%`/side = `~0.14%` round trip in [`config.py`](../../config.py).)*

---

## 2. Measured Results (`data/results/`)

- **Regression:** All classical regressors (`LinearRegression $399.39`, `SVR $403.82`, `XGBoost $403.92`, `RandomForest $409.03`) lost to Naive Persistence (`$398.63`).
- **Classification Accuracy (Holdout vs `49.58%` Baseline):** `LogisticRegression 52.49%`, `SVC 52.26%`, `XGBoost 52.15%`, `RandomForest 51.36%`.
- **Threshold Sweep (`0.50–0.70`, `27` configs in [`model_comparison_backtest.csv`](../../data/results/model_comparison_backtest.csv)):**
  - At `0.50–0.60`, every model lost **`-14%` to `-94%`** due to `0.20%` fee churn (vs `-46%` Buy & Hold).
  - Top sweep outlier (`LogReg @ 0.68`: `+6.18%`, `88.9%` win rate, `n=9` trades) gave raw `p=0.0195`, failing Bonferroni correction across 27 sweeps (`0.05 / 27 = 0.0019`).
- **5-Window Walk-Forward Test ([`walk_forward_validation.csv`](../../data/results/walk_forward_validation.csv)):** `LogReg @ 0.68` beat Buy & Hold in only **1 of 5 windows** (`mean -0.52%`, `std 3.93%`), proving the `+6.18%` result was small-sample variance.

---

## 3. Decision & Known Limits
- **Ruled out:** Trading every hourly signal with classical technical/OHLCV features against `0.14%–0.20%` round-trip fees.
- **Retained:** [`src/backtesting.py`](../../src/backtesting.py) and CSV outputs in [`data/results/`](../../data/results/) (standalone one-off sweep scripts were pruned after saving CSV outputs).
