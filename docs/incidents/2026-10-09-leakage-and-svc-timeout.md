# Incident Report — Temporal Data Leakage & SVC CPU Lockup (`2026-10-09`)

**Status:** Resolved across Phase 1 & Model 1 ([`src/model_training.py`](../../src/model_training.py), [`src/backtesting.py`](../../src/backtesting.py)).

---

## 1. Problems Observed
1. **Random Split Data Leakage:** Legacy training used `train_test_split(..., shuffle=True)`, leaking adjacent future hourly rows and rolling indicators across train/test boundaries.
2. **Raw Price Target Failure:** Predicting absolute dollar close (`Target_Close`) lost across all models to Naive Persistence (`$395.52`–`$398.77` RMSE) because tree splits cannot extrapolate shifting dollar regimes.
3. **45+ Minute `SVC` Lockup & Useless Scaler:** `RandomizedSearchCV` on `SVC(probability=True)` (`libsvm` $\mathcal{O}(n^3)$ scaling on `35,000+` rows) froze CPU for `45+` minutes, while `XGBRegressor` wrapped an unnecessary `StandardScaler`.

---

## 2. Fixes Applied & Verified Result
- Enforced strict **chronological `80/20` splits** (`df.iloc[:split_idx]`) plus a `1`-hour causality purge buffer between partitions.
- Reframed targets to **next-hour fractional return (`Target_Return`)** and binary movement direction (`Target_Movement`).
- Stripped `StandardScaler` from tree models and replaced `SVC` training bottlenecks with `XGBClassifier(tree_method='hist')`, cutting full model training from **`45+` minutes down to `1.5` seconds** on GPU (`52.34%` baseline -> `53.26%` tuned Model 1 accuracy vs `50.39%` naive on holdout).
- **Known limitation:** `XGBoost` price-equivalent RMSE (`$399.47`–`$404.40`) still trails Naive Persistence because `1h` BTC returns behave nearly as a random walk.
