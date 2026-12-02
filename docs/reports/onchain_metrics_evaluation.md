# Phase 3B Report — On-Chain Network Metrics Evaluation (BTC/USDT, 1H)

**Verdict:** Negative result (`mean -1.82%` walk-forward return vs `-0.32%` in Phase 3A). Confirms daily macro/on-chain metrics do not break the `~53%` `1h` BTC ceiling.

---

## 1. Question & Setup
Does adding daily Bitcoin network metrics (`onchain_num_tx_change`, `onchain_hash_rate_change`, `onchain_miners_revenue_change` as `D-1` lagged % changes from Blockchain.info) improve `1h` predictions on top of Phase 3A (`+FNG`)?

- **Pipeline Wiring:** [`merge_onchain`](../../src/data_preprocessing.py), [`src/feature_engineering.py`](../../src/feature_engineering.py), and [`src/model_training.py`](../../src/model_training.py) (`15,000`-row SVC training cap added). Day-over-day % changes replaced raw levels to limit trend drift.

---

## 2. Measured Results (Phase 1 vs 3A vs 3B)

| Variant | SVC Acc | LogReg @ `0.68` (`n`) | Bonferroni Check (`0.0056`) | Walk-Forward Wins | Mean WF Return |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 (OHLCV only)** | `52.26%` | `+6.18%` (`n=9`) | `p=0.0195` (Fails) | `1 / 5` | `-0.52%` |
| **Phase 3A (+FNG)** | `52.42%` | `+4.62%` (`n=8`) | `p=0.0352` (Fails) | `1 / 5` | `-0.32%` |
| **Phase 3B (+FNG+On-Chain)** | `52.37%` | `+5.17%` (`n=6`) | `p=0.0156` (Fails) | `1 / 5` | **`-1.82%`** |

*(XGBoost RMSE on Phase 3B was `$411.30` vs `$395.52` naive on that aligned dataset subset.)*

---

## 3. Decision & Known Limits
- **Why it degraded:** Like Fear & Greed, daily blockchain metrics stay constant across `24` hourly rows, adding extra dimensions without hourly signal.
- **Decision:** Closed Phase 1–3 as an honest documented negative result for `1h` directional fee-clearing strategies and shifted live execution focus to fee-hurdle gating and risk post-mortems.
- **Known limitation:** Intraday liquidation heatmaps and exchange order-book depth were not tested here.
