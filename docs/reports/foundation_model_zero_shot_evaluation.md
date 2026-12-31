# Phase 2 Report — Zero-Shot Time-Series Foundation Models (BTC/USDT, 1H)

**Verdict:** Negative result. Zero-shot foundation models scored `48.6%–49.6%` directional accuracy and lost on RMSE, so heavy TSFM packages were not kept in production.

---

## 1. Question & Setup
Do pretrained time-series foundation models beat naive persistence or classical ML (`52.49%` LogReg) out of the box without fine-tuning?

- **Candidates Tested:** Amazon `Chronos-2`, Google `TimesFM 2.5 (200M)`, and Salesforce `Moirai 2.0 (small)`.
- **Eval Subset:** Last `500` hours from the chronological holdout partition (`2026-06-15 14:00:00` to `2026-07-06 09:00:00 UTC`), each conditioned on a rolling `512`-hour raw price context (`CONTEXT_LEN=512`).

---

## 2. Measured Results (`data/results/zero_shot_*.csv`)

| Model | Holdout Subset RMSE | Naive RMSE (`$310.06`) | Beats Naive? | Directional Accuracy | Result CSV |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Chronos-2** | `$322.65` | `$310.06` | No | `49.60%` | [`zero_shot_chronos_results.csv`](../../data/results/zero_shot_chronos_results.csv) |
| **TimesFM 2.5** | `$314.65` | `$310.06` | No | `48.60%` | [`zero_shot_timesfm_results.csv`](../../data/results/zero_shot_timesfm_results.csv) |
| **Moirai 2.0** | `$316.35` | `$310.06` | No | `49.20%` | [`zero_shot_moirai_results.csv`](../../data/results/zero_shot_moirai_results.csv) |

---

## 3. Decision & Known Limits
- **Why they struggled:** All three models are trained mainly on smoother physical/operational time series (traffic, energy, weather) and received raw prices only without order-flow features (`taker_buy_ratio`).
- **Decision:** Closed Phase 2 without expensive GPU fine-tuning and removed heavy PyTorch/TSFM dependencies from `requirements.txt` (eval CSVs preserved under `data/results/`).
- **Known limitation:** Tested zero-shot on raw price history (last `500` hours: `2026-06-15 14:00:00` to `2026-07-06 09:00:00 UTC`); covariate-conditioned fine-tuning was left out of scope.
