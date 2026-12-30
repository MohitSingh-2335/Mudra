# tests/test_temporal_evaluation.py
"""Isolated regression tests for temporal splitting, CV gap, and 1-hour target alignment."""

import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

import config
from src.backtesting import load_backtest_data, run_threshold_sweep
from src.feature_engineering import (
    CANONICAL_EVAL_START_TS,
    chronological_split_with_purge,
    create_features,
    extract_features_for_inference,
    filter_valid_precomputed_targets,
    resolve_eval_start_ts,
    validate_cv_splits,
)
from src.model_training import objective_classifier, objective_regressor


@pytest.fixture(autouse=True)
def _block_network_and_secrets(monkeypatch):
    # Python-level guard blocking outbound sockets, requests.get, and ambient DB/LLM env vars
    def _blocked(*args, **kwargs):
        raise RuntimeError("External network access is blocked in isolated temporal tests.")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr("requests.get", _blocked)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _make_synthetic_ohlcv(n_rows: int = 80, start: str = "2025-01-01 00:00:00", drop_indices=None) -> pd.DataFrame:
    # Build deterministic hourly OHLCV candles without external feeds
    ts = pd.date_range(start=start, periods=n_rows, freq="1h")
    idx = np.arange(n_rows, dtype=float)
    close = 50000.0 + np.sin(idx / 5.0) * 200.0 + idx * 10.0
    df = pd.DataFrame({
        "timestamp": ts,
        "open": close - 5.0,
        "high": close + 30.0,
        "low": close - 30.0,
        "close": close,
        "volume": 100.0 + (idx % 7) * 5.0,
        "number_of_trades": 500 + (idx % 11) * 10,
        "taker_buy_base_volume": 50.0 + (idx % 5) * 3.0,
        "taker_buy_ratio": 0.48 + (idx % 5) * 0.01,
        "fng_value": 50.0,
        "onchain_num_tx_change": 0.0,
        "onchain_hash_rate_change": 0.0,
        "onchain_miners_revenue_change": 0.0,
    })
    if drop_indices:
        df = df.drop(index=list(drop_indices)).reset_index(drop=True)
    return df


def test_chronological_split_ordering_and_single_purge_row():
    df = _make_synthetic_ohlcv(50)
    train_df, purge_df, test_df, summary = chronological_split_with_purge(df, split_ratio=0.8, purge_hours=1)

    assert len(train_df) == 40
    assert len(purge_df) == 1
    assert len(test_df) == 9
    assert train_df["timestamp"].is_monotonic_increasing
    assert test_df["timestamp"].is_monotonic_increasing
    assert train_df["timestamp"].iloc[-1] + pd.Timedelta(hours=1) == purge_df["timestamp"].iloc[0]
    assert train_df["timestamp"].iloc[-1] + pd.Timedelta(hours=1) < test_df["timestamp"].iloc[0]
    assert summary["purge_count"] == 1
    assert summary["split_idx"] == 40


def test_unsorted_input_sorted_deterministically_and_duplicates_rejected():
    df = _make_synthetic_ohlcv(40)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    tr1, pg1, te1, _ = chronological_split_with_purge(df, split_ratio=0.75, purge_hours=1)
    tr2, pg2, te2, _ = chronological_split_with_purge(shuffled, split_ratio=0.75, purge_hours=1)

    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(pg1, pg2)
    pd.testing.assert_frame_equal(te1, te2)

    dup = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        chronological_split_with_purge(dup)


def test_split_rejects_insufficient_rows_invalid_timestamps_and_zero_purge():
    short_df = _make_synthetic_ohlcv(10)
    with pytest.raises(ValueError, match="Insufficient rows"):
        chronological_split_with_purge(short_df, split_ratio=0.8, purge_hours=1, min_samples_per_split=6)

    with pytest.raises(ValueError, match="purge_hours"):
        chronological_split_with_purge(_make_synthetic_ohlcv(40), purge_hours=0, horizon_hours=1)

    bad_ts = _make_synthetic_ohlcv(20)
    bad_ts.loc[3, "timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="Invalid or missing timestamps"):
        chronological_split_with_purge(bad_ts)


def test_cv_splits_enforce_one_hour_label_gap_across_all_folds():
    df = _make_synthetic_ohlcv(60)
    purged_splits = list(TimeSeriesSplit(n_splits=5, gap=1).split(df))
    summaries = validate_cv_splits(df["timestamp"], purged_splits, horizon_hours=1)

    assert len(summaries) == 5
    for fold in summaries:
        assert fold["gap_rows"] == 1
        assert pd.Timestamp(fold["train_max_label_end_ts"]) < pd.Timestamp(fold["val_start_ts"])

    leaky_splits = list(TimeSeriesSplit(n_splits=5, gap=0).split(df))
    with pytest.raises(ValueError, match="violates temporal purge"):
        validate_cv_splits(df["timestamp"], leaky_splits, horizon_hours=1)


def test_training_objectives_use_purged_cv_without_real_xgboost(monkeypatch):
    import src.model_training as mt

    seen_folds = []

    class DummyEstimator:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    class DummyTrial:
        def suggest_int(self, name, low, high, step=1):
            return low

        def suggest_float(self, name, low, high, log=False):
            return low

    orig_validate = mt.validate_cv_splits

    def spy_validate(timestamps, splits, horizon_hours=1):
        res = orig_validate(timestamps, splits, horizon_hours=horizon_hours)
        seen_folds.append(res)
        return res

    monkeypatch.setattr(mt, "XGBRegressor", DummyEstimator)
    monkeypatch.setattr(mt, "XGBClassifier", DummyEstimator)
    monkeypatch.setattr(mt, "validate_cv_splits", spy_validate)

    df = _make_synthetic_ohlcv(50)
    X = df[["open", "high", "low", "close"]]
    y_reg = pd.Series(np.zeros(len(df)))
    y_clf = pd.Series(([0, 1] * 25))
    mt.objective_regressor(DummyTrial(), X, y_reg, df["close"], df["close"], timestamps=df["timestamp"])
    mt.objective_classifier(DummyTrial(), X, y_clf, timestamps=df["timestamp"])

    assert len(seen_folds) == 2
    for fold_list in seen_folds:
        assert len(fold_list) == 5
        assert all(f["gap_rows"] == 1 for f in fold_list)


def test_missing_candle_gap_invalidates_target_instead_of_multi_hour_or_zero_label():
    # Drop index 50 (2025-01-03 02:00) so index 49 (01:00) jumps 2h to 03:00
    df_gap = _make_synthetic_ohlcv(70, drop_indices=[50])
    gap_pre_ts = pd.Timestamp("2025-01-03 01:00:00")
    last_ts = df_gap["timestamp"].iloc[-1]

    feat_keep = create_features(df_gap, drop_na=False, is_training=True)
    gap_row = feat_keep.loc[feat_keep["timestamp"] == gap_pre_ts].iloc[0]
    last_row = feat_keep.loc[feat_keep["timestamp"] == last_ts].iloc[0]

    assert pd.isna(gap_row["Target_Close"])
    assert pd.isna(gap_row["Target_Return"])
    assert pd.isna(gap_row["Target_Movement"])
    assert pd.isna(last_row["Target_Close"])
    assert pd.isna(last_row["Target_Return"])
    assert pd.isna(last_row["Target_Movement"])

    # Consecutive hourly row keeps exact T+1h target alignment
    ok_row = feat_keep.loc[feat_keep["timestamp"] == pd.Timestamp("2025-01-03 00:00:00")].iloc[0]
    next_close = float(df_gap.loc[df_gap["timestamp"] == gap_pre_ts, "close"].iloc[0])
    assert ok_row["Target_Close"] == pytest.approx(next_close)
    assert ok_row["Target_Return"] == pytest.approx(next_close / float(ok_row["close"]) - 1.0)
    assert ok_row["Target_Movement"] == float(next_close > float(ok_row["close"]))

    # drop_na=True excludes both the gap row and terminal row and restores int labels
    feat_drop = create_features(df_gap, drop_na=True, is_training=True)
    assert gap_pre_ts not in set(feat_drop["timestamp"])
    assert last_ts not in set(feat_drop["timestamp"])
    assert pd.api.types.is_integer_dtype(feat_drop["Target_Movement"])


def test_inference_only_feature_construction_preserves_contract():
    df = _make_synthetic_ohlcv(50)
    inf_df = create_features(df, drop_na=False, is_training=False)
    for col in ("Target_Close", "Target_Return", "Target_Movement"):
        assert col not in inf_df.columns
    feats = extract_features_for_inference(df)
    for col in config.CLASSIFIER_FEATURES + config.REGRESSOR_FEATURES:
        assert col in feats
        assert np.isfinite(float(feats[col]))


def test_backtest_loader_and_threshold_sweep_enforce_purge_in_tmp_dir(tmp_path, monkeypatch):
    raw_df = _make_synthetic_ohlcv(120)
    raw_csv = tmp_path / "raw.csv"
    raw_df.to_csv(raw_csv, index=False)

    feat_df = create_features(raw_df, drop_na=True, is_training=True)
    feat_csv = tmp_path / "featured.csv"
    feat_df.to_csv(feat_csv, index=False)

    test_df = load_backtest_data(data_path=feat_csv, split_ratio=0.8, purge_hours=1, raw_data_path=raw_csv)
    expected_idx = int(len(feat_df) * 0.8)
    assert test_df["timestamp"].iloc[0] == feat_df["timestamp"].iloc[expected_idx + 1]
    assert feat_df["timestamp"].iloc[expected_idx] not in set(test_df["timestamp"])

    out_csv = tmp_path / "sweep.csv"

    seen_train_max = []
    import src.backtesting as bt

    orig_train_clf = bt.train_classifier

    def spy_train_clf(train_part, split_idx=None):
        seen_train_max.append(pd.to_datetime(train_part["timestamp"]).max())
        return orig_train_clf(train_part, split_idx=split_idx)

    monkeypatch.setattr(bt, "merge_fear_greed", lambda d, timestamp_col="timestamp": d.assign(fng_value=50.0))
    monkeypatch.setattr(
        bt,
        "merge_onchain",
        lambda d, timestamp_col="timestamp": d.assign(
            onchain_num_tx_change=0.0, onchain_hash_rate_change=0.0, onchain_miners_revenue_change=0.0
        ),
    )
    monkeypatch.setattr(bt, "train_classifier", spy_train_clf)

    res = run_threshold_sweep(data_path=raw_csv, output_path=out_csv, thresholds=[0.50, 0.60])
    assert out_csv.is_file()
    assert len(res) == 2
    assert seen_train_max[0] + pd.Timedelta(hours=1) < pd.Timestamp(feat_df["timestamp"].iloc[int(len(feat_df) * 0.8) + 1])


def test_canonical_featured_dataset_partition_ratio_and_timestamp():
    feat_path = Path(config.FEATURED_BTC_DATA_PATH)
    assert feat_path.is_file()
    df = pd.read_csv(feat_path, parse_dates=["timestamp"])
    assert len(df) == 34991

    # Raw canonical slice before in-memory target filtering keeps 27,992 / 1 / 6,998
    tr_r, pg_r, te_r, _ = chronological_split_with_purge(df, split_ratio=0.8, purge_hours=1)
    tr_t, pg_t, te_t, _ = chronological_split_with_purge(df, eval_start_ts=CANONICAL_EVAL_START_TS, purge_hours=1)
    for tr, pg, te in ((tr_r, pg_r, te_r), (tr_t, pg_t, te_t)):
        assert len(tr) == 27992
        assert len(pg) == 1
        assert len(te) == 6998
        assert str(tr["timestamp"].iloc[-1]) == "2025-09-17 17:00:00"
        assert str(pg["timestamp"].iloc[0]) == "2025-09-17 18:00:00"
        assert str(te["timestamp"].iloc[0]) == "2025-09-17 19:00:00"
        assert str(te["timestamp"].iloc[-1]) == "2026-07-06 08:00:00"

    # After in-memory validation against raw BTCUSDT-1H.csv, 2023-03-24 12:00 (2h jump) is excluded
    # while canonical evaluation boundary stays anchored at 2025-09-17 19:00:00 (6,998 rows)
    elig_df, val_summary = filter_valid_precomputed_targets(df, raw_data_path=config.BTCUSDT_1H_CSV, horizon_hours=1)
    assert val_summary["excluded_rows"] == 1
    assert val_summary["excluded_timestamps"] == ["2023-03-24 12:00:00"]
    assert val_summary["reasons"] == {"missing_next_candle": 1}
    tr_e, pg_e, te_e, _ = chronological_split_with_purge(elig_df, eval_start_ts=CANONICAL_EVAL_START_TS, purge_hours=1)
    assert len(tr_e) == 27991
    assert len(pg_e) == 1
    assert len(te_e) == 6998
    assert str(tr_e["timestamp"].iloc[-1]) == "2025-09-17 17:00:00"
    assert str(te_e["timestamp"].iloc[0]) == "2025-09-17 19:00:00"

    bt_test = load_backtest_data(data_path=feat_path, split_ratio=0.8, purge_hours=1)
    assert len(bt_test) == 6998
    assert str(bt_test["timestamp"].iloc[0]) == "2025-09-17 19:00:00"
    assert str(bt_test["timestamp"].iloc[-1]) == "2026-07-06 08:00:00"


def test_precomputed_target_validation_rejects_malformed_and_keeps_valid_after_filtered_row():
    raw_df = _make_synthetic_ohlcv(50)
    feat_df = create_features(raw_df, drop_na=True, is_training=True)

    # Drop feature row idx 10 (its predecessor idx 9 still has its real +1h candle in raw_df!)
    filtered_ts = feat_df["timestamp"].iloc[10]
    prev_ts = feat_df["timestamp"].iloc[9]
    feat_subset = feat_df.drop(index=10).reset_index(drop=True)
    clean_df, summary = filter_valid_precomputed_targets(feat_subset, raw_candles_df=raw_df, horizon_hours=1)
    assert filtered_ts not in set(clean_df["timestamp"])
    assert prev_ts in set(clean_df["timestamp"])
    assert summary["excluded_rows"] == 0

    # Corrupt Target_Return and Target_Close on two rows; validator excludes them in memory
    corrupted = feat_subset.copy()
    corrupted.loc[5, "Target_Close"] = float(corrupted.loc[5, "Target_Close"]) + 500.0
    corrupted.loc[6, "Target_Movement"] = 1 - int(corrupted.loc[6, "Target_Movement"])
    bad_ts_5, bad_ts_6 = corrupted.loc[5, "timestamp"], corrupted.loc[6, "timestamp"]
    cleaned, bad_summary = filter_valid_precomputed_targets(corrupted, raw_candles_df=raw_df, horizon_hours=1)
    assert bad_ts_5 not in set(cleaned["timestamp"])
    assert bad_ts_6 not in set(cleaned["timestamp"])
    assert bad_summary["excluded_rows"] == 2
    assert bad_summary["reasons"]["target_close_mismatch"] == 1
    assert bad_summary["reasons"]["target_movement_mismatch"] == 1

    # Fail closed if no original candle evidence is supplied
    with pytest.raises(ValueError, match="Original candle evidence"):
        filter_valid_precomputed_targets(feat_subset)


def test_training_requires_timestamp_column_and_fixed_boundary_ignores_dropped_rows():
    df_no_ts = _make_synthetic_ohlcv(50).drop(columns=["timestamp"])
    with pytest.raises(ValueError, match="Timestamp column 'timestamp' is required"):
        create_features(df_no_ts, drop_na=True, is_training=True)

    # Objectives reject missing timestamps so CV gap validation cannot be bypassed
    class DummyTrial:
        def suggest_int(self, name, low, high, step=1):
            return low

        def suggest_float(self, name, low, high, log=False):
            return low

    X = df_no_ts[["open", "high", "low", "close"]]
    with pytest.raises(ValueError, match="timestamps are required"):
        objective_regressor(DummyTrial(), X, pd.Series(np.zeros(50)), df_no_ts["close"], df_no_ts["close"])
    with pytest.raises(ValueError, match="timestamps are required"):
        objective_classifier(DummyTrial(), X, pd.Series([0, 1] * 25))

    # Removing an invalid training observation must NOT shift canonical eval_start_ts
    df = _make_synthetic_ohlcv(100, start="2025-09-16 00:00:00")
    fixed_eval = "2025-09-17T19:00:00Z"
    df_missing_train = df.drop(index=5).reset_index(drop=True)
    tr1, pg1, te1, _ = chronological_split_with_purge(df, eval_start_ts=fixed_eval, purge_hours=1)
    tr2, pg2, te2, _ = chronological_split_with_purge(df_missing_train, eval_start_ts=fixed_eval, purge_hours=1)
    assert len(tr2) == len(tr1) - 1
    assert pg1["timestamp"].iloc[0] == pg2["timestamp"].iloc[0]
    assert te1["timestamp"].iloc[0] == te2["timestamp"].iloc[0] == pd.Timestamp("2025-09-17 19:00:00")
    assert len(te1) == len(te2)


def test_canonical_boundary_resolver_and_run_tuning_cv_timestamp_propagation(tmp_path, monkeypatch):
    import src.model_training as mt

    assert resolve_eval_start_ts(config.BTCUSDT_1H_CSV) == CANONICAL_EVAL_START_TS
    assert resolve_eval_start_ts(config.FEATURED_BTC_DATA_PATH) == CANONICAL_EVAL_START_TS
    assert resolve_eval_start_ts(tmp_path / "generic.csv") is None

    # Exercise real run_tuning() call path with mocked estimators/save to confirm timestamp propagation
    raw_df = _make_synthetic_ohlcv(100)
    feat_df = create_features(raw_df, drop_na=True, is_training=True)
    feat_csv = tmp_path / "feat.csv"
    raw_csv = tmp_path / "raw.csv"
    feat_df.to_csv(feat_csv, index=False)
    raw_df.to_csv(raw_csv, index=False)

    cv_calls = []
    saved_calls = []

    class DummyModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    orig_validate = mt.validate_cv_splits

    def spy_validate(timestamps, splits, horizon_hours=1):
        out = orig_validate(timestamps, splits, horizon_hours=horizon_hours)
        cv_calls.append((len(timestamps), len(out)))
        return out

    monkeypatch.setattr(mt, "XGBRegressor", DummyModel)
    monkeypatch.setattr(mt, "XGBClassifier", DummyModel)
    monkeypatch.setattr(mt, "validate_cv_splits", spy_validate)
    monkeypatch.setattr(mt, "save_production_models", lambda *a, **k: saved_calls.append(k))

    mt.run_tuning(data_path=feat_csv, n_trials=1, raw_data_path=raw_csv)
    # Both regressor and classifier objectives executed validated 5-fold gap=1 CV
    assert len(cv_calls) == 2
    assert all(n_folds == 5 for _, n_folds in cv_calls)
    assert len(saved_calls) == 1
