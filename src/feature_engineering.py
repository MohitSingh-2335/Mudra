from pathlib import Path
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import src  # noqa: F401 - preload onnxruntime before numpy/pandas on Windows
import numpy as np
import pandas as pd
import ta

from config import BTCUSDT_1H_CSV, CLASSIFIER_FEATURES, FEATURED_BTC_DATA_PATH, REGRESSOR_FEATURES

CANONICAL_EVAL_START_TS = "2025-09-17T19:00:00Z"
TARGET_COLUMNS = ("Target_Close", "Target_Return", "Target_Movement")
ORDER_FLOW_RAW_COLUMNS = ("taker_buy_ratio", "taker_buy_base_volume", "number_of_trades")
ORDER_FLOW_DERIVED_FEATURES = (
    "taker_buy_ratio",
    "taker_buy_ratio_mean_6h",
    "taker_buy_base_volume",
    "number_of_trades",
    "trades_mean_6h",
    "taker_log_z24",
    "trades_log_z24",
)


class OrderFlowDataUnavailableError(ValueError):
    """Raised when required order-flow features cannot be computed from genuine observations."""

    def __init__(self, missing_features: List[str], message: Optional[str] = None):
        self.missing_features = list(missing_features)
        super().__init__(
            message or f"Required order-flow features unavailable: {self.missing_features}"
        )


def is_valid_order_flow_ratio(val: Any) -> bool:
    """Returns True only for finite numeric ratios in [0.0, 1.0], excluding booleans and missing values."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return False
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(fval) and 0.0 <= fval <= 1.0


def missing_required_features(features: Dict[str, Any], required_features: Iterable[str]) -> List[str]:
    """Lists required features that are absent, boolean, non-numeric, or non-finite."""
    missing: List[str] = []
    for col in required_features:
        val = features.get(col)
        if val is None or isinstance(val, (bool, np.bool_)):
            missing.append(col)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError, OverflowError):
            missing.append(col)
            continue
        if not math.isfinite(fval):
            missing.append(col)
    return missing


def _clean_order_flow_series(
    df: pd.DataFrame,
    col: str,
    min_val: float = 0.0,
    max_val: Optional[float] = None,
    require_integer: bool = False,
) -> pd.Series:
    """Coerces order-flow observations to floats, turning missing/invalid entries into NaN while keeping valid zeros."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    raw = df[col]
    bool_mask = raw.map(lambda v: isinstance(v, (bool, np.bool_)))
    vals = pd.to_numeric(raw, errors="coerce").astype(float)
    vals = vals.where(~bool_mask, np.nan)
    vals = vals.replace([np.inf, -np.inf], np.nan)
    invalid = vals < min_val
    if max_val is not None:
        invalid = invalid | (vals > max_val)
    if require_integer:
        invalid = invalid | (vals.notna() & (np.floor(vals) != vals))
    return vals.where(~invalid, np.nan)


def resolve_eval_start_ts(
    data_path: Union[str, Path],
    eval_start_ts: Optional[Union[str, pd.Timestamp]] = None,
) -> Optional[Union[str, pd.Timestamp]]:
    """Returns explicit benchmark boundary for canonical datasets, keeping ratio splits for generic data."""
    if eval_start_ts is not None:
        return eval_start_ts
    resolved = Path(data_path).resolve()
    canonical_paths = {Path(BTCUSDT_1H_CSV).resolve(), Path(FEATURED_BTC_DATA_PATH).resolve()}
    return CANONICAL_EVAL_START_TS if resolved in canonical_paths else None


def filter_valid_precomputed_targets(
    df: pd.DataFrame,
    raw_candles_df: Optional[pd.DataFrame] = None,
    raw_data_path: Optional[Union[str, Path]] = None,
    timestamp_col: str = "timestamp",
    horizon_hours: int = 1,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validates precomputed training targets in memory against original candle timestamps."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input dataset for target validation cannot be empty.")
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' is required to verify precomputed targets.")
    missing_targets = [c for c in TARGET_COLUMNS if c not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing required precomputed target columns: {missing_targets}.")
    if "close" not in df.columns:
        raise ValueError("Column 'close' is required to verify precomputed targets.")
    if horizon_hours < 1:
        raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours}.")

    # Require original candle evidence; never infer target validity from filtered feature gaps
    if raw_candles_df is None:
        if raw_data_path is None:
            raise ValueError(
                "Original candle evidence (raw_candles_df or raw_data_path) is required "
                "to verify precomputed targets."
            )
        raw_path_obj = Path(raw_data_path)
        if not raw_path_obj.is_file():
            raise FileNotFoundError(f"Original candle file not found for target validation: {raw_path_obj}")
        raw_candles_df = pd.read_csv(raw_path_obj)

    if timestamp_col not in raw_candles_df.columns or "close" not in raw_candles_df.columns:
        raise ValueError(f"Original candles must include '{timestamp_col}' and 'close' columns.")

    raw_ts_raw = raw_candles_df[timestamp_col]
    try:
        raw_ts = pd.to_datetime(raw_ts_raw, format="%Y:%m:%d %H:%M:%S", utc=True)
    except (ValueError, TypeError):
        raw_ts = pd.to_datetime(raw_ts_raw, utc=True, errors="coerce")
    if raw_ts.isna().any():
        raise ValueError("Invalid or missing timestamps found in original candle source.")
    if raw_ts.duplicated().any():
        raise ValueError("Duplicate timestamps found in original candle source.")
    raw_closes = pd.to_numeric(raw_candles_df["close"], errors="coerce")
    raw_close_map = {t: float(c) for t, c in zip(raw_ts, raw_closes) if pd.notna(c) and float(c) > 0.0}

    ts_utc = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    if ts_utc.isna().any():
        raise ValueError(f"Invalid or missing timestamps found in column '{timestamp_col}'.")
    if ts_utc.duplicated().any():
        raise ValueError(f"Duplicate timestamps found in column '{timestamp_col}'.")

    order = np.argsort(ts_utc.to_numpy(), kind="mergesort") if not ts_utc.is_monotonic_increasing else np.arange(len(df))
    sorted_df = df.iloc[order].copy().reset_index(drop=True)
    ts_utc = ts_utc.iloc[order].reset_index(drop=True)

    curr_close = pd.to_numeric(sorted_df["close"], errors="coerce")
    tgt_close = pd.to_numeric(sorted_df["Target_Close"], errors="coerce")
    tgt_ret = pd.to_numeric(sorted_df["Target_Return"], errors="coerce")
    tgt_mov = pd.to_numeric(sorted_df["Target_Movement"], errors="coerce")
    expected_close = (ts_utc + pd.Timedelta(hours=horizon_hours)).map(raw_close_map)

    valid_mask = pd.Series(True, index=sorted_df.index)
    excluded_ts: List[str] = []
    reasons: Dict[str, int] = {}

    for idx in sorted_df.index:
        reason = None
        cc = curr_close.iloc[idx]
        tc = tgt_close.iloc[idx]
        tr = tgt_ret.iloc[idx]
        tm = tgt_mov.iloc[idx]
        ec = expected_close.iloc[idx]
        if pd.isna(cc) or not np.isfinite(cc) or float(cc) <= 0.0:
            reason = "invalid_close"
        elif pd.isna(tc) or pd.isna(tr) or pd.isna(tm) or not (np.isfinite(tc) and np.isfinite(tr) and np.isfinite(tm)):
            reason = "non_finite_target"
        elif pd.isna(ec):
            reason = "missing_next_candle"
        elif not np.isclose(float(tc), float(ec), rtol=1e-5, atol=1e-4):
            reason = "target_close_mismatch"
        elif not np.isclose(float(tr), (float(ec) / float(cc)) - 1.0, rtol=1e-5, atol=1e-6):
            reason = "target_return_mismatch"
        elif float(tm) not in (0.0, 1.0) or int(float(tm)) != (1 if float(ec) > float(cc) else 0):
            reason = "target_movement_mismatch"
        if reason is not None:
            valid_mask.iloc[idx] = False
            excluded_ts.append(str(sorted_df[timestamp_col].iloc[idx]))
            reasons[reason] = reasons.get(reason, 0) + 1

    eligible_df = sorted_df.loc[valid_mask].copy().reset_index(drop=True)
    if eligible_df.empty:
        raise ValueError("No eligible rows remained after precomputed target validation.")
    eligible_df["Target_Movement"] = eligible_df["Target_Movement"].astype(int)
    summary: Dict[str, Any] = {
        "input_rows": int(len(sorted_df)),
        "eligible_rows": int(len(eligible_df)),
        "excluded_rows": int(len(excluded_ts)),
        "excluded_timestamps": excluded_ts,
        "reasons": reasons,
        "horizon_hours": horizon_hours,
    }
    return eligible_df, summary


def chronological_split_with_purge(
    df: pd.DataFrame,
    split_ratio: float = 0.8,
    purge_hours: int = 1,
    horizon_hours: int = 1,
    eval_start_ts: Optional[Union[str, pd.Timestamp]] = None,
    min_samples_per_split: int = 1,
    timestamp_col: str = "timestamp",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Splits a time-series DataFrame chronologically with a conservative boundary purge."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input dataset for chronological split cannot be empty.")
    if timestamp_col not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_col}' missing from dataset.")
    if not (0.0 < split_ratio < 1.0):
        raise ValueError(f"split_ratio must be strictly between 0.0 and 1.0, got {split_ratio}.")
    if horizon_hours < 1 or purge_hours < horizon_hours:
        raise ValueError(
            f"purge_hours ({purge_hours}) must be >= horizon_hours ({horizon_hours}) >= 1 "
            "to keep training label endpoints strictly before evaluation."
        )
    if min_samples_per_split < 1:
        raise ValueError(f"min_samples_per_split must be >= 1, got {min_samples_per_split}.")

    # Parse timestamps in UTC for deterministic sorting and leakage checks
    try:
        ts_utc = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid timestamp values in column '{timestamp_col}': {exc}") from exc
    if ts_utc.isna().any():
        raise ValueError(f"Invalid or missing timestamps found in column '{timestamp_col}'.")
    if ts_utc.duplicated().any():
        raise ValueError(f"Duplicate timestamps found in column '{timestamp_col}'.")

    # Sort unsorted inputs chronologically without random shuffling
    if not ts_utc.is_monotonic_increasing:
        order = np.argsort(ts_utc.to_numpy(), kind="mergesort")
        sorted_df = df.iloc[order].reset_index(drop=True)
        ts_utc = ts_utc.iloc[order].reset_index(drop=True)
    else:
        sorted_df = df.reset_index(drop=True)
        ts_utc = ts_utc.reset_index(drop=True)

    n_total = len(sorted_df)
    if eval_start_ts is not None:
        # Timestamp mode preserves one canonical benchmark boundary across feature schemas
        boundary_utc = pd.to_datetime(eval_start_ts, utc=True, errors="coerce")
        if pd.isna(boundary_utc):
            raise ValueError(f"Invalid eval_start_ts value: {eval_start_ts!r}.")
        label_end_limit = boundary_utc - pd.Timedelta(hours=max(purge_hours, horizon_hours))
        train_mask = ts_utc < label_end_limit
        purge_mask = (ts_utc >= label_end_limit) & (ts_utc < boundary_utc)
        test_mask = ts_utc >= boundary_utc
        train_df = sorted_df.loc[train_mask].copy().reset_index(drop=True)
        purge_df = sorted_df.loc[purge_mask].copy().reset_index(drop=True)
        test_df = sorted_df.loc[test_mask].copy().reset_index(drop=True)
        train_ts_utc = ts_utc.loc[train_mask].reset_index(drop=True)
        test_ts_utc = ts_utc.loc[test_mask].reset_index(drop=True)
        split_mode = "timestamp"
        split_idx = int(len(train_df))
    else:
        # Ratio mode treats split_idx as the first excluded purge row (e.g. 27,992 on 34,991 rows)
        if n_total < (2 * min_samples_per_split + purge_hours):
            raise ValueError(
                f"Insufficient rows ({n_total}) for min_samples_per_split={min_samples_per_split} "
                f"and purge_hours={purge_hours}."
            )
        split_idx = int(n_total * split_ratio)
        if split_idx < min_samples_per_split or (n_total - split_idx - purge_hours) < min_samples_per_split:
            raise ValueError(
                f"Split index {split_idx} leaves fewer than {min_samples_per_split} rows in train or evaluation."
            )
        train_df = sorted_df.iloc[:split_idx].copy().reset_index(drop=True)
        purge_df = sorted_df.iloc[split_idx : split_idx + purge_hours].copy().reset_index(drop=True)
        test_df = sorted_df.iloc[split_idx + purge_hours :].copy().reset_index(drop=True)
        train_ts_utc = ts_utc.iloc[:split_idx].reset_index(drop=True)
        test_ts_utc = ts_utc.iloc[split_idx + purge_hours :].reset_index(drop=True)
        split_mode = "ratio"

    if len(train_df) < min_samples_per_split or len(test_df) < min_samples_per_split:
        raise ValueError(
            f"Partition below min_samples_per_split={min_samples_per_split}: "
            f"train={len(train_df)}, test={len(test_df)}."
        )

    # Confirm every training T+horizon label endpoint strictly precedes the first evaluation candle
    train_max_label_end_utc = train_ts_utc.iloc[-1] + pd.Timedelta(hours=horizon_hours)
    test_min_ts_utc = test_ts_utc.iloc[0]
    if train_max_label_end_utc >= test_min_ts_utc:
        raise ValueError(
            f"Temporal purge violation: train max label endpoint ({train_max_label_end_utc}) "
            f">= evaluation start ({test_min_ts_utc})."
        )

    summary: Dict[str, Any] = {
        "split_mode": split_mode,
        "split_ratio": split_ratio if split_mode == "ratio" else None,
        "split_idx": split_idx,
        "purge_hours": purge_hours,
        "horizon_hours": horizon_hours,
        "train_count": int(len(train_df)),
        "train_start_ts": str(train_df[timestamp_col].iloc[0]),
        "train_end_ts": str(train_df[timestamp_col].iloc[-1]),
        "train_max_label_end_ts": train_max_label_end_utc.isoformat(),
        "purge_count": int(len(purge_df)),
        "purge_timestamps": [str(x) for x in purge_df[timestamp_col].tolist()],
        "test_count": int(len(test_df)),
        "test_start_ts": str(test_df[timestamp_col].iloc[0]),
        "test_end_ts": str(test_df[timestamp_col].iloc[-1]),
    }
    return train_df, purge_df, test_df, summary


def validate_cv_splits(
    timestamps: pd.Series,
    splits: Iterable[Tuple[np.ndarray, np.ndarray]],
    horizon_hours: int = 1,
) -> List[Dict[str, Any]]:
    """Checks that each CV fold's training label endpoints strictly precede validation features."""
    if horizon_hours < 1:
        raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours}.")
    ts_utc = pd.to_datetime(timestamps, utc=True, errors="coerce")
    if ts_utc.isna().any():
        raise ValueError("Invalid or missing timestamps supplied for CV validation.")
    if ts_utc.duplicated().any():
        raise ValueError("Duplicate timestamps supplied for CV validation.")
    if not ts_utc.is_monotonic_increasing:
        raise ValueError("CV timestamps must be sorted chronologically before splitting.")

    ts_reset = ts_utc.reset_index(drop=True)
    fold_summaries: List[Dict[str, Any]] = []
    for fold_num, (tr_idx, val_idx) in enumerate(splits):
        if len(tr_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"CV fold {fold_num} contains an empty train or validation split.")
        if int(np.max(tr_idx)) >= int(np.min(val_idx)):
            raise ValueError(f"CV fold {fold_num} violates chronological index ordering.")
        train_end_ts = ts_reset.iloc[int(np.max(tr_idx))]
        val_start_ts = ts_reset.iloc[int(np.min(val_idx))]
        label_end_ts = train_end_ts + pd.Timedelta(hours=horizon_hours)
        if label_end_ts >= val_start_ts:
            raise ValueError(
                f"CV fold {fold_num} violates temporal purge: train label endpoint "
                f"({label_end_ts}) >= validation start ({val_start_ts})."
            )
        fold_summaries.append({
            "fold": fold_num,
            "train_count": int(len(tr_idx)),
            "val_count": int(len(val_idx)),
            "gap_rows": int(np.min(val_idx)) - int(np.max(tr_idx)) - 1,
            "train_end_ts": train_end_ts.isoformat(),
            "train_max_label_end_ts": label_end_ts.isoformat(),
            "val_start_ts": val_start_ts.isoformat(),
        })
    return fold_summaries


def create_features(df: pd.DataFrame, drop_na: bool = True, is_training: bool = True) -> pd.DataFrame:
    """Computes technical indicators, rolling statistics, cyclical encodings, and microstructure features."""
    df = df.copy()

    if "timestamp" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y:%m:%d %H:%M:%S")
        except (ValueError, TypeError):
            df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Require timestamp evidence during training so 1-hour target consecutiveness cannot be bypassed
    if is_training:
        if "timestamp" not in df.columns:
            raise ValueError("Timestamp column 'timestamp' is required when is_training=True to validate 1-hour targets.")
        ts_check = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if ts_check.isna().any():
            raise ValueError("Invalid or missing timestamps encountered during training feature generation.")
        if ts_check.duplicated().any():
            raise ValueError("Duplicate timestamps encountered during training feature generation.")
        if not ts_check.is_monotonic_increasing:
            order = np.argsort(ts_check.to_numpy(), kind="mergesort")
            df = df.iloc[order].reset_index(drop=True)

    df["Price Change"] = df["close"] - df["open"]
    df["Volatility"] = (df["high"] - df["low"]) / df["open"]
    df["high_low_ratio"] = df["high"] / df["low"]
    df["close_open_diff"] = df["close"] - df["open"]

    df["Rolling_Mean_Close"] = df["close"].rolling(5).mean()
    df["Rolling_Std_Close"] = df["close"].rolling(5).std()
    df["rolling_max_6h"] = df["close"].rolling(6).max()
    df["rolling_min_6h"] = df["close"].rolling(6).min()

    # Forward 1-hour targets disabled during live inference to enforce zero leakage
    if is_training:
        next_close = df["close"].shift(-1)
        valid_next = next_close.notna() & df["close"].notna() & (df["close"] > 0)
        if "timestamp" in df.columns:
            # Build 1-hour labels only when the next candle is exactly 1 hour later
            ts_utc = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            is_next_1h = (ts_utc.shift(-1) - ts_utc) == pd.Timedelta(hours=1)
            valid_next = valid_next & is_next_1h
        df["Target_Close"] = next_close.where(valid_next, np.nan)
        df["Target_Return"] = (next_close / df["close"] - 1.0).where(valid_next, np.nan)
        # Keep missing/invalid movement targets as NaN rather than silently labeling class 0
        df["Target_Movement"] = np.where(valid_next, (next_close > df["close"]).astype(float), np.nan)

    df["vol_1h"] = df["high"] - df["low"]
    df["vol_mean_6h"] = df["vol_1h"].rolling(6).mean()
    df["vol_std_6h"] = df["vol_1h"].rolling(6).std()
    df["vol_max_6h"] = df["vol_1h"].rolling(6).max()
    df["vol_min_6h"] = df["vol_1h"].rolling(6).min()
    df["return_1h_lag"] = df["close"].pct_change(fill_method=None)
    df["return_mean_6h"] = df["return_1h_lag"].rolling(6).mean()
    df["return_std_6h"] = df["return_1h_lag"].rolling(6).std()

    if "timestamp" in df.columns:
        df["hour"] = df["timestamp"].dt.hour
        df["dayofweek"] = df["timestamp"].dt.dayofweek
        df["day"] = df["timestamp"].dt.day
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["day_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
        df["day_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)
    else:
        for c in ("hour", "dayofweek", "day", "hour_sin", "hour_cos", "day_sin", "day_cos"):
            df[c] = 0.0

    df["rsi"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()
    df["macd"] = ta.trend.MACD(close=df["close"]).macd()
    bb = ta.volatility.BollingerBands(close=df["close"])
    df["bb_high"], df["bb_low"] = bb.bollinger_hband(), bb.bollinger_lband()
    df["ema_10"] = df["close"].ewm(span=10).mean()
    df["ema_30"] = df["close"].ewm(span=30).mean()

    df["candle_body_pct"] = (df["close"] - df["open"]) / df["open"]
    df["hl_range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["sma_10_dist_pct"] = (df["close"] - df["Rolling_Mean_Close"]) / df["Rolling_Mean_Close"]
    # True 10-hour SMA distance for Model 3 parity without altering Model 2's 5-hour feature
    sma_10_true = df["close"].rolling(10, min_periods=1).mean()
    df["sma_10_true_dist_pct"] = (df["close"] - sma_10_true) / (sma_10_true + 1e-8)
    df["ema_10_dist_pct"] = (df["close"] - df["ema_10"]) / df["ema_10"]
    df["ema_30_dist_pct"] = (df["close"] - df["ema_30"]) / df["ema_30"]
    df["bb_width_pct"] = (df["bb_high"] - df["bb_low"]) / df["close"]
    bb_diff = (df["bb_high"] - df["bb_low"]).replace(0, np.nan)
    df["bb_pct_b"] = ((df["close"] - df["bb_low"]) / bb_diff).fillna(0.5)

    df["close_lag_1"] = df["close"].shift(1)
    df["volume_lag_1"] = df["volume"].shift(1)
    df["price_volatility_interaction"] = df["close"] * df["Volatility"]

    # Clean order-flow inputs without fabricating neutral ratios, zero volumes, or zero trade counts
    df["taker_buy_ratio"] = _clean_order_flow_series(df, "taker_buy_ratio", min_val=0.0, max_val=1.0)
    df["taker_buy_ratio_mean_6h"] = df["taker_buy_ratio"].rolling(6).mean()

    df["taker_buy_base_volume"] = _clean_order_flow_series(df, "taker_buy_base_volume", min_val=0.0)
    if "volume" in df.columns:
        vol_num = pd.to_numeric(df["volume"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        impossible_tbv = vol_num.notna() & (vol_num >= 0.0) & df["taker_buy_base_volume"].notna() & (df["taker_buy_base_volume"] > vol_num + 1e-6)
        df["taker_buy_base_volume"] = df["taker_buy_base_volume"].where(~impossible_tbv, np.nan)

    df["number_of_trades"] = _clean_order_flow_series(df, "number_of_trades", min_val=0.0, require_integer=True)
    df["trades_mean_6h"] = df["number_of_trades"].rolling(6).mean()

    if "fng_value" not in df.columns:
        df["fng_value"] = 50.0
    df["fng_mean_3d"] = df["fng_value"].rolling(72, min_periods=1).mean()

    for col, src in (
        ("onchain_num_tx_change", "onchain_num_tx"),
        ("onchain_hash_rate_change", "onchain_hash_rate"),
        ("onchain_miners_revenue_change", "onchain_miners_revenue_usd"),
    ):
        df[col] = df[src].pct_change(fill_method=None).fillna(0.0) if (col not in df.columns and src in df.columns) else df.get(col, pd.Series(0.0, index=df.index)).fillna(0.0)
    for c in ("onchain_num_tx", "onchain_hash_rate"):
        if c not in df.columns:
            df[c] = 0.0

    # Model 3 (v3_29stationary) scale-invariant features
    df["return_1h"] = df["close"].pct_change(1, fill_method=None).fillna(0.0)
    df["return_4h"] = df["close"].pct_change(4, fill_method=None).fillna(0.0)
    df["return_24h"] = df["close"].pct_change(24, fill_method=None).fillna(0.0)
    df["hl_range_mean_6h"] = df["hl_range_pct"].rolling(6).mean().fillna(0.0)
    df["hl_range_std_6h"] = df["hl_range_pct"].rolling(6).std().fillna(0.0)
    df["hl_range_max_6h"] = df["hl_range_pct"].rolling(6).max().fillna(0.0)
    df["hl_range_min_6h"] = df["hl_range_pct"].rolling(6).min().fillna(0.0)
    ret_std_6 = df["return_1h"].rolling(6).std()
    ret_std_24 = df["return_1h"].rolling(24).std()
    df["vol_regime_ratio_6h_24h"] = (ret_std_6 / (ret_std_24 + 1e-8)).fillna(1.0)
    df["macd_pct"] = (df["macd"] / (df["close"] + 1e-8)).fillna(0.0)
    macd_sig = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_signal_diff_pct"] = ((df["macd"] - macd_sig) / (df["close"] + 1e-8)).fillna(0.0)

    for raw_c, new_pref in (("volume", "vol"), ("taker_buy_base_volume", "taker"), ("number_of_trades", "trades")):
        log_v = np.log1p(df[raw_c])
        zscore = (log_v - log_v.rolling(24).mean()) / (log_v.rolling(24).std() + 1e-8)
        # Preserve NaN when any candle in the 24h order-flow window is missing or invalid
        df[f"{new_pref}_log_z24"] = zscore.fillna(0.0) if raw_c == "volume" else zscore
    df["volume_ratio_6h_24h"] = (df["volume"].rolling(6).mean() / (df["volume"].rolling(24).mean() + 1e-8)).fillna(1.0)

    df = df.replace([np.inf, -np.inf], np.nan)
    if drop_na:
        out = df.dropna().reset_index(drop=True)
        if is_training and "Target_Movement" in out.columns and not out.empty:
            out["Target_Movement"] = out["Target_Movement"].astype(int)
        return out
    return df


def extract_features_for_inference(df: pd.DataFrame, allow_missing_order_flow: bool = False) -> dict:
    """Extracts features from latest closed candle for live inference."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Market candle sequence cannot be empty.")
    missing = {"open", "high", "low", "close", "volume"} - set(df.columns)
    if missing:
        raise KeyError(f"Candle sequence missing required OHLCV columns: {missing}")
    if len(df) < 35:
        raise ValueError(f"Insufficient historical candles for feature extraction: received {len(df)}, minimum required is 35.")

    featured_df = create_features(df, drop_na=False, is_training=False)
    latest = featured_df.iloc[-1]

    missing_order_flow = [col for col in ORDER_FLOW_DERIVED_FEATURES if pd.isna(latest.get(col))]
    all_required = sorted(set(REGRESSOR_FEATURES + CLASSIFIER_FEATURES))
    nan_features = [col for col in all_required if pd.isna(latest.get(col))]
    nan_core = [col for col in nan_features if col not in ORDER_FLOW_DERIVED_FEATURES]
    nan_of_required = [col for col in nan_features if col in ORDER_FLOW_DERIVED_FEATURES]
    if nan_core:
        raise ValueError(f"Feature parity violation: NaNs encountered in computed features: {nan_core}")
    if nan_of_required and not allow_missing_order_flow:
        raise OrderFlowDataUnavailableError(
            nan_of_required,
            f"Order-flow features unavailable for inference: {nan_of_required}",
        )

    out: dict = {
        col: (int(latest[col]) if col in {"hour", "dayofweek", "day"} else float(latest[col]))
        for col in all_required
        if pd.notna(latest.get(col))
    }
    for col in featured_df.columns:
        if col not in out and pd.notna(latest[col]):
            val = latest[col]
            if isinstance(val, (int, np.integer)):
                out[col] = int(val)
            elif isinstance(val, (float, np.floating)):
                out[col] = float(val)

    for k in ("close", "open", "high", "low", "volume"):
        out[k] = float(latest[k])

    if "timestamp" in latest and pd.notna(latest["timestamp"]):
        out["timestamp"] = pd.to_datetime(latest["timestamp"]).isoformat()

    # Keep genuine observed zero distinct from missing None across raw order-flow fields
    raw_nt = latest.get("number_of_trades")
    out["number_of_trades"] = int(raw_nt) if pd.notna(raw_nt) and float(raw_nt) >= 0.0 else None
    raw_tbr = latest.get("taker_buy_ratio")
    out["taker_buy_ratio"] = float(raw_tbr) if is_valid_order_flow_ratio(raw_tbr) else None
    raw_tbv = latest.get("taker_buy_base_volume")
    out["taker_buy_base_volume"] = float(raw_tbv) if pd.notna(raw_tbv) and float(raw_tbv) >= 0.0 else None

    if len(missing_order_flow) == 0:
        of_status = "AVAILABLE"
    elif len(missing_order_flow) == len(ORDER_FLOW_DERIVED_FEATURES):
        of_status = "UNAVAILABLE"
    else:
        of_status = "PARTIAL"

    spread = float(latest["high"] - latest["low"])
    close_price = float(latest["close"])
    taker_ratio = out["taker_buy_ratio"]
    if taker_ratio is None:
        flow_bias = "UNAVAILABLE"
    elif taker_ratio > 0.55:
        flow_bias = "Bullish Aggressive Buying (Takers Sweeping Book)"
    elif taker_ratio < 0.45:
        flow_bias = "Bearish Aggressive Selling (Inventory Dumping)"
    else:
        flow_bias = "Neutral Balanced Liquidity"

    out.update({
        "close_price": close_price,
        "high_low_spread_usd": round(spread, 2),
        "volatility_range_pct": round((spread / close_price) * 100.0 if close_price > 0 else 0.0, 3),
        "order_flow_bias": flow_bias,
        "order_flow_available": len(missing_order_flow) == 0,
        "order_flow_status": of_status,
        "missing_order_flow_features": missing_order_flow,
        "rsi_estimate": round(float(out["rsi"]), 1),
        "volume_usd": round(float(latest["volume"]), 2),
    })
    return out


def validate_inference_features(features: Union[pd.DataFrame, dict], model_type: str = "regressor") -> pd.DataFrame:
    """Enforces column presence, canonical ordering, numeric types, and zero NaN/Inf before inference."""
    mtype = model_type.strip().lower()
    if mtype == "regressor":
        expected = REGRESSOR_FEATURES
    elif mtype == "classifier":
        expected = CLASSIFIER_FEATURES
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'regressor' or 'classifier'.")

    if isinstance(features, dict):
        missing = [col for col in expected if col not in features]
        if missing:
            raise ValueError(f"Feature parity violation: missing required {mtype} features: {missing}")
        df = pd.DataFrame([{col: features[col] for col in expected}], columns=expected)
    elif isinstance(features, pd.DataFrame):
        if features.empty:
            raise ValueError(f"Input DataFrame for {mtype} inference cannot be empty.")
        missing = [col for col in expected if col not in features.columns]
        if missing:
            raise ValueError(f"Feature parity violation: missing required {mtype} features: {missing}")
        if list(features.columns)[:len(expected)] != expected:
            raise ValueError(f"Feature ordering contract violation for {mtype}: Expected canonical order: {expected}, got: {list(features.columns)[:len(expected)]}")
        extra = [c for c in features.columns if c not in expected]
        if extra:
            raise ValueError(f"Feature schema violation for {mtype}: Input DataFrame contains unexpected extra columns: {extra}")
        df = features[expected].copy()
    else:
        raise ValueError(f"Unsupported input type for features: {type(features).__name__}. Expected dict or pd.DataFrame.")

    for col in expected:
        if pd.api.types.is_bool_dtype(df[col]) or (df[col].dtype == object and df[col].map(lambda v: isinstance(v, (bool, np.bool_))).any()):
            raise ValueError(f"Feature integrity violation: Boolean values not permitted in {mtype} input feature '{col}'.")
        if pd.api.types.is_complex_dtype(df[col]) or (df[col].dtype == object and df[col].map(lambda v: isinstance(v, (complex, np.complexfloating))).any()):
            raise ValueError(f"Feature integrity violation: Complex values not permitted in {mtype} input feature '{col}'.")
        if not (pd.api.types.is_float_dtype(df[col]) or pd.api.types.is_integer_dtype(df[col])):
            try:
                df[col] = pd.to_numeric(df[col], errors="raise")
            except (ValueError, TypeError):
                raise ValueError(f"Feature integrity violation: Non-numeric values encountered in {mtype} input feature '{col}'.")

    if df.isna().any().any():
        raise ValueError(f"Feature integrity violation: NaNs encountered in {mtype} input features: {[c for c in expected if df[c].isna().any()]}")
    if np.isinf(df[expected]).any().any():
        raise ValueError(f"Feature integrity violation: Infinite values encountered in {mtype} input features: {[c for c in expected if np.isinf(df[c]).any()]}")
    return df


def predict_with_validation(model: Any, features: Union[pd.DataFrame, dict], model_type: str = "regressor") -> np.ndarray:
    if model is None or not hasattr(model, "predict"):
        raise ValueError("Invalid model provided: must implement .predict().")
    validated_df = validate_inference_features(features, model_type=model_type)
    preds = np.asarray(model.predict(validated_df))
    if preds.size == 0 or np.isnan(preds).any() or np.isinf(preds).any():
        raise ValueError(f"Model inference integrity violation: Invalid predictions returned by {model_type} model.")
    return preds


def predict_proba_with_validation(model: Any, features: Union[pd.DataFrame, dict]) -> np.ndarray:
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError("Invalid classifier provided: must implement .predict_proba().")
    validated_df = validate_inference_features(features, model_type="classifier")
    probs = np.asarray(model.predict_proba(validated_df))
    if probs.size == 0 or np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError("Classifier predict_proba integrity violation: Probabilities contain non-finite values (NaN or Inf).")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Classifier predict_proba integrity violation: Probabilities must fall strictly within [0.0, 1.0].")
    return probs
