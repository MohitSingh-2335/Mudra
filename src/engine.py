# src/engine.py
"""
Mudra Execution & Hourly Sync Engine.
Handles paper portfolio accounting, Binance/Coinbase live ingestion, multi-agent execution, and delayed T+1h reconciliation.
"""
import json
import logging
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src  # noqa: F401 - preload onnxruntime before numpy/pandas on Windows
import numpy as np
import pandas as pd
import requests
from sqlalchemy import and_, desc, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import (
    ACTIVE_MODEL_VERSION,
    EXCHANGE_CONNECT_TIMEOUT,
    EXCHANGE_MAX_RETRY_AFTER_CAP,
    EXCHANGE_READ_TIMEOUT,
    EXCHANGE_RETRY_BACKOFF_FACTOR,
    EXCHANGE_RETRY_BASE_BACKOFF,
    EXCHANGE_RETRY_MAX_ATTEMPTS,
    EXCHANGE_RETRY_MAX_BACKOFF,
    EXCHANGE_RETRY_TOTAL_DEADLINE,
    FEATURE_SCHEMA_VERSION,
    INITIAL_CAPITAL_USD,
    MIN_HURDLE_PCT,
    PORTFOLIO_ADVISORY_LOCK_ID,
    SLIPPAGE_RATE,
    TAKER_FEE_RATE,
)
from src.ai.llm import generate_hourly_postmortem_with_gemini
from src.ai.mcp_client import fetch_mcp_context
from src.ai.workflow import (
    calculate_technical_signals,
    get_model_return_forecast,
    run_trading_graph,
)
from src.feature_engineering import OrderFlowDataUnavailableError, missing_required_features
from src.database import (
    CouncilAudit, HourlyPostmortem, MarketTick, ModelPrediction, ModelRegistry, PaperPortfolio, Reconciliation,
    get_db, log_telemetry, test_connection,
)

logger = logging.getLogger("mudra.engine")
sync_logger = logging.getLogger("mudra.sync")

BINANCE_MIN_ROW_LEN: int = 10
COINBASE_MIN_ROW_LEN: int = 6
BACKFILL_LARGE_GAP_WARNING_HOURS: float = 24.0


# ---------------------------------------------------------------------------
# 1. PAPER PORTFOLIO & SPOT HOLD DISCIPLINE
# ---------------------------------------------------------------------------

def get_average_entry_price(session: Session, target_btc: float, include_fees: bool = True) -> float:
    if target_btc <= 1e-8:
        return 0.0
    last_sell = session.execute(
        select(PaperPortfolio.id).where(PaperPortfolio.action == "SELL").order_by(PaperPortfolio.id.desc()).limit(1)
    ).scalar_one_or_none()

    stmt = select(PaperPortfolio.execution_price, PaperPortfolio.btc_amount, PaperPortfolio.fee_deducted_usd).where(PaperPortfolio.action == "BUY")
    if last_sell is not None:
        stmt = stmt.where(PaperPortfolio.id > last_sell)

    records = session.execute(stmt.order_by(PaperPortfolio.id.desc())).all()
    accum_btc, accum_cost = 0.0, 0.0
    for price, amount, fee in records:
        if amount <= 0:
            continue
        needed = min(amount, target_btc - accum_btc)
        accum_cost += needed * ((price + (fee / amount)) if include_fees else price)
        accum_btc += needed
        if accum_btc >= target_btc - 1e-8:
            break
    return (accum_cost / accum_btc) if accum_btc > 0 else 0.0


def get_latest_portfolio_state(session: Session) -> Optional[PaperPortfolio]:
    return session.execute(select(PaperPortfolio).order_by(desc(PaperPortfolio.id)).limit(1)).scalar_one_or_none()


def get_baseline_btc_price(session: Session) -> Optional[float]:
    rec = session.execute(select(PaperPortfolio).order_by(PaperPortfolio.id.asc()).limit(1)).scalar_one_or_none()
    return float(rec.execution_price) if rec and rec.execution_price > 0 else None


def execute_paper_order(session: Session, action: str, current_price: float, kelly_fraction: float = 0.10, notes: Optional[str] = None, tick_id: Optional[int] = None) -> PaperPortfolio:
    bind = session.get_bind()
    if bind and "postgresql" in bind.dialect.name:
        session.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": PORTFOLIO_ADVISORY_LOCK_ID})

    if tick_id is not None:
        existing = session.execute(select(PaperPortfolio).where(PaperPortfolio.tick_id == tick_id)).scalar_one_or_none()
        if existing is not None:
            return existing

    current_price = max(1.0, float(current_price))
    latest = get_latest_portfolio_state(session)
    baseline_price = get_baseline_btc_price(session) or current_price

    if latest is None:
        init_entry = PaperPortfolio(
            timestamp=datetime.now(timezone.utc), action="INITIAL_DEPOSIT", btc_amount=0.0,
            execution_price=current_price, fee_deducted_usd=0.0, slippage_usd=0.0,
            cash_balance=INITIAL_CAPITAL_USD, btc_balance=0.0, total_equity_usd=INITIAL_CAPITAL_USD,
            realized_pnl_usd=0.0, unrealized_pnl_usd=0.0, drawdown_pct=0.0, cumulative_return_pct=0.0,
            benchmark_btc_equity=INITIAL_CAPITAL_USD, alpha_usd=0.0, alpha_pct=0.0,
            notes="Initialized paper portfolio with $10,000.00 USDT.",
        )
        session.add(init_entry)
        session.flush()
        latest = init_entry

    cash, btc = float(latest.cash_balance), float(latest.btc_balance)
    action = action.upper().strip()
    btc_delta, fee_usd, slippage_usd, realized_pnl = 0.0, 0.0, 0.0, 0.0
    exec_price = current_price

    if action == "BUY" and cash >= 10.0 and kelly_fraction > 0:
        spend = cash * min(max(kelly_fraction, 0.05), 0.20)
        exec_price = current_price * (1.0 + SLIPPAGE_RATE)
        slippage_usd = spend * SLIPPAGE_RATE
        fee_usd = spend * TAKER_FEE_RATE
        btc_bought = (spend - fee_usd) / exec_price
        cash -= spend
        btc += btc_bought
        btc_delta = btc_bought
    elif action == "SELL" and btc > 1e-6:
        exec_price = current_price * (1.0 - SLIPPAGE_RATE)
        gross = btc * exec_price
        slippage_usd = (btc * current_price) * SLIPPAGE_RATE
        fee_usd = gross * TAKER_FEE_RATE
        net_proceeds = gross - fee_usd
        avg_entry = get_average_entry_price(session, btc, include_fees=True)
        realized_pnl = net_proceeds - (btc * avg_entry)
        cash += net_proceeds
        btc_delta = -btc
        btc = 0.0
    else:
        action = "HOLD"

    open_entry = get_average_entry_price(session, btc) if btc > 0 else 0.0
    unrealized_pnl = btc * (current_price - open_entry) if btc > 0 else 0.0
    total_equity = cash + (btc * current_price)
    cum_ret = ((total_equity - INITIAL_CAPITAL_USD) / INITIAL_CAPITAL_USD) * 100.0
    bench_eq = INITIAL_CAPITAL_USD * (current_price / baseline_price) if baseline_price > 0 else INITIAL_CAPITAL_USD
    alpha_usd = total_equity - bench_eq
    alpha_pct = ((total_equity - bench_eq) / bench_eq) * 100.0 if bench_eq > 0 else 0.0

    ath = session.execute(select(PaperPortfolio.total_equity_usd).order_by(desc(PaperPortfolio.total_equity_usd)).limit(1)).scalar() or INITIAL_CAPITAL_USD
    drawdown_pct = ((max(float(ath), total_equity) - total_equity) / max(float(ath), total_equity)) * 100.0

    record = PaperPortfolio(
        tick_id=tick_id, timestamp=datetime.now(timezone.utc), action=action, btc_amount=btc_delta,
        execution_price=exec_price, fee_deducted_usd=fee_usd, slippage_usd=slippage_usd,
        cash_balance=cash, btc_balance=btc, total_equity_usd=total_equity,
        realized_pnl_usd=realized_pnl, unrealized_pnl_usd=unrealized_pnl, drawdown_pct=drawdown_pct,
        cumulative_return_pct=cum_ret, benchmark_btc_equity=bench_eq, alpha_usd=alpha_usd,
        alpha_pct=alpha_pct, notes=notes,
    )
    try:
        with session.begin_nested():
            session.add(record)
            session.flush()
    except IntegrityError:
        if tick_id is not None:
            existing = session.execute(select(PaperPortfolio).where(PaperPortfolio.tick_id == tick_id)).scalar_one_or_none()
            if existing is not None:
                return existing
        raise
    return record


def get_portfolio_summary(session: Session, current_price: float) -> Dict[str, Any]:
    current_price = max(1.0, float(current_price))
    latest = get_latest_portfolio_state(session)
    if latest is None:
        return {
            "cash_balance": INITIAL_CAPITAL_USD, "btc_balance": 0.0, "current_btc_price": round(current_price, 2),
            "btc_position_value_usd": 0.0, "total_equity_usd": INITIAL_CAPITAL_USD, "cumulative_return_pct": 0.0,
            "benchmark_btc_equity": INITIAL_CAPITAL_USD, "alpha_usd": 0.0, "alpha_pct": 0.0,
            "realized_pnl_usd": 0.0, "total_fees_usd": 0.0, "drawdown_pct": 0.0, "total_trades": 0,
        }

    trade_count = int(session.execute(select(func.count(PaperPortfolio.id)).where(PaperPortfolio.action.in_(["BUY", "SELL"]))).scalar() or 0)
    pnl, fees = session.execute(select(func.coalesce(func.sum(PaperPortfolio.realized_pnl_usd), 0.0), func.coalesce(func.sum(PaperPortfolio.fee_deducted_usd), 0.0))).one()

    cash_bal = round(float(latest.cash_balance), 2)
    btc_bal = round(float(latest.btc_balance), 6)
    btc_pos_val = round(float(latest.btc_balance) * current_price, 2)
    live_equity = round(cash_bal + btc_pos_val, 2)
    cum_ret = ((live_equity - INITIAL_CAPITAL_USD) / INITIAL_CAPITAL_USD) * 100.0

    baseline_price = get_baseline_btc_price(session) or current_price
    bench_eq = INITIAL_CAPITAL_USD * (current_price / baseline_price) if baseline_price > 0 else INITIAL_CAPITAL_USD

    return {
        "cash_balance": cash_bal, "btc_balance": btc_bal, "current_btc_price": round(current_price, 2),
        "btc_position_value_usd": btc_pos_val, "total_equity_usd": live_equity,
        "cumulative_return_pct": round(cum_ret, 2), "benchmark_btc_equity": round(bench_eq, 2),
        "alpha_usd": round(live_equity - bench_eq, 2),
        "alpha_pct": round(((live_equity - bench_eq) / bench_eq) * 100.0, 2) if bench_eq > 0 else 0.0,
        "realized_pnl_usd": round(float(pnl), 2), "total_fees_usd": round(float(fees), 2),
        "drawdown_pct": round(float(latest.drawdown_pct), 2), "total_trades": trade_count,
    }


def evaluate_spot_hold_until_profit_decision(
    session: Session, current_price: float, predicted_direction: str, proposed_action: str,
    clears_hurdle: bool = True, max_stop_loss_pct: float = 3.5,
) -> Dict[str, Any]:
    latest = get_latest_portfolio_state(session)
    btc_held = float(latest.btc_balance) if latest else 0.0
    norm_dir = str(predicted_direction or "").strip().upper()
    norm_act = str(proposed_action or "HOLD").strip().upper()
    net_exit = round(current_price * (1.0 - SLIPPAGE_RATE) * (1.0 - TAKER_FEE_RATE), 2)

    if btc_held <= 1e-8:
        if norm_act == "BUY" and clears_hurdle:
            return {"final_spot_action": "BUY", "position_state": "ENTERING_LONG_SPOT", "btc_held": 0.0, "avg_entry_with_fees": 0.0, "net_exit_price": net_exit, "estimated_net_pnl_usd": 0.0, "reason": "Spot Entry: Model predicts UP and clears fee hurdle."}
        return {"final_spot_action": "HOLD", "position_state": "FLAT_HOLDING_CASH", "btc_held": 0.0, "avg_entry_with_fees": 0.0, "net_exit_price": net_exit, "estimated_net_pnl_usd": 0.0, "reason": "Spot Flat: Keeping cash safe ($0 fee)."}

    avg_entry = get_average_entry_price(session, target_btc=btc_held, include_fees=True) or current_price
    est_pnl = (net_exit - avg_entry) * btc_held
    ret_pct = ((net_exit - avg_entry) / avg_entry) * 100.0

    if norm_dir == "UP" and norm_act != "SELL":
        return {"final_spot_action": "HOLD", "position_state": "HOLDING_BTC_ON_UP", "btc_held": btc_held, "avg_entry_with_fees": round(avg_entry, 2), "net_exit_price": net_exit, "estimated_net_pnl_usd": round(est_pnl, 2), "reason": "Holding BTC on UP prediction ($0 fee)."}
    if est_pnl > 0.0:
        return {"final_spot_action": "SELL", "position_state": "TAKING_NET_PROFIT_ON_DOWN", "btc_held": btc_held, "avg_entry_with_fees": round(avg_entry, 2), "net_exit_price": net_exit, "estimated_net_pnl_usd": round(est_pnl, 2), "reason": f"Spot Profit-Take SELL: locks in +${est_pnl:,.2f} net profit."}
    if ret_pct <= -abs(max_stop_loss_pct):
        return {"final_spot_action": "SELL", "position_state": "EMERGENCY_STOP_LOSS_EXIT", "btc_held": btc_held, "avg_entry_with_fees": round(avg_entry, 2), "net_exit_price": net_exit, "estimated_net_pnl_usd": round(est_pnl, 2), "reason": f"Emergency Stop-Loss SELL: breached -{abs(max_stop_loss_pct):.2f}% floor."}
    return {"final_spot_action": "HOLD", "position_state": "HOLDING_BTC_UNTIL_NET_PROFIT", "btc_held": btc_held, "avg_entry_with_fees": round(avg_entry, 2), "net_exit_price": net_exit, "estimated_net_pnl_usd": round(est_pnl, 2), "reason": "Spot Hold-Until-Profit: holding BTC to avoid locking in fee loss."}


# ---------------------------------------------------------------------------
# 2. LIVE INGESTION & ROBUST EXCHANGE RETRY
# ---------------------------------------------------------------------------

class MarketFeedExhaustedError(RuntimeError):
    pass


def _normalize_utc_timestamp(ts: Any) -> datetime:
    if ts is None or isinstance(ts, bool) or (isinstance(ts, float) and math.isnan(ts)):
        raise ValueError("Invalid timestamp.")
    if hasattr(ts, "to_pydatetime"):
        if pd.isna(ts):
            raise ValueError("Timestamp cannot be NaT.")
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    elif isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            raise ValueError("Empty timestamp string.")
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    else:
        raise TypeError(f"Unsupported timestamp type: {type(ts).__name__}")
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _validate_historical_candle_dict(raw_c: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_c, dict) or any(k not in raw_c for k in ("timestamp", "open", "high", "low", "close", "volume")):
        return None
    try:
        c_ts = _normalize_utc_timestamp(raw_c["timestamp"])
        ohlcv = {f: float(raw_c[f]) for f in ("open", "high", "low", "close", "volume") if not isinstance(raw_c[f], bool)}
        if len(ohlcv) < 5 or any(ohlcv[k] <= 0 for k in ("open", "high", "low", "close")) or ohlcv["volume"] < 0:
            return None
        if ohlcv["high"] < max(ohlcv["low"], ohlcv["open"], ohlcv["close"]) or ohlcv["low"] > min(ohlcv["open"], ohlcv["close"]):
            return None
        return {"timestamp": c_ts, **ohlcv}
    except Exception:
        return None


def backfill_missing_candles(session, candle: Dict[str, Any]) -> int:
    # inserts missing confirmed candles preceding the current sync tick
    if not isinstance(candle, dict) or "timestamp" not in candle:
        return 0
    raw_history = candle.get("candles")
    if not raw_history or not isinstance(raw_history, Sequence) or isinstance(raw_history, (str, bytes)):
        return 0
    try:
        latest_ts = _normalize_utc_timestamp(candle["timestamp"])
    except (ValueError, TypeError):
        return 0

    candidates = {v["timestamp"]: v for raw_c in raw_history if (v := _validate_historical_candle_dict(raw_c)) and v["timestamp"] < latest_ts}
    if not candidates:
        return 0

    sorted_candidates = [candidates[t] for t in sorted(candidates.keys())]
    prior = session.execute(select(MarketTick).where(MarketTick.timestamp < latest_ts).order_by(MarketTick.timestamp.desc()).limit(1)).scalars().first()
    if prior is None:
        return 0

    prior_ts = _normalize_utc_timestamp(prior.timestamp)
    gap_hours = (latest_ts - prior_ts).total_seconds() / 3600.0
    if gap_hours > BACKFILL_LARGE_GAP_WARNING_HOURS:
        sync_logger.warning("Detected large candle gap of %.1f hours (%s -> %s).", gap_hours, prior_ts, latest_ts)
    oldest_ts_raw = session.execute(select(func.min(MarketTick.timestamp))).scalar()
    anchor_ts = min(_normalize_utc_timestamp(oldest_ts_raw), prior_ts) if oldest_ts_raw else prior_ts
    min_cand_ts = sorted_candidates[0]["timestamp"]
    existing_rows = session.execute(
        select(MarketTick.timestamp).where(MarketTick.timestamp >= min_cand_ts, MarketTick.timestamp < latest_ts)
    ).scalars().all()
    existing_ts = {_normalize_utc_timestamp(r) for r in existing_rows if r is not None}

    inserted = 0
    for c_data in sorted_candidates:
        c_ts = c_data["timestamp"]
        if c_ts <= anchor_ts or c_ts in existing_ts:
            continue
        tick = MarketTick(
            timestamp=c_ts, open=c_data["open"], high=c_data["high"], low=c_data["low"],
            close=c_data["close"], volume=c_data["volume"], model_version=ACTIVE_MODEL_VERSION,
        )
        try:
            with session.begin_nested():
                session.add(tick)
                session.flush()
                inserted += 1
                existing_ts.add(c_ts)
        except IntegrityError:
            pass
    return inserted


def _parse_trade_count(raw_trades: Any) -> Optional[int]:
    # validates non-negative integer trade counts
    if raw_trades is None:
        return None
    if isinstance(raw_trades, bool):
        raise ValueError("Boolean value not permitted for trade count")
    if isinstance(raw_trades, int):
        if raw_trades < 0:
            raise ValueError(f"Negative trade count: {raw_trades}")
        return raw_trades
    if isinstance(raw_trades, float):
        if not math.isfinite(raw_trades) or raw_trades < 0.0 or not raw_trades.is_integer():
            raise ValueError(f"Invalid float trade count: {raw_trades}")
        return int(raw_trades)
    if isinstance(raw_trades, str):
        s = raw_trades.strip()
        if not s or s.startswith("-"):
            raise ValueError(f"Invalid trade count: {raw_trades!r}")
        try:
            dec = Decimal(s)
            if not dec.is_finite() or dec < 0 or dec != int(dec):
                raise ValueError
            return int(dec)
        except Exception as exc:
            raise ValueError(f"Invalid trade count: {raw_trades!r}") from exc
    raise ValueError(f"Unsupported trade count type: {type(raw_trades).__name__}")


def parse_retry_after(retry_after_header: Optional[str], now_dt_fn: Optional[Callable[[], datetime]] = None) -> Optional[float]:
    # parses HTTP Retry-After header into delay seconds
    if not retry_after_header or not isinstance(retry_after_header, str) or not retry_after_header.strip():
        return None
    val = retry_after_header.strip()
    try:
        sec = float(val)
        return sec if (math.isfinite(sec) and sec >= 0.0) else None
    except ValueError:
        pass
    try:
        p_dt = parsedate_to_datetime(val)
        if p_dt is not None:
            now_dt = now_dt_fn() if now_dt_fn else datetime.now(timezone.utc)
            delta = ((p_dt.replace(tzinfo=timezone.utc) if p_dt.tzinfo is None else p_dt) - now_dt).total_seconds()
            return max(0.0, delta) if math.isfinite(delta) else None
    except Exception:
        pass
    return None


def _validate_candle_payload(payload: Any, min_row_len: int = BINANCE_MIN_ROW_LEN) -> bool:
    # validates structure and numeric bounds of raw exchange klines
    if not isinstance(payload, list) or len(payload) == 0:
        return False
    for row in payload:
        if not isinstance(row, (list, tuple)) or len(row) < min_row_len:
            return False
        for idx in range(1, 6):
            try:
                val = float(row[idx])
                if not math.isfinite(val) or isinstance(row[idx], bool):
                    return False
            except Exception:
                return False
    return True


def _fetch_feed_with_retry(
    url: str, headers: Optional[Dict[str, str]] = None, feed_name: str = "Binance Vision",
    deadline_ts: Optional[float] = None, max_attempts: int = EXCHANGE_RETRY_MAX_ATTEMPTS,
    connect_timeout: float = EXCHANGE_CONNECT_TIMEOUT, read_timeout: float = EXCHANGE_READ_TIMEOUT,
    base_backoff: float = EXCHANGE_RETRY_BASE_BACKOFF, backoff_factor: float = EXCHANGE_RETRY_BACKOFF_FACTOR,
    max_backoff: float = EXCHANGE_RETRY_MAX_BACKOFF, max_retry_after: float = EXCHANGE_MAX_RETRY_AFTER_CAP,
    total_deadline: float = EXCHANGE_RETRY_TOTAL_DEADLINE, min_row_len: Optional[int] = None,
    sleep_fn: Callable[[float], None] = time.sleep, jitter_fn: Callable[[float, float], float] = random.uniform,
    clock_fn: Callable[[], float] = time.perf_counter, now_dt_fn: Optional[Callable[[], datetime]] = None,
) -> Optional[List[Any]]:
    # resilient HTTP request execution with exponential backoff and rate limit handling
    if deadline_ts is None:
        deadline_ts = clock_fn() + total_deadline
    req_row_len = min_row_len or (BINANCE_MIN_ROW_LEN if "binance" in feed_name.lower() else COINBASE_MIN_ROW_LEN)

    def _sleep_backoff(attempt: int) -> bool:
        backoff = min(max_backoff, base_backoff * (backoff_factor ** (attempt - 1)))
        raw_j = jitter_fn(0.1, 0.5)
        delay = backoff + (raw_j if (math.isfinite(raw_j) and raw_j >= 0.0) else 0.0)
        if (clock_fn() + delay) > deadline_ts:
            return False
        sleep_fn(delay)
        return True

    for attempt in range(1, max_attempts + 1):
        rem = deadline_ts - clock_fn()
        if rem < 0.5:
            return None
        try:
            resp = requests.get(url, headers=headers, timeout=(min(connect_timeout, rem), min(read_timeout, rem)))
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if attempt >= max_attempts or not _sleep_backoff(attempt):
                return None
            continue
        except Exception:
            return None

        status = resp.status_code
        if not isinstance(status, int) or clock_fn() > deadline_ts or (400 <= status < 500 and status not in (429, 418)):
            return None
        if status in (429, 418):
            r_str = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
            r_val = parse_retry_after(r_str, now_dt_fn=now_dt_fn)
            if r_val is None or r_val > max_retry_after or attempt >= max_attempts:
                return None
            delay = min(max_retry_after, r_val + max(0.0, jitter_fn(0.1, 0.5)))
            if (clock_fn() + delay) > deadline_ts:
                return None
            sleep_fn(delay)
            continue
        if status in (500, 502, 503, 504):
            if attempt >= max_attempts or not _sleep_backoff(attempt):
                return None
            continue
        if status == 200:
            try:
                data = resp.json()
                if isinstance(data, list) and len(data) > 0 and len(data[0]) >= req_row_len:
                    return data
            except Exception:
                pass
            return None
    return None


def _build_ohlcv_records(selected: List[Any], is_binance: bool) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for k in selected:
        if is_binance:
            vol = float(k[5])
            taker_vol_raw = float(k[9])
            valid_tbv = math.isfinite(taker_vol_raw) and taker_vol_raw >= 0.0 and (not math.isfinite(vol) or vol < 0.0 or taker_vol_raw <= vol + 1e-6)
            taker_vol = taker_vol_raw if valid_tbv else None
            records.append({
                "timestamp": pd.to_datetime(float(k[0]), unit="ms", utc=True),
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
                "volume": vol, "number_of_trades": _parse_trade_count(k[8]),
                "taker_buy_base_volume": taker_vol,
                "taker_buy_ratio": round(taker_vol / vol, 4) if (taker_vol is not None and math.isfinite(vol) and vol > 0.0) else None,
            })
        else:
            records.append({
                "timestamp": pd.to_datetime(float(k[0]), unit="s", utc=True),
                "low": float(k[1]), "high": float(k[2]), "open": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]), "taker_buy_base_volume": None, "taker_buy_ratio": None, "number_of_trades": None,
            })
    return records


def fetch_latest_confirmed_candle(
    symbol: str = "BTCUSDT", sleep_fn: Optional[Callable[[float], None]] = None,
    jitter_fn: Optional[Callable[[float, float], float]] = None, clock_fn: Optional[Callable[[], float]] = None,
    now_dt_fn: Optional[Callable[[], datetime]] = None, total_deadline: Optional[float] = None,
) -> Dict[str, Any]:
    # Fetches confirmed 1h candle from Binance Vision (preserving c[9] taker buy volume) with Coinbase fallback
    _sleep_fn, _jitter_fn = sleep_fn or time.sleep, jitter_fn or random.uniform
    _clock_fn, _budget = clock_fn or time.perf_counter, total_deadline or EXCHANGE_RETRY_TOTAL_DEADLINE

    b_url = f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval=1h&limit=102"
    t0_b = _clock_fn()
    binance_klines = _fetch_feed_with_retry(
        url=b_url, feed_name="Binance Vision", min_row_len=BINANCE_MIN_ROW_LEN,
        sleep_fn=_sleep_fn, jitter_fn=_jitter_fn, clock_fn=_clock_fn, now_dt_fn=now_dt_fn, total_deadline=_budget,
    )
    b_lat = (_clock_fn() - t0_b) * 1000.0
    if binance_klines and _validate_candle_payload(binance_klines, min_row_len=BINANCE_MIN_ROW_LEN):
        now_ms = (now_dt_fn().timestamp() if now_dt_fn else datetime.now(timezone.utc).timestamp()) * 1000.0
        confirmed = [k for k in binance_klines if float(k[6]) < now_ms]
        if len(confirmed) >= 35:
            selected = confirmed[-100:]
            records = _build_ohlcv_records(selected, is_binance=True)
            last_rec = records[-1]
            return {
                "timestamp": datetime.fromtimestamp(float(selected[-1][0]) / 1000.0, tz=timezone.utc),
                "open": last_rec["open"], "high": last_rec["high"], "low": last_rec["low"], "close": last_rec["close"],
                "volume": last_rec["volume"], "taker_buy_base_volume": last_rec["taker_buy_base_volume"],
                "taker_buy_ratio": last_rec["taker_buy_ratio"], "number_of_trades": last_rec["number_of_trades"],
                "candles": records, "feed_name": "binance_vision", "feed_endpoint": "/api/v3/klines",
                "feed_latency_ms": b_lat, "feed_status": 200, "feed_error": None,
            }

    c_url = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600"
    t0_cb = _clock_fn()
    cb_candles = _fetch_feed_with_retry(
        url=c_url, headers={"User-Agent": "Mudra-Sync/1.0"}, feed_name="Coinbase Institutional",
        min_row_len=COINBASE_MIN_ROW_LEN, sleep_fn=_sleep_fn, jitter_fn=_jitter_fn,
        clock_fn=_clock_fn, now_dt_fn=now_dt_fn, total_deadline=_budget,
    )
    cb_lat = (_clock_fn() - t0_cb) * 1000.0
    if cb_candles and _validate_candle_payload(cb_candles, min_row_len=COINBASE_MIN_ROW_LEN):
        now_sec = now_dt_fn().timestamp() if now_dt_fn else datetime.now(timezone.utc).timestamp()
        confirmed = [k for k in cb_candles if (float(k[0]) + 3600.0) <= now_sec]
        if len(confirmed) >= 35:
            selected = list(reversed(confirmed[:100]))
            records = _build_ohlcv_records(selected, is_binance=False)
            last_rec = records[-1]
            return {
                "timestamp": datetime.fromtimestamp(float(selected[-1][0]), tz=timezone.utc),
                "open": last_rec["open"], "high": last_rec["high"], "low": last_rec["low"], "close": last_rec["close"],
                "volume": last_rec["volume"], "taker_buy_base_volume": None, "taker_buy_ratio": None,
                "number_of_trades": None, "candles": records,
                "feed_name": "coinbase", "feed_endpoint": "/products/BTC-USD/candles",
                "feed_latency_ms": cb_lat, "feed_status": 200,
                "binance_failed_latency_ms": b_lat,
                "feed_error": "BINANCE_UNAVAILABLE_FALLBACK_TO_COINBASE",
            }

    raise MarketFeedExhaustedError("Failed to fetch confirmed 1-hour candle from all market feeds.")


def is_paper_trade_executed_for_tick(session: Session, tick_id: int) -> bool:
    # Prevents duplicate paper trading execution on the same market tick
    if session.execute(select(PaperPortfolio.id).where(PaperPortfolio.tick_id == tick_id)).scalar_one_or_none():
        return True
    audit = session.execute(select(CouncilAudit).where(CouncilAudit.tick_id == tick_id).order_by(CouncilAudit.id.asc())).scalars().first()
    return audit is not None and (not audit.execution_notes or "[FORCED_REANALYSIS]" not in audit.execution_notes)


def ensure_model_registered(session: Session, model_version: str, cand_spec: Optional[Dict[str, Any]] = None) -> None:
    # Ensures discovered model is registered in model_registry before inserting predictions
    if not model_version:
        return
    if session.execute(select(ModelRegistry).where(ModelRegistry.model_version == model_version)).scalars().first():
        return

    spec = cand_spec if isinstance(cand_spec, dict) else {}
    manifest = spec.get("manifest_data", {}) if isinstance(spec.get("manifest_data"), dict) else spec
    status = "ACTIVE" if model_version == ACTIVE_MODEL_VERSION else "CANDIDATE"
    new_reg = ModelRegistry(
        model_version=model_version,
        regressor_artifact_path=str(manifest.get("regressor_artifact_path") or ""),
        regressor_sha256=str(manifest.get("regressor_sha256") or ""),
        classifier_artifact_path=str(manifest.get("classifier_artifact_path") or ""),
        classifier_sha256=str(manifest.get("classifier_sha256") or ""),
        feature_schema_version=str(manifest.get("feature_schema_version") or "unknown"),
        target_definition="next_1h_btc_return_and_direction",
        evaluation_metrics=manifest.get("metrics"),
        current_status=status,
    )
    try:
        with session.begin_nested():
            session.add(new_reg)
            session.flush()
    except IntegrityError:
        pass


def _log_feed_telemetry(session: Session, candle: Dict[str, Any]) -> None:
    # Logs real exchange latency only when candle includes measured feed telemetry
    if "feed_latency_ms" not in candle:
        return
    if candle.get("feed_error") == "BINANCE_UNAVAILABLE_FALLBACK_TO_COINBASE":
        b_lat = float(candle.get("binance_failed_latency_ms") or 0.0)
        log_telemetry(session, "binance_vision", "/api/v3/klines", b_lat, 503, "BINANCE_UNAVAILABLE_FALLBACK_TO_COINBASE")
    log_telemetry(
        session,
        str(candle.get("feed_name", "binance_vision")),
        str(candle.get("feed_endpoint", "/api/v3/klines")),
        float(candle["feed_latency_ms"]),
        int(candle.get("feed_status", 200)),
        None if int(candle.get("feed_status", 200)) < 400 else str(candle.get("feed_error") or ""),
    )


def _persist_tick_and_predictions(
    session: Session, candle: Dict[str, Any], latest_ts: datetime,
    signals_output: Dict[str, Any], ml_output: Dict[str, Any],
    is_existing: bool, existing: Optional[MarketTick], force: bool,
) -> MarketTick:
    # Upserts MarketTick and records primary plus shadow predictions only when model inputs are valid
    m1_available = ml_output.get("status") != "unavailable" and ml_output.get("expected_return_pct") is not None and ml_output.get("predicted_target_price") is not None
    pred_return = float(ml_output["expected_return_pct"]) if m1_available else None
    pred_price = float(ml_output["predicted_target_price"]) if m1_available else None
    confidence = float(ml_output.get("confidence", 0.50)) if (m1_available and ml_output.get("confidence") is not None) else None
    clears_hurdle = bool(ml_output.get("clears_hurdle", False)) if m1_available else False
    safe_features = json.loads(json.dumps(signals_output, default=str, allow_nan=False)) if signals_output else None

    if is_existing and existing is not None:
        current_tick = existing
        if force:
            if m1_available:
                current_tick.predicted_return_1h = pred_return
                current_tick.predicted_price_1h = pred_price
                current_tick.model_confidence = confidence
                current_tick.features = safe_features
                session.flush()
            else:
                # Preserve previously valid forecasts on forced reruns when order-flow is unavailable
                has_prior_forecast = (
                    current_tick.predicted_price_1h is not None
                    or current_tick.predicted_return_1h is not None
                )
                if not has_prior_forecast:
                    current_tick.features = safe_features
                    session.flush()
                else:
                    sync_logger.warning(
                        "Preserved existing valid forecast for tick #%s on forced rerun with unavailable order-flow.",
                        current_tick.id,
                    )
    else:
        current_tick = MarketTick(
            timestamp=latest_ts, open=candle["open"], high=candle["high"], low=candle["low"],
            close=candle["close"], volume=candle["volume"], model_version=ACTIVE_MODEL_VERSION,
            predicted_return_1h=pred_return, predicted_price_1h=pred_price,
            model_confidence=confidence, features=safe_features,
        )
        session.add(current_tick)
        session.flush()

    if m1_available:
        try:
            with session.begin_nested():
                ensure_model_registered(session, ACTIVE_MODEL_VERSION)
                m1_pred = session.execute(
                    select(ModelPrediction).where(ModelPrediction.tick_id == current_tick.id, ModelPrediction.model_version == ACTIVE_MODEL_VERSION)
                ).scalars().first()
                if not m1_pred:
                    session.add(ModelPrediction(
                        tick_id=current_tick.id, model_version=ACTIVE_MODEL_VERSION, run_mode="PRIMARY", is_primary=True,
                        feature_schema_version=FEATURE_SCHEMA_VERSION, predicted_return_pct=pred_return,
                        predicted_price_1h=pred_price,
                        direction_predicted=ml_output.get("direction", "UP" if pred_return >= 0 else "DOWN"),
                        direction_prob_up=float(ml_output.get("direction_probability_up", 50.0)) / 100.0,
                        clears_hurdle=clears_hurdle,
                    ))
                    session.flush()
        except Exception as m1_err:
            sync_logger.warning("Failed primary model prediction write: %s", type(m1_err).__name__)
    else:
        sync_logger.warning("Skipped primary %s prediction for tick #%s: %s", ACTIVE_MODEL_VERSION, current_tick.id, ml_output.get("reason") or "required features unavailable")

    try:
        from src.model_loader import get_registered_models
        for cand_version, cand_spec in get_registered_models().items():
            if cand_version == ACTIVE_MODEL_VERSION:
                continue
            try:
                m_data = cand_spec.get("manifest_data") or {}
                c_feats = cand_spec.get("classifier_features") or m_data.get("classifier_features") or cand_spec.get("features", [])
                r_feats = cand_spec.get("regressor_features") or m_data.get("regressor_features") or c_feats
                c_clf, c_reg = cand_spec.get("classifier"), cand_spec.get("regressor")
                if not (c_feats and r_feats and c_clf is not None and c_reg is not None):
                    continue
                f_map = dict(signals_output)
                # Supply true 10-hour SMA distance for Model 3 without changing Model 2's 5-hour feature
                if cand_version.startswith("lgbm_v3") and "sma_10_true_dist_pct" in f_map:
                    f_map["sma_10_dist_pct"] = f_map["sma_10_true_dist_pct"]
                missing_c = missing_required_features(f_map, c_feats)
                missing_r = missing_required_features(f_map, r_feats)
                if missing_c or missing_r:
                    sync_logger.warning("Skipped shadow %s prediction for tick #%s: missing features %s", cand_version, current_tick.id, sorted(set(missing_c + missing_r)))
                    continue
                clf_df = pd.DataFrame([{k: float(f_map[k]) for k in c_feats}])
                reg_df = clf_df if r_feats == c_feats else pd.DataFrame([{k: float(f_map[k]) for k in r_feats}])
                c_prob_up = float(c_clf.predict_proba(clf_df)[0][1]) if hasattr(c_clf, "predict_proba") else 0.5
                c_ret = float(c_reg.predict(reg_df)[0])
                if not (math.isfinite(c_prob_up) and 0.0 <= c_prob_up <= 1.0 and math.isfinite(c_ret)):
                    sync_logger.warning("Skipped shadow %s prediction for tick #%s: non-finite output", cand_version, current_tick.id)
                    continue
                close_f = float(candle["close"])
                c_price = float(close_f * (1.0 + c_ret))
                c_ret_pct = float(((c_price - close_f) / close_f) * 100.0)
                with session.begin_nested():
                    ensure_model_registered(session, cand_version, cand_spec)
                    exists_cand = session.execute(
                        select(ModelPrediction).where(ModelPrediction.tick_id == current_tick.id, ModelPrediction.model_version == cand_version)
                    ).scalars().first()
                    if not exists_cand:
                        session.add(ModelPrediction(
                            tick_id=current_tick.id, model_version=cand_version, run_mode="SHADOW", is_primary=False,
                            feature_schema_version=m_data.get("feature_schema_version", "unknown"),
                            predicted_return_pct=c_ret_pct, predicted_price_1h=c_price,
                            direction_predicted="UP" if c_prob_up >= 0.50 else "DOWN",
                            direction_prob_up=c_prob_up, clears_hurdle=bool(abs(c_ret_pct) >= MIN_HURDLE_PCT),
                        ))
                        session.flush()
            except Exception as model_err:
                sync_logger.warning("Failed candidate model prediction for %s: %s", cand_version, type(model_err).__name__)
    except Exception as cand_exc:
        sync_logger.warning("Failed candidate model discovery loop: %s", type(cand_exc).__name__)

    return current_tick


def _run_council_and_save_audit(
    session: Session, current_tick: MarketTick, candle: Dict[str, Any],
    signals_output: Dict[str, Any], ml_output: Dict[str, Any],
    is_existing: bool, force: bool,
) -> Tuple[str, str, float]:
    # Runs LangGraph council, saves T-aligned MCP context onto MarketTick.features, and records CouncilAudit
    council_state = run_trading_graph(
        symbol="BTCUSDT", current_price=candle["close"], market_data=candle,
        engineered_features=signals_output, ml_forecast=ml_output,
        timestamp=_normalize_utc_timestamp(candle["timestamp"]).isoformat(), use_llm=False,
    )
    mcp_ctx = council_state.get("mcp_context")
    model_cons = council_state.get("model_consensus")
    if (isinstance(mcp_ctx, dict) and mcp_ctx) or model_cons:
        updated_feats = dict(current_tick.features or {})
        if isinstance(mcp_ctx, dict) and mcp_ctx:
            if mcp_ctx.get("funding_rate_8h_pct") is not None:
                updated_feats["funding_rate_8h_pct"] = float(mcp_ctx["funding_rate_8h_pct"])
            if mcp_ctx.get("futures_basis_usd") is not None:
                updated_feats["futures_basis_usd"] = float(mcp_ctx["futures_basis_usd"])
            if mcp_ctx.get("derivatives_regime") is not None:
                updated_feats["derivatives_regime"] = str(mcp_ctx["derivatives_regime"])
            if mcp_ctx.get("derivatives_source") is not None:
                updated_feats["derivatives_source"] = str(mcp_ctx["derivatives_source"])
            headlines = [str(h) for h in (mcp_ctx.get("news_headlines") or [])[:5]]
            updated_feats["news_headlines"] = headlines
            updated_feats["news_headline_count"] = len(headlines)
        if model_cons:
            updated_feats["multi_model_consensus"] = str(model_cons)
        current_tick.features = updated_feats
        session.flush()

    decision = council_state.get("final_decision", "HOLD")
    verdict = council_state.get("risk_verdict", "VETOED")
    kelly = float(council_state.get("kelly_fraction", 0.0))
    print(f"[QUANT STAGE 4/5 DONE] Decision: {decision} ({verdict}), Kelly Fraction: {kelly:.1%}", flush=True)

    thesis_txt = str(council_state.get("thesis") or council_state.get("strategist_thesis") or "").strip()
    critic_txt = str(council_state.get("risk_critic_critique") or "").strip()
    notes_parts = [f"Council deliberated {decision} ({verdict}) at BTC ${candle['close']:,.2f}."]
    if thesis_txt:
        notes_parts.append(f"Thesis: {thesis_txt}")
    if critic_txt:
        notes_parts.append(f"Risk Critic: {critic_txt}")
    forced_suffix = " [FORCED_REANALYSIS]" if (is_existing and force) else ""

    session.add(CouncilAudit(
        tick_id=current_tick.id,
        strategist_action=council_state.get("strategist_action", decision),
        strategist_conviction=council_state.get("strategist_conviction", 5),
        rag_context_summary=str(council_state.get("rag_context") or "Normal quant market regime"),
        risk_verdict=verdict,
        final_decision=decision,
        execution_notes=" | ".join(notes_parts) + forced_suffix,
    ))
    session.flush()
    return decision, verdict, kelly


def sync_hourly_quant_cycle(force: bool = False, candle: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, Dict[str, Any]]:
    # Executes end-to-end quantitative cycle: ingestion, inference, T+1h reconciliation, council, and ledger
    db_ok, ver, _ = test_connection()
    if not db_ok:
        return False, f"Database unreachable: {ver}", {}

    if candle is None:
        t0_fetch = time.perf_counter()
        try:
            candle = fetch_latest_confirmed_candle()
        except MarketFeedExhaustedError as exc:
            lat_err = (time.perf_counter() - t0_fetch) * 1000.0
            try:
                with get_db() as err_sess:
                    log_telemetry(err_sess, "binance_vision", "/api/v3/klines", lat_err, 503, str(exc))
            except Exception:
                pass
            return False, f"Market feed error: {exc}", {}

    with get_db() as session:
        _log_feed_telemetry(session, candle)
        latest_ts = _normalize_utc_timestamp(candle["timestamp"])
        print(f"[QUANT STAGE 1/5] Ingested 1h candle for {latest_ts.strftime('%Y-%m-%d %H:%M UTC')} @ ${candle.get('close', 0.0):,.2f}", flush=True)
        backfill_missing_candles(session, candle)

        existing = session.execute(
            select(MarketTick).where(MarketTick.timestamp == latest_ts, MarketTick.model_version == ACTIVE_MODEL_VERSION).order_by(MarketTick.id.desc())
        ).scalars().first()

        if existing and not force:
            print(f"[QUANT STAGE 1/5] Candle already exists for {latest_ts.strftime('%H:00 UTC')}. Reconciling prior ticks...", flush=True)
            reconcile_pending_ticks(session, existing)
            return False, f"Candle for {latest_ts.strftime('%H:00 UTC')} already recorded in Neon.", {"tick_id": existing.id}

        is_existing = existing is not None
        already_executed = is_paper_trade_executed_for_tick(session, existing.id) if is_existing else False

        print("[QUANT STAGE 2/5] Calculating technical features and ML model forecasts...", flush=True)
        try:
            signals_output = calculate_technical_signals(
                close=candle["close"], open_price=candle["open"], high=candle["high"], low=candle["low"],
                volume=candle["volume"], taker_buy_ratio=candle.get("taker_buy_ratio"), timestamp=latest_ts, candles=candle.get("candles"),
            )
        except OrderFlowDataUnavailableError as of_err:
            sync_logger.warning("Order-flow data unavailable for %s; persisting candle without fabricated forecasts: %s", latest_ts.isoformat(), of_err)
            signals_output = calculate_technical_signals(
                close=candle["close"], open_price=candle["open"], high=candle["high"], low=candle["low"],
                volume=candle["volume"], taker_buy_ratio=candle.get("taker_buy_ratio"), timestamp=latest_ts, candles=candle.get("candles"),
                allow_missing_order_flow=True,
            )
        ml_output = get_model_return_forecast(features=signals_output)
        current_tick = _persist_tick_and_predictions(session, candle, latest_ts, signals_output, ml_output, is_existing, existing, force)

        print("[QUANT STAGE 3/5] Reconciling prior pending predictions and ground truth...", flush=True)
        reconcile_pending_ticks(session, current_tick)

        print("[QUANT STAGE 4/5] Multi-Agent LangGraph Council deliberating...", flush=True)
        decision, verdict, kelly = _run_council_and_save_audit(session, current_tick, candle, signals_output, ml_output, is_existing, force)

        print("[QUANT STAGE 5/5] Executing paper trading orders and updating portfolio ledger...", flush=True)
        effective_action = decision
        protective_exit_triggered = False
        if not (is_existing and already_executed):
            order_notes = f"Executed {decision} ({verdict}) at BTC ${candle['close']:,.2f}."
            if str(decision).upper() == "SELL":
                try:
                    spot_guard = evaluate_spot_hold_until_profit_decision(
                        session=session, current_price=float(candle["close"]),
                        predicted_direction=str(ml_output.get("direction") or "DOWN"),
                        proposed_action=decision, clears_hurdle=bool(ml_output.get("clears_hurdle", False)),
                    )
                    effective_action = spot_guard.get("final_spot_action", decision)
                    order_notes = spot_guard.get("reason", order_notes)
                except Exception as spot_err:
                    sync_logger.warning("Spot hold guard failed; keeping council action: %s", spot_err)
            elif ml_output.get("status") == "unavailable" or signals_output.get("order_flow_available") is False:
                # Allow only the existing emergency stop-loss exit; never liquidate profitably or open trades on missing data
                try:
                    spot_guard = evaluate_spot_hold_until_profit_decision(
                        session=session, current_price=float(candle["close"]),
                        predicted_direction="UNAVAILABLE",
                        proposed_action="HOLD", clears_hurdle=False,
                    )
                    if spot_guard.get("position_state") == "EMERGENCY_STOP_LOSS_EXIT":
                        effective_action = "SELL"
                        protective_exit_triggered = True
                        order_notes = (
                            "Protective stop-loss exit (forecast/order-flow unavailable; not a model SELL): "
                            f"{spot_guard.get('reason', '')}"
                        )
                except Exception as spot_err:
                    sync_logger.warning("Emergency stop-loss check failed; keeping HOLD: %s", spot_err)
            execute_paper_order(session=session, action=effective_action, current_price=candle["close"], kelly_fraction=kelly, notes=order_notes, tick_id=current_tick.id)

        summary = get_portfolio_summary(session, candle["close"])
        if protective_exit_triggered:
            return True, f"Recorded tick #{current_tick.id} at ${candle['close']:,.2f} (SELL protective stop-loss | Forecast unavailable)", summary
        if ml_output.get("status") == "unavailable":
            return True, f"Recorded tick #{current_tick.id} at ${candle['close']:,.2f} ({decision} | Forecast skipped: order-flow unavailable)", summary
        if is_existing and already_executed:
            return True, f"Updated forecast for existing tick #{current_tick.id} at ${candle['close']:,.2f} ({decision} | Trade deduplicated | No fees)", summary
        return True, f"Recorded tick #{current_tick.id} at ${candle['close']:,.2f} ({decision} | Kelly: {kelly*100:.1f}%)", summary


# ---------------------------------------------------------------------------
# 4. MULTI-MODEL CONSENSUS & PRICE RANGE ESTIMATION
# ---------------------------------------------------------------------------

def estimate_next_hour_price_range_usd(live_df: pd.DataFrame, current_price: float) -> Dict[str, float]:
    if live_df is None or live_df.empty or current_price <= 0:
        return {"predicted_range_usd": 0.0, "predicted_range_pct": 0.0, "predicted_high_1h": current_price, "predicted_low_1h": current_price}

    highs = pd.to_numeric(live_df["high"], errors="coerce")
    lows = pd.to_numeric(live_df["low"], errors="coerce")
    closes = pd.to_numeric(live_df["close"], errors="coerce").replace(0, np.nan)
    range_pct_series = ((highs - lows) / closes).dropna()
    if range_pct_series.empty:
        return {"predicted_range_usd": 0.0, "predicted_range_pct": 0.0, "predicted_high_1h": current_price, "predicted_low_1h": current_price}

    last_1h = float(range_pct_series.iloc[-1])
    ema_6h = float(range_pct_series.tail(6).ewm(span=6, adjust=False).mean().iloc[-1])
    mean_24h = float(range_pct_series.tail(24).mean())
    pred_range_rate = (0.45 * last_1h) + (0.35 * ema_6h) + (0.20 * mean_24h)
    pred_range_usd = float(current_price * pred_range_rate)
    half_range = pred_range_usd / 2.0

    return {
        "predicted_range_usd": round(pred_range_usd, 2), "predicted_range_pct": round(pred_range_rate * 100.0, 4),
        "predicted_high_1h": round(current_price + half_range, 2), "predicted_low_1h": round(max(1.0, current_price - half_range), 2),
    }


# ---------------------------------------------------------------------------
# 5. DELAYED T+1h GROUND-TRUTH RECONCILIATION
# ---------------------------------------------------------------------------

def _classify_outcome(
    act_p: float, base_p: float, pred_p: float,
    dir_pred: Optional[str] = None, pred_ret_pct: Optional[float] = None,
) -> Dict[str, Any]:
    # Computes return error metrics and 6-way attribution tag shared across all reconciliation paths
    pred_ret = float(pred_ret_pct) if pred_ret_pct is not None else ((pred_p - base_p) / base_p) * 100.0
    act_ret = ((act_p - base_p) / base_p) * 100.0
    abs_err = abs(act_p - pred_p)
    pct_err = (abs_err / act_p) * 100.0
    residual = act_ret - pred_ret
    dir_real = "UP" if act_ret >= 0.0 else "DOWN"
    resolved_dir = dir_pred if dir_pred in ("UP", "DOWN") else ("UP" if pred_ret >= 0.0 else "DOWN")
    dir_correct = (resolved_dir == dir_real)
    is_swan = bool(abs(act_ret) >= 3.8 or abs(residual) >= 3.8)

    if is_swan:
        tag = "BLACK_SWAN_OUTLIER"
    elif dir_correct:
        if pct_err <= 0.35:
            tag = "ACCURATE"
        elif abs(act_ret) > abs(pred_ret):
            tag = "MOMENTUM_UNDERESTIMATED"
        else:
            tag = "MOMENTUM_OVERESTIMATED"
    elif pct_err <= 0.20 or abs_err < 150.0:
        tag = "SIDEWAYS_DRIFT"
    else:
        tag = "DIRECTION_MISALIGNED"

    return {
        "pred_ret": pred_ret, "act_ret": act_ret, "abs_err": abs_err, "pct_err": pct_err,
        "residual": residual, "dir_pred": resolved_dir, "dir_real": dir_real,
        "dir_correct": dir_correct, "is_swan": is_swan, "tag": tag,
    }


def _run_tick_postmortem(
    session: Session, prior: MarketTick, act_p: float, act_ret: float,
    dir_real: str, pred_p: float, pred_ret: float, dir_pred: str, abs_err: float, idx: int,
) -> None:
    # Computes per-row TreeSHAP drivers, fetches MCP context, and saves Gemini post-mortem
    try:
        prior_feats = dict(prior.features) if isinstance(prior.features, dict) else {}
        prior_feats.setdefault("close", float(prior.close))
        preds_for_tick = session.execute(select(ModelPrediction).where(ModelPrediction.tick_id == prior.id)).scalars().all()
        model_outcomes = [
            {
                "model_version": p_row.model_version,
                "predicted_price": float(p_row.predicted_price_1h or 0.0),
                "actual_price": float(p_row.actual_price_at_t_plus_1 or act_p),
                "predicted_return_pct": float(p_row.predicted_return_pct or 0.0),
                "actual_return_pct": float(p_row.actual_return_pct or act_ret),
                "direction_predicted": p_row.direction_predicted,
                "direction_realized": p_row.direction_realized or dir_real,
                "direction_correct": bool(p_row.direction_correct),
                "error_usd": float(p_row.absolute_error_usd or abs_err),
            }
            for p_row in preds_for_tick
        ] or [{
            "model_version": prior.model_version or ACTIVE_MODEL_VERSION,
            "predicted_price": pred_p, "actual_price": act_p,
            "predicted_return_pct": pred_ret, "actual_return_pct": act_ret,
            "direction_predicted": dir_pred, "direction_realized": dir_real,
            "direction_correct": (dir_pred == dir_real), "error_usd": abs_err,
        }]

        from src.explainability import get_top_shap_drivers
        from src.model_loader import get_registered_models
        try:
            registered_models = get_registered_models()
        except Exception:
            registered_models = {}

        for outcome_dict in model_outcomes:
            mv = outcome_dict.get("model_version", "")
            spec = registered_models.get(mv, {})
            m_data = spec.get("manifest_data") or {}
            clf_obj = spec.get("classifier")
            c_model = clf_obj or spec.get("regressor")
            if clf_obj is not None:
                c_feats = spec.get("classifier_features") or m_data.get("classifier_features") or spec.get("features", [])
            else:
                c_feats = spec.get("regressor_features") or m_data.get("regressor_features") or spec.get("features", [])
            if c_model is not None and c_feats:
                row_feats = dict(prior_feats)
                if mv.startswith("lgbm_v3") and "sma_10_true_dist_pct" in row_feats:
                    row_feats["sma_10_dist_pct"] = row_feats["sma_10_true_dist_pct"]
                missing_or_bad = [
                    k for k in c_feats
                    if k not in row_feats or row_feats[k] is None or isinstance(row_feats[k], bool)
                    or not math.isfinite(float(row_feats[k]))
                ]
                if missing_or_bad:
                    logger.warning("Skipping TreeSHAP post-mortem for %s on tick %s: missing/invalid %s", mv, prior.id, missing_or_bad[:5])
                    outcome_dict["top_shap_drivers"] = []
                    continue
                X_row = pd.DataFrame([{k: float(row_feats[k]) for k in c_feats}])
            else:
                outcome_dict["top_shap_drivers"] = []
                continue
            outcome_dict["top_shap_drivers"] = get_top_shap_drivers(c_model, X_row, top_k=3)

        mcp_ctx = fetch_mcp_context(limit=3)
        d_source = mcp_ctx.get("derivatives_source", "none")
        pulse_ep = "/api/v2/public/ticker" if d_source == "deribit" else ("/derivatives/api/v3/tickers" if d_source == "kraken_futures" else "/derivatives/pulse")
        d_ok = mcp_ctx.get("derivatives_status") == "LIVE"
        log_telemetry(session, "mcp_derivatives", pulse_ep, float(mcp_ctx.get("derivatives_latency_ms") or 0.0), 200 if d_ok else 503, None if d_ok else str(mcp_ctx.get("derivatives_error") or mcp_ctx.get("error") or "OFFLINE_FALLBACK"))

        n_ok = mcp_ctx.get("news_status", "UNAVAILABLE") in ("LIVE", "OK_NO_HEADLINES")
        log_telemetry(session, "mcp_rss_news", "cryptocompare+rss_news", float(mcp_ctx.get("news_latency_ms") or 0.0), 200 if n_ok else 503, None if n_ok else str(mcp_ctx.get("news_error") or mcp_ctx.get("error") or "FEED_OFFLINE"))

        if idx > 0 and not os.getenv("PYTEST_CURRENT_TEST") and "pytest" not in sys.modules:
            time.sleep(5.0)

        t0_gem = time.perf_counter()
        postmortem = generate_hourly_postmortem_with_gemini(prior_feats, mcp_ctx, model_outcomes)
        gem_lat = (time.perf_counter() - t0_gem) * 1000.0
        if postmortem.get("gemini_status") != "OK" and "missing" in str(postmortem.get("error_detail", "")).lower():
            log_telemetry(session, "gemini_api", "hourly_postmortem", gem_lat, 503, str(postmortem.get("error_detail") or "GEMINI_UNAVAILABLE"))

        with session.begin_nested():
            existing_pm = session.execute(select(HourlyPostmortem).where(HourlyPostmortem.tick_id == prior.id)).scalars().first()
            news_list = mcp_ctx.get("news_headlines", [])
            if not existing_pm:
                session.add(HourlyPostmortem(
                    tick_id=prior.id, news_headlines=news_list, feature_snapshot=prior_feats,
                    gemini_full_analysis=postmortem, gemini_status=postmortem.get("gemini_status", "UNAVAILABLE"),
                    error_detail=postmortem.get("error_detail"), created_at=datetime.now(timezone.utc),
                ))
            else:
                existing_pm.gemini_full_analysis = postmortem
                existing_pm.gemini_status = postmortem.get("gemini_status", "UNAVAILABLE")
                existing_pm.error_detail = postmortem.get("error_detail")
                if news_list:
                    existing_pm.news_headlines = news_list

            per_model = postmortem.get("per_model", {})
            pm_ok = postmortem.get("gemini_status") == "OK"
            for p_row in preds_for_tick:
                pm_diag = per_model.get(p_row.model_version, {}).get("diagnosis_summary")
                if pm_diag:
                    p_row.diagnosis_summary = pm_diag if pm_ok else (pm_diag if str(pm_diag).startswith("[Fallback") else f"[Fallback - Gemini unavailable] {pm_diag}")
                elif not p_row.diagnosis_summary:
                    p_row.diagnosis_summary = f"[Fallback - Gemini unavailable] {p_row.direction_predicted} target ${float(p_row.predicted_price_1h or 0):,.2f} vs actual ${act_p:,.2f} (diff ${float(p_row.absolute_error_usd or 0):,.2f}, {p_row.error_attribution_tag})."
            session.flush()
    except Exception as pm_exc:
        logger.warning("Could not record hourly postmortem for tick %s: %s", prior.id, pm_exc)


def reconcile_pending_ticks(session: Session, current_tick: MarketTick) -> List[Reconciliation]:
    if not current_tick or current_tick.close <= 0:
        return []

    stmt = (
        select(MarketTick)
        .outerjoin(Reconciliation, MarketTick.id == Reconciliation.tick_id)
        .where(and_(MarketTick.predicted_price_1h.isnot(None), MarketTick.timestamp < current_tick.timestamp, Reconciliation.id.is_(None)))
        .order_by(MarketTick.timestamp.asc())
    )
    pending_ticks = session.execute(stmt).scalars().all()
    reconciled_records: List[Reconciliation] = []
    if pending_ticks:
        print(f"[RECONCILE] Found {len(pending_ticks)} pending prior ticks to reconcile...", flush=True)

    for idx, prior in enumerate(pending_ticks):
        expected_ts = prior.timestamp + timedelta(hours=1)
        outcome = current_tick if current_tick.timestamp == expected_ts else session.execute(select(MarketTick).where(MarketTick.timestamp == expected_ts)).scalars().first()
        if not outcome or outcome.close <= 0:
            continue

        act_p, pred_p, base_p = max(1.0, float(outcome.close)), float(prior.predicted_price_1h), max(1.0, float(prior.close))
        active_ver = prior.model_version or ACTIVE_MODEL_VERSION
        m1_pred = session.execute(select(ModelPrediction).where(ModelPrediction.tick_id == prior.id, ModelPrediction.model_version == active_ver)).scalars().first()
        dir_override = str(m1_pred.direction_predicted) if (m1_pred and m1_pred.direction_predicted in ("UP", "DOWN")) else None
        metrics = _classify_outcome(act_p, base_p, pred_p, dir_pred=dir_override)

        rec = Reconciliation(
            timestamp=datetime.now(timezone.utc), tick_id=prior.id, predicted_price=pred_p,
            actual_price_at_t_plus_1=act_p, predicted_return_pct=metrics["pred_ret"], actual_return_pct=metrics["act_ret"],
            residual_error=metrics["residual"], absolute_error_usd=metrics["abs_err"], percentage_error=metrics["pct_err"],
            direction_predicted=metrics["dir_pred"], direction_realized=metrics["dir_real"], direction_correct=metrics["dir_correct"],
            is_black_swan=metrics["is_swan"], error_attribution_tag=metrics["tag"],
        )
        session.add(rec)
        reconciled_records.append(rec)

        if not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                from src.ai.rag import index_reconciled_outcome_memory
                story = build_plain_english_reconciliation_story(
                    pred_tick=prior, outcome_tick=outcome, pred_price=pred_p, actual_price=act_p,
                    pred_ret_pct=metrics["pred_ret"], actual_ret_pct=metrics["act_ret"],
                    dir_pred=metrics["dir_pred"], dir_real=metrics["dir_real"],
                    dir_correct=metrics["dir_correct"], abs_err_usd=metrics["abs_err"], tag=metrics["tag"],
                )
                index_reconciled_outcome_memory(
                    tick_id=prior.id,
                    timestamp_iso=outcome.timestamp.isoformat() if hasattr(outcome.timestamp, "isoformat") else str(outcome.timestamp),
                    market_regime="STANDARD_SPOT", direction_predicted=metrics["dir_pred"], direction_realized=metrics["dir_real"],
                    direction_correct=metrics["dir_correct"], predicted_dollar_move=pred_p - base_p,
                    actual_dollar_move=act_p - base_p, absolute_error_usd=metrics["abs_err"],
                    error_attribution_tag=metrics["tag"], plain_english_notes=story.get("hypothesis_notes", f"Error: ${metrics['abs_err']:,.2f}"),
                )
            except Exception:
                pass

        try:
            with session.begin_nested():
                for u in session.execute(select(ModelPrediction).where(ModelPrediction.tick_id == prior.id, ModelPrediction.outcome_tick_id.is_(None))).scalars().all():
                    if u.predicted_price_1h is None or u.predicted_return_pct is None:
                        continue
                    um = _classify_outcome(act_p, base_p, float(u.predicted_price_1h), dir_pred=u.direction_predicted, pred_ret_pct=float(u.predicted_return_pct))
                    u.outcome_tick_id = outcome.id
                    u.actual_price_at_t_plus_1 = act_p
                    u.actual_return_pct = um["act_ret"]
                    u.direction_realized = um["dir_real"]
                    u.direction_correct = (u.direction_predicted == um["dir_real"])
                    u.residual_error = um["residual"]
                    u.absolute_error_usd = um["abs_err"]
                    u.percentage_error = um["pct_err"]
                    u.error_attribution_tag = um["tag"]
                    u.reconciled_at = datetime.now(timezone.utc)
                session.flush()
        except Exception as exc:
            logger.warning("Could not update model_predictions for tick %s: %s", prior.id, exc)

        _run_tick_postmortem(session, prior, act_p, metrics["act_ret"], metrics["dir_real"], pred_p, metrics["pred_ret"], metrics["dir_pred"], metrics["abs_err"], idx)

    # Reconcile any orphaned candidate ModelPrediction records whose outcome tick exists
    try:
        with session.begin_nested():
            orphan_preds = session.execute(
                select(ModelPrediction, MarketTick).join(MarketTick, ModelPrediction.tick_id == MarketTick.id).where(ModelPrediction.outcome_tick_id.is_(None))
            ).all()
            for pred_row, prior_tick in orphan_preds:
                if pred_row.predicted_price_1h is None or pred_row.predicted_return_pct is None:
                    continue
                target_ts = prior_tick.timestamp + timedelta(hours=1)
                outcome_tick = current_tick if current_tick.timestamp == target_ts else session.execute(select(MarketTick).where(MarketTick.timestamp == target_ts)).scalars().first()
                if not outcome_tick or outcome_tick.close <= 0:
                    continue
                act_p, base_p = max(1.0, float(outcome_tick.close)), max(1.0, float(prior_tick.close))
                u_pred_p = float(pred_row.predicted_price_1h)
                om = _classify_outcome(act_p, base_p, u_pred_p, dir_pred=pred_row.direction_predicted, pred_ret_pct=float(pred_row.predicted_return_pct))
                pred_row.outcome_tick_id = outcome_tick.id
                pred_row.actual_price_at_t_plus_1 = act_p
                pred_row.actual_return_pct = om["act_ret"]
                pred_row.direction_realized = om["dir_real"]
                pred_row.direction_correct = (pred_row.direction_predicted == om["dir_real"])
                pred_row.residual_error = om["residual"]
                pred_row.absolute_error_usd = om["abs_err"]
                pred_row.percentage_error = om["pct_err"]
                pred_row.error_attribution_tag = om["tag"]
                if not pred_row.diagnosis_summary:
                    pred_row.diagnosis_summary = f"[Fallback - Gemini unavailable] {pred_row.direction_predicted} target ${u_pred_p:,.2f} vs actual ${act_p:,.2f} (diff ${om['abs_err']:,.2f}, {om['tag']})."
                pred_row.reconciled_at = datetime.now(timezone.utc)
            session.flush()
    except Exception as orphan_exc:
        logger.warning("Could not reconcile orphan model predictions: %s", orphan_exc)

    session.flush()
    return reconciled_records


def build_plain_english_reconciliation_story(
    pred_tick: MarketTick, outcome_tick: MarketTick, pred_price: float, actual_price: float,
    pred_ret_pct: float, actual_ret_pct: float, dir_pred: str, dir_real: str,
    dir_correct: bool, abs_err_usd: float, tag: str,
) -> Dict[str, str]:
    start = float(pred_tick.close)
    res_str = "CORRECT" if dir_correct else "WRONG"
    headline = f"[{res_str}] Pred {dir_pred} ({pred_price - start:+,.2f}$) | Actual {dir_real} ({actual_price - start:+,.2f}$)"
    if tag == "BLACK_SWAN_OUTLIER":
        why = f"Big Market Swing Alert: moved {actual_ret_pct:+.2f}% with ${float(outcome_tick.high - outcome_tick.low):,.2f} range."
    elif dir_correct and tag == "ACCURATE":
        why = f"Spot-On Forecast: {dir_pred} accurate within ${abs_err_usd:,.2f}."
    elif dir_correct:
        why = f"Direction Right ({dir_pred}): Bitcoin moved ${actual_price - start:+,.2f} vs pred ${pred_price - start:+,.2f}."
    elif tag == "SIDEWAYS_DRIFT":
        why = f"Small Chop Flip: drifted by ${abs_err_usd:,.2f} inside normal noise."
    else:
        why = f"Trend Reversal Miss: reversed to {dir_real}, missing by ${abs_err_usd:,.2f}."
    return {
        "headline": headline[:500],
        "hypothesis_notes": f"Pred: ${pred_price:,.2f} ({dir_pred}, {pred_ret_pct:+.2f}%) | Actual: ${actual_price:,.2f} ({dir_real}) | Err: ${abs_err_usd:,.2f} | Diagnosis: {why}",
        "suspected_cause_category": tag,
    }


def get_reconciliation_summary(session: Session, limit: int = 168, model_version: Optional[str] = None) -> Dict[str, Any]:
    records, total_lifetime = [], 0

    if model_version and model_version != "All Models":
        try:
            stmt = select(ModelPrediction).where(ModelPrediction.model_version == model_version, ModelPrediction.outcome_tick_id.isnot(None)).order_by(desc(ModelPrediction.reconciled_at))
            records = session.execute(stmt.limit(limit) if limit and limit > 0 else stmt).scalars().all()
            if records:
                total_lifetime = session.execute(select(func.count(ModelPrediction.id)).where(ModelPrediction.model_version == model_version, ModelPrediction.outcome_tick_id.isnot(None))).scalar() or len(records)
        except Exception:
            pass
        if not records:
            stmt = select(Reconciliation).join(MarketTick, Reconciliation.tick_id == MarketTick.id).where(MarketTick.model_version == model_version).order_by(desc(Reconciliation.timestamp))
            records = session.execute(stmt.limit(limit) if limit and limit > 0 else stmt).scalars().all()
            total_lifetime = session.execute(select(func.count(Reconciliation.id)).join(MarketTick, Reconciliation.tick_id == MarketTick.id).where(MarketTick.model_version == model_version)).scalar() or (len(records) if records else 0)
    else:
        total_lifetime = session.execute(select(func.count(Reconciliation.id))).scalar() or 0
        stmt = select(Reconciliation).order_by(desc(Reconciliation.timestamp))
        records = session.execute(stmt.limit(limit) if limit and limit > 0 else stmt).scalars().all()

    if not records:
        return {
            "total_evaluated": 0, "total_reconciled": 0, "total_lifetime_evaluated": total_lifetime,
            "win_rate_pct": 0.0, "directional_accuracy_pct": 0.0, "mae_usd": 0.0, "mape_pct": 0.0,
            "information_coefficient": 0.0, "information_coefficient_ic": 0.0, "black_swans_filtered": 0,
            "black_swan_count": 0, "accurate_count": 0, "tag_breakdown": {},
            "model_version": model_version if (model_version and model_version != "All Models") else None,
            "query_failed": False, "error": None,
        }

    total = len(records)
    wins = sum(1 for r in records if r.direction_correct)
    mae = float(np.mean([r.absolute_error_usd for r in records]))
    mape = float(np.mean([r.percentage_error for r in records]))
    ic = 0.0
    pred_rets, act_rets = [r.predicted_return_pct for r in records], [r.actual_return_pct for r in records]
    if len(records) >= 3 and np.std(pred_rets) > 1e-8 and np.std(act_rets) > 1e-8:
        ic = float(np.nan_to_num(np.corrcoef(pred_rets, act_rets)[0, 1], nan=0.0))

    win_rate = round((wins / total) * 100.0, 2)
    black_swan_count = sum(1 for r in records if bool(getattr(r, "is_black_swan", r.error_attribution_tag == "BLACK_SWAN_OUTLIER")))
    return {
        "total_evaluated": total, "total_reconciled": total, "total_lifetime_evaluated": total_lifetime,
        "win_rate_pct": win_rate, "directional_accuracy_pct": win_rate, "mae_usd": round(mae, 2), "mape_pct": round(mape, 3),
        "information_coefficient": round(ic, 4), "information_coefficient_ic": round(ic, 4),
        "black_swans_filtered": black_swan_count, "black_swan_count": black_swan_count,
        "accurate_count": sum(1 for r in records if r.error_attribution_tag == "ACCURATE"),
        "tag_breakdown": dict(Counter(r.error_attribution_tag for r in records if r.error_attribution_tag)),
        "model_version": model_version if (model_version and model_version != "All Models") else None,
        "query_failed": False, "error": None,
    }
