import json
import math
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app as mudra_app
import config
import src.ai.workflow as workflow
import src.database as db_mod
import src.engine as engine_mod
import src.feature_engineering as fe
from src.database import Base, CouncilAudit, MarketTick, ModelPrediction, PaperPortfolio, Reconciliation


@pytest.fixture(autouse=True)
def _block_network_and_secrets(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("External network access is forbidden in isolated runtime order-flow tests.")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(requests, "get", _blocked)
    monkeypatch.setattr(requests, "post", _blocked)
    for var in ("DATABASE_URL", "POSTGRES_URL", "NEON_DATABASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def isolated_sqlite_db(monkeypatch):
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise

    monkeypatch.setattr(engine_mod, "get_db", _fake_get_db)
    monkeypatch.setattr(engine_mod, "test_connection", lambda: (True, "SQLite in-memory", 1.0))
    monkeypatch.setattr(engine_mod, "fetch_mcp_context", lambda limit=3: {"derivatives_status": "OFFLINE", "news_status": "UNAVAILABLE", "news_headlines": []})
    monkeypatch.setattr(engine_mod, "generate_hourly_postmortem_with_gemini", lambda *a, **k: {"gemini_status": "UNAVAILABLE", "error_detail": "skipped in test", "per_model": {}})
    monkeypatch.setattr(workflow, "fetch_mcp_context", lambda limit=3: {"derivatives_status": "OFFLINE", "news_status": "UNAVAILABLE", "news_headlines": []})
    monkeypatch.setattr(workflow, "query_macro_sentiment_rag", lambda query="", allow_gemini=None: "offline test context")
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _make_binance_df(n: int = 45) -> pd.DataFrame:
    ts = pd.date_range("2026-06-01 00:00:00", periods=n, freq="1h", tz="UTC")
    closes = [65000.0 + i * 25.0 + (i % 5) * 10.0 for i in range(n)]
    vols = [1000.0 + (i % 7) * 80.0 for i in range(n)]
    tbvs = [round(v * (0.44 + (i % 6) * 0.03), 4) for i, v in enumerate(vols)]
    ratios = [round(tbv / v, 6) for tbv, v in zip(tbvs, vols)]
    trades = [10000 + i * 120 + (i % 4) * 500 for i in range(n)]
    return pd.DataFrame({
        "timestamp": ts,
        "open": [c - 15.0 for c in closes],
        "high": [c + 120.0 for c in closes],
        "low": [c - 110.0 for c in closes],
        "close": closes,
        "volume": vols,
        "taker_buy_base_volume": tbvs,
        "taker_buy_ratio": ratios,
        "number_of_trades": trades,
        "fng_value": [52.0] * n,
        "onchain_num_tx": [300000.0 + i * 100.0 for i in range(n)],
        "onchain_hash_rate": [600.0 + i * 0.5 for i in range(n)],
        "onchain_miners_revenue_usd": [30000000.0 + i * 5000.0 for i in range(n)],
    })


def _make_coinbase_df(n: int = 45) -> pd.DataFrame:
    df = _make_binance_df(n)
    return df.drop(columns=["taker_buy_base_volume", "taker_buy_ratio", "number_of_trades"])


def _load_manifest_features(filename: str) -> list:
    data = json.loads((Path(config.MODELS_DIR) / filename).read_text(encoding="utf-8"))
    return list(data["features"])


def test_complete_binance_preserves_features_and_genuine_zeros():
    df = _make_binance_df(45)
    feats = fe.extract_features_for_inference(df)
    assert feats["order_flow_available"] is True
    assert feats["order_flow_status"] == "AVAILABLE"
    assert feats["missing_order_flow_features"] == []
    assert feats["taker_buy_ratio"] == pytest.approx(float(df["taker_buy_ratio"].iloc[-1]), rel=1e-6)
    assert feats["taker_buy_ratio_mean_6h"] == pytest.approx(float(df["taker_buy_ratio"].tail(6).mean()), rel=1e-6)
    assert feats["trades_mean_6h"] == pytest.approx(float(df["number_of_trades"].tail(6).mean()), rel=1e-6)
    assert math.isfinite(feats["taker_log_z24"]) and math.isfinite(feats["trades_log_z24"])

    # Genuine observed zeros (including 0 trades, 0.0 taker volume, 0.0 ratio) must remain numeric zeros, not None
    df_zero = _make_binance_df(45)
    df_zero.loc[df_zero.index[-1], "number_of_trades"] = 0
    df_zero.loc[df_zero.index[-1], "taker_buy_base_volume"] = 0.0
    df_zero.loc[df_zero.index[-1], "taker_buy_ratio"] = 0.0
    z_feats = fe.extract_features_for_inference(df_zero)
    assert z_feats["number_of_trades"] == 0 and z_feats["number_of_trades"] is not None
    assert z_feats["taker_buy_base_volume"] == 0.0 and z_feats["taker_buy_base_volume"] is not None
    assert z_feats["taker_buy_ratio"] == 0.0 and z_feats["taker_buy_ratio"] is not None
    assert z_feats["order_flow_available"] is True

    # Invalid order-flow entries must become NaN rather than silent numerical defaults
    df_bad = _make_binance_df(45)
    df_bad["taker_buy_ratio"] = df_bad["taker_buy_ratio"].astype(object)
    df_bad["number_of_trades"] = df_bad["number_of_trades"].astype(object)
    df_bad.at[df_bad.index[-1], "taker_buy_ratio"] = 1.4
    df_bad.at[df_bad.index[-2], "taker_buy_ratio"] = True
    df_bad.at[df_bad.index[-1], "number_of_trades"] = 12.5
    df_bad.at[df_bad.index[-1], "taker_buy_base_volume"] = float(df_bad["volume"].iloc[-1]) + 50.0
    bad_created = fe.create_features(df_bad, drop_na=False, is_training=False)
    assert pd.isna(bad_created["taker_buy_ratio"].iloc[-1])
    assert pd.isna(bad_created["taker_buy_ratio"].iloc[-2])
    assert pd.isna(bad_created["number_of_trades"].iloc[-1])
    assert pd.isna(bad_created["taker_buy_base_volume"].iloc[-1])


def test_coinbase_missing_order_flow_contract_and_feed_parity(monkeypatch):
    cb_df = _make_coinbase_df(45)

    # Raw create_features must preserve NaN across missing raw and derived order-flow features
    created = fe.create_features(cb_df, drop_na=False, is_training=False)
    for col in fe.ORDER_FLOW_DERIVED_FEATURES:
        assert pd.isna(created[col].iloc[-1]), f"{col} should remain NaN when missing"

    # Both feature_engineering and workflow must fail closed by default
    with pytest.raises(fe.OrderFlowDataUnavailableError) as fe_err:
        fe.extract_features_for_inference(cb_df)
    with pytest.raises(fe.OrderFlowDataUnavailableError) as wf_err:
        workflow.calculate_technical_signals(candles=cb_df)
    assert fe_err.value.missing_features == wf_err.value.missing_features
    assert set(fe_err.value.missing_features) == {"taker_buy_ratio", "taker_buy_ratio_mean_6h", "trades_mean_6h"}

    # Explicit opt-in metadata path must match identically without fabricated values
    f_out = fe.extract_features_for_inference(cb_df, allow_missing_order_flow=True)
    w_out = workflow.calculate_technical_signals(candles=cb_df, allow_missing_order_flow=True)
    for res in (f_out, w_out):
        assert res["order_flow_available"] is False
        assert res["order_flow_status"] == "UNAVAILABLE"
        assert res["order_flow_bias"] == "UNAVAILABLE"
        assert res["taker_buy_ratio"] is None
        assert res["taker_buy_base_volume"] is None
        assert res["number_of_trades"] is None
        assert set(res["missing_order_flow_features"]) == set(fe.ORDER_FLOW_DERIVED_FEATURES)
        for derived in ("taker_buy_ratio_mean_6h", "trades_mean_6h", "taker_log_z24", "trades_log_z24"):
            assert derived not in res

    # Binance zero-volume candle must emit None ratio (never 0.50) in both workflow and engine
    now_ms = int(datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    raw_zero_vol = [
        [now_ms - (40 - i) * 3600000, "65000", "65100", "64900", "65000", "0.0" if i == 39 else "10.0", now_ms - (39 - i) * 3600000 - 1, "0", 0 if i == 39 else 100, "0.0" if i == 39 else "5.0", "0", "0"]
        for i in range(40)
    ]
    monkeypatch.setattr(workflow.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: raw_zero_vol))
    wf_hist = workflow.fetch_historical_candles(symbol="BTCUSDT", limit=40)
    assert pd.isna(wf_hist["taker_buy_ratio"].iloc[-1])
    assert wf_hist["number_of_trades"].iloc[-1] == 0
    eng_recs = engine_mod._build_ohlcv_records(raw_zero_vol, is_binance=True)
    assert eng_recs[-1]["taker_buy_ratio"] is None and eng_recs[-1]["number_of_trades"] == 0

    # Coinbase fallback in workflow must expose explicit None order-flow columns
    cb_raw = [[int(now_ms / 1000) - (40 - i) * 3600, 64900.0, 65100.0, 64950.0, 65050.0, 12.0] for i in range(40)]
    monkeypatch.setattr(
        workflow.requests, "get",
        lambda url, *a, **k: SimpleNamespace(status_code=200, json=lambda: cb_raw) if "coinbase" in url else SimpleNamespace(status_code=503, json=lambda: []),
    )
    cb_hist = workflow.fetch_historical_candles(symbol="BTCUSDT", limit=40)
    assert cb_hist["taker_buy_ratio"].isna().all()
    assert cb_hist["taker_buy_base_volume"].isna().all()
    assert cb_hist["number_of_trades"].isna().all()


def test_mixed_source_rolling_windows_propagate_missing_state():
    # Missing observation 3h ago contaminates both 6h and 24h rolling windows
    df_recent_gap = _make_binance_df(45)
    df_recent_gap.loc[df_recent_gap.index[-4], ["taker_buy_ratio", "taker_buy_base_volume", "number_of_trades"]] = np.nan
    with pytest.raises(fe.OrderFlowDataUnavailableError):
        fe.extract_features_for_inference(df_recent_gap)
    out_recent = fe.extract_features_for_inference(df_recent_gap, allow_missing_order_flow=True)
    assert out_recent["order_flow_status"] == "PARTIAL"
    assert out_recent["taker_buy_ratio"] is not None
    for col in ("taker_buy_ratio_mean_6h", "trades_mean_6h", "taker_log_z24", "trades_log_z24"):
        assert col not in out_recent

    # Missing observation 15h ago leaves 6h features (M1/M2) valid while invalidating 24h z-scores (M3)
    df_older_gap = _make_binance_df(45)
    df_older_gap.loc[df_older_gap.index[-16], ["taker_buy_base_volume", "number_of_trades"]] = np.nan
    out_older = fe.extract_features_for_inference(df_older_gap)
    assert out_older["order_flow_available"] is False
    assert out_older["order_flow_status"] == "PARTIAL"
    assert "taker_log_z24" not in out_older and "trades_log_z24" not in out_older
    assert "taker_buy_ratio_mean_6h" in out_older and "trades_mean_6h" in out_older


def test_model_inference_and_consensus_skip_unavailable_models(monkeypatch):
    cb_feats = fe.extract_features_for_inference(_make_coinbase_df(45), allow_missing_order_flow=True)

    # M1 must return explicit unavailable forecast without invoking models
    load_spy = MagicMock(side_effect=AssertionError("Model loader must not run when required features are missing"))
    monkeypatch.setattr(workflow, "load_verified_model", load_spy)
    fc = workflow.get_model_return_forecast(cb_feats)
    assert fc["status"] == "unavailable"
    assert fc["expected_return_pct"] is None and fc["predicted_target_price"] is None
    assert fc["clears_hurdle"] is False and fc["direction_badge"] == "UNAVAILABLE"
    assert set(fc["missing_features"]) == {"taker_buy_ratio", "taker_buy_ratio_mean_6h", "trades_mean_6h"}
    load_spy.assert_not_called()

    # Consensus must skip M3 when 24h z-scores are missing while allowing M1/M2 if complete
    df_older_gap = _make_binance_df(45)
    df_older_gap.loc[df_older_gap.index[-16], ["taker_buy_base_volume", "number_of_trades"]] = np.nan
    partial_feats = fe.extract_features_for_inference(df_older_gap)
    m1_feats = _load_manifest_features("model_manifest.json")
    m2_feats = _load_manifest_features("xgb_v2_manifest.json")
    m3_feats = _load_manifest_features("lgbm_v3_manifest.json")
    mock_m1_clf, mock_m2_clf, mock_m3_clf = MagicMock(), MagicMock(), MagicMock()
    mock_m1_clf.predict_proba.return_value = np.array([[0.3, 0.7]])
    mock_m2_clf.predict_proba.return_value = np.array([[0.4, 0.6]])
    mock_m3_clf.predict_proba.return_value = np.array([[0.2, 0.8]])
    monkeypatch.setattr("src.model_loader.get_registered_models", lambda: {
        "xgb_onnx_v1.0.0": {"features": m1_feats, "classifier": mock_m1_clf, "regressor": None},
        "xgb_v2.0.0": {"features": m2_feats, "classifier": mock_m2_clf, "regressor": None},
        "lgbm_v3.0.0": {"features": m3_feats, "classifier": mock_m3_clf, "regressor": None},
    })
    cons = workflow.get_multi_model_consensus(partial_feats)
    assert cons["total"] == 2 and set(cons["votes"].keys()) == {"xgb_onnx_v1.0.0", "xgb_v2.0.0"}
    mock_m3_clf.predict_proba.assert_not_called()

    # UI helper must refuse NaN or None required features instead of calling estimator
    nan_feats = dict(partial_feats)
    nan_feats["taker_buy_ratio"] = float("nan")
    ui_reg, ui_clf = MagicMock(), MagicMock()
    res_ui = mudra_app.generate_registered_model_forecast(
        _make_binance_df(45), "xgb_v2.0.0", {"features": m2_feats, "regressor": ui_reg, "classifier": ui_clf},
        precomputed_features=nan_feats, is_stale=False,
    )
    assert res_ui is None
    ui_reg.predict.assert_not_called()
    ui_clf.predict_proba.assert_not_called()


def test_sync_cycle_persists_coinbase_candle_reconciles_prior_and_skips_fake_predictions(isolated_sqlite_db, monkeypatch):
    session = isolated_sqlite_db
    t_prev = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)
    t_curr = datetime(2026, 6, 1, 11, 0, tzinfo=timezone.utc)
    session.add(MarketTick(
        timestamp=t_prev, open=64800.0, high=65000.0, low=64700.0, close=64900.0, volume=500.0,
        model_version=config.ACTIVE_MODEL_VERSION, predicted_return_1h=0.20, predicted_price_1h=65029.8, model_confidence=0.60,
    ))
    session.commit()

    cb_df = _make_coinbase_df(45)
    cb_df["timestamp"] = pd.date_range(t_curr - timedelta(hours=44), periods=45, freq="1h", tz="UTC")
    last = cb_df.iloc[-1]
    candle = {
        "timestamp": t_curr,
        "open": float(last["open"]), "high": float(last["high"]), "low": float(last["low"]),
        "close": float(last["close"]), "volume": float(last["volume"]),
        "taker_buy_base_volume": None, "taker_buy_ratio": None, "number_of_trades": None,
        "candles": cb_df.to_dict(orient="records"),
    }
    monkeypatch.setattr("src.model_loader.get_registered_models", lambda: {
        "xgb_v2.0.0": {"features": _load_manifest_features("xgb_v2_manifest.json"), "classifier": MagicMock(), "regressor": MagicMock(), "manifest_data": {}},
        "lgbm_v3.0.0": {"features": _load_manifest_features("lgbm_v3_manifest.json"), "classifier": MagicMock(), "regressor": MagicMock(), "manifest_data": {}},
    })
    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: None)

    ok, msg, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=candle)
    assert ok is True and "Forecast skipped: order-flow unavailable" in msg

    saved_curr = session.execute(select(MarketTick).where(MarketTick.timestamp == t_curr)).scalar_one()
    assert saved_curr.predicted_return_1h is None
    assert saved_curr.predicted_price_1h is None
    assert saved_curr.model_confidence is None
    assert saved_curr.features["order_flow_status"] == "UNAVAILABLE"
    assert session.execute(select(ModelPrediction)).scalars().all() == []

    # Prior genuine prediction must still be reconciled against the real Coinbase candle close
    rec = session.execute(select(Reconciliation)).scalar_one()
    assert rec.actual_price_at_t_plus_1 == pytest.approx(float(last["close"]))

    audit = session.execute(select(CouncilAudit)).scalar_one()
    assert audit.final_decision == "HOLD"
    orders = session.execute(select(PaperPortfolio)).scalars().all()
    assert orders[-1].action == "HOLD"


def test_risk_decisions_block_missing_order_flow_for_rules_and_mocked_llm(monkeypatch):
    bullish_fc = {
        "expected_return_pct": 0.35, "predicted_dollar_move": 227.5, "clears_hurdle": True,
        "direction": "UP", "direction_badge": "BULLISH", "direction_probability_up": 68.0, "status": "success",
    }
    bearish_fc = {
        "expected_return_pct": -0.35, "predicted_dollar_move": -227.5, "clears_hurdle": True,
        "direction": "DOWN", "direction_badge": "BEARISH", "direction_probability_up": 32.0, "status": "success",
    }
    monkeypatch.setattr(workflow, "query_macro_sentiment_rag", lambda query="", allow_gemini=None: "test rag")
    monkeypatch.setattr(workflow, "fetch_mcp_context", lambda limit=3: {"derivatives_regime": "Unavailable"})
    monkeypatch.setattr(workflow, "get_multi_model_consensus", lambda f: {"summary": "N/A"})

    # 1. Deterministic rules (use_llm=False): missing/invalid ratios must HOLD, never BUY or SELL
    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: None)
    for bad_ratio in (None, float("nan"), float("inf"), -0.1, 1.2, True):
        res_buy = workflow.run_trading_graph(
            symbol="BTCUSDT", current_price=65000.0,
            market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": bad_ratio},
            engineered_features={"volatility_range_pct": 1.2},
            ml_forecast=bullish_fc, use_llm=False,
        )
        assert res_buy["final_decision"] == "HOLD" and res_buy["recommended_position_pct"] == 0.0

    res_sell = workflow.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": None},
        engineered_features={"volatility_range_pct": 1.2},
        ml_forecast=bearish_fc, use_llm=False,
    )
    assert res_sell["final_decision"] == "HOLD" and res_sell["recommended_position_pct"] == 0.0

    # 2. Genuine observed 0.50 ratio must remain distinguishable from missing and still authorize BUY
    res_half = workflow.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": 0.50},
        engineered_features={"volatility_range_pct": 1.2, "taker_buy_ratio": 0.50},
        ml_forecast=bullish_fc, use_llm=False,
    )
    assert res_half["final_decision"] == "BUY" and res_half["risk_approved"] is True and res_half["recommended_position_pct"] > 0.0

    # 3. Mocked LLM BUY proposal cannot bypass missing order-flow or unavailable forecast gates
    captured_prompts = []
    def _fake_gemini(api_key, prompt, **kwargs):
        captured_prompts.append(prompt)
        return json.dumps({
            "trade_action": "BUY", "conviction_score": 9,
            "executive_summary": "Aggressive LLM BUY", "strategist_thesis": "Mock LLM thesis",
        })

    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: "fake-test-key")
    monkeypatch.setattr(workflow, "generate_with_gemini_fallback", _fake_gemini)

    llm_missing_of = workflow.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": None},
        engineered_features={"volatility_range_pct": 1.2, "order_flow_available": False, "order_flow_status": "UNAVAILABLE"},
        ml_forecast=bullish_fc, use_llm=True,
    )
    assert "Taker Ratio: UNAVAILABLE" in captured_prompts[0]
    assert "0.5000" not in captured_prompts[0]
    assert llm_missing_of["final_decision"] == "HOLD"
    assert llm_missing_of["risk_verdict"] == "VETOED"
    assert "Missing Order-Flow Data" in llm_missing_of["veto_reason"]

    llm_unavail_fc = workflow.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": 0.62},
        engineered_features={"volatility_range_pct": 1.2},
        ml_forecast={"status": "unavailable", "reason": "missing order flow", "expected_return_pct": None, "clears_hurdle": False},
        use_llm=True,
    )
    assert llm_unavail_fc["final_decision"] == "HOLD"
    assert llm_unavail_fc["risk_verdict"] == "VETOED"
    assert "Forecast Unavailable" in llm_unavail_fc["veto_reason"]


def test_protective_stop_loss_exit_preserved_when_order_flow_unavailable(isolated_sqlite_db):
    session = isolated_sqlite_db
    engine_mod.execute_paper_order(session, action="BUY", current_price=60000.0, kelly_fraction=0.20, notes="test entry")
    decision = engine_mod.evaluate_spot_hold_until_profit_decision(
        session=session, current_price=57000.0, predicted_direction="UNAVAILABLE",
        proposed_action="HOLD", clears_hurdle=False, max_stop_loss_pct=3.5,
    )
    assert decision["final_spot_action"] == "SELL"
    assert decision["position_state"] == "EMERGENCY_STOP_LOSS_EXIT"


def _make_coinbase_sync_candle(ts: datetime, close_price: float) -> dict:
    cb_df = _make_coinbase_df(45)
    cb_df["timestamp"] = pd.date_range(ts - timedelta(hours=44), periods=45, freq="1h", tz="UTC")
    cb_df.loc[cb_df.index[-1], ["open", "high", "low", "close"]] = [close_price, close_price + 50.0, close_price - 50.0, close_price]
    last = cb_df.iloc[-1]
    return {
        "timestamp": ts,
        "open": float(last["open"]), "high": float(last["high"]), "low": float(last["low"]),
        "close": float(last["close"]), "volume": float(last["volume"]),
        "taker_buy_base_volume": None, "taker_buy_ratio": None, "number_of_trades": None,
        "candles": cb_df.to_dict(orient="records"),
    }


def test_worker_protective_stop_loss_executes_once_on_unavailable_data(isolated_sqlite_db, monkeypatch):
    session = isolated_sqlite_db
    monkeypatch.setattr("src.model_loader.get_registered_models", lambda: {})
    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: None)

    # Open long BTC position at $60,000
    engine_mod.execute_paper_order(session, action="BUY", current_price=60000.0, kelly_fraction=0.20, notes="seed long")
    session.commit()

    # Scenario B1: Above stop-loss (-1.67%) and missing order flow -> HOLD (no liquidation)
    t_hold = datetime(2026, 6, 2, 10, 0, tzinfo=timezone.utc)
    ok_h, _, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=_make_coinbase_sync_candle(t_hold, 59000.0))
    assert ok_h is True
    assert session.execute(select(PaperPortfolio).where(PaperPortfolio.action == "SELL")).scalars().all() == []
    assert session.execute(select(PaperPortfolio).order_by(PaperPortfolio.id.desc()).limit(1)).scalar_one().action == "HOLD"

    # Scenario B2: Profitable above entry ($62,000) with unavailable data -> HOLD (never trigger TAKING_NET_PROFIT_ON_DOWN)
    t_profit = datetime(2026, 6, 2, 11, 0, tzinfo=timezone.utc)
    ok_p, _, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=_make_coinbase_sync_candle(t_profit, 62000.0))
    assert ok_p is True
    assert session.execute(select(PaperPortfolio).where(PaperPortfolio.action == "SELL")).scalars().all() == []

    # Scenario A: Breaches existing -3.5% stop-loss floor ($57,000 = -5.0%) with unavailable data -> protective SELL once
    t_stop = datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc)
    candle_stop = _make_coinbase_sync_candle(t_stop, 57000.0)
    ok_s, msg_s, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=candle_stop)
    assert ok_s is True and "protective stop-loss" in msg_s
    sells = session.execute(select(PaperPortfolio).where(PaperPortfolio.action == "SELL")).scalars().all()
    assert len(sells) == 1
    assert "not a model SELL" in sells[0].notes
    assert sells[0].fee_deducted_usd > 0.0
    stop_tick = session.execute(select(MarketTick).where(MarketTick.timestamp == t_stop)).scalar_one()
    stop_audit = session.execute(select(CouncilAudit).where(CouncilAudit.tick_id == stop_tick.id)).scalar_one()
    assert stop_audit.final_decision == "HOLD"

    # Scenario C: Repeating the same tick with force=False and force=True must NOT duplicate SELL or fees
    ok_dup1, msg_dup1, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=candle_stop)
    assert ok_dup1 is False and "already recorded" in msg_dup1
    ok_dup2, _, _ = engine_mod.sync_hourly_quant_cycle(force=True, candle=candle_stop)
    assert ok_dup2 is True
    sells_after = session.execute(select(PaperPortfolio).where(PaperPortfolio.action == "SELL")).scalars().all()
    assert len(sells_after) == 1 and sells_after[0].fee_deducted_usd == sells[0].fee_deducted_usd


def test_null_prediction_lifecycle_reconciliation_and_force_preserves_valid_forecast(isolated_sqlite_db, monkeypatch):
    session = isolated_sqlite_db
    monkeypatch.setattr("src.model_loader.get_registered_models", lambda: {})
    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: None)

    t0 = datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 6, 3, 11, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 6, 3, 12, 0, tzinfo=timezone.utc)

    # Tick T0 has a genuine valid prediction and ModelPrediction row
    tick0 = MarketTick(
        timestamp=t0, open=64800.0, high=65000.0, low=64700.0, close=64900.0, volume=500.0,
        model_version=config.ACTIVE_MODEL_VERSION, predicted_return_1h=0.25, predicted_price_1h=65062.25, model_confidence=0.62,
    )
    session.add(tick0)
    session.flush()
    engine_mod.ensure_model_registered(session, config.ACTIVE_MODEL_VERSION)
    session.add(ModelPrediction(
        tick_id=tick0.id, model_version=config.ACTIVE_MODEL_VERSION, run_mode="PRIMARY", is_primary=True,
        feature_schema_version=config.FEATURE_SCHEMA_VERSION, predicted_return_pct=0.25, predicted_price_1h=65062.25,
        direction_predicted="UP", direction_prob_up=0.62, clears_hurdle=True,
    ))
    session.commit()

    # Tick T1 arrives via Coinbase (NULL prediction, zero ModelPrediction row), reconciling T0
    ok1, _, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=_make_coinbase_sync_candle(t1, 65100.0))
    assert ok1 is True
    tick1 = session.execute(select(MarketTick).where(MarketTick.timestamp == t1)).scalar_one()
    assert tick1.predicted_price_1h is None and tick1.predicted_return_1h is None
    assert session.execute(select(Reconciliation).where(Reconciliation.tick_id == tick0.id)).scalar_one().actual_price_at_t_plus_1 == pytest.approx(65100.0)

    # Tick T2 encounters preceding NULL-prediction tick1: must not crash or fabricate Reconciliation for tick1
    ok2, _, _ = engine_mod.sync_hourly_quant_cycle(force=False, candle=_make_coinbase_sync_candle(t2, 65200.0))
    assert ok2 is True
    assert session.execute(select(Reconciliation).where(Reconciliation.tick_id == tick1.id)).scalar_one_or_none() is None
    assert session.execute(select(ModelPrediction).where(ModelPrediction.tick_id == tick1.id)).scalars().all() == []

    # Forced rerun on existing valid tick0 with unavailable order-flow must preserve prior valid forecast
    ok_force, _, _ = engine_mod.sync_hourly_quant_cycle(force=True, candle=_make_coinbase_sync_candle(t0, 64900.0))
    assert ok_force is True
    session.refresh(tick0)
    assert tick0.predicted_return_1h == pytest.approx(0.25)
    assert tick0.predicted_price_1h == pytest.approx(65062.25)
    assert tick0.model_confidence == pytest.approx(0.62)
    t0_preds = session.execute(select(ModelPrediction).where(ModelPrediction.tick_id == tick0.id)).scalars().all()
    assert len(t0_preds) == 1 and t0_preds[0].predicted_price_1h == pytest.approx(65062.25)


def test_api_agent_trade_response_accepts_unavailable_forecast(monkeypatch):
    from src.api import AgentTradeResponse

    monkeypatch.setattr(workflow, "query_macro_sentiment_rag", lambda query="", allow_gemini=None: "offline")
    monkeypatch.setattr(workflow, "fetch_mcp_context", lambda limit=3: {"derivatives_regime": "Unavailable"})
    monkeypatch.setattr(workflow, "get_multi_model_consensus", lambda f: {"summary": "N/A"})
    monkeypatch.setattr(workflow, "_get_gemini_api_key", lambda: "fake-key")
    monkeypatch.setattr(workflow, "generate_with_gemini_fallback", lambda *a, **k: json.dumps({
        "trade_action": "BUY", "conviction_score": 8,
        "executive_summary": "Attempted BUY", "strategist_thesis": "Mock LLM thesis",
    }))
    state = workflow.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65200.0, "low": 64800.0, "volume": 1000.0, "taker_buy_ratio": None},
        engineered_features={"volatility_range_pct": 0.62, "order_flow_available": False, "order_flow_status": "UNAVAILABLE"},
        ml_forecast={"status": "unavailable", "reason": "missing order flow", "expected_return_pct": None, "clears_hurdle": False},
        use_llm=True,
    )
    resp = AgentTradeResponse(**state)
    assert resp.final_decision == "HOLD"
    assert resp.risk_verdict == "VETOED"
    assert resp.recommended_position_pct == 0.0
    assert resp.risk_approved is False
