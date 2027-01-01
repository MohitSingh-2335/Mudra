import os
from unittest.mock import patch
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app
from app import format_economic_result
from config import APP_VERSION, CLASSIFIER_FEATURES, FEATURED_BTC_DATA_PATH, REGRESSOR_FEATURES
from src.api import ACTIVE_MODEL_VERSION, app as fastapi_app


TEST_API_TOKEN = "synthetic-test-api-token"


@pytest.fixture(scope="session")
def client():
    old_token = os.environ.get("MUDRA_API_TOKEN")
    os.environ["MUDRA_API_TOKEN"] = TEST_API_TOKEN
    try:
        with TestClient(fastapi_app) as test_client:
            test_client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})
            yield test_client
    finally:
        if old_token is None:
            os.environ.pop("MUDRA_API_TOKEN", None)
        else:
            os.environ["MUDRA_API_TOKEN"] = old_token


@pytest.fixture(scope="session")
def sample_features_payload():
    all_features = sorted(list(set(REGRESSOR_FEATURES + CLASSIFIER_FEATURES)))
    if os.path.exists(FEATURED_BTC_DATA_PATH):
        df = pd.read_csv(FEATURED_BTC_DATA_PATH, nrows=1)
        price = float(df["close"].iloc[0])
        feats = {f: float(df[f].iloc[0]) for f in all_features if f in df.columns}
    else:
        price = 65000.0
        feats = {f: 1.0 for f in all_features}
    return {"current_price": price, "features": feats}


def test_health_check(client):
    res = client.get("/health")
    assert fastapi_app.version == APP_VERSION
    assert res.status_code == 200 and res.json()["status"] == "ok" and res.json()["model_version"] == ACTIVE_MODEL_VERSION


def test_predict_endpoint(client, sample_features_payload):
    res = client.post("/predict", json=sample_features_payload)
    assert res.status_code == 200
    data = res.json()
    assert "predicted_price" in data and "predicted_return" in data and data["model_version"] == ACTIVE_MODEL_VERSION


def test_predict_missing_feature(client):
    res = client.post("/predict", json={"current_price": 65000.0, "features": {"rsi": 50.0}})
    assert res.status_code == 400 and "Missing required feature fields" in res.json()["detail"]


def test_explain_endpoint(client, sample_features_payload):
    res = client.post("/explain", json=sample_features_payload)
    assert res.status_code == 200
    data = res.json()
    assert "base_value" in data and "top_bullish_drivers" in data and "top_bearish_drivers" in data


def test_analyze_endpoint(client, sample_features_payload):
    res = client.post("/analyze", json=sample_features_payload)
    assert res.status_code == 200
    data = res.json()
    assert "prediction" in data and "explanation" in data and "analyst_commentary" in data


def test_agent_trade_endpoint(client, monkeypatch):
    monkeypatch.setattr("src.ai.workflow.query_macro_sentiment_rag", lambda query="", allow_gemini=None: "offline context")
    monkeypatch.setattr("src.ai.workflow.fetch_mcp_context", lambda limit=3: {"derivatives_regime": "Unavailable"})
    monkeypatch.setattr("src.ai.workflow.get_multi_model_consensus", lambda f: {"summary": "N/A"})
    res = client.post("/agents/trade", json={"symbol": "BTCUSDT", "current_price": 65000.0, "market_data": {"close": 65000.0}})
    assert res.status_code == 200 and "trade_action" in res.json() and "conviction_score" in res.json()


def test_reconciliation_summary_endpoint(client):
    with patch("src.database.get_reconciliation_kpis", return_value={"total_reconciled": 5, "directional_accuracy_pct": 60.0}):
        res = client.get("/reconciliation/summary")
        assert res.status_code == 200 and res.json()["total_reconciled"] == 5 and res.json()["directional_accuracy_pct"] == 60.0


def test_portfolio_summary_endpoint(client):
    with patch("src.database.get_portfolio_kpis", return_value={"total_equity_usd": 10500.0, "realized_pnl_usd": 500.0}):
        res = client.get("/portfolio/summary?current_price=65000.0")
        assert res.status_code == 200 and res.json()["total_equity_usd"] == 10500.0 and res.json()["realized_pnl_usd"] == 500.0

    with patch("src.database.get_portfolio_kpis", return_value={"query_failed": True, "error": "Database query failed"}):
        res_err = client.get("/portfolio/summary?current_price=65000.0")
        assert res_err.status_code == 503


def test_docs_and_openapi_endpoints(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_portfolio_summary_requires_positive_current_price(client):
    assert client.get("/portfolio/summary").status_code == 422
    assert client.get("/portfolio/summary?current_price=0").status_code == 422


def test_app_generate_registered_model_forecast_respects_stale_and_m3_sma10():
    live_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-07-01", periods=40, freq="1h", tz="UTC"),
        "open": [65000.0] * 40, "high": [65200.0] * 40, "low": [64800.0] * 40,
        "close": [65000.0] * 40, "volume": [100.0] * 40,
    })

    seen_cols = {}

    class _Reg:
        def predict(self, df):
            seen_cols["reg"] = float(df["sma_10_dist_pct"].iloc[0])
            return [0.002]

    class _Clf:
        def predict_proba(self, df):
            seen_cols["clf"] = float(df["sma_10_dist_pct"].iloc[0])
            return [[0.4, 0.6]]

    spec = {"features": ["sma_10_dist_pct"], "regressor": _Reg(), "classifier": _Clf()}
    feats = {"sma_10_dist_pct": -0.02, "sma_10_true_dist_pct": 0.08}

    assert app.generate_registered_model_forecast(live_df, "lgbm_v3.0.0", spec, precomputed_features=feats, is_stale=True) is None
    res = app.generate_registered_model_forecast(live_df, "lgbm_v3.0.0", spec, precomputed_features=feats, is_stale=False)
    assert res is not None and res["direction_label"] == "UP"
    assert seen_cols["reg"] == pytest.approx(0.08) and seen_cols["clf"] == pytest.approx(0.08)


def test_format_economic_result_fee_hurdle():
    # verifies fee friction turns small directional wins into economic losses and filters sub-hurdle moves
    # 1. Traded move (+0.20% predicted UP, clears 0.14% hurdle), actual move was only +0.05%
    # gross = +0.05%, net = 0.05% - 0.14% = -0.09% -> LOSS
    row_traded = {
        "predicted_return_pct": 0.20,
        "actual_return_pct": 0.05,
        "direction_predicted": "UP",
    }
    res_traded = format_economic_result(row_traded, friction_pct=0.14)
    assert "LOSS" in res_traded
    assert "-0.09% net" in res_traded

    # 2. Sub-hurdle move (+0.05% predicted, below 0.14% hurdle), actual was +0.05% -> HELD CASH
    row_below_hurdle = {
        "predicted_return_pct": 0.05,
        "actual_return_pct": 0.05,
        "direction_predicted": "UP",
    }
    res_cash = format_economic_result(row_below_hurdle, friction_pct=0.14)
    assert res_cash == "HELD CASH (0.00%)"

    # 3. Traded winning move (+0.40% predicted UP, actual +0.70%) -> WIN (+0.56% net)
    row_win = {
        "predicted_return_pct": 0.40,
        "actual_return_pct": 0.70,
        "direction_predicted": "UP",
    }
    res_win = format_economic_result(row_win, friction_pct=0.14)
    assert "WIN" in res_win
    assert "+0.56% net" in res_win


def test_summarize_telemetry_breakdown_aggregates_cleanly():
    empty_res = app._summarize_telemetry_breakdown([])
    assert empty_res["total_calls"] == 0 and empty_res["success_rate_pct"] is None
    rows = [
        {"Service": "gemini_api", "Endpoint": "postmortem", "Status": 200, "Calls": 3, "Avg ms": 200.0},
        {"Service": "gemini_api", "Endpoint": "rag_embed", "Status": 429, "Calls": 1, "Avg ms": 100.0},
    ]
    res = app._summarize_telemetry_breakdown(rows)
    assert res["total_calls"] == 4 and res["success_rate_pct"] == 75.0 and res["avg_latency_ms"] == 175.0


def test_fetch_cached_rag_proof_surfaces_errors_honestly(monkeypatch):
    app.fetch_cached_rag_proof.clear()
    monkeypatch.setattr(app, "get_rag_agent", lambda allow_gemini=None: (_ for _ in ()).throw(RuntimeError("Chroma index corrupted")))
    err_res = app.fetch_cached_rag_proof("test query", n_results=3)
    assert err_res["available"] is False
    assert err_res["error"] == "Local RAG memory store unavailable."

    class _FakeCol:
        def count(self):
            return 10

        def get(self, include=None):
            return {"ids": ["taker_ratio", "neon_pred_1", "reconciled_tick_2"]}

    class _FakeAgent:
        local_collection = _FakeCol()
        collection = _FakeCol()
        embedding_mode = "local_minilm"
        last_error = None
        last_neon_error = None

    app.fetch_cached_rag_proof.clear()
    monkeypatch.setattr(app, "get_rag_agent", lambda allow_gemini=None: _FakeAgent())
    monkeypatch.setattr(app, "query_similar_error_memories", lambda q, n_results=3, allow_gemini=None: [{"document": "sample outcome"}])
    ok_res = app.fetch_cached_rag_proof("test query", n_results=3)
    assert ok_res["available"] is True and ok_res["neon_docs"] == 2 and ok_res["rule_docs"] == 8 and ok_res["embedding_mode"] == "local_minilm"


def test_app_generate_registered_model_forecast_asymmetric_schemas():
    # Verify asymmetric regressor vs classifier manifest schemas route to respective models cleanly.
    live_df = pd.DataFrame({
        "timestamp": pd.date_range("2026-07-01", periods=40, freq="1h", tz="UTC"),
        "open": [65000.0] * 40, "high": [65200.0] * 40, "low": [64800.0] * 40, "close": [65000.0] * 40, "volume": [100.0] * 40,
    })

    class _SymReg:
        def predict(self, df):
            assert list(df.columns) == ["f_reg"]
            return [0.002]

    class _SymClf:
        def predict_proba(self, df):
            assert list(df.columns) == ["f_clf"]
            return [[0.3, 0.7]]

    asym_spec = {"features": ["f_clf"], "manifest_data": {"classifier_features": ["f_clf"], "regressor_features": ["f_reg"]}, "regressor": _SymReg(), "classifier": _SymClf()}
    asym_res = app.generate_registered_model_forecast(live_df, "xgb_v4.0.0", asym_spec, precomputed_features={"f_clf": 1.0, "f_reg": 2.0}, is_stale=False)
    assert asym_res is not None and asym_res["direction_label"] == "UP" and asym_res["prob_up"] == pytest.approx(70.0)


def test_compute_live_portfolio_kpis_alpha_and_mark_to_market():
    # Cash-preservation case when BTC drops relative to $10,000 initial baseline
    cash_only = {
        "cash_balance": 10000.0, "btc_balance": 0.0, "total_equity_usd": 10000.0,
        "benchmark_btc_equity": 6209.09, "current_btc_price": 52000.0,
        "realized_pnl_usd": 0.0, "total_trades": 0,
    }
    k1 = app._compute_live_portfolio_kpis(cash_only, current_price=52000.0)
    assert k1["total_equity"] == pytest.approx(10000.0)
    assert k1["bench_eq"] == pytest.approx(6209.09)
    assert k1["alpha_usd"] == pytest.approx(3790.91)
    assert k1["alpha_pct"] == pytest.approx(61.054, abs=0.01)

    # Mark-to-market scaling when holding BTC and live price moves after cached DB read
    active_pos = {
        "cash_balance": 5000.0, "btc_balance": 0.1, "total_equity_usd": 10000.0,
        "benchmark_btc_equity": 10000.0, "current_btc_price": 50000.0,
        "realized_pnl_usd": 125.0, "total_trades": 4,
    }
    k2 = app._compute_live_portfolio_kpis(active_pos, current_price=55000.0)
    assert k2["btc_val"] == pytest.approx(5500.0)
    assert k2["total_equity"] == pytest.approx(10500.0)
    assert k2["bench_eq"] == pytest.approx(11000.0)
    assert k2["alpha_usd"] == pytest.approx(-500.0)
    assert k2["total_trades"] == 4


def test_render_postmortem_html_table_wraps_full_diagnosis(monkeypatch):
    rendered = []
    monkeypatch.setattr(app.st, "markdown", lambda body, **kw: rendered.append((body, kw)))
    long_diag = (
        "The model relied on taker_buy_ratio ($59,643.84 -> $60,026.04) while failing to weight the "
        "-381.41 Price Change and return_mean_6h that signaled sustained selling pressure across multiple candles."
    )
    app.render_postmortem_html_table([{
        "Model": "xgb_onnx_v1.0.0",
        "Root Cause": "MOMENTUM_UNDERESTIMATED",
        "Top TreeSHAP Drivers": "taker_buy_ratio (+0.120), Price Change (-0.085)",
        "Gemini Diagnosis": long_diag + " <script>alert(1)</script>",
    }])
    assert len(rendered) == 1
    body, kw = rendered[0]
    assert kw.get("unsafe_allow_html") is True
    assert "white-space: normal !important" in body
    assert "word-wrap: break-word !important" in body
    assert "&#36;59,643.84 -&gt; &#36;60,026.04" in body
    assert "sustained selling pressure across multiple candles." in body
    assert "<script>" not in body and "&lt;script&gt;" in body


def test_benchmark_loaders_charts_and_consensus_cache(monkeypatch):
    from src.ai.workflow import get_multi_model_consensus

    app.load_benchmark_leaderboard.clear()
    rows, gates = app.load_benchmark_leaderboard()
    names = [r["Model"] for r in rows]
    assert "Naive Persistence" in names
    assert "Majority Class (Always-DOWN)" in names
    assert any("Model 1" in n for n in names)
    assert any("Chronos-2" in n for n in names)
    m1_row = next(r for r in rows if "Model 1" in r["Model"])
    assert "39 Clf / 26 Reg" in m1_row["Schema"]
    assert gates

    assert app.create_benchmark_bar_chart(rows, mode="accuracy").data
    assert app.create_benchmark_bar_chart(rows, mode="zero_shot_rmse").data
    assert app.create_shap_bar_chart(app.load_shap_importance(), target="classifier").data
    assert app.create_shap_bar_chart(app.load_shap_importance(), target="regressor").data
    assert app.create_backtest_sweep_chart(app.load_backtest_comparison()).data
    assert app.create_walk_forward_chart(app.load_walk_forward_results()).data
    assert app._escape_md_dollars("$100 vs $200") == r"\$100 vs \$200"

    # Cached registered_models must bypass disk loader completely.
    monkeypatch.setattr("src.model_loader.get_registered_models", lambda: (_ for _ in ()).throw(AssertionError("should not reload from disk")))

    class _FakeClf:
        def predict_proba(self, df):
            return [[0.3, 0.7]]

    cached = {"xgb_v9.0.0": {"features": ["rsi"], "classifier": _FakeClf()}}
    mc = get_multi_model_consensus({"rsi": 55.0}, registered_models=cached)
    assert mc["up_count"] == 1 and mc["total"] == 1


