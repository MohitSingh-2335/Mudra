import ast
import importlib
from pathlib import Path
import socket
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

import src.ai.llm as ai_llm
import src.ai.rag as ai_rag
import src.api as api_mod
from config import CLASSIFIER_FEATURES, REGRESSOR_FEATURES

SYNTHETIC_TOKEN = "synthetic-bearer-token-for-tests-only"


@pytest.fixture(autouse=True)
def _isolate_env_and_network(monkeypatch):
    real_connect = socket.socket.connect
    real_socketpair = socket.socketpair

    def _blocked(*args, **kwargs):
        raise AssertionError("External network call blocked in access boundary tests.")

    def _safe_socketpair(*args, **kwargs):
        # Allow Windows asyncio ProactorEventLoop self-pipe while blocking all other socket connects
        monkeypatch.setattr(socket.socket, "connect", real_connect)
        try:
            return real_socketpair(*args, **kwargs)
        finally:
            monkeypatch.setattr(socket.socket, "connect", _blocked)

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "socketpair", _safe_socketpair)
    monkeypatch.setattr(requests, "get", _blocked)
    monkeypatch.setattr(requests, "post", _blocked)
    for var in ("DATABASE_URL", "POSTGRES_URL", "NEON_DATABASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _sample_payload(use_llm=None):
    feats = {f: 1.0 for f in sorted(set(REGRESSOR_FEATURES + CLASSIFIER_FEATURES))}
    body = {"current_price": 65000.0, "features": feats}
    if use_llm is not None:
        body["use_llm"] = use_llm
    return body


def _sample_agent_state():
    return {
        "symbol": "BTCUSDT",
        "current_price": 65000.0,
        "trade_action": "HOLD",
        "conviction_score": 4,
        "executive_summary": "Deterministic hold.",
        "strategist_thesis": "Deterministic rule signal.",
        "risk_approved": True,
        "veto_reason": None,
        "recommended_position_pct": 0.0,
        "stop_loss_price": None,
        "take_profit_price": None,
        "risk_critic_critique": "Capital preservation.",
        "circuit_breaker_active": True,
        "tools_called": [],
        "rag_context": "offline",
        "timestamp": "2026-12-30T00:00:00+00:00",
        "final_decision": "HOLD",
        "risk_verdict": "APPROVED",
    }


def _protected_calls(payload):
    return [
        ("POST", "/predict", {"json": payload}),
        ("POST", "/explain", {"json": payload}),
        ("POST", "/analyze", {"json": payload}),
        ("POST", "/agents/trade", {"json": {"symbol": "BTCUSDT", "current_price": 65000.0}}),
        ("GET", "/reconciliation/summary", {}),
        ("GET", "/portfolio/summary?current_price=65000.0", {}),
    ]


def test_health_public_and_openapi_does_not_leak_token(monkeypatch):
    monkeypatch.setenv("MUDRA_API_TOKEN", SYNTHETIC_TOKEN)
    client = TestClient(api_mod.app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert SYNTHETIC_TOKEN not in res.text

    schema_res = client.get("/openapi.json")
    assert schema_res.status_code == 200
    assert SYNTHETIC_TOKEN not in schema_res.text


def test_missing_server_token_fails_closed_before_side_effects(monkeypatch):
    monkeypatch.delenv("MUDRA_API_TOKEN", raising=False)
    trade_spy = MagicMock(side_effect=AssertionError("Must not run without auth config"))
    monkeypatch.setattr(api_mod, "run_trading_graph", trade_spy)
    monkeypatch.setattr("src.database.get_reconciliation_kpis", trade_spy)
    monkeypatch.setattr("src.database.get_portfolio_kpis", trade_spy)
    client = TestClient(api_mod.app)

    assert client.get("/health").status_code == 200
    for method, path, kwargs in _protected_calls(_sample_payload()):
        res = client.request(method, path, headers={"Authorization": f"Bearer {SYNTHETIC_TOKEN}"}, **kwargs)
        assert res.status_code == 503
        assert SYNTHETIC_TOKEN not in res.text
    trade_spy.assert_not_called()


def test_protected_endpoints_reject_missing_wrong_and_query_tokens_without_side_effects(monkeypatch):
    monkeypatch.setenv("MUDRA_API_TOKEN", SYNTHETIC_TOKEN)
    pred_spy = MagicMock(side_effect=AssertionError("Must not run before auth"))
    explain_spy = MagicMock(side_effect=AssertionError("Must not run before auth"))
    comm_spy = MagicMock(side_effect=AssertionError("Must not run before auth"))
    trade_spy = MagicMock(side_effect=AssertionError("Must not run before auth"))
    db_spy = MagicMock(side_effect=AssertionError("Must not query DB before auth"))

    monkeypatch.setattr(api_mod, "predict_with_validation", pred_spy)
    monkeypatch.setattr(api_mod, "explain_single_prediction", explain_spy)
    monkeypatch.setattr(api_mod, "generate_market_commentary", comm_spy)
    monkeypatch.setattr(api_mod, "run_trading_graph", trade_spy)
    monkeypatch.setattr("src.database.get_reconciliation_kpis", db_spy)
    monkeypatch.setattr("src.database.get_portfolio_kpis", db_spy)
    client = TestClient(api_mod.app)

    for method, path, kwargs in _protected_calls(_sample_payload()):
        assert client.request(method, path, **kwargs).status_code == 401
        assert client.request(method, path, headers={"Authorization": "Bearer wrong-token"}, **kwargs).status_code == 401
        assert client.request(method, path, headers={"Authorization": f"Basic {SYNTHETIC_TOKEN}"}, **kwargs).status_code == 401
        sep = "&" if "?" in path else "?"
        assert client.request(method, f"{path}{sep}token={SYNTHETIC_TOKEN}", **kwargs).status_code == 401

    pred_spy.assert_not_called()
    explain_spy.assert_not_called()
    comm_spy.assert_not_called()
    trade_spy.assert_not_called()
    db_spy.assert_not_called()


def test_authenticated_requests_succeed_and_default_to_deterministic_llm(monkeypatch):
    monkeypatch.setenv("MUDRA_API_TOKEN", SYNTHETIC_TOKEN)
    api_mod.models["regressor"] = MagicMock()
    api_mod.models["classifier"] = MagicMock()
    api_mod.models["explainer"] = MagicMock()

    monkeypatch.setattr(api_mod, "predict_with_validation", lambda m, df, model_type="regressor": np.array([0.001]) if model_type == "regressor" else np.array([1]))
    monkeypatch.setattr(api_mod, "explain_single_prediction", lambda *a, **k: (0.0, [{"feature": "rsi", "shap": 0.1, "value": 55.0}], [], None))

    seen_commentary_flags = []
    def _fake_commentary(**kwargs):
        seen_commentary_flags.append(kwargs.get("use_llm"))
        return ai_llm._generate_fallback_report(kwargs["pred_price"], kwargs["pred_return"], kwargs["pred_move_text"])

    seen_trade_flags = []
    def _fake_trade(**kwargs):
        seen_trade_flags.append(kwargs.get("use_llm"))
        return _sample_agent_state()

    monkeypatch.setattr(api_mod, "generate_market_commentary", _fake_commentary)
    monkeypatch.setattr(api_mod, "run_trading_graph", _fake_trade)
    monkeypatch.setattr("src.database.get_reconciliation_kpis", lambda lookback_hours=168, model_version=None: {"total_reconciled": 3, "directional_accuracy_pct": 66.7})
    monkeypatch.setattr("src.database.get_portfolio_kpis", lambda current_price: {"total_equity_usd": 10000.0})

    headers = {"Authorization": f"Bearer {SYNTHETIC_TOKEN}"}
    client = TestClient(api_mod.app)

    assert client.post("/predict", json=_sample_payload(), headers=headers).status_code == 200
    assert client.post("/explain", json=_sample_payload(), headers=headers).status_code == 200
    assert client.post("/analyze", json=_sample_payload(), headers=headers).status_code == 200
    assert client.post("/analyze", json=_sample_payload(use_llm=True), headers=headers).status_code == 200
    assert seen_commentary_flags == [False, True]

    assert client.post("/agents/trade", json={"symbol": "BTCUSDT", "current_price": 65000.0}, headers=headers).status_code == 200
    assert client.post("/agents/trade", json={"symbol": "BTCUSDT", "current_price": 65000.0, "use_llm": True}, headers=headers).status_code == 200
    assert seen_trade_flags == [False, True]

    assert client.get("/reconciliation/summary?lookback_hours=24", headers=headers).status_code == 200
    assert client.get("/reconciliation/summary?lookback_hours=0", headers=headers).status_code == 422
    assert client.get("/reconciliation/summary?lookback_hours=99999", headers=headers).status_code == 422
    assert client.get("/portfolio/summary?current_price=65000.0", headers=headers).status_code == 200


def test_cors_blocks_unauthorized_origins_by_default_and_allows_explicit_only(monkeypatch):
    monkeypatch.delenv("MUDRA_CORS_ALLOWED_ORIGINS", raising=False)
    assert api_mod._parse_allowed_origins() == []

    monkeypatch.setenv("MUDRA_CORS_ALLOWED_ORIGINS", "*, https://trusted.example.com/, http://localhost:8501, ftp://bad.example")
    assert api_mod._parse_allowed_origins() == ["https://trusted.example.com", "http://localhost:8501"]

    monkeypatch.delenv("MUDRA_CORS_ALLOWED_ORIGINS", raising=False)
    importlib.reload(api_mod)
    default_client = TestClient(api_mod.app)
    res_evil = default_client.options(
        "/health",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in res_evil.headers
    assert res_evil.headers.get("access-control-allow-credentials") != "true"

    monkeypatch.setenv("MUDRA_CORS_ALLOWED_ORIGINS", "https://trusted.example.com")
    importlib.reload(api_mod)
    allowed_client = TestClient(api_mod.app)
    res_ok = allowed_client.options(
        "/health",
        headers={"Origin": "https://trusted.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert res_ok.headers.get("access-control-allow-origin") == "https://trusted.example.com"
    assert res_ok.headers.get("access-control-allow-credentials") != "true"

    res_other = allowed_client.options(
        "/health",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in res_other.headers

    monkeypatch.delenv("MUDRA_CORS_ALLOWED_ORIGINS", raising=False)
    importlib.reload(api_mod)


def test_error_responses_do_not_leak_sensitive_exception_details(monkeypatch):
    monkeypatch.setenv("MUDRA_API_TOKEN", SYNTHETIC_TOKEN)
    secret_msg = "postgresql://user:supersecret@ep-fake.neon.tech/db AIzaSyntheticKey C:\\private\\secrets.toml"
    monkeypatch.setattr(api_mod, "run_trading_graph", MagicMock(side_effect=RuntimeError(secret_msg)))
    monkeypatch.setattr("src.database.get_portfolio_kpis", lambda current_price: {"query_failed": True, "error": secret_msg})
    monkeypatch.setattr("src.database.get_reconciliation_kpis", MagicMock(side_effect=RuntimeError(secret_msg)))

    headers = {"Authorization": f"Bearer {SYNTHETIC_TOKEN}"}
    client = TestClient(api_mod.app)

    r_trade = client.post("/agents/trade", json={"symbol": "BTCUSDT", "current_price": 65000.0}, headers=headers)
    assert r_trade.status_code == 500
    assert "supersecret" not in r_trade.text and "AIzaSyntheticKey" not in r_trade.text and "secrets.toml" not in r_trade.text

    r_port = client.get("/portfolio/summary?current_price=65000.0", headers=headers)
    assert r_port.status_code == 503
    assert "supersecret" not in r_port.text and "AIzaSyntheticKey" not in r_port.text

    r_rec = client.get("/reconciliation/summary", headers=headers)
    assert r_rec.status_code == 500
    assert "supersecret" not in r_rec.text


def test_public_streamlit_disables_privileged_actions_and_keyed_gemini_rag(monkeypatch):
    app_src = Path(__file__).resolve().parent.parent.joinpath("app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_src)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "sync_hourly_quant_cycle" not in imported_names
    assert "run_trading_graph" not in imported_names
    assert "st.cache_data.clear()" not in app_src
    for forbidden_label in (
        "Run Hourly Ingestion & Prediction",
        "Refresh Live Telemetry",
        "Reload Ground Truth Data",
        "Run Live Multi-Agent Deliberation Now",
    ):
        assert forbidden_label not in app_src

    # Verify generate_market_commentary skips Gemini when use_llm=False
    gen_spy = MagicMock(side_effect=AssertionError("Gemini must not be invoked when use_llm=False"))
    monkeypatch.setattr(ai_llm, "_get_gemini_api_key", lambda: "synthetic-key")
    monkeypatch.setattr(ai_llm, "generate_with_gemini_fallback", gen_spy)
    rep = ai_llm.generate_market_commentary(65000.0, 65050.0, 0.0008, "Upward", [], [], use_llm=False)
    assert rep.trade_thesis == "NEUTRAL"
    gen_spy.assert_not_called()

    # Verify RAG refuses keyed Gemini embeddings when allow_gemini_embeddings=False
    monkeypatch.setattr(ai_rag, "_is_test_blocked", lambda: False)
    rag = ai_rag.MarketKnowledgeRAG.__new__(ai_rag.MarketKnowledgeRAG)
    rag.has_chroma = True
    rag.client = object()
    rag.gemini_cooldown_until = 0.0
    rag._allow_gemini = False
    assert rag._can_try_gemini() is False
    assert rag._can_try_gemini(allow_gemini=False) is False

    # Verify fetch_cached_rag_proof enforces allow_gemini=False and sanitizes exception output
    import app as mudra_app
    seen_rag_flags = []
    class _FakeCol:
        def count(self):
            return 2
        def get(self, include=None):
            return {"ids": ["rule_1", "neon_pred_1"]}
    class _FakeRag:
        local_collection = _FakeCol()
        collection = _FakeCol()
        embedding_mode = "local_minilm"
        last_neon_error = "postgresql://secret@neon.tech"
        last_error = None
    monkeypatch.setattr(mudra_app, "get_rag_agent", lambda allow_gemini=None: (seen_rag_flags.append(("agent", allow_gemini)), _FakeRag())[1])
    monkeypatch.setattr(mudra_app, "query_similar_error_memories", lambda q, n_results=3, allow_gemini=None: (seen_rag_flags.append(("query", allow_gemini)), [])[1])
    proof = mudra_app.fetch_cached_rag_proof.__wrapped__("BTCUSDT sideways chop", n_results=2)
    assert proof["available"] is True
    assert proof["neon_error"] is True
    assert "secret@neon.tech" not in str(proof)
    assert seen_rag_flags == [("agent", False), ("query", False)]

    monkeypatch.setattr(mudra_app, "get_rag_agent", MagicMock(side_effect=RuntimeError("C:\\private\\secrets.toml leak")))
    err_proof = mudra_app.fetch_cached_rag_proof.__wrapped__("BTCUSDT sideways chop", n_results=2)
    assert err_proof["available"] is False
    assert "secrets.toml" not in err_proof["error"]


def test_known_example_placeholder_token_cannot_authenticate(monkeypatch):
    env_example = Path(__file__).resolve().parent.parent.joinpath(".env.example").read_text(encoding="utf-8")
    assert "\nMUDRA_API_TOKEN=\n" in env_example
    placeholder = "replace_with_long_random_bearer_token"

    monkeypatch.setenv("MUDRA_API_TOKEN", placeholder)
    client = TestClient(api_mod.app)
    res_503 = client.get("/reconciliation/summary", headers={"Authorization": f"Bearer {placeholder}"})
    assert res_503.status_code == 503

    monkeypatch.setenv("MUDRA_API_TOKEN", SYNTHETIC_TOKEN)
    res_401 = client.get("/reconciliation/summary", headers={"Authorization": f"Bearer {placeholder}"})
    assert res_401.status_code == 401


def test_rag_per_call_permission_independent_of_init_order_and_local_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(ai_rag, "_is_test_blocked", lambda: False)
    monkeypatch.setattr(ai_llm, "_get_gemini_api_key", lambda: "synthetic-gemini-key")
    monkeypatch.setattr(ai_rag.LocalMiniLMEmbedding, "_get_local_minilm", lambda self: (lambda texts: [[0.1] * 384 for _ in texts]))
    monkeypatch.setattr(
        ai_rag, "_fetch_neon_rag_records",
        lambda limit=150: (["neon_pred_1"], ["Model: m1 | Pred: UP | Actual: UP | Correct: True | Notes: ok"], [{"type": "episodic_outcome"}]),
    )
    embed_spy = MagicMock(side_effect=lambda texts, **kw: [[0.2] * kw.get("output_dimensionality", 768) for _ in texts])
    monkeypatch.setattr(ai_llm, "embed_texts", embed_spy)

    # A & D: Public initializes singleton first (cold-start hydration + retrieval = 0 Gemini calls), then Trusted uses Gemini
    rag_a = ai_rag.MarketKnowledgeRAG(db_path=str(tmp_path / "chroma_a"), allow_gemini_embeddings=True)
    monkeypatch.setattr(ai_rag, "_rag_instance", rag_a)
    rag_a.hydrate_from_neon(allow_gemini=False)
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=False)
    assert embed_spy.call_count == 0
    ai_rag.get_rag_agent(allow_gemini=True).hydrate_from_neon(allow_gemini=True)
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=True)
    assert embed_spy.call_count >= 1
    rag_a.close()

    # B: Trusted initializes singleton first, then Public stays strictly local with 0 new Gemini calls
    embed_spy.reset_mock()
    rag_b = ai_rag.MarketKnowledgeRAG(db_path=str(tmp_path / "chroma_b"), allow_gemini_embeddings=True)
    monkeypatch.setattr(ai_rag, "_rag_instance", rag_b)
    rag_b.hydrate_from_neon(allow_gemini=True)
    trusted_calls = embed_spy.call_count
    assert trusted_calls >= 1
    assert ai_rag.get_rag_collection(allow_gemini=False) is rag_b.local_collection
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=False)
    assert embed_spy.call_count == trusted_calls

    # C: Public local_collection unavailable or query failure never falls back to Gemini or leaks raw path
    import app as mudra_app
    embed_spy.reset_mock()
    monkeypatch.setattr(mudra_app, "get_rag_agent", lambda allow_gemini=None: rag_b)
    orig_local = rag_b.local_collection
    rag_b.local_collection = None
    unavail = mudra_app.fetch_cached_rag_proof.__wrapped__("ok", n_results=1)
    assert unavail["available"] is False and embed_spy.call_count == 0
    rag_b.local_collection = orig_local

    orig_query = orig_local.query
    monkeypatch.setattr(orig_local, "query", MagicMock(side_effect=RuntimeError("disk corrupt C:\\private\\db")))
    fail_res = mudra_app.fetch_cached_rag_proof.__wrapped__("ok", n_results=1)
    assert fail_res["available"] is False and "private" not in fail_res["error"] and embed_spy.call_count == 0
    monkeypatch.setattr(orig_local, "query", orig_query)
    rag_b.close()


def test_deterministic_trading_graph_never_calls_gemini_llm_or_embeddings(monkeypatch, tmp_path):
    import src.ai.workflow as wf

    monkeypatch.setattr(ai_rag, "_is_test_blocked", lambda: False)
    monkeypatch.setattr(ai_llm, "_get_gemini_api_key", lambda: "synthetic-gemini-key")
    monkeypatch.setattr(wf, "_get_gemini_api_key", lambda: "synthetic-gemini-key")
    monkeypatch.setattr(ai_rag.LocalMiniLMEmbedding, "_get_local_minilm", lambda self: (lambda texts: [[0.1] * 384 for _ in texts]))
    monkeypatch.setattr(ai_rag, "_fetch_neon_rag_records", lambda limit=150: (["neon_pred_9"], ["Sample outcome memory"], [{"type": "episodic_outcome"}]))

    gen_spy = MagicMock(return_value='{"trade_action":"HOLD","conviction_score":5,"executive_summary":"ok","strategist_thesis":"llm"}')
    embed_spy = MagicMock(side_effect=lambda texts, **kw: [[0.2] * kw.get("output_dimensionality", 768) for _ in texts])
    monkeypatch.setattr(wf, "generate_with_gemini_fallback", gen_spy)
    monkeypatch.setattr(ai_llm, "embed_texts", embed_spy)
    monkeypatch.setattr(wf, "fetch_mcp_context", lambda limit=3: {"derivatives_regime": "Unavailable"})
    monkeypatch.setattr(wf, "get_multi_model_consensus", lambda f: {"summary": "N/A"})

    rag = ai_rag.MarketKnowledgeRAG(db_path=str(tmp_path / "chroma_wf"), allow_gemini_embeddings=True)
    monkeypatch.setattr(ai_rag, "_rag_instance", rag)

    bullish_fc = {
        "expected_return_pct": 0.35, "predicted_dollar_move": 227.5, "clears_hurdle": True,
        "direction": "UP", "direction_badge": "BULLISH", "direction_probability_up": 68.0, "status": "success",
    }
    det_res = wf.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": 0.62},
        engineered_features={"volatility_range_pct": 1.2, "taker_buy_ratio": 0.62},
        ml_forecast=bullish_fc, use_llm=False,
    )
    assert det_res["final_decision"] == "BUY" and det_res["risk_approved"] is True
    assert gen_spy.call_count == 0
    assert embed_spy.call_count == 0

    llm_res = wf.run_trading_graph(
        symbol="BTCUSDT", current_price=65000.0,
        market_data={"close": 65000.0, "high": 65500.0, "low": 64700.0, "volume": 1000.0, "taker_buy_ratio": 0.62},
        engineered_features={"volatility_range_pct": 1.2, "taker_buy_ratio": 0.62},
        ml_forecast=bullish_fc, use_llm=True,
    )
    assert llm_res["final_decision"] == "HOLD"
    assert gen_spy.call_count == 1
    assert embed_spy.call_count >= 1
    rag.close()
