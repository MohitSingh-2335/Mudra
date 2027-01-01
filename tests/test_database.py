import hashlib
import logging
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from config import ACTIVE_MODEL_VERSION
from src.database import (
    CANONICAL_TABLE_COLUMNS,
    Base,
    HourlyPostmortem,
    MarketTick,
    ModelPrediction,
    ModelRegistry,
    get_api_telemetry_summary,
    get_model_reconciled_counts,
    get_portfolio_kpis,
    init_db,
)
from src.engine import execute_paper_order, get_portfolio_summary, reconcile_pending_ticks
from scripts.migrate_db import BASELINE_MODEL_SPEC, run_migration


@pytest.fixture
def in_memory_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    init_db(engine)
    session = sessionmaker(bind=engine)()
    yield session, engine
    session.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_table_creation_and_inspection(in_memory_db):
    tables = inspect(in_memory_db[1]).get_table_names()
    for expected_table in CANONICAL_TABLE_COLUMNS.keys():
        assert expected_table in tables


def test_market_tick_lifecycle_and_dict(in_memory_db):
    session = in_memory_db[0]
    tick = MarketTick(
        timestamp=datetime.now(timezone.utc), open=50000.0, high=51000.0, low=49500.0, close=50500.0, volume=1200.5,
        model_version="xgb_v1",
        predicted_return_1h=0.015, predicted_price_1h=51257.5, model_confidence=0.72,
        features={"rsi": 55.4},
    )
    session.add(tick)
    session.commit()

    saved = session.query(MarketTick).filter_by(id=tick.id).first()
    assert saved.close == 50500.0 and saved.to_dict()["close"] == 50500.0 and saved.features["rsi"] == 55.4


def test_reconciliation_math_and_accurate_tagging(in_memory_db):
    session = in_memory_db[0]
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60500.0, low=59500.0, close=60000.0, volume=100.0, model_version="xgb_v1", predicted_return_1h=0.01, predicted_price_1h=60600.0)
    tick1 = MarketTick(timestamp=t0 + timedelta(hours=1), open=60000.0, high=60700.0, low=59900.0, close=60550.0, volume=120.0, model_version="xgb_v1")
    session.add_all([tick0, tick1])
    session.commit()

    reconciled = reconcile_pending_ticks(session, tick1)
    assert len(reconciled) == 1
    r = reconciled[0]
    assert r.direction_correct is True and r.error_attribution_tag == "ACCURATE"
    assert r.absolute_error_usd == pytest.approx(50.0)
    assert r.residual_error == pytest.approx(-0.083333, abs=1e-4)


def test_reconciliation_sideways_drift_tagging(in_memory_db):
    session = in_memory_db[0]
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60100.0, low=59900.0, close=60000.0, volume=100.0, predicted_return_1h=0.0008, predicted_price_1h=60048.0, model_version="xgb_v1")
    tick1 = MarketTick(timestamp=t0 + timedelta(hours=1), open=60000.0, high=60050.0, low=59920.0, close=59960.0, volume=110.0, model_version="xgb_v1")
    session.add_all([tick0, tick1])
    session.commit()

    reconciled = reconcile_pending_ticks(session, tick1)
    assert len(reconciled) == 1 and reconciled[0].direction_correct is False and reconciled[0].error_attribution_tag == "SIDEWAYS_DRIFT"


def test_reconciliation_black_swan_outlier(in_memory_db):
    session = in_memory_db[0]
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60500.0, low=59500.0, close=60000.0, volume=100.0, predicted_return_1h=0.002, predicted_price_1h=60120.0, model_version="xgb_v1")
    tick1 = MarketTick(timestamp=t0 + timedelta(hours=1), open=60000.0, high=63500.0, low=59800.0, close=63000.0, volume=500.0, model_version="xgb_v1")
    session.add_all([tick0, tick1])
    session.commit()

    reconciled = reconcile_pending_ticks(session, tick1)
    assert len(reconciled) == 1 and reconciled[0].is_black_swan is True and reconciled[0].error_attribution_tag == "BLACK_SWAN_OUTLIER"


def test_reconciliation_one_hour_horizon_alignment(in_memory_db):
    session = in_memory_db[0]
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60100.0, low=59900.0, close=60000.0, volume=10.0, predicted_price_1h=60200.0, predicted_return_1h=0.0033)
    tick3 = MarketTick(timestamp=t0 + timedelta(hours=3), open=60500.0, high=60600.0, low=60400.0, close=60500.0, volume=10.0)
    session.add_all([tick0, tick3])
    session.commit()

    assert len(reconcile_pending_ticks(session, tick3)) == 0
    session.add(MarketTick(timestamp=t0 + timedelta(hours=1), open=60100.0, high=60250.0, low=60000.0, close=60200.0, volume=10.0))
    session.commit()

    reconciled_after = reconcile_pending_ticks(session, tick3)
    assert len(reconciled_after) == 1 and reconciled_after[0].actual_price_at_t_plus_1 == pytest.approx(60200.0)


def test_paper_portfolio_full_lifecycle(in_memory_db):
    session = in_memory_db[0]
    b_order = execute_paper_order(session, "BUY", 60000.0, kelly_fraction=0.10)
    assert b_order.action == "BUY" and b_order.btc_amount > 0.0

    s_order = execute_paper_order(session, "SELL", 63000.0)
    assert s_order.action == "SELL" and s_order.btc_balance == pytest.approx(0.0, abs=1e-8) and s_order.realized_pnl_usd > 0.0

    summary = get_portfolio_summary(session, current_price=63000.0)
    assert summary["total_trades"] == 2 and summary["realized_pnl_usd"] == pytest.approx(s_order.realized_pnl_usd, abs=1e-2)


def test_migrate_db_defaults_to_dry_run(in_memory_db):
    plan = run_migration(target_engine=in_memory_db[1], execute=False)
    assert plan["mode"] == "DRY_RUN" and plan["writes_executed"] is False and "market_ticks" in plan["existing_tables"]


def test_migrate_db_seed_hashes():
    expected_reg_sha = "b44fba18cf2c7b51e3297e83a946d869392803a267e951a5e85ea052c63eb854"
    expected_clf_sha = "df139c1018ed5025b1444d6597c3d98b4d7c377a898487268d18e58d253ae684"

    assert BASELINE_MODEL_SPEC["regressor_sha256"] == expected_reg_sha and BASELINE_MODEL_SPEC["classifier_sha256"] == expected_clf_sha
    reg_path, clf_path = Path(BASELINE_MODEL_SPEC["regressor_artifact_path"]), Path(BASELINE_MODEL_SPEC["classifier_artifact_path"])
    if reg_path.exists():
        assert hashlib.sha256(reg_path.read_bytes()).hexdigest() == expected_reg_sha
    if clf_path.exists():
        assert hashlib.sha256(clf_path.read_bytes()).hexdigest() == expected_clf_sha


def test_direction_and_return_independence(in_memory_db):
    # verifies classifier direction and regressor return can diverge freely
    session = in_memory_db[0]
    tick = MarketTick(
        timestamp=datetime.now(timezone.utc), open=65000.0, high=65500.0, low=64800.0, close=65100.0,
        volume=100.0, model_version="xgb_candidate_v2.0.0",
    )
    session.add(tick)
    session.flush()

    pred = ModelPrediction(
        tick_id=tick.id,
        model_version="xgb_candidate_v2.0.0",
        run_mode="SHADOW",
        is_primary=False,
        feature_schema_version="v2_36stationary",
        predicted_return_pct=-0.045,
        predicted_price_1h=65070.0,
        direction_predicted="UP",
        direction_prob_up=0.523,
        clears_hurdle=False,
        diagnosis_summary="Classifier bullish but expected move sub-hurdle.",
    )
    session.add(pred)
    session.commit()

    saved = session.query(ModelPrediction).filter_by(tick_id=tick.id).first()
    assert saved is not None
    assert saved.direction_predicted == "UP"
    assert saved.predicted_return_pct == -0.045
    assert saved.diagnosis_summary == "Classifier bullish but expected move sub-hurdle."


def test_hourly_postmortem_lifecycle(in_memory_db):
    # verifies hourly postmortem table persistence and retrieval
    session = in_memory_db[0]
    tick = MarketTick(
        timestamp=datetime.now(timezone.utc), open=65000.0, high=65500.0, low=64800.0, close=65100.0,
        volume=100.0, model_version="xgb_onnx_v1.0.0",
    )
    session.add(tick)
    session.flush()

    pm = HourlyPostmortem(
        tick_id=tick.id,
        news_headlines=["Bitcoin holds support amid calm derivatives funding."],
        feature_snapshot={"close": 65100.0, "volatility_range_pct": 1.05},
        gemini_full_analysis={"market_summary": "Sideways chop with neutral funding."},
        gemini_status="OK",
        error_detail=None,
        created_at=datetime.now(timezone.utc),
    )
    session.add(pm)
    session.commit()

    retrieved = session.query(HourlyPostmortem).filter_by(tick_id=tick.id).first()
    assert retrieved is not None
    assert retrieved.gemini_status == "OK"
    assert len(retrieved.news_headlines) == 1
    assert retrieved.feature_snapshot["close"] == 65100.0


def test_get_database_url_warns_on_malformed_secrets(tmp_path, monkeypatch, caplog):
    # Verify malformed TOML secrets emit a warning instead of falling back to SQLite silently.
    import src.database as src_db

    bad_secrets = tmp_path / "secrets.toml"
    bad_secrets.write_text('LANGSMITH_API_KEY = lsv2_unquoted_value\n', encoding="utf-8")

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace())
    monkeypatch.setattr(src_db, "SECRETS_FILE", bad_secrets)

    caplog.set_level(logging.WARNING, logger="mudra.database")
    db_url = src_db.get_database_url()

    assert db_url.startswith("sqlite:///")
    assert "Failed to parse secrets.toml" in caplog.text
    assert "TOMLDecodeError" in caplog.text


def test_get_reconciliation_summary_model_prediction_no_black_swan_attr(in_memory_db):
    # Verify get_reconciliation_summary handles ModelPrediction rows (which lack an is_black_swan column).
    from src.engine import get_reconciliation_summary

    session = in_memory_db[0]
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60500.0, low=59800.0, close=60000.0, volume=100.0, model_version=ACTIVE_MODEL_VERSION)
    tick1 = MarketTick(timestamp=t1, open=60000.0, high=60100.0, low=57400.0, close=57500.0, volume=200.0, model_version=ACTIVE_MODEL_VERSION)
    session.add_all([tick0, tick1])
    session.add(ModelRegistry(
        model_version="xgb_v2.0.0",
        regressor_artifact_path="artifacts/models/xgb_v2_regressor.pkl",
        regressor_sha256="a" * 64,
        classifier_artifact_path="artifacts/models/xgb_v2_classifier.pkl",
        classifier_sha256="b" * 64,
        feature_schema_version="v2_36stationary",
        target_definition="next_1h_btc_return_and_direction",
        current_status="CANDIDATE",
    ))
    session.flush()

    session.add(ModelPrediction(
        tick_id=tick0.id,
        model_version="xgb_v2.0.0",
        run_mode="SHADOW",
        is_primary=False,
        feature_schema_version="v2_36stationary",
        predicted_return_pct=0.2,
        predicted_price_1h=60120.0,
        direction_predicted="UP",
        direction_prob_up=0.58,
        clears_hurdle=True,
        outcome_tick_id=tick1.id,
        actual_price_at_t_plus_1=57500.0,
        actual_return_pct=-4.1667,
        direction_realized="DOWN",
        direction_correct=False,
        residual_error=-4.3667,
        absolute_error_usd=2620.0,
        percentage_error=4.5565,
        error_attribution_tag="BLACK_SWAN_OUTLIER",
        reconciled_at=t1,
    ))
    session.commit()

    summary = get_reconciliation_summary(session, limit=168, model_version="xgb_v2.0.0")
    assert summary["total_reconciled"] == 1
    assert summary["black_swan_count"] == 1
    assert summary["black_swans_filtered"] == 1
    assert summary["model_version"] == "xgb_v2.0.0"


def test_db_summary_helpers_and_honest_offline_defaults(in_memory_db, monkeypatch):
    from contextlib import contextmanager
    import src.database as src_db

    session = in_memory_db[0]

    @contextmanager
    def mock_get_db():
        yield session

    monkeypatch.setattr(src_db, "get_db", mock_get_db)

    # Empty api_telemetry must report None success rate instead of fake 100.0%.
    empty_tel = get_api_telemetry_summary(hours=24)
    assert empty_tel["total_calls"] == 0
    assert empty_tel["success_rate_pct"] is None

    # Seed reconciled legacy row and verify func import + max() count mapping work.
    t0 = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    tick = MarketTick(timestamp=t0, open=60000.0, high=60100.0, low=59900.0, close=60050.0, volume=10.0)
    session.add(tick)
    session.flush()
    from src.database import Reconciliation
    session.add(Reconciliation(
        timestamp=t0, tick_id=tick.id, predicted_price=60100.0, actual_price_at_t_plus_1=60050.0,
        predicted_return_pct=0.08, actual_return_pct=0.0, residual_error=-0.08,
        absolute_error_usd=50.0, percentage_error=0.08, direction_predicted="UP",
        direction_realized="DOWN", direction_correct=False, error_attribution_tag="SIDEWAYS_DRIFT",
    ))
    session.commit()

    counts = get_model_reconciled_counts()
    assert counts[ACTIVE_MODEL_VERSION] == 1

    # DB query failure in get_portfolio_kpis must surface query_failed=True instead of fake $10,000.
    monkeypatch.setattr(src_db, "get_db", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
    kpis = get_portfolio_kpis(current_price=65000.0)
    assert kpis["query_failed"] is True and "total_equity_usd" not in kpis


def test_low_egress_postmortem_and_telemetry_aggregation(in_memory_db, monkeypatch):
    from contextlib import contextmanager
    import src.database as src_db
    from src.database import ApiTelemetry, HourlyPostmortem, get_api_telemetry_breakdown, get_latest_hourly_postmortems

    session = in_memory_db[0]

    @contextmanager
    def mock_get_db():
        yield session

    monkeypatch.setattr(src_db, "get_db", mock_get_db)

    t0 = datetime.now(timezone.utc)
    tick = MarketTick(timestamp=t0, open=65000.0, high=65100.0, low=64900.0, close=65050.0, volume=12.0)
    session.add(tick)
    session.flush()
    session.add(HourlyPostmortem(
        tick_id=tick.id, news_headlines=["BTC holds range"], feature_snapshot={"large_blob": [1, 2, 3]},
        gemini_full_analysis={"market_summary": "Balanced flow."}, gemini_status="OK",
    ))
    session.add_all([
        ApiTelemetry(timestamp=t0, service_name="gemini_api", endpoint="gemini-3.1-flash-lite:postmortem", latency_ms=100.0, status_code=200),
        ApiTelemetry(timestamp=t0, service_name="gemini_api", endpoint="gemini-3.1-flash-lite:postmortem", latency_ms=300.0, status_code=200),
        ApiTelemetry(timestamp=t0, service_name="gemini_api", endpoint="gemini-embedding-001:rag_embed", latency_ms=50.0, status_code=429),
    ])
    session.commit()

    pms = get_latest_hourly_postmortems(limit=3)
    assert len(pms) == 1 and "feature_snapshot" not in pms[0]
    assert pms[0]["gemini_status"] == "OK"

    brk = get_api_telemetry_breakdown(hours=24)
    assert brk[0]["Endpoint"] == "gemini-3.1-flash-lite:postmortem" and brk[0]["Calls"] == 2 and brk[0]["Avg ms"] == 200.0
    assert len(brk) == 2


def test_dashboard_sql_aggregations_and_candle_timestamp(in_memory_db, monkeypatch):
    from contextlib import contextmanager
    import pandas as pd
    import src.database as src_db
    from src.database import (
        CouncilAudit,
        get_council_audit_breakdown,
        get_error_tag_breakdown,
        get_model_live_stats,
        get_reconciliation_history,
        get_registry_summary,
    )

    session = in_memory_db[0]

    @contextmanager
    def mock_get_db():
        yield session

    monkeypatch.setattr(src_db, "get_db", mock_get_db)

    t0 = datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 4, 1, 11, 0, tzinfo=timezone.utc)
    t_recon = datetime(2026, 4, 1, 12, 5, tzinfo=timezone.utc)
    tick0 = MarketTick(timestamp=t0, open=60000.0, high=60200.0, low=59900.0, close=60000.0, volume=10.0, model_version=ACTIVE_MODEL_VERSION)
    tick1 = MarketTick(timestamp=t1, open=60000.0, high=60300.0, low=59950.0, close=60200.0, volume=11.0, model_version=ACTIVE_MODEL_VERSION)
    session.add_all([tick0, tick1])
    session.add(ModelRegistry(
        model_version="lgbm_v3.0.0",
        regressor_artifact_path="artifacts/models/lgbm_v3_regressor.pkl",
        regressor_sha256="c" * 64,
        classifier_artifact_path="artifacts/models/lgbm_v3_classifier.pkl",
        classifier_sha256="d" * 64,
        feature_schema_version="v3_29stationary",
        target_definition="next_1h_btc_return_and_direction",
        current_status="CANDIDATE",
    ))
    session.flush()
    session.add(ModelPrediction(
        tick_id=tick0.id,
        model_version="lgbm_v3.0.0",
        run_mode="SHADOW",
        is_primary=False,
        feature_schema_version="v3_29stationary",
        predicted_return_pct=0.2,
        predicted_price_1h=60120.0,
        direction_predicted="UP",
        direction_prob_up=0.55,
        clears_hurdle=True,
        outcome_tick_id=tick1.id,
        actual_price_at_t_plus_1=60200.0,
        actual_return_pct=0.3333,
        direction_realized="UP",
        direction_correct=True,
        residual_error=0.1333,
        absolute_error_usd=80.0,
        percentage_error=0.1329,
        error_attribution_tag="ACCURATE",
        reconciled_at=t_recon,
    ))
    session.add(CouncilAudit(
        tick_id=tick0.id,
        strategist_action="HOLD",
        strategist_conviction=4,
        risk_verdict="APPROVED",
        final_decision="HOLD",
    ))
    session.commit()

    hist = get_reconciliation_history(limit=10)
    assert not hist.empty
    assert pd.to_datetime(hist["candle_timestamp"].iloc[0], utc=True) == t0
    assert pd.to_datetime(hist["timestamp"].iloc[0], utc=True) == t0

    live_stats = get_model_live_stats()
    assert len(live_stats) == 1
    assert live_stats[0]["model_version"] == "lgbm_v3.0.0"
    assert live_stats[0]["hit_rate_pct"] == 100.0
    assert live_stats[0]["mean_bias_usd"] == pytest.approx(-80.0)

    tags = get_error_tag_breakdown("lgbm_v3.0.0")
    assert tags == [{"tag": "ACCURATE", "count": 1}]

    council = get_council_audit_breakdown()
    assert council == [{"final_decision": "HOLD", "risk_verdict": "APPROVED", "count": 1}]

    reg = get_registry_summary()
    assert len(reg) == 1 and reg[0]["model_version"] == "lgbm_v3.0.0" and reg[0]["clf_sha12"] == "d" * 12


def test_verify_db_schema_detects_missing_column(tmp_path):
    from sqlalchemy import text
    from src.database import SchemaDriftError, verify_db_schema

    eng = create_engine(f"sqlite:///{(tmp_path / 'drift.db').as_posix()}")
    init_db(eng)
    assert verify_db_schema(eng)["status"] == "verified"

    with eng.begin() as conn:
        conn.execute(text("DROP TABLE api_telemetry"))
        conn.execute(text("CREATE TABLE api_telemetry (id INTEGER PRIMARY KEY)"))
    with pytest.raises(SchemaDriftError, match="missing required column"):
        verify_db_schema(eng)
    eng.dispose()





