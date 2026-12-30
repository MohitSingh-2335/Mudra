import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from unittest.mock import MagicMock

import pytest
import requests

import config
import src.ai.llm as ai_llm
import src.ai.rag as ai_rag
import src.database as db_mod


def test_pre_import_guards_block_secrets_network_and_mcp_subprocess(tmp_path):
    root = Path(__file__).resolve().parent.parent

    with pytest.raises(PermissionError):
        open(root / ".streamlit" / "secrets.toml", "r", encoding="utf-8")
    with pytest.raises(PermissionError):
        (root / ".env").open("r", encoding="utf-8")
    with pytest.raises(PermissionError):
        open(os.fsencode(root / ".streamlit" / "secrets.toml"), "rb")
    with pytest.raises(PermissionError):
        io.open(os.fsencode(root / ".env"), "rb")

    # Integer file descriptors remain permitted for non-secret temporary files
    benign_fd = os.open(tmp_path / "benign.txt", os.O_CREAT | os.O_RDWR)
    with os.fdopen(benign_fd, "w", encoding="utf-8") as fh:
        fh.write("ok")

    with pytest.raises(AssertionError, match="network access is blocked"):
        requests.get("https://example.invalid")
    with pytest.raises(AssertionError, match="network access is blocked"):
        socket.create_connection(("example.invalid", 443), timeout=1)
    with pytest.raises(AssertionError, match="network access is blocked"):
        sock = socket.socket()
        try:
            sock.connect(("example.invalid", 443))
        finally:
            sock.close()
    with pytest.raises(AssertionError, match="network access is blocked"):
        sock = socket.socket()
        try:
            sock.connect_ex(("example.invalid", 443))
        finally:
            sock.close()
    with pytest.raises(AssertionError, match="network access is blocked"):
        sock = socket.socket()
        try:
            sock.connect(("127.0.0.1", 1))
        finally:
            sock.close()

    # Thread-local loopback flag stays off outside socketpair and never unlocks other threads
    conftest_mod = sys.modules.get("conftest") or sys.modules.get("tests.conftest")
    assert conftest_mod is not None
    conftest_mod._SOCKETPAIR_LOCAL.active = True
    try:
        # External host stays blocked even inside an active socketpair context on this thread
        with pytest.raises(AssertionError, match="network access is blocked"):
            sock = socket.socket()
            try:
                sock.connect(("example.invalid", 443))
            finally:
                sock.close()
        # Loopback stays blocked on a different thread while active on the main thread
        other_errors = []

        def _try_other_thread_loopback():
            probe = socket.socket()
            try:
                probe.connect(("127.0.0.1", 1))
            except AssertionError as exc:
                other_errors.append(str(exc))
            finally:
                probe.close()

        worker = threading.Thread(target=_try_other_thread_loopback)
        worker.start()
        worker.join(timeout=5)
        assert other_errors and "network access is blocked" in other_errors[0]
    finally:
        conftest_mod._SOCKETPAIR_LOCAL.active = False

    left, right = socket.socketpair()
    try:
        assert left.fileno() != -1 and right.fileno() != -1
    finally:
        left.close()
        right.close()

    with pytest.raises(AssertionError, match="subprocess launch is blocked"):
        subprocess.Popen(["python", str(root / "src" / "mcp_server.py")])
    with pytest.raises(AssertionError, match="subprocess launch is blocked"):
        subprocess.Popen(["python", "-m", "src.mcp_server"])
    with pytest.raises(AssertionError, match="subprocess launch is blocked"):
        subprocess.Popen(["python", "-u", "-m", "mcp_server"])
    with pytest.raises(AssertionError, match="subprocess launch is blocked"):
        subprocess.Popen("python -m src.mcp_server")
    with pytest.raises(AssertionError, match="subprocess launch is blocked"):
        subprocess.Popen(["cmd", "/c", "python -m src.mcp_server"])

    # Benign subprocesses remain usable for runtime libraries such as joblib
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    assert proc.wait(timeout=10) == 0


def test_storage_env_and_chroma_defaults_are_isolated_outside_repo():
    root = Path(__file__).resolve().parent.parent
    repo_data = (root / "data").resolve()
    tracked_fixture = (root / "tests" / "fixtures" / "BTCUSDT-1H.csv").resolve()

    assert Path(config.BTCUSDT_1H_CSV).resolve() == tracked_fixture
    assert Path(os.environ["BTCUSDT_1H_CSV"]).resolve() == tracked_fixture

    assert os.environ["DATABASE_URL"].startswith("sqlite:///")
    assert "mudra_pytest_" in os.environ["DATABASE_URL"]
    assert "mudra_operational.db" not in os.environ["DATABASE_URL"]
    assert db_mod.engine.dialect.name == "sqlite"
    assert "mudra_operational.db" not in str(db_mod.engine.url)

    chroma_dir = Path(config.CHROMADB_DIR).resolve()
    assert repo_data not in chroma_dir.parents and chroma_dir != (repo_data / "chromadb").resolve()
    assert os.environ["MLFLOW_TRACKING_URI"].startswith("file:")
    assert "mudra_pytest_" in os.environ["MLFLOW_TRACKING_URI"]
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "NEON_DATABASE_URL", "POSTGRES_URL"):
        assert key not in os.environ


def test_rag_singleton_factory_init_order_and_temp_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(ai_rag, "_is_test_blocked", lambda: False)
    monkeypatch.setattr(ai_llm, "_get_gemini_api_key", lambda: "synthetic-gemini-key")
    monkeypatch.setattr(
        ai_rag.LocalMiniLMEmbedding, "_get_local_minilm",
        lambda self: (lambda texts: [[0.1] * 384 for _ in texts]),
    )
    monkeypatch.setattr(
        ai_rag, "_fetch_neon_rag_records",
        lambda limit=150: (
            ["neon_pred_1"],
            ["Model: m1 | Pred: UP | Actual: UP | Correct: True | Notes: ok"],
            [{"type": "episodic_outcome"}],
        ),
    )
    embed_spy = MagicMock(side_effect=lambda texts, **kw: [[0.2] * kw.get("output_dimensionality", 768) for _ in texts])
    monkeypatch.setattr(ai_llm, "embed_texts", embed_spy)

    # A. Public caller initializes singleton factory directly from _rag_instance=None, then trusted caller runs
    db_a = tmp_path / "factory_a"
    orig_init = ai_rag.MarketKnowledgeRAG.__init__
    monkeypatch.setattr(
        ai_rag.MarketKnowledgeRAG, "__init__",
        lambda self, *args, **kwargs: orig_init(self, db_path=str(db_a), **{k: v for k, v in kwargs.items() if k != "db_path"}),
    )
    monkeypatch.setattr(ai_rag, "_rag_instance", None)

    pub_agent = ai_rag.get_rag_agent(allow_gemini=False)
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=False)
    assert embed_spy.call_count == 0
    assert ai_rag.get_rag_collection(allow_gemini=False) is pub_agent.local_collection

    trusted_after = ai_rag.get_rag_agent(allow_gemini=True)
    assert trusted_after is pub_agent
    trusted_after.hydrate_from_neon(allow_gemini=True)
    assert embed_spy.call_count >= 1
    pub_agent.close()

    # B. Trusted caller initializes singleton factory directly from _rag_instance=None, then public stays local-only
    embed_spy.reset_mock()
    db_b = tmp_path / "factory_b"
    monkeypatch.setattr(
        ai_rag.MarketKnowledgeRAG, "__init__",
        lambda self, *args, **kwargs: orig_init(self, db_path=str(db_b), **{k: v for k, v in kwargs.items() if k != "db_path"}),
    )
    monkeypatch.setattr(ai_rag, "_rag_instance", None)

    tr_agent = ai_rag.get_rag_agent(allow_gemini=True)
    trusted_calls = embed_spy.call_count
    assert trusted_calls >= 1

    pub_after = ai_rag.get_rag_agent(allow_gemini=False)
    assert pub_after is tr_agent
    assert ai_rag.get_rag_collection(allow_gemini=False) is tr_agent.local_collection
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=False)
    assert embed_spy.call_count == trusted_calls

    # C. Public local retrieval failure never calls keyed embeddings
    monkeypatch.setattr(tr_agent.local_collection, "query", MagicMock(side_effect=RuntimeError("local store failed")))
    ai_rag.query_similar_error_memories("ok", n_results=1, allow_gemini=False)
    assert embed_spy.call_count == trusted_calls
    tr_agent.close()
    monkeypatch.setattr(ai_rag, "_rag_instance", None)
