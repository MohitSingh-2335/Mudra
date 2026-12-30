# tests/conftest.py
"""
Pytest configuration and pre-import offline isolation for Mudra.
Establishes secret, network, subprocess, database, and cache isolation before app imports.
"""
import builtins
import io
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading

# Pre-load onnxruntime before numerical engines (XGBoost/OpenMP) to prevent Windows DLL access violations
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass

import dotenv
import requests.sessions

_ROOT_DIR = Path(__file__).resolve().parent.parent
_BLOCKED_SECRET_FILES = frozenset({
    str((_ROOT_DIR / ".streamlit" / "secrets.toml").resolve()).lower(),
    str((_ROOT_DIR / ".env").resolve()).lower(),
})

_ORIGINAL_ENV_KEYS = (
    "DATABASE_URL",
    "POSTGRES_URL",
    "NEON_DATABASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "MUDRA_API_TOKEN",
    "MUDRA_CORS_ALLOWED_ORIGINS",
    "MLFLOW_TRACKING_URI",
    "CHROMADB_DIR",
    "BTCUSDT_1H_CSV",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HOME",
    "USERPROFILE",
)
_ORIGINAL_ENV = {k: os.environ.get(k) for k in _ORIGINAL_ENV_KEYS}

_ORIGINAL_BUILTINS_OPEN = builtins.open
_ORIGINAL_IO_OPEN = io.open
_ORIGINAL_PATH_OPEN = Path.open
_ORIGINAL_LOAD_DOTENV = dotenv.load_dotenv
_ORIGINAL_CREATE_CONNECTION = socket.create_connection
_ORIGINAL_SOCKET_CONNECT = socket.socket.connect
_ORIGINAL_SOCKET_CONNECT_EX = socket.socket.connect_ex
_ORIGINAL_SOCKETPAIR = socket.socketpair
_ORIGINAL_SESSION_REQUEST = requests.sessions.Session.request
_ORIGINAL_SUBPROCESS_POPEN = subprocess.Popen

_SOCKETPAIR_LOCAL = threading.local()

_ISOLATED_TEST_ROOT = Path(tempfile.mkdtemp(prefix="mudra_pytest_"))
_ISOLATED_HOME = _ISOLATED_TEST_ROOT / "home"
_ISOLATED_HOME.mkdir(parents=True, exist_ok=True)
_ISOLATED_DB = _ISOLATED_TEST_ROOT / "mudra_test.db"
_ISOLATED_CHROMA = _ISOLATED_TEST_ROOT / "chromadb"
_ISOLATED_MLRUNS = _ISOLATED_TEST_ROOT / "mlruns"


def _is_blocked_secret_path(file_arg) -> bool:
    if isinstance(file_arg, int):
        return False
    try:
        decoded = os.fsdecode(file_arg)
        resolved = str(Path(decoded).resolve()).lower()
        return resolved in _BLOCKED_SECRET_FILES
    except Exception:
        return False


def _guarded_builtins_open(file, *args, **kwargs):
    if _is_blocked_secret_path(file):
        raise PermissionError("Access to production secret file is blocked in offline tests.")
    return _ORIGINAL_BUILTINS_OPEN(file, *args, **kwargs)


def _guarded_io_open(file, *args, **kwargs):
    if _is_blocked_secret_path(file):
        raise PermissionError("Access to production secret file is blocked in offline tests.")
    return _ORIGINAL_IO_OPEN(file, *args, **kwargs)


def _guarded_path_open(self, *args, **kwargs):
    if _is_blocked_secret_path(self):
        raise PermissionError("Access to production secret file is blocked in offline tests.")
    return _ORIGINAL_PATH_OPEN(self, *args, **kwargs)


def _noop_load_dotenv(*args, **kwargs):
    return False


def _blocked_network(*args, **kwargs):
    raise AssertionError("External network access is blocked in offline tests.")


def _is_loopback_address(address) -> bool:
    return isinstance(address, tuple) and len(address) >= 2 and address[0] in ("127.0.0.1", "::1")


def _guarded_socket_connect(self, address):
    if getattr(_SOCKETPAIR_LOCAL, "active", False) and _is_loopback_address(address):
        return _ORIGINAL_SOCKET_CONNECT(self, address)
    raise AssertionError("External network access is blocked in offline tests.")


def _guarded_socket_connect_ex(self, address):
    if getattr(_SOCKETPAIR_LOCAL, "active", False) and _is_loopback_address(address):
        return _ORIGINAL_SOCKET_CONNECT_EX(self, address)
    raise AssertionError("External network access is blocked in offline tests.")


def _safe_socketpair(*args, **kwargs):
    # Allow loopback connects on the calling thread only while building asyncio's self-pipe
    prev = getattr(_SOCKETPAIR_LOCAL, "active", False)
    _SOCKETPAIR_LOCAL.active = True
    try:
        return _ORIGINAL_SOCKETPAIR(*args, **kwargs)
    finally:
        _SOCKETPAIR_LOCAL.active = prev


def _is_blocked_mcp_command(args) -> bool:
    parts = args if isinstance(args, (list, tuple)) else (args,)
    tokens = [tok.strip("\"'") for part in parts for tok in os.fsdecode(part).lower().replace("\\", "/").split()]
    for idx, tok in enumerate(tokens):
        if tok.endswith("mcp_server.py") or tok in ("-msrc.mcp_server", "-mmcp_server"):
            return True
        if tok == "-m" and idx + 1 < len(tokens) and tokens[idx + 1] in ("src.mcp_server", "mcp_server"):
            return True
    return False


class _GuardedPopen(_ORIGINAL_SUBPROCESS_POPEN):
    # Subclass Popen so type annotations like subprocess.Popen[bytes] keep working in IPython and mcp
    def __init__(self, args, *popen_args, **popen_kwargs):
        if _is_blocked_mcp_command(args):
            raise AssertionError("MCP stdio subprocess launch is blocked in offline tests.")
        super().__init__(args, *popen_args, **popen_kwargs)


def _apply_pre_import_isolation() -> None:
    for key in (
        "DATABASE_URL", "POSTGRES_URL", "NEON_DATABASE_URL",
        "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2",
        "MUDRA_API_TOKEN", "MUDRA_CORS_ALLOWED_ORIGINS",
    ):
        os.environ.pop(key, None)

    os.environ["DATABASE_URL"] = f"sqlite:///{_ISOLATED_DB.as_posix()}"
    os.environ["CHROMADB_DIR"] = str(_ISOLATED_CHROMA)
    os.environ["MLFLOW_TRACKING_URI"] = f"file:{_ISOLATED_MLRUNS.as_posix()}"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HOME"] = str(_ISOLATED_HOME)
    os.environ["USERPROFILE"] = str(_ISOLATED_HOME)

    os.environ.pop("BTCUSDT_1H_CSV", None)
    fixture_csv = _ROOT_DIR / "tests" / "fixtures" / "BTCUSDT-1H.csv"
    if fixture_csv.is_file():
        os.environ["BTCUSDT_1H_CSV"] = str(fixture_csv)

    builtins.open = _guarded_builtins_open
    io.open = _guarded_io_open
    Path.open = _guarded_path_open
    dotenv.load_dotenv = _noop_load_dotenv
    socket.create_connection = _blocked_network
    socket.socket.connect = _guarded_socket_connect
    socket.socket.connect_ex = _guarded_socket_connect_ex
    socket.socketpair = _safe_socketpair
    requests.sessions.Session.request = _blocked_network
    subprocess.Popen = _GuardedPopen


_apply_pre_import_isolation()


def pytest_sessionfinish(session, exitstatus) -> None:
    # Close cached handles and restore global process state cleanly after the test session
    import sys

    rag_mod = sys.modules.get("src.ai.rag")
    if rag_mod is not None and getattr(rag_mod, "_rag_instance", None) is not None:
        try:
            rag_mod._rag_instance.close()
        except Exception:
            pass
        rag_mod._rag_instance = None

    db_mod = sys.modules.get("src.database")
    if db_mod is not None and getattr(db_mod, "engine", None) is not None:
        try:
            db_mod.engine.dispose()
        except Exception:
            pass

    builtins.open = _ORIGINAL_BUILTINS_OPEN
    io.open = _ORIGINAL_IO_OPEN
    Path.open = _ORIGINAL_PATH_OPEN
    dotenv.load_dotenv = _ORIGINAL_LOAD_DOTENV
    socket.create_connection = _ORIGINAL_CREATE_CONNECTION
    socket.socket.connect = _ORIGINAL_SOCKET_CONNECT
    socket.socket.connect_ex = _ORIGINAL_SOCKET_CONNECT_EX
    socket.socketpair = _ORIGINAL_SOCKETPAIR
    requests.sessions.Session.request = _ORIGINAL_SESSION_REQUEST
    subprocess.Popen = _ORIGINAL_SUBPROCESS_POPEN

    for key, val in _ORIGINAL_ENV.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val

    shutil.rmtree(_ISOLATED_TEST_ROOT, ignore_errors=True)
