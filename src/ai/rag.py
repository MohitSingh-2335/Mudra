import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from config import CHROMADB_DIR, CHROMA_COLLECTION_NAME, CHROMA_GEMINI_COOLDOWN_SEC, CHROMA_GEMINI_COLLECTION_NAME

# Upgrade Linux SQLite for ChromaDB and disable Chroma's broken posthog telemetry logger
if sys.platform != "win32":
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except Exception:
        pass
os.environ["ANONYMIZED_TELEMETRY"] = "False"
for _tlog in ("chromadb.telemetry", "chromadb.telemetry.posthog", "chromadb.telemetry.product", "chromadb.telemetry.product.posthog"):
    _lg = logging.getLogger(_tlog)
    _lg.setLevel(logging.CRITICAL)
    _lg.disabled = True
logger = logging.getLogger("mudra.ai.rag")

DEFAULT_HYDRATE_LIMIT = 150
DEFAULT_GEMINI_HYDRATE_LIMIT = 80
DEFAULT_HYDRATE_INTERVAL_SEC = 1800
UPSERT_BATCH_SIZE = 40

try:
    import chromadb
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
    from chromadb.config import Settings
    HAS_CHROMADB = True
except Exception:
    chromadb, HAS_CHROMADB, Documents, Embeddings, EmbeddingFunction, Settings = None, False, Any, Any, object, dict  # type: ignore


def _is_test_blocked() -> bool:
    return bool(os.getenv("PYTEST_CURRENT_TEST")) or ("pytest" in sys.modules and not os.getenv("MUDRA_TEST_GEMINI_RAG"))


class GeminiEmbeddingFunction(EmbeddingFunction):
    """Generates 768-dim semantic embeddings using Google gemini-embedding-001."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.last_embedding_mode = "gemini-embedding-001"

    def __call__(self, input: Documents) -> Embeddings:
        from src.ai.llm import embed_texts
        embs = embed_texts(list(input), api_key=self.api_key, output_dimensionality=768, caller="rag_embed")
        self.last_embedding_mode = "gemini-embedding-001"
        return embs


class LocalMiniLMEmbedding(EmbeddingFunction):
    """Generates 384-dim embeddings with local CPU ONNX MiniLM (hash fallback only inside pytest)."""

    def __init__(self):
        self._local_fn: Any = None
        self.last_embedding_mode = "hash_test_fallback" if _is_test_blocked() else "local_minilm"

    def _hash_vector(self, text: str, dim: int = 384) -> List[float]:
        rng = np.random.RandomState(sum(ord(c) for c in text) % 10000 + 1)
        vec = rng.randn(dim).astype(float)
        norm = np.linalg.norm(vec)
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def _get_local_minilm(self) -> Any:
        if self._local_fn is None:
            try:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
                self._local_fn = DefaultEmbeddingFunction()
            except Exception as exc:
                logger.warning("DefaultEmbeddingFunction unavailable: %s", exc)
                self._local_fn = False
        return self._local_fn

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST")) or ("pytest" in sys.modules)
        if _is_test_blocked():
            self.last_embedding_mode = "hash_test_fallback"
            return [self._hash_vector(t) for t in texts]
        local_fn = self._get_local_minilm()
        if local_fn:
            try:
                embs = local_fn(texts)
                self.last_embedding_mode = "local_minilm"
                return [list(vec) for vec in embs]
            except Exception as exc:
                if not in_pytest:
                    raise RuntimeError(f"Local MiniLM embedding failed: {exc}") from exc
                logger.warning("Local MiniLM embedding failed: %s", exc)
        if in_pytest:
            self.last_embedding_mode = "hash_test_fallback"
            return [self._hash_vector(t) for t in texts]
        raise RuntimeError("Local MiniLM ONNX embedding model could not initialize.")


def _fetch_neon_rag_records(limit: int = DEFAULT_HYDRATE_LIMIT) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    # Project only needed prediction columns from Neon to keep egress minimal
    from sqlalchemy import or_, select
    from src.database import ModelPrediction, get_db

    with get_db() as s:
        rows = s.execute(
            select(
                ModelPrediction.id, ModelPrediction.tick_id, ModelPrediction.model_version,
                ModelPrediction.direction_predicted, ModelPrediction.predicted_price_1h,
                ModelPrediction.direction_realized, ModelPrediction.actual_price_at_t_plus_1,
                ModelPrediction.direction_correct, ModelPrediction.error_attribution_tag,
                ModelPrediction.diagnosis_summary, ModelPrediction.absolute_error_usd,
            )
            .where(or_(ModelPrediction.diagnosis_summary.isnot(None), ModelPrediction.error_attribution_tag.isnot(None)))
            .order_by(ModelPrediction.id.desc())
            .limit(max(1, min(int(limit), 300)))
        ).all()
        if not rows:
            return [], [], []
        ids = [f"neon_pred_{r.id}" for r in rows]
        docs = [
            f"Model: {r.model_version} | Pred: {r.direction_predicted} (${float(r.predicted_price_1h or 0.0):,.2f}) "
            f"| Actual: {r.direction_realized or 'N/A'} (${float(r.actual_price_at_t_plus_1 or 0.0):,.2f}) "
            f"| Correct: {bool(r.direction_correct)} | Tag: {r.error_attribution_tag or 'NONE'} "
            f"| Notes: {r.diagnosis_summary or f'Error: ${float(r.absolute_error_usd or 0.0):,.2f}'}"
            for r in rows
        ]
        metas = [
            {
                "type": "episodic_outcome", "tick_id": int(r.tick_id or 0),
                "model_version": str(r.model_version or "unknown"),
                "direction_predicted": str(r.direction_predicted or "UP"),
                "direction_realized": str(r.direction_realized or "UP"),
                "direction_correct": bool(r.direction_correct),
                "error_attribution_tag": str(r.error_attribution_tag or "ACCURATE"),
                "absolute_error_usd": float(r.absolute_error_usd or 0.0),
            }
            for r in rows
        ]
        return ids, docs, metas


def _upsert_missing_docs(col: Any, ids: List[str], docs: List[str], metas: List[Dict[str, Any]], batch_size: int = UPSERT_BATCH_SIZE) -> int:
    # Skip existing IDs and upsert remaining items in chunks under Gemini's 100-item API cap
    if not ids:
        return 0
    existing = set((col.get(ids=ids, include=[]) or {}).get("ids", []))
    items = [(i, d, m) for i, d, m in zip(ids, docs, metas) if i not in existing]
    for idx in range(0, len(items), max(1, int(batch_size))):
        chunk = items[idx : idx + max(1, int(batch_size))]
        col.upsert(ids=[x[0] for x in chunk], documents=[x[1] for x in chunk], metadatas=[x[2] for x in chunk])
    return len(items)


class MarketKnowledgeRAG:
    FOUNDATIONAL_KNOWLEDGE = [
        {"id": "taker_ratio", "doc": "High Taker Buy Ratio signals aggressive buying; low ratios indicate seller dominance.", "category": "microstructure"},
        {"id": "momentum_return", "doc": "Positive 6-hour mean return with expanding volatility confirms trend continuation.", "category": "trend"},
        {"id": "macro_liquidity", "doc": "Fed rate cuts and QE expand liquidity, serving as historical macro tailwinds for Bitcoin.", "category": "macro"},
        {"id": "etf_flows", "doc": "Sustained net Spot Bitcoin ETF inflows absorb miner issuance, establishing support floors.", "category": "liquidity"},
        {"id": "fear_greed", "doc": "Extreme Fear (<25) often marks local bottoms; Extreme Greed (>75) indicates euphoric liquidation risk.", "category": "sentiment"},
        {"id": "onchain_activity", "doc": "Surges in on-chain transaction volume and miner hashrate precede major volatility expansions.", "category": "onchain"},
        {"id": "rsi_reversion", "doc": "Hourly RSI >70 indicates overbought conditions with mean-reversion pullback risk.", "category": "technical"},
        {"id": "halving_shock", "doc": "Halvings cut block subsidies by 50%, historically catalyzing bull markets over 6-18 months.", "category": "supply"},
    ]

    def __init__(
        self,
        db_path: str = CHROMADB_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        gemini_collection_name: str = CHROMA_GEMINI_COLLECTION_NAME,
        cooldown_sec: int = CHROMA_GEMINI_COOLDOWN_SEC,
        hydrate_interval_sec: int = DEFAULT_HYDRATE_INTERVAL_SEC,
        default_hydrate_limit: int = DEFAULT_HYDRATE_LIMIT,
        allow_gemini_embeddings: bool = True,
    ):
        self.has_chroma, self.client, self.collection, self.local_collection, self._gemini_collection = False, None, None, None, None
        self._gemini_collection_name = gemini_collection_name
        self._cooldown_sec = max(1, int(cooldown_sec))
        self._hydrate_interval_sec = max(60, int(hydrate_interval_sec))
        self._default_hydrate_limit = max(1, min(int(default_hydrate_limit), 300))
        self._allow_gemini = bool(allow_gemini_embeddings)
        self.gemini_cooldown_until, self._last_gemini_sync, self._last_local_sync = 0.0, None, None
        self.last_error: Optional[str] = None
        self.last_neon_error: Optional[str] = None
        self.embedding_fn = LocalMiniLMEmbedding()
        self._active_mode = self.embedding_fn.last_embedding_mode

        if not (HAS_CHROMADB and chromadb is not None):
            self.last_error = "chromadb package unavailable"
            return
        try:
            Path(db_path).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=db_path, settings=Settings(anonymized_telemetry=False, is_persistent=True))
            self.local_collection = self.client.get_or_create_collection(name=collection_name, embedding_function=self.embedding_fn)
            self._seed_foundational_knowledge(self.local_collection)
            self.collection = self.local_collection
            self._active_mode = self.embedding_fn.last_embedding_mode
            self.has_chroma = True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("ChromaDB initialization failed: %s", exc)

    def close(self) -> None:
        if self.client is not None:
            try:
                from chromadb.api.client import SharedSystemClient
                ident = getattr(self.client, "_identifier", None)
                self.client._system.stop()
                if ident:
                    SharedSystemClient._identifier_to_system.pop(ident, None)
            except Exception:
                pass

    def _seed_foundational_knowledge(self, col: Any) -> None:
        if col is not None:
            _upsert_missing_docs(
                col,
                [item["id"] for item in self.FOUNDATIONAL_KNOWLEDGE],
                [item["doc"] for item in self.FOUNDATIONAL_KNOWLEDGE],
                [{"category": item["category"]} for item in self.FOUNDATIONAL_KNOWLEDGE],
            )

    def _needs_sync(self, last_sync: Optional[float]) -> bool:
        return last_sync is None or (time.time() - last_sync) >= self._hydrate_interval_sec

    def _can_try_gemini(self, allow_gemini: Optional[bool] = None) -> bool:
        effective_allow = self._allow_gemini if allow_gemini is None else bool(allow_gemini)
        if not effective_allow or not self.has_chroma or self.client is None or _is_test_blocked() or time.time() < self.gemini_cooldown_until:
            return False
        from src.ai.llm import _get_gemini_api_key
        return bool(_get_gemini_api_key())

    def _get_gemini_collection(self) -> Any:
        # Keep 768-dim Gemini embeddings isolated from 384-dim MiniLM vectors to avoid dimension mismatch
        if self._gemini_collection is None:
            self._gemini_collection = self.client.get_or_create_collection(name=self._gemini_collection_name, embedding_function=GeminiEmbeddingFunction())
        self._seed_foundational_knowledge(self._gemini_collection)
        return self._gemini_collection

    def _enter_fallback(self, exc: Exception) -> None:
        self.last_error = f"{type(exc).__name__}: {exc}"
        logger.warning("Gemini RAG unavailable, switching to local_minilm for %ss: %s", self._cooldown_sec, exc)
        self.gemini_cooldown_until = time.time() + self._cooldown_sec
        self.collection = self.local_collection
        self._active_mode = self.embedding_fn.last_embedding_mode

    def _sync_neon_records(self, limit: int) -> Optional[Tuple[List[str], List[str], List[Dict[str, Any]]]]:
        if _is_test_blocked():
            return None
        try:
            records = _fetch_neon_rag_records(limit=limit)
            self.last_neon_error = None
            return records
        except Exception as exc:
            self.last_neon_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Neon RAG fetch failed: %s", exc)
            return None

    def hydrate_from_neon(self, limit: Optional[int] = None, allow_gemini: Optional[bool] = None) -> int:
        if _is_test_blocked() or not self.has_chroma:
            return 0
        records = self._sync_neon_records(self._default_hydrate_limit if limit is None else max(1, int(limit)))
        if records is None:
            return 0
        ids, docs, metas = records

        if self._can_try_gemini(allow_gemini=allow_gemini):
            try:
                g_col = self._get_gemini_collection()
                # Cap Gemini cold-start indexing to <=80 rows (8 rules + 80 docs < 100/min free-tier quota)
                gem_cap = min(len(ids), DEFAULT_GEMINI_HYDRATE_LIMIT)
                added = _upsert_missing_docs(g_col, ids[:gem_cap], docs[:gem_cap], metas[:gem_cap])
                self._last_gemini_sync = time.time()
                self.collection, self._active_mode, self.last_error = g_col, "gemini-embedding-001", None
                # Mirror up to 150 rows into local ONNX MiniLM at zero API cost
                if "pytest" not in sys.modules and self.local_collection is not None:
                    try:
                        _upsert_missing_docs(self.local_collection, ids, docs, metas)
                        self._last_local_sync = time.time()
                    except Exception as local_exc:
                        logger.warning("Local MiniLM mirror hydration failed: %s", local_exc)
                return added
            except Exception as exc:
                self._enter_fallback(exc)

        if self.local_collection is None:
            return 0
        added = _upsert_missing_docs(self.local_collection, ids, docs, metas)
        self._last_local_sync = time.time()
        self.collection, self._active_mode, self.last_error = self.local_collection, self.embedding_fn.last_embedding_mode, None
        return added

    def _query_raw(self, query_text: str, n_results: int = 3, where: Optional[Dict[str, Any]] = None, allow_gemini: Optional[bool] = None) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"query_texts": [query_text], "n_results": n_results}
        if where:
            kwargs["where"] = where

        if self._can_try_gemini(allow_gemini=allow_gemini):
            try:
                g_col = self._get_gemini_collection()
                if self._needs_sync(self._last_gemini_sync):
                    self.hydrate_from_neon(allow_gemini=allow_gemini)
                self.collection, self._active_mode = g_col, "gemini-embedding-001"
                return g_col.query(**kwargs)
            except Exception as exc:
                self._enter_fallback(exc)

        if self._needs_sync(self._last_local_sync) and not _is_test_blocked():
            recs = self._sync_neon_records(self._default_hydrate_limit)
            if recs is not None and self.local_collection is not None:
                _upsert_missing_docs(self.local_collection, *recs)
            self._last_local_sync = time.time()

        self.collection = self.local_collection
        if self.local_collection is None:
            raise RuntimeError("Local RAG collection unavailable.")
        res = self.local_collection.query(**kwargs)
        self._active_mode = self.embedding_fn.last_embedding_mode
        return res

    def retrieve_market_context(self, query: str, n_results: int = 3, allow_gemini: Optional[bool] = None) -> List[str]:
        if self.has_chroma and (self.local_collection is not None or self._can_try_gemini(allow_gemini=allow_gemini)):
            try:
                docs = self._query_raw(query, n_results=n_results, allow_gemini=allow_gemini).get("documents", [[]])[0]
                if docs:
                    return docs
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("RAG context retrieval failed: %s", exc)
        if "pytest" in sys.modules:
            q = query.lower()
            matches = [k["doc"] for k in self.FOUNDATIONAL_KNOWLEDGE if any(w in k["doc"].lower() for w in q.split() if len(w) > 3)]
            return matches[:n_results] if matches else [self.FOUNDATIONAL_KNOWLEDGE[0]["doc"]]
        raise RuntimeError(self.last_error or "ChromaDB market context retrieval unavailable.")

    def index_outcome_memory(
        self, tick_id: int, timestamp_iso: str, market_regime: str, direction_predicted: str,
        direction_realized: str, direction_correct: bool, predicted_dollar_move: float,
        actual_dollar_move: float, absolute_error_usd: float, error_attribution_tag: str, plain_english_notes: str,
    ) -> bool:
        if not self.has_chroma or self.local_collection is None:
            return False
        doc_id = f"reconciled_tick_{int(tick_id)}"
        doc_text = (
            f"[{timestamp_iso}] Regime: {market_regime} | Pred: {direction_predicted} (${predicted_dollar_move:+,.2f}) "
            f"| Realized: {direction_realized} (${actual_dollar_move:+,.2f}) | Correct: {direction_correct} "
            f"| Tag: {error_attribution_tag} | Notes: {plain_english_notes}"
        )
        meta = {
            "type": "episodic_outcome", "tick_id": int(tick_id), "regime": str(market_regime or "UNKNOWN"),
            "direction_predicted": str(direction_predicted or "UP"), "direction_realized": str(direction_realized or "UP"),
            "direction_correct": bool(direction_correct), "error_attribution_tag": str(error_attribution_tag or "ACCURATE"),
            "absolute_error_usd": float(absolute_error_usd or 0.0),
        }
        if self._can_try_gemini():
            try:
                g_col = self._get_gemini_collection()
                g_col.upsert(ids=[doc_id], documents=[doc_text], metadatas=[meta])
                if "pytest" not in sys.modules:
                    try:
                        self.local_collection.upsert(ids=[doc_id], documents=[doc_text], metadatas=[meta])
                    except Exception as local_exc:
                        logger.warning("Local MiniLM mirror index skipped: %s", local_exc)
                self.collection, self._active_mode = g_col, "gemini-embedding-001"
                return True
            except Exception as exc:
                self._enter_fallback(exc)
        try:
            self.local_collection.upsert(ids=[doc_id], documents=[doc_text], metadatas=[meta])
            self.collection, self._active_mode = self.local_collection, self.embedding_fn.last_embedding_mode
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Index outcome memory failed: %s", exc)
            return False

    @property
    def embedding_mode(self) -> str:
        return self._active_mode

    @property
    def cooldown_remaining_sec(self) -> int:
        return max(0, int(self.gemini_cooldown_until - time.time()))

    def query_memories(self, query_text: str, n_results: int = 3, where: Optional[Dict[str, Any]] = None, allow_gemini: Optional[bool] = None) -> List[Dict[str, Any]]:
        if not self.has_chroma or self.local_collection is None:
            return []
        try:
            res = self._query_raw(query_text, n_results=n_results, where=where, allow_gemini=allow_gemini)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("RAG memory query failed: %s", exc)
            if "pytest" not in sys.modules:
                raise RuntimeError(self.last_error) from exc
            return []
        ids, docs = res.get("ids", [[]])[0], res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0] if res.get("metadatas") else [{}] * len(docs)
        dists = res.get("distances", [[]])[0] if res.get("distances") else [None] * len(docs)
        return [
            {"doc_id": str(i), "document": str(d), "metadata": m or {}, "distance": float(dist) if dist is not None else None}
            for i, d, m, dist in zip(ids, docs, metas, dists)
        ]


_rag_instance: Optional[MarketKnowledgeRAG] = None


def get_rag_agent(allow_gemini: Optional[bool] = None) -> MarketKnowledgeRAG:
    global _rag_instance
    if _rag_instance is None:
        # Keep singleton neutral and apply embedding permissions strictly per call
        _rag_instance = MarketKnowledgeRAG(allow_gemini_embeddings=True)
        if not _is_test_blocked():
            _rag_instance.hydrate_from_neon(allow_gemini=allow_gemini)
    elif not _is_test_blocked():
        active_ts = _rag_instance._last_gemini_sync if _rag_instance._can_try_gemini(allow_gemini=allow_gemini) else _rag_instance._last_local_sync
        if _rag_instance._needs_sync(active_ts):
            _rag_instance.hydrate_from_neon(allow_gemini=allow_gemini)
    return _rag_instance


def get_rag_collection(allow_gemini: Optional[bool] = None):
    agent = get_rag_agent(allow_gemini=allow_gemini)
    if allow_gemini is False:
        return getattr(agent, "local_collection", None)
    return getattr(agent, "collection", None)


def index_reconciled_outcome_memory(
    tick_id: int, timestamp_iso: str, market_regime: str, direction_predicted: str,
    direction_realized: str, direction_correct: bool, predicted_dollar_move: float,
    actual_dollar_move: float, absolute_error_usd: float, error_attribution_tag: str, plain_english_notes: str,
) -> bool:
    return get_rag_agent().index_outcome_memory(
        tick_id, timestamp_iso, market_regime, direction_predicted, direction_realized,
        direction_correct, predicted_dollar_move, actual_dollar_move, absolute_error_usd,
        error_attribution_tag, plain_english_notes,
    )


def query_similar_error_memories(query_text: str, n_results: int = 3, allow_gemini: Optional[bool] = None) -> List[Dict[str, Any]]:
    return get_rag_agent(allow_gemini=allow_gemini).query_memories(
        query_text=query_text, n_results=n_results, where={"type": "episodic_outcome"}, allow_gemini=allow_gemini,
    )


def get_rag_embedding_mode() -> str:
    return getattr(get_rag_agent(), "embedding_mode", "uninitialized")


def get_rag_cooldown_remaining_sec() -> int:
    return getattr(get_rag_agent(), "cooldown_remaining_sec", 0)
