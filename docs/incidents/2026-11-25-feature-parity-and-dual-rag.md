# Incident Report — Live Feature Parity & Dual-Collection RAG (`2026-11-25`)

**Status:** Resolved (`94/94` tests passing after fix).

---

## 1. Problems Observed
1. **Silent Zero Features in Neon:** Live `market_ticks.features` stored `taker_buy_base_volume = 0.0` (affecting Model 2) and `taker_log_z24 = 0.0` (Model 3), while live candles lacked macro enrichment (`fng_value` frozen at `50.0`) and Model 3 received a 5h SMA distance instead of true 10h (`sma_10_dist_pct`).
2. **Gemini Embedding Quota & Dimension Break:** Free-tier `gemini-embedding-001` hit `37` HTTP `429 RESOURCE_EXHAUSTED` failures vs `2` HTTP `200` responses over 24h in Neon `api_telemetry`, and falling back inside a single ChromaDB collection risked mixing `768`-dim Gemini vectors with `384`-dim MiniLM vectors.
3. **Synthetic Pre-Oct Portfolio Rows & FastMCP Blocking:** `4` pre-Oct test rows in Neon `paper_portfolio` inflated cash/BTC (`0.044908 BTC`), and cold Neon queries (`9–25s`) inside FastMCP blocked fast `0.4s` Deribit/news HTTP calls.

---

## 2. Fixes Applied
- **Live Feature Parity ([`src/engine.py`](../../src/engine.py), [`src/feature_engineering.py`](../../src/feature_engineering.py), [`src/data_preprocessing.py`](../../src/data_preprocessing.py)):** Preserved raw Binance kline index `c[9]` (`taker_buy_base_volume`), wired 1h-cached `enrich_candles_with_macro()`, and computed `sma_10_true_dist_pct` mapped exclusively to `lgbm_v3*` models.
- **Dual-Collection Hybrid RAG ([`src/ai/rag.py`](../../src/ai/rag.py), [`src/ai/llm.py`](../../src/ai/llm.py), [`config.py`](../../config.py)):** Separated `mudra_rag_gemini_v1` (`768`-dim Gemini) and `mudra_rag_minilm_v1` (`384`-dim CPU ONNX `local_minilm`). On `429`, RAG enters a `900s` (`15m`) cooldown using MiniLM and auto-recovers to Gemini when quota resets.
- **MCP Concurrency & DB Cleanup ([`src/ai/mcp_client.py`](../../src/ai/mcp_client.py), Neon DB):** Dispatched fast Deribit/news tools ahead of Neon error-memory lookup (`6s` / `8s` timeouts) and removed the `4` synthetic pre-Oct test trades (`$10,000.00` clean cash baseline).

---

## 3. Verification & Remaining Limits
- **Verified:** Confirmed live `taker_log_z24` parity tests, FastMCP stdio response, and `pytest tests/ -v` passing cleanly (`94 passed`, including mocked dual-collection `429` cooldown recovery test).
- **Known limitation:** Live `Model 3` shadow predictions and `T`-aligned derivatives/news features in Neon only started accumulating clean post-fix data on `2026-11-25` (`168h+` needed before promotion checks).
