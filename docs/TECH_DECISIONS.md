# Architecture Decisions (ADRs)

Short decision records explaining why Mudra uses each core tool, the trade-offs, and where you can inspect the code.

---

## 1. Neon Serverless PostgreSQL (SQL + JSONB)

- **Decision:** Store hourly candles, predictions, portfolio rows, and post-mortems in Neon PostgreSQL (`8` tables in [`src/database.py`](../src/database.py)).
- **Why not SQLite only:** GitHub Actions hourly workers and Streamlit Cloud run in stateless containers that wipe local files on restart. Neon keeps continuous `T+1h` ground truth across runs while JSON columns store `29–39` feature snapshots cleanly.
- **Trade-off:** Free tier limits monthly network transfer (`5 GB`), so UI reads must cache (`30m`) and fetch minimal rows (see [Neon Egress Incident](incidents/2026-12-02-neon-network-egress.md)).

## 2. FastMCP Stdio Server (`src/mcp_server.py`)

- **Decision:** Put Deribit/Kraken perpetual funding rates, futures basis, CryptoCompare/RSS headlines, and recent error queries behind FastMCP tools in [`src/mcp_server.py`](../src/mcp_server.py) and [`src/ai/mcp_client.py`](../src/ai/mcp_client.py).
- **Why:** Keeps live market feed failures isolated from the ML loop, runs fast HTTP feeds (`6s` timeout) before slower Neon DB queries (`8s` timeout), and falls back cleanly across providers.

## 3. Dual-Collection Episodic RAG (`src/ai/rag.py`)

- **Decision:** Isolate `768`-dim Google `gemini-embedding-001` (`mudra_rag_gemini_v1`) from `384`-dim CPU ONNX `local_minilm` (`mudra_rag_minilm_v1`) in [`src/ai/rag.py`](../src/ai/rag.py).
- **Why:** Mixing `768`-dim and `384`-dim embeddings in one ChromaDB collection breaks cosine similarity math. Separate collections let Mudra try Gemini first, switch to local MiniLM for `15` minutes on HTTP `429`, and recover once quota resets.

## 4. LangGraph Risk Council + Structured Gemini Post-Mortems

- **Decision:** Separate signal generation from risk rules (`use_llm=False` in automated hourly jobs; `use_llm=True` for interactive UI/API calls) in [`src/ai/workflow.py`](../src/ai/workflow.py), plus strict JSON post-mortems in [`src/ai/llm.py`](../src/ai/llm.py).
- **Why:** Automated hourly trading skips LLM calls to conserve API quota and enforce deterministic fee/volatility gates, while post-mortems use `gemini-3.1-flash-lite` to link real TreeSHAP drivers and headlines to prediction errors.

## 5. Classical GBDTs (`XGBoost v1/v2` + `LightGBM v3`) Over Deep Learning

- **Decision:** Use calibrated XGBoost and LightGBM models verified by SHA-256 checksums in [`src/model_loader.py`](../src/model_loader.py) instead of zero-shot transformers or deep LSTMs.
- **Why:** Tree models train in seconds, run under `10 ms` on CPU, explain predictions directly via TreeSHAP, and beat zero-shot foundation models on this dataset (`53.26%` / `52.89%` vs. `48.6%–49.6%`).
