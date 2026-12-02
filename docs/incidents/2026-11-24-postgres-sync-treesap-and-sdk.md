# Incident Report — DB Trigger Mismatch, TreeSHAP Unwrap & SDK Conflicts (`2026-11-24`)

**Status:** Resolved across [`src/engine.py`](../../src/engine.py), [`src/explainability.py`](../../src/explainability.py), [`src/database.py`](../../src/database.py), [`src/ai/`](../../src/ai), and [`requirements.txt`](../../requirements.txt).

---

## 1. Problems Observed
1. **PostgreSQL Trigger & Portfolio Sort Bugs (`2026-11-18`):** `reconcile_pending_ticks()` assigned Model 1's residual errors onto Model 2 rows, triggering Neon's `mudra_guard_prediction_immutability` abort. Separately, `get_portfolio_history(limit=500)` sorted ascending (`id ASC`), displaying Nov 1 rows instead of Nov 18+ trades, and Streamlit Cloud hit Debian SQLite `< 3.35.0` errors on ChromaDB.
2. **TreeSHAP `CalibratedClassifierCV` Failure (`2026-11-23`):** Passing Platt-calibrated LightGBM/XGBoost classifiers directly into `shap.TreeExplainer` failed or risked slow KernelSHAP fallback.
3. **Dependency Resolution & Monolith (`2026-11-24`):** Pinning `httpx==0.27.0`, `pydantic==2.8.2`, and deprecated `google-generativeai` clashed with `mcp==1.30.0` and `google-genai>=1.0.0`, while a `~680`-line `src/agents.py` coupled LLM, MCP, RAG, and LangGraph tightly.

---

## 2. Fixes Applied & Verification
- **Database & Portfolio Fixes:** Calculated per-model reconciliation equations inside `session.begin_nested()` savepoints, sorted `get_portfolio_history()` descending before ascending time order, and added `pysqlite3` Linux override hooks.
- **Per-Row TreeSHAP Unwrapping & Honest Prompt ([`src/explainability.py`](../../src/explainability.py), [`src/ai/llm.py`](../../src/ai/llm.py)):** Extracted underlying tree estimators from `CalibratedClassifierCV` for `~1.5 ms` exact TreeSHAP drivers and added the `UNEXPLAINED_OR_MISSING_SIGNAL` rule preventing Gemini post-mortem hallucinations.
- **SDK Unification & 4-Layer Modularization:** Migrated cleanly to `google-genai>=1.0.0`, updated `httpx>=0.27.1` / `pydantic>=2.12.5`, and split AI logic into [`llm.py`](../../src/ai/llm.py), [`mcp_client.py`](../../src/ai/mcp_client.py), [`rag.py`](../../src/ai/rag.py), and [`workflow.py`](../../src/ai/workflow.py) (`93/93` tests passing).
- **Known limitation:** Live Neon predictions logged prior to Nov 25 still reflect pre-parity schema fixes on Model 1 and Model 2.
