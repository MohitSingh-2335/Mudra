# Incident Report — Neon 5.53 GB Monthly Network Transfer Limit (`2026-12-02`)

**Status:** Resolved (`-87.3%` payload per UI refresh, `96/96` tests passing).

---

## 1. Problem Observed
On `2026-11-30`, Neon PostgreSQL rejected connections with:
`ERROR: Your account or project has exceeded the quota. Upgrade your plan to increase limits.`
Neon Console usage showed **Storage was nearly empty (`39.17 MB`)** and Compute was `77.6 / 100 CU-hrs`, but **Network transfer reached `5.53 GB` against the `5 GB / month` Free Plan cap** and reset automatically on `2026-12-01 00:00 UTC`.

---

## 2. Root Cause
Measuring actual query bytes against Neon on `2026-12-02` exposed three heavy egress drivers in [`app.py`](../../app.py) and [`src/database.py`](../../src/database.py):
1. `fetch_cloud_database_state(current_price)` expired every **`60` seconds** (`ttl=60`) and included `current_price` in its cache key—busting cache whenever BTC price moved.
2. Each refresh called `get_latest_market_ticks(limit=500)`, downloading **`1,298.2 KB` (`500` JSON `features` objects)** just to display the **1** newest snapshot (`1,788.8 KB` combined refresh payload).
3. `get_latest_hourly_postmortems()` loaded unused `feature_snapshot` JSON over TCP, and `api_telemetry` ran two separate un-aggregated scans.

---

## 3. Fixes Applied & Before/After Verification
- **[`app.py`](../../app.py):** Removed volatile `current_price` from `fetch_cloud_database_state()`'s cache key (computing live BTC mark-to-market equity in Python), raised DB/KPI cache TTLs to `1800s` (`30m`) and MCP/RAG TTLs to `900s` (`15m`), reduced limits (`ticks=5`, `rec=150`, `port=168`), and computed sidebar telemetry from breakdown rows via `_summarize_telemetry_breakdown()`.
- **[`src/database.py`](../../src/database.py):** Projected `get_latest_hourly_postmortems()` onto only the 7 rendered columns and moved 24h `get_api_telemetry_breakdown()` aggregation into SQL `GROUP BY` (`COUNT`/`AVG`).
- **Measured Before -> After Payload:**
  - `get_latest_market_ticks`: `1,298.2 KB` (`500` rows) -> **`17.9 KB`** (`5` rows, `-98.6%`)
  - Combined UI refresh total: **`1,788.8 KB`** -> **`226.6 KB`** (**`-87.3%` per query**) alongside `30x` less frequent DB polling.
- **Tests:** Added [`test_low_egress_postmortem_and_telemetry_aggregation`](../../tests/test_database.py) and [`test_summarize_telemetry_breakdown_aggregates_cleanly`](../../tests/test_api_and_ui.py); full suite passed (`96 passed` in `71.39s`, `EXIT=0`).
- **Known limitation:** Dashboard DB state caches up to `30` minutes unless the user clicks `"Refresh Live Telemetry"`, and Tab 2/Tab 3 tables display trailing `150` / `168` rows.
