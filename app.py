import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Pre-load onnxruntime before pandas/numpy on Windows to avoid OpenMP DLL collisions.
try:
    import onnxruntime  # noqa: F401
except Exception:
    pass

# Upgrade Linux SQLite for ChromaDB on Streamlit Cloud.
try:
    if sys.platform != "win32":
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

import html
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure") and sys.stdout.isatty():
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

st.set_page_config(
    page_title="Mudra - Bitcoin AI/ML Forecasting Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MINIMAL_CSS = """
<style>
div[data-testid="stMetric"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    border-radius: 8px;
    padding: 12px 14px;
}
div[data-testid="stMetric"] label {
    font-size: 0.74rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #8B949E !important;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-size: 1.35rem !important;
    font-weight: 700 !important;
    color: #F0F6FC !important;
}
</style>
"""
st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

from config import (
    ACTIVE_MODEL_VERSION,
    APP_VERSION,
    CLASSIFIER_MODEL_PATH,
    CLASSIFIER_MODEL_SHA256,
    INITIAL_CAPITAL_USD,
    MIN_HURDLE_PCT,
    REGRESSOR_MODEL_PATH,
    REGRESSOR_MODEL_SHA256,
    ROUND_TRIP_FRICTION_PCT,
    SHAP_IMPORTANCE_CSV_PATH,
)
from src.ai.mcp_client import fetch_mcp_context
from src.ai.rag import get_rag_agent, query_similar_error_memories
from src.ai.workflow import fetch_historical_candles, get_multi_model_consensus
from src.database import (
    get_api_telemetry_breakdown,
    get_council_audit_breakdown,
    get_error_tag_breakdown,
    get_latest_council_audit,
    get_latest_hourly_postmortems,
    get_latest_market_ticks,
    get_model_live_stats,
    get_model_reconciled_counts,
    get_portfolio_history,
    get_portfolio_kpis,
    get_reconciliation_history,
    get_reconciliation_kpis,
    get_registry_summary,
    test_connection,
)
import src.feature_engineering as fe
import src.model_loader as model_loader

logger = logging.getLogger("mudra.app")

CANONICAL_NAIVE_RMSE_USD = 398.77
CANONICAL_NAIVE_MAE = 0.003218
CANONICAL_NAIVE_PERSISTENCE_DIR_PCT = 48.26
CANONICAL_MAJORITY_DOWN_PCT = 50.39
ZERO_SHOT_FILES = (
    ("Amazon Chronos-2", "zero_shot_chronos_results.csv"),
    ("Google TimesFM 2.5", "zero_shot_timesfm_results.csv"),
    ("Salesforce Moirai 2.0", "zero_shot_moirai_results.csv"),
)


PLOTLY_CFG = {"displayModeBar": False}


def _base_chart_layout(title: str, height: int = 380) -> dict:
    return dict(
        template="plotly_dark",
        title=dict(text=f"<b>{title}</b>", font=dict(size=13, color="#F0F6FC"), x=0.01, y=0.96),
        paper_bgcolor="#0E1117",
        plot_bgcolor="#11151C",
        margin=dict(l=46, r=28, t=48, b=100),
        legend=dict(orientation="h", yanchor="top", y=-0.30, xanchor="center", x=0.5, font=dict(size=11, color="#8B949E")),
        hoverlabel=dict(bgcolor="#161B22", bordercolor="#30363D", font=dict(size=12, color="#F0F6FC")),
        height=height,
    )


def _escape_html_text(text: Any) -> str:
    # Escape HTML and '$' so paired dollar amounts never trigger Streamlit KaTeX italics.
    return html.escape(str(text)).replace("$", "&#36;")


def _escape_md_dollars(text: Any) -> str:
    return str(text).replace("$", r"\$")


def render_postmortem_html_table(pm_rows: List[Dict[str, Any]]) -> None:
    if not pm_rows:
        return
    rows_html = []
    wrap_style = (
        "padding: 10px 12px; white-space: normal !important; word-wrap: break-word !important; "
        "overflow-wrap: break-word !important; line-height: 1.45; vertical-align: top;"
    )
    for idx, row in enumerate(pm_rows):
        bg_color = "#0D1117" if idx % 2 == 0 else "#111620"
        rows_html.append(
            f'<tr style="background: {bg_color}; border-bottom: 1px solid #21262D;">'
            f'<td style="padding: 10px 12px; white-space: nowrap; font-weight: 600; font-size: 0.8rem; color: #58A6FF; vertical-align: top;">{_escape_html_text(row.get("Model", "-"))}</td>'
            f'<td style="padding: 10px 12px; white-space: nowrap; font-family: monospace; font-size: 0.78rem; color: #F7931A; vertical-align: top;">{_escape_html_text(row.get("Root Cause", "N/A"))}</td>'
            f'<td style="{wrap_style} min-width: 220px; font-family: monospace; font-size: 0.78rem; color: #C9D1D9;">{_escape_html_text(row.get("Top TreeSHAP Drivers", "N/A"))}</td>'
            f'<td style="{wrap_style} min-width: 360px; width: 100%; font-size: 0.82rem; color: #E6EDF3;">{_escape_html_text(row.get("Gemini Diagnosis", "N/A"))}</td>'
            f"</tr>"
        )
    th_base = "padding: 8px 12px; color: #8B949E; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap;"
    table_html = (
        '<div style="overflow-x: auto; border: 1px solid #30363D; border-radius: 8px; background: #0D1117; margin-bottom: 12px;">\n'
        '  <table style="width: 100%; border-collapse: collapse; font-size: 0.82rem; text-align: left;">\n'
        '    <thead><tr style="background: #161B22; border-bottom: 2px solid #30363D;">'
        f'<th style="{th_base}">Model</th>'
        f'<th style="{th_base}">Root Cause</th>'
        f'<th style="{th_base}">Top TreeSHAP Drivers</th>'
        f'<th style="{th_base} min-width: 360px;">Gemini Diagnosis (Full)</th>'
        "</tr></thead>\n"
        f'    <tbody>{"".join(rows_html)}</tbody>\n'
        "  </table>\n</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def create_tradingview_candlestick(
    df: pd.DataFrame,
    predicted_target: Optional[float] = None,
    hurdle_pct: Optional[float] = None,
) -> go.Figure:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "close" not in df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_chart_layout("No Market Data Available", height=420))
        return fig

    df_plot = df.copy()
    if len(df_plot) >= 20:
        df_plot["ema_20"] = df_plot["close"].ewm(span=20, adjust=False).mean()
    if len(df_plot) >= 50:
        df_plot["ema_50"] = df_plot["close"].ewm(span=50, adjust=False).mean()

    open_series = df_plot.get("open", df_plot["close"]).fillna(0.0)
    vol_colors = ["#00C087" if c >= o else "#FF3B69" for c, o in zip(df_plot["close"].fillna(0.0), open_series)]
    x_axis = df_plot["timestamp"] if "timestamp" in df_plot.columns else df_plot.index

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26])
    fig.add_trace(
        go.Candlestick(
            x=x_axis,
            open=df_plot.get("open", df_plot["close"]),
            high=df_plot.get("high", df_plot["close"]),
            low=df_plot.get("low", df_plot["close"]),
            close=df_plot["close"],
            name="BTC/USDT",
            increasing_line_color="#00C087",
            decreasing_line_color="#FF3B69",
            increasing_fillcolor="#00C087",
            decreasing_fillcolor="#FF3B69",
        ),
        row=1,
        col=1,
    )
    if "ema_20" in df_plot.columns:
        fig.add_trace(go.Scatter(x=x_axis, y=df_plot["ema_20"], mode="lines", name="EMA 20", line=dict(color="#58A6FF", width=1.4)), row=1, col=1)
    if "ema_50" in df_plot.columns:
        fig.add_trace(go.Scatter(x=x_axis, y=df_plot["ema_50"], mode="lines", name="EMA 50", line=dict(color="#F7931A", width=1.4)), row=1, col=1)

    last_close = float(df_plot["close"].iloc[-1])
    if hurdle_pct and hurdle_pct > 0 and last_close > 0:
        band = last_close * (hurdle_pct / 100.0)
        fig.add_hrect(
            y0=last_close - band,
            y1=last_close + band,
            fillcolor="rgba(210, 153, 34, 0.16)",
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"±{hurdle_pct:.2f}% Fee Band", line=dict(color="#D29922", width=6)), row=1, col=1)
    if predicted_target is not None and predicted_target > 0:
        fig.add_hline(
            y=float(predicted_target),
            line_dash="dash",
            line_color="#00F2FE",
            line_width=1.4,
            row=1,
            col=1,
        )
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"M1 Target (${predicted_target:,.0f})", line=dict(color="#00F2FE", width=1.6, dash="dash")), row=1, col=1)

    if "volume" in df_plot.columns:
        fig.add_trace(go.Bar(x=x_axis, y=df_plot["volume"], name="Volume", marker=dict(color=vol_colors, opacity=0.65)), row=2, col=1)

    fig.update_layout(**_base_chart_layout("BTC/USDT 1h Candles, EMAs & M1 Target", height=480), xaxis_rangeslider_visible=False, hovermode="x unified")
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1, gridcolor="#21262D", zerolinecolor="#30363D")
    fig.update_yaxes(title_text="Volume (BTC)", row=2, col=1, gridcolor="#21262D", zerolinecolor="#30363D")
    fig.update_xaxes(title_text="Candle Time (UTC)", row=2, col=1, gridcolor="#21262D", zerolinecolor="#30363D")
    return fig


def create_alpha_equity_curve(df: pd.DataFrame) -> go.Figure:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "total_equity_usd" not in df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_chart_layout("No Live Portfolio History Available", height=340))
        return fig

    df_plot = df.sort_values("timestamp") if "timestamp" in df.columns else df.copy()
    x_axis = df_plot["timestamp"] if "timestamp" in df_plot.columns else df_plot.index
    fig = go.Figure()
    fig.add_hline(
        y=float(INITIAL_CAPITAL_USD),
        line_dash="dot",
        line_color="#6E7681",
        annotation_text=f"Initial Capital (${INITIAL_CAPITAL_USD:,.0f})",
        annotation_position="bottom right",
        annotation_font=dict(color="#8B949E", size=11),
    )
    if "benchmark_btc_equity" in df_plot.columns:
        fig.add_trace(go.Scatter(x=x_axis, y=df_plot["benchmark_btc_equity"], mode="lines", name="BTC Buy & Hold ($)", line=dict(color="#F7931A", width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(x=x_axis, y=df_plot["total_equity_usd"], mode="lines", name="Mudra Paper Equity ($)", line=dict(color="#00F2FE", width=2.4)))
    fig.update_layout(**_base_chart_layout("Live Paper Portfolio vs. $10,000 BTC Buy & Hold", height=350), hovermode="x unified")
    fig.update_yaxes(title_text="Equity (USD)", gridcolor="#21262D", zerolinecolor="#30363D")
    fig.update_xaxes(title_text="Time (UTC)", gridcolor="#21262D", zerolinecolor="#30363D")
    return fig


def create_reconciliation_scatter(df: pd.DataFrame) -> Tuple[go.Figure, int]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "actual_price_at_t_plus_1" not in df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_chart_layout("No Reconciliation Data Available", height=350))
        return fig, 0

    df_plot = df.sort_values("timestamp").copy() if "timestamp" in df.columns else df.copy()
    outlier_mask = pd.Series(False, index=df_plot.index)
    if "actual_return_pct" in df_plot.columns:
        outlier_mask = df_plot["actual_return_pct"].abs().fillna(0.0) >= 10.0
    outlier_count = int(outlier_mask.sum())

    x_axis = df_plot["timestamp"] if "timestamp" in df_plot.columns else df_plot.index
    colors = ["#00C087" if c else "#FF3B69" for c in df_plot.get("direction_correct", [True] * len(df_plot))]
    pred_series = df_plot.get("predicted_price", pd.Series(0.0, index=df_plot.index)).fillna(0.0)
    actual_series = df_plot["actual_price_at_t_plus_1"].fillna(0.0)
    error_series = df_plot.get("absolute_error_usd", pd.Series(0.0, index=df_plot.index)).fillna(0.0)
    time_labels = [pd.to_datetime(t).strftime("%Y-%m-%d %H:%M UTC") if pd.notnull(t) else str(t) for t in x_axis]
    matches = df_plot.get("direction_correct", [True] * len(df_plot))

    # Break the line across >3h outages so missing hours never render as a fake diagonal bridge.
    line_x, line_y = [], []
    prev_ts = None
    for t_val, y_val in zip(x_axis, actual_series):
        cur_ts = pd.to_datetime(t_val, utc=True, errors="coerce")
        if prev_ts is not None and pd.notna(cur_ts) and (cur_ts - prev_ts).total_seconds() > 10800:
            line_x.append(None)
            line_y.append(None)
        line_x.append(t_val)
        line_y.append(y_val)
        if pd.notna(cur_ts):
            prev_ts = cur_ts

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", connectgaps=False, name="Actual Close (T+1h)", line=dict(color="#E6EDF3", width=1.6)))
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=pred_series,
            mode="markers",
            name="Forecast Target",
            marker=dict(size=7, color=colors, line=dict(width=0.8, color="#0E1117")),
            text=[
                f"Candle: {t}<br>Target: ${p:,.2f}<br>Actual: ${a:,.2f}<br>Error: ${e:,.2f}<br>Direction: {'MATCH' if c else 'MISS'}"
                for t, p, a, e, c in zip(time_labels, pred_series, actual_series, error_series, matches)
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(**_base_chart_layout("Realized BTC Close (T+1h) vs. Predicted Target", height=350), hovermode="closest")
    fig.update_yaxes(title_text="Price (USD)", gridcolor="#21262D", zerolinecolor="#30363D")
    fig.update_xaxes(title_text="Candle Time (UTC)", gridcolor="#21262D", zerolinecolor="#30363D")
    return fig, outlier_count


def create_benchmark_bar_chart(rows: List[Dict[str, Any]], mode: str = "accuracy") -> go.Figure:
    fig = go.Figure()
    if mode == "zero_shot_rmse":
        zs = [r for r in rows if r.get("Group") == "Zero-Shot TSFM" and r.get("RMSE Val") is not None]
        if not zs:
            fig.update_layout(**_base_chart_layout("Zero-Shot RMSE CSVs Unavailable", height=330))
            return fig
        naive_rmse = float(zs[0].get("Naive RMSE Ref") or 310.06)
        fig.add_trace(go.Bar(x=[r["Short Label"] for r in zs], y=[r["RMSE Val"] for r in zs], name="Zero-Shot RMSE", marker_color="#F7931A", text=[f"${r['RMSE Val']:.2f}" for r in zs], textposition="outside"))
        fig.add_hline(y=naive_rmse, line_dash="dash", line_color="#00C087", line_width=1.8)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Naive Persistence (${naive_rmse:.2f})", line=dict(color="#00C087", width=1.8, dash="dash")))
        fig.update_layout(**_base_chart_layout("Zero-Shot 500h RMSE (Lower Is Better)", height=360), showlegend=True)
        fig.update_yaxes(title_text="USD RMSE", range=[max(0.0, naive_rmse - 20.0), max(r["RMSE Val"] for r in zs) + 12.0], gridcolor="#21262D")
        return fig

    acc_rows = [r for r in rows if r.get("Acc Val") is not None]
    color_map = {"Baseline": "#6E7681", "Zero-Shot TSFM": "#F7931A", "Active": "#00F2FE", "Shadow": "#58A6FF"}
    fig.add_trace(
        go.Bar(
            x=[r["Short Label"] for r in acc_rows],
            y=[r["Acc Val"] for r in acc_rows],
            name="Directional Accuracy",
            marker_color=[color_map.get(r.get("Group", "Shadow"), "#58A6FF") for r in acc_rows],
            showlegend=False,
        )
    )
    for r in acc_rows:
        fig.add_annotation(
            x=r["Short Label"],
            y=r["Acc Val"],
            yshift=10,
            text=f"<b>{r['Acc Val']:.2f}%</b>",
            showarrow=False,
            font=dict(color="#F0F6FC", size=9),
            bgcolor="rgba(14,17,23,0.85)",
            borderpad=1,
        )
    fig.add_hline(y=50.0, line_dash="dot", line_color="#FF3B69", line_width=1.5, layer="below")
    fig.add_hline(y=CANONICAL_MAJORITY_DOWN_PCT, line_dash="dash", line_color="#D29922", line_width=1.5, layer="below")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="50.00% Coin Flip", line=dict(color="#FF3B69", width=1.6, dash="dot")))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"{CANONICAL_MAJORITY_DOWN_PCT:.2f}% Always-DOWN", line=dict(color="#D29922", width=1.6, dash="dash")))
    fig.update_layout(**_base_chart_layout("Directional Accuracy vs. Baselines", height=400), showlegend=True)
    fig.update_yaxes(title_text="Directional Accuracy (%)", range=[45.5, 55.6], gridcolor="#21262D")
    return fig


def create_shap_bar_chart(df: pd.DataFrame, target: str = "classifier", top_n: int = 15) -> go.Figure:
    col = "mean_abs_shap_classifier" if target == "classifier" else "mean_abs_shap_regressor"
    if df is None or df.empty or col not in df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_chart_layout("SHAP Feature CSV Unavailable", height=360))
        return fig

    work = df[["feature", col]].copy()
    total = float(work[col].sum())
    work["share_pct"] = (work[col] / total * 100.0) if total > 0 else 0.0
    work = work.sort_values(col, ascending=False).head(top_n).iloc[::-1]

    colors = ["#F7931A" if ("fng" in f or "onchain" in f) else "#58A6FF" for f in work["feature"]]
    fig = go.Figure(
        go.Bar(
            x=work["share_pct"],
            y=work["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in work["share_pct"]],
            textposition="outside",
        )
    )
    title_lbl = "Classifier" if target == "classifier" else "Regressor"
    fig.update_layout(**_base_chart_layout(f"M1 TreeSHAP — {title_lbl} (Top {top_n})", height=430), showlegend=False)
    fig.update_xaxes(title_text="Share of Total Mean |SHAP| (%)", gridcolor="#21262D", range=[0, max(float(work["share_pct"].max()) * 1.22, 1.0)])
    fig.update_yaxes(tickfont=dict(size=11))
    return fig


def create_backtest_sweep_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df is None or df.empty:
        fig.update_layout(**_base_chart_layout("Backtest Comparison CSV Unavailable", height=350))
        return fig

    colors = {"LogisticRegression": "#58A6FF", "SVC": "#00C087", "XGBoost": "#F7931A"}
    for model_name, grp in df.groupby("model"):
        g = grp.sort_values("threshold")
        fig.add_trace(
            go.Scatter(
                x=g["threshold"],
                y=g["total_return_pct"],
                mode="lines+markers",
                name=str(model_name),
                line=dict(color=colors.get(str(model_name), "#E6EDF3"), width=2.2),
                text=[f"{model_name} @ {t:.2f}<br>Return: {r:+.2f}%<br>Trades: {int(n)}" for t, r, n in zip(g["threshold"], g["total_return_pct"], g["num_trades"])],
                hoverinfo="text",
            )
        )
    bh_ret = float(df["buy_hold_return_pct"].iloc[0]) if "buy_hold_return_pct" in df.columns else -45.94
    fig.add_hline(y=bh_ret, line_dash="dash", line_color="#FF3B69", annotation_text=f"BTC Buy & Hold ({bh_ret:+.1f}%)", annotation_position="bottom right", annotation_font=dict(color="#FF3B69", size=10))
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6E7681")
    fig.update_layout(**_base_chart_layout("Fee-Churn Proof: 0.20% Round-Trip Return vs. Confidence Cutoff", height=360))
    fig.update_xaxes(title_text="Probability Threshold", gridcolor="#21262D")
    fig.update_yaxes(title_text="Net Return (%)", gridcolor="#21262D")
    return fig


def create_walk_forward_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df is None or df.empty:
        fig.update_layout(**_base_chart_layout("Walk-Forward CSV Unavailable", height=350))
        return fig

    labels = [f"W{int(w)} ({str(s)[:7]})" for w, s in zip(df["window"], df["period_start"])]
    fig.add_trace(go.Bar(x=labels, y=df["total_return_pct"], name="LogReg @ 0.68 (%)", marker_color="#00F2FE"))
    fig.add_trace(go.Bar(x=labels, y=df["buy_hold_return_pct"], name="BTC Buy & Hold (%)", marker_color="#F7931A"))
    fig.update_layout(**_base_chart_layout("5-Window Walk-Forward Test (Beat Buy & Hold in 1 / 5 Windows)", height=360), barmode="group")
    fig.update_yaxes(title_text="Period Return (%)", gridcolor="#21262D")
    return fig


def create_horizontal_count_chart(df: pd.DataFrame, label_col: str, count_col: str, title: str, color: str = "#58A6FF") -> go.Figure:
    fig = go.Figure()
    if df is None or df.empty:
        fig.update_layout(**_base_chart_layout(title, height=280))
        return fig
    work = df.sort_values(count_col, ascending=True)
    max_val = max(1, int(work[count_col].max()))
    fig.add_trace(go.Bar(x=work[count_col], y=work[label_col], orientation="h", marker_color=color, text=work[count_col], textposition="outside", cliponaxis=False))
    fig.update_layout(**_base_chart_layout(title, height=max(260, 42 * len(work) + 120)), showlegend=False)
    fig.update_xaxes(title_text="Count", gridcolor="#21262D", range=[0, max_val * 1.22])
    return fig


@st.cache_resource
def load_models() -> Tuple[Any, Any, Dict[str, Dict[str, Any]], Optional[str]]:
    try:
        reg = model_loader.load_verified_model(REGRESSOR_MODEL_PATH, REGRESSOR_MODEL_SHA256)
        clf = model_loader.load_verified_model(CLASSIFIER_MODEL_PATH, CLASSIFIER_MODEL_SHA256)
        try:
            registered = model_loader.get_registered_models()
        except Exception as reg_exc:
            logger.warning("Registered model discovery failed: %s", type(reg_exc).__name__)
            registered = {}
        return reg, clf, registered, None
    except Exception as exc:
        logger.warning("Active model load failed: %s", type(exc).__name__)
        return None, None, {}, f"Active model verification failed ({type(exc).__name__})."


def format_signed_usd(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "Unavailable"
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.{decimals}f}"


def check_feed_staleness(df: pd.DataFrame, max_lag_hours: float = 3.0) -> Tuple[bool, float]:
    if df is None or df.empty:
        return True, 0.0
    latest_ts = pd.to_datetime(df["timestamp"].iloc[-1], utc=True)
    lag = max(0.0, (datetime.now(timezone.utc) - latest_ts).total_seconds() / 3600.0)
    return (lag > max_lag_hours or df.attrs.get("source") == "local_fallback", lag)


def generate_live_forecast(
    live_df: pd.DataFrame,
    reg_model: Any,
    clf_model: Any,
    is_stale: bool = False,
    precomputed_features: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if is_stale or live_df is None or live_df.empty or reg_model is None or len(live_df) < 35:
        return None
    try:
        sample_input = precomputed_features if precomputed_features is not None else fe.extract_features_for_inference(live_df)
        recent = live_df.iloc[-1]
        curr_price = float(recent["close"])
        candle_range = float(recent["high"] - recent["low"])
        spread = (candle_range / curr_price) * 100.0 if curr_price > 0 else 0.0
        taker_raw = recent.get("taker_buy_ratio")
        taker = float(taker_raw) if pd.notna(taker_raw) else None

        raw_pred_ret = float(fe.predict_with_validation(reg_model, sample_input, model_type="regressor")[0])
        pred_ret_pct = raw_pred_ret * 100.0
        pred_move = curr_price * raw_pred_ret
        cleared = abs(pred_ret_pct) >= MIN_HURDLE_PCT

        prob_up, prob_down = 50.0, 50.0
        direction = "UP" if pred_ret_pct >= 0 else "DOWN"
        if clf_model:
            clf_df = fe.validate_inference_features(sample_input, model_type="classifier")
            code = int(fe.predict_with_validation(clf_model, clf_df, model_type="classifier")[0])
            direction = "UP" if code == 1 else "DOWN"
            if hasattr(clf_model, "predict_proba"):
                probs = fe.predict_proba_with_validation(clf_model, clf_df)[0]
                prob_down, prob_up = float(probs[0]) * 100.0, float(probs[1]) * 100.0

        badge = "SIDEWAYS (CHOP)" if not cleared else ("BULLISH (UP)" if direction == "UP" else "BEARISH (DOWN)")
        return {
            "raw_pred_ret": raw_pred_ret, "pred_ret_pct": pred_ret_pct, "pred_dollar_move": pred_move,
            "pred_target": curr_price + pred_move, "cleared_hurdle": cleared, "direction_label": direction,
            "direction_badge": badge, "prob_up": prob_up, "prob_down": prob_down, "taker": taker,
            "spread_pct": spread, "candle_range_usd": candle_range, "hurdle_dollar_min": curr_price * (MIN_HURDLE_PCT / 100.0),
            "current_price": curr_price, "features": sample_input,
        }
    except Exception as exc:
        logger.warning("Active live forecast failed: %s", type(exc).__name__)
        return None


@st.cache_data(ttl=60)
def fetch_live_btc_ticker_price(fallback_price: Optional[float] = None) -> Optional[float]:
    for url in (
        "https://data-api.binance.vision/api/v3/ticker/price?symbol=BTCUSDT",
        "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT",
    ):
        try:
            resp = requests.get(url, timeout=3.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "price" in data:
                    return float(data["price"])
        except Exception:
            pass
    return float(fallback_price) if (fallback_price is not None and float(fallback_price) > 0) else None


def generate_registered_model_forecast(
    live_df: pd.DataFrame,
    model_version: str,
    model_spec: Dict[str, Any],
    precomputed_features: Optional[Dict[str, Any]] = None,
    is_stale: bool = False,
) -> Optional[Dict[str, Any]]:
    if is_stale or live_df is None or live_df.empty or not model_spec or len(live_df) < 35:
        return None
    reg_m = model_spec.get("regressor")
    clf_m = model_spec.get("classifier")
    if reg_m is None:
        return None
    try:
        m_data = model_spec.get("manifest_data") or {}
        c_feats = model_spec.get("classifier_features") or m_data.get("classifier_features") or model_spec.get("features", [])
        r_feats = model_spec.get("regressor_features") or m_data.get("regressor_features") or c_feats
        f_dict = dict(precomputed_features if precomputed_features is not None else fe.extract_features_for_inference(live_df))
        # Model 3 uses true 10-period SMA distance while keeping the 5-period feature intact for Model 2.
        if str(model_version).startswith("lgbm_v3") and "sma_10_true_dist_pct" in f_dict:
            f_dict["sma_10_dist_pct"] = f_dict["sma_10_true_dist_pct"]
        if not r_feats or fe.missing_required_features(f_dict, r_feats):
            return None
        reg_inp = pd.DataFrame([{k: float(f_dict[k]) for k in r_feats}])
        pred_ret = float(reg_m.predict(reg_inp)[0])
        curr_price = float(live_df["close"].iloc[-1])
        pred_move = curr_price * pred_ret

        prob_up, prob_down = 50.0, 50.0
        pred_dir = "UP" if pred_ret >= 0.0 else "DOWN"
        if clf_m is not None and c_feats and not fe.missing_required_features(f_dict, c_feats):
            clf_inp = reg_inp if c_feats == r_feats else pd.DataFrame([{k: float(f_dict[k]) for k in c_feats}])
            if hasattr(clf_m, "predict_proba"):
                probs = clf_m.predict_proba(clf_inp)[0]
                prob_down, prob_up = float(probs[0]) * 100.0, float(probs[1]) * 100.0
                pred_dir = "UP" if prob_up >= 50.0 else "DOWN"
            elif hasattr(clf_m, "predict"):
                pred_c = int(clf_m.predict(clf_inp)[0])
                pred_dir = "UP" if pred_c == 1 else "DOWN"
                prob_up, prob_down = (60.0, 40.0) if pred_c == 1 else (40.0, 60.0)

        return {
            "pred_target": curr_price + pred_move,
            "pred_dollar_move": pred_move,
            "pred_ret_pct": pred_ret * 100.0,
            "direction_label": pred_dir,
            "prob_up": prob_up,
            "prob_down": prob_down,
        }
    except Exception as exc:
        logger.warning("Registered forecast failed for %s: %s", model_version, type(exc).__name__)
        return None


def format_model_display_name(model_version: str) -> str:
    m_str = str(model_version or "").strip()
    mapping = {
        "xgb_onnx_v1.0.0": "Model 1 (xgb_onnx_v1.0.0)",
        "xgb_v1": "Model 1 (xgb_onnx_v1.0.0)",
        "xgb_v2.0.0": "Model 2 (xgb_v2.0.0)",
        "lgbm_v3.0.0": "Model 3 (lgbm_v3.0.0)",
    }
    if m_str in mapping:
        return mapping[m_str]
    if "v1" in m_str:
        return f"Model 1 ({m_str})"
    if "v2" in m_str:
        return f"Model 2 ({m_str})"
    if "v3" in m_str or "lgbm" in m_str:
        return f"Model 3 ({m_str})"
    return m_str


def sort_models_for_display(registered_dict: Dict[str, Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    def sort_key(item):
        ver, spec = item
        v = str(ver).lower()
        if "v1" in v or spec.get("status") == "ACTIVE":
            order = 1
        elif "v2" in v:
            order = 2
        elif "v3" in v:
            order = 3
        elif "v4" in v:
            order = 4
        else:
            order = 99
        return (order, ver)
    return sorted(registered_dict.items(), key=sort_key)


def get_model_card_title(model_version: str, spec: Dict[str, Any]) -> str:
    ver = str(model_version).strip()
    if ver in ("xgb_onnx_v1.0.0", "xgb_v1"):
        return "Model 1 (Active XGBoost v1)"
    if ver == "xgb_v2.0.0":
        return "Model 2 (Shadow XGBoost v2)"
    if ver == "lgbm_v3.0.0":
        return "Model 3 (Shadow LightGBM v3)"
    disp = format_model_display_name(ver)
    tag = "Active" if spec.get("status") == "ACTIVE" else "Candidate"
    return f"{disp} ({tag})"


def get_model_benchmark_caption(model_version: str, spec: Dict[str, Any]) -> str:
    m_data = spec.get("manifest_data") or {}
    met = spec.get("metrics", {})
    clf_feats = spec.get("classifier_features") or m_data.get("classifier_features") or spec.get("features", [])
    reg_feats = spec.get("regressor_features") or m_data.get("regressor_features") or clf_feats
    if len(clf_feats) != len(reg_feats):
        feat_str = f"{len(clf_feats)} Clf / {len(reg_feats)} Reg"
    elif str(model_version).startswith("lgbm_v3"):
        feat_str = f"{len(clf_feats)} Stationary + Platt"
    else:
        feat_str = f"{len(clf_feats)} Features"

    acc = f"{met['holdout_accuracy'] * 100:.2f}%" if "holdout_accuracy" in met else None
    ll = f"{met['holdout_log_loss']:.4f}" if "holdout_log_loss" in met else None
    if acc and ll:
        return f"Holdout: {acc} acc · {ll} log-loss · {feat_str}"
    return f"Registered · {feat_str}"


def build_live_council_payload(current_price: float, live_forecast: Dict[str, Any], live_df: Optional[pd.DataFrame] = None):
    current_price = float(current_price)
    expected_ret = float(live_forecast.get("pred_ret_pct", 0.0))
    c_dir = live_forecast.get("direction_label", "UP")
    confidence = float(live_forecast.get("prob_up", 50.0)) / 100.0 if c_dir == "UP" else float(live_forecast.get("prob_down", 50.0)) / 100.0
    vol_spread = max(0.002, float(live_forecast.get("spread_pct") or 0.2) / 100.0)
    taker_raw = live_forecast.get("taker")
    taker = float(taker_raw) if taker_raw is not None else None
    order_bias = "UNAVAILABLE" if taker is None else ("BUYER_AGGRESSION" if taker > 0.52 else ("SELLER_AGGRESSION" if taker < 0.48 else "NEUTRAL"))

    feat_dict = live_forecast.get("features") if isinstance(live_forecast.get("features"), dict) else {}
    volume = float(live_df["volume"].iloc[-1]) if live_df is not None and not live_df.empty and "volume" in live_df.columns else feat_dict.get("volume")
    rsi = feat_dict.get("rsi")
    if rsi is None and live_df is not None and not live_df.empty and "rsi" in live_df.columns:
        rsi = float(live_df["rsi"].iloc[-1])

    clears = bool(abs(expected_ret) >= MIN_HURDLE_PCT)
    direction = "SIDEWAYS" if not clears else ("UP" if expected_ret >= 0 else "DOWN")
    m_data = {"close": current_price, "high": current_price * (1 + vol_spread / 2), "low": current_price * (1 - vol_spread / 2), "volume": volume, "taker_buy_ratio": taker}
    t_data = {"volatility_spread": vol_spread, "volatility_range_pct": round(vol_spread * 100, 3), "order_flow_bias": order_bias}
    if rsi is not None:
        t_data["rsi_estimate"] = float(rsi)
    if feat_dict:
        t_data = {**feat_dict, **t_data}
    f_data = {"expected_return_pct": expected_ret, "predicted_dollar_move": round(current_price * (expected_ret / 100.0), 2), "clears_hurdle": clears, "confidence": confidence, "direction": direction}
    return m_data, t_data, f_data


def format_portfolio_rationale(row) -> str:
    act = str(row.get("action", "")).upper().strip()
    btc_bal = float(row.get("btc_balance", 0.0) or 0.0)
    exec_price = float(row.get("execution_price", 0.0) or 0.0)
    notes = str(row.get("notes", "") or "")

    if act == "BUY":
        return f"Buy Order Executed: Allocated {float(row.get('btc_amount', 0.0)):.4f} BTC at ${exec_price:,.2f} on approved bullish signal."
    if act == "SELL":
        return f"Sell Order Executed: Closed position at ${exec_price:,.2f}."
    if act == "INITIAL_DEPOSIT":
        return "Initial Deposit: Virtual bankroll of $10,000.00 USDT allocated for forward testing."
    if act == "HOLD":
        if btc_bal > 0:
            btc_val = btc_bal * exec_price
            return f"Holding Active Position: {btc_bal:.4f} BTC (${btc_val:,.2f} value) held at BTC ${exec_price:,.2f}."
        if "Sub-hurdle fee drag" in notes or "Fee hurdle" in notes:
            return f"Capital Preserved: Expected move is below {MIN_HURDLE_PCT:.2f}% round-trip fee hurdle."
        if "Risk Veto" in notes or "veto" in notes.lower():
            return "Risk Veto: Trade prevented by Risk Critic to protect capital."
        price_clause = f" at BTC ${exec_price:,.2f}" if exec_price > 0 else ""
        return f"Capital Preserved: Sideways chop{price_clause}; preserving cash until high-conviction setup."
    return notes or "Execution logged."


def format_economic_result(row, friction_pct: float = ROUND_TRIP_FRICTION_PCT) -> str:
    pred_ret = float(row.get("predicted_return_pct") or 0.0)
    act_ret = float(row.get("actual_return_pct") or 0.0)
    pred_dir = str(row.get("direction_predicted") or "").upper().strip() or ("UP" if pred_ret >= 0 else "DOWN")

    if abs(pred_ret) < friction_pct:
        if abs(act_ret) >= friction_pct * 2:
            return f"CASH (0.00% · missed {act_ret:+.2f}%)"
        return "HELD CASH (0.00%)"

    gross_ret = act_ret if pred_dir == "UP" else -act_ret
    net_ret = gross_ret - friction_pct
    return f"WIN ({net_ret:+.2f}% net)" if net_ret > 0 else f"LOSS ({net_ret:+.2f}% net)"


def format_ground_truth_diagnosis(row) -> str:
    diag = row.get("diagnosis_summary")
    if pd.notna(diag) and str(diag).strip():
        return str(diag).strip()
    pred_ret = float(row.get("predicted_return_pct", 0.0) or 0.0)
    act_ret = float(row.get("actual_return_pct", 0.0) or 0.0)
    diff = float(row.get("absolute_error_usd", 0.0) or 0.0)
    dir_ok = bool(row.get("direction_correct", False))
    hurdle = MIN_HURDLE_PCT

    if not dir_ok:
        if diff < 100.0:
            return "Sideways Noise: Sub-$100 drift; fee hurdle protected capital."
        return f"Direction Error: Forecasted {'UP' if pred_ret >= 0 else 'DOWN'}, market moved {'UP' if act_ret >= 0 else 'DOWN'} (${diff:,.0f} gap)."
    if abs(pred_ret) < hurdle and abs(act_ret) >= hurdle and diff >= 150.0:
        return f"Opportunity Loss: Actual move {act_ret:+.2f}% (${diff:,.0f} gap); forecast was sub-hurdle ({pred_ret:+.2f}%)."
    if abs(pred_ret) >= hurdle and abs(act_ret) >= hurdle:
        return f"Tradable Match: Both predicted ({pred_ret:+.2f}%) and actual ({act_ret:+.2f}%) cleared {hurdle:.2f}% fee hurdle."
    return f"Noise Filtered: Sub-hurdle move ({act_ret:+.2f}%); held cash."


@st.cache_data(ttl=3600)
def load_benchmark_leaderboard() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = [
        {
            "Model": "Naive Persistence",
            "Short Label": "Persistence",
            "Group": "Baseline",
            "Role": "Price Baseline",
            "Schema": "P(t+1) = P(t)",
            "Dir Acc": f"{CANONICAL_NAIVE_PERSISTENCE_DIR_PCT:.2f}%*",
            "Acc Val": CANONICAL_NAIVE_PERSISTENCE_DIR_PCT,
            "Log-Loss": "0.6931",
            "Brier": "0.2500",
            "ROC-AUC": "0.5000",
            "Spearman IC": "0.0000",
            "Return MAE": f"{CANONICAL_NAIVE_MAE:.6f}",
            "USD RMSE": f"${CANONICAL_NAIVE_RMSE_USD:.2f}",
            "Status": "Benchmark (Best RMSE)",
        },
        {
            "Model": "Majority Class (Always-DOWN)",
            "Short Label": "Always-DOWN",
            "Group": "Baseline",
            "Role": "Direction Baseline",
            "Schema": "Constant class 0",
            "Dir Acc": f"{CANONICAL_MAJORITY_DOWN_PCT:.2f}%",
            "Acc Val": CANONICAL_MAJORITY_DOWN_PCT,
            "Log-Loss": "-",
            "Brier": "-",
            "ROC-AUC": "0.5000",
            "Spearman IC": "-",
            "Return MAE": "-",
            "USD RMSE": "-",
            "Status": "Class Prior Baseline",
        },
    ]

    results_dir = ROOT_DIR / "data" / "results"
    for label, fname in ZERO_SHOT_FILES:
        fpath = results_dir / fname
        if not fpath.is_file():
            continue
        try:
            zdf = pd.read_csv(fpath)
            err = zdf["actual"] - zdf["predicted"]
            n_err = zdf["actual"] - zdf["prev_close"]
            rmse = math.sqrt(float((err ** 2).mean()))
            n_rmse = math.sqrt(float((n_err ** 2).mean()))
            acc = float((((zdf["predicted"] - zdf["prev_close"]) >= 0) == ((zdf["actual"] - zdf["prev_close"]) >= 0)).mean() * 100.0)
            rows.append({
                "Model": f"{label} (500h)",
                "Short Label": label.split()[1],
                "Group": "Zero-Shot TSFM",
                "Role": "Zero-Shot Eval",
                "Schema": "512h raw price",
                "Dir Acc": f"{acc:.2f}%",
                "Acc Val": acc,
                "Log-Loss": "-",
                "Brier": "-",
                "ROC-AUC": "-",
                "Spearman IC": "-",
                "Return MAE": "-",
                "USD RMSE": f"${rmse:.2f} (vs ${n_rmse:.2f})",
                "RMSE Val": rmse,
                "Naive RMSE Ref": n_rmse,
                "Status": "Rejected (Lost to Naive)",
            })
        except Exception as exc:
            logger.warning("Failed to read %s: %s", fname, type(exc).__name__)

    gates_rows: List[Dict[str, Any]] = []
    models_dir = ROOT_DIR / "artifacts" / "models"
    for mf in sorted(models_dir.glob("*manifest*.json")) if models_dir.exists() else []:
        try:
            m_data = json.loads(mf.read_text(encoding="utf-8"))
            ver = str(m_data.get("model_version", mf.stem))
            met = m_data.get("metrics", {})
            c_feats = m_data.get("classifier_features") or m_data.get("features", [])
            r_feats = m_data.get("regressor_features") or c_feats
            schema = f"{len(c_feats)} Clf / {len(r_feats)} Reg" if len(c_feats) != len(r_feats) else f"{len(c_feats)} features"
            mae_val = met.get("holdout_mae", met.get("holdout_return_mae"))
            is_active = "ACTIVE" in str(m_data.get("status", "")).upper()
            short_lbl = "Model 1 (XGB)" if ver.startswith("xgb_onnx_v1") else ("Model 2 (XGB)" if ver.startswith("xgb_v2") else ("Model 3 (LGBM)" if ver.startswith("lgbm_v3") else ver))
            rows.append({
                "Model": format_model_display_name(ver),
                "Short Label": short_lbl,
                "Group": "Active" if is_active else "Shadow",
                "Role": "Active Production" if is_active else "Shadow Candidate",
                "Schema": schema,
                "Dir Acc": f"{met['holdout_accuracy'] * 100:.2f}%" if "holdout_accuracy" in met else "-",
                "Acc Val": float(met["holdout_accuracy"] * 100.0) if "holdout_accuracy" in met else None,
                "Log-Loss": f"{met['holdout_log_loss']:.4f}" if "holdout_log_loss" in met else "-",
                "Brier": f"{met['holdout_brier_score']:.4f}" if "holdout_brier_score" in met else "-",
                "ROC-AUC": f"{met['holdout_roc_auc']:.4f}" if "holdout_roc_auc" in met else "-",
                "Spearman IC": f"{met['holdout_spearman_ic']:+.4f}" if "holdout_spearman_ic" in met else "-",
                "Return MAE": f"{float(mae_val):.6f}" if mae_val is not None else "-",
                "USD RMSE": f"${met['model_price_rmse']:.2f}" if "model_price_rmse" in met else "-",
                "Status": str(m_data.get("status", "CANDIDATE")),
            })
            if isinstance(m_data.get("promotion_gates"), dict):
                for gate_name, verdict in m_data["promotion_gates"].items():
                    clean_gate = gate_name.replace("_", " ").title()
                    clean_verdict = str(verdict).replace("0.003198", f"{CANONICAL_NAIVE_MAE:.6f} canonical")
                    gates_rows.append({"Model": format_model_display_name(ver), "Gate": clean_gate, "Result": clean_verdict})
        except Exception as exc:
            logger.warning("Failed to parse manifest %s: %s", mf.name, type(exc).__name__)
    return rows, gates_rows


@st.cache_data(ttl=3600)
def load_shap_importance() -> pd.DataFrame:
    p = Path(SHAP_IMPORTANCE_CSV_PATH)
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_backtest_comparison() -> pd.DataFrame:
    p = ROOT_DIR / "data" / "results" / "model_comparison_backtest.csv"
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_walk_forward_results() -> pd.DataFrame:
    p = ROOT_DIR / "data" / "results" / "walk_forward_validation.csv"
    return pd.read_csv(p) if p.is_file() else pd.DataFrame()


@st.cache_data(ttl=300, show_spinner="Loading hourly market candles...")
def fetch_live_market_candles(symbol: str = "BTCUSDT") -> pd.DataFrame:
    try:
        df = fetch_historical_candles(symbol=symbol, limit=100)
        if df is not None and not df.empty and ("fng_value" not in df.columns or "onchain_num_tx" not in df.columns):
            try:
                from src.data_preprocessing import enrich_candles_with_macro
                df = enrich_candles_with_macro(df)
            except Exception:
                pass
        return df
    except Exception:
        empty = pd.DataFrame()
        empty.attrs["error"] = "Market feed unavailable"
        return empty


def _summarize_telemetry_breakdown(breakdown_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not breakdown_rows:
        return {"total_calls": 0, "success_rate_pct": None, "avg_latency_ms": 0.0, "query_failed": False}
    total = sum(int(r.get("Calls") or 0) for r in breakdown_rows)
    if total <= 0:
        return {"total_calls": 0, "success_rate_pct": None, "avg_latency_ms": 0.0, "query_failed": False}
    successes = sum(int(r.get("Calls") or 0) for r in breakdown_rows if 200 <= int(r.get("Status") or 0) < 400)
    weighted_lat = sum(int(r.get("Calls") or 0) * float(r.get("Avg ms") or 0.0) for r in breakdown_rows)
    return {
        "total_calls": total,
        "success_rate_pct": round((successes / total) * 100.0, 1),
        "avg_latency_ms": round(weighted_lat / total, 1),
        "query_failed": False,
    }


def _compute_live_portfolio_kpis(port_kpis: Dict[str, Any], current_price: Optional[float]) -> Dict[str, Any]:
    cash_bal = float(port_kpis.get("cash_balance") or 0.0)
    btc_bal = float(port_kpis.get("btc_balance") or 0.0)
    price_f = float(current_price) if (current_price and current_price > 0) else float(port_kpis.get("current_btc_price") or 0.0)
    btc_val = btc_bal * price_f if (btc_bal > 0 and price_f > 0) else float(port_kpis.get("btc_position_value_usd") or 0.0)
    total_equity = (cash_bal + btc_val) if (btc_bal > 0 and price_f > 0) else float(port_kpis.get("total_equity_usd") or 0.0)

    bench_eq = float(port_kpis.get("benchmark_btc_equity") or INITIAL_CAPITAL_USD)
    cached_px = float(port_kpis.get("current_btc_price") or 0.0)
    if price_f > 0 and cached_px > 0:
        bench_eq = bench_eq * (price_f / cached_px)

    if "benchmark_btc_equity" in port_kpis or (price_f > 0 and cached_px > 0):
        alpha_usd = total_equity - bench_eq
        alpha_pct = ((total_equity - bench_eq) / bench_eq) * 100.0 if bench_eq > 0 else 0.0
    else:
        alpha_usd = float(port_kpis.get("alpha_usd") or 0.0)
        alpha_pct = float(port_kpis.get("alpha_pct") or 0.0)

    pnl_diff = total_equity - INITIAL_CAPITAL_USD
    pnl_pct = (pnl_diff / INITIAL_CAPITAL_USD) * 100.0
    return {
        "cash_balance": cash_bal, "btc_balance": btc_bal, "btc_val": btc_val,
        "total_equity": total_equity, "pnl_diff": pnl_diff, "pnl_pct": pnl_pct,
        "realized_pnl": float(port_kpis.get("realized_pnl_usd") or 0.0),
        "bench_eq": bench_eq, "alpha_usd": alpha_usd, "alpha_pct": alpha_pct,
        "total_trades": int(port_kpis.get("total_trades") or 0),
    }


@st.cache_data(ttl=1800, show_spinner="Loading PostgreSQL telemetry...")
def fetch_cloud_database_state() -> Dict[str, Any]:
    # Cache PostgreSQL telemetry for 30m with minimal columns/rows to stay well under Neon's 5 GB/mo egress cap.
    fallback = {
        "db_ok": False, "db_ver": "Offline", "db_lat": 0.0, "db_error": "Database unavailable",
        "ticks_df": pd.DataFrame(), "rec_df": pd.DataFrame(), "rec_kpis": {}, "latest_audit": None,
        "port_df": pd.DataFrame(), "port_kpis": {},
        "api_telemetry": {"total_calls": 0, "success_rate_pct": None, "avg_latency_ms": 0.0},
        "model_counts": {}, "model_live_stats": [], "error_tags": [], "postmortems": [],
        "telemetry_breakdown": [], "council_breakdown": [], "registry_summary": [],
    }
    try:
        db_ok, db_ver, db_lat = test_connection()
        if not db_ok:
            return fallback
        ticks_df = get_latest_market_ticks(limit=5)
        port_price = float(ticks_df["close"].iloc[-1]) if not ticks_df.empty else None
        breakdown = get_api_telemetry_breakdown(hours=24)
        return {
            "db_ok": True, "db_ver": db_ver, "db_lat": db_lat, "db_error": None,
            "ticks_df": ticks_df,
            "rec_df": get_reconciliation_history(limit=150),
            "rec_kpis": get_reconciliation_kpis(lookback_hours=168),
            "latest_audit": get_latest_council_audit(),
            "port_df": get_portfolio_history(limit=168),
            "port_kpis": get_portfolio_kpis(current_price=float(port_price)) if port_price else {},
            "api_telemetry": _summarize_telemetry_breakdown(breakdown),
            "model_counts": get_model_reconciled_counts(),
            "model_live_stats": get_model_live_stats(),
            "error_tags": get_error_tag_breakdown(),
            "postmortems": get_latest_hourly_postmortems(limit=3),
            "telemetry_breakdown": breakdown,
            "council_breakdown": get_council_audit_breakdown(),
            "registry_summary": get_registry_summary(),
        }
    except Exception:
        fallback["db_error"] = "Database unavailable"
        return fallback


@st.cache_data(ttl=1800)
def fetch_model_reconciliation_kpis(model_version: str) -> Dict[str, Any]:
    return get_reconciliation_kpis(lookback_hours=168, model_version=model_version)


@st.cache_data(ttl=1800)
def fetch_model_error_tags(model_version: Optional[str] = None) -> List[Dict[str, Any]]:
    return get_error_tag_breakdown(model_version=model_version)


@st.cache_data(ttl=900, show_spinner="Fetching live derivatives & news...")
def fetch_cached_mcp_context(limit: int = 3) -> Dict[str, Any]:
    return fetch_mcp_context(limit=limit, timeout_sec=20.0, include_errors=False)


@st.cache_data(ttl=900, show_spinner="Querying local MiniLM RAG...")
def fetch_cached_rag_proof(query_text: str, n_results: int = 3) -> Dict[str, Any]:
    # Public dashboard strictly uses zero-cost local CPU MiniLM embeddings (never keyed Gemini embeddings).
    try:
        rag_agent = get_rag_agent(allow_gemini=False)
        rag_col = getattr(rag_agent, "local_collection", None)
        if not rag_col:
            return {
                "available": False,
                "error": "Local RAG memory store unavailable.",
                "neon_error": bool(getattr(rag_agent, "last_neon_error", None)),
            }
        if getattr(rag_agent, "last_error", None) is not None:
            rag_agent.last_error = None
        retrieved = query_similar_error_memories(query_text, n_results=n_results, allow_gemini=False)
        if getattr(rag_agent, "last_error", None):
            return {
                "available": False,
                "error": "Local RAG memory store unavailable.",
                "neon_error": bool(getattr(rag_agent, "last_neon_error", None)),
            }
        total_docs = rag_col.count()
        all_ids = rag_col.get(include=[]).get("ids", [])
        neon_docs = len([i for i in all_ids if str(i).startswith(("neon_pred_", "reconciled_tick_"))])
        local_fn = getattr(rag_agent, "embedding_fn", None)
        local_mode = getattr(local_fn, "last_embedding_mode", "local_minilm")
        return {
            "available": True,
            "total_docs": total_docs,
            "neon_docs": neon_docs,
            "rule_docs": max(0, total_docs - neon_docs),
            "retrieved": retrieved,
            "embedding_mode": local_mode,
            "cooldown_remaining_sec": 0,
            "neon_error": bool(getattr(rag_agent, "last_neon_error", None)),
            "rag_error": bool(getattr(rag_agent, "last_error", None)),
        }
    except Exception:
        return {"available": False, "error": "Local RAG memory store unavailable."}


def _render_sidebar(db_state: Dict[str, Any], live_market_df: pd.DataFrame, is_stale: bool, lag_h: float) -> bool:
    st.sidebar.title("Mudra BTC AI")
    st.sidebar.caption(f"v{APP_VERSION} · Read-only public view")
    st.sidebar.divider()
    st.sidebar.subheader("System Status")

    is_pg = bool(db_state["db_ok"] and "postgres" in str(db_state.get("db_ver", "")).lower())
    if is_pg:
        st.sidebar.success(f"PostgreSQL DB: Connected ({db_state['db_lat']:.0f}ms)")
    elif db_state["db_ok"]:
        st.sidebar.warning("Local SQLite DB active (set DATABASE_URL for continuous PostgreSQL history).")
    else:
        st.sidebar.warning("Database offline.")

    if is_stale:
        st.sidebar.warning(f"Market Feed: Stale ({lag_h:.0f}h lag)" if not live_market_df.empty else "Market Feed: Offline")
    elif not live_market_df.empty:
        st.sidebar.success("Market Feed: Binance Vision (1h)")
    else:
        st.sidebar.error("Market Feed: Offline")

    api_tel = db_state.get("api_telemetry", {})
    if api_tel.get("total_calls", 0) > 0 and api_tel.get("success_rate_pct") is not None:
        st.sidebar.caption(f"24h API Health: {api_tel['success_rate_pct']:.1f}% OK · Avg {api_tel['avg_latency_ms']:.0f}ms")
    else:
        st.sidebar.caption("24h API Health: Collecting...")

    st.sidebar.divider()
    st.sidebar.markdown(
        "[GitHub Repository](https://github.com/MohitSingh-2335/Mudra)  \n"
        "[Model Ledger](https://github.com/MohitSingh-2335/Mudra/blob/main/docs/reports/model_evolution_ledger.md)  \n"
        "[Architecture ADRs](https://github.com/MohitSingh-2335/Mudra/blob/main/docs/TECH_DECISIONS.md)"
    )
    st.sidebar.caption("No write buttons, trading triggers, or keyed Gemini calls run in this public app. Operational telemetry lives in Tab 5.")
    return is_pg


def _build_live_model_strip(
    sorted_models: List[Tuple[str, Dict[str, Any]]],
    forecasts_by_ver: Dict[str, Optional[Dict[str, Any]]],
    model_counts: Dict[str, int],
    rec_df_cache: pd.DataFrame,
    current_price: Optional[float],
) -> List[Dict[str, Any]]:
    strip_rows = []
    for m_ver, m_spec in sorted_models:
        f_res = forecasts_by_ver.get(m_ver)
        role = "Active" if "ACTIVE" in str(m_spec.get("status", "")).upper() else "Shadow"
        eval_cnt = int(model_counts[m_ver]) if m_ver in model_counts else (
            int((rec_df_cache["model_version"] == m_ver).sum())
            if (not rec_df_cache.empty and "model_version" in rec_df_cache.columns)
            else 0
        )
        ret_pct = f_res.get("pred_ret_pct") if f_res else None
        hurdle_state = (
            "Standby"
            if ret_pct is None
            else ("CLEARED" if abs(float(ret_pct)) >= MIN_HURDLE_PCT else f"SUB-HURDLE (<{MIN_HURDLE_PCT:.2f}%)")
        )
        strip_rows.append({
            "Model": format_model_display_name(m_ver),
            "Role": role,
            "Last Close": f"${current_price:,.2f}" if current_price else "-",
            "Target (T+1h)": f"${f_res['pred_target']:,.2f}" if f_res else "-",
            "Pred Return": f"{ret_pct:+.3f}%" if ret_pct is not None else "-",
            "Hurdle Check": hurdle_state,
            "Dir / P(UP)": f"{f_res['direction_label']} ({f_res['prob_up']:.1f}%)" if f_res else "-",
            "Live Hours": f"{eval_cnt:,}" if eval_cnt > 0 else "0",
        })
    return strip_rows


def _render_overview_tab(db_state: Dict[str, Any]) -> None:
    st.caption(
        _escape_md_dollars(
            "Research question: can 1-hour ML forecasts beat Naive Persistence and survive ~0.14% round-trip trading fees? "
            "Short answer: no on USD RMSE ($399.47 vs $398.77 naive) and no after fees - so Mudra holds cash and logs real T+1h truth."
        )
    )
    bench_rows, gates_rows = load_benchmark_leaderboard()
    if bench_rows:
        display_cols = ["Model", "Role", "Schema", "Dir Acc", "Log-Loss", "Brier", "ROC-AUC", "Spearman IC", "Return MAE", "USD RMSE", "Status"]
        st.dataframe(
            pd.DataFrame([{c: r.get(c, "-") for c in display_cols} for r in bench_rows]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model / Baseline", width="medium"),
                "USD RMSE": st.column_config.TextColumn("USD RMSE (Holdout)"),
                "Status": st.column_config.TextColumn("Verdict / Status", width="medium"),
            },
        )
        st.caption(
            f"*True Naive Persistence direction = {CANONICAL_NAIVE_PERSISTENCE_DIR_PCT:.2f}% (previous move repeats). "
            f"Always-DOWN majority-class baseline = {CANONICAL_MAJORITY_DOWN_PCT:.2f}%. "
            "Zero-shot TSFMs tested on last 500h subset (naive RMSE $310.06). Canonical 6,998h holdout was reused across M1-M3."
        )

        chart_mode = st.radio(
            "Leaderboard Chart View",
            ["Directional Accuracy (Full Holdout / 500h)", "Zero-Shot 500h RMSE vs Naive"],
            horizontal=True,
            label_visibility="collapsed",
        )
        mode_key = "zero_shot_rmse" if "RMSE" in chart_mode else "accuracy"
        st.plotly_chart(create_benchmark_bar_chart(bench_rows, mode=mode_key), use_container_width=True, config=PLOTLY_CFG)

    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        st.subheader("Model 1 Feature Attribution (TreeSHAP)")
        shap_target = st.radio("SHAP Target", ["Classifier (Direction)", "Regressor (Return)"], horizontal=True, label_visibility="collapsed")
        is_reg = "Regressor" in shap_target
        shap_df = load_shap_importance()
        st.plotly_chart(create_shap_bar_chart(shap_df, target="regressor" if is_reg else "classifier", top_n=15), use_container_width=True, config=PLOTLY_CFG)
        if is_reg:
            st.caption("Orange = daily macro/on-chain. Regressor top drivers: taker_buy_ratio_mean_6h (13.9%), Rolling_Std_Close (11.2%), Price Change (10.7%); on-chain = 0.0%.")
        else:
            st.caption("Orange = daily macro/on-chain. Classifier top drivers: return_mean_6h (15.3%), Price Change (14.0%), taker_buy_ratio (9.8%); on-chain ~0.0%.")
    with c_right:
        st.subheader("Leak-Free Chronological Split")
        split_img = ROOT_DIR / "docs" / "images" / "chronological_split_proof.png"
        if split_img.is_file():
            st.image(str(split_img), use_column_width=True)
            st.caption("27,991 eligible train rows (halt row 2023-03-24 12:00 excluded in memory; chart legend shows 27,992 pre-exclusion), 1h purge gap, 6,998h holdout.")

    if gates_rows:
        st.markdown("**Promotion Gates (Model 3 Candidate)**")
        st.dataframe(
            pd.DataFrame(gates_rows)[["Gate", "Result"]],
            use_container_width=True,
            hide_index=True,
            column_config={"Gate": st.column_config.TextColumn("Gate", width="medium"), "Result": st.column_config.TextColumn("Result", width="large")},
        )

    ticks_df = db_state.get("ticks_df", pd.DataFrame())
    latest_feats = None
    if not ticks_df.empty and "features" in ticks_df.columns:
        for val in reversed(ticks_df["features"].tolist()):
            if isinstance(val, dict) and val:
                latest_feats = val
                break
            if isinstance(val, str) and val.strip().startswith("{"):
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, dict) and parsed:
                        latest_feats = parsed
                        break
                except Exception:
                    pass
    with st.expander("Latest Stored Feature Snapshot (PostgreSQL market_ticks.features JSONB)", expanded=False):
        if latest_feats:
            st.caption(f"{len(latest_feats)} stored features/metadata entries from the newest tick.")
            feat_rows = [
                {"Feature": k, "Value": f"{float(v):.6f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)}
                for k, v in sorted(latest_feats.items())
            ]
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No feature snapshot records found in recent market ticks.")

    with st.expander("Plain-English Metric Glossary", expanded=False):
        st.markdown(
            "- **Log-Loss (lower better, 0.6931 = random 50/50):** Penalizes confident wrong probabilities.\n"
            "- **Brier Score (lower better, 0.2500 = coin flip):** Mean squared error of predicted probability.\n"
            "- **ROC-AUC (0.50 = random):** Ranking ability between UP and DOWN hours.\n"
            "- **Spearman IC (0.00 = no signal):** Rank correlation between predicted and actual returns.\n"
            "- **Fee Hurdle (~0.14%):** Minimum round-trip move needed to break even after taker fee + slippage.\n"
            "- **T+1h Ground Truth:** Real Binance close 1 hour after each logged forecast timestamp."
        )


def _render_ground_truth_tab(db_state: Dict[str, Any], is_pg: bool) -> None:
    rec_df = db_state.get("rec_df", pd.DataFrame())
    rec_kpis = db_state.get("rec_kpis", {})
    live_stats = db_state.get("model_live_stats", [])

    if live_stats:
        st.subheader("Live Shadow Leaderboard (model_predictions, SQL-Aggregated)")
        ls_df = pd.DataFrame(live_stats).copy()
        ls_df["Model"] = ls_df["model_version"].apply(format_model_display_name)
        ls_df["Evaluated Hrs"] = ls_df["evaluated_hours"].apply(lambda x: f"{int(x):,}")
        st.dataframe(
            ls_df[["Model", "Evaluated Hrs", "hit_rate_pct", "mae_usd", "mean_bias_usd"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "hit_rate_pct": st.column_config.NumberColumn("Hit Rate (%)", format="%.2f%%"),
                "mae_usd": st.column_config.NumberColumn("MAE ($)", format="$%.2f"),
                "mean_bias_usd": st.column_config.NumberColumn("Mean Bias ($)", format="$%.2f"),
            },
        )
        m1_legacy = int(db_state.get("model_counts", {}).get(ACTIVE_MODEL_VERSION, 0))
        if m1_legacy > 0:
            st.caption(
                f"Note: Table above aggregates paired `model_predictions` rows only. "
                f"Model 1 also has older legacy rows in `reconciliations` ({m1_legacy:,} total lifetime hours shown in the top strip)."
            )

    if rec_df.empty:
        if not is_pg:
            st.warning("No reconciliation history in local storage. Set DATABASE_URL in Streamlit Cloud Secrets to display continuous PostgreSQL ground truth.")
        else:
            st.info("No historical reconciliation records found yet.")
        return

    table_df = rec_df.copy()
    ts_col = "candle_timestamp" if ("candle_timestamp" in table_df.columns and table_df["candle_timestamp"].notna().any()) else "timestamp"
    table_df["Candle Time (UTC)"] = pd.to_datetime(table_df[ts_col], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
    table_df["Model"] = table_df["model_version"].fillna(ACTIVE_MODEL_VERSION).apply(format_model_display_name)
    display_to_ver = {format_model_display_name(v): str(v) for v in rec_df["model_version"].dropna().unique()}

    f1, f2 = st.columns([3, 1])
    with f1:
        st.caption("Delayed T+1h verification ordered by candle time `T` (not cron run time).")
    with f2:
        selected_model = st.selectbox("Filter by Model", ["All Models"] + sorted(table_df["Model"].dropna().unique().tolist()), index=0)

    sel_raw_ver = display_to_ver.get(selected_model) if selected_model != "All Models" else None
    if sel_raw_ver:
        active_kpis = fetch_model_reconciliation_kpis(sel_raw_ver)
        if active_kpis.get("query_failed"):
            active_kpis = {}
        kpi_scope = selected_model
        table_df = table_df[table_df["Model"] == selected_model]
        scatter_df = rec_df[rec_df["model_version"] == sel_raw_ver]
        tags_list = fetch_model_error_tags(sel_raw_ver)
    else:
        active_kpis = rec_kpis if not rec_kpis.get("query_failed") else {}
        kpi_scope = f"Primary Model ({format_model_display_name(ACTIVE_MODEL_VERSION)})"
        scatter_df = rec_df
        tags_list = db_state.get("error_tags", [])

    st.caption(f"KPI scope: **{kpi_scope}** (per-model totals for all versions appear in the leaderboard above).")
    total_lifetime = active_kpis.get("total_lifetime_evaluated")
    rolling_eval = active_kpis.get("total_reconciled")
    hit_rate = active_kpis.get("directional_accuracy_pct")
    mae = active_kpis.get("mae_usd")

    rk1, rk2, rk3 = st.columns(3)
    with rk1:
        val_str = f"{int(total_lifetime):,} hrs" if total_lifetime is not None else "Unavailable"
        delta_str = f"Metrics use latest {int(rolling_eval)}h" if rolling_eval is not None else "Awaiting DB data"
        st.metric("Evaluated Hours (All-Time)", val_str, delta_str, delta_color="off")
    with rk2:
        st.metric("Directional Hit Rate", f"{float(hit_rate):.1f}%" if hit_rate is not None else "Unavailable", f"vs {CANONICAL_MAJORITY_DOWN_PCT:.2f}% Always-DOWN", delta_color="off")
    with rk3:
        st.metric("Mean Absolute Error", f"${float(mae):,.2f}" if mae is not None else "Unavailable", "Next-hour price gap", delta_color="off")

    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        scatter_fig, outlier_cnt = create_reconciliation_scatter(scatter_df)
        st.plotly_chart(scatter_fig, use_container_width=True, config=PLOTLY_CFG)
        if outlier_cnt > 0:
            st.caption(f"Heads-up: {outlier_cnt} historical tick(s) in this window moved >=10% in 1 hour, stretching the Y-axis.")
    with c_right:
        tag_df = pd.DataFrame(tags_list)
        st.plotly_chart(create_horizontal_count_chart(tag_df, "tag", "count", "Error Attribution Tag Counts", color="#F7931A"), use_container_width=True, config=PLOTLY_CFG)

    table_df["Start ($)"] = table_df.get("start_price", table_df["predicted_price"]).apply(lambda x: f"${float(x):,.2f}" if pd.notna(x) and float(x or 0) > 0 else "-")
    table_df["Target ($)"] = table_df["predicted_price"].apply(lambda x: f"${float(x):,.2f}" if pd.notna(x) else "-")
    table_df["Actual T+1h ($)"] = table_df["actual_price_at_t_plus_1"].apply(lambda x: f"${float(x):,.2f}" if pd.notna(x) else "-")
    table_df["Error ($)"] = table_df["absolute_error_usd"].apply(lambda x: f"${float(x):,.2f}" if pd.notna(x) else "-")
    table_df["Pred Dir"] = table_df.get("direction_predicted", table_df["predicted_return_pct"].apply(lambda r: "UP" if float(r or 0) >= 0 else "DOWN"))
    table_df["Actual Dir"] = table_df.get("direction_realized", table_df["actual_return_pct"].apply(lambda r: "UP" if float(r or 0) >= 0 else "DOWN"))
    table_df["Result"] = table_df.apply(format_economic_result, axis=1)
    table_df["Diagnosis"] = table_df.apply(format_ground_truth_diagnosis, axis=1)

    show_cols = [
        "Candle Time (UTC)", "Model", "Start ($)", "Target ($)",
        "Actual T+1h ($)", "Error ($)", "Pred Dir", "Actual Dir", "Result", "Diagnosis",
    ]
    st.dataframe(
        table_df[show_cols].head(50),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Diagnosis": st.column_config.TextColumn("Diagnosis (truncated)", width="large"),
        },
    )

    with st.expander("Full Unclipped Diagnoses (Latest 5 Rows)", expanded=False):
        for _, r in table_df.head(5).iterrows():
            st.markdown(
                f"**{r['Candle Time (UTC)']} UTC · {r['Model']} · {r['Result']}**  \n"
                f"{_escape_md_dollars(r['Diagnosis'])}"
            )


def _render_portfolio_tab(db_state: Dict[str, Any], current_price: Optional[float]) -> None:
    port_df = db_state.get("port_df", pd.DataFrame())
    port_kpis = db_state.get("port_kpis", {})
    has_port = bool(db_state.get("db_ok")) and isinstance(port_kpis, dict) and ("total_equity_usd" in port_kpis)

    p1, p2, p3, p4 = st.columns(4)
    if has_port:
        pk = _compute_live_portfolio_kpis(port_kpis, current_price)
        with p1:
            st.metric("Total Equity", f"${pk['total_equity']:,.2f}", f"{format_signed_usd(pk['pnl_diff'])} ({pk['pnl_pct']:+.2f}%)", delta_color="off" if pk["total_trades"] == 0 else "normal")
        with p2:
            st.metric("Alpha vs BTC Hold", format_signed_usd(pk["alpha_usd"]), f"{pk['alpha_pct']:+.2f}% vs ${pk['bench_eq']:,.0f}", delta_color="normal" if pk["alpha_usd"] != 0 else "off")
        with p3:
            st.metric("Net Realized PnL", format_signed_usd(pk["realized_pnl"]), f"{pk['total_trades']} trades · {ROUND_TRIP_FRICTION_PCT:.2f}% hurdle", delta_color="off" if pk["total_trades"] == 0 else "normal")
        with p4:
            st.metric("Cash / BTC", f"${pk['cash_balance']:,.2f}", f"{pk['btc_balance']:.4f} BTC (${pk['btc_val']:,.2f})", delta_color="off")
        if pk["total_trades"] == 0:
            st.info(
                f"Why is the paper account at 100% cash (0 trades)? Model 1's predicted 1h returns stayed below the "
                f"{MIN_HURDLE_PCT:.3f}% round-trip fee hurdle (max historical |pred_ret| = 0.0554%, 0 / 6,998 cleared). "
                "The research charts below show what happens when you ignore that hurdle."
            )
    else:
        for col, lbl in [(p1, "Total Equity"), (p2, "Alpha vs BTC Hold"), (p3, "Net Realized PnL"), (p4, "Cash / BTC")]:
            with col:
                st.metric(lbl, "Unavailable", "Awaiting DB data", delta_color="off")

    st.plotly_chart(create_alpha_equity_curve(port_df), use_container_width=True, config=PLOTLY_CFG)

    r_left, r_right = st.columns(2)
    with r_left:
        st.plotly_chart(create_backtest_sweep_chart(load_backtest_comparison()), use_container_width=True, config=PLOTLY_CFG)
        st.caption("Tracked CSV: data/results/model_comparison_backtest.csv (27 configs at 0.20% round-trip fee). Unfiltered 0.50 signals lost -89.9% to -94.0%.")
    with r_right:
        st.plotly_chart(create_walk_forward_chart(load_walk_forward_results()), use_container_width=True, config=PLOTLY_CFG)
        st.caption("Tracked CSV: data/results/walk_forward_validation.csv. The +6.18% threshold outlier (n=9) failed Bonferroni correction and beat Buy & Hold in 1/5 windows.")

    if not port_df.empty:
        with st.expander("Recent 24h Paper Trading Decision Log", expanded=False):
            t_disp = port_df.iloc[::-1].copy().head(24)
            t_disp["Time (UTC)"] = pd.to_datetime(t_disp["timestamp"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
            t_disp["BTC Price"] = t_disp["execution_price"].apply(lambda p: f"${float(p or 0.0):,.2f}")
            t_disp["Fee+Slip"] = t_disp.apply(lambda r: f"${float(r.get('fee_deducted_usd', 0.0)) + float(r.get('slippage_usd', 0.0)):,.2f}", axis=1)
            t_disp["Equity"] = t_disp["total_equity_usd"].apply(lambda eq: f"${float(eq or 0.0):,.2f}")
            t_disp["Rationale"] = t_disp.apply(format_portfolio_rationale, axis=1)
            st.dataframe(
                t_disp[["Time (UTC)", "action", "BTC Price", "Fee+Slip", "Equity", "Rationale"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "action": st.column_config.TextColumn("Action"),
                    "Rationale": st.column_config.TextColumn("Rationale", width="large"),
                },
            )


def _render_market_tab(
    live_market_df: pd.DataFrame,
    forecast_result: Optional[Dict[str, Any]],
    registered_models: Dict[str, Dict[str, Any]],
    mcp_ctx: Dict[str, Any],
) -> None:
    pred_target = forecast_result.get("pred_target") if forecast_result else None
    st.plotly_chart(
        create_tradingview_candlestick(live_market_df, predicted_target=pred_target, hurdle_pct=MIN_HURDLE_PCT),
        use_container_width=True,
        config=PLOTLY_CFG,
    )

    mp1, mp2, mp3 = st.columns(3)
    fr_val = mcp_ctx.get("funding_rate_8h_pct")
    basis_val = mcp_ctx.get("futures_basis_usd")
    d_src = str(mcp_ctx.get("derivatives_source") or "").lower()
    basis_sub = "Deribit Perp vs Spot" if d_src == "deribit" else ("Kraken Futures vs Spot" if d_src == "kraken_futures" else "Source unavailable")
    with mp1:
        st.metric("Funding Rate (8h)", f"{fr_val:+.4f}%" if fr_val is not None else "Unavailable", mcp_ctx.get("derivatives_regime") or "Unavailable", delta_color="off")
    with mp2:
        st.metric("Futures Basis", format_signed_usd(basis_val) if basis_val is not None else "Unavailable", basis_sub, delta_color="off")
    mc_text = None
    with mp3:
        if forecast_result:
            mc_summary = get_multi_model_consensus(forecast_result.get("features", {}), registered_models=registered_models)
            mc_text = mc_summary.get("summary", "Standby")
            st.metric("Model Consensus", f"{mc_summary.get('up_count', 0)}/{mc_summary.get('total', 0)} UP", "Active + Shadow", delta_color="off")
        else:
            st.metric("Model Consensus", "Standby", "Awaiting fresh candle", delta_color="off")
    if mc_text:
        st.caption(f"Votes: {mc_text}")

    headlines = mcp_ctx.get("news_headlines") or []
    with st.container(border=True):
        st.markdown("**Recent BTC Headlines (MCP CryptoCompare / RSS)**")
        if headlines:
            for h in headlines[:5]:
                st.markdown(f"- {_escape_md_dollars(h)}")
        else:
            st.caption("No recent BTC headlines returned in the cached 15m MCP window.")


def _render_ai_ops_tab(db_state: Dict[str, Any], forecast_result: Optional[Dict[str, Any]]) -> None:
    st.subheader("Hourly TreeSHAP & Gemini Post-Mortems")
    postmortems = db_state.get("postmortems", [])
    if postmortems:
        for pm in postmortems:
            analysis = pm.get("gemini_full_analysis") or {}
            status_val = str(pm.get("gemini_status") or "UNAVAILABLE").upper()
            tag = "[Gemini OK]" if status_val == "OK" else "[Fallback - Gemini unavailable]"
            m_used = analysis.get("model_used") or "none"
            with st.container(border=True):
                st.markdown(f"**Tick #{pm.get('tick_id')}** (`{str(pm.get('tick_timestamp', ''))[:19]} UTC`) · `{tag}` · LLM: `{m_used}`")
                if analysis.get("market_summary"):
                    st.caption(_escape_md_dollars(analysis["market_summary"]))
                if pm.get("news_headlines"):
                    st.caption("Headlines: " + " | ".join(_escape_md_dollars(h) for h in pm["news_headlines"][:3]))
                per_model = analysis.get("per_model") or {}
                outcomes = analysis.get("model_outcomes") or []
                if outcomes:
                    for oc in outcomes:
                        mv = str(oc.get("model_version", ""))
                        diag = per_model.get(mv, {}) if isinstance(per_model, dict) else {}
                        drivers = oc.get("top_shap_drivers") or []
                        drv_str = ", ".join(f"{d.get('feature')} ({float(d.get('shap_impact', 0.0)):+.3f})" for d in drivers[:3]) or "N/A"
                        st.markdown(
                            f"**{format_model_display_name(mv)}** · `{diag.get('root_cause_driver', 'N/A')}`  \n"
                            f"Top TreeSHAP: `{drv_str}`  \n"
                            f"{_escape_md_dollars(diag.get('diagnosis_summary', 'N/A'))}"
                        )
                        st.divider()
                elif pm.get("error_detail"):
                    st.caption("Post-mortem generation unavailable for this tick.")
    else:
        st.info("No hourly post-mortem records found yet.")

    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.subheader("LangGraph Council Audits")
        audit_data = db_state.get("latest_audit") or {}
        last_thesis = str(audit_data.get("thesis") or audit_data.get("execution_notes") or "Awaiting deliberation.")
        last_action = str(audit_data.get("final_decision") or "HOLD")
        last_verdict = str(audit_data.get("risk_verdict") or "APPROVED")
        conviction = int(audit_data.get("strategist_conviction") or 0)
        with st.container(border=True):
            st.markdown(f"**Latest Rule-Engine Audit (`use_llm=False`)**: `{last_action}` · Risk Gate: `{last_verdict}` · Conviction: `{conviction}/10`")
            st.write(_escape_md_dollars(last_thesis))
            rag_note = str(audit_data.get("rag_context_summary") or "").strip()
            if rag_note:
                if "RuntimeError:" in rag_note or "Tokenizer" in rag_note:
                    st.caption("RAG context was unavailable during that worker run (raw error hidden below).")
                    with st.expander("Raw stored RAG status", expanded=False):
                        st.code(rag_note[:400], language="text")
                else:
                    st.caption(_escape_md_dollars(f"RAG Context: {rag_note[:240]}"))
        cb_rows = db_state.get("council_breakdown", [])
        if cb_rows:
            cb_df = pd.DataFrame([
                {"Decision": f"{r['final_decision']} ({r['risk_verdict']})", "Count": r["count"]}
                for r in cb_rows
            ])
            st.plotly_chart(create_horizontal_count_chart(cb_df, "Decision", "Count", "Historical Council Decisions", color="#58A6FF"), use_container_width=True, config=PLOTLY_CFG)

    with c_right:
        st.subheader("Episodic RAG Memory (Local MiniLM)")
        vol_sp = float((forecast_result or {}).get("spread_pct") or 1.0)
        tkr = float((forecast_result or {}).get("taker") or 0.5)
        if vol_sp > 3.8:
            rag_query = "BTCUSDT extreme volatility liquidation cascade false breakout"
        elif tkr >= 0.52:
            rag_query = "BTCUSDT bullish taker buying momentum false breakout risk"
        elif tkr < 0.48:
            rag_query = "BTCUSDT bearish distribution selling pressure mean reversion"
        else:
            rag_query = "BTCUSDT sideways chop fee hurdle false breakout"

        rag_proof = fetch_cached_rag_proof(rag_query, n_results=3)
        if rag_proof.get("available"):
            with st.container(border=True):
                st.caption(
                    f"Provider: `{rag_proof.get('embedding_mode', 'local_minilm')}` (CPU, `allow_gemini=False`) · "
                    f"**{int(rag_proof.get('total_docs', 0))} vectors** ({int(rag_proof.get('neon_docs', 0))} DB outcomes + {int(rag_proof.get('rule_docs', 0))} core rules)"
                )
                st.caption(f"Query: `{rag_query}`")
                retrieved = rag_proof.get("retrieved") or []
                if retrieved:
                    for idx_r, m in enumerate(retrieved, 1):
                        clean_doc = _escape_md_dollars(str(m.get("document", "")).replace(" | ", "\n  - "))
                        st.markdown(f"**Memory {idx_r}**  \n  - {clean_doc}")
                else:
                    st.caption("No episodic memories matched.")
                if int(rag_proof.get("neon_docs", 0)) == 0:
                    st.warning("0 PostgreSQL predictions indexed in ChromaDB yet.")
        else:
            st.error("ChromaDB Episodic RAG unavailable: Local RAG memory store unavailable.")

    st.subheader("24h External API Telemetry (SQL)")
    tel_rows = db_state.get("telemetry_breakdown", [])
    if tel_rows:
        st.dataframe(pd.DataFrame(tel_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No 24h API telemetry records available.")

    st.subheader("Model Registry Sync")
    reg_rows = db_state.get("registry_summary", [])
    if reg_rows:
        reg_df = pd.DataFrame(reg_rows).rename(columns={
            "model_version": "Model Version",
            "status": "Status",
            "schema": "Schema",
            "clf_sha12": "Clf SHA-12",
            "reg_sha12": "Reg SHA-12",
            "registered_at": "Registered",
        })
        st.dataframe(reg_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No model registry rows returned.")

    st.caption(
        "Read-only public dashboard: keyed Gemini deliberations and DB writes are disabled here. "
        "Scheduled hourly worker (`scripts/run_hourly_worker.py`) uses `use_llm=False` for council gates and Gemini only for Stage 3 post-mortems."
    )


def main() -> None:
    reg_model, clf_model, registered_models, model_load_error = load_models()
    live_market_df = fetch_live_market_candles()
    current_price = float(live_market_df["close"].iloc[-1]) if not live_market_df.empty else None
    is_stale_fallback, stale_age_hours = check_feed_staleness(live_market_df)
    db_state = fetch_cloud_database_state()
    is_pg = _render_sidebar(db_state, live_market_df, is_stale_fallback, stale_age_hours)

    st.title("Mudra — BTC 1-Hour Forecasting & MLOps Evaluation")
    st.caption(
        "Strict purged testing across 34,991 hourly BTC/USDT candles shows 1-hour ML signals cannot beat "
        "~0.14% round-trip trading fees — so Mudra holds cash and logs real T+1h outcomes."
    )

    if model_load_error:
        st.warning(model_load_error)

    live_features = None
    if not is_stale_fallback and live_market_df is not None and len(live_market_df) >= 35:
        try:
            live_features = fe.extract_features_for_inference(live_market_df)
        except Exception as exc:
            logger.warning("Live feature extraction failed: %s", type(exc).__name__)

    forecast_result = generate_live_forecast(
        live_df=live_market_df,
        reg_model=reg_model,
        clf_model=clf_model,
        is_stale=is_stale_fallback,
        precomputed_features=live_features,
    )
    forecasts_by_ver: Dict[str, Optional[Dict[str, Any]]] = {}
    for m_ver, m_spec in registered_models.items():
        if (m_ver in ("xgb_onnx_v1.0.0", "xgb_v1") or m_spec.get("status") == "ACTIVE") and forecast_result is not None:
            forecasts_by_ver[m_ver] = forecast_result
        else:
            forecasts_by_ver[m_ver] = generate_registered_model_forecast(
                live_market_df, m_ver, m_spec, precomputed_features=live_features, is_stale=is_stale_fallback,
            )

    # Above-the-fold 4-KPI hero strip + single compact live model comparison table.
    h1, h2, h3, h4 = st.columns(4)
    port_kpis = db_state.get("port_kpis", {})
    has_port = bool(db_state.get("db_ok")) and isinstance(port_kpis, dict) and ("total_equity_usd" in port_kpis)
    with h1:
        candle_ts_str = (
            pd.to_datetime(live_market_df["timestamp"].iloc[-1], utc=True).strftime("%Y-%m-%d %H:%M UTC")
            if not live_market_df.empty
            else "Offline"
        )
        st.metric("BTC/USDT 1h Close", f"${current_price:,.2f}" if current_price else "Offline", candle_ts_str, delta_color="off")
    with h2:
        if forecast_result:
            st.metric("Active M1 Target", f"${forecast_result['pred_target']:,.2f}", f"{forecast_result['pred_ret_pct']:+.3f}% · P(UP) {forecast_result['prob_up']:.1f}%", delta_color="off")
        else:
            st.metric("Active M1 Target", "Standby", "Awaiting fresh candle", delta_color="off")
    with h3:
        if forecast_result:
            cleared = bool(forecast_result["cleared_hurdle"])
            st.metric("Fee Hurdle Gate", "CLEARED" if cleared else "SUB-HURDLE", f"Min ±{MIN_HURDLE_PCT:.2f}% round trip", delta_color="off")
        else:
            st.metric("Fee Hurdle Gate", "Standby", f"Min ±{MIN_HURDLE_PCT:.2f}% round trip", delta_color="off")
    with h4:
        if has_port:
            pk = _compute_live_portfolio_kpis(port_kpis, current_price)
            ledger_state = "IN BTC" if pk["btc_balance"] > 0 else "HOLD"
            st.metric(f"Paper Ledger ({ledger_state})", f"${pk['total_equity']:,.2f}", f"{pk['total_trades']} trades · {pk['alpha_pct']:+.1f}% vs BTC", delta_color="off")
        else:
            st.metric("Paper Ledger", "Unavailable", "Awaiting DB data", delta_color="off")

    if registered_models:
        sorted_models = sort_models_for_display(registered_models)
        strip_rows = _build_live_model_strip(
            sorted_models,
            forecasts_by_ver,
            db_state.get("model_counts", {}),
            db_state.get("rec_df", pd.DataFrame()),
            current_price,
        )
        st.dataframe(pd.DataFrame(strip_rows), use_container_width=True, hide_index=True)

    tab_overview, tab_truth, tab_portfolio, tab_market, tab_ai = st.tabs([
        "Overview & Models",
        "Live T+1h Truth",
        "Portfolio & Fee Reality",
        "Market & Chart",
        "AI Reasoning & Ops",
    ])

    with tab_overview:
        _render_overview_tab(db_state)

    with tab_truth:
        _render_ground_truth_tab(db_state, is_pg)

    with tab_portfolio:
        _render_portfolio_tab(db_state, current_price)

    try:
        mcp_ctx = fetch_cached_mcp_context(limit=3)
    except Exception:
        mcp_ctx = {
            "funding_rate_8h_pct": None,
            "derivatives_regime": "Unavailable",
            "futures_basis_usd": None,
            "derivatives_source": "none",
            "news_headlines": [],
        }

    with tab_market:
        _render_market_tab(live_market_df, forecast_result, registered_models, mcp_ctx)

    with tab_ai:
        _render_ai_ops_tab(db_state, forecast_result)


if __name__ == "__main__":
    main()
