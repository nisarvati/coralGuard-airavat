"""
CoralGuard — Streamlit Frontend
AI-powered early warning system for coral reef bleaching in Gulf of Kutch MNP
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st

# ─────────────────────────────────────────────
# CONSTANTS & CONFIG
# ─────────────────────────────────────────────

DB_PATH = Path(__file__).parent.parent / "coralguard.db"

ZONE_META = {
    "pirotan":   {"name": "Pirotan Island",   "lat": 22.60, "lon": 69.93},
    "narara":    {"name": "Narara Reef",       "lat": 22.58, "lon": 69.88},
    "positra":   {"name": "Positra",           "lat": 22.55, "lon": 69.72},
    "karambhar": {"name": "Karambhar Island",  "lat": 22.52, "lon": 69.80},
    "ajad":      {"name": "Ajad Island",       "lat": 22.47, "lon": 70.12},
    "bhaidar":   {"name": "Bhaidar Island",    "lat": 22.44, "lon": 70.05},
}

ALERT_COLORS = {
    "RED":    "#FF4444",
    "ORANGE": "#FF8C00",
    "YELLOW": "#FFD700",
    "GREEN":  "#00C853",
}

ALERT_BG = {
    "RED":    "#FF44441A",
    "ORANGE": "#FF8C001A",
    "YELLOW": "#FFD7001A",
    "GREEN":  "#00C8531A",
}

ALERT_EMOJI = {
    "RED":    "🔴",
    "ORANGE": "🟠",
    "YELLOW": "🟡",
    "GREEN":  "🟢",
}

# ─────────────────────────────────────────────
# DATABASE HELPERS
# ─────────────────────────────────────────────

@st.cache_resource
def get_connection():
    return sqlite3.connect(str(DB_PATH), check_same_thread=False)

def query(sql: str, params=()) -> pd.DataFrame:
    conn = get_connection()
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception as e:
        st.error(f"DB error: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=300)
def load_observations() -> pd.DataFrame:
    df = query("SELECT * FROM reef_observations ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_features() -> pd.DataFrame:
    df = query("SELECT * FROM reef_features ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_prophet() -> pd.DataFrame:
    df = query("SELECT * FROM reef_prophet ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_forecast() -> pd.DataFrame:
    df = query("SELECT * FROM reef_forecast ORDER BY forecast_date")
    if not df.empty:
        df["forecast_date"] = pd.to_datetime(df["forecast_date"])
        df["generated_date"] = pd.to_datetime(df["generated_date"])
    return df

@st.cache_data(ttl=300)
def load_scored() -> pd.DataFrame:
    df = query("SELECT * FROM reef_scored ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_alerts() -> pd.DataFrame:
    df = query("SELECT * FROM reef_alerts ORDER BY date DESC")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_vessel_detections() -> pd.DataFrame:
    df = query("SELECT * FROM vessel_detections ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=300)
def load_vessel_daily() -> pd.DataFrame:
    df = query("SELECT * FROM vessel_daily ORDER BY date")
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

# ─────────────────────────────────────────────
# PAGE LAYOUT
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="CoralGuard — Gulf of Kutch MNP",
    page_icon="🪸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject global CSS
st.markdown("""
<style>
    [data-testid="stSidebar"] { background: #0D1B2A; }
    [data-testid="stSidebar"] * { color: #E0E0E0 !important; }
    .metric-card {
        background: #0D1B2A;
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 4px solid;
        margin-bottom: 8px;
    }
    .alert-card {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border-left: 5px solid;
    }
    .zone-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    h1, h2, h3 { font-family: 'Inter', sans-serif; }
    .stPlotlyChart { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 16px 0 8px'>
            <span style='font-size:42px'>🪸</span><br>
            <span style='font-size:20px; font-weight:700; color:#00BCD4'>CoralGuard</span><br>
            <span style='font-size:11px; color:#90A4AE'>Gulf of Kutch Marine National Park</span>
        </div>
        <hr style='border-color:#1E3A4A; margin:12px 0'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "🏠  Dashboard",
            "🌊  Zone Analysis",
            "🔮  Forecasting",
            "🚨  Alerts & Action Cards",
            "🚢  Fishing Surveillance",
            "🗺️  Map View",
            "🤖  AI Ranger Assistant",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#1E3A4A; margin:12px 0'>", unsafe_allow_html=True)
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("""
        <div style='font-size:11px; color:#546E7A; text-align:center; padding-top:8px'>
            Data: NOAA ERDDAP · Model: Prophet<br>
            AI: Groq Llama 3.3 70B
        </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HELPER: Latest zone snapshot
# ─────────────────────────────────────────────

def get_latest_zone_snapshot():
    df = load_scored()
    if df.empty:
        return pd.DataFrame()
    latest = df.sort_values("date").groupby("zone_id").last().reset_index()
    return latest

def alert_level_color(level: str) -> str:
    return ALERT_COLORS.get(level, "#9E9E9E")

def format_date(dt) -> str:
    if pd.isna(dt):
        return "N/A"
    return pd.Timestamp(dt).strftime("%d %b %Y")

# ══════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════

if page == "🏠  Dashboard":
    st.title("🪸 CoralGuard — Reef Bleaching Early Warning System")
    st.caption(f"Gulf of Kutch Marine National Park · Last refreshed {datetime.now().strftime('%H:%M, %d %b %Y')}")
    st.markdown("---")

    # Load data
    snap = get_latest_zone_snapshot()
    alerts = load_alerts()
    obs = load_observations()
    vessel_daily = load_vessel_daily()

    # ── Top KPI Row ──────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)

    if not snap.empty:
        avg_sst = snap["sst"].mean()
        max_dhw = snap["dhw"].max()
        max_urgency = snap["urgency_score"].max()
        red_count = (snap["alert_level"] == "RED").sum()
        orange_count = (snap["alert_level"] == "ORANGE").sum()
    else:
        avg_sst = max_dhw = max_urgency = red_count = orange_count = 0

    with col1:
        st.metric("🌡️ Avg SST", f"{avg_sst:.2f}°C", help="Mean SST across all zones (latest)")
    with col2:
        st.metric("♨️ Max DHW", f"{max_dhw:.2f} °C-wks", help="Degree Heating Weeks — bleaching risk accumulates above 4.0")
    with col3:
        st.metric("⚠️ Max Urgency", f"{max_urgency:.2f}", help="Composite urgency score 0–1")
    with col4:
        st.metric("🔴 RED Alerts", int(red_count), help="Zones at RED alert level")
    with col5:
        st.metric("🟠 ORANGE Alerts", int(orange_count), help="Zones at ORANGE alert level")

    st.markdown("---")

    # ── Zone Status Cards ────────────────────────
    st.subheader("📍 Zone Status Overview")

    if not snap.empty:
        zone_cols = st.columns(3)
        for i, row in snap.iterrows():
            col = zone_cols[i % 3]
            level = row.get("alert_level", "GREEN")
            color = ALERT_COLORS.get(level, "#9E9E9E")
            bg = ALERT_BG.get(level, "#9E9E9E1A")
            emoji = ALERT_EMOJI.get(level, "⚪")
            zone_name = ZONE_META.get(row["zone_id"], {}).get("name", row["zone_id"])

            signals = 0
            try:
                sigs = row.get("signals_firing", "")
                if sigs:
                    signals = len(json.loads(sigs)) if sigs.startswith("[") else len(str(sigs).split(","))
            except Exception:
                pass

            col.markdown(f"""
            <div class='metric-card' style='border-color:{color}; background:{bg}'>
                <div style='font-size:13px; color:#90A4AE; margin-bottom:4px'>{zone_name}</div>
                <div style='font-size:22px; font-weight:700; color:{color}'>{emoji} {level}</div>
                <div style='display:flex; gap:16px; margin-top:8px; font-size:13px'>
                    <span>🌡️ {row.get('sst', 0):.2f}°C</span>
                    <span>♨️ DHW {row.get('dhw', 0):.2f}</span>
                    <span>🎯 {row.get('urgency_score', 0):.2f}</span>
                </div>
                <div style='font-size:12px; color:#90A4AE; margin-top:4px'>
                    {signals} signal(s) firing · {format_date(row.get('date'))}
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No zone snapshot data available. Run the pipeline first.")

    st.markdown("---")

    # ── Charts Row ───────────────────────────────
    left, right = st.columns([1, 1])

    with left:
        st.subheader("Alert Level Distribution")
        if not snap.empty:
            level_counts = snap["alert_level"].value_counts().reset_index()
            level_counts.columns = ["level", "count"]
            order = ["RED", "ORANGE", "YELLOW", "GREEN"]
            level_counts["level"] = pd.Categorical(level_counts["level"], categories=order, ordered=True)
            level_counts = level_counts.sort_values("level")
            fig = px.pie(
                level_counts, names="level", values="count",
                color="level",
                color_discrete_map=ALERT_COLORS,
                hole=0.45,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=280,
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Urgency Scores by Zone")
        if not snap.empty:
            snap_sorted = snap.sort_values("urgency_score", ascending=True)
            snap_sorted["zone_name"] = snap_sorted["zone_id"].map(
                lambda z: ZONE_META.get(z, {}).get("name", z)
            )
            snap_sorted["color"] = snap_sorted["alert_level"].map(ALERT_COLORS)
            fig = go.Figure(go.Bar(
                x=snap_sorted["urgency_score"],
                y=snap_sorted["zone_name"],
                orientation="h",
                marker_color=snap_sorted["color"].tolist(),
                text=snap_sorted["urgency_score"].round(2),
                textposition="outside",
            ))
            fig.update_layout(
                xaxis=dict(range=[0, 1], title="Urgency Score"),
                yaxis_title=None,
                margin=dict(t=10, b=10, l=10, r=50),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=280,
                xaxis_gridcolor="#1E3A4A",
            )
            fig.add_vline(x=0.65, line_dash="dot", line_color="#FF4444", annotation_text="RED")
            fig.add_vline(x=0.45, line_dash="dot", line_color="#FF8C00", annotation_text="ORANGE")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── SST Timeline (all zones) ──────────────────
    st.subheader("🌡️ SST History — All Zones (Last 180 Days)")
    if not obs.empty:
        cutoff = obs["date"].max() - pd.Timedelta(days=180)
        recent = obs[obs["date"] >= cutoff]
        fig = px.line(
            recent, x="date", y="sst", color="zone_name",
            labels={"sst": "SST (°C)", "date": "Date", "zone_name": "Zone"},
        )
        fig.add_hline(y=29.5, line_dash="dash", line_color="#FF4444",
                      annotation_text="Bleaching Threshold 29.5°C", annotation_position="top right")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_gridcolor="#1E3A4A",
            yaxis_gridcolor="#1E3A4A",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Recent Alerts ─────────────────────────────
    st.subheader("🚨 Recent Alerts (Last 30 Days)")
    if not alerts.empty:
        cutoff = alerts["date"].max() - pd.Timedelta(days=30)
        recent_alerts = alerts[alerts["date"] >= cutoff].head(10)
        for _, row in recent_alerts.iterrows():
            level = row.get("alert_level", "GREEN")
            color = ALERT_COLORS.get(level, "#9E9E9E")
            bg = ALERT_BG.get(level, "#9E9E9E1A")
            emoji = ALERT_EMOJI.get(level, "⚪")
            zone_name = ZONE_META.get(row.get("zone_id", ""), {}).get("name", row.get("zone_id", ""))
            st.markdown(f"""
            <div class='alert-card' style='border-color:{color}; background:{bg}'>
                <b>{emoji} {level}</b> — <b>{zone_name}</b> &nbsp;
                <span style='color:#90A4AE; font-size:13px'>{format_date(row["date"])}</span><br>
                <span style='font-size:13px'>SST {row.get('sst',0):.2f}°C &nbsp; DHW {row.get('dhw',0):.2f} &nbsp;
                Urgency {row.get('urgency_score',0):.2f}</span><br>
                <span style='font-size:12px; color:#90A4AE'>{row.get('recommended_action','')}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No recent alerts.")

    # ── Illegal Fishing Quick View ─────────────────
    if not vessel_daily.empty:
        st.markdown("---")
        st.subheader("🚢 Illegal Fishing Incidents (Last 60 Days)")
        cutoff = vessel_daily["date"].max() - pd.Timedelta(days=60)
        vd = vessel_daily[vessel_daily["date"] >= cutoff]
        illegal = vd[vd["illegal_flag"] == 1] if "illegal_flag" in vd.columns else pd.DataFrame()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Illegal Incidents (60d)", len(illegal))
        with col2:
            if "viirs_only_mnp" in vd.columns:
                st.metric("Avg Unregistered Vessels/Night", f"{vd['viirs_only_mnp'].mean():.1f}")

# ══════════════════════════════════════════════
# PAGE 2 — ZONE ANALYSIS
# ══════════════════════════════════════════════

elif page == "🌊  Zone Analysis":
    st.title("🌊 Zone Deep Dive Analysis")

    zone_options = {ZONE_META[z]["name"]: z for z in ZONE_META}
    selected_name = st.selectbox("Select Reef Zone", list(zone_options.keys()))
    zone_id = zone_options[selected_name]

    obs = load_observations()
    features = load_features()
    prophet = load_prophet()
    scored = load_scored()

    zone_obs = obs[obs["zone_id"] == zone_id].sort_values("date")
    zone_feat = features[features["zone_id"] == zone_id].sort_values("date") if not features.empty else pd.DataFrame()
    zone_prophet = prophet[prophet["zone_id"] == zone_id].sort_values("date") if not prophet.empty else pd.DataFrame()
    zone_scored = scored[scored["zone_id"] == zone_id].sort_values("date") if not scored.empty else pd.DataFrame()

    # ── Latest Stats Cards ────────────────────────
    if not zone_scored.empty:
        latest = zone_scored.iloc[-1]
        level = latest.get("alert_level", "GREEN")
        color = ALERT_COLORS.get(level, "#9E9E9E")
        emoji = ALERT_EMOJI.get(level, "⚪")

        st.markdown(f"""
        <div class='metric-card' style='border-color:{color}; background:{ALERT_BG.get(level,"#9E9E9E1A")}; margin-bottom:16px'>
            <b style='font-size:18px; color:{color}'>{emoji} Current Status: {level}</b> &nbsp;&nbsp;
            <span style='color:#90A4AE'>as of {format_date(latest.get('date'))}</span>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("SST", f"{latest.get('sst', 0):.2f}°C")
        c2.metric("SST Anomaly", f"{latest.get('sst_anom', 0):+.2f}°C")
        c3.metric("DHW", f"{latest.get('dhw', 0):.2f}")
        c4.metric("Z-Score", f"{latest.get('sst_zscore', 0):.2f}")
        c5.metric("Urgency", f"{latest.get('urgency_score', 0):.2f}")
        c6.metric(
            "Consec. Anom. Days",
            int(latest.get("consec_anomalous_days", 0)) if not pd.isna(latest.get("consec_anomalous_days", 0)) else 0
        )

    st.markdown("---")

    # ── SST + Prophet Fit ─────────────────────────
    st.subheader("🌡️ SST History with Prophet Model Fit")
    date_range = st.slider(
        "Date range (days back)",
        min_value=30, max_value=len(zone_obs) if not zone_obs.empty else 365,
        value=365, step=30
    )

    if not zone_prophet.empty and not zone_obs.empty:
        cutoff = zone_prophet["date"].max() - pd.Timedelta(days=date_range)
        zp = zone_prophet[zone_prophet["date"] >= cutoff]
        zo = zone_obs[zone_obs["date"] >= cutoff]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=zp["date"], y=zp["ci_upper"], fill=None,
            mode="lines", line_color="rgba(0,188,212,0.2)", showlegend=False, name="CI Upper"
        ))
        fig.add_trace(go.Scatter(
            x=zp["date"], y=zp["ci_lower"], fill="tonexty",
            fillcolor="rgba(0,188,212,0.12)", mode="lines",
            line_color="rgba(0,188,212,0.2)", name="95% CI"
        ))
        fig.add_trace(go.Scatter(
            x=zo["date"], y=zo["sst"], mode="lines",
            line=dict(color="#64B5F6", width=1.5), name="Observed SST"
        ))
        fig.add_trace(go.Scatter(
            x=zp["date"], y=zp["sst_predicted"], mode="lines",
            line=dict(color="#00BCD4", width=2, dash="dot"), name="Prophet Fit"
        ))
        # Flag anomalies
        flagged = zp[zp.get("prophet_flag", pd.Series(dtype=bool)).astype(bool)] if "prophet_flag" in zp.columns else pd.DataFrame()
        if not flagged.empty:
            fig.add_trace(go.Scatter(
                x=flagged["date"], y=flagged["sst_predicted"], mode="markers",
                marker=dict(color="#FF4444", size=7, symbol="x"), name="Prophet Flag"
            ))
        fig.add_hline(y=29.5, line_dash="dash", line_color="#FF6B6B",
                      annotation_text="Bleaching Threshold")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=380, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            yaxis_title="SST (°C)", xaxis_title=None,
        )
        st.plotly_chart(fig, use_container_width=True)
    elif not zone_obs.empty:
        cutoff = zone_obs["date"].max() - pd.Timedelta(days=date_range)
        zo = zone_obs[zone_obs["date"] >= cutoff]
        fig = px.line(zo, x="date", y="sst", title="Observed SST")
        fig.add_hline(y=29.5, line_dash="dash", line_color="#FF6B6B")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No observation data for this zone.")

    st.markdown("---")

    # ── Feature Trends ────────────────────────────
    st.subheader("📈 Feature Trends")

    if not zone_feat.empty:
        tab1, tab2, tab3, tab4 = st.tabs([
            "Z-Score & Anomaly", "DHW & Hotspot", "Trend Slopes", "SST Delta"
        ])

        cutoff = zone_feat["date"].max() - pd.Timedelta(days=date_range)
        zf = zone_feat[zone_feat["date"] >= cutoff]

        with tab1:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
            fig.add_trace(go.Scatter(x=zf["date"], y=zf["sst_zscore"], name="Z-Score",
                                     line=dict(color="#FF9800")), row=1, col=1)
            fig.add_hline(y=1.5, line_dash="dot", line_color="#FF8C00", row=1, col=1)
            fig.add_hline(y=2.0, line_dash="dot", line_color="#FF4444", row=1, col=1)
            fig.add_hline(y=-1.5, line_dash="dot", line_color="#64B5F6", row=1, col=1)
            if "sst_anom" in zf.columns:
                fig.add_trace(go.Bar(x=zf["date"], y=zf["sst_anom"], name="SST Anomaly",
                                     marker_color=zf["sst_anom"].apply(
                                         lambda v: "#FF4444" if v > 0 else "#64B5F6")), row=2, col=1)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               height=380, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
                               xaxis2_gridcolor="#1E3A4A", yaxis2_gridcolor="#1E3A4A")
            fig.update_yaxes(title_text="Z-Score", row=1, col=1)
            fig.update_yaxes(title_text="SST Anom (°C)", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
            if "dhw" in zf.columns:
                fig.add_trace(go.Scatter(x=zf["date"], y=zf["dhw"], name="DHW",
                                         fill="tozeroy", fillcolor="rgba(255,68,68,0.15)",
                                         line=dict(color="#FF4444")), row=1, col=1)
                fig.add_hline(y=4.0, line_dash="dash", line_color="#FF8C00",
                               annotation_text="Bleach threshold", row=1, col=1)
                fig.add_hline(y=8.0, line_dash="dash", line_color="#FF0000",
                               annotation_text="Mortality threshold", row=1, col=1)
            if "hotspot" in zf.columns:
                fig.add_trace(go.Scatter(x=zf["date"], y=zf["hotspot"], name="Hotspot",
                                         line=dict(color="#FF9800")), row=2, col=1)
                fig.add_hline(y=0, line_dash="solid", line_color="#555", row=2, col=1)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               height=380, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
                               xaxis2_gridcolor="#1E3A4A", yaxis2_gridcolor="#1E3A4A")
            fig.update_yaxes(title_text="DHW (°C-weeks)", row=1, col=1)
            fig.update_yaxes(title_text="Hotspot (°C)", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            if "slope_7d" in zf.columns and "slope_14d" in zf.columns:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=zf["date"], y=zf["slope_7d"], name="7-Day Slope",
                                         line=dict(color="#00BCD4", width=2)))
                fig.add_trace(go.Scatter(x=zf["date"], y=zf["slope_14d"], name="14-Day Slope",
                                         line=dict(color="#FF9800", width=2, dash="dot")))
                fig.add_hline(y=0, line_dash="solid", line_color="#555")
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=320, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
                    yaxis_title="Slope (°C/day)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Slope features not available.")

        with tab4:
            if "sst_delta" in zf.columns:
                fig = go.Figure()
                colors = zf["sst_delta"].apply(lambda v: "#FF4444" if v > 0 else "#64B5F6")
                fig.add_trace(go.Bar(x=zf["date"], y=zf["sst_delta"],
                                     marker_color=colors.tolist(), name="Day-over-Day ΔT"))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=300, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
                    yaxis_title="ΔSST (°C/day)",
                )
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Urgency Score Components ───────────────────
    st.subheader("🎯 Urgency Score Components — Latest")
    if not zone_scored.empty:
        latest = zone_scored.iloc[-1]
        components = {
            "Z-Score (0.25)":       latest.get("zscore_component", None),
            "Prophet (0.25)":       latest.get("prophet_component", None),
            "Persistence (0.20)":   latest.get("persistence_component", None),
            "Acceleration (0.15)":  latest.get("acceleration_component", None),
            "DHW (0.15)":           latest.get("dhw_component", None),
        }
        components = {k: v for k, v in components.items() if v is not None and not pd.isna(v)}

        if components:
            fig = go.Figure(go.Bar(
                x=list(components.values()),
                y=list(components.keys()),
                orientation="h",
                marker_color=[
                    "#FF4444" if v >= 0.65 else "#FF8C00" if v >= 0.45 else
                    "#FFD700" if v >= 0.25 else "#00C853"
                    for v in components.values()
                ],
                text=[f"{v:.2f}" for v in components.values()],
                textposition="outside",
            ))
            fig.update_layout(
                xaxis=dict(range=[0, 1], title="Component Score"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=250, xaxis_gridcolor="#1E3A4A",
                margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Try to parse from signals_firing
            try:
                sigs = latest.get("signals_firing", "")
                if sigs:
                    parsed = json.loads(sigs) if sigs.startswith("[") else [s.strip() for s in str(sigs).split(",")]
                    st.write("**Signals firing:**", ", ".join(parsed))
                    st.metric("Overall Urgency", f"{latest.get('urgency_score', 0):.2f}")
            except Exception:
                st.metric("Overall Urgency", f"{latest.get('urgency_score', 0):.2f}")

    # ── Urgency Score Over Time ────────────────────
    st.subheader("📊 Urgency Score Over Time")
    if not zone_scored.empty:
        cutoff = zone_scored["date"].max() - pd.Timedelta(days=date_range)
        zs = zone_scored[zone_scored["date"] >= cutoff]
        fig = go.Figure()
        # Background color bands
        fig.add_hrect(y0=0.65, y1=1, fillcolor="rgba(255,68,68,0.08)", line_width=0, annotation_text="RED")
        fig.add_hrect(y0=0.45, y1=0.65, fillcolor="rgba(255,140,0,0.08)", line_width=0, annotation_text="ORANGE")
        fig.add_hrect(y0=0.25, y1=0.45, fillcolor="rgba(255,215,0,0.08)", line_width=0, annotation_text="YELLOW")
        fig.add_trace(go.Scatter(
            x=zs["date"], y=zs["urgency_score"],
            mode="lines+markers",
            line=dict(color="#00BCD4", width=2),
            marker=dict(
                color=zs["alert_level"].map(ALERT_COLORS).tolist(),
                size=5,
            ),
            name="Urgency Score",
            fill="tozeroy",
            fillcolor="rgba(0,188,212,0.08)",
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=300, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            yaxis=dict(range=[0, 1], title="Urgency Score"),
            xaxis_title=None,
        )
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 3 — FORECASTING
# ══════════════════════════════════════════════

elif page == "🔮  Forecasting":
    st.title("🔮 30-Day Reef Forecast")
    st.caption("Prophet time-series forecast with bleaching probability estimation")

    forecast = load_forecast()
    obs = load_observations()

    if forecast.empty:
        st.warning("No forecast data found. Run the pipeline to generate forecasts.")
        st.stop()

    # ── Multi-Zone Bleaching Probability ──────────
    st.subheader("🌡️ Bleaching Probability — All Zones")
    if "bleaching_probability" in forecast.columns:
        bp = forecast.copy()
        bp["zone_name"] = bp["zone_id"].map(lambda z: ZONE_META.get(z, {}).get("name", z))
        fig = px.line(
            bp, x="forecast_date", y="bleaching_probability", color="zone_name",
            labels={
                "bleaching_probability": "Bleaching Probability",
                "forecast_date": "Date",
                "zone_name": "Zone",
            },
        )
        fig.update_yaxes(tickformat=".0%")
        fig.add_hline(y=0.5, line_dash="dash", line_color="#FF8C00",
                      annotation_text="50% threshold")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=380, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Per-Zone Forecast Detail ──────────────────
    st.subheader("🔍 Zone Forecast Detail")
    zone_options = {ZONE_META[z]["name"]: z for z in ZONE_META}
    selected_name = st.selectbox("Select Zone", list(zone_options.keys()), key="forecast_zone")
    zone_id = zone_options[selected_name]

    zone_fc = forecast[forecast["zone_id"] == zone_id].sort_values("forecast_date")
    zone_obs = obs[obs["zone_id"] == zone_id].sort_values("date")

    if not zone_fc.empty:
        # Last 90 days of obs + forecast
        obs_start = zone_obs["date"].max() - pd.Timedelta(days=90) if not zone_obs.empty else None
        obs_recent = zone_obs[zone_obs["date"] >= obs_start] if obs_start is not None else zone_obs

        fig = go.Figure()

        # Historical
        if not obs_recent.empty:
            fig.add_trace(go.Scatter(
                x=obs_recent["date"], y=obs_recent["sst"],
                mode="lines", line=dict(color="#64B5F6", width=2), name="Historical SST"
            ))

        # Forecast CI band
        fig.add_trace(go.Scatter(
            x=zone_fc["forecast_date"], y=zone_fc["ci_upper"],
            fill=None, mode="lines", line_color="rgba(0,188,212,0.2)",
            showlegend=False, name="CI Upper"
        ))
        fig.add_trace(go.Scatter(
            x=zone_fc["forecast_date"], y=zone_fc["ci_lower"],
            fill="tonexty", fillcolor="rgba(0,188,212,0.15)",
            mode="lines", line_color="rgba(0,188,212,0.2)", name="Forecast CI"
        ))
        fig.add_trace(go.Scatter(
            x=zone_fc["forecast_date"], y=zone_fc["sst_predicted"],
            mode="lines+markers", line=dict(color="#00BCD4", width=2.5),
            marker=dict(size=5), name="Forecast SST"
        ))
        fig.add_hline(y=29.5, line_dash="dash", line_color="#FF4444",
                      annotation_text="Bleaching Threshold 29.5°C")

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=380, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            yaxis_title="SST (°C)", xaxis_title=None,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Bleaching probability for this zone
        if "bleaching_probability" in zone_fc.columns:
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=zone_fc["forecast_date"],
                y=zone_fc["bleaching_probability"],
                marker_color=zone_fc["bleaching_probability"].apply(
                    lambda v: "#FF4444" if v >= 0.5 else "#FF8C00" if v >= 0.3 else "#FFD700"
                ).tolist(),
                name="Bleaching Probability",
            ))
            fig2.update_yaxes(tickformat=".0%", title="Probability")
            fig2.add_hline(y=0.5, line_dash="dot", line_color="#FF4444")
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=250, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
                title="Daily Bleaching Probability",
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Table
        with st.expander("📋 Forecast Data Table"):
            display_fc = zone_fc.copy()
            display_fc["forecast_date"] = display_fc["forecast_date"].dt.strftime("%Y-%m-%d")
            if "bleaching_probability" in display_fc.columns:
                display_fc["bleaching_probability"] = display_fc["bleaching_probability"].apply(
                    lambda v: f"{v:.1%}"
                )
            st.dataframe(
                display_fc[["forecast_date", "sst_predicted", "ci_lower", "ci_upper",
                             "bleaching_probability"] if "bleaching_probability" in display_fc.columns
                            else ["forecast_date", "sst_predicted", "ci_lower", "ci_upper"]],
                use_container_width=True,
            )
    else:
        st.info("No forecast data for this zone.")

    st.markdown("---")

    # ── Forecast Summary Table ────────────────────
    st.subheader("📊 Peak Bleaching Risk Summary")
    if not forecast.empty and "bleaching_probability" in forecast.columns:
        summary = forecast.groupby("zone_id").agg(
            max_prob=("bleaching_probability", "max"),
            mean_prob=("bleaching_probability", "mean"),
            forecast_days=("forecast_date", "count"),
        ).reset_index()
        summary["zone_name"] = summary["zone_id"].map(lambda z: ZONE_META.get(z, {}).get("name", z))
        summary = summary.sort_values("max_prob", ascending=False)
        summary["max_prob"] = summary["max_prob"].apply(lambda v: f"{v:.1%}")
        summary["mean_prob"] = summary["mean_prob"].apply(lambda v: f"{v:.1%}")
        st.dataframe(
            summary[["zone_name", "max_prob", "mean_prob", "forecast_days"]].rename(columns={
                "zone_name": "Zone", "max_prob": "Peak Bleach Risk",
                "mean_prob": "Mean Bleach Risk", "forecast_days": "Forecast Days"
            }),
            use_container_width=True,
        )

# ══════════════════════════════════════════════
# PAGE 4 — ALERTS & ACTION CARDS
# ══════════════════════════════════════════════

elif page == "🚨  Alerts & Action Cards":
    st.title("🚨 Alerts & Action Cards")

    alerts = load_alerts()

    if alerts.empty:
        st.info("No alerts found. Run the pipeline to generate alerts.")
        st.stop()

    # ── Filters ────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        zone_filter_options = ["All Zones"] + [ZONE_META[z]["name"] for z in ZONE_META if z in alerts["zone_id"].values]
        zone_filter = st.selectbox("Filter by Zone", zone_filter_options)
    with col2:
        level_filter = st.multiselect("Alert Level", ["RED", "ORANGE", "YELLOW", "GREEN"],
                                       default=["RED", "ORANGE", "YELLOW", "GREEN"])
    with col3:
        days_back = st.slider("Days back", 7, 365, 90)

    cutoff = alerts["date"].max() - pd.Timedelta(days=days_back)
    filtered = alerts[alerts["date"] >= cutoff]
    if zone_filter != "All Zones":
        zone_id_filter = {ZONE_META[z]["name"]: z for z in ZONE_META}.get(zone_filter)
        filtered = filtered[filtered["zone_id"] == zone_id_filter]
    if level_filter:
        filtered = filtered[filtered["alert_level"].isin(level_filter)]

    # ── Alert Summary Metrics ─────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alerts", len(filtered))
    c2.metric("RED", (filtered["alert_level"] == "RED").sum())
    c3.metric("ORANGE", (filtered["alert_level"] == "ORANGE").sum())
    c4.metric("YELLOW", (filtered["alert_level"] == "YELLOW").sum())

    st.markdown("---")

    # ── Alert Timeline Chart ──────────────────────
    st.subheader("📅 Alert Timeline")
    if not filtered.empty:
        timeline = filtered.copy()
        timeline["zone_name"] = timeline["zone_id"].map(
            lambda z: ZONE_META.get(z, {}).get("name", z)
        )
        fig = px.scatter(
            timeline, x="date", y="zone_name",
            color="alert_level", size="urgency_score",
            color_discrete_map=ALERT_COLORS,
            hover_data=["urgency_score", "sst", "dhw"],
            labels={"zone_name": "Zone", "date": "Date", "alert_level": "Alert Level"},
            size_max=20,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=300, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Urgency Score Distribution ────────────────
    left, right = st.columns(2)
    with left:
        st.subheader("Alert Level Counts")
        if not filtered.empty:
            lc = filtered["alert_level"].value_counts().reset_index()
            lc.columns = ["level", "count"]
            fig = px.bar(lc, x="level", y="count", color="level",
                         color_discrete_map=ALERT_COLORS)
            fig.update_layout(showlegend=False, height=250,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A")
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Urgency Score Distribution")
        if not filtered.empty:
            fig = px.histogram(filtered, x="urgency_score", nbins=20,
                               color_discrete_sequence=["#00BCD4"])
            fig.add_vline(x=0.65, line_dash="dash", line_color="#FF4444", annotation_text="RED")
            fig.add_vline(x=0.45, line_dash="dash", line_color="#FF8C00", annotation_text="ORANGE")
            fig.update_layout(height=250, paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)",
                               xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Precursor Match Scores ────────────────────
    if "precursor_match_score" in filtered.columns:
        st.subheader("🔍 Precursor Pattern Match Scores")
        pm = filtered[filtered["precursor_match_score"].notna() & (filtered["precursor_match_score"] > 0)]
        if not pm.empty:
            pm = pm.copy()
            pm["zone_name"] = pm["zone_id"].map(lambda z: ZONE_META.get(z, {}).get("name", z))
            fig = px.scatter(
                pm, x="date", y="precursor_match_score", color="zone_name",
                size="urgency_score", size_max=15,
                labels={"precursor_match_score": "Pattern Match Score (0-1)"},
            )
            fig.add_hline(y=0.7, line_dash="dash", line_color="#FF8C00",
                          annotation_text="High similarity threshold")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=280, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Action Cards ──────────────────────────────
    st.subheader(f"📋 Action Cards ({len(filtered)} alerts)")

    for _, row in filtered.iterrows():
        level = row.get("alert_level", "GREEN")
        color = ALERT_COLORS.get(level, "#9E9E9E")
        bg = ALERT_BG.get(level, "#9E9E9E1A")
        emoji = ALERT_EMOJI.get(level, "⚪")
        zone_name = ZONE_META.get(row.get("zone_id", ""), {}).get("name", row.get("zone_id", ""))

        # Parse signals
        signals_text = ""
        try:
            sigs = row.get("signals_firing", "")
            if sigs:
                parsed = json.loads(sigs) if str(sigs).startswith("[") else [s.strip() for s in str(sigs).split(",")]
                signals_text = " · ".join(parsed)
        except Exception:
            signals_text = str(row.get("signals_firing", ""))

        with st.expander(
            f"{emoji} {level} — {zone_name} — {format_date(row['date'])} — Urgency {row.get('urgency_score', 0):.2f}",
            expanded=(level == "RED")
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("SST", f"{row.get('sst', 0):.2f}°C")
            c2.metric("DHW", f"{row.get('dhw', 0):.2f} °C-wks")
            c3.metric("Urgency", f"{row.get('urgency_score', 0):.2f}")

            if signals_text:
                st.markdown(f"**Signals Firing:** {signals_text}")

            signals_detail = row.get("signals_detail", "")
            if signals_detail and str(signals_detail) not in ["nan", "None", ""]:
                try:
                    detail = json.loads(signals_detail) if str(signals_detail).startswith("{") else {}
                    if detail:
                        st.json(detail)
                except Exception:
                    pass

            action = row.get("recommended_action", "")
            if action and str(action) not in ["nan", "None", ""]:
                st.markdown(f"""
                <div style='background:#0D1B2A; border-left:4px solid {color};
                     border-radius:6px; padding:12px 16px; margin-top:8px'>
                    <b>Recommended Action:</b><br>{action}
                </div>
                """, unsafe_allow_html=True)

            timeline_text = row.get("projected_timeline", "")
            if timeline_text and str(timeline_text) not in ["nan", "None", ""]:
                st.markdown(f"**Projected Timeline:** {timeline_text}")

            match_score = row.get("precursor_match_score")
            if match_score and not pd.isna(match_score) and float(match_score) > 0:
                st.markdown(f"**Historical Pattern Match:** {float(match_score):.2f}")

# ══════════════════════════════════════════════
# PAGE 5 — FISHING SURVEILLANCE
# ══════════════════════════════════════════════

elif page == "🚢  Fishing Surveillance":
    st.title("🚢 Illegal Fishing Surveillance")
    st.caption("VIIRS nighttime lights vs AIS transponder detection gap analysis")

    vessel_daily = load_vessel_daily()
    vessel_det = load_vessel_detections()

    if vessel_daily.empty:
        st.warning("No vessel data found. Run the pipeline to generate fishing detection data.")
        st.stop()

    # ── Summary Metrics ───────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    illegal_days = (vessel_daily["illegal_flag"] == 1).sum() if "illegal_flag" in vessel_daily.columns else 0
    avg_viirs = vessel_daily["total_viirs"].mean() if "total_viirs" in vessel_daily.columns else 0
    avg_ais = vessel_daily["total_ais"].mean() if "total_ais" in vessel_daily.columns else 0
    avg_gap = vessel_daily["viirs_only_mnp"].mean() if "viirs_only_mnp" in vessel_daily.columns else 0

    c1.metric("Illegal Fishing Days", int(illegal_days))
    c2.metric("Avg VIIRS/Night", f"{avg_viirs:.1f}")
    c3.metric("Avg AIS/Night", f"{avg_ais:.1f}")
    c4.metric("Avg Unregistered in MNP", f"{avg_gap:.1f}")

    st.markdown("---")

    # ── Date filter ────────────────────────────────
    days_back = st.slider("Days back", 30, len(vessel_daily), min(180, len(vessel_daily)), key="fishing_days")
    cutoff = vessel_daily["date"].max() - pd.Timedelta(days=days_back)
    vd = vessel_daily[vessel_daily["date"] >= cutoff]

    # ── VIIRS vs AIS Over Time ────────────────────
    st.subheader("📡 Daily Vessel Detection: VIIRS vs AIS")
    fig = go.Figure()
    if "total_viirs" in vd.columns:
        fig.add_trace(go.Scatter(x=vd["date"], y=vd["total_viirs"], name="VIIRS (All Vessels)",
                                 fill="tozeroy", fillcolor="rgba(0,188,212,0.1)",
                                 line=dict(color="#00BCD4", width=2)))
    if "total_ais" in vd.columns:
        fig.add_trace(go.Scatter(x=vd["date"], y=vd["total_ais"], name="AIS (Registered)",
                                 line=dict(color="#4CAF50", width=2)))
    if "viirs_only_mnp" in vd.columns:
        fig.add_trace(go.Bar(x=vd["date"], y=vd["viirs_only_mnp"],
                             name="Unregistered in MNP", marker_color="rgba(255,68,68,0.7)"))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=360, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        yaxis_title="Vessel Count", xaxis_title=None,
        barmode="overlay",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Illegal Flags Timeline ────────────────────
    st.subheader("🚫 Illegal Fishing Flags")
    if "illegal_flag" in vd.columns:
        illegal_dates = vd[vd["illegal_flag"] == 1]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=vd["date"],
            y=vd["illegal_flag"].fillna(0),
            marker_color=vd["illegal_flag"].apply(
                lambda v: "#FF4444" if v == 1 else "#1E3A4A"
            ).tolist(),
            name="Illegal Flag",
        ))
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=180, xaxis_gridcolor="#1E3A4A", yaxis_gridcolor="#1E3A4A",
            yaxis=dict(tickvals=[0, 1], ticktext=["Clear", "ILLEGAL"]),
        )
        st.plotly_chart(fig2, use_container_width=True)

        if not illegal_dates.empty:
            st.markdown("**Illegal Fishing Incident Dates:**")
            st.dataframe(
                illegal_dates[["date", "total_viirs", "total_ais", "viirs_only_mnp"]].assign(
                    date=lambda df: df["date"].dt.strftime("%Y-%m-%d")
                ).rename(columns={
                    "date": "Date", "total_viirs": "VIIRS",
                    "total_ais": "AIS", "viirs_only_mnp": "Unregistered in MNP"
                }),
                use_container_width=True,
            )

    st.markdown("---")

    # ── Vessel Detections Map ─────────────────────
    st.subheader("🗺️ Vessel Detection Map")
    if not vessel_det.empty:
        # Filter to date range
        vdet = vessel_det[vessel_det["date"] >= cutoff].copy()

        if not vdet.empty:
            # Color by source
            source_colors = {
                "ais":        [76, 175, 80, 180],    # Green
                "viirs":      [0, 188, 212, 180],    # Cyan
                "viirs_only": [255, 68, 68, 220],    # Red
            }
            vdet["color"] = vdet["source"].map(
                lambda s: source_colors.get(s, [150, 150, 150, 150])
            )

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=vdet,
                get_position=["lon", "lat"],
                get_color="color",
                get_radius=500,
                pickable=True,
            )
            view_state = pdk.ViewState(
                latitude=22.52, longitude=69.93, zoom=9, pitch=30
            )
            tooltip = {
                "html": "<b>Source:</b> {source}<br/><b>Date:</b> {date}<br/><b>Inside MNP:</b> {inside_mnp}",
                "style": {"backgroundColor": "#0D1B2A", "color": "#E0E0E0"},
            }
            deck = pdk.Deck(
                layers=[layer], initial_view_state=view_state, tooltip=tooltip,
                map_style="mapbox://styles/mapbox/dark-v11",
            )
            st.pydeck_chart(deck)
            st.caption("🟢 AIS (registered)  🔵 VIIRS (all)  🔴 VIIRS-only unregistered (illegal)")
        else:
            st.info("No vessel detections in selected date range.")

    # ── Detection Source Breakdown ────────────────
    st.markdown("---")
    st.subheader("Detection Source Breakdown")
    if not vessel_det.empty:
        vdet_range = vessel_det[vessel_det["date"] >= cutoff]
        if not vdet_range.empty:
            source_counts = vdet_range["source"].value_counts().reset_index()
            source_counts.columns = ["source", "count"]
            color_map = {"ais": "#4CAF50", "viirs": "#00BCD4", "viirs_only": "#FF4444"}
            fig = px.pie(source_counts, names="source", values="count",
                         color="source", color_discrete_map=color_map, hole=0.4)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280)
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 6 — MAP VIEW
# ══════════════════════════════════════════════

elif page == "🗺️  Map View":
    st.title("🗺️ Reef Zone Map — Gulf of Kutch MNP")

    snap = get_latest_zone_snapshot()
    obs = load_observations()

    # Build map data
    map_data = []
    for zone_id, meta in ZONE_META.items():
        level = "GREEN"
        urgency = 0.0
        sst = None
        dhw = None
        if not snap.empty:
            row = snap[snap["zone_id"] == zone_id]
            if not row.empty:
                level = row.iloc[0].get("alert_level", "GREEN")
                urgency = float(row.iloc[0].get("urgency_score", 0))
                sst = float(row.iloc[0].get("sst", 0))
                dhw = float(row.iloc[0].get("dhw", 0))

        color_hex = ALERT_COLORS.get(level, "#9E9E9E")
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)

        map_data.append({
            "zone_id": zone_id,
            "zone_name": meta["name"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "alert_level": level,
            "urgency_score": urgency,
            "sst": sst,
            "dhw": dhw,
            "color": [r, g, b, 200],
            "radius": int(1500 + urgency * 3000),
        })

    map_df = pd.DataFrame(map_data)

    # Scatter layer (zones)
    zone_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position=["lon", "lat"],
        get_color="color",
        get_radius="radius",
        pickable=True,
        auto_highlight=True,
    )

    # Text labels
    text_layer = pdk.Layer(
        "TextLayer",
        data=map_df,
        get_position=["lon", "lat"],
        get_text="zone_name",
        get_size=14,
        get_color=[255, 255, 255],
        get_alignment_baseline="'bottom'",
        get_anchor="'middle'",
    )

    view_state = pdk.ViewState(
        latitude=22.53, longitude=69.92, zoom=9.2, pitch=40, bearing=0
    )
    tooltip = {
        "html": """
            <div style='background:#0D1B2A; padding:10px; border-radius:8px; color:#E0E0E0'>
                <b>{zone_name}</b><br/>
                Alert: <b>{alert_level}</b><br/>
                Urgency: <b>{urgency_score}</b><br/>
                SST: <b>{sst}°C</b><br/>
                DHW: <b>{dhw} °C-wks</b>
            </div>
        """,
        "style": {"backgroundColor": "transparent"},
    }

    deck = pdk.Deck(
        layers=[zone_layer, text_layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="mapbox://styles/mapbox/satellite-v9",
    )
    st.pydeck_chart(deck, use_container_width=True)

    # Legend
    st.markdown("""
    <div style='display:flex; gap:20px; padding:12px 0'>
        <span style='color:#FF4444'>● RED — Immediate action required (Urgency ≥ 0.65)</span>
        <span style='color:#FF8C00'>● ORANGE — High risk (≥ 0.45)</span>
        <span style='color:#FFD700'>● YELLOW — Watch (≥ 0.25)</span>
        <span style='color:#00C853'>● GREEN — Normal</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Zone Data Table ────────────────────────────
    st.subheader("Zone Status Summary")
    if not map_df.empty:
        display_df = map_df[["zone_name", "alert_level", "urgency_score", "sst", "dhw"]].copy()
        display_df.columns = ["Zone", "Alert Level", "Urgency Score", "SST (°C)", "DHW (°C-wks)"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # ── SST Heatmap ────────────────────────────────
    st.markdown("---")
    st.subheader("🌡️ SST Heatmap — Monthly Averages by Zone")
    obs = load_observations()
    if not obs.empty:
        obs["month"] = obs["date"].dt.to_period("M").astype(str)
        obs["zone_name"] = obs["zone_id"].map(lambda z: ZONE_META.get(z, {}).get("name", z))
        monthly = obs.groupby(["month", "zone_name"])["sst"].mean().reset_index()
        pivot = monthly.pivot(index="zone_name", columns="month", values="sst")

        # Keep last 24 months
        pivot = pivot[sorted(pivot.columns)[-24:]]

        fig = px.imshow(
            pivot,
            color_continuous_scale="RdYlBu_r",
            aspect="auto",
            labels=dict(color="SST (°C)"),
            zmin=26, zmax=32,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=300,
            xaxis_title="Month",
            yaxis_title=None,
        )
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE 7 — AI RANGER ASSISTANT
# ══════════════════════════════════════════════

elif page == "🤖  AI Ranger Assistant":
    st.title("🤖 AI Ranger Assistant")
    st.caption("Powered by Groq · Llama 3.3 70B · Context-aware coral reef monitoring intelligence")

    # Check API key
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent.parent / ".env")
    except Exception:
        pass

    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        st.warning("GROQ_API_KEY not found in .env — AI assistant disabled. Set the key to enable chat.")
        st.stop()

    # Build context snapshot
    @st.cache_data(ttl=300)
    def build_context_snapshot():
        snap = get_latest_zone_snapshot()
        alerts = load_alerts()
        forecast = load_forecast()

        parts = ["=== CORALGUARD CURRENT STATE ===\n"]

        if not snap.empty:
            parts.append("ZONE STATUS (latest):")
            for _, row in snap.iterrows():
                zone_name = ZONE_META.get(row["zone_id"], {}).get("name", row["zone_id"])
                parts.append(
                    f"  {zone_name}: {row.get('alert_level','?')} | SST={row.get('sst',0):.2f}°C | "
                    f"DHW={row.get('dhw',0):.2f} | Urgency={row.get('urgency_score',0):.2f} | "
                    f"Z={row.get('sst_zscore',0):.2f} | Consec.Days={int(row.get('consec_anomalous_days',0) or 0)}"
                )

        if not alerts.empty:
            recent_alerts = alerts.head(10)
            parts.append("\nRECENT ALERTS (top 10):")
            for _, row in recent_alerts.iterrows():
                zone_name = ZONE_META.get(row["zone_id"], {}).get("name", row["zone_id"])
                parts.append(
                    f"  [{row.get('alert_level','?')}] {zone_name} on {format_date(row['date'])}: "
                    f"Urgency={row.get('urgency_score',0):.2f} | SST={row.get('sst',0):.2f}°C | DHW={row.get('dhw',0):.2f}"
                )
                action = row.get("recommended_action", "")
                if action and str(action) not in ["nan", "None", ""]:
                    parts.append(f"    → Action: {action}")

        if not forecast.empty and "bleaching_probability" in forecast.columns:
            peak = forecast.groupby("zone_id")["bleaching_probability"].max().reset_index()
            parts.append("\n30-DAY BLEACHING FORECAST (peak probability):")
            for _, row in peak.iterrows():
                zone_name = ZONE_META.get(row["zone_id"], {}).get("name", row["zone_id"])
                parts.append(f"  {zone_name}: {row['bleaching_probability']:.1%}")

        return "\n".join(parts)

    context = build_context_snapshot()

    SYSTEM_PROMPT = f"""You are CoralGuard AI, an expert marine ranger assistant for the Gulf of Kutch Marine National Park (India).
You help field rangers monitor coral reef bleaching risk, interpret data, and take action.

EXPERTISE:
- Coral reef bleaching mechanisms (SST, DHW, hotspot analysis)
- NOAA satellite data interpretation
- Illegal fishing detection via VIIRS/AIS gap analysis
- Gulf of Kutch ecosystem knowledge
- Emergency response protocols for bleaching events

RULES:
1. Always rank zones by urgency when comparing
2. Cite specific metrics (SST, DHW, urgency score, signal count)
3. Flag RED/ORANGE alerts prominently
4. Suggest clear, actionable field responses
5. Note monsoon season (Jun-Sep) reduces data confidence
6. DHW > 4.0 = bleaching risk; DHW > 8.0 = mortality risk
7. Bleaching SST threshold for Gulf of Kutch: 29.5°C

CURRENT SYSTEM DATA:
{context}
"""

    # Chat state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Suggested queries
    if not st.session_state.messages:
        st.markdown("**Suggested questions:**")
        suggestions = [
            "Which zones are at highest risk right now?",
            "Should I deploy a field team today?",
            "What does the 30-day forecast show for Pirotan Island?",
            "Are there any illegal fishing incidents I should know about?",
            "Explain the current DHW levels across all zones.",
        ]
        cols = st.columns(len(suggestions))
        for i, sug in enumerate(suggestions):
            if cols[i].button(sug, key=f"sug_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": sug})
                st.rerun()

    # Chat input
    if prompt := st.chat_input("Ask about reef conditions, alerts, or fishing activity..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consulting AI..."):
                try:
                    from groq import Groq
                    client = Groq(api_key=groq_key)

                    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                    # Include recent history (last 10 turns)
                    for m in st.session_state.messages[-10:]:
                        messages.append({"role": m["role"], "content": m["content"]})

                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=messages,
                        max_tokens=1024,
                        temperature=0.3,
                    )
                    reply = response.choices[0].message.content
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})

                except ImportError:
                    st.error("groq package not installed. Run: pip install groq")
                except Exception as e:
                    st.error(f"AI error: {e}")

    # Clear chat button
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
