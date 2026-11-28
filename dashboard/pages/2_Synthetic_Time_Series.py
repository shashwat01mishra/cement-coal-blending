"""Page 2 — Synthetic Time Series.

Interactive Plotly time-series of two years of synthetic daily data:
blend fractions, SHC, Free Lime, clinker production, tyre temperatures.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Synthetic Time Series · Coal Blend",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown("""
<style>
.section-header {
    font-size:1.25rem; font-weight:700; color:#e2e8f0;
    margin-bottom:.5rem; padding-bottom:.35rem;
    border-bottom: 1px solid rgba(99,179,237,.14);
}
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

@st.cache_data(show_spinner="Loading synthetic dataset…")
def load_data() -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "processed" / "merged_dataset.csv"
    df = pd.read_csv(path, parse_dates=["TAG"])
    df = df.sort_values("TAG").reset_index(drop=True)
    df["date"] = df["TAG"]
    return df

df = load_data()

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📈 Synthetic Time Series")
    st.markdown("---")
    date_min = df["date"].min().date()
    date_max = df["date"].max().date()
    d_start, d_end = st.date_input(
        "Date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    st.markdown("---")
    show_shc_limit = st.checkbox("Overlay SHC limit (850 kcal/kg)", value=True)
    show_fl_limit  = st.checkbox("Overlay Free Lime limit (2.0%)",   value=True)
    rolling_days   = st.slider("Rolling average (days)", min_value=1, max_value=30, value=7)

# Filter
mask = (df["date"].dt.date >= d_start) & (df["date"].dt.date <= d_end)
df_f = df[mask].copy()

if df_f.empty:
    st.warning("No data for selected date range.")
    st.stop()

# Rolling averages
df_f["shc_roll"]  = df_f["shc"].rolling(rolling_days, min_periods=1).mean()
df_f["fl_roll"]   = df_f["free_lime"].rolling(rolling_days, min_periods=1).mean()
df_f["us_roll"]   = (df_f["us_fraction"] * 100).rolling(rolling_days, min_periods=1).mean()
df_f["pet_roll"]  = (df_f["petcoke_fraction"] * 100).rolling(rolling_days, min_periods=1).mean()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 📈 Synthetic Time Series")
st.caption(
    f"Showing **{len(df_f):,}** synthetic daily records from "
    f"{d_start.strftime('%d %b %Y')} to {d_end.strftime('%d %b %Y')}  · "
    f"{rolling_days}-day rolling average overlaid."
)
st.markdown("---")

# ── Summary KPIs ──────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Days in range",    f"{len(df_f):,}")
k2.metric("Mean SHC",         f"{df_f['shc'].mean():.0f}", "kcal/kg")
k3.metric("Mean Free Lime",   f"{df_f['free_lime'].mean():.3f}", "%")
k4.metric("SHC ≤ 850 days",   f"{(df_f['shc'] <= 850).sum():,}",
          f"{100*(df_f['shc']<=850).mean():.1f}% of range")
k5.metric("Mean US fraction", f"{df_f['us_fraction'].mean()*100:.1f}", "%")

st.markdown("---")

# ── Plot helper ───────────────────────────────────────────────────────────────
DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"),
    margin=dict(t=40, b=40, l=60, r=20),
    height=320,
)

# ── 1. SHC time series ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Specific Heat Consumption (kcal/kg clinker)</div>',
            unsafe_allow_html=True)

fig_shc = go.Figure()
fig_shc.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["shc"], name="Daily SHC",
    mode="markers",
    marker=dict(size=4, color="rgba(59,130,246,0.45)"),
    hovertemplate="%{x|%d %b %Y}<br>SHC: %{y:.1f} kcal/kg<extra></extra>",
))
fig_shc.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["shc_roll"], name=f"{rolling_days}d avg",
    mode="lines", line=dict(color="#63b3ed", width=2.2),
))
if show_shc_limit:
    fig_shc.add_hline(
        y=850, line_dash="dash", line_color="#f87171",
        annotation_text="SHC limit (850)", annotation_font_color="#f87171",
        annotation_position="top right",
    )
fig_shc.update_layout(
    **DARK_LAYOUT,
    yaxis_title="SHC (kcal/kg clinker)",
)
st.plotly_chart(fig_shc, use_container_width=True)

# ── 2. Free Lime ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Free Lime (%)</div>', unsafe_allow_html=True)

fig_fl = go.Figure()
fig_fl.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["free_lime"], name="Daily Free Lime",
    mode="markers",
    marker=dict(size=4, color="rgba(245,158,11,0.4)"),
    hovertemplate="%{x|%d %b %Y}<br>Free Lime: %{y:.3f}%<extra></extra>",
))
fig_fl.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["fl_roll"], name=f"{rolling_days}d avg",
    mode="lines", line=dict(color="#fbbf24", width=2.2),
))
if show_fl_limit:
    fig_fl.add_hline(
        y=2.0, line_dash="dash", line_color="#f87171",
        annotation_text="Free Lime limit (2.0%)", annotation_font_color="#f87171",
        annotation_position="top right",
    )
fig_fl.update_layout(**DARK_LAYOUT, yaxis_title="Free Lime (%)")
st.plotly_chart(fig_fl, use_container_width=True)

# ── 3. Blend fractions stacked area ──────────────────────────────────────────
st.markdown('<div class="section-header">Daily Blend Fractions (%)</div>', unsafe_allow_html=True)

fig_blend = go.Figure()
fig_blend.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["us_roll"], name="US Coal",
    mode="lines", line=dict(color="#3b82f6", width=2),
    fill="tozeroy", fillcolor="rgba(59,130,246,0.12)",
))
fig_blend.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["pet_roll"], name="Petcoke",
    mode="lines", line=dict(color="#f59e0b", width=2),
    fill="tozeroy", fillcolor="rgba(245,158,11,0.10)",
))
fig_blend.update_layout(
    **DARK_LAYOUT,
    yaxis_title="Blend fraction (%)",
    yaxis_range=[0, 105],
)
st.plotly_chart(fig_blend, use_container_width=True)

# ── 4. Coal Feed Rate & Kiln RPM ────────────────────────────────────────
st.markdown('<div class="section-header">Coal Feed Rate (TPH) & Kiln RPM</div>',
            unsafe_allow_html=True)

fig_prod = make_subplots(specs=[[{"secondary_y": True}]])
fig_prod.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["coal_feed_rate_tph"], name="Coal feed rate (tph)",
    mode="lines", line=dict(color="#22d3ee", width=2),
    hovertemplate="%{x|%d %b %Y}<br>Coal Feed: %{y:.1f} TPH<extra></extra>",
), secondary_y=False)
fig_prod.add_trace(go.Scatter(
    x=df_f["date"], y=df_f["kiln_rpm"], name="Kiln RPM",
    mode="lines", line=dict(color="#a78bfa", width=2),
    hovertemplate="%{x|%d %b %Y}<br>Kiln RPM: %{y:.2f}<extra></extra>",
), secondary_y=True)
fig_prod.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
    margin=dict(t=40, b=40, l=60, r=60),
    height=320,
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
)
fig_prod.update_yaxes(title_text="Coal Feed Rate (TPH)", secondary_y=False,
                      gridcolor="rgba(255,255,255,0.05)", color="#22d3ee")
fig_prod.update_yaxes(title_text="Kiln RPM", secondary_y=True,
                      gridcolor="rgba(0,0,0,0)", color="#a78bfa")
st.plotly_chart(fig_prod, use_container_width=True)

# ── 5. PH Fan Speed distribution ──────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Preheater (PH) Fan Speed Distribution</div>',
            unsafe_allow_html=True)

ta, tb = st.columns(2, gap="large")
with ta:
    fig_tyre = go.Figure()
    fig_tyre.add_trace(go.Histogram(
        x=df_f["ph_fan_speed"],
        nbinsx=40,
        marker_color="rgba(34,211,238,0.55)",
        marker_line=dict(color="rgba(34,211,238,0.8)", width=0.5),
        name="PH fan speed",
        hovertemplate="Speed: %{x:.1f} RPM<br>Count: %{y}<extra></extra>",
    ))
    fig_tyre.update_layout(
        **DARK_LAYOUT,
        xaxis_title="PH Fan Speed (RPM)",
        yaxis_title="Count",
    )
    st.plotly_chart(fig_tyre, use_container_width=True)

with tb:
    # Scatter: PH fan speed vs free lime
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=df_f["ph_fan_speed"], y=df_f["free_lime"],
        mode="markers",
        marker=dict(
            color=df_f["shc"], colorscale="Blues",
            size=6, opacity=0.7,
            colorbar=dict(title=dict(text="SHC", font=dict(color="#94a3b8")),
                          tickfont=dict(color="#94a3b8")),
            line=dict(width=0),
        ),
        hovertemplate="PH Fan: %{x:.1f} RPM<br>Free Lime: %{y:.3f}%<extra></extra>",
        name="",
    ))
    fig_scatter.update_layout(
        **DARK_LAYOUT,
        xaxis_title="PH Fan Speed (RPM)",
        yaxis_title="Free Lime (%)",
        title=dict(text="PH Fan Speed vs Free Lime (coloured by SHC)",
                   font=dict(color="#94a3b8", size=13)),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── 6. Correlation heatmap ────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Feature Correlation Heatmap</div>', unsafe_allow_html=True)

heat_cols = ["coal_feed_rate_tph", "kiln_rpm", "ph_fan_speed", "blend_gcv", "blend_ash", "blend_moisture", "shc", "free_lime"]
corr = df_f[heat_cols].corr()
fig_heat = go.Figure(go.Heatmap(
    z=corr.values,
    x=corr.columns.tolist(),
    y=corr.index.tolist(),
    colorscale="RdBu",
    zmid=0,
    text=np.round(corr.values, 2),
    texttemplate="%{text}",
    textfont=dict(color="#e2e8f0", size=11),
    hovertemplate="%{x} / %{y}: %{z:.3f}<extra></extra>",
))
fig_heat.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", family="Inter"),
    margin=dict(t=20, b=60, l=100, r=20),
    height=360,
    xaxis=dict(tickfont=dict(color="#94a3b8")),
    yaxis=dict(tickfont=dict(color="#94a3b8"), autorange="reversed"),
)
st.plotly_chart(fig_heat, use_container_width=True)
st.caption(
    "Note: Target parameters `shc` and `free_lime` exhibit correlation to kiln operational variables "
    "(coal feed rate, speed, fan load) and fuel blend chemistry based on the physical target modeling."
)
