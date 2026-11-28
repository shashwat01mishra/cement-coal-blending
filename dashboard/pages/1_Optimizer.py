"""Page 1 — Live Blend Optimizer.

Users enter today's coal quality and kiln operating point. SLSQP finds the
optimal blend. Supports both Original (US/Petcoke two-way) and Extended
(FSA/US/Petcoke three-way) modes.
"""

from pathlib import Path
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Optimizer · Coal Blend",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown("""
<style>
.result-card {
    background: linear-gradient(135deg,rgba(17,24,39,.95),rgba(30,41,59,.8));
    border: 1px solid rgba(99,179,237,.2);
    border-radius: 14px;
    padding: 1.6rem 2rem;
}
.kpi-label { font-size:.78rem; color:#94a3b8; letter-spacing:.08em; text-transform:uppercase; }
.kpi-val   { font-size:2.2rem; font-weight:800; color:#63b3ed; font-family:'JetBrains Mono',monospace; }
.kpi-unit  { font-size:.9rem; color:#64748b; margin-left:.25rem; }
.ok  { color:#34d399; font-weight:700; }
.bad { color:#f87171; font-weight:700; }
.warn { color:#fbbf24; font-weight:700; }
.section-header {
    font-size:1.3rem; font-weight:700; color:#e2e8f0;
    margin-bottom:.6rem; padding-bottom:.4rem;
    border-bottom: 1px solid rgba(99,179,237,.15);
}
</style>
""", unsafe_allow_html=True)

# ── Project path ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ── Load models (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained models…")
def load_models():
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.model import load_model
    try:
        return {
            "shc":      load_model(PROJECT_ROOT / "models" / "xgboost_heat.pkl"),
            "freelime": load_model(PROJECT_ROOT / "models" / "xgboost_freelime.pkl"),
        }
    except FileNotFoundError:
        return None

@st.cache_data(show_spinner=False)
def load_config():
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.data_loader import load_config as _lc
    return _lc(PROJECT_ROOT / "configs" / "config.yaml")

models = load_models()
config = load_config()

if models is None:
    st.error("🚨 **Trained models not found in the `models/` directory!**")
    st.warning("Please run model training first to generate the model artifacts:")
    st.code("python -m src.model --target shc\npython -m src.model --target freelime", language="bash")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Blend Optimizer")
    st.markdown("---")

    mode = st.selectbox(
        "Blend mode",
        options=["Original (US Coal + Petcoke)", "Extended (FSA + US Coal + Petcoke)"],
        index=0,
        help="Original = base two-way blend. Extended = hypothetical FSA overlay.",
    )
    three_way = mode.startswith("Extended")

    st.markdown("---")
    st.markdown("**Kiln Operating Point**")
    coal_feed_rate_tph = st.number_input(
        "Coal Feed Rate in Kiln (TPH)", min_value=5.0, max_value=50.0, value=16.0, step=0.5,
        help="Kiln coal firing rate for the operating point being evaluated.",
    )
    kiln_rpm = st.number_input(
        "Kiln RPM", min_value=1.0, max_value=6.0, value=3.5, step=0.1,
        help="Kiln speed (RPM) for the operating point being evaluated.",
    )
    ph_fan_speed = st.number_input(
        "PH Fan Speed (RPM)", min_value=300.0, max_value=1000.0, value=650.0, step=10.0,
        help="Preheater fan speed (RPM) for the operating point being evaluated.",
    )

    st.markdown("---")
    st.markdown("**Optimization Objective**")
    if three_way:
        obj_options = {
            "Maximize FSA Fraction": "maximize_fsa",
            "Minimize Blend Cost": "minimize_cost"
        }
    else:
        obj_options = {
            "Minimize SHC": "minimize_shc",
            "Minimize Blend Cost": "minimize_cost"
        }
    obj_display = st.selectbox(
        "Objective",
        options=list(obj_options.keys()),
        index=0,
        help="Select the optimization criteria for the algorithm."
    )
    objective = obj_options[obj_display]

    st.markdown("---")
    with st.expander("Indicative Fuel Prices (₹/Ton)", expanded=False):
        st.caption("Pricing is highly volatile. Configure current market rates below:")
        if three_way:
            fsa_price = st.number_input("FSA Coal (₹/Ton)", value=3500.0, step=100.0, key="fsa_price")
        else:
            fsa_price = 3500.0
        us_price = st.number_input("US Coal (₹/Ton)", value=9500.0, step=100.0, key="us_price")
        pet_price = st.number_input("Petcoke (₹/Ton)", value=13000.0, step=100.0, key="pet_price")

    st.markdown("---")
    with st.expander("Coal quality inputs (advanced)", expanded=False):
        if three_way:
            st.markdown("**FSA (Indian) Coal**")
            fsa_gcv      = st.number_input("GCV (kcal/kg)", value=4000.0, step=50.0, key="fsa_gcv")
            fsa_ash      = st.number_input("Ash (%)",        value=38.0,  step=0.5,  key="fsa_ash")
            fsa_moisture = st.number_input("Moisture (%)",   value=10.0,  step=0.5,  key="fsa_moisture")

        st.markdown("**US Coal**")
        us_gcv      = st.number_input("GCV (kcal/kg)", value=6300.0, step=50.0, key="us_gcv")
        us_ash      = st.number_input("Ash (%)",        value=12.0,  step=0.5,  key="us_ash")
        us_moisture = st.number_input("Moisture (%)",   value=8.0,   step=0.5,  key="us_moisture")

        st.markdown("**Petcoke**")
        pet_gcv      = st.number_input("GCV (kcal/kg)", value=8000.0, step=50.0, key="pet_gcv")
        pet_ash      = st.number_input("Ash (%)",        value=0.5,   step=0.1,  key="pet_ash")
        pet_moisture = st.number_input("Moisture (%)",   value=1.5,   step=0.1,  key="pet_moisture")

    st.markdown("---")
    st.markdown("**Constraint thresholds**")
    shc_max  = st.number_input("Max SHC (kcal/kg clinker)", value=850.0, step=5.0, key="shc_max")
    fl_max   = st.number_input("Max Free Lime (%)",          value=2.0,   step=0.1, key="fl_max")

    run_btn = st.button("▶  Run Optimizer", type="primary", use_container_width=True)

# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("## ⚙️ Live Blend Optimizer")
st.caption(
    "SLSQP/Differential Evolution minimizes SHC/Cost subject to free lime ≤ threshold · "
    "Extended mode maximizes FSA fraction or minimizes cost within the same constraints."
)
st.markdown("---")

if not run_btn:
    st.info(
        "Configure coal properties, fuel prices, and kiln operating point in the sidebar, "
        "then click **▶ Run Optimizer**.",
        icon="🔍",
    )
    st.stop()

# ── Run optimisation ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(PROJECT_ROOT))
from src.optimizer import optimize_blend

cfg = dict(config)
cfg["coal_feed_rate_tph"] = coal_feed_rate_tph
cfg["kiln_rpm"]           = kiln_rpm
cfg["ph_fan_speed"]       = ph_fan_speed
cfg["operational_limits"] = {"shc_max": shc_max, "free_lime_max": fl_max}
cfg["fuel_prices"] = {"fsa": fsa_price, "us": us_price, "petcoke": pet_price}

us_props  = {"gcv": us_gcv,  "ash": us_ash,  "moisture": us_moisture}
pet_props = {"gcv": pet_gcv, "ash": pet_ash, "moisture": pet_moisture}

try:
    with st.spinner("Optimizing blend…"):
        if three_way:
            fsa_props = {"gcv": fsa_gcv, "ash": fsa_ash, "moisture": fsa_moisture}
            result = optimize_blend(
                model=models,
                fsa_props=fsa_props,
                imported_props={"us": us_props, "petcoke": pet_props},
                config=cfg,
                objective=objective,
            )
        else:
            result = optimize_blend(
                model=models,
                fsa_props=us_props,
                imported_props=pet_props,
                config=cfg,
                objective=objective,
            )
except Exception as exc:
    st.error(f"Optimizer error: {exc}")
    st.stop()

# ── Extract results ───────────────────────────────────────────────────────────
shc_pred  = result.get("predicted_shc",       np.nan)
fl_pred   = result.get("predicted_free_lime",  np.nan)
w_fsa     = result.get("fsa_fraction",         0.0)
w_us      = result.get("us_fraction",          result.get("fsa_fraction", 0.0))
w_pet     = result.get("petcoke_fraction",      0.0)

# Normalise fractions for two-way mode result structure
if not three_way:
    w_fsa = 0.0
    w_us  = result.get("us_fraction",      result.get("fsa_fraction", 0.0))
    w_pet = result.get("petcoke_fraction", 0.0)

shc_ok = shc_pred <= shc_max
fl_ok  = fl_pred  <= fl_max

# ── KPI Row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    status_icon = "✅" if shc_ok else "❌"
    st.metric(f"{status_icon} Predicted SHC", f"{shc_pred:.1f}", "kcal/kg clinker")
with k2:
    fl_icon = "✅" if fl_ok else "❌"
    st.metric(f"{fl_icon} Predicted Free Lime", f"{fl_pred:.3f}", "%")
with k3:
    all_ok = shc_ok and fl_ok
    status_str = "All constraints met" if all_ok else "Constraint(s) violated"
    st.metric("Constraint status", "PASS" if all_ok else "FAIL", status_str)
with k4:
    converged = result.get("success", True)
    st.metric("Solver", "Converged ✓" if converged else "Not converged ✗", "DE / Grid")
with k5:
    blend_cost = result.get("blend_cost", np.nan)
    st.metric("Optimized Cost", f"₹{blend_cost:.2f}", "per Ton of Coal")

st.markdown("---")

# ── Two-column layout: pie + detail table ─────────────────────────────────────
col_pie, col_detail = st.columns([1, 1], gap="large")

with col_pie:
    st.markdown('<div class="section-header">Optimal blend composition</div>', unsafe_allow_html=True)

    if three_way:
        labels  = ["FSA Coal", "US Coal", "Petcoke"]
        values  = [w_fsa * 100, w_us * 100, w_pet * 100]
        colors  = ["#22d3ee", "#3b82f6", "#f59e0b"]
    else:
        labels  = ["US Coal", "Petcoke"]
        values  = [w_us * 100, w_pet * 100]
        colors  = ["#3b82f6", "#f59e0b"]

    fig_pie = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.52,
        marker=dict(colors=colors, line=dict(color="#0a0e1a", width=2)),
        textinfo="label+percent",
        textfont=dict(color="#e2e8f0", size=13),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20, l=20, r=20),
        legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
        annotations=[dict(
            text=f"<b>{values[0]:.0f}%</b><br>{'FSA' if three_way else 'US'}" if three_way
                 else f"<b>{values[0]:.0f}%</b><br>US Coal",
            x=0.5, y=0.5, font_size=15, showarrow=False,
            font=dict(color="#e2e8f0"),
        )],
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col_detail:
    st.markdown('<div class="section-header">Blend detail & properties</div>', unsafe_allow_html=True)

    # Blend property calculation
    if three_way:
        blend_gcv  = fsa_gcv*w_fsa      + us_gcv*w_us      + pet_gcv*w_pet
        blend_ash  = fsa_ash*w_fsa      + us_ash*w_us      + pet_ash*w_pet
        blend_mois = fsa_moisture*w_fsa + us_moisture*w_us + pet_moisture*w_pet
    else:
        blend_gcv  = us_gcv*w_us      + pet_gcv*w_pet
        blend_ash  = us_ash*w_us      + pet_ash*w_pet
        blend_mois = us_moisture*w_us + pet_moisture*w_pet

    rows = []
    if three_way:
        rows.append({"Stream": "FSA Coal",  "Fraction (%)": f"{w_fsa*100:.1f}",
                     "GCV (kcal/kg)": f"{fsa_gcv:.0f}", "Ash (%)": f"{fsa_ash:.1f}",
                     "Moisture (%)": f"{fsa_moisture:.1f}"})
    rows.append({"Stream": "US Coal",   "Fraction (%)": f"{w_us*100:.1f}",
                 "GCV (kcal/kg)": f"{us_gcv:.0f}", "Ash (%)": f"{us_ash:.1f}",
                 "Moisture (%)": f"{us_moisture:.1f}"})
    rows.append({"Stream": "Petcoke",   "Fraction (%)": f"{w_pet*100:.1f}",
                 "GCV (kcal/kg)": f"{pet_gcv:.0f}", "Ash (%)": f"{pet_ash:.1f}",
                 "Moisture (%)": f"{pet_moisture:.1f}"})
    rows.append({"Stream": "⬛ Blend",  "Fraction (%)": "100.0",
                 "GCV (kcal/kg)": f"{blend_gcv:.0f}", "Ash (%)": f"{blend_ash:.2f}",
                 "Moisture (%)": f"{blend_mois:.2f}"})

    import pandas as pd
    df_rows = pd.DataFrame(rows)
    st.dataframe(df_rows, use_container_width=True, hide_index=True)

    # ── Export Options ────────────────────────────────────────────────────────
    st.write("")
    
    # 1. Prepare CSV
    csv_data = df_rows.to_csv(index=False)
    
    # 2. Prepare TXT Report
    report_text = f"""==================================================
COAL BLEND OPTIMIZATION REPORT (synthetic-data models)
==================================================
Mode: {mode}
Kiln Operating Point:
- Coal Feed Rate in Kiln: {coal_feed_rate_tph:.1f} TPH
- Kiln RPM: {kiln_rpm:.1f}
- PH Fan Speed: {ph_fan_speed:.1f} RPM

Constraints & Thresholds:
- Max SHC allowed: {shc_max:.1f} kcal/kg
- Max Free Lime allowed: {fl_max:.2f} %

Optimization Predictions:
- Predicted SHC: {shc_pred:.1f} kcal/kg ({"PASS" if shc_ok else "FAIL"})
- Predicted Free Lime: {fl_pred:.3f} % ({"PASS" if fl_ok else "FAIL"})
- Overall Constraint Status: {"PASS" if all_ok else "FAIL"}
- Solver Convergence: {"SUCCESS" if converged else "FAILED"}

Optimal Blend Details:
--------------------------------------------------
"""
    for row_item in rows:
        report_text += f"{row_item['Stream']}: Fraction={row_item['Fraction (%)']}%, GCV={row_item['GCV (kcal/kg)']} kcal/kg, Ash={row_item['Ash (%)']}%, Moisture={row_item['Moisture (%)']}%\n"
    report_text += "=================================================="

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        st.download_button(
            label="📥 Export Blend Details (CSV)",
            data=csv_data,
            file_name="optimal_coal_blend.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_btn2:
        st.download_button(
            label="📄 Download Full Report (TXT)",
            data=report_text,
            file_name="optimal_coal_blend_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("---")
    st.markdown("**Kiln operating point used**")
    st.markdown(
        f"- Coal Feed Rate: **{coal_feed_rate_tph:.1f} TPH**  \n"
        f"- Kiln RPM: **{kiln_rpm:.1f}**  \n"
        f"- PH Fan Speed: **{ph_fan_speed:.1f} RPM**  \n"
        f"- SHC reference GCV: **7 000 kcal/kg** *(β₁=6.0, β₂=0.04)*"
    )

# ── Gauge chart: SHC ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">SHC & Free Lime gauges</div>', unsafe_allow_html=True)

g1, g2 = st.columns(2)

def make_gauge(title, value, low, high, unit, thresholds):
    """Create a Plotly gauge with a dark background."""
    bar_color = "#34d399" if value <= thresholds[0] else ("#fbbf24" if value <= thresholds[1] else "#f87171")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        delta={"reference": thresholds[0], "valueformat": ".2f"},
        title={"text": f"<b>{title}</b><br><span style='color:#64748b;font-size:.75rem'>{unit}</span>",
               "font": {"color": "#e2e8f0", "size": 14}},
        number={"font": {"color": "#63b3ed", "size": 40, "family": "JetBrains Mono"},
                "valueformat": ".2f"},
        gauge={
            "axis": {"range": [low, high], "tickcolor": "#475569",
                     "tickfont": {"color": "#64748b"}},
            "bar": {"color": bar_color, "thickness": 0.26},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [low, thresholds[0]],  "color": "rgba(52,211,153,.08)"},
                {"range": [thresholds[0], thresholds[1]], "color": "rgba(251,191,36,.08)"},
                {"range": [thresholds[1], high],  "color": "rgba(248,113,113,.08)"},
            ],
            "threshold": {"line": {"color": "#f87171", "width": 3},
                          "thickness": 0.75, "value": thresholds[0]},
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        margin=dict(t=60, b=20, l=30, r=30),
        height=280,
    )
    return fig

with g1:
    st.plotly_chart(
        make_gauge("Specific Heat Consumption", shc_pred, 600, 1200, "kcal / kg clinker",
                   [shc_max, shc_max * 1.1]),
        use_container_width=True,
    )

with g2:
    st.plotly_chart(
        make_gauge("Free Lime", fl_pred, 0.5, 3.5, "%",
                   [fl_max, fl_max * 1.15]),
        use_container_width=True,
    )

# ── Sensitivity sweep (blend GCV vs SHC) ──────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Sensitivity: petcoke fraction vs predicted SHC</div>',
            unsafe_allow_html=True)
st.caption("How SHC responds to shifting petcoke fraction at the current kiln operating point. "
           "Higher petcoke → higher GCV → lower SHC, but nonlinearly via XGBoost.")

if three_way:
    fsa_fraction_sweep = w_fsa
    fsa_props_sweep = {"gcv": fsa_gcv, "ash": fsa_ash, "moisture": fsa_moisture}
    max_pet = 1.0 - w_fsa
else:
    fsa_fraction_sweep = 0.0
    fsa_props_sweep = {"gcv": 0.0, "ash": 0.0, "moisture": 0.0}
    max_pet = 1.0

pet_fracs = np.linspace(0, max_pet, 60)
shc_sweep, fl_sweep = [], []

import sys
sys.path.insert(0, str(PROJECT_ROOT))
from src.features import compute_blend_properties

for fp in pet_fracs:
    fu = 1.0 - fsa_fraction_sweep - fp
    fu = max(0.0, fu)
    blend = compute_blend_properties(
        fsa_fraction=fsa_fraction_sweep,
        us_fraction=fu,
        petcoke_fraction=fp,
        us_props=us_props,
        petcoke_props=pet_props,
        fsa_props=fsa_props_sweep,
    )
    X = np.array([[coal_feed_rate_tph, kiln_rpm, ph_fan_speed, blend["blend_gcv"], blend["blend_ash"],
                   blend["blend_moisture"]]])
    shc_sweep.append(float(models["shc"].predict(X)[0]))
    fl_sweep.append(float(models["freelime"].predict(X)[0]))

# Verify that at optimal petcoke fraction, predicted SHC from sweep aligns with optimizer's prediction
opt_sweep_blend = compute_blend_properties(
    fsa_fraction=fsa_fraction_sweep,
    us_fraction=w_us,
    petcoke_fraction=w_pet,
    us_props=us_props,
    petcoke_props=pet_props,
    fsa_props=fsa_props_sweep,
)
X_opt = np.array([[coal_feed_rate_tph, kiln_rpm, ph_fan_speed, opt_sweep_blend["blend_gcv"], opt_sweep_blend["blend_ash"],
               opt_sweep_blend["blend_moisture"]]])
shc_at_opt_check = float(models["shc"].predict(X_opt)[0])
assert abs(shc_at_opt_check - shc_pred) < 1e-4, f"Mismatch: sweep check {shc_at_opt_check} vs optimized {shc_pred}"

fig_sweep = go.Figure()
fig_sweep.add_trace(go.Scatter(
    x=pet_fracs * 100, y=shc_sweep, name="SHC",
    line=dict(color="#3b82f6", width=2.5),
    fill="tozeroy", fillcolor="rgba(59,130,246,0.06)",
))
fig_sweep.add_hline(y=shc_max, line_dash="dash", line_color="#f87171",
                    annotation_text=f"SHC limit ({shc_max:.0f})",
                    annotation_font_color="#f87171", annotation_position="top right")
# Mark optimal
opt_x = w_pet * 100
opt_y = shc_pred
fig_sweep.add_trace(go.Scatter(
    x=[opt_x], y=[opt_y], mode="markers",
    marker=dict(size=12, color="#34d399", symbol="diamond",
                line=dict(color="#fff", width=2)),
    name="Optimal point",
    hovertemplate=f"Petcoke: {opt_x:.1f}%<br>SHC: {opt_y:.1f} kcal/kg<extra></extra>",
))
fig_sweep.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(title="Petcoke fraction (%)", color="#64748b",
               gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(title="Predicted SHC (kcal/kg)", color="#64748b",
               gridcolor="rgba(255,255,255,0.05)"),
    legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
    font=dict(color="#94a3b8"),
    margin=dict(t=20, b=40, l=60, r=20),
    height=340,
)
st.plotly_chart(fig_sweep, use_container_width=True)

st.markdown("---")
with st.expander("ℹ️ Indicative Reference Prices & Volatility", expanded=False):
    st.markdown("""
    **Pricing Defaults Methodology:**
    The default prices are illustrative starting defaults representing estimated plant-gate costs in Indian Rupees (ROM price + average rail freight + statutory taxes/royalties):
    * **Indian FSA Coal (Grade G11):** **₹3,500.0/Ton** — Grounded in Coal India pithead representative ROM price (~₹1,969/tonne) + average rail logistics and royalties.
    * **Imported US Coal:** **₹9,500.0/Ton** — Grounded in market index averages for US steam coal delivered to Indian ports + local handling.
    * **Petcoke:** **₹13,000.0/Ton** — Grounded in domestic refinery prices and international indices. 
    
    > [!NOTE]
    > **Commodity Volatility Warning:** 
    > Global energy commodity pricing is highly volatile. For instance, in domestic markets, petcoke prices frequently experience significant swings. **Always input current market procurement pricing for production blends.**
    """)

