"""Page 3 — Model Performance.

Shows XGBoost train/test metrics, actual-vs-predicted scatter plots,
residual distributions, and feature importances for both the SHC and
Free Lime models.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import r2_score, mean_absolute_error

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Performance · Coal Blend",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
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
.model-badge {
    display: inline-block;
    padding: .2rem .7rem;
    border-radius: 6px;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
}
.badge-shc  { background: rgba(59,130,246,.2); color: #63b3ed; border: 1px solid rgba(59,130,246,.35); }
.badge-fl   { background: rgba(245,158,11,.2); color: #fbbf24; border: 1px solid rgba(245,158,11,.35); }
.note-box {
    background: rgba(14,165,233,.08);
    border: 1px solid rgba(14,165,233,.25);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    color: #94a3b8;
    font-size: .875rem;
    line-height: 1.65;
}
</style>
""", unsafe_allow_html=True)

# ── Project path & imports ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import get_feature_columns
from src.model import load_model, split_frames
from src.synthetic_targets import noise_ceiling_r2

FEATURE_COLS = get_feature_columns()
FEATURE_LABELS = {
    "coal_feed_rate_tph": "Coal Feed Rate (TPH)",
    "kiln_rpm":           "Kiln RPM",
    "ph_fan_speed":       "PH Fan Speed",
    "blend_gcv":          "Blend GCV",
    "blend_ash":          "Blend Ash %",
    "blend_moisture":     "Blend Moisture %",
}

DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
    margin=dict(t=40, b=40, l=60, r=20),
)

# ── Load data & models (cached) ───────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_dataset():
    df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "training_dataset.csv")
    return df

@st.cache_resource(show_spinner="Loading models…")
def load_models():
    return {
        "shc":      load_model(PROJECT_ROOT / "models" / "xgboost_heat.pkl"),
        "freelime": load_model(PROJECT_ROOT / "models" / "xgboost_freelime.pkl"),
    }

df = load_dataset()
models = load_models()

# ── Same held-out time split as model.py (the generator's `split` column) ─────
df_clean = df.dropna(subset=FEATURE_COLS + ["shc", "free_lime"]).copy()
df_train, df_test = split_frames(df_clean)

X_tr = df_train[FEATURE_COLS].values
X_te = df_test[FEATURE_COLS].values

yshc_tr = df_train["shc"].values
yshc_te = df_test["shc"].values

yfl_tr = df_train["free_lime"].values
yfl_te = df_test["free_lime"].values

# Predictions
shc_tr_pred  = models["shc"].predict(X_tr)
shc_te_pred  = models["shc"].predict(X_te)
fl_tr_pred   = models["freelime"].predict(X_tr)
fl_te_pred   = models["freelime"].predict(X_te)

# Split test indices by _augmented
is_base_te = df_test["_augmented"] == False
is_aug_te  = df_test["_augmented"] == True

yshc_te_base = yshc_te[is_base_te]
shc_te_pred_base = shc_te_pred[is_base_te]
yfl_te_base = yfl_te[is_base_te]
fl_te_pred_base = fl_te_pred[is_base_te]

yshc_te_aug = yshc_te[is_aug_te]
shc_te_pred_aug = shc_te_pred[is_aug_te]
yfl_te_aug = yfl_te[is_aug_te]
fl_te_pred_aug = fl_te_pred[is_aug_te]

metrics = {
    "shc": {
        "train_r2":  r2_score(yshc_tr, shc_tr_pred),
        "train_mae": mean_absolute_error(yshc_tr, shc_tr_pred),
        "test_r2_base": r2_score(yshc_te_base, shc_te_pred_base) if len(yshc_te_base) > 1 else 0.0,
        "test_mae_base": mean_absolute_error(yshc_te_base, shc_te_pred_base) if len(yshc_te_base) > 0 else 0.0,
        "test_r2_aug": r2_score(yshc_te_aug, shc_te_pred_aug) if len(yshc_te_aug) > 1 else 0.0,
        "test_mae_aug": mean_absolute_error(yshc_te_aug, shc_te_pred_aug) if len(yshc_te_aug) > 0 else 0.0,
        "test_r2_overall": r2_score(yshc_te, shc_te_pred),
        "test_mae_overall": mean_absolute_error(yshc_te, shc_te_pred),
    },
    "freelime": {
        "train_r2":  r2_score(yfl_tr, fl_tr_pred),
        "train_mae": mean_absolute_error(yfl_tr, fl_tr_pred),
        "test_r2_base": r2_score(yfl_te_base, fl_te_pred_base) if len(yfl_te_base) > 1 else 0.0,
        "test_mae_base": mean_absolute_error(yfl_te_base, fl_te_pred_base) if len(yfl_te_base) > 0 else 0.0,
        "test_r2_aug": r2_score(yfl_te_aug, fl_te_pred_aug) if len(yfl_te_aug) > 1 else 0.0,
        "test_mae_aug": mean_absolute_error(yfl_te_aug, fl_te_pred_aug) if len(yfl_te_aug) > 0 else 0.0,
        "test_r2_overall": r2_score(yfl_te, fl_te_pred),
        "test_mae_overall": mean_absolute_error(yfl_te, fl_te_pred),
    },
}

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("## 🎯 Model Performance")
st.caption(
    f"XGBoost regressors trained on {len(df_train):,} synthetic rows and evaluated on {len(df_test):,} "
    "held-out rows: the last 20% of synthetic days, plus FSA rows generated only from that period."
)
st.markdown("""
<div class="note-box" style="background-color: rgba(251,191,36,0.06); border: 1px solid rgba(251,191,36,0.25); border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1.5rem;">
<strong style="color:#fbbf24">💡 Why Augmented Rows Exist (FSA Ash-Range Coverage)</strong><br>
FSA (Indian) coal is not part of the base two-way blend (US Coal and Petcoke only, blend ash &le; 16%).
Because XGBoost cannot extrapolate beyond its training distribution, it would incorrectly predict low SHC and Free Lime for 100% FSA blends (ash &asymp; 38%), marking them as feasible.
Augmenting the dataset with 800 synthetic three-way blend rows covering the full FSA ash range (25–42%) teaches the model the physics of high-ash fuels, preventing the optimizer from recommending unburnable blends.
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Metric cards ──────────────────────────────────────────────────────────────
st.markdown("### Summary metrics")
col_shc, col_fl = st.columns(2, gap="large")

def metric_block(label, badge_cls, m, unit_mae):
    st.markdown(f'<span class="model-badge {badge_cls}">{label}</span>', unsafe_allow_html=True)
    df_metrics = pd.DataFrame([
        {
            "Metric": "R² Score",
            "Train Set": f"{m['train_r2']:.4f}",
            "Test (base rows)": f"{m['test_r2_base']:.4f}",
            "Test (FSA rows)": f"{m['test_r2_aug']:.4f}",
            "Test Set (Overall)": f"{m['test_r2_overall']:.4f}"
        },
        {
            "Metric": f"MAE ({unit_mae})",
            "Train Set": f"{m['train_mae']:.3f}",
            "Test (base rows)": f"{m['test_mae_base']:.3f}",
            "Test (FSA rows)": f"{m['test_mae_aug']:.3f}",
            "Test Set (Overall)": f"{m['test_mae_overall']:.3f}"
        }
    ])
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

with col_shc:
    metric_block("SHC Model", "badge-shc", metrics["shc"], "kcal/kg")
with col_fl:
    metric_block("Free Lime Model", "badge-fl", metrics["freelime"], "%")

st.markdown("---")

# ── Interpretation note ───────────────────────────────────────────────────────
_base_te = df_test[~df_test["_augmented"].astype(bool)]
ceil_shc = noise_ceiling_r2(_base_te["shc"], "shc")
ceil_fl = noise_ceiling_r2(_base_te["free_lime"], "free_lime")
st.markdown(f"""
<div class="note-box">
<strong style="color:#e2e8f0">Interpretation</strong><br>
Both targets are synthetic: the formulas in <code>src/synthetic_targets.py</code> plus
Gaussian noise (SHC &sigma; = 12 kcal/kg, free lime &sigma; = 0.1 %). The models are
recovering a known response surface, so R² here measures how closely XGBoost fits
that surface on a held-out time period. It is bounded by the noise ceiling below,
and it says nothing about how well the model would predict a real kiln.<br><br>
<strong>Noise ceiling on held-out base rows:</strong> SHC {ceil_shc:.3f} · free lime {ceil_fl:.3f}
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Actual vs Predicted ───────────────────────────────────────────────────────
st.markdown('<div class="section-header">Actual vs Predicted — Test Set</div>',
            unsafe_allow_html=True)

tab_shc, tab_fl = st.tabs(["⚡ SHC", "🌿 Free Lime"])

def avp_plot(y_true, y_pred, title, color, unit):
    lo = min(y_true.min(), y_pred.min()) * 0.97
    hi = max(y_true.max(), y_pred.max()) * 1.03

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred, mode="markers",
        marker=dict(color=color, size=6, opacity=0.65,
                    line=dict(width=0.3, color="#0a0e1a")),
        name="Test points",
        hovertemplate=f"Actual: %{{x:.2f}} {unit}<br>Predicted: %{{y:.2f}} {unit}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi],
        mode="lines", line=dict(color="#475569", dash="dash", width=1.5),
        name="Perfect prediction", showlegend=True,
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        height=380,
        xaxis=dict(title=f"Actual ({unit})", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title=f"Predicted ({unit})", gridcolor="rgba(255,255,255,0.05)"),
        title=dict(text=f"<b>{title}</b> — R²={r2_score(y_true, y_pred):.4f}",
                   font=dict(color="#e2e8f0", size=14)),
    )
    return fig

with tab_shc:
    fig_avp_shc = avp_plot(yshc_te, shc_te_pred, "SHC", "#3b82f6", "kcal/kg")
    st.plotly_chart(fig_avp_shc, use_container_width=True)

with tab_fl:
    fig_avp_fl = avp_plot(yfl_te, fl_te_pred, "Free Lime", "#f59e0b", "%")
    st.plotly_chart(fig_avp_fl, use_container_width=True)

st.markdown("---")

# ── Residual distributions ────────────────────────────────────────────────────
st.markdown('<div class="section-header">Residual Distributions — Test Set</div>',
            unsafe_allow_html=True)

r1, r2 = st.columns(2, gap="large")

def residual_plot(y_true, y_pred, color, title, unit):
    resid = y_pred - y_true
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Residuals (sorted)", "Histogram"])
    fig.add_trace(go.Scatter(
        x=list(range(len(resid))), y=sorted(resid),
        mode="markers",
        marker=dict(color=color, size=5, opacity=0.6),
        name="Residuals",
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#475569", row=1, col=1)
    fig.add_trace(go.Histogram(
        x=resid, nbinsx=30,
        marker_color=color.replace("1)", "0.45)") if "rgba" in color else color,
        marker_line=dict(color=color, width=0.5),
        name="",
        hovertemplate="Residual: %{x:.2f}<br>Count: %{y}<extra></extra>",
    ), row=1, col=2)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        showlegend=False,
        margin=dict(t=40, b=40, l=50, r=20),
        height=300,
        title=dict(text=f"<b>{title}</b> — MAE: {mean_absolute_error(y_true, y_pred):.3f} {unit}",
                   font=dict(color="#e2e8f0", size=13)),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig

with r1:
    st.plotly_chart(residual_plot(yshc_te, shc_te_pred,
                                  "rgba(59,130,246,1)", "SHC Residuals", "kcal/kg"),
                    use_container_width=True)
with r2:
    st.plotly_chart(residual_plot(yfl_te, fl_te_pred,
                                  "rgba(245,158,11,1)", "Free Lime Residuals", "%"),
                    use_container_width=True)

st.markdown("---")

# ── Feature Importances ───────────────────────────────────────────────────────
st.markdown('<div class="section-header">Feature Importances</div>', unsafe_allow_html=True)

i1, i2 = st.columns(2, gap="large")

def importance_plot(model, title, color):
    feat_labels = [FEATURE_LABELS.get(c, c) for c in FEATURE_COLS]
    imps = model.feature_importances_
    order = np.argsort(imps)
    fig = go.Figure(go.Bar(
        x=imps[order],
        y=[feat_labels[i] for i in order],
        orientation="h",
        marker=dict(
            color=imps[order],
            colorscale=[[0, "rgba(30,41,59,0.8)"], [1, color]],
            line=dict(width=0),
        ),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        height=300,
        xaxis=dict(title="Feature importance (gain)", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        title=dict(text=f"<b>{title}</b>", font=dict(color="#e2e8f0", size=13)),
    )
    return fig

with i1:
    st.plotly_chart(importance_plot(models["shc"], "SHC Model", "#3b82f6"),
                    use_container_width=True)
with i2:
    st.plotly_chart(importance_plot(models["freelime"], "Free Lime Model", "#f59e0b"),
                    use_container_width=True)

# ── Train/Test comparison bar chart ───────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Train vs Test R² Comparison</div>',
            unsafe_allow_html=True)

models_names = ["SHC", "Free Lime"]
train_r2s = [metrics["shc"]["train_r2"], metrics["freelime"]["train_r2"]]
test_r2s  = [metrics["shc"]["test_r2_overall"],  metrics["freelime"]["test_r2_overall"]]

fig_comp = go.Figure()
fig_comp.add_trace(go.Bar(
    name="Train R²", x=models_names, y=train_r2s,
    marker_color="rgba(59,130,246,0.55)",
    marker_line=dict(color="#3b82f6", width=1.5),
    hovertemplate="%{x}: %{y:.4f}<extra>Train</extra>",
))
fig_comp.add_trace(go.Bar(
    name="Test R²", x=models_names, y=test_r2s,
    marker_color="rgba(34,211,238,0.55)",
    marker_line=dict(color="#22d3ee", width=1.5),
    hovertemplate="%{x}: %{y:.4f}<extra>Test</extra>",
))
fig_comp.update_layout(
    **DARK_LAYOUT,
    barmode="group",
    height=300,
    yaxis=dict(title="R² score", gridcolor="rgba(255,255,255,0.05)", range=[0, 1.05]),
    xaxis=dict(gridcolor="rgba(0,0,0,0)"),
    title=dict(text="Train vs Test R² — both models", font=dict(color="#e2e8f0", size=13)),
)
st.plotly_chart(fig_comp, use_container_width=True)
