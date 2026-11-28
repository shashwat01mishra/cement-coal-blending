"""Coal Blend Optimizer — Streamlit landing page.

Serves as the home screen with project context, quick-stats, and navigation links.
All heavy computation lives in the individual pages; this file just sets up global
page config and injects the shared stylesheet.
"""

from pathlib import Path
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Coal Blend Optimizer",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject global CSS ─────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Additional hero styles (page-specific) ────────────────────────────────────
st.markdown("""
<style>
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg,rgba(37,99,235,.25),rgba(14,165,233,.18));
    border: 1px solid rgba(99,179,237,.35);
    border-radius: 999px;
    padding: .25rem 1rem;
    font-size: .78rem;
    font-weight: 600;
    color: #63b3ed;
    letter-spacing: .08em;
    text-transform: uppercase;
    margin-bottom: .75rem;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(135deg,#f1f5f9 30%,#63b3ed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
    margin: 0;
}
.hero-sub {
    font-size: 1.08rem;
    color: #94a3b8;
    margin-top: .6rem;
    max-width: 640px;
    line-height: 1.65;
}
.feature-card {
    background: linear-gradient(135deg,rgba(17,24,39,.92),rgba(30,41,59,.75));
    border: 1px solid rgba(99,179,237,.16);
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    height: 100%;
    transition: border-color .25s, transform .2s;
}
.feature-card:hover { border-color: rgba(99,179,237,.45); transform: translateY(-2px); }
.feature-icon { font-size: 1.8rem; margin-bottom: .6rem; }
.feature-title { font-size: 1rem; font-weight: 700; color: #e2e8f0; margin-bottom: .3rem; }
.feature-desc { font-size: .875rem; color: #94a3b8; line-height: 1.6; }
.tag-real  { background: rgba(16,185,129,.15); color: #34d399; border: 1px solid rgba(52,211,153,.25); border-radius: 4px; padding: .1rem .45rem; font-size: .72rem; font-weight: 600; }
.tag-synth { background: rgba(245,158,11,.15); color: #fbbf24; border: 1px solid rgba(251,191,36,.25); border-radius: 4px; padding: .1rem .45rem; font-size: .72rem; font-weight: 600; }
.divider { border: none; border-top: 1px solid rgba(99,179,237,.12); margin: 2rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-badge">Synthetic-data demonstrator · cement kiln fuel blending</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Coal Blend Optimizer</h1>', unsafe_allow_html=True)
st.markdown("""
<p class="hero-sub">
  An ML pipeline that recommends a daily coal blend ratio for cement kiln firing.
  Trained on two years of <strong style="color:#e2e8f0">fully synthetic</strong> data.
  Constrained on Specific Heat Consumption and Free Lime targets via
  SciPy differential evolution.
</p>
""", unsafe_allow_html=True)

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Quick Stats ───────────────────────────────────────────────────────────────
import json
metrics_path = Path(__file__).parent.parent / "models" / "metrics.json"
metrics_data = {}
if metrics_path.exists():
    try:
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
    except Exception:
        pass

base_days = metrics_data.get("base_days")
augmented_rows = metrics_data.get("augmented_rows")
shc_r2 = metrics_data.get("shc", {}).get("test_base", {}).get("r2")
fl_r2 = metrics_data.get("freelime", {}).get("test_base", {}).get("r2")
_fmt = lambda v: "—" if v is None else f"{v:.3f}"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Synthetic days", f"{base_days or '—'}", f"+{augmented_rows or '—'} FSA rows")
c2.metric("SHC model R²", _fmt(shc_r2), "held-out period")
c3.metric("Free lime R²", _fmt(fl_r2), "held-out period")
c4.metric("Optimizer", "Diff. Evolution", "2-way & 3-way modes")

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Feature Cards ─────────────────────────────────────────────────────────────
st.markdown("### Navigate the dashboard")
fa, fb, fc = st.columns(3, gap="medium")

with fa:
    st.markdown("""
    <div class="feature-card">
      <div class="feature-icon">⚙️</div>
      <div class="feature-title">1 · Blend Optimizer</div>
      <div class="feature-desc">
        Enter today's coal quality parameters and kiln operating point.
        The SLSQP optimizer finds the blend that minimises SHC while
        keeping Free Lime within spec — in either two-way
        (US&nbsp;Coal&nbsp;/&nbsp;Petcoke) or three-way
        (FSA&nbsp;/&nbsp;US&nbsp;/&nbsp;Petcoke) mode.
      </div>
    </div>
    """, unsafe_allow_html=True)

with fb:
    st.markdown("""
    <div class="feature-card">
      <div class="feature-icon">📈</div>
      <div class="feature-title">2 · Synthetic Time Series</div>
      <div class="feature-desc">
        Interactive time-series of two years of synthetic data: blend ratios,
        clinker production, kiln tyre temperatures, computed SHC and
        Free&nbsp;Lime targets. Filter by date range, overlay
        operational limits.
      </div>
    </div>
    """, unsafe_allow_html=True)

with fc:
    st.markdown("""
    <div class="feature-card">
      <div class="feature-icon">🎯</div>
      <div class="feature-title">3 · Model Performance</div>
      <div class="feature-desc">
        Actual&nbsp;vs&nbsp;predicted scatter plots, residual distributions,
        feature importance charts, and train&nbsp;/&nbsp;test R² / MAE for both
        the SHC and Free&nbsp;Lime XGBoost regressors.
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Data Transparency Notice ──────────────────────────────────────────────────
st.markdown("### Data transparency")
col_l, col_r = st.columns(2, gap="large")

with col_l:
    st.markdown("""
**Synthetic operating data** <span class="tag-synth">SYNTHETIC</span>

Every row is generated by `src/generate_synthetic_base.py`. No plant data
is included. Daily operating values (clinker production, coal feed rate,
kiln speed, fan speed, tyre temperature, fuel feeds) are drawn from
round, illustrative normal distributions.

The two targets, SHC and free lime, are produced by the formulas in
`src/synthetic_targets.py` plus Gaussian noise, so the models are
recovering a known response surface, not learning plant behaviour.
""", unsafe_allow_html=True)

with col_r:
    st.markdown("""
**Synthetic coal quality** <span class="tag-synth">SYNTHETIC</span>

Coal quality (GCV, Ash, Moisture, VM, FC) for **US Coal** and **Petcoke** is
generated daily from a correlated multivariate normal distribution set to
published ranges.

**FSA Indian Coal** is not part of the base two-way blend. It is modelled
as a hypothetical third stream (800 synthetic three-way rows) for the
Extended Mode optimizer.

*Sources:* Ministry of Coal Grade specs; USGS Coal Quality Database;
WBCSD Cement CSI fuel guidelines.
""")

st.markdown("""
<hr class="divider">
<p style="color:#475569;font-size:.8rem;text-align:center">
  Practice School – 1 · BITS Pilani · 2026 · synthetic data only
</p>
""", unsafe_allow_html=True)
