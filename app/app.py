"""
app.py — Professional HR Analytics Dashboard
=============================================
Run with:  streamlit run app/app.py
"""

# ── Standard / third-party imports ───────────────────────────────────────────
import os
import sys
import pandas as pd
import numpy as np
import streamlit as st

# Ensure project root AND app directory are importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (PROJECT_ROOT, APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Local helpers (data loading, charts, model utilities)
from utils import (
    generate_synthetic_data,
    validate_uploaded_dataset,
    encode_department,
    align_features,
    load_model,
    load_feature_importance,
    load_metrics,
    chart_salary_distribution,
    chart_experience_distribution,
    chart_department_performance,
    chart_correlation_heatmap,
    chart_training_vs_performance,
    chart_feature_importance,
    chart_age_boxplot,
    MODEL_FEATURES,
)


# ═════════════════════════════════════════════════════════════════════════════
# Page configuration & global CSS
# ═════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="HR Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS for a polished, dark-themed look
st.markdown("""
<style>
/* ── Import premium fonts ────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ──────────────────────────────────────────────────────── */
:root {
    --bg-primary: #0E1117;
    --bg-card: #1A1D24;
    --bg-card-hover: #22262E;
    --accent-primary: #6C63FF;
    --accent-green: #00C9A7;
    --accent-red: #FF6B6B;
    --accent-amber: #FFB347;
    --text-primary: #F0F2F6;
    --text-secondary: #9CA3AF;
    --border-subtle: rgba(108, 99, 255, 0.15);
    --shadow-glow: 0 0 20px rgba(108, 99, 255, 0.08);
}

/* ── Global overrides ────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13151A 0%, #1A1D24 100%);
    border-right: 1px solid var(--border-subtle);
}
section[data-testid="stSidebar"] * {
    color: #E0E0E0 !important;
}
section[data-testid="stSidebar"] .stRadio > label {
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #F0F2F6 !important;
}
section[data-testid="stSidebar"] .stRadio label span {
    color: #F0F2F6 !important;
    font-size: 0.95rem;
}
section[data-testid="stSidebar"] .stExpander summary span {
    color: #E0E0E0 !important;
}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
    color: #9CA3AF !important;
}

/* ── Metric cards ────────────────────────────────────────────────────────── */
div[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px 22px;
    box-shadow: var(--shadow-glow);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 24px rgba(108, 99, 255, 0.18);
}
div[data-testid="stMetric"] label {
    color: var(--text-secondary) !important;
    font-size: 13px !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-size: 28px !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6C63FF 0%, #845EF7 100%);
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    transition: all 0.25s ease;
    box-shadow: 0 4px 14px rgba(108, 99, 255, 0.3);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 22px rgba(108, 99, 255, 0.5);
}

/* ── Tabs ────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: var(--bg-card) !important;
    border-radius: 10px;
    border: 1px solid var(--border-subtle);
    padding: 10px 20px;
    font-weight: 500;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF 0%, #845EF7 100%) !important;
    color: #fff !important;
    border-color: transparent;
}

/* ── Expander ────────────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    font-weight: 600;
    color: var(--text-primary);
}

/* ── Divider override ────────────────────────────────────────────────────── */
hr {
    border-color: var(--border-subtle) !important;
    margin: 1.5rem 0 !important;
}

/* ── Glass card utility class ────────────────────────────────────────────── */
.glass-card {
    background: rgba(26, 29, 36, 0.85);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: var(--shadow-glow);
}

/* ── Hero title ──────────────────────────────────────────────────────────── */
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF 0%, #00C9A7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
    line-height: 1.2;
}
.hero-sub {
    color: var(--text-secondary);
    font-size: 1.05rem;
    margin-top: 0;
    margin-bottom: 1.8rem;
}

/* ── Prediction result cards ─────────────────────────────────────────────── */
.result-high {
    background: linear-gradient(135deg, rgba(0,201,167,0.15) 0%, rgba(0,201,167,0.05) 100%);
    border: 1px solid rgba(0,201,167,0.35);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.result-low {
    background: linear-gradient(135deg, rgba(255,107,107,0.15) 0%, rgba(255,107,107,0.05) 100%);
    border: 1px solid rgba(255,107,107,0.35);
    border-radius: 14px;
    padding: 28px;
    text-align: center;
}
.result-label {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 8px;
}
.result-conf {
    font-size: 0.95rem;
    color: var(--text-secondary);
}

/* ── Insight cards ───────────────────────────────────────────────────────── */
.insight-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 14px;
    transition: transform 0.2s ease;
}
.insight-card:hover { transform: translateY(-2px); }
.insight-icon { font-size: 1.6rem; margin-right: 8px; }
.insight-text { color: var(--text-primary); font-size: 0.95rem; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# Session state initialisation
# ═════════════════════════════════════════════════════════════════════════════

if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "using_uploaded" not in st.session_state:
    st.session_state.using_uploaded = False


# ═════════════════════════════════════════════════════════════════════════════
# Sidebar — Navigation & dataset upload
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 16px 0 6px 0;">
        <span style="font-size:2.5rem;">📊</span><br>
        <span style="font-size:1.15rem; font-weight:700;
              background:linear-gradient(135deg,#6C63FF,#00C9A7);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
              HR Analytics Suite
        </span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Home", "📁 Upload Dataset", "📊 Data Analysis",
         "🤖 Model Prediction", "💡 Insights Dashboard"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # ── Quick dataset upload (always accessible in sidebar) ──────────────
    with st.expander("⚡ Quick Upload", expanded=False):
        sidebar_file = st.file_uploader(
            "Upload CSV", type=["csv"], key="sidebar_upload",
            label_visibility="collapsed",
        )
        if sidebar_file is not None:
            try:
                df_up = pd.read_csv(sidebar_file)
                valid, missing = validate_uploaded_dataset(df_up)
                if valid:
                    st.session_state.dataset = df_up
                    st.session_state.using_uploaded = True
                    st.success("Dataset loaded ✓")
                else:
                    st.warning(f"Missing columns: {', '.join(missing)}")
            except Exception as e:
                st.error(f"Could not read file: {e}")

    # Show active dataset badge
    if st.session_state.using_uploaded:
        st.markdown(
            '<div style="background:#00C9A7;color:#0E1117;padding:6px 14px;'
            'border-radius:8px;font-weight:600;text-align:center;font-size:13px;">'
            '✅ Using uploaded dataset</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background:#6C63FF;color:#fff;padding:6px 14px;'
            'border-radius:8px;font-weight:600;text-align:center;font-size:13px;">'
            '🔵 Using synthetic dataset</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption("Built with ❤️ — Employee Performance Predictor v2.0")


# ═════════════════════════════════════════════════════════════════════════════
# Resolve the active dataset (uploaded > synthetic fallback)
# ═════════════════════════════════════════════════════════════════════════════

def get_active_dataset() -> pd.DataFrame:
    """Return the uploaded dataset or fall back to synthetic data."""
    if st.session_state.dataset is not None and st.session_state.using_uploaded:
        return st.session_state.dataset.copy()
    return generate_synthetic_data()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    # ── Hero section ─────────────────────────────────────────────────────
    st.markdown('<p class="hero-title">Employee Performance Analytics</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">'
        "Harness machine-learning insights to identify top talent, "
        "understand performance drivers, and make data-driven HR decisions."
        "</p>",
        unsafe_allow_html=True,
    )

    df = get_active_dataset()

    # ── KPI row ──────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    total = len(df)
    high_perf = int(df["Performance"].sum()) if "Performance" in df.columns else "—"
    low_perf = total - high_perf if isinstance(high_perf, int) else "—"
    avg_salary = f"${df['Salary'].mean():,.0f}" if "Salary" in df.columns else "—"
    avg_training = f"{df['Training_Hours'].mean():.1f} hrs" if "Training_Hours" in df.columns else "—"

    k1.metric("Total Employees", f"{total:,}")
    k2.metric("High Performers", high_perf)
    k3.metric("Low Performers", low_perf)
    k4.metric("Avg. Salary", avg_salary)
    k5.metric("Avg. Training", avg_training)

    st.markdown("---")

    # ── Model status card ────────────────────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧠 Model Overview")
        metrics = load_metrics()
        model = load_model()
        if model is not None:
            acc = metrics["accuracy"] if metrics and "accuracy" in metrics else "N/A"
            st.markdown(f"""
            | Property | Value |
            |----------|-------|
            | **Algorithm** | Random Forest (100 trees) |
            | **Accuracy** | **{acc}** |
            | **Features** | {len(MODEL_FEATURES)} |
            | **Status** | 🟢 Ready |
            """)
        else:
            st.warning("⚠️ No trained model found. Run `python main.py` first.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🚀 Quick Start")
        st.markdown("""
        1. **Upload** a CSV dataset or use built-in data
        2. **Explore** distributions & correlations
        3. **Predict** individual performance
        4. **Review** key insights & feature importance
        """)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Performance split donut ──────────────────────────────────────────
    if "Performance" in df.columns:
        st.markdown("---")
        st.subheader("📈 Performance Overview")
        import plotly.graph_objects as go

        perf_counts = df["Performance"].value_counts().sort_index()
        labels = ["Low Performer", "High Performer"]
        values = [perf_counts.get(0, 0), perf_counts.get(1, 0)]

        fig_donut = go.Figure(go.Pie(
            labels=labels, values=values,
            hole=0.55,
            marker=dict(colors=["#FF6B6B", "#00C9A7"], line=dict(width=2, color="#0E1117")),
            textinfo="label+percent",
            textfont_size=14,
        ))
        fig_donut.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E0E0E0",
            showlegend=False,
            height=370,
            margin=dict(t=20, b=20, l=20, r=20),
            annotations=[dict(
                text=f"<b>{total}</b><br><span style='font-size:12px;color:#9CA3AF'>Employees</span>",
                x=0.5, y=0.5, font_size=22, showarrow=False, font_color="#F0F2F6",
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: UPLOAD DATASET
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📁 Upload Dataset":
    st.markdown('<p class="hero-title">Upload Dataset</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Upload a CSV file or continue with the built-in synthetic dataset.</p>',
        unsafe_allow_html=True,
    )

    col_up, col_info = st.columns([2, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Drag and drop or click to upload", type=["csv"],
            key="main_upload",
        )

        if uploaded_file is not None:
            try:
                df_uploaded = pd.read_csv(uploaded_file)
                is_valid, missing_cols = validate_uploaded_dataset(df_uploaded)

                if is_valid:
                    st.session_state.dataset = df_uploaded
                    st.session_state.using_uploaded = True
                    st.success(f"✅ Dataset loaded — **{len(df_uploaded):,}** rows, **{len(df_uploaded.columns)}** columns")

                    with st.expander("🔍 Preview (first 10 rows)", expanded=True):
                        st.dataframe(df_uploaded.head(10), use_container_width=True)

                    with st.expander("📐 Column statistics"):
                        st.dataframe(df_uploaded.describe().T, use_container_width=True)
                else:
                    st.error("❌ Dataset validation failed!")
                    st.warning(f"Missing required columns: **{', '.join(missing_cols)}**")
                    st.info("Required columns: " + ", ".join(
                        ["`Age`", "`Experience`", "`Salary`", "`Training_Hours`", "`Department`"]
                    ))
            except Exception as ex:
                st.error(f"Failed to read the file: {ex}")
        else:
            st.info("No file uploaded — using the built-in synthetic dataset (500 records).")

        # Reset button
        if st.session_state.using_uploaded:
            if st.button("🔄 Reset to Synthetic Dataset"):
                st.session_state.dataset = None
                st.session_state.using_uploaded = False
                st.rerun()

    with col_info:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📋 Required Columns")
        st.markdown("""
        Your CSV must include these columns:

        | Column | Type | Example |
        |--------|------|---------|
        | `Age` | int | 34 |
        | `Experience` | int | 8 |
        | `Salary` | int | 55000 |
        | `Training_Hours` | int | 42 |
        | `Department` | str | IT |

        > **Optional:** `Performance` (0 or 1)
        > — if included, it will be used for EDA.
        """)
        st.markdown("</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: DATA ANALYSIS  (EDA)
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📊 Data Analysis":
    st.markdown('<p class="hero-title">Exploratory Data Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Interactive charts to understand workforce distributions and relationships.</p>',
        unsafe_allow_html=True,
    )

    df = get_active_dataset()

    # ── KPI strip ────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", f"{len(df):,}")
    m2.metric("Features", f"{len(df.columns)}")
    m3.metric("Avg. Experience", f"{df['Experience'].mean():.1f} yrs" if "Experience" in df.columns else "—")
    m4.metric("Avg. Age", f"{df['Age'].mean():.1f}" if "Age" in df.columns else "—")

    st.markdown("---")

    # ── Tab layout for EDA charts ────────────────────────────────────────
    tab_dist, tab_dept, tab_corr, tab_scatter, tab_age = st.tabs([
        "📊 Distributions", "🏢 Department", "🔗 Correlations",
        "🎯 Training vs Perf", "👥 Age Analysis",
    ])

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_salary_distribution(df), use_container_width=True)
        with c2:
            st.plotly_chart(chart_experience_distribution(df), use_container_width=True)

    with tab_dept:
        if "Department" in df.columns and "Performance" in df.columns:
            st.plotly_chart(chart_department_performance(df), use_container_width=True)

            # Additional table breakdown
            with st.expander("📋 Detailed breakdown"):
                dept_stats = (
                    df.groupby("Department")
                    .agg(
                        Count=("Performance", "count"),
                        High_Perf=("Performance", "sum"),
                        Avg_Salary=("Salary", "mean"),
                        Avg_Training=("Training_Hours", "mean"),
                    )
                    .reset_index()
                )
                dept_stats["High_Perf_Rate"] = (dept_stats["High_Perf"] / dept_stats["Count"] * 100).round(1)
                dept_stats["Avg_Salary"] = dept_stats["Avg_Salary"].round(0).astype(int)
                dept_stats["Avg_Training"] = dept_stats["Avg_Training"].round(1)
                st.dataframe(dept_stats, use_container_width=True)
        else:
            st.info("Upload a dataset with `Department` and `Performance` columns to see this chart.")

    with tab_corr:
        st.plotly_chart(chart_correlation_heatmap(df), use_container_width=True)

    with tab_scatter:
        if "Performance" in df.columns:
            st.plotly_chart(chart_training_vs_performance(df), use_container_width=True)
        else:
            st.info("Upload a dataset with a `Performance` column to see this chart.")

    with tab_age:
        if "Performance" in df.columns:
            st.plotly_chart(chart_age_boxplot(df), use_container_width=True)
        else:
            st.info("Upload a dataset with a `Performance` column to see this chart.")


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Model Prediction":
    st.markdown('<p class="hero-title">Real-Time Prediction</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Enter employee details to predict performance classification.</p>',
        unsafe_allow_html=True,
    )

    model = load_model()
    if model is None:
        st.error("🚫 Trained model not found!  Run `python main.py` to train and save the model first.")
        st.stop()

    # ── Input form ───────────────────────────────────────────────────────
    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📝 Employee Profile")

        age = st.slider("Age", min_value=18, max_value=65, value=30, step=1)
        experience = st.slider("Experience (years)", min_value=0, max_value=40, value=5, step=1)
        salary = st.number_input(
            "Salary ($)", min_value=10_000, max_value=500_000,
            value=55_000, step=5_000, format="%d",
        )
        training_hours = st.slider("Training Hours", min_value=0, max_value=200, value=40, step=5)

        department = st.selectbox(
            "Department",
            options=["Finance", "HR", "IT", "Sales"],
            index=2,  # default = IT
        )

        predict_btn = st.button("🔮  Predict Performance", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Build the feature row & predict ──────────────────────────────────
    with col_result:
        if predict_btn:
            # Build a raw row → encode → align
            input_row = pd.DataFrame([{
                "Age": age,
                "Experience": experience,
                "Salary": salary,
                "Training_Hours": training_hours,
                "Department": department,
            }])
            input_encoded = encode_department(input_row)
            input_aligned = align_features(input_encoded)

            prediction = model.predict(input_aligned)[0]

            # Try to get confidence from predict_proba
            confidence = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_aligned)[0]
                confidence = proba[int(prediction)]

            # ── Display result ───────────────────────────────────────────
            if prediction == 1:
                card_class = "result-high"
                emoji = "🚀"
                label = "High Performer"
                color = "#00C9A7"
            else:
                card_class = "result-low"
                emoji = "⚠️"
                label = "Low Performer"
                color = "#FF6B6B"

            conf_text = f"Confidence: {confidence:.1%}" if confidence is not None else ""

            st.markdown(f"""
            <div class="{card_class}">
                <div style="font-size:3.5rem;">{emoji}</div>
                <div class="result-label" style="color:{color};">{label}</div>
                <div class="result-conf">{conf_text}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Show input summary ───────────────────────────────────────
            st.markdown("---")
            st.markdown("**Input Summary**")
            summary_data = {
                "Field": ["Age", "Experience", "Salary", "Training Hours", "Department"],
                "Value": [age, f"{experience} yrs", f"${salary:,}", f"{training_hours} hrs", department],
            }
            st.table(pd.DataFrame(summary_data).set_index("Field"))

            # ── Feature contribution mini-chart ──────────────────────────
            fi_df = load_feature_importance()
            if fi_df is not None:
                with st.expander("📊 Which features drove this prediction?"):
                    st.plotly_chart(chart_feature_importance(fi_df), use_container_width=True)
        else:
            # Placeholder when no prediction yet
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:60px 20px;">
                <div style="font-size:4rem; margin-bottom:12px;">🤖</div>
                <div style="font-size:1.15rem; color:#9CA3AF;">
                    Fill in the employee profile and click<br>
                    <strong style="color:#6C63FF;">Predict Performance</strong>
                    to see results here.
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: INSIGHTS DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

elif page == "💡 Insights Dashboard":
    st.markdown('<p class="hero-title">Insights Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Key findings, feature importance, and actionable takeaways.</p>',
        unsafe_allow_html=True,
    )

    # ── Feature importance chart ─────────────────────────────────────────
    fi_df = load_feature_importance()
    metrics = load_metrics()

    col_chart, col_summary = st.columns([3, 2], gap="large")

    with col_chart:
        if fi_df is not None:
            st.plotly_chart(chart_feature_importance(fi_df), use_container_width=True)
        else:
            st.warning("Feature importance data not found. Run `python main.py` to generate it.")

    with col_summary:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📊 Model Metrics")
        if metrics:
            acc = metrics.get("accuracy", "N/A")
            acc_display = f"{acc:.1%}" if isinstance(acc, float) else acc
            st.metric("Accuracy", acc_display)
            with st.expander("Full classification report"):
                st.code(metrics.get("raw", "No report available."))
        else:
            st.info("No metrics file found.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Top Factors ──────────────────────────────────────────────────────
    st.subheader("🏆 Top Factors Affecting Performance")

    if fi_df is not None:
        top_features = fi_df.head(5)
        cols = st.columns(len(top_features))
        rank_emojis = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
        for idx, (col, (_, row)) in enumerate(zip(cols, top_features.iterrows())):
            with col:
                pct = f"{row['Importance']:.1%}"
                col.markdown(f"""
                <div class="insight-card" style="text-align:center;">
                    <div style="font-size:1.8rem;">{rank_emojis[idx]}</div>
                    <div style="font-weight:700; color:#F0F2F6; margin:6px 0;">{row['Feature']}</div>
                    <div style="color:#6C63FF; font-size:1.3rem; font-weight:800;">{pct}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Actionable Insights ──────────────────────────────────────────────
    st.subheader("💡 Actionable Insights & Recommendations")

    df = get_active_dataset()
    insights = []

    # Insight 1 — Training Hours
    if "Training_Hours" in df.columns and "Performance" in df.columns:
        avg_train_high = df[df["Performance"] == 1]["Training_Hours"].mean()
        avg_train_low = df[df["Performance"] == 0]["Training_Hours"].mean()
        diff = avg_train_high - avg_train_low
        insights.append({
            "icon": "📚",
            "title": "Training Investment Matters",
            "text": (
                f"High performers average **{avg_train_high:.1f}** training hours vs "
                f"**{avg_train_low:.1f}** for low performers — a **{diff:+.1f} hour** gap. "
                "Investing in structured training programmes could boost overall performance."
            ),
        })

    # Insight 2 — Experience
    if "Experience" in df.columns and "Performance" in df.columns:
        avg_exp_high = df[df["Performance"] == 1]["Experience"].mean()
        avg_exp_low = df[df["Performance"] == 0]["Experience"].mean()
        insights.append({
            "icon": "⏳",
            "title": "Experience Drives Results",
            "text": (
                f"High performers typically have **{avg_exp_high:.1f}** years of experience "
                f"compared to **{avg_exp_low:.1f}** years for low performers. "
                "Mentorship programmes could accelerate growth in junior staff."
            ),
        })

    # Insight 3 — Department balance
    if "Department" in df.columns and "Performance" in df.columns:
        dept_perf = df.groupby("Department")["Performance"].mean()
        best_dept = dept_perf.idxmax()
        worst_dept = dept_perf.idxmin()
        insights.append({
            "icon": "🏢",
            "title": "Cross-Department Analysis",
            "text": (
                f"**{best_dept}** has the highest performance rate "
                f"(**{dept_perf[best_dept]:.1%}**), while **{worst_dept}** has the lowest "
                f"(**{dept_perf[worst_dept]:.1%}**). Sharing best practices across departments "
                "could level the playing field."
            ),
        })

    # Insight 4 — Salary
    if "Salary" in df.columns and "Performance" in df.columns:
        avg_sal_high = df[df["Performance"] == 1]["Salary"].mean()
        avg_sal_low = df[df["Performance"] == 0]["Salary"].mean()
        insights.append({
            "icon": "💰",
            "title": "Compensation & Performance",
            "text": (
                f"High performers earn an average of **${avg_sal_high:,.0f}** vs "
                f"**${avg_sal_low:,.0f}** for low performers. While salary alone doesn't cause "
                "high performance, fair compensation helps retain top talent."
            ),
        })

    # Insight 5 — Model confidence
    if fi_df is not None:
        top_feat = fi_df.iloc[0]
        insights.append({
            "icon": "🤖",
            "title": "Model's Top Signal",
            "text": (
                f"The model relies most heavily on **{top_feat['Feature']}** "
                f"(importance: **{top_feat['Importance']:.1%}**). "
                "This aligns with domain expertise — focus HR initiatives on this factor "
                "for maximum impact."
            ),
        })

    for ins in insights:
        st.markdown(f"""
        <div class="insight-card">
            <span class="insight-icon">{ins['icon']}</span>
            <strong style="color:#F0F2F6;">{ins['title']}</strong>
            <p class="insight-text">{ins['text']}</p>
        </div>
        """, unsafe_allow_html=True)

    if not insights:
        st.info("Upload a dataset with a `Performance` column to generate insights.")