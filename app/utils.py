"""
utils.py — Helper functions for the Employee Performance Dashboard.
Keeps app.py clean by extracting data loading, validation, model handling,
and chart generation logic into reusable functions.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Path configuration — resolve paths relative to the project root so the
# app works regardless of the working directory Streamlit is launched from.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "performance_model.pkl")
FEATURE_IMPORTANCE_PATH = os.path.join(PROJECT_ROOT, "outputs", "feature_importance.csv")
METRICS_PATH = os.path.join(PROJECT_ROOT, "outputs", "metrics.txt")

# Columns the model was trained on (after one-hot encoding with drop_first)
REQUIRED_RAW_COLUMNS = ["Age", "Experience", "Salary", "Training_Hours", "Department"]
MODEL_FEATURES = [
    "Age", "Experience", "Salary", "Training_Hours",
    "Department_HR", "Department_IT", "Department_Sales",
]


# ── Data helpers ─────────────────────────────────────────────────────────────

def generate_synthetic_data(n: int = 500) -> pd.DataFrame:
    """Generate the same synthetic dataset used by the training pipeline."""
    np.random.seed(42)
    df = pd.DataFrame({
        "Age": np.random.randint(22, 60, n),
        "Experience": np.random.randint(1, 20, n),
        "Salary": np.random.randint(20000, 100000, n),
        "Training_Hours": np.random.randint(5, 100, n),
        "Department": np.random.choice(["HR", "IT", "Sales", "Finance"], n),
    })
    df["Performance"] = (
        (df["Experience"] * 2 + df["Training_Hours"] * 0.5 + df["Salary"] * 0.0001) > 50
    ).astype(int)
    return df


def validate_uploaded_dataset(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Check whether an uploaded DataFrame contains the minimum required columns.
    Returns (is_valid, list_of_missing_columns).
    """
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    return len(missing) == 0, missing


def encode_department(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the Department column (drop_first=True → drops 'Finance')."""
    if "Department" in df.columns:
        df = pd.get_dummies(df, columns=["Department"], drop_first=True)
    return df


def align_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the DataFrame has exactly the columns the model expects,
    in the correct order. Missing columns are filled with 0.
    """
    for col in MODEL_FEATURES:
        if col not in df.columns:
            df[col] = 0
    return df[MODEL_FEATURES]


# ── Model helpers ────────────────────────────────────────────────────────────

def load_model():
    """Load the trained model from disk. Returns None if not found."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def load_feature_importance() -> pd.DataFrame | None:
    """Load feature importance CSV. Returns None if not found."""
    if os.path.exists(FEATURE_IMPORTANCE_PATH):
        return pd.read_csv(FEATURE_IMPORTANCE_PATH)
    return None


def load_metrics() -> dict | None:
    """Parse the metrics.txt file into a dict with accuracy & classification report."""
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, "r") as f:
        text = f.read()
    metrics: dict = {"raw": text}
    for line in text.splitlines():
        if line.lower().startswith("accuracy"):
            try:
                metrics["accuracy"] = float(line.split(":")[1].strip())
            except (IndexError, ValueError):
                pass
    return metrics


# ── Plotly chart builders ────────────────────────────────────────────────────

# Consistent color palette used across every chart
PALETTE = px.colors.qualitative.Set2
TEMPLATE = "plotly_dark"


def chart_salary_distribution(df: pd.DataFrame) -> go.Figure:
    """Salary distribution histogram with KDE overlay."""
    fig = px.histogram(
        df, x="Salary", nbins=40, marginal="violin",
        color_discrete_sequence=["#6C63FF"],
        template=TEMPLATE,
        title="💰 Salary Distribution",
        labels={"Salary": "Salary ($)"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        bargap=0.05,
    )
    return fig


def chart_experience_distribution(df: pd.DataFrame) -> go.Figure:
    """Experience distribution histogram."""
    fig = px.histogram(
        df, x="Experience", nbins=20, marginal="box",
        color_discrete_sequence=["#00C9A7"],
        template=TEMPLATE,
        title="📊 Experience Distribution",
        labels={"Experience": "Years of Experience"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        bargap=0.05,
    )
    return fig


def chart_department_performance(df: pd.DataFrame) -> go.Figure:
    """Average performance by department grouped bar chart."""
    if "Department" not in df.columns:
        return go.Figure()

    grouped = (
        df.groupby("Department")["Performance"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Avg Performance", "count": "Employee Count"})
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=grouped["Department"], y=grouped["Avg Performance"],
            name="Avg Performance", marker_color="#6C63FF",
            marker_line_width=0, opacity=0.9,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["Department"], y=grouped["Employee Count"],
            name="Employee Count", mode="lines+markers",
            line=dict(color="#FF6B6B", width=3),
            marker=dict(size=10),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        template=TEMPLATE,
        title="🏢 Department vs Performance",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Avg Performance Rate", secondary_y=False)
    fig.update_yaxes(title_text="Employee Count", secondary_y=True)
    return fig


def chart_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Correlation heatmap for numeric columns."""
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont={"size": 11},
        hovertemplate="Feature A: %{y}<br>Feature B: %{x}<br>Correlation: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        template=TEMPLATE,
        title="🔗 Feature Correlation Heatmap",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        width=700, height=550,
    )
    return fig


def chart_training_vs_performance(df: pd.DataFrame) -> go.Figure:
    """Scatter plot — Training Hours vs Experience coloured by Performance."""
    perf_label = df["Performance"].map({0: "Low", 1: "High"})
    fig = px.scatter(
        df, x="Training_Hours", y="Experience", color=perf_label,
        size="Salary", size_max=14, opacity=0.75,
        color_discrete_map={"High": "#00C9A7", "Low": "#FF6B6B"},
        template=TEMPLATE,
        title="🎯 Training Hours vs Experience (by Performance)",
        labels={
            "Training_Hours": "Training Hours",
            "Experience": "Years of Experience",
            "color": "Performance",
        },
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
    )
    return fig


def chart_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of feature importance."""
    fi_sorted = fi_df.sort_values("Importance", ascending=True)

    # Gradient colour based on importance
    colours = px.colors.sample_colorscale(
        "Viridis", np.linspace(0.2, 1.0, len(fi_sorted))
    )

    fig = go.Figure(go.Bar(
        x=fi_sorted["Importance"],
        y=fi_sorted["Feature"],
        orientation="h",
        marker=dict(color=colours, line=dict(width=0)),
        text=fi_sorted["Importance"].round(3),
        textposition="outside",
    ))
    fig.update_layout(
        template=TEMPLATE,
        title="⭐ Feature Importance (Random Forest)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        xaxis_title="Importance Score",
        yaxis_title="",
        margin=dict(l=10, r=30, t=50, b=40),
    )
    return fig


def chart_age_boxplot(df: pd.DataFrame) -> go.Figure:
    """Box plot of Age by Performance class."""
    perf_label = df["Performance"].map({0: "Low Performer", 1: "High Performer"})
    fig = px.box(
        df, x=perf_label, y="Age",
        color=perf_label,
        color_discrete_map={"High Performer": "#6C63FF", "Low Performer": "#FF6B6B"},
        template=TEMPLATE,
        title="👥 Age Distribution by Performance",
        labels={"x": "Performance Class", "Age": "Age"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E0E0E0",
        title_font_size=18,
        showlegend=False,
    )
    return fig
