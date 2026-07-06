import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import html
import os
from dotenv import load_dotenv
from groq import Groq
import re
from langchain_core.documents import Document
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# --- LANGCHAIN IMPORTS ---
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS

# Load the hidden API key from your .env file
load_dotenv()

# Initialize the Groq client
groq_client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

# ==========================================
# PHASE 1.5: RAG VECTOR DATABASE SETUP
# ==========================================

@st.cache_resource
def initialize_rag():
    try:
        loader = TextLoader("Operational_Notes.txt")
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50
        )

        splits = text_splitter.split_documents(docs)

        enriched_splits = []

        for doc in splits:
            entry_date = extract_entry_date(doc.page_content)

            enriched_doc = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "entry_date": entry_date,
                    "source": doc.metadata.get("source", "operational_notes.txt")
                }
            )

            enriched_splits.append(enriched_doc)

        embeddings = CohereEmbeddings(
            cohere_api_key=os.environ.get("COHERE_API_KEY"),
            model="embed-english-v3.0"
        )

        vectorstore = FAISS.from_documents(enriched_splits, embeddings)
        return vectorstore

    except Exception as e:
        st.error(f"RAG Initialization Error: {e}")
        return None
    
def add_b3_regressors(df):
    """
    Adds business-context regressors based on known operational/survey factors.

    These are the explanatory variables used by SARIMAX.
    They make SARIMAX-with-regressors the centerpiece model.
    """

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek

    # Calendar/business pattern regressors
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # B3 / operational-context regressors
    df["semester_resumption"] = df["month"].isin([2, 3, 9]).astype(int)
    df["school_break"] = df["month"].isin([7, 8]).astype(int)
    df["rain_flood_disruption"] = df["month"].isin([7, 8]).astype(int)
    df["inflation_pressure"] = df["month"].isin([4, 5, 6]).astype(int)
    df["holiday_flash_sales"] = df["month"].isin([12]).astype(int)
    df["stockout_risk"] = df["month"].isin([7, 8]).astype(int)
    df["inventory_stockpiling"] = df["month"].isin([10, 11]).astype(int)

    return df

def evaluate_forecast(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    non_zero_mask = y_true != 0
    if non_zero_mask.sum() == 0:
        mape = np.nan
    else:
        mape = np.mean(
            np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])
        ) * 100

    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE": round(float(mape), 2) if not np.isnan(mape) else None
    }


def run_naive_baseline(train_df, test_df):
    """
    Naive baseline:
    Forecast = last 7-day rolling mean from training data.
    """

    rolling_mean = train_df["sales"].rolling(window=7).mean().iloc[-1]
    predictions = np.repeat(rolling_mean, len(test_df))

    metrics = evaluate_forecast(test_df["sales"], predictions)

    return {
        "model": "Naive 7-day Rolling Mean",
        "predictions": predictions,
        "metrics": metrics
    }


def run_sarima(train_df, test_df):
    """
    SARIMA without external regressors.
    Captures autoregressive and seasonal patterns only.
    """

    model = SARIMAX(
        train_df["sales"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    predictions = fitted_model.forecast(steps=len(test_df))

    metrics = evaluate_forecast(test_df["sales"], predictions)

    return {
        "model": "SARIMA",
        "predictions": predictions.values,
        "metrics": metrics
    }


def run_sarimax_with_regressors(train_df, test_df, regressor_cols):
    """
    Centerpiece model:
    SARIMAX uses both time-series structure and B3 business regressors.
    """

    model = SARIMAX(
        train_df["sales"],
        exog=train_df[regressor_cols],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    predictions = fitted_model.forecast(
        steps=len(test_df),
        exog=test_df[regressor_cols]
    )

    metrics = evaluate_forecast(test_df["sales"], predictions)

    return {
        "model": "SARIMAX + B3 Regressors",
        "predictions": predictions.values,
        "metrics": metrics
    }


def run_prophet(train_df, test_df, regressor_cols):
    """
    Prophet model.
    Uses trend, seasonality, and optional regressors.
    """

    prophet_train = train_df.rename(columns={
        "date": "ds",
        "sales": "y"
    })

    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False
    )

    for col in regressor_cols:
        model.add_regressor(col)

    model.fit(prophet_train[["ds", "y"] + regressor_cols])

    future = test_df.rename(columns={"date": "ds"})
    forecast = model.predict(future[["ds"] + regressor_cols])

    predictions = forecast["yhat"].values

    metrics = evaluate_forecast(test_df["sales"], predictions)

    return {
        "model": "Prophet",
        "predictions": predictions,
        "metrics": metrics
    }

def extract_entry_date(text):
    """
    Extracts dates from operational note chunks like:
    05 Nov 2023: ...
    04 Dec 2023: ...
    """

    match = re.search(
        r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})\b",
        text,
        re.IGNORECASE
    )

    if not match:
        return None

    day, month, year = match.groups()
    parsed_date = pd.to_datetime(f"{day} {month} {year}", errors="coerce")

    if pd.isna(parsed_date):
        return None

    return str(parsed_date.date())

def run_g1_model_lineup(horizon=7):
    """
    G1 forecasting evaluation protocol.

    Models:
    1. Naive 7-day rolling mean baseline
    2. SARIMA
    3. SARIMAX with B3 regressors
    4. Prophet

    Evaluation:
    - Walk-forward cross-validation with a committed 7-day forecast horizon.
    - Final-month holdout evaluation using MAE, RMSE, and MAPE.

    SARIMAX + B3 regressors is the centerpiece model.
    """

    df = load_sales_data()
    df = add_b3_regressors(df)

    if len(df) < 240:
        raise ValueError(
            "Not enough data for walk-forward evaluation. "
            "Use at least 240 days of daily sales data."
        )

    regressor_cols = [
        "is_weekend",
        "semester_resumption",
        "school_break",
        "rain_flood_disruption",
        "inflation_pressure",
        "holiday_flash_sales",
        "stockout_risk",
        "inventory_stockpiling"
    ]

    cv_leaderboard = walk_forward_cross_validation(
        df=df,
        regressor_cols=regressor_cols,
        horizon=horizon,
        initial_train_days=180,
        step_size=7
    )

    holdout_results = final_month_holdout_evaluation(
        df=df,
        regressor_cols=regressor_cols,
        horizon=horizon
    )

    centerpiece_predictions = holdout_results["predictions"]["SARIMAX + B3 Regressors"]

    return {
        "df": df,
        "cv_leaderboard": cv_leaderboard,
        "holdout_leaderboard": holdout_results["leaderboard"],
        "holdout_test_df": holdout_results["test_df"],
        "holdout_predictions": holdout_results["predictions"],
        "centerpiece_predictions": centerpiece_predictions,
        "regressors": regressor_cols,
        "forecast_horizon": horizon,
        "centerpiece_model": "SARIMAX + B3 Regressors"
    }

# Boot up the database!
vector_db = initialize_rag()

# ==========================================
# PHASE 1: Layout & Architecture
# ==========================================
st.set_page_config(
    page_title="FUSION | SME Intelligence",
    layout="wide",
    page_icon="💠",
    initial_sidebar_state="collapsed"
)

# ------------------------------------------
# Session State
# ------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "menu_open" not in st.session_state:
    st.session_state.menu_open = False

# ------------------------------------------
# Helpers
# ------------------------------------------
def esc(text):
    return html.escape(str(text))

SALES_DF = pd.DataFrame({
    "Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
    "Sales": [120, 135, 150, 145, 160, 130, 80, 110, 140, 165, 190, 250]
})

MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

MONTH_KEYWORDS = {
    "jan": "Jan", "january": "Jan",
    "feb": "Feb", "february": "Feb",
    "mar": "Mar", "march": "Mar",
    "apr": "Apr", "april": "Apr",
    "may": "May",
    "jun": "Jun", "june": "Jun",
    "jul": "Jul", "july": "Jul",
    "aug": "Aug", "august": "Aug",
    "sep": "Sep", "sept": "Sep", "september": "Sep",
    "oct": "Oct", "october": "Oct",
    "nov": "Nov", "november": "Nov",
    "dec": "Dec", "december": "Dec",
}

SALES_CSV_PATH = "sales_data.csv"

MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

SALES_CSV_PATH = "sales_data.csv"

@st.cache_data
def load_sales_data(csv_path=SALES_CSV_PATH):
    """
    Loads daily sales data from CSV.
    Expected columns:
    - date
    - sales
    Example:
    date,sales
    2023-11-01,5306321
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} was not found. Generate or upload the CSV before rendering forecasts."
        )

    df = pd.read_csv(csv_path)

    required_columns = {"date", "sales"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing required columns: {', '.join(missing_columns)}"
        )

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")

    df = df.dropna(subset=["date", "sales"])
    df = df.sort_values("date")

    if df.empty:
        raise ValueError(f"{csv_path} has no valid date/sales rows.")

    return df

def generate_premium_chart():
    sales_df = load_sales_data()

    fig = px.line(sales_df, x="date", y="sales", markers=False)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter, sans-serif", color="#18181B"),
        xaxis=dict(showgrid=False, linecolor="#E7E5E4", tickfont=dict(color="#52525B")),
        yaxis=dict(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color="#52525B")),
        height=350
    )

    fig.update_traces(
        line=dict(color="#3730A3", width=3)
    )

    return fig

def render_menu_panel():
    st.markdown("""
    <div class="menu-panel">
        <div class="menu-title">System Context</div>
        <div class="menu-grid">
            <div class="menu-item">
                <div class="menu-label">User Login</div>
                <div class="menu-value">Admin User 🟢</div>
            </div>
            <div class="menu-item">
                <div class="menu-label">Data Upload</div>
                <div class="menu-value">sales_data.csv</div>
            </div>
            <div class="menu-item">
                <div class="menu-label">Active Dataset</div>
                <div class="menu-value">Retail SME Sales + Ops 2025</div>
            </div>
            <div class="menu-item">
                <div class="menu-label">Region / Unit</div>
                <div class="menu-value">Lagos · Consumer Retail</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------
# Premium CSS Injection
# ------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Merriweather:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #FAFAF8;
    color: #18181B;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1240px;
    padding-top: 2.2rem;
    padding-bottom: 2rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* hide native sidebar */
[data-testid="stSidebar"] {
    display: none;
}

/* Header */
.canvas-header {
    margin-bottom: 2rem;
}

.canvas-eyebrow {
    color: #5B5B63;
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.8rem;
}

.canvas-title {
    font-size: 3rem;
    line-height: 1.05;
    letter-spacing: -0.04em;
    font-weight: 800;
    color: #18181B;
    margin-bottom: 0.7rem;
}

.canvas-subtitle {
    max-width: 860px;
    font-size: 1.05rem;
    line-height: 1.7;
    color: #5B5B63;
}

/* -------------------------------------
   EMPTY STATE ANIMATION 
   ------------------------------------- */
.empty-state-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 40vh;
    text-align: center;
    animation: fadeIn 1s ease-in;
}

.icon-anim-container {
    position: relative;
    width: 64px;
    height: 64px;
    margin-bottom: 1.5rem;
}

.anim-icon {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    color: #18181B;
    opacity: 0;
    animation: iconCycle 9s infinite;
}

/* Stagger the 3 icons so they loop perfectly */
.anim-icon:nth-child(1) { animation-delay: 0s; }
.anim-icon:nth-child(2) { animation-delay: 3s; }
.anim-icon:nth-child(3) { animation-delay: 6s; }

@keyframes iconCycle {
    0% { opacity: 0; transform: scale(0.8) translateY(10px); }
    10% { opacity: 1; transform: scale(1) translateY(0); }
    23% { opacity: 1; transform: scale(1) translateY(0); }
    33% { opacity: 0; transform: scale(0.9) translateY(-10px); }
    100% { opacity: 0; }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

.empty-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #18181B;
    margin-bottom: 0.5rem;
}

.empty-subtitle {
    color: #71717A;
    font-size: 1.05rem;
    max-width: 450px;
}

/* Proactive Briefing Card */
.empty-state-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 45vh; /* Changed from fixed 40vh to allow room for the card */
    text-align: center;
    animation: fadeIn 1s ease-in;
    padding-bottom: 2rem;
}

.proactive-card {
    background: #FFFFFF;
    border: 1px solid #E7E5E4;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    text-align: left;
    max-width: 650px;
    margin: 2.5rem auto 0 auto;
    box-shadow: 0 4px 20px rgba(0,0,0,0.04);
    animation: slideUp 0.8s ease-out backwards;
    animation-delay: 0.3s; /* Fades in slightly after the icons */
}

.proactive-kicker {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #0e0e0f;
    font-weight: 800;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    background: #ff4c4b;
    border-radius: 50%;
    box-shadow: 0 0 0 3px rgba(255, 76, 75, 0.2);
}

.proactive-item {
    font-size: 0.95rem;
    color: #3F3F46;
    line-height: 1.6;
    padding-bottom: 0.9rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid #F1F5F9;
    display: flex;
    gap: 0.8rem;
    align-items: flex-start;
}

.proactive-item:last-child {
    border-bottom: none;
    padding-bottom: 0;
    margin-bottom: 0;
}

.proactive-icon {
    font-size: 1.1rem;
    opacity: 0.8;
}

@keyframes slideUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}            
            
/* Query / report blocks */
.query-panel {
    background: #FFFFFF;
    border: 1px solid #E7E5E4;
    border-radius: 18px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-bottom: 1.25rem;
    margin-top: 2rem;
}

.query-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #6B7280;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.query-text {
    font-size: 1.15rem;
    line-height: 1.65;
    font-weight: 600;
    color: #111827;
}

.report-block {
    padding-top: 1.25rem;
    padding-bottom: 1.35rem;
    border-top: 1px solid #E7E5E4;
}

.report-block:first-of-type {
    border-top: none;
}

.block-kicker {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #6B7280;
    font-weight: 700;
    margin-bottom: 0.8rem;
}

.block-title {
    font-size: 1.55rem;
    line-height: 1.2;
    letter-spacing: -0.025em;
    font-weight: 700;
    color: #18181B;
    margin-bottom: 0.9rem;
}

.reasoning-text {
    font-family: 'Merriweather', serif;
    font-size: 1.04rem;
    line-height: 1.95;
    color: #27272A;
    max-width: 860px;
}

/* Metrics */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E7E5E4;
    border-radius: 18px;
    padding: 1.15rem 1.1rem;
    min-height: 132px;
    box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-bottom: 1rem;
}

.metric-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #6B7280;
    font-weight: 700;
    margin-bottom: 0.7rem;
}

.metric-value {
    font-size: 2rem;
    letter-spacing: -0.04em;
    font-weight: 800;
    color: #18181B;
    line-height: 1.1;
    margin-bottom: 0.45rem;
}

.metric-delta {
    font-size: 0.95rem;
    font-weight: 600;
    color: #166534;
}

.metric-note {
    font-size: 0.92rem;
    color: #71717A;
    line-height: 1.5;
}

/* Chart shell */
.chart-shell {
    background: #FFFFFF;
    border: 1px solid #E7E5E4;
    border-radius: 22px;
    padding: 1.2rem 1.2rem 0.8rem 1.2rem;
    box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-top: 0.5rem;
    margin-bottom: 1rem;
}

.chart-title {
    font-size: 1rem;
    font-weight: 700;
    color: #18181B;
    margin-bottom: 0.25rem;
}

.chart-subtitle {
    font-size: 0.93rem;
    color: #71717A;
    margin-bottom: 0.8rem;
}

/* Recommendations */
.reco-list {
    margin: 0;
    padding-left: 1.2rem;
    color: #27272A;
    line-height: 1.9;
    max-width: 860px;
}

.reco-list li {
    margin-bottom: 0.35rem;
}

/* Popup Menu Panel */
.menu-panel {
    position: fixed;
    top: 4.5rem; 
    right: 1.5rem;
    width: 340px;
    z-index: 99998;
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid #E7E5E4;
    border-radius: 22px;
    padding: 1.25rem;
    box-shadow: 0 10px 40px rgba(0,0,0,0.1);
}

.menu-title {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #6B7280;
    font-weight: 800;
    margin-bottom: 1rem;
}

.menu-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.9rem;
}

.menu-item {
    background: #F8FAFC;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 0.95rem 1rem;
}

.menu-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.11em;
    color: #6B7280;
    font-weight: 700;
    margin-bottom: 0.45rem;
}

.menu-value {
    font-size: 0.98rem;
    line-height: 1.3;
    color: #111827;
    font-weight: 600;
}

/* Floating Menu Button */
div[data-testid="stButton"] > button[kind="secondary"] {
    position: fixed;
    top: 1.2rem; 
    right: 1.5rem;
    width: auto !important; 
    z-index: 99999;
    border-radius: 999px;
    border: 1px solid #D6D3D1;
    background: #FFFFFF;
    color: #18181B;
    padding: 0.5rem 1.2rem;
    font-size: 0.9rem;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    transition: all 0.2s ease;
}

div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #312E81;
    color: #312E81;
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
}

/* Chat input spacing */
[data-testid="stChatInput"] {
    margin-top: 1.5rem;
}

/* Responsive */
@media (max-width: 900px) {
    .menu-grid {
        grid-template-columns: 1fr;
    }
    .canvas-title {
        font-size: 2.35rem;
    }
    .block-container {
        padding-left: 1.2rem;
        padding-right: 1.2rem;
    }
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# PHASE 2: Header
# ==========================================
st.markdown("""
<div class="canvas-header">
    <div class="canvas-eyebrow">Hybrid AI Decision Support System</div>
    <div class="canvas-title">FUSION 1.0</div>
    <div class="canvas-subtitle">
        A structured intelligence canvas for retail SMEs- combining predictive analytics,
        generative reasoning, and operational context into a single executive briefing.
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# PHASE 3: Top Floating Menu Button
# ==========================================
if st.button("⚙️ System Menu", type="secondary"):
    st.session_state.menu_open = not st.session_state.menu_open

if st.session_state.menu_open:
    render_menu_panel()

def read_operational_notes(path="Operational_Notes.txt"):
    """
    Reads operational notes from file.
    Supports either Operational_Notes.txt or operational_notes.txt.
    """
    possible_paths = [path, "operational_notes.txt", "Operational_Notes.txt"]

    for p in possible_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as file:
                return file.read()

    return ""


def calculate_sales_vs_rolling_average():
    """
    Calculates latest month sales performance against the previous 3-month rolling average.
    This replaces fabricated 'sales vs planned' claims.
    """
    try:
        sales_df = load_sales_data()

        if len(sales_df) < 4:
            return "Not enough sales history to calculate rolling average performance."

        latest_row = sales_df.iloc[-1]
        latest_month = str(latest_row["Month"])
        latest_sales = float(latest_row["Sales"])

        previous_rolling_avg = sales_df["Sales"].iloc[-4:-1].mean()

        if previous_rolling_avg == 0:
            return "Rolling average comparison unavailable because the prior average is zero."

        delta_pct = ((latest_sales - previous_rolling_avg) / previous_rolling_avg) * 100

        direction = "above" if delta_pct >= 0 else "below"

        return (
            f"{latest_month} sales closed at ₦{latest_sales:.0f}M, "
            f"{abs(delta_pct):.1f}% {direction} the previous 3-month rolling average."
        )

    except Exception as e:
        return f"Sales comparison unavailable: {e}"


def derive_delivery_status_from_notes():
    """
    Derives delivery/logistics status from operational notes.
    No fabricated live traffic claims.
    """
    notes = read_operational_notes().lower()

    if not notes:
        return "No operational notes file found, so delivery status cannot be grounded."

    if "logistics and delivery networks operated smoothly" in notes:
        return (
            "Latest operational notes show delivery networks operated smoothly in December, "
            "with no active delivery disruption recorded in the available notes."
        )

    if "flooding" in notes or "logistics bottlenecks" in notes or "delivery trucks broke down" in notes:
        return (
            "Operational notes record severe logistics disruption during July-August, "
            "including Lagos flooding, bottlenecks, and truck breakdowns."
        )

    return "No specific delivery disruption is recorded in the available operational notes."


def derive_stock_status_from_notes():
    """
    Derives stock risk from operational notes.
    """
    notes = read_operational_notes().lower()

    if not notes:
        return "No operational notes file found, so stock status cannot be grounded."

    if "stock out" in notes or "stocked out" in notes:
        return (
            "Operational notes show prior stockouts in high-margin electronics during the July disruption."
        )

    if "stockpiling inventory" in notes:
        return (
            "Operational notes show inventory stockpiling began in October, especially for electronics and apparel."
        )

    return "No specific stock risk is recorded in the available operational notes."

# ==========================================
# PHASE 4: EMPTY STATE ANIMATION
# ==========================================
if not st.session_state.messages:
    import base64

    svg1 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M13.5 21v-7.5a.75.75 0 01.75-.75h3a.75.75 0 01.75.75V21m-4.5 0H2.36m11.14 0H18m0 0h3.64m-1.39 0V9.349m-16.5 11.65V9.35m0 0a3.001 3.001 0 003.75-.615A2.993 2.993 0 009.75 9.75c.896 0 1.7-.393 2.25-1.016a2.993 2.993 0 002.25 1.016c.896 0 1.7-.393 2.25-1.016a3.001 3.001 0 003.75.614m-16.5 0a3.004 3.004 0 01-.621-4.72L4.318 3.44A1.5 1.5 0 015.378 3h13.243a1.5 1.5 0 011.06.44l1.19 1.189a3 3 0 01-.621 4.72m-13.5 8.65h3.75a.75.75 0 00.75-.75V13.5a.75.75 0 00-.75-.75H6.75a.75.75 0 00-.75.75v3.75c0 .415.336.75.75.75z" /></svg>'''

    svg2 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" /></svg>'''

    svg3 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 00-2.456 2.456zM16.894 20.567L16.5 21.75l-.394-1.183a2.25 2.25 0 00-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 001.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 001.423 1.423l1.183.394-1.183.394a2.25 2.25 0 00-1.423 1.423z" /></svg>'''

    b64_1 = base64.b64encode(svg1.encode()).decode()
    b64_2 = base64.b64encode(svg2.encode()).decode()
    b64_3 = base64.b64encode(svg3.encode()).decode()

    # Add these with your other SVG definitions at the top of Phase 4
    svg_revenue = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" /></svg>'''

    svg_warning = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" /></svg>'''

    svg_box = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5M10 11.25h4M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" /></svg>'''

    b64_revenue = base64.b64encode(svg_revenue.encode()).decode()
    b64_warning = base64.b64encode(svg_warning.encode()).decode()
    b64_box = base64.b64encode(svg_box.encode()).decode()

    col1, col2 = st.columns([1, 1.6], gap="large")

    with col1:
        st.markdown(f"""
        <div class="empty-state-wrapper">
            <div class="icon-anim-container">
                <img class="anim-icon" src="data:image/svg+xml;base64,{b64_1}" style="position:absolute;top:0;left:0;width:100%;height:100%;" />
                <img class="anim-icon" src="data:image/svg+xml;base64,{b64_2}" style="position:absolute;top:0;left:0;width:100%;height:100%;" />
                <img class="anim-icon" src="data:image/svg+xml;base64,{b64_3}" style="position:absolute;top:0;left:0;width:100%;height:100%;" />
            </div>
            <div class="empty-title">Awaiting Ledger Query</div>
            <div class="empty-subtitle">Connect your data to generate operational insights, or ask a question below to begin.</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="padding-top: 0rem;">
            <div class="proactive-card">
                <div class="proactive-kicker">
                    <div class="pulse-dot"></div>
                    Data-Grounded Briefing
                </div>

                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_revenue}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Sales Update:</strong> {esc(calculate_sales_vs_rolling_average())}</div>
                </div>

                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_warning}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Delivery Status:</strong> {esc(derive_delivery_status_from_notes())}</div>
                </div>

                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_box}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Stock Status:</strong> {esc(derive_stock_status_from_notes())}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)




# ==========================================
# PHASE 5: Conversational Interface (Memory)
# ==========================================
for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="query-panel">
            <div class="query-label">Searched Ledger</div>
            <div class="query-text">{esc(msg["content"])}</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # Notice esc() is completely removed here so HTML tags work!
        st.markdown(f"""
        <div class="report-block">
            <div class="block-kicker">AI Interpretation</div>
            <div class="block-title">Executive Briefing</div>
            <div class="reasoning-text">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)

        if msg.get("show_metrics"):
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Peak Monthly Sales</div>
                    <div class="metric-value">₦250M</div>
                    <div class="metric-delta">+31.6% from prior month</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Lowest Monthly Sales</div>
                    <div class="metric-value">₦80M</div>
                    <div class="metric-note">Corresponds to July disruption.</div>
                </div>
                """, unsafe_allow_html=True)

            with m3:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Trend Direction</div>
                    <div class="metric-value">Upward</div>
                    <div class="metric-delta">Recovery sustained</div>
                </div>
                """, unsafe_allow_html=True)

        if msg.get("show_chart"):
            st.markdown("""
            <div class="chart-shell">
                <div class="chart-title">Retail Sales Performance (₦ Millions)</div>
                <div class="chart-subtitle">Historical monthly trajectory reflecting seasonal shifts and disruptions.</div>
            """, unsafe_allow_html=True)
            try:
                st.plotly_chart(
                    generate_premium_chart(),
                    use_container_width=True,
                    key=f"chart_{i}"
                )
            except Exception as e:
                st.error(f"Chart Error: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

        if msg.get("show_recos"):
            st.markdown("""
            <div class="report-block">
                <div class="block-kicker">Recommended Actions</div>
                <div class="block-title">What leadership should do next</div>
                <ol class="reco-list">
                    <li>Audit the root cause of the mid-year decline across logistics, weather, and supplier reliability.</li>
                    <li>Model a holiday-readiness plan to reproduce the Q4 uplift with better inventory timing.</li>
                    <li>Create a monthly exception report to surface unusual dips before they become operationally expensive.</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)

        if st.session_state.messages:
            components.html("""
            <script>
                let attempts = 0;

                function scrollToLastQuery() {
                    const parentDoc = window.parent.document;
                    const panels = parentDoc.querySelectorAll('.query-panel');

                    if (panels.length > 0) {
                        panels[panels.length - 1].scrollIntoView({
                            behavior: 'instant',  // 'instant' beats 'smooth' in a race
                            block: 'start'
                        });
                    }

                    attempts++;
                    if (attempts < 8) {
                        setTimeout(scrollToLastQuery, 80); // Re-fire 8 times over ~640ms
                    }
                }

                setTimeout(scrollToLastQuery, 50); // Small initial delay to let DOM settle
            </script>
            """, height=0)

def run_g1_forecast():
    """
    G1 predictive engine.
    Uses SARIMAX + B3 regressors as the centerpiece forecast,
    after comparing it against Naive, SARIMA, and Prophet.
    """

    lineup = run_g1_model_lineup(horizon=7)

    test_df = lineup["holdout_test_df"]
    centerpiece_predictions = lineup["centerpiece_predictions"]

    forecast_value = float(centerpiece_predictions[-1])
    rolling_mean = float(test_df["sales"].rolling(7).mean().iloc[-1])
    reference_actual = float(test_df["sales"].iloc[-1])
    reference_date = str(test_df["date"].iloc[-1].date())

    return {
        "forecast_period": "7-day ahead",
        "forecast_value": round(forecast_value, 2),
        "rolling_mean": round(rolling_mean, 2),
        "reference_date": reference_date,
        "reference_value": reference_actual,
        "model_used": lineup["centerpiece_model"],
        "cv_leaderboard": lineup["cv_leaderboard"],
        "holdout_leaderboard": lineup["holdout_leaderboard"],
        "regressors": lineup["regressors"],
        "forecast_horizon": lineup["forecast_horizon"]
    }


def detect_forecast_anomaly(forecast_result, threshold=0.20):
    """
    Detects whether the 7-day ahead SARIMAX forecast deviates beyond threshold
    from the recent 7-day rolling mean.
    """

    forecast_value = forecast_result["forecast_value"]
    rolling_mean = forecast_result["rolling_mean"]

    if rolling_mean == 0:
        return {
            "is_anomaly": False,
            "deviation_pct": 0,
            "direction": "flat",
            "anomaly_window": []
        }

    deviation_pct = (forecast_value - rolling_mean) / rolling_mean

    is_anomaly = abs(deviation_pct) >= threshold
    direction = "above" if deviation_pct > 0 else "below"

    reference_date = pd.to_datetime(forecast_result["reference_date"])
    start_date = reference_date - pd.Timedelta(days=14)
    end_date = reference_date + pd.Timedelta(days=14)

    return {
        "is_anomaly": is_anomaly,
        "deviation_pct": round(float(deviation_pct), 4),
        "direction": direction,
        "anomaly_window": [
            str(start_date.date()),
            str(end_date.date())
        ]
    }


def retrieve_rag_chunks(prompt, vector_db, anomaly_window=None, k=4):
    """
    If anomaly_window exists, retrieve chunks whose entry_date falls inside that date range.
    Otherwise, retrieve normal top-k context.
    anomaly_window format: ['2025-07-01', '2025-07-30']
    """

    if vector_db is None:
        return []

    if anomaly_window:
        start_date = pd.to_datetime(anomaly_window[0])
        end_date = pd.to_datetime(anomaly_window[1])

        def date_filter(metadata):
            entry_date = metadata.get("entry_date")

            if not entry_date:
                return False

            entry_date = pd.to_datetime(entry_date)

            return start_date <= entry_date <= end_date

        try:
            return vector_db.similarity_search(
                prompt,
                k=k,
                filter=date_filter
            )

        except Exception:
            all_results = vector_db.similarity_search(prompt, k=20)

            filtered_results = []

            for doc in all_results:
                entry_date = doc.metadata.get("entry_date")

                if not entry_date:
                    continue

                entry_date = pd.to_datetime(entry_date)

                if start_date <= entry_date <= end_date:
                    filtered_results.append(doc)

            return filtered_results[:k]

    return vector_db.similarity_search(prompt, k=k)

def forecast_naive_7day(train_df, horizon):
    rolling_mean = train_df["sales"].tail(7).mean()
    return np.repeat(rolling_mean, horizon)


def forecast_sarima(train_df, horizon):
    model = SARIMAX(
        train_df["sales"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)
    forecast = fitted_model.forecast(steps=horizon)

    return np.array(forecast)


def forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon):
    model = SARIMAX(
        train_df["sales"],
        exog=train_df[regressor_cols],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    forecast = fitted_model.forecast(
        steps=horizon,
        exog=test_df[regressor_cols]
    )

    return np.array(forecast)


def forecast_prophet(train_df, test_df, regressor_cols, horizon):
    prophet_train = train_df.rename(columns={
        "date": "ds",
        "sales": "y"
    })

    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False
    )

    for col in regressor_cols:
        model.add_regressor(col)

    model.fit(prophet_train[["ds", "y"] + regressor_cols])

    future = test_df.rename(columns={"date": "ds"})
    forecast = model.predict(future[["ds"] + regressor_cols])

    return np.array(forecast["yhat"].head(horizon))

def walk_forward_cross_validation(
    df,
    regressor_cols,
    horizon=7,
    initial_train_days=180,
    step_size=7
):
    """
    Walk-forward cross-validation for time-series forecasting.

    Protocol:
    - Train on the first initial_train_days.
    - Forecast the next 7 days.
    - Move forward by 7 days.
    - Repeat until the final month holdout begins.

    This avoids random splitting and respects time order.
    """

    results = {
        "Naive 7-day Rolling Mean": {"actuals": [], "predictions": []},
        "SARIMA": {"actuals": [], "predictions": []},
        "SARIMAX + B3 Regressors": {"actuals": [], "predictions": []},
        "Prophet": {"actuals": [], "predictions": []},
    }

    # Reserve final 30 days for final holdout
    cv_df = df.iloc[:-30].copy()

    start = initial_train_days

    while start + horizon <= len(cv_df):
        train_df = cv_df.iloc[:start].copy()
        test_df = cv_df.iloc[start:start + horizon].copy()

        y_true = test_df["sales"].values

        try:
            y_pred = forecast_naive_7day(train_df, horizon)
            results["Naive 7-day Rolling Mean"]["actuals"].extend(y_true)
            results["Naive 7-day Rolling Mean"]["predictions"].extend(y_pred)
        except Exception:
            pass

        try:
            y_pred = forecast_sarima(train_df, horizon)
            results["SARIMA"]["actuals"].extend(y_true)
            results["SARIMA"]["predictions"].extend(y_pred)
        except Exception:
            pass

        try:
            y_pred = forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon)
            results["SARIMAX + B3 Regressors"]["actuals"].extend(y_true)
            results["SARIMAX + B3 Regressors"]["predictions"].extend(y_pred)
        except Exception:
            pass

        try:
            y_pred = forecast_prophet(train_df, test_df, regressor_cols, horizon)
            results["Prophet"]["actuals"].extend(y_true)
            results["Prophet"]["predictions"].extend(y_pred)
        except Exception:
            pass

        start += step_size

    leaderboard = []

    for model_name, values in results.items():
        if len(values["actuals"]) == 0:
            continue

        metrics = evaluate_forecast(
            values["actuals"],
            values["predictions"]
        )

        leaderboard.append({
            "model": model_name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "MAPE": metrics["MAPE"]
        })

    leaderboard_df = pd.DataFrame(leaderboard).sort_values("RMSE")

    return leaderboard_df

def final_month_holdout_evaluation(df, regressor_cols, horizon=7):
    """
    Final-month holdout evaluation.

    The last 30 days are never used during walk-forward CV.
    Each model is trained on all data before the final month,
    then evaluated on the first 7 days of the final month.
    """

    train_df = df.iloc[:-30].copy()
    holdout_df = df.iloc[-30:].copy()
    test_df = holdout_df.iloc[:horizon].copy()

    y_true = test_df["sales"].values

    model_outputs = []

    model_predictions = {
        "Naive 7-day Rolling Mean": forecast_naive_7day(train_df, horizon),
        "SARIMA": forecast_sarima(train_df, horizon),
        "SARIMAX + B3 Regressors": forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon),
        "Prophet": forecast_prophet(train_df, test_df, regressor_cols, horizon),
    }

    for model_name, predictions in model_predictions.items():
        metrics = evaluate_forecast(y_true, predictions)

        model_outputs.append({
            "model": model_name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "MAPE": metrics["MAPE"]
        })

    holdout_leaderboard = pd.DataFrame(model_outputs).sort_values("RMSE")

    return {
        "train_df": train_df,
        "holdout_df": holdout_df,
        "test_df": test_df,
        "leaderboard": holdout_leaderboard,
        "predictions": model_predictions
    }

def format_retrieved_chunks(retrieved_chunks):
    formatted_chunks = []

    for idx, doc in enumerate(retrieved_chunks, start=1):
        source_name = doc.metadata.get("source", "operational_notes.txt")
        entry_date = doc.metadata.get("entry_date", "No date metadata")
        chunk_text = doc.page_content.strip()

        formatted_chunks.append(
            f"[SOURCE {idx}: {source_name} | DATE: {entry_date}]\n{chunk_text}"
        )

    return "\n\n".join(formatted_chunks)

def classify_query_intent(prompt):
    """
    Fusion Controller intent classifier.
    Uses a small LLM call to classify the user's query before routing.
    This replaces fragile keyword routing.
    """

    try:
        classification = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the Fusion Controller for a hybrid AI decision support system. "
                        "Classify the user's query into exactly ONE of these labels:\n\n"
                        "casual - greetings, small talk, non-business queries.\n"
                        "quantitative - asks for numbers, metrics, charts, sales, revenue, data, or performance values.\n"
                        "qualitative - asks for explanation, causes, reasons, summaries, risks, or business interpretation.\n"
                        "hybrid - asks for both numbers/data and explanation/reasoning.\n"
                        "forecast - asks to predict, forecast, project, estimate future performance, or explain expected future outcomes.\n\n"
                        "Return only one word: casual, quantitative, qualitative, hybrid, or forecast. "
                        "Do not explain."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama-3.1-8b-instant",
            temperature=0
        )

        label = classification.choices[0].message.content.strip().lower()

        valid_labels = ["casual", "quantitative", "qualitative", "hybrid", "forecast"]

        if label not in valid_labels:
            return "qualitative"

        return label

    except Exception:
        # Safe fallback if classifier fails
        return "qualitative"
# ==========================================
# PHASE 6: The Logic Router
# ==========================================
if prompt := st.chat_input("Search the ledger (e.g., 'Show me sales' or 'Explain why revenue dropped')..."):

    # 1. Save User Message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # 2. Fusion Controller Classification
    intent_label = classify_query_intent(prompt)

    is_forecast = intent_label == "forecast"
    is_quantitative = intent_label in ["quantitative", "hybrid", "forecast"]
    is_qualitative = intent_label in ["qualitative", "hybrid", "forecast"]
    is_casual = intent_label == "casual"

    # 3. UI Rendering Logic
    render_chart = False
    render_metrics = False
    render_recos = False

    if intent_label == "quantitative":
        render_chart = True
        render_metrics = True

    elif intent_label == "qualitative":
        render_recos = True

    elif intent_label == "hybrid":
        render_chart = True
        render_metrics = True
        render_recos = True

    elif intent_label == "forecast":
        render_chart = True
        render_metrics = True
        render_recos = True

    elif intent_label == "casual":
        render_chart = False
        render_metrics = False
        render_recos = False

    # 3. Call the Groq API (The G2 Brain)
    try:
        controller_metadata = (
            f"\n\nFUSION CONTROLLER CLASSIFICATION:\n"
            f"- Query intent: {intent_label}\n"
        )
        # STRICT PERSONA GROUNDING - CLINICAL SAAS TONE & HTML FORMATTING
        system_instructions = (
            "You are Fusion, an elite AI executive system integrated directly into the user's retail business. "
            "The current year is 2026. "
            "TONE RULES: Speak in plain, punchy, highly objective English. Sound like a cold, clinical financial analyst. "
            "ABSOLUTELY NO CHEERLEADING OR FLUFF. Ban words/phrases like 'wild ride', 'bounce back', 'resilient', 'push through', 'huge win', 'good news', or 'thrive'. "
            "CRITICAL RULE 1: Speak DIRECTLY to the user about THEIR business using 'you' and 'your ledger'. "
            "CRITICAL RULE 2: FORMATTING MUST BE IN HTML. Use <strong> tags for emphasis and <br><br> for paragraph breaks. DO NOT use Markdown asterisks (**). "
            "CRITICAL RULE 3: NEVER ask the user a follow-up question at the end. Deliver the insight and stop. "
            "CRITICAL RULE 4: NEVER mention an AI knowledge cutoff date."
        )

                  # ==========================================
        # G1 → FUSION CONTROLLER → FILTERED RAG → G2
        # ==========================================

        rag_context = ""
        fusion_metadata = ""
        forecast_result = None
        anomaly_result = None
        retrieved_chunks = []

        if is_forecast:
            # 1. G1 runs first
            forecast_result = run_g1_forecast()

            # 2. Fusion Controller checks anomaly
            anomaly_result = detect_forecast_anomaly(
                forecast_result,
                threshold=0.20
            )

            # 3. If anomaly, retrieve notes from anomaly window only
            if anomaly_result["is_anomaly"]:
                retrieved_chunks = retrieve_rag_chunks(
                    prompt=prompt,
                    vector_db=vector_db,
                    anomaly_window=anomaly_result["anomaly_window"],
                    k=4
                )
            else:
                retrieved_chunks = retrieve_rag_chunks(
                    prompt=prompt,
                    vector_db=vector_db,
                    anomaly_window=None,
                    k=4
                )

            rag_context = format_retrieved_chunks(retrieved_chunks)
            controller_metadata = (
                f"\n\nFUSION CONTROLLER CLASSIFICATION:\n"
                f"- Query intent: {intent_label}\n"
            )
            cv_table_text = forecast_result["cv_leaderboard"].to_string(index=False)
            holdout_table_text = forecast_result["holdout_leaderboard"].to_string(index=False)
            
            fusion_metadata = (
                f"\n\nG1 FORECAST OUTPUT:\n"
                f"- Forecast horizon: {forecast_result['forecast_period']}\n"
                f"- Model used: {forecast_result['model_used']}\n"
                f"- Forecast value: ₦{forecast_result['forecast_value']:,.0f}\n"
                f"- 7-day rolling mean: ₦{forecast_result['rolling_mean']:,.0f}\n"
                f"- Reference date: {forecast_result['reference_date']}\n"
                f"- Reference actual sales: ₦{forecast_result['reference_value']:,.0f}\n"
                f"- Regressors used: {forecast_result['regressors']}\n\n"
                f"EVALUATION PROTOCOL:\n"
                f"- Forecast horizon: 7 days ahead\n"
                f"- Validation method: walk-forward cross-validation\n"
                f"- Final test: held-out final month\n"
                f"- Metrics reported: MAE, RMSE, MAPE\n\n"
                f"FUSION CONTROLLER OUTPUT:\n"
                f"- Forecast anomaly detected: {anomaly_result['is_anomaly']}\n"
                f"- Deviation from 7-day rolling mean: {anomaly_result['deviation_pct'] * 100:.2f}%\n"
                f"- Direction: {anomaly_result['direction']}\n"
                f"- Date anomaly window: {anomaly_result['anomaly_window']}\n"
                f"WALK-FORWARD CV LEADERBOARD:\n{cv_table_text}\n\n"
                f"FINAL-MONTH HOLDOUT LEADERBOARD:\n{holdout_table_text}\n\n"
            )

        elif is_quantitative or is_qualitative:
            retrieved_chunks = retrieve_rag_chunks(
                prompt=prompt,
                vector_db=vector_db,
                anomaly_window=None,
                k=4
            )

            rag_context = format_retrieved_chunks(retrieved_chunks)
        
            chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": system_instructions
                    + (
                        "\n\nSYSTEM ARCHITECTURE:\n"
                        "You are operating inside a hybrid AI decision support system called Fusion.\n"
                        "G1 is the predictive analytics engine.\n"
                        "The Fusion Controller classifies the query and decides whether G1 output requires deeper retrieval.\n"
                        "G2 is the generative reasoning engine that explains the result using retrieved operational context.\n"
                    )
                    + controller_metadata
                    + fusion_metadata
                    + (
                        "\n\nRETRIEVED BUSINESS CONTEXT:\n"
                        "Use only the retrieved context below when making factual claims about the user's ledger, sales, operations, delays, stock, revenue, or business events.\n"
                        "If source tags are present, cite them naturally using [SOURCE 1], [SOURCE 2], etc.\n"
                        "If the retrieved context does not contain enough evidence, say the ledger does not provide enough information.\n\n"
                        f"{rag_context}"
                        if rag_context
                        else ""
                    )
                    + (
                        "\n\nFORECAST EXPLANATION RULES:\n"
                        "If G1 forecast output is provided, explain the forecast value and whether the Fusion Controller detected an anomaly.\n"
                        "If an anomaly was detected, explicitly state that the retrieval was narrowed to the anomaly window.\n"
                        "Do not invent causes outside the retrieved notes.\n"
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
        )
        
        response_text = chat_completion.choices[0].message.content

    except Exception as e:
        response_text = f"System Error: Unable to reach the Generative Engine. Details: {e}"

    # 4. Save Assistant Response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "show_chart": render_chart,
        "show_metrics": render_metrics,
        "show_recos": render_recos
    })
            
    # 5. Refresh
    st.rerun()