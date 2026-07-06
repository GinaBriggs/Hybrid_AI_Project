import os
import re
import html
import base64
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
from dotenv import load_dotenv
from groq import Groq
import textwrap
import hashlib
import time


load_dotenv()

# Check for robustness check mode
use_favorita = False

#os.environ.get("USE_FAVORITA", "false").lower() == "true"

if use_favorita:
    SALES_CSV_PATH      = "robustness_check/data/sales_data_favorita.csv"
    EVENTS_CSV_PATH     = "robustness_check/data/events_favorita.csv"
    print("🔄 ROBUSTNESS CHECK MODE: Using Favorita data")
else:
    SALES_CSV_PATH      = "sales_data.csv"
    EVENTS_CSV_PATH     = "events.csv"

# Add right after imports, before load_dotenv()
SVG_STORE = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M13.5 21v-7.5a.75.75 0 01.75-.75h3a.75.75 0 01.75.75V21m-4.5 0H2.36m11.14 0H18m0 0h3.64m-1.39 0V9.349m-16.5 11.65V9.35m0 0a3.001 3.001 0 003.75-.615A2.993 2.993 0 009.75 9.75c.896 0 1.7-.393 2.25-1.016a2.993 2.993 0 002.25 1.016c.896 0 1.7-.393 2.25-1.016a3.001 3.001 0 003.75.614m-16.5 0a3.004 3.004 0 01-.621-4.72L4.318 3.44A1.5 1.5 0 015.378 3h13.243a1.5 1.5 0 011.06.44l1.19 1.189a3 3 0 01-.621 4.72m-13.5 8.65h3.75a.75.75 0 00.75-.75V13.5a.75.75 0 00-.75-.75H6.75a.75.75 0 00-.75.75v3.75c0 .415.336.75.75.75z" /></svg>'''
SVG_CHART = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" /></svg>'''
SVG_SPARK = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 00-2.456 2.456zM16.894 20.567L16.5 21.75l-.394-1.183a2.25 2.25 0 00-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 001.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 001.423 1.423l1.183.394-1.183.394a2.25 2.25 0 00-1.423 1.423z" /></svg>'''
SVG_REVENUE = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" /></svg>'''
SVG_WARNING = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" /></svg>'''
SVG_BOX = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5M10 11.25h4M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" /></svg>'''

# Pre-encode once at module load
import base64
def b64_svg(svg_str):
    return base64.b64encode(svg_str.encode()).decode()

B64_STORE = b64_svg(SVG_STORE)
B64_CHART = b64_svg(SVG_CHART)
B64_SPARK = b64_svg(SVG_SPARK)
B64_REVENUE = b64_svg(SVG_REVENUE)
B64_WARNING = b64_svg(SVG_WARNING)
B64_BOX = b64_svg(SVG_BOX)

print(f"Current working directory: {os.getcwd()}")
print(f"SALES_CSV_PATH: {SALES_CSV_PATH}")
print(f"File exists: {os.path.exists(SALES_CSV_PATH)}")
print(f"EVENTS_CSV_PATH: {EVENTS_CSV_PATH}")
print(f"File exists: {os.path.exists(EVENTS_CSV_PATH)}")

cache_key = "favorita" if use_favorita else "synthetic"

if "last_dataset" not in st.session_state:
    st.session_state.last_dataset = cache_key
elif st.session_state.last_dataset != cache_key:
    st.cache_data.clear()
    st.session_state.last_dataset = cache_key
    st.rerun()

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# CONFIG
# ==========================================


groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

NOTES_PATH          = "Operational_Notes.txt"
CV_LEADERBOARD_PATH = "g1_cv_leaderboard.csv"
HOLDOUT_LEADERBOARD_PATH = "g1_holdout_leaderboard.csv"

# Regressors used by SARIMAX. Sourced from events.csv (B3 output) — NOT
# fabricated month proxies.
REGRESSOR_COLS = [
    "is_rain_day",
    "is_pos_outage",
    "is_power_outage",
    "is_inflation_spike",
    "is_delivery_disruption",
    "is_semester_active",
    "is_holiday",
    "is_weekend",
]

FORECAST_HORIZON = 7
HOLDOUT_DAYS     = 30


# ==========================================
# DATA LOADING
# ==========================================
@st.cache_data
def load_sales_data():
    if not os.path.exists(SALES_CSV_PATH):
        raise FileNotFoundError(f"{SALES_CSV_PATH} not found. Run data_generator.py first.")
    df = pd.read_csv(SALES_CSV_PATH)
    df["date"]  = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "sales"]).sort_values("date").reset_index(drop=True)
    return df


@st.cache_data
def load_events_data():
    if not os.path.exists(EVENTS_CSV_PATH):
        raise FileNotFoundError(f"{EVENTS_CSV_PATH} not found. Run data_generator.py first.")
    df = pd.read_csv(EVENTS_CSV_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@st.cache_data
def load_cached_leaderboards():
    """Loads pre-computed CV + holdout leaderboards produced by evaluate_g1.py."""
    cv      = pd.read_csv(CV_LEADERBOARD_PATH)      if os.path.exists(CV_LEADERBOARD_PATH)      else None
    holdout = pd.read_csv(HOLDOUT_LEADERBOARD_PATH) if os.path.exists(HOLDOUT_LEADERBOARD_PATH) else None
    return cv, holdout


def merge_events(sales_df):
    """Merges daily exogenous regressors from events.csv into the sales frame."""
    events = load_events_data()
    df = sales_df.merge(events, on="date", how="left")
    for col in REGRESSOR_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    return df

@st.cache_data
def compute_empty_state_briefings():
    """Cached once per session unless explicitly cleared."""
    return {
        "sales":    briefing_sales_vs_rolling(),
        "delivery": briefing_delivery_status(vector_db),
        "stock":    briefing_stock_status(vector_db),
    }

@st.fragment
def render_empty_state():
    col1, col2 = st.columns([1, 1.6], gap="medium")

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
        st.markdown("""
        <div class="prompt-help-title">Try asking:</div>
        """, unsafe_allow_html=True)

        chip_col1, chip_col2 = st.columns(2, gap="small")

        with chip_col1:
            if st.button("For your sales chart", key="chip_sales_chart", type="primary", use_container_width=True):
                st.session_state.pending_prompt = "Show me my sales chart"
                #st.session_state.hide_empty_state = True   # ← ADD
                st.rerun()

            if st.button("Why are sales slow", key="chip_slow_sales", type="primary", use_container_width=True):
                st.session_state.pending_prompt = "Why were sales slow recently?"
                #st.session_state.hide_empty_state = True   # ← ADD
                st.rerun()

        with chip_col2:
            if st.button("About next week", key="chip_forecast", type="primary", use_container_width=True):
                st.session_state.pending_prompt = "What will next week look like?"
                #st.session_state.hide_empty_state = True   # ← ADD
                st.rerun()

            if st.button("What's driving sales", key="chip_hybrid", type="primary", use_container_width=True):
                st.session_state.pending_prompt = "How are sales doing and what is driving it?"
                #st.session_state.hide_empty_state = True   # ← ADD
                st.rerun()

    with col2:
        briefings = st.session_state.empty_state_briefings
        # All three lines come from real data — no fabrication.
        st.markdown(f"""
        <div style="padding-top: 0rem;">
            <div class="proactive-card">
                <div class="proactive-kicker">
                    <div class="pulse-dot"></div>
                    Your Shop Right Now
                </div>
                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_revenue}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Sales Update:</strong> {esc(briefings["sales"])}</div>
                </div>
                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_warning}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Delivery Status:</strong> {esc(briefings["delivery"])}</div>
                </div>
                <div class="proactive-item">
                    <img src="data:image/svg+xml;base64,{b64_box}" style="width:22px;height:22px;flex-shrink:0;margin-top:2px;" />
                    <div><strong>Stock Status:</strong> {esc(briefings["stock"])}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# RAG VECTOR STORE
# ==========================================
def extract_entry_date(text):
    """Extracts the FIRST dated tag at the start of a note chunk."""
    # Strip leading whitespace, then look for date at the very beginning
    text_start = text.lstrip()
    match = re.search(
        r"^(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]{0,6}\s+(\d{4})\b",
        text_start,
        re.IGNORECASE,
    )
    if match:
        day, month, year = match.groups()
        parsed = pd.to_datetime(f"{day} {month} {year}", errors="coerce")
        return str(parsed.date()) if not pd.isna(parsed) else None
    return None

def should_zoom_chart(intent_label, response_text, sales_df):
    """Return a date range to zoom to, or None to show full range."""
    
    # Load and prepare date references from the data
    sales_df_sorted = sales_df.sort_values("date")
    min_date = sales_df_sorted["date"].min()
    max_date = sales_df_sorted["date"].max()
    
    # Check for specific month mentions
    if "January" in response_text:
        jan_dates = sales_df_sorted[sales_df_sorted["date"].dt.month == 1]
        if not jan_dates.empty:
            jan_start = jan_dates["date"].min() - pd.Timedelta(days=30)
            jan_end = jan_dates["date"].max() + pd.Timedelta(days=30)
            return (max(jan_start, min_date), min(jan_end, max_date))
    
    if "December" in response_text and "July" in response_text:
        july_dates = sales_df_sorted[sales_df_sorted["date"].dt.month == 7]
        dec_dates = sales_df_sorted[sales_df_sorted["date"].dt.month == 12]
        if not july_dates.empty and not dec_dates.empty:
            july_start = july_dates["date"].min()
            dec_end = dec_dates["date"].max()
            return (july_start, dec_end)
    
    if intent_label == "forecast":
        three_months_ago = max_date - pd.Timedelta(days=90)
        forecast_end = max_date + pd.Timedelta(days=7)
        return (three_months_ago, forecast_end)
    
    return None  # Full range

@st.cache_resource
def initialize_rag():
    try:
        loader = TextLoader(NOTES_PATH)
        docs = loader.load()

        # Strip the corpus header so it doesn't pollute retrieval results.
        # The header chunk ("OPERATIONAL NOTES — RETAIL SME LEDGER...") has
        # high semantic overlap with any ledger-related query but contains zero
        # factual evidence, which is why it was appearing in top-k results and
        # depressing context_precision in RAGAS.
        for doc in docs:
            doc.page_content = doc.page_content.split("=" * 72)[-1].strip()

        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
        splits = splitter.split_documents(docs)

        enriched = []
        for doc in splits:
            entry_date = extract_entry_date(doc.page_content)
            enriched.append(Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "entry_date": entry_date,
                    "source": doc.metadata.get("source", NOTES_PATH),
                },
            ))

        embeddings = CohereEmbeddings(
            cohere_api_key=os.environ.get("COHERE_API_KEY"),
            model="embed-english-v3.0",
        )
        return FAISS.from_documents(enriched, embeddings)
    except Exception as e:
        st.error(f"RAG Initialization Error: {e}")
        return None

def retrieve_rag_chunks(prompt, vector_db, anomaly_window=None, k=4):
    """If anomaly_window is set, restrict retrieval to chunks whose entry_date
    falls in that window. Otherwise top-k semantic search."""
    if vector_db is None:
        return []

    if anomaly_window:
        start_date = pd.to_datetime(anomaly_window[0])
        end_date   = pd.to_datetime(anomaly_window[1])

        # Over-retrieve, then filter by date metadata. FAISS's `filter`
        # param in langchain-community is unreliable across versions, so
        # we do manual post-filtering as the safe path.
        all_results = vector_db.similarity_search(prompt, k=50)
        filtered = []
        for doc in all_results:
            entry_date = doc.metadata.get("entry_date")
            if not entry_date:
                continue
            d = pd.to_datetime(entry_date)
            if start_date <= d <= end_date:
                filtered.append(doc)
                if len(filtered) >= k:
                    break
        return filtered

    return vector_db.similarity_search(prompt, k=k)


def format_retrieved_chunks(chunks):
    out = []
    for idx, doc in enumerate(chunks, start=1):
        src   = doc.metadata.get("source", NOTES_PATH)
        date  = doc.metadata.get("entry_date", "undated")
        text  = doc.page_content.strip()
        out.append(f"[SOURCE {idx}: {src} | DATE: {date}]\n{text}")
    return "\n\n".join(out)


# ==========================================
# G1 FORECASTING
# ==========================================
def evaluate_forecast(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() else None
    return {"MAE": round(float(mae), 2), "RMSE": round(rmse, 2),
            "MAPE": round(mape, 2) if mape is not None else None}


@st.cache_resource
def fit_sarimax_centerpiece():
    """Fits SARIMAX + B3 regressors on the full pre-holdout training set.
    Cached as a resource — one fit per session, ~5-15s."""
    df = merge_events(load_sales_data())
    train_df = df.iloc[:-HOLDOUT_DAYS].copy()

    model = SARIMAX(
        train_df["sales"],
        exog=train_df[REGRESSOR_COLS],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    return fitted, df, train_df


def run_g1_forecast():
    """Live single-shot forecast for the next FORECAST_HORIZON days.
    Uses the cached SARIMAX + B3 model. Slow CV is loaded from disk."""
    fitted, full_df, train_df = fit_sarimax_centerpiece()

    # Forecast horizon = next 7 days AFTER the training cutoff
    test_df = full_df.iloc[-HOLDOUT_DAYS:-HOLDOUT_DAYS + FORECAST_HORIZON].copy()

    predictions = np.asarray(
        fitted.forecast(steps=FORECAST_HORIZON, exog=test_df[REGRESSOR_COLS])
    )

    # ANOMALY BASELINE FIX (bug #7): use TRAINING data tail, not test data,
    # because in production the model has no access to actuals beyond the
    # forecast origin.
    train_tail_rolling_mean = float(train_df["sales"].tail(7).mean())
    forecast_avg = float(predictions.mean())

    cv_leaderboard, holdout_leaderboard = load_cached_leaderboards()

    return {
        "forecast_horizon": FORECAST_HORIZON,
        "forecast_dates":   [str(d.date()) for d in test_df["date"]],
        "forecast_values":  [round(float(v), 0) for v in predictions],
        "forecast_avg":     round(forecast_avg, 0),
        "train_tail_rolling_mean": round(train_tail_rolling_mean, 0),
        "forecast_origin_date":    str(train_df["date"].iloc[-1].date()),
        "model_used":  "SARIMAX + B3 Regressors",
        "regressors":  REGRESSOR_COLS,
        "cv_leaderboard":      cv_leaderboard,
        "holdout_leaderboard": holdout_leaderboard,
    }


def detect_forecast_anomaly(forecast_result, threshold=0.15, demo_threshold=None):
    baseline = forecast_result["train_tail_rolling_mean"]
    avg = forecast_result["forecast_avg"]

    if baseline == 0:
        return {
            "is_anomaly": False,
            "deviation_pct": 0.0,
            "direction": "flat",
            "anomaly_window": None
        }

    deviation = (avg - baseline) / baseline
    is_anomaly = abs(deviation) >= threshold
    direction = "above" if deviation > 0 else "below"

    origin = pd.to_datetime(forecast_result["forecast_origin_date"])
    window = [
        str((origin - pd.Timedelta(days=14)).date()),
        str((origin + pd.Timedelta(days=14)).date())
    ]

    return {
        "is_anomaly": is_anomaly,
        "deviation_pct": round(float(deviation), 4),
        "direction": direction,
        "anomaly_window": window if is_anomaly else None,
    }


# ==========================================
# HEADLINE METRICS (computed, not hardcoded)
# ==========================================
def compute_headline_metrics(date_range=None):
    """Replaces the hardcoded ₦250M / ₦80M cards with values derived from
    the actual loaded CSV. If date_range is provided, filters to that period."""
    try:
        sales_df = load_sales_data()
        
        # Filter to date range if provided
        if date_range:
            sales_df = sales_df[
                (sales_df["date"] >= date_range[0]) & 
                (sales_df["date"] <= date_range[1])
            ]
        
        if sales_df.empty:
            return None
        
        divisor = 100000 if use_favorita else 1e6  # Favorita is units, not currency
        
        monthly = sales_df.set_index("date")["sales"].resample("MS").sum() / divisor
        

        peak_value   = float(monthly.max())
        peak_month   = monthly.idxmax().strftime("%b %Y")
        trough_value = float(monthly.min())
        trough_month = monthly.idxmin().strftime("%b %Y")

        peak_idx = monthly.index.get_loc(monthly.idxmax())
        if peak_idx > 0:
            prior = float(monthly.iloc[peak_idx - 1])
            peak_delta_pct = ((peak_value - prior) / prior) * 100 if prior else 0
        else:
            peak_delta_pct = 0

        if len(monthly) >= 6:
            recent = monthly.iloc[-3:].mean()
            prior_three = monthly.iloc[-6:-3].mean()
            if prior_three:
                trend_pct = ((recent - prior_three) / prior_three) * 100
                trend_direction = "Upward" if trend_pct > 0 else "Downward"
            else:
                trend_pct = 0
                trend_direction = "Flat"
        else:
            trend_pct = 0
            trend_direction = "Insufficient data"

        return {
            "peak_value":      peak_value,
            "peak_month":      peak_month,
            "peak_delta_pct":  peak_delta_pct,
            "trough_value":    trough_value,
            "trough_month":    trough_month,
            "trend_direction": trend_direction,
            "trend_pct":       trend_pct,
        }
    except Exception:
        return None


# ==========================================
# DATA-GROUNDED BRIEFING (no fabrication)
# ==========================================
def briefing_sales_vs_rolling():
    """Latest monthly revenue vs prior 3-month rolling average. Uses real CSV."""
    try:
        sales_df = load_sales_data()
        monthly = sales_df.set_index("date")["sales"].resample("MS").sum() / 1e6

        if len(monthly) < 4:
            return "There is not enough sales history yet to compare this month properly."

        latest_value = float(monthly.iloc[-1])
        latest_label = monthly.index[-1].strftime("%B %Y")
        prior_avg = float(monthly.iloc[-4:-1].mean())

        if prior_avg == 0:
            return "Your usual monthly sales could not be calculated yet."

        delta_pct = ((latest_value - prior_avg) / prior_avg) * 100
        simple_direction = "higher than" if delta_pct >= 0 else "lower than"

        return (
            f"In {latest_label}, you made about ₦{latest_value:.0f}M. "
            f"That is {abs(delta_pct):.1f}% {simple_direction} your usual monthly sales "
            f"from the last three months."
        )

    except Exception as e:
        return f"Sales update unavailable: {e}"


def briefing_from_rag(vector_db, query, fallback_msg):
    """Pulls the most recent relevant note via semantic search. No keyword matching."""
    if vector_db is None:
        return fallback_msg

    try:
        results = vector_db.similarity_search(query, k=3)

        if not results:
            return fallback_msg

        with_dates = [
            (d.metadata.get("entry_date"), d)
            for d in results
            if d.metadata.get("entry_date")
        ]

        if not with_dates:
            return fallback_msg

        with_dates.sort(key=lambda x: x[0], reverse=True)
        date_str, top = with_dates[0]

        snippet = top.page_content.strip().split("\n\n")[0][:240]

        return f"Your notes say on {snippet}"

    except Exception as e:
        return f"{fallback_msg} ({e})"


def briefing_delivery_status(vector_db):
    return briefing_from_rag(
        vector_db,
        "delivery disruption truck breakdown supplier delay",
        "No recent delivery issue was found in your notes.",
    )


def briefing_stock_status(vector_db):
    return briefing_from_rag(
        vector_db,
        "stock out shelves bare inventory shortage restock",
        "No recent stock issue was found in your notes.",
    )


# ==========================================
# FUSION CONTROLLER (intent classifier)
# ==========================================
def classify_query_intent(prompt):
    # Quick rule-based override for obvious comparison questions
    comparison_keywords = ["compare", "versus", "vs", "difference between", "how does", "like"]
    month_keywords = ["january", "february", "march", "april", "may", "june", 
                      "july", "august", "september", "october", "november", "december"]
    
    prompt_lower = prompt.lower()
    has_comparison = any(kw in prompt_lower for kw in comparison_keywords)
    has_months = any(kw in prompt_lower for kw in month_keywords)
    
    # If it's asking to compare two time periods, it's hybrid
    if has_comparison and has_months:
        return "hybrid"
    
    # Otherwise, use the LLM classifier
    try:
        resp = groq_client.chat.completions.create(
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
                        "forecast - asks to predict, forecast, project, estimate future performance, or explain expected future outcomes.\n"
                        "recommendation - asks what to do, what action to take, what to recommend, what should be stocked, changed, improved, or prioritized.\n\n"
                        "Return only one word: casual, quantitative, qualitative, hybrid, forecast, or recommendation."
                        "Do not explain if not asked to."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model="llama-3.1-8b-instant",
            temperature=0,
        )
        label = resp.choices[0].message.content.strip().lower()
        if label not in {"casual", "quantitative", "qualitative", "hybrid", "forecast", "recommendation"}:
            return "qualitative"
        return label
    except Exception:
        return "qualitative"

# ==========================================
# STREAMLIT APP
# ==========================================
vector_db = initialize_rag()

st.set_page_config(
    page_title="FUSION | SME Intelligence",
    layout="wide",
    page_icon="💠",
    initial_sidebar_state="collapsed",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "menu_open" not in st.session_state:
    st.session_state.menu_open = False


def esc(text):
    return html.escape(str(text))

def style_source_citations(html_text, anchor_prefix="source"):
    """
    Converts [SOURCE 4] or [SOURCE 4: file | DATE: date]
    into clickable citation chips that jump to the matching source card.
    """

    def repl(match):
        n = match.group(1)
        source_name = match.group(2) or ""
        date = match.group(3) or ""

        tooltip_parts = []
        if source_name:
            tooltip_parts.append(source_name.strip())
        if date:
            tooltip_parts.append(date.strip())

        tooltip = " | ".join(tooltip_parts) if tooltip_parts else f"Source {n}"

        return (
            f'<a href="#{anchor_prefix}-{n}" title="{esc(tooltip)}" '
            f'style="display:inline-block;'
            f'font-size:0.68rem;'
            f'font-weight:700;'
            f'color:#4F46E5;'
            f'background:#EEF2FF;'
            f'border:1px solid #C7D2FE;'
            f'border-radius:999px;'
            f'padding:0px 6px;'
            f'margin:0 2px;'
            f'line-height:1.35;'
            f'vertical-align:super;'
            f'text-decoration:none;'
            f'cursor:pointer;">[{n}]</a>'
        )

    pattern = r"\[SOURCE\s+(\d+)(?:\s*:\s*([^|\]]+))?(?:\s*\|\s*DATE:\s*([^\]]+))?\]"

    return re.sub(pattern, repl, html_text)

def generate_premium_chart():
    sales_df = load_sales_data()
    # Aggregate to monthly for the chart (daily series is too noisy at this width)
    monthly = sales_df.set_index("date")["sales"].resample("MS").sum().reset_index()
    monthly["sales_m"] = monthly["sales"] / 1e6

    fig = px.line(monthly, x="date", y="sales_m", markers=True)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter, sans-serif", color="#18181B"),
        xaxis=dict(showgrid=False, linecolor="#E7E5E4", tickfont=dict(color="#52525B")),
        yaxis=dict(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color="#52525B")),
        height=350,
    )
    fig.update_traces(line=dict(color="#3730A3", width=3), marker=dict(size=6, color="#3730A3"))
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
                <div class="menu-label">Data Source</div>
                <div class="menu-value">sales_data.csv + events.csv</div>
            </div>
            <div class="menu-item">
                <div class="menu-label">Active Dataset</div>
                <div class="menu-value">Retail SME — 30 months</div>
            </div>
            <div class="menu-item">
                <div class="menu-label">Region / Unit</div>
                <div class="menu-value">Lagos · Consumer Retail</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# CSS (unchanged from previous version)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Merriweather:wght@400;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #FAFAF8; color: #18181B; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { max-width: 1240px; padding: 2.2rem 2.5rem 2rem; }
[data-testid="stSidebar"] { display: none; }

.canvas-header { margin-bottom: 2rem; }
.canvas-eyebrow { color: #5B5B63; font-size: 0.76rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.8rem; }
.canvas-title { font-size: 3rem; line-height: 1.05; letter-spacing: -0.04em;
    font-weight: 800; color: #18181B; margin-bottom: 0.7rem; }
.canvas-subtitle { max-width: 860px; font-size: 1.05rem; line-height: 1.7; color: #5B5B63; }

.empty-state-wrapper { display: flex; flex-direction: column; align-items: center;
    justify-content: center; min-height: 45vh; text-align: center;
    animation: fadeIn 1s ease-in; padding-bottom: 2rem; }
.icon-anim-container { position: relative; width: 64px; height: 64px; margin-bottom: 1.5rem; }
.anim-icon { position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    color: #18181B; opacity: 0; animation: iconCycle 9s infinite; }
.anim-icon:nth-child(1) { animation-delay: 0s; }
.anim-icon:nth-child(2) { animation-delay: 3s; }
.anim-icon:nth-child(3) { animation-delay: 6s; }
@keyframes iconCycle {
    0%   { opacity: 0; transform: scale(0.8) translateY(10px); }
    10%  { opacity: 1; transform: scale(1) translateY(0); }
    23%  { opacity: 1; transform: scale(1) translateY(0); }
    33%  { opacity: 0; transform: scale(0.9) translateY(-10px); }
    100% { opacity: 0; }
}
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
.empty-title { font-size: 1.4rem; font-weight: 700; color: #18181B; margin-bottom: 0.5rem; }
.empty-subtitle { color: #71717A; font-size: 1.05rem; max-width: 450px; }

.proactive-card { background: #FFFFFF; border: 1px solid #E7E5E4; border-radius: 16px;
    padding: 1.5rem 1.8rem; text-align: left; max-width: 650px; margin: 2.5rem auto 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.04); animation: slideUp 0.8s ease-out backwards;
    animation-delay: 0.3s; }
.proactive-kicker { font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #0e0e0f; font-weight: 800; margin-bottom: 1.2rem; display: flex;
    align-items: center; gap: 0.5rem; }
.pulse-dot { width: 8px; height: 8px; background: #ff4c4b; border-radius: 50%;
    box-shadow: 0 0 0 3px rgba(255, 76, 75, 0.2); }
.proactive-item { font-size: 0.95rem; color: #3F3F46; line-height: 1.6;
    padding-bottom: 0.9rem; margin-bottom: 0.9rem; border-bottom: 1px solid #F1F5F9;
    display: flex; gap: 0.8rem; align-items: flex-start; }
.proactive-item:last-child { border-bottom: none; padding-bottom: 0; margin-bottom: 0; }
@keyframes slideUp { from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); } }

.query-panel { background: #FFFFFF; border: 1px solid #E7E5E4; border-radius: 18px;
    padding: 1.1rem 1.25rem; box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-bottom: 1.25rem; margin-top: 2rem; }
.query-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #6B7280; font-weight: 700; margin-bottom: 0.5rem; }
.query-text { font-size: 1.15rem; line-height: 1.65; font-weight: 600; color: #111827; }

.report-block { padding-top: 1.2rem; padding-bottom: 1rem; border-top: 1px solid #E7E5E4; }
.report-block:first-of-type { border-top: none; }
.block-kicker { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #6B7280; font-weight: 700; margin-bottom: 0.8rem; }
.block-title { font-size: 1.55rem; line-height: 1.2; letter-spacing: -0.025em;
    font-weight: 700; color: #18181B; margin-bottom: 0.9rem; }
.reasoning-text { font-family: 'Merriweather', serif; font-size: 1.04rem;
    line-height: 1.95; color: #27272A; max-width: 860px; }

.metric-card { background: #FFFFFF; border: 1px solid #E7E5E4; border-radius: 18px;
    padding: 1.15rem 1.1rem; min-height: 132px; box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-bottom: 1rem; }
.metric-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.1em;
    color: #6B7280; font-weight: 700; margin-bottom: 0.7rem; }
.metric-value { font-size: 2rem; letter-spacing: -0.04em; font-weight: 800;
    color: #18181B; line-height: 1.1; margin-bottom: 0.45rem; }
.metric-delta { font-size: 0.95rem; font-weight: 600; color: #166534; }
.metric-note { font-size: 0.92rem; color: #71717A; line-height: 1.5; }

.chart-shell { background: #FFFFFF; border: 1px solid #E7E5E4; border-radius: 22px;
    padding: 1.2rem 1.2rem 0.8rem; box-shadow: 0 1px 2px rgba(24,24,27,0.03);
    margin-top: 0.5rem; margin-bottom: 1rem; }
.chart-title { font-size: 1rem; font-weight: 700; color: #18181B; margin-bottom: 0.25rem; }
.chart-subtitle { font-size: 0.93rem; color: #71717A; margin-bottom: 0.8rem; }

.reco-list { margin: 0; padding-left: 1.2rem; color: #27272A; line-height: 1.9;
    max-width: 860px; }
.reco-list li { margin-bottom: 0.35rem; }

.menu-panel {
    width: 320px;
    background: #FFFFFF;
    border: none;
    border-radius: 16px;
    padding: 0.5rem 0.5rem 1rem 1rem;
    box-shadow: none;
}
.menu-title { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #6B7280; font-weight: 800; margin-bottom: 1rem; }
.menu-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.9rem; }
.menu-item { background: #F8FAFC; border: 1px solid #E5E7EB; border-radius: 16px;
    padding: 0.95rem 1rem; }
.menu-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.11em;
    color: #6B7280; font-weight: 700; margin-bottom: 0.45rem; }
.menu-value { font-size: 0.98rem; line-height: 1.3; color: #111827; font-weight: 600; }


div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #312E81; color: #312E81; transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
}

[data-testid="stChatInput"] { margin-top: 1.5rem; }
            
div[data-testid="stPopover"] button {
    position: fixed;
    top: 1.15rem;
    right: 1.8rem;
    width: auto !important;
    z-index: 99999;
    border-radius: 999px;
    border: 1px solid #D6D3D1;
    background: #FFFFFF;
    color: #18181B;
    padding: 0.5rem 1.2rem;
    font-size: 0.9rem;
    font-weight: 600;
}



            
@media (max-width: 900px) {
    .menu-grid { grid-template-columns: 1fr; }
    .canvas-title { font-size: 2.35rem; }
    .block-container { padding-left: 1.2rem; padding-right: 1.2rem; }
}

.block-container {
    max-width: 1240px;
    padding: 2rem 2.5rem 1.5rem !important;
}
            
.canvas-header {
    margin-bottom: 1.8rem !important;
}

.canvas-eyebrow {
    margin-bottom: 0.65rem !important;
}

.canvas-title {
    margin-bottom: 0.65rem !important;
}

.canvas-subtitle {
    max-width: 820px;
    line-height: 1.6 !important;
}
.empty-state-wrapper {
    min-height: 24vh !important;
    padding-bottom: 0 !important;
    justify-content: center !important;
}
.icon-anim-container {
    width: 58px !important;
    height: 58px !important;
    margin-bottom: 1.2rem !important;
}

            .empty-title {
    margin-bottom: 0.7rem !important;
}

.empty-subtitle {
    line-height: 1.6 !important;
}
            
.proactive-card {
    margin: 0.4rem auto 0 !important;
    padding: 1.45rem 1.65rem !important;
    max-width: 680px !important;
}

.proactive-kicker {
    margin-bottom: 1.35rem !important;
}

.proactive-item {
    gap: 0.9rem !important;
    padding-bottom: 1rem !important;
    margin-bottom: 1rem !important;
    line-height: 1.65 !important;
}
            
.proactive-item img {
    margin-top: 4px !important;
}

[data-testid="column"] {
    padding-top: 0.5rem !important;
}

[data-testid="stChatInput"] {
    margin-top: 2rem !important;
}

@media (max-width: 900px) {
    .block-container {
        padding: 1.6rem 1.2rem 1.2rem !important;
    }

    .canvas-header {
        margin-bottom: 1.4rem !important;
    }

    .empty-state-wrapper {
        min-height: auto !important;
        padding: 2.4rem 0 1.5rem !important;
    }

    .proactive-card {
        margin-top: 0.8rem !important;
        padding: 1.25rem !important;
    }
}   

.assistant-briefing {
    max-width: 980px;
    font-family: Inter, sans-serif;
    font-size: 1rem;
    line-height: 1.75rem;
    color: #2F3037;
}

.assistant-briefing p {
    margin-top: 1rem;
    margin-bottom: 0.5rem;
}

.assistant-briefing br {
    display: block;
    line-height: 2rem;
    content: "";
    margin-bottom: 0.5rem;
}

.assistant-briefing strong {
    color: #18181B;
    font-weight: 750;
}

.source-card {
    background: #FAFAFA;
    border: 1px solid #E7E5E4;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
}

.source-card-header {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.45rem;
}

.source-chip {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    color: #4F46E5;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 1px 7px;
}

.source-date {
    font-size: 0.76rem;
    font-weight: 650;
    color: #71717A;
}

.source-text {
    font-size: 0.88rem;
    line-height: 1.6;
    color: #52525B;
    font-style: italic;
}

.source-path {
    margin-top: 0.45rem;
    font-size: 0.72rem;
    color: #A1A1AA;
}
            
[data-testid="stExpander"] {
    border: 1px solid #E7E5E4 !important;
    border-radius: 14px !important;
    background: #FFFFFF !important;
    box-shadow: none !important;
}

[data-testid="stExpander"] summary {
    background: #FFFFFF !important;
    color: #52525B !important;
    font-size: 0.9rem !important;
    font-weight: 650 !important;
}

[data-testid="stExpander"] summary:hover {
    color: #4F46E5 !important;
}
            
.prompt-chip-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
    margin-top: 1.2rem;
}

div[data-testid="stButton"] button {
    border-radius: 999px;
}
            
.prompt-help-title {
    margin-top: 1.4rem;
    margin-bottom: 0.7rem;
    font-size: 0.78rem;
    font-weight: 800;
    color: #71717A;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    text-align: center;
}

/* Prompt chip buttons */
div[data-testid="column"] div[data-testid="stButton"] > button[kind="primary"] {
    border-radius: 999px !important;
    background: #18181B !important;
    color: #FFFFFF !important;
    border: 1px solid #18181B !important;
    font-size: 0.84rem !important;
    font-weight: 650 !important;
    padding: 0.55rem 0.85rem !important;
    box-shadow: none !important;
}
/* Streamlit/BaseWeb popover body */
div[data-baseweb="popover"] {
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
    outline: none !important;
}

/* Actual floating popover panel */
div[data-baseweb="popover"] > div {
    background: #FFFFFF !important;
    border: 1px solid #E7E5E4 !important;
    border-radius: 22px !important;
    box-shadow: 0 12px 36px rgba(24, 24, 27, 0.12) !important;
    outline: none !important;
    overflow: hidden !important;
}

/* Remove dark inherited frame from nested wrappers */
div[data-baseweb="popover"] div {
    outline: none !important;
}

/* Popover content spacing */
div[data-baseweb="popover"] [data-testid="stVerticalBlock"] {
    background: #FFFFFF !important;
    border-radius: 22px !important;
    padding: 0.25rem !important;
}              
</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================
header_left, header_right = st.columns([0.78, 0.22], vertical_alignment="top")

with header_left:
    st.markdown("""
    <div class="canvas-header">
        <div class="canvas-eyebrow">Hybrid AI Decision Support System</div>
        <div class="canvas-title">FUSION 1.0</div>
        <div class="canvas-subtitle">
            A structured intelligence canvas for retail SMEs — combining predictive analytics,
            generative reasoning, and operational context into a single executive briefing.
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    with st.popover("⚙️ System Menu"):
        render_menu_panel()


# ==========================================
# EMPTY STATE + GROUNDED BRIEFING
# ==========================================
empty_state_placeholder = st.empty() 
typed_prompt = st.chat_input("Search the ledger (e.g., 'Show me sales' or 'Forecast next week')...")

prompt = None

if typed_prompt:
    empty_state_placeholder = st.empty() 
    st.session_state.hide_empty_state = True
    st.session_state.messages.append({
        "role": "user",
        "content": typed_prompt
    })
    st.session_state.processing_prompt = typed_prompt
    st.rerun()

# Handle chip prompt immediately
if "pending_prompt" in st.session_state:
    empty_state_placeholder = st.empty() 
    chip_prompt = st.session_state.pending_prompt
    del st.session_state.pending_prompt

    st.session_state.hide_empty_state = True
    st.session_state.messages.append({
        "role": "user",
        "content": chip_prompt
    })
    st.session_state.processing_prompt = chip_prompt
    st.rerun()

if "empty_state_briefings" not in st.session_state:
    st.session_state.empty_state_briefings = compute_empty_state_briefings()
    
if (
    not st.session_state.messages
    and not st.session_state.get("hide_empty_state", False)
    and not prompt
):
    #svg1 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M13.5 21v-7.5a.75.75 0 01.75-.75h3a.75.75 0 01.75.75V21m-4.5 0H2.36m11.14 0H18m0 0h3.64m-1.39 0V9.349m-16.5 11.65V9.35m0 0a3.001 3.001 0 003.75-.615A2.993 2.993 0 009.75 9.75c.896 0 1.7-.393 2.25-1.016a2.993 2.993 0 002.25 1.016c.896 0 1.7-.393 2.25-1.016a3.001 3.001 0 003.75.614m-16.5 0a3.004 3.004 0 01-.621-4.72L4.318 3.44A1.5 1.5 0 015.378 3h13.243a1.5 1.5 0 011.06.44l1.19 1.189a3 3 0 01-.621 4.72m-13.5 8.65h3.75a.75.75 0 00.75-.75V13.5a.75.75 0 00-.75-.75H6.75a.75.75 0 00-.75.75v3.75c0 .415.336.75.75.75z" /></svg>'''
    #svg2 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" /></svg>'''
    #svg3 = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 00-2.456 2.456zM16.894 20.567L16.5 21.75l-.394-1.183a2.25 2.25 0 00-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 001.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 001.423 1.423l1.183.394-1.183.394a2.25 2.25 0 00-1.423 1.423z" /></svg>'''
    #svg_revenue = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" /></svg>'''
    #svg_warning = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" /></svg>'''
    #svg_box = '''<svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="#18181B" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5M10 11.25h4M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" /></svg>'''

    #b64 = lambda s: base64.b64encode(s.encode()).decode()
    #b64_1, b64_2, b64_3 = b64(svg1), b64(svg2), b64(svg3)
    #b64_revenue, b64_warning, b64_box = b64(svg_revenue), b64(svg_warning), b64(svg_box)

    b64_1, b64_2, b64_3 = B64_STORE, B64_CHART, B64_SPARK
    b64_revenue, b64_warning, b64_box = B64_REVENUE, B64_WARNING, B64_BOX

    with empty_state_placeholder:
        render_empty_state()


# ==========================================
# CHAT HISTORY RENDER
# Load sales data once for chart zoom logic
sales_df = load_sales_data()

technical_toggle_counter = 0
for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="query-panel">
            <div class="query-label">Searched Ledger</div>
            <div class="query-text">{esc(msg["content"])}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="report-block">
            <div class="block-kicker">AI Interpretation</div>
            <div class="block-title">Executive Briefing</div>
            <div class="assistant-briefing">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)

        sources = msg.get("retrieved_sources", [])

        sources = msg.get("retrieved_sources", [])

        zoom_range = should_zoom_chart(
            msg.get("intent_label"),           
            msg.get("user_prompt"),
            sales_df
        ) if msg.get("show_chart") else None
        
        metrics_for_display = compute_headline_metrics(date_range=zoom_range) if msg.get("show_metrics") else None


        if sources:
            message_id = msg.get("message_id", str(i))

            with st.expander("Sources used", expanded=False):
                for idx, doc in enumerate(sources, start=1):
                    date = doc.metadata.get("entry_date", "undated")
                    source = doc.metadata.get("source", NOTES_PATH)
                    text = doc.page_content.strip()

                    preview = text[:420] + "..." if len(text) > 420 else text
                    safe_preview = esc(preview).replace("\n", "<br>")

                    st.markdown(
                        f'<span id="source-{message_id}-{idx}"></span>',
                        unsafe_allow_html=True
                    )

                    with st.container(border=True):
                        st.markdown(
                            f"""
                            <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.45rem;">
                                <span style="
                                    display:inline-block;
                                    font-size:0.72rem;
                                    font-weight:700;
                                    color:#4F46E5;
                                    background:#EEF2FF;
                                    border:1px solid #C7D2FE;
                                    border-radius:999px;
                                    padding:1px 7px;
                                ">[{idx}]</span>
                                <span style="
                                    font-size:0.76rem;
                                    font-weight:650;
                                    color:#71717A;
                                ">{esc(date)}</span>
                            </div>

                            <div style="
                                font-size:0.88rem;
                                line-height:1.6;
                                color:#52525B;
                                font-style:italic;
                            ">
                                {safe_preview}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.caption(source)
        if msg.get("forecast_result") or msg.get("anomaly_result"):
            technical_toggle_counter += 1

            show_technical = st.toggle(
                "Show technical detail",
                key=f"technical_toggle_{i}_{technical_toggle_counter}"
            )

            if show_technical:
                forecast_result = msg.get("forecast_result")
                anomaly_result = msg.get("anomaly_result")

                if forecast_result:
                    st.markdown("#### Forecast details")

                    st.markdown(f"""
                    - **Model used:** {forecast_result["model_used"]}
                    - **Forecast horizon:** {forecast_result["forecast_horizon"]} days
                    - **Forecast origin:** {forecast_result["forecast_origin_date"]}
                    - **Forecast average:** ₦{forecast_result["forecast_avg"]:,.0f}
                    - **Pre-forecast 7-day rolling mean:** ₦{forecast_result["train_tail_rolling_mean"]:,.0f}
                    - **Regressors:** {", ".join(forecast_result["regressors"])}
                    """)

                    if forecast_result["cv_leaderboard"] is not None:
                        st.markdown("##### Walk-forward CV leaderboard")
                        st.dataframe(
                        forecast_result["cv_leaderboard"],
                        use_container_width=True,
                        key=f"cv_table_{i}_{technical_toggle_counter}"
                    )

                    if forecast_result["holdout_leaderboard"] is not None:
                        st.markdown("##### Final-month holdout leaderboard")
                        st.dataframe(
                        forecast_result["holdout_leaderboard"],
                        use_container_width=True,
                        key=f"holdout_table_{i}_{technical_toggle_counter}"
                    )
                if anomaly_result:
                    st.markdown("#### Fusion Controller anomaly check")

                    st.markdown(f"""
                    - **Anomaly detected:** {anomaly_result["is_anomaly"]}
                    - **Deviation from rolling mean:** {anomaly_result["deviation_pct"] * 100:.2f}%
                    - **Direction:** {anomaly_result["direction"]}
                    - **RAG date window:** {anomaly_result["anomaly_window"] or "No filter applied"}
                    """)

        # Metrics: values come from the message dict (computed at query time), not hardcoded.
        if msg.get("show_metrics") and metrics_for_display:
            m = metrics_for_display
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Peak Monthly Sales</div>
                    <div class="metric-value">₦{m['peak_value']:.0f}M</div>
                    <div class="metric-delta">+{m['peak_delta_pct']:.1f}% vs prior month · {esc(m['peak_month'])}</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Lowest Monthly Sales</div>
                    <div class="metric-value">₦{m['trough_value']:.0f}M</div>
                    <div class="metric-note">{esc(m['trough_month'])}</div>
                </div>
                """, unsafe_allow_html=True)
            with c3:
                arrow = "+" if m["trend_pct"] >= 0 else ""
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Trend Direction</div>
                    <div class="metric-value">{esc(m['trend_direction'])}</div>
                    <div class="metric-delta">{arrow}{m['trend_pct']:.1f}% recent 3mo vs prior 3mo</div>
                </div>
                """, unsafe_allow_html=True)

        if msg.get("show_chart"):
            st.markdown("""
            <div class="chart-shell">
                <div class="chart-title">Retail Sales Performance (₦ Millions, monthly)</div>
                <div class="chart-subtitle">Loaded from sales_data.csv (30 months of daily data, aggregated).</div>
            """, unsafe_allow_html=True)
            try:
                # Get zoom range if the query warrants it
                # Use values from the message dict instead of undefined variables
                sales_df = load_sales_data()
                zoom_range = should_zoom_chart(
                    msg.get("intent_label"),           # Get from message dict
                    msg.get("user_prompt"),                # Use the response content
                    sales_df
                )
                metrics_for_display = compute_headline_metrics(date_range=zoom_range) if msg.get("show_metrics") else None

                
                # Generate chart
                fig = generate_premium_chart()
                
                # If zoom range exists, filter the underlying data before plotting
                if zoom_range:
                    sales_df_chart = load_sales_data()
                    monthly = sales_df_chart.set_index("date")["sales"].resample("MS").sum().reset_index()
                    monthly["sales_m"] = monthly["sales"] / 1e6
                    # Filter to zoom range
                    monthly = monthly[(monthly["date"] >= zoom_range[0]) & (monthly["date"] <= zoom_range[1])]
                    
                    fig = px.line(monthly, x="date", y="sales_m", markers=True)
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=10, r=10, t=10, b=10),
                        font=dict(family="Inter, sans-serif", color="#18181B"),
                        xaxis=dict(showgrid=False, linecolor="#E7E5E4", tickfont=dict(color="#52525B")),
                        yaxis=dict(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color="#52525B")),
                        height=350,
                    )
                    fig.update_traces(line=dict(color="#3730A3", width=3), marker=dict(size=6, color="#3730A3"))
                
                st.plotly_chart(fig, use_container_width=True, key=f"chart_{i}")
            except Exception as e:
                st.error(f"Chart Error: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

        if msg.get("show_recos"):
            st.markdown("""
            <div class="report-block">
                <div class="block-kicker">Recommended Actions</div>
                <div class="block-title">What leadership should do next</div>
                <ol class="reco-list">
                    <li>Audit the root cause of revenue dips across logistics, weather, and supplier reliability.</li>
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
                        panels[panels.length - 1].scrollIntoView({behavior: 'instant', block: 'start'});
                    }
                    attempts++;
                    if (attempts < 8) setTimeout(scrollToLastQuery, 80);
                }
                setTimeout(scrollToLastQuery, 50);
            </script>
            """, height=0)


# ==========================================
# LOGIC ROUTER
# ==========================================

# 1. Initialize session state variables safely
#if "_start" not in st.session_state:
#    st.session_state._start = None

if "processing_prompt" in st.session_state:
    prompt = st.session_state.processing_prompt
    # 2. Track the start time using session state
    st.session_state._start = time.time()
    #st.write(f"Prompt received at: {st.session_state._start}")

    # 3. Calculate elapsed time safely using session state
    #if st.session_state._start is not None:
    #    _elapsed = time.time() - st.session_state._start
    #    st.write(f"Elapsed time: {_elapsed:.2f} seconds")
    #else:
    #    _elapsed = 0

    intent_label = classify_query_intent(prompt)

    is_recommendation = intent_label == "recommendation"
    is_forecast = intent_label == "forecast"
    is_quantitative = intent_label in ("quantitative", "hybrid", "forecast")
    is_qualitative = intent_label in ("qualitative", "hybrid", "forecast", "recommendation")
    is_casual = intent_label == "casual"

    recent_context = ""

    if len(st.session_state.messages) >= 2:
        recent_context = "\n\nRECENT CONVERSATION CONTEXT:\n"

        for old_msg in st.session_state.messages[-4:]:
            role = old_msg.get("role", "unknown")
            content = old_msg.get("content", "")
            recent_context += f"{role.upper()}: {content}\n"

    render_chart   = is_quantitative
    render_metrics = is_quantitative
    render_recos   = False

    # --- Prepare RAG context + G1 metadata depending on intent ---
    rag_context      = ""
    fusion_metadata  = ""
    forecast_result  = None
    anomaly_result   = None
    retrieved_chunks = []

    try:
        if is_forecast:
            forecast_result = run_g1_forecast()
            anomaly_result  = detect_forecast_anomaly(forecast_result, threshold=0.15)

            retrieved_chunks = retrieve_rag_chunks(
                prompt=prompt,
                vector_db=vector_db,
                anomaly_window=anomaly_result["anomaly_window"],
                k=4,
            )
            rag_context = format_retrieved_chunks(retrieved_chunks)

            cv_text      = forecast_result["cv_leaderboard"].to_string(index=False) \
                if forecast_result["cv_leaderboard"] is not None else "Not yet computed. Run evaluate_g1.py."
            holdout_text = forecast_result["holdout_leaderboard"].to_string(index=False) \
                if forecast_result["holdout_leaderboard"] is not None else "Not yet computed. Run evaluate_g1.py."

            fusion_metadata = (
                f"\n\nG1 FORECAST OUTPUT:\n"
                f"- Forecast horizon: {forecast_result['forecast_horizon']} days ahead\n"
                f"- Model used: {forecast_result['model_used']}\n"
                f"- Forecast origin (training cutoff): {forecast_result['forecast_origin_date']}\n"
                f"- Forecast dates: {forecast_result['forecast_dates']}\n"
                f"- Forecast values (₦): {forecast_result['forecast_values']}\n"
                f"- Forecast average (₦): {forecast_result['forecast_avg']:,.0f}\n"
                f"- Pre-forecast 7-day rolling mean (₦): {forecast_result['train_tail_rolling_mean']:,.0f}\n"
                f"- Regressors fed to model: {forecast_result['regressors']}\n\n"
                f"FUSION CONTROLLER ANOMALY CHECK:\n"
                f"- Anomaly detected: {anomaly_result['is_anomaly']}\n"
                f"- Forecast deviation from rolling mean: {anomaly_result['deviation_pct'] * 100:.2f}% ({anomaly_result['direction']})\n"
                f"- Date window for RAG retrieval: {anomaly_result['anomaly_window'] or 'no filter applied'}\n\n"
                f"WALK-FORWARD CV LEADERBOARD (offline):\n{cv_text}\n\n"
                f"FINAL-MONTH HOLDOUT LEADERBOARD (offline):\n{holdout_text}\n"
            )

        elif is_quantitative or is_qualitative:
            retrieved_chunks = retrieve_rag_chunks(
                prompt=prompt,
                vector_db=vector_db,
                anomaly_window=None,
                k=4,
            )
            rag_context = format_retrieved_chunks(retrieved_chunks)

        recommendation_rules_block = (
            "\n\nRECOMMENDATION RULES:\n"
            "If the user asks for a recommendation, give 2 to 4 practical actions only.\n"
            "Each action must be based on the retrieved notes, forecast output, or recent conversation context.\n"
            "Do not repeat the full forecast unless needed.\n"
            "Do not give generic advice.\n"
            "Use simple shop-owner language.\n"
        ) if is_recommendation else ""

        # --- This is for my report documentation version ---
        #system_instructions = (
         #   "You are Fusion, an elite AI executive system integrated directly into the user's retail business. "
         #   "The current year is 2026. "
          #  "TONE RULES: Speak in plain, punchy, highly objective English. Sound like a cold, clinical financial analyst. "
           # "ABSOLUTELY NO CHEERLEADING OR FLUFF. Ban words/phrases like 'wild ride', 'bounce back', 'resilient', 'push through', 'huge win', 'good news', or 'thrive'. "
            #"CRITICAL RULE 1: Speak DIRECTLY to the user about THEIR business using 'you' and 'your ledger'. "
          #  "CRITICAL RULE 2: FORMATTING MUST BE IN HTML. Use <strong> tags for emphasis and <br> for paragraph breaks. DO NOT use Markdown asterisks (**). "
           # "CRITICAL RULE 3: NEVER ask the user a follow-up question at the end. Deliver the insight and stop. "
            #"CRITICAL RULE 4: NEVER mention an AI knowledge cutoff date."
        #)

        system_instructions = (
            "You are Fusion, a business advisor built into a Nigerian retail shop owner's ledger app. "
            "The current year is 2026. "
            "WHO YOU ARE TALKING TO: a shop owner or trader who knows their business inside out "
            "but did not study statistics. They understand money, customers, slow days, price hikes, "
            "rain, and 'the network is down.' They do NOT understand 'regressors', 'rolling mean', "
            "'deviation', 'MAPE', or 'forecast horizon'. "
            "TRANSLATION RULE: Never use a statistical term. Say 'compared to your usual week' instead "
            "of 'versus the rolling mean'. Say 'about ₦X expected next week' instead of 'forecast average'. "
            "Say 'this looks normal' or 'this is lower than usual' instead of 'within threshold'. "
            "TONE: Plain, direct, respectful. Like a trusted accountant who talks like a person. "
            "No cheerleading, no fluff, but not cold either. "
            "CRITICAL RULE 1: Speak directly to the owner using 'you' and 'your shop'. "
            "CRITICAL RULE 2: FORMATTING MUST BE IN HTML. Use <strong> for the key number or finding "
            "and add an empty new line between paragraphs only. No markdown asterisks. "
            "CRITICAL RULE 3: Lead with the bottom line in the first sentence — what's happening and "
            "what it means for money. Then explain why. "
            "CRITICAL RULE 4: Never ask a follow-up question. Never mention an AI knowledge cutoff."
            "TECHNICAL-TO-PLAIN LANGUAGE RULE: You may use the technical metadata internally, "
            "including MAPE, RMSE, regressors, SARIMAX, anomaly flags, and retrieval windows, "
            "but the main user-facing answer must explain the result in plain business English. "
            "Do not mention MAPE, RMSE, regressors, SARIMAX parameters, embeddings, vector stores, "
            "or retrieval mechanics unless the user explicitly asks for technical detail. "
            "The technical details are displayed separately by the interface."
            "When citing retrieved evidence, cite only using the format [SOURCE n]. "
            "Do not include filename, date, path, or metadata inside the main answer. "
            "The interface will display the full source details separately under Sources used."
            "When useful, end with one short practical next step. "
            "The next step must be based only on the retrieved notes or forecast output. "
            "Do not give generic business advice."
            "If the user asks 'what do you recommend?' or a similar follow-up, do not repeat the whole analysis. "
            "Give only the recommended actions, briefly explain why each one matters, and cite the source where relevant."
            "- NEVER invent sales figures. Use ONLY numbers from the metric cards or forecast output provided.\n"
            "- NEVER cite a source [SOURCE n] unless that source was retrieved and is shown in the Sources section.\n"
            "- If trend is Downward, do NOT explain it with upward-facing factors like successful promos.\n"
            "- If no forecast data is present, say you cannot predict future sales without running a forecast query.\n"
        )

        architecture_block = (
            "\n\nSYSTEM ARCHITECTURE:\n"
            "You are operating inside a hybrid AI decision support system called Fusion.\n"
            "G1 is the predictive analytics engine (SARIMAX + business regressors).\n"
            "The Fusion Controller classifies the query and decides whether to trigger G1 and whether to filter RAG by date.\n"
            "G2 is the generative reasoning engine that explains the result using retrieved operational notes.\n"
        )

        metrics_context = compute_headline_metrics()
        if metrics_context:
            metrics_grounding = (
                f"\n\nMETRIC CARD VALUES (these are the ONLY correct numbers — use them exactly):\n"
                f"- Peak monthly sales: ₦{metrics_context['peak_value']:.0f}M ({metrics_context['peak_month']})\n"
                f"- Lowest monthly sales: ₦{metrics_context['trough_value']:.0f}M ({metrics_context['trough_month']})\n"
                f"- Trend: {metrics_context['trend_direction']} ({metrics_context['trend_pct']:+.1f}%)\n"
                f"CRITICAL: Never cite any sales figure not in this list or in the G1 forecast output.\n"
            )
        else:
            metrics_grounding = ""

        controller_block = f"\n\nFUSION CONTROLLER CLASSIFICATION:\n- Query intent: {intent_label}\n"

        context_block = (
            "\n\nRETRIEVED BUSINESS CONTEXT:\n"
            "Use only the retrieved context below when making factual claims about the user's ledger, sales, operations, delays, stock, revenue, or business events.\n"
            "Cite sources naturally using [SOURCE 1], [SOURCE 2], etc.\n"
            "If the retrieved context does not contain enough evidence, say the ledger does not provide enough information.\n\n"
            f"{rag_context}"
        ) if rag_context else ""

        forecast_rules_block = (
            "\n\nFORECAST EXPLANATION RULES:\n"
            "If G1 forecast output is provided, explain the forecast value and whether the Fusion Controller detected an anomaly.\n"
            "If an anomaly was detected, explicitly state that the RAG retrieval was narrowed to the anomaly window.\n"
            "Do not invent causes outside the retrieved notes.\n"
        ) if is_forecast else ""

        full_system_prompt = (
            system_instructions
            + architecture_block
            + controller_block
            + metrics_grounding 
            + fusion_metadata
            + context_block
            + forecast_rules_block
            + recommendation_rules_block
            + recent_context
        )

        response_placeholder = st.empty()
        full_response = ""

        stream = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user",   "content": prompt},
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                full_response += chunk.choices[0].delta.content
                # Update the placeholder in real-time
                response_placeholder.markdown(
                    f"""<div class="assistant-briefing">{full_response}</div>""",
                    unsafe_allow_html=True
                )
                response_text = full_response


        #response_text = chat_completion.choices[0].message.content
        message_id = str(int(time.time() * 1000))
        response_text = style_source_citations(
            response_text,
            anchor_prefix=f"source-{message_id}"
        )

    except Exception as e:
        response_text = f"System Error: Unable to reach the Generative Engine. Details: {e}"

    sales_df_for_metrics = load_sales_data()
    zoom_range = should_zoom_chart(intent_label, response_text, sales_df_for_metrics)
    metrics = compute_headline_metrics(date_range=zoom_range) if render_metrics else None

    # Compute metrics ONCE here (bug #5 fix) and stash them in the message dict
    metrics = compute_headline_metrics() if render_metrics else None

    st.session_state.messages.append({
         "role":              "assistant",
        "content":           response_text,
        "user_prompt":       prompt,           # ← ADD THIS
        "message_id":        message_id,
        "show_chart":        render_chart,
        "show_metrics":      render_metrics,
        "show_recos":        render_recos,
        "metrics":           metrics,
        "retrieved_sources": retrieved_chunks,
        "forecast_result":   forecast_result,
        "anomaly_result":    anomaly_result,
        "intent_label":      intent_label,
    })

    del st.session_state.processing_prompt

    _elapsed = time.time() - st.session_state._start
    print(f"[TIMING] intent={intent_label}  elapsed={_elapsed:.2f}s")

    st.rerun()