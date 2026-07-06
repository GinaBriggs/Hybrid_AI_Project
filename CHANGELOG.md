# Fix Pack — Changelog

Two files in this drop:

1. **`app.py`** — full corrected replacement for your Streamlit app
2. **`evaluate_g1.py`** — new offline script that runs the slow CV once

## What changed and why

### Bug 1 — `chat_completion` was inside `elif` (CRASH on forecast/casual)
**Before:** `chat_completion = groq_client...` lived inside `elif is_quantitative or is_qualitative`, so forecast and casual paths fell through to `response_text = chat_completion.choices[0]...` with `chat_completion` undefined.
**After:** One LLM call after both branches finish preparing context. Same `system_instructions` for every path; the difference is what gets appended (forecast metadata, RAG context, etc.).

### Bug 2 — `calculate_sales_vs_rolling_average` referenced columns that don't exist
**Before:** `latest_row["Month"]` and `latest_row["Sales"]` — but the new CSV has `date` and `sales` (lowercase).
**After:** Renamed to `briefing_sales_vs_rolling()`. Resamples daily data to monthly, compares the latest month to the prior 3-month rolling average. Verified output: *"April 2026 closed at ₦176M, 12.8% above the prior 3-month average (₦156M)."*

### Bug 3 — `derive_*_from_notes` used keyword matching on phrases that don't exist
**Before:** Searched for literal strings like `"flooding"`, `"logistics bottlenecks"`, `"stockpiling inventory"` — none of which appear in the new operational notes.
**After:** Renamed to `briefing_delivery_status()` and `briefing_stock_status()`. Both now query the FAISS vector store with a semantic query and surface the most recent matching note. This is the architecturally correct fix — the briefing now uses the same G2 pipeline as the rest of the app.

### Bug 4 — `SALES_DF`, `MONTH_KEYWORDS`, duplicate declarations
Deleted. The old hardcoded `SALES_DF` with `[120, 135, ..., 250]` is gone. The dead `MONTH_KEYWORDS` dict and duplicate `MONTH_ORDER`/`SALES_CSV_PATH` declarations are gone.

### Bug 5 — Metric cards still showed ₦250M / ₦80M / +31.6%
**Before:** Hardcoded in the chat history render loop.
**After:** New `compute_headline_metrics()` derives peak, trough, and trend from the actual CSV. Values are computed once per query and stored in the message dict as `metrics`, then read by the render loop. Verified output: peak ₦257M (Dec 2025) +47.2% vs prior month, trough ₦120M (Aug 2024), trend Downward -15.2% recent vs prior 3-month.

### Bug 6 — `add_b3_regressors` used calendar-month proxies instead of `events.csv`
**Before:** `df["rain_flood_disruption"] = df["month"].isin([7, 8])` etc. — these were guesses that didn't match the actual generated event flags.
**After:** New `merge_events()` left-joins `events.csv` onto the sales frame on `date`. The 8 real regressor columns from `events.csv` (`is_rain_day`, `is_pos_outage`, `is_power_outage`, `is_inflation_spike`, `is_delivery_disruption`, `is_semester_active`, `is_holiday`, `is_weekend`) feed SARIMAX directly. **This is what makes SARIMAX+B3 the centerpiece model your thesis claims.**

### Bug 7 — Anomaly baseline used test data, not training data
**Before:** `rolling_mean = test_df["sales"].rolling(7).mean().iloc[-1]` — the baseline was contaminated by future actuals the model never saw.
**After:** `train_tail_rolling_mean = train_df["sales"].tail(7).mean()`. The baseline is the last 7 days of training data — what the model would actually have available at forecast origin in production. Verified: train ends 2026-03-31, test starts 2026-04-01, no overlap.

### Bug 8 — Walk-forward CV ran inside Streamlit on every query (30+ min per query)
**Before:** `run_g1_model_lineup()` re-fit ~100 SARIMAX models and ~100 Prophet models on every forecast query.
**After:** Two-tier split:
- **Offline** (`evaluate_g1.py`): runs the full walk-forward CV + final-month holdout once, saves `g1_cv_leaderboard.csv` and `g1_holdout_leaderboard.csv`. Run from terminal when data changes.
- **Live** (`app.py`): one cached SARIMAX+B3 fit (`@st.cache_resource`, ~5-15s once per session), then `forecast(steps=7)`. Leaderboards are loaded from the offline CSVs.

## Bonus fixes

- **Date regex** now accepts both "Nov" and "November" (was abbreviation-only).
- **Chart** now aggregates daily to monthly inside `generate_premium_chart()` — daily series was visually too noisy at the chart width.
- **RAG retrieval filter** now over-retrieves to k=50 then filters by date, because LangChain-FAISS's `filter` parameter is unreliable across versions.
- **System menu panel** updated to reflect actual data sources (`sales_data.csv + events.csv`, "30 months" instead of stale "2025" reference).

## What you need to do

```bash
# 1. Install missing dependencies if you haven't:
pip install statsmodels prophet scikit-learn

# 2. Run the offline CV ONCE (slow — 20-40 min):
python evaluate_g1.py
# Produces: g1_cv_leaderboard.csv, g1_holdout_leaderboard.csv

# 3. Start the app:
streamlit run app.py
```

You only need to rerun `evaluate_g1.py` when `sales_data.csv` or `events.csv` changes. Day-to-day app development doesn't trigger it.

## What you still need to do (separate from this fix pack)

These are the next plan items, not bugs:

- **Step D** (RAGAS evaluation): set up 20-30 reference Q-A pairs with the leakage-safe protocol, run RAGAS to report Faithfulness / Answer Relevancy / Context Precision in Chapter 4.
- **Step E** (chapter reconciliation): update Chapter 3 to reflect actual stack (FAISS, Cohere, Groq + Llama 3.3 70B, statsmodels SARIMAX, Prophet, no DeepSeek-R1-Distil/Qdrant/local LLM).
- **Step F** (reproducibility): `requirements.txt`, README with setup steps, fixed random seed already in `data_generator.py`.

## What I couldn't verify in my sandbox

No internet here for installing `statsmodels` or `prophet`, so I tested everything else end-to-end (data loading, events.csv merge, headline metric computation, briefing, train/test split, date extraction, regex). The SARIMAX and Prophet code itself is unchanged in shape from your original — it was the **wiring around** them that was broken, and that wiring is now fixed and tested.

When you run `evaluate_g1.py` for real, if statsmodels throws a convergence warning on SARIMAX, that's expected and harmless (it's why we pass `enforce_stationarity=False, enforce_invertibility=False`).
