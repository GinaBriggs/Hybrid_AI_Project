"""
evaluate_g1.py
==============
Runs the G1 model lineup ONCE, offline, and saves leaderboards to CSV.

Why offline: walk-forward CV refits SARIMAX + Prophet ~100 times. That's
20-40 minutes of compute. You do not want this happening inside Streamlit
on every user query.

Run this from the terminal whenever sales_data.csv or events.csv changes:

    python evaluate_g1.py

Outputs:
    g1_cv_leaderboard.csv       - walk-forward cross-validation results
    g1_holdout_leaderboard.csv  - final-month holdout results

The Streamlit app reads these CSVs at startup. The live single-shot
SARIMAX forecast is still computed inside the app (one fit, ~5-15s,
cached via @st.cache_resource).
"""
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


SALES_CSV_PATH  = "sales_data.csv"
EVENTS_CSV_PATH = "events.csv"

# Regressors used by SARIMAX + Prophet. These are the actual columns
# from events.csv — NOT calendar-month proxies.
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

HORIZON            = 7
INITIAL_TRAIN_DAYS = 180
STEP_SIZE          = 7
HOLDOUT_DAYS       = 30


# ============================================================
# Data loading
# ============================================================
def load_sales_and_events():
    sales  = pd.read_csv(SALES_CSV_PATH)
    events = pd.read_csv(EVENTS_CSV_PATH)

    sales["date"]  = pd.to_datetime(sales["date"])
    events["date"] = pd.to_datetime(events["date"])

    df = sales.merge(events, on="date", how="left")

    # Belt-and-braces: any missing regressor flags default to 0
    for col in REGRESSOR_COLS:
        if col not in df.columns:
            raise ValueError(f"events.csv is missing regressor column: {col}")
        df[col] = df[col].fillna(0).astype(int)

    df = df.sort_values("date").reset_index(drop=True)
    return df


# ============================================================
# Metric helper
# ============================================================
def evaluate_forecast(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    mask = y_true != 0
    if mask.sum() == 0:
        mape = None
    else:
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

    return {
        "MAE":  round(float(mae), 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2) if mape is not None else None,
    }


# ============================================================
# Individual forecasters
# ============================================================
def forecast_naive_7day(train_df, horizon):
    return np.repeat(train_df["sales"].tail(7).mean(), horizon)


def forecast_sarima(train_df, horizon):
    model = SARIMAX(
        train_df["sales"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    return np.asarray(fitted.forecast(steps=horizon))


def forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon):
    model = SARIMAX(
        train_df["sales"],
        exog=train_df[regressor_cols],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    return np.asarray(fitted.forecast(steps=horizon, exog=test_df[regressor_cols]))


def forecast_prophet(train_df, test_df, regressor_cols, horizon):
    prophet_train = train_df.rename(columns={"date": "ds", "sales": "y"})
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
    )
    for col in regressor_cols:
        model.add_regressor(col)
    model.fit(prophet_train[["ds", "y"] + regressor_cols])

    future = test_df.rename(columns={"date": "ds"})
    forecast = model.predict(future[["ds"] + regressor_cols])
    return np.asarray(forecast["yhat"].head(horizon))


# ============================================================
# Walk-forward CV
# ============================================================
def walk_forward_cv(df, regressor_cols, horizon, initial_train_days, step_size, holdout_days):
    cv_df = df.iloc[:-holdout_days].copy()

    accum = {
        "Naive 7-day Rolling Mean": {"actuals": [], "predictions": []},
        "SARIMA":                   {"actuals": [], "predictions": []},
        "SARIMAX + B3 Regressors":  {"actuals": [], "predictions": []},
        "Prophet":                  {"actuals": [], "predictions": []},
    }

    start = initial_train_days
    iteration = 0
    total = (len(cv_df) - initial_train_days) // step_size

    while start + horizon <= len(cv_df):
        iteration += 1
        train_df = cv_df.iloc[:start].copy()
        test_df  = cv_df.iloc[start:start + horizon].copy()
        y_true   = test_df["sales"].values

        print(f"  CV iteration {iteration}/{total}  (train days = {start})")

        for name, fn in [
            ("Naive 7-day Rolling Mean", lambda: forecast_naive_7day(train_df, horizon)),
            ("SARIMA",                   lambda: forecast_sarima(train_df, horizon)),
            ("SARIMAX + B3 Regressors",  lambda: forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon)),
            ("Prophet",                  lambda: forecast_prophet(train_df, test_df, regressor_cols, horizon)),
        ]:
            try:
                y_pred = fn()
                accum[name]["actuals"].extend(y_true)
                accum[name]["predictions"].extend(y_pred)
            except Exception as e:
                print(f"    {name} failed at iteration {iteration}: {e}")

        start += step_size

    rows = []
    for name, vals in accum.items():
        if not vals["actuals"]:
            continue
        m = evaluate_forecast(vals["actuals"], vals["predictions"])
        rows.append({"model": name, **m})

    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


# ============================================================
# Final-month holdout
# ============================================================
def final_month_holdout(df, regressor_cols, horizon, holdout_days):
    train_df   = df.iloc[:-holdout_days].copy()
    holdout_df = df.iloc[-holdout_days:].copy()
    test_df    = holdout_df.iloc[:horizon].copy()
    y_true     = test_df["sales"].values

    preds = {
        "Naive 7-day Rolling Mean": forecast_naive_7day(train_df, horizon),
        "SARIMA":                   forecast_sarima(train_df, horizon),
        "SARIMAX + B3 Regressors":  forecast_sarimax_b3(train_df, test_df, regressor_cols, horizon),
        "Prophet":                  forecast_prophet(train_df, test_df, regressor_cols, horizon),
    }

    rows = []
    for name, p in preds.items():
        m = evaluate_forecast(y_true, p)
        rows.append({"model": name, **m})

    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


# ============================================================
# Main
# ============================================================
def main():
    print("Loading sales + events...")
    df = load_sales_and_events()
    print(f"  {len(df)} rows from {df['date'].min().date()} to {df['date'].max().date()}\n")

    print("Running walk-forward cross-validation (this is the slow part)...")
    cv_leaderboard = walk_forward_cv(
        df, REGRESSOR_COLS, HORIZON, INITIAL_TRAIN_DAYS, STEP_SIZE, HOLDOUT_DAYS
    )
    cv_path = "g1_cv_leaderboard.csv"
    cv_leaderboard.to_csv(cv_path, index=False)
    print(f"\nCV leaderboard saved to {cv_path}\n")
    print(cv_leaderboard.to_string(index=False))

    print("\nRunning final-month holdout...")
    holdout_leaderboard = final_month_holdout(df, REGRESSOR_COLS, HORIZON, HOLDOUT_DAYS)
    holdout_path = "g1_holdout_leaderboard.csv"
    holdout_leaderboard.to_csv(holdout_path, index=False)
    print(f"\nHoldout leaderboard saved to {holdout_path}\n")
    print(holdout_leaderboard.to_string(index=False))


if __name__ == "__main__":
    main()
