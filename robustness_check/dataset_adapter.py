# robustness_check/dataset_adapter.py (CORRECTED)

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def adapt_favorita_to_fusion_schema(
    favorita_csv_path,
    holidays_csv_path=None,
    store_id=1,
    output_dir=".",
    window_days=912
):
    """
    Converts Corporación Favorita raw data to FUSION schema.
    
    Args:
        favorita_csv_path: Path to train.csv
        holidays_csv_path: Path to holidays_events.csv (optional)
        store_id: Which store to extract (1-54)
        output_dir: Where to save sales_data.csv and events.csv
        window_days: How many days to keep (default 912 = ~30 months)
    
    Returns:
        (sales_df, events_df) tuple
    """
    
    print(f"Loading Favorita data from {favorita_csv_path}...")
    df = pd.read_csv(favorita_csv_path)
    
    print(f"Columns: {df.columns.tolist()}")
    
    # Filter to single store
    df = df[df['store_nbr'] == store_id].copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Aggregate to daily sales (sum across all product families for this store)
    daily = df.groupby('date')[['sales', 'onpromotion']].agg({
        'sales': 'sum',
        'onpromotion': 'max'  # 1 if ANY product family on promo that day
    }).reset_index()
    
    # Keep last N days
    if len(daily) > window_days:
        daily = daily.iloc[-window_days:].reset_index(drop=True)
    
    print(f"Extracted {len(daily)} days for store {store_id} ({daily['date'].min()} to {daily['date'].max()})")
    
    # ==========================================
    # SALES DATA (sales_data.csv)
    # ==========================================
    sales_data = daily[['date', 'sales']].copy()
    sales_data.to_csv(f"{output_dir}/sales_data_favorita.csv", index=False)
    print(f"✓ Wrote {len(sales_data)} rows to sales_data_favorita.csv")
    
    # ==========================================
    # EVENTS DATA (events.csv)
    # Map Favorita flags to your 8 regressors
    # ==========================================
    
    events = daily[['date']].copy()
    
    # 1. is_rain_day: Not in Favorita, set to 0
    events['is_rain_day'] = 0
    
    # 2. is_pos_outage: Not in Favorita, set to 0
    events['is_pos_outage'] = 0
    
    # 3. is_power_outage: Not in Favorita, set to 0
    events['is_power_outage'] = 0
    
    # 4. is_inflation_spike: Not in Favorita, set to 0
    events['is_inflation_spike'] = 0
    
    # 5. is_delivery_disruption: Not in Favorita, set to 0
    events['is_delivery_disruption'] = 0
    
    # 6. is_semester_active: Not in Favorita, set to 0
    events['is_semester_active'] = 0
    
    # 7. is_holiday: Try to load from holidays_events.csv if provided
    if holidays_csv_path and os.path.exists(holidays_csv_path):
        print(f"Loading holidays from {holidays_csv_path}...")
        holidays_df = pd.read_csv(holidays_csv_path)
        # holidays_df has columns: date, type (e.g., 'Holiday', 'Event', 'Transfer'), description
        # Keep only actual holidays (type == 'Holiday')
        holiday_dates = pd.to_datetime(
            holidays_df[holidays_df['type'] == 'Holiday']['date'].unique()
        )
        events['is_holiday'] = events['date'].isin(holiday_dates).astype(int)
        print(f"  Found {len(holiday_dates)} holiday dates")
    else:
        print("  No holidays_events.csv provided; setting is_holiday to 0")
        events['is_holiday'] = 0
    
    # 8. is_weekend: Compute from date
    events['is_weekend'] = events['date'].dt.dayofweek.isin([5, 6]).astype(int)
    
    # Reorder columns
    events = events[[
        'date',
        'is_rain_day',
        'is_pos_outage',
        'is_power_outage',
        'is_inflation_spike',
        'is_delivery_disruption',
        'is_semester_active',
        'is_holiday',
        'is_weekend',
    ]]
    
    events.to_csv(f"{output_dir}/events_favorita.csv", index=False)
    print(f"✓ Wrote {len(events)} rows to events_favorita.csv")
    print(f"  - is_holiday: {events['is_holiday'].sum()} days")
    print(f"  - is_weekend: {events['is_weekend'].sum()} days")
    print(f"  - Other regressors: all zeros (not in Favorita dataset)")
    
    return sales_data, events


def adapt_rossmann_to_fusion_schema(
    rossmann_sales_path,
    store_id=1,
    output_dir=".",
    window_days=912
):
    """
    Converts Rossmann Store Sales to FUSION schema.
    """
    
    print(f"Loading Rossmann data from {rossmann_sales_path}...")
    df = pd.read_csv(rossmann_sales_path)
    
    # Filter to single store
    df = df[df['Store'] == store_id].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Aggregate to daily sales
    daily = df.groupby('Date')['Sales'].sum().reset_index()
    daily.columns = ['date', 'sales']
    
    # Keep last N days
    if len(daily) > window_days:
        daily = daily.iloc[-window_days:].reset_index(drop=True)
    
    print(f"Extracted {len(daily)} days for store {store_id} ({daily['date'].min()} to {daily['date'].max()})")
    
    # ==========================================
    # SALES DATA
    # ==========================================
    sales_data = daily[['date', 'sales']].copy()
    sales_data.to_csv(f"{output_dir}/sales_data_rossmann.csv", index=False)
    print(f"✓ Wrote {len(sales_data)} rows to sales_data_rossmann.csv")
    
    # ==========================================
    # EVENTS DATA
    # ==========================================
    
    events = daily[['date']].copy()
    
    # 1–5: Not in Rossmann, set to 0
    events['is_rain_day'] = 0
    events['is_pos_outage'] = 0
    events['is_power_outage'] = 0
    events['is_inflation_spike'] = 0
    events['is_delivery_disruption'] = 0
    
    # 6. is_semester_active: Not in Rossmann, set to 0
    events['is_semester_active'] = 0
    
    # 7. is_holiday: Rossmann has StateHoliday flag
    df_holiday = df[['Date', 'StateHoliday']].copy()
    df_holiday['Date'] = pd.to_datetime(df_holiday['Date'])
    df_holiday['is_holiday'] = (df_holiday['StateHoliday'] != '0').astype(int)
    df_holiday = df_holiday.groupby('Date')['is_holiday'].max().reset_index()
    df_holiday.columns = ['date', 'is_holiday']
    
    events = events.merge(df_holiday, on='date', how='left')
    events['is_holiday'] = events['is_holiday'].fillna(0).astype(int)
    
    # 8. is_weekend
    events['is_weekend'] = events['date'].dt.dayofweek.isin([5, 6]).astype(int)
    
    # Reorder
    events = events[[
        'date',
        'is_rain_day',
        'is_pos_outage',
        'is_power_outage',
        'is_inflation_spike',
        'is_delivery_disruption',
        'is_semester_active',
        'is_holiday',
        'is_weekend',
    ]]
    
    events.to_csv(f"{output_dir}/events_rossmann.csv", index=False)
    print(f"✓ Wrote {len(events)} rows to events_rossmann.csv")
    print(f"  - is_holiday: {events['is_holiday'].sum()} days")
    print(f"  - is_weekend: {events['is_weekend'].sum()} days")
    
    return sales_data, events


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python dataset_adapter.py <favorita|rossmann> <path_to_csv> [store_id] [output_dir] [--holidays HOLIDAYS_CSV]")
        sys.exit(1)
    
    dataset = sys.argv[1].lower()
    csv_path = sys.argv[2]
    store_id = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    output_dir = sys.argv[4] if len(sys.argv) > 4 else "."
    
    if dataset == "favorita":
        # Check for --holidays flag
        holidays_path = None
        if "--holidays" in sys.argv:
            holidays_idx = sys.argv.index("--holidays")
            if holidays_idx + 1 < len(sys.argv):
                holidays_path = sys.argv[holidays_idx + 1]
        
        adapt_favorita_to_fusion_schema(csv_path, holidays_path, store_id, output_dir)
    elif dataset == "rossmann":
        adapt_rossmann_to_fusion_schema(csv_path, store_id, output_dir)
    else:
        print(f"Unknown dataset: {dataset}")
        sys.exit(1)