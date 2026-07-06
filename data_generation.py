"""
data_generator.py
=================
Synthetic data generator for the FUSION Hybrid AI Decision Support System.

Generates three tightly-coupled artefacts that together populate the G1
(predictive) and G2 (generative) layers of the architecture:

    data/events.csv            - Daily exogenous regressor flags.
                                 Consumed by SARIMAX as regressors and by the
                                 RAG retrieval layer as date-anchored metadata.

    data/sales_data.csv        - Daily revenue series (Naira). Drives the
                                 G1 forecast models and the Streamlit chart.

    data/Operational_Notes.txt - Dated unstructured staff/owner notes that
                                 G2 retrieves via the FAISS vector store.

Parameter choices are traceable to the 30-respondent SME validation survey
(see SURVEY_PARAMETERS below). The cause proportions match the survey's
multi-select response distribution so that what G2 retrieves matches what
G1 measures.

Run:
    python data_generator.py

Reproducibility: seeded with SEED=42. Identical re-runs produce identical files.
"""

import os
import random
from datetime import date, timedelta
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
SEED = 42
START_DATE = date(2023, 11, 1)   # 30 months ending Apr 30, 2026
END_DATE   = date(2026, 4, 30)
OUTPUT_DIR = "data"

# Baseline revenue level (Naira). Tuned so monthly revenue lands near the
# ₦150M range the original chart implied for a Lagos consumer-retail SME.
BASELINE_DAILY_SALES = 50_000

# ============================================================
# SURVEY_PARAMETERS
# ------------------------------------------------------------
# Direct mapping from survey findings to model parameters. Every choice in
# this block has a citation in the survey free-text or Likert distribution.
# ============================================================

# Q3 "What are the top reasons for sudden bad sales days?" (multi-select, n=30)
#   Inflation/price hikes : 17 respondents (56.7%)
#   Heavy rain / flooding : 13 respondents (43.3%)
#   Delivery breakdown    :  9 respondents (30.0%)
#   POS / bank failure    :  6 respondents (20.0%)
#   Power grid collapse   :  4 respondents (13.3%)
# Total selections = 49. Normalised to share-of-bad-days:
CAUSE_SHARE = {
    "inflation": 17 / 49,   # 0.347
    "rain":      13 / 49,   # 0.265
    "delivery":   9 / 49,   # 0.184
    "pos":        6 / 49,   # 0.122
    "power":      4 / 49,   # 0.082
}

# Free-text feedback that shaped the curve shape:
#   "the curve would be smoother... daily revenue is [not actually] unpredictable"
#       -> NOISE_CV reduced from a typical 15-20% to 6%.
#   "There are a lot more bad days than you would think and the December
#    spike isn't as high as shown on the graph"
#       -> BAD_DAY_RATE raised; DECEMBER_FACTOR lowered from ~2.1x to ~1.45x.
#   "Less random bad days, bad days aren't as frequent in a well organised
#    business, and even when bad days occur, businesses with good structure
#    don't dwell long on it."
#       -> Bad days resolve within 1-3 days, not week-long collapses.
#   "Sales decline start of year due to exam preparations"
#   "Increases a bit around Feb ending march due to new semester resumption"
#   "Declines during school break July-August"
#   "Picks up a bit during September"
#       -> SEASONAL_FACTORS reflect Nigerian academic calendar.
NOISE_CV          = 0.06          # 6% lognormal noise
BAD_DAY_RATE      = 0.18          # ~18% of days have at least one disruption
DECEMBER_FACTOR   = 1.45          # not 2.1x

# Monthly seasonal multipliers (1.0 = annual mean). Calibrated to survey
# free-text + Nigerian retail context.
SEASONAL_FACTORS = {
    1:  0.85,   # Jan - school fees, post-Dec slump, exam prep
    2:  0.90,   # Feb - semester resumption beginning
    3:  1.00,   # Mar - semester in full swing
    4:  1.05,   # Apr - Easter uplift
    5:  1.00,
    6:  0.95,
    7:  0.80,   # Jul - school break + rainy season
    8:  0.80,   # Aug - continued break
    9:  1.00,   # Sep - new semester pickup
    10: 1.05,
    11: 1.10,   # Nov - pre-festive ramp
    12: DECEMBER_FACTOR,
}

# Day-of-week multipliers. Saturday dominates Nigerian retail; Sunday softer.
DOW_FACTORS = {0: 0.95, 1: 0.92, 2: 0.95, 3: 1.00, 4: 1.10, 5: 1.25, 6: 0.83}

# Event-day sales multipliers (how much each disruption depresses revenue).
# Ranges chosen so SARIMAX coefficients land in interpretable territory.
EVENT_IMPACT = {
    "rain":      (0.65, 0.80),
    "pos":       (0.55, 0.70),
    "power":     (0.70, 0.85),
    "inflation": (0.85, 0.92),   # smaller per-day but sustained
    "delivery":  (0.75, 0.85),
}

# Nigerian public holidays in the window. Approximated for moveable feasts.
HOLIDAYS = {
    # 2023
    date(2023, 12, 25), date(2023, 12, 26),
    # 2024
    date(2024, 1, 1),  date(2024, 3, 29),  date(2024, 4, 1),
    date(2024, 4, 10), date(2024, 5, 1),   date(2024, 6, 12),
    date(2024, 6, 17), date(2024, 10, 1),  date(2024, 12, 25),
    date(2024, 12, 26),
    # 2025
    date(2025, 1, 1),  date(2025, 3, 31),  date(2025, 4, 18),
    date(2025, 4, 21), date(2025, 5, 1),   date(2025, 6, 6),
    date(2025, 6, 12), date(2025, 10, 1),  date(2025, 12, 25),
    date(2025, 12, 26),
    # 2026
    date(2026, 1, 1),  date(2026, 3, 20),  date(2026, 4, 3),
    date(2026, 4, 6),
}


# ============================================================
# HELPERS
# ============================================================
def daterange(start: date, end: date):
    n = (end - start).days + 1
    return [start + timedelta(days=i) for i in range(n)]


def is_semester_active(d: date) -> int:
    """Nigerian university semester: active Sep-Jan and Mar-Jul; off in Feb & Aug."""
    return 0 if d.month in (2, 8) else 1


def is_rainy_season(d: date) -> bool:
    """Lagos rainy season: roughly mid-April through October."""
    if d.month in (5, 6, 7, 8, 9):
        return True
    if d.month == 4 and d.day >= 15:
        return True
    if d.month == 10 and d.day <= 31:
        return True
    return False


# ============================================================
# 1. GENERATE EVENTS.CSV
# ------------------------------------------------------------
# Strategy: draw disruption days per cause so that totals match the
# survey-derived CAUSE_SHARE proportions. Rain is concentrated in the
# wet season; inflation is sustained in episodes; others are random.
# ============================================================
def generate_events(dates):
    random.seed(SEED)
    np.random.seed(SEED)

    n_days = len(dates)
    target_bad_days = int(n_days * BAD_DAY_RATE)   # ~164 days over 30 months
    target_by_cause = {c: int(round(target_bad_days * s)) for c, s in CAUSE_SHARE.items()}

    flags = {
        "is_rain_day":             [0] * n_days,
        "is_pos_outage":           [0] * n_days,
        "is_power_outage":         [0] * n_days,
        "is_inflation_spike":      [0] * n_days,
        "is_delivery_disruption":  [0] * n_days,
    }

    # --- Rain: concentrated in rainy season ---
    rainy_indices = [i for i, d in enumerate(dates) if is_rainy_season(d)]
    chosen = random.sample(rainy_indices, min(target_by_cause["rain"], len(rainy_indices)))
    for i in chosen:
        flags["is_rain_day"][i] = 1

    # --- Inflation: sustained episodes of 5-12 consecutive days ---
    inflation_days_target = target_by_cause["inflation"]
    episodes = []
    while sum(episodes) < inflation_days_target:
        episodes.append(random.randint(5, 12))
    # Place each episode randomly without overlap
    placed = 0
    attempts = 0
    placed_intervals = []
    for length in episodes:
        attempts = 0
        while attempts < 100:
            start = random.randint(0, n_days - length - 1)
            if not any(start < e + 7 and start + length + 7 > s for s, e in placed_intervals):
                for j in range(start, start + length):
                    flags["is_inflation_spike"][j] = 1
                placed_intervals.append((start, start + length))
                placed += length
                break
            attempts += 1

    # --- Delivery disruptions: somewhat correlated with rain ---
    delivery_target = target_by_cause["delivery"]
    # 40% of delivery disruptions happen on rain days, 60% random
    on_rain_count = int(delivery_target * 0.4)
    rain_day_indices = [i for i, f in enumerate(flags["is_rain_day"]) if f == 1]
    if rain_day_indices:
        for i in random.sample(rain_day_indices, min(on_rain_count, len(rain_day_indices))):
            flags["is_delivery_disruption"][i] = 1
    remaining = delivery_target - sum(flags["is_delivery_disruption"])
    available = [i for i, f in enumerate(flags["is_delivery_disruption"]) if f == 0]
    for i in random.sample(available, min(remaining, len(available))):
        flags["is_delivery_disruption"][i] = 1

    # --- POS outages: random ---
    pos_target = target_by_cause["pos"]
    available = list(range(n_days))
    for i in random.sample(available, min(pos_target, len(available))):
        flags["is_pos_outage"][i] = 1

    # --- Power outages: random, slight clustering near rain ---
    power_target = target_by_cause["power"]
    near_rain = [i for i, d in enumerate(dates)
                 if i > 0 and flags["is_rain_day"][i - 1] == 1 and flags["is_power_outage"][i] == 0]
    on_rain_power = int(power_target * 0.5)
    for i in random.sample(near_rain, min(on_rain_power, len(near_rain))):
        flags["is_power_outage"][i] = 1
    remaining = power_target - sum(flags["is_power_outage"])
    available = [i for i, f in enumerate(flags["is_power_outage"]) if f == 0]
    for i in random.sample(available, min(remaining, len(available))):
        flags["is_power_outage"][i] = 1

    # --- Static flags ---
    flags["is_semester_active"] = [is_semester_active(d) for d in dates]
    flags["is_holiday"]         = [1 if d in HOLIDAYS else 0 for d in dates]
    flags["is_weekend"]         = [1 if d.weekday() >= 5 else 0 for d in dates]

    df = pd.DataFrame({"date": [d.isoformat() for d in dates], **flags})
    return df


# ============================================================
# 2. GENERATE SALES_DATA.CSV
# ------------------------------------------------------------
# sales[t] = BASELINE * trend[t] * seasonal[t] * dow[t] * event_mult[t] * noise[t]
# event_mult is the product of all active disruption multipliers, sampled
# within the survey-calibrated ranges in EVENT_IMPACT.
# ============================================================
def generate_sales(dates, events_df):
    random.seed(SEED + 1)
    np.random.seed(SEED + 1)

    n_days = len(dates)
    sales = np.zeros(n_days)

    # Slow upward trend: ~6% annual growth
    annual_growth = 0.06
    days_per_year = 365.25
    trend = np.array([(1 + annual_growth) ** (i / days_per_year) for i in range(n_days)])

    for i, d in enumerate(dates):
        s = BASELINE_DAILY_SALES
        s *= trend[i]
        s *= SEASONAL_FACTORS[d.month]
        s *= DOW_FACTORS[d.weekday()]

        # Holiday lift the day before (festive shopping) but mild dip on the day
        if d in HOLIDAYS:
            s *= 0.90 if d.weekday() < 5 else 1.05  # weekday holiday = closed-ish
        if (d + timedelta(days=1)) in HOLIDAYS:
            s *= 1.12  # pre-holiday lift

        # Event multipliers
        if events_df.iloc[i]["is_rain_day"]:
            s *= np.random.uniform(*EVENT_IMPACT["rain"])
        if events_df.iloc[i]["is_pos_outage"]:
            s *= np.random.uniform(*EVENT_IMPACT["pos"])
        if events_df.iloc[i]["is_power_outage"]:
            s *= np.random.uniform(*EVENT_IMPACT["power"])
        if events_df.iloc[i]["is_inflation_spike"]:
            s *= np.random.uniform(*EVENT_IMPACT["inflation"])
        if events_df.iloc[i]["is_delivery_disruption"]:
            s *= np.random.uniform(*EVENT_IMPACT["delivery"])

        # Lognormal noise (smoother than the original implementation)
        s *= np.random.lognormal(mean=0, sigma=NOISE_CV)

        sales[i] = round(s, 0)

    df = pd.DataFrame({
        "date":  [d.isoformat() for d in dates],
        "sales": sales.astype(int),
    })
    return df


# ============================================================
# 3. GENERATE OPERATIONAL_NOTES.TXT
# ------------------------------------------------------------
# Notes are anchored to event dates so G2 retrieval finds evidence that
# matches what G1 measures. Templates are varied per cause to give the
# vector store useful semantic diversity.
# ============================================================
NOTE_TEMPLATES = {
    "inflation": [
        "{date}: Supplier raised wholesale prices on {category} again. Customers buying smaller quantities and skipping non-essentials. Margins squeezed.",
        "{date}: Second price increase this month from our {category} distributor. Had to revise shelf prices up by {pct}%. Foot traffic noticeably down.",
        "{date}: Inflation pressure visible in basket sizes today. Average ticket {pct}% smaller than last week despite same customer count.",
        "{date}: Customers complaining about prices all afternoon. A few walked out without buying. Considering absorbing some cost on {category} or stocking cheaper alternatives.",
        "{date}: Distributor emailed new price list. Up {pct}% on most lines. Third hike this quarter.",
        "{date}: Sales volume down even though weekend promo on {category} ran as planned. Pricing pressure is the obvious culprit.",
        "{date}: Switched the {category} brand we stock to a cheaper alternative. Customers asked about the change but most accepted it.",
        "{date}: Tried to negotiate longer credit terms with the {category} supplier to manage cash flow under current pricing. They declined.",
        "{date}: Removed {category} premium SKU from the shelf — moving too slowly at current price point.",
        "{date}: Customer told me at the till today that they now shop at three different places for the same basket. Inflation is restructuring buying behaviour.",
        "{date}: Margin on {category} now thinner than two months ago even after the shelf price increase. Supplier pass-through is faster than ours.",
        "{date}: Posted a notice at the entrance explaining the new prices on {category}. Reduces argument at the till.",
    ],
    "rain": [
        "{date}: Heavy downpour from morning. Foot traffic almost non-existent before 2pm. Few walk-ins after that.",
        "{date}: Flooding on the access road. Customers from the estate couldn't reach us. Delivery rider also stuck for {hours} hours.",
        "{date}: Rained the entire trading day. Quiet shop. Used the downtime to reorganise the {area}.",
        "{date}: Storm warning kept most shoppers home. Only regulars came through.",
        "{date}: Rain plus traffic on Third Mainland meant the morning was dead. Picked up slightly after {hour_pm}pm when it cleared.",
        "{date}: Roof leak above the {area} during the storm. Mopped up but lost some stock to water damage.",
        "{date}: Heavy rain again. Sent the casuals home early — not enough trade to justify the wages.",
        "{date}: Customer parking flooded by mid-morning. Had to direct drop-offs to the side street.",
        "{date}: Rain meant the bulk delivery van couldn't reverse into the loading bay. Goods stayed on the kerb for {hours} hours.",
        "{date}: Wet floor outside the entrance. Put down the matting and a warning sign. Footfall still very low.",
    ],
    "delivery": [
        "{date}: Restock truck delayed - driver reported breakdown near {location}. Three SKUs sold out by midday.",
        "{date}: Logistics partner cancelled today's delivery. Will receive tomorrow. {category} shelves are bare.",
        "{date}: Truck arrived {hours} hours late. Lost lunchtime customers who came looking for items not yet on shelves.",
        "{date}: Supplier delivery disruption - they cited fuel queues. Inventory gap on several fast-moving {category} lines.",
        "{date}: Delivery missed the cut-off. Had to apologise to two corporate customers who came to collect bulk {category} orders.",
        "{date}: Wholesaler's truck stuck at a checkpoint in {location}. Goods arrived after closing — had to receive after hours.",
        "{date}: Driver took a wrong turn around {location} and arrived {hours} hours behind schedule. Affected the lunch trade.",
        "{date}: Cold-chain delivery delayed in transit. Some {category} items had to be discarded on arrival.",
        "{date}: Distributor short-shipped {category}. Only got half the order. Manager promised the rest by Wednesday.",
        "{date}: Logistics issue meant we ran out of {category} by 11am. Customers walked out empty-handed.",
    ],
    "pos": [
        "{date}: POS terminals down most of the afternoon. Bank said network issue on their end. Cash-only mode lost us several large baskets.",
        "{date}: Card payments failing intermittently from around {hour_am}am. Customers without cash walked away.",
        "{date}: Bank network outage. Had to turn customers away who only carried cards. Frustrating day.",
        "{date}: POS rejected transactions for about {hours} hours. Switched to transfer-only but several customers couldn't or wouldn't.",
        "{date}: Called the bank's support line three times about the terminal. No useful answer. Lost the lunch peak.",
        "{date}: One POS terminal failed completely. Routing all sales through the single working one — queues built up fast.",
        "{date}: Transfer payments still working but customers don't trust them. Several insisted on coming back later with cash.",
    ],
    "power": [
        "{date}: Public power off all day. Generator running but we throttled the AC and chillers to save fuel. Few customers stayed long.",
        "{date}: Grid collapse mid-morning. Diesel generator on but the cost of running it all day hurts the day's margin.",
        "{date}: No light from the grid since yesterday evening. Cold chain at risk - shifted some perishables to the smaller backup freezer.",
        "{date}: Power out and generator developed a fault around {hour_pm}pm. Closed an hour early.",
        "{date}: Diesel cost for the day was significant — running on generator from {hour_am}am to close.",
        "{date}: Inverter battery didn't last as long as it should have. Likely needs replacement soon.",
    ],
    "good_day": [
        "{date}: Strong Saturday. Promo on {category} moved well. Closed with full register.",
        "{date}: End-of-month payday rush. Lines at the till from {hour_evening}pm onwards.",
        "{date}: New supplier arrangement for {category} came through. Better margins and fresher stock.",
        "{date}: Festive shopping kicking in early this year. {category} hampers selling fast.",
        "{date}: Hired a new floor assistant for the {area}. Should help with weekend coverage.",
        "{date}: Stocktake completed. Inventory variance minimal compared to last quarter.",
        "{date}: Re-arranged the front display - {category} now visible from entrance. Footfall pattern looks better.",
        "{date}: Loyalty card programme update — {count} sign-ups before noon today.",
        "{date}: Bulk corporate order for {category} dispatched on time. Customer pleased.",
        "{date}: Tested a new SKU in {category}. Sold {count} units by close — worth keeping on the shelf.",
        "{date}: Renegotiated the lease with the landlord for the {area}. Slight increase but secured for another two years.",
        "{date}: Staff training session on customer service this morning. Casuals participated well.",
        "{date}: Repaired the {area} flooring tiles that had been cracked since the rains. Cleaner look.",
        "{date}: Pre-festive stock arrived ahead of schedule. {category} now fully stocked for the season.",
        "{date}: Met with a potential new supplier for {category}. Pricing is competitive — will sample next month.",
        "{date}: Quiet weekday. Used the afternoon to clean the chillers and rotate stock by expiry date.",
    ],
}

# Fill-in pools for parameterised template slots
SLOT_VALUES = {
    "category": ["rice", "cooking oil", "detergent", "soft drinks", "snacks", "dairy",
                 "frozen goods", "personal care", "household cleaning", "baby products",
                 "bread", "noodles", "biscuits"],
    "pct":      ["6", "8", "10", "12", "15"],
    "hours":        ["two", "three", "four", "five"],
    "hour_am":      ["9", "10", "11"],
    "hour_pm":      ["1", "2", "3", "4"],
    "hour_evening": ["5", "6", "7"],
    "area":     ["back stockroom", "front display", "chiller aisle", "loading bay",
                 "till area", "back office"],
    "location": ["Berger", "Mile 2", "Apapa", "Oshodi", "Ikorodu road", "Lagos-Ibadan expressway"],
    "count":    ["eight", "twelve", "fifteen", "twenty", "twenty-five"],
}


def fill_template(template: str, rng: random.Random) -> str:
    """Substitute named slots {category}, {pct}, etc., with random pool values."""
    out = template
    for slot, values in SLOT_VALUES.items():
        token = "{" + slot + "}"
        while token in out:
            out = out.replace(token, rng.choice(values), 1)
    return out


def generate_notes(dates, events_df, sales_df):
    rng = random.Random(SEED + 2)

    notes = []

    # One note per ~5 event-days, spread across causes
    cause_columns = {
        "rain":      "is_rain_day",
        "inflation": "is_inflation_spike",
        "delivery":  "is_delivery_disruption",
        "pos":       "is_pos_outage",
        "power":     "is_power_outage",
    }

    for cause, col in cause_columns.items():
        event_indices = events_df.index[events_df[col] == 1].tolist()
        # For inflation episodes, only write notes on a subset of days (to avoid
        # repetitive consecutive entries). Other causes get a note ~70% of the time.
        if cause == "inflation":
            sample_n = max(1, len(event_indices) // 3)
        else:
            sample_n = max(1, int(len(event_indices) * 0.7))
        chosen = sorted(rng.sample(event_indices, min(sample_n, len(event_indices))))
        for idx in chosen:
            d = dates[idx]
            template = rng.choice(NOTE_TEMPLATES[cause])
            filled = fill_template(template, rng)
            notes.append((d, filled.format(date=d.strftime("%d %b %Y"))))

    # Add ~50 "good day" / context notes scattered across normal trading days
    normal_days = events_df.index[
        (events_df["is_rain_day"] == 0)
        & (events_df["is_pos_outage"] == 0)
        & (events_df["is_power_outage"] == 0)
        & (events_df["is_inflation_spike"] == 0)
        & (events_df["is_delivery_disruption"] == 0)
    ].tolist()
    for idx in rng.sample(normal_days, min(50, len(normal_days))):
        d = dates[idx]
        template = rng.choice(NOTE_TEMPLATES["good_day"])
        filled = fill_template(template, rng)
        notes.append((d, filled.format(date=d.strftime("%d %b %Y"))))

    # Sort chronologically
    notes.sort(key=lambda x: x[0])

    rule = "=" * 72
    header = (
        "OPERATIONAL NOTES — RETAIL SME LEDGER\n"
        f"Period: {dates[0].isoformat()} to {dates[-1].isoformat()}\n"
        "Format: dated short-form entries from owner / floor staff.\n"
        "These notes are the unstructured G2 (RAG) corpus.\n"
        f"{rule}\n\n"
    )
    body = "\n\n".join(note for _, note in notes)
    return header + body, len(notes)


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dates = daterange(START_DATE, END_DATE)

    print(f"Generating {len(dates)} days from {START_DATE} to {END_DATE}")
    print()

    events_df = generate_events(dates)
    events_path = os.path.join(OUTPUT_DIR, "events.csv")
    events_df.to_csv(events_path, index=False)
    print(f"[1/3] events.csv          -> {events_path}")
    print(f"      rain days           : {events_df['is_rain_day'].sum()}")
    print(f"      inflation days      : {events_df['is_inflation_spike'].sum()}")
    print(f"      delivery disruption : {events_df['is_delivery_disruption'].sum()}")
    print(f"      POS outages         : {events_df['is_pos_outage'].sum()}")
    print(f"      power outages       : {events_df['is_power_outage'].sum()}")
    print(f"      semester active days: {events_df['is_semester_active'].sum()}")
    print(f"      holidays            : {events_df['is_holiday'].sum()}")
    print()

    sales_df = generate_sales(dates, events_df)
    sales_path = os.path.join(OUTPUT_DIR, "sales_data.csv")
    sales_df.to_csv(sales_path, index=False)
    monthly = sales_df.copy()
    monthly["date"] = pd.to_datetime(monthly["date"])
    monthly_sums = monthly.set_index("date").resample("MS")["sales"].sum() / 1e6
    print(f"[2/3] sales_data.csv      -> {sales_path}")
    print(f"      daily mean   : ₦{sales_df['sales'].mean():,.0f}")
    print(f"      daily median : ₦{sales_df['sales'].median():,.0f}")
    print(f"      daily min    : ₦{sales_df['sales'].min():,.0f}")
    print(f"      daily max    : ₦{sales_df['sales'].max():,.0f}")
    print(f"      monthly range: ₦{monthly_sums.min():.0f}M - ₦{monthly_sums.max():.0f}M")
    print()

    notes_text, n_notes = generate_notes(dates, events_df, sales_df)
    notes_path = os.path.join(OUTPUT_DIR, "Operational_Notes.txt")
    with open(notes_path, "w", encoding="utf-8") as f:
        f.write(notes_text)
    print(f"[3/3] Operational_Notes.txt -> {notes_path}")
    print(f"      total notes generated: {n_notes}")
    print()

    print("Done. Files are ready for the FUSION pipeline.")


if __name__ == "__main__":
    main()