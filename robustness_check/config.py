# robustness_check/config.py

# Set to "synthetic", "favorita", or "rossmann"
ACTIVE_DATASET = "synthetic"

if ACTIVE_DATASET == "synthetic":
    SALES_CSV = "../sales_data.csv"
    EVENTS_CSV = "../events.csv"
    LABEL = "FUSION Synthetic (Thesis Submission)"

elif ACTIVE_DATASET == "favorita":
    SALES_CSV = "data/sales_data_favorita.csv"
    EVENTS_CSV = "data/events_favorita.csv"
    LABEL = "Corporación Favorita (Robustness Check)"

elif ACTIVE_DATASET == "rossmann":
    SALES_CSV = "data/sales_data_rossmann.csv"
    EVENTS_CSV = "data/events_rossmann.csv"
    LABEL = "Rossmann Store Sales (Stress Test)"