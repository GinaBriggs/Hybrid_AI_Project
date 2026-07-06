# robustness_check/run_favorita.py

import sys
import os
import subprocess

# Temporarily patch app.py
app_path = "../app.py"

with open(app_path, 'r') as f:
    original_content = f.read()

# Swap paths
modified_content = original_content.replace(
    'SALES_CSV_PATH      = "sales_data.csv"',
    'SALES_CSV_PATH      = "robustness_check/data/sales_data_favorita.csv"'
).replace(
    'EVENTS_CSV_PATH     = "events.csv"',
    'EVENTS_CSV_PATH     = "robustness_check/data/events_favorita.csv"'
)

# Write modified version
with open(app_path, 'w') as f:
    f.write(modified_content)

try:
    # Run Streamlit
    subprocess.run(["streamlit", "run", "../app.py"])
finally:
    # Restore original
    with open(app_path, 'w') as f:
        f.write(original_content)
    print("\n✓ Restored app.py to original state")
    