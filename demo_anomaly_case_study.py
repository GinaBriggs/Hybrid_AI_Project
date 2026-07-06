# demo_anomaly_case_study.py

import os
import pandas as pd
from dotenv import load_dotenv
from app import (
    load_sales_data,
    load_events_data,
    merge_events,
    fit_sarimax_centerpiece,
    run_g1_forecast,
    detect_forecast_anomaly,
    initialize_rag,
    retrieve_rag_chunks,
)

load_dotenv()

def demonstrate_anomaly_filtering():
    """
    Thesis Section 4.5.3 Case Study: Anomaly-Triggered Retrieval
    
    Demonstrates the Fusion Controller's ability to narrow RAG retrieval
    to a specific date window when forecast deviation exceeds a threshold.
    """
    
    print("=" * 80)
    print("SECTION 4.5.3: ANOMALY-TRIGGERED RETRIEVAL DEMONSTRATION")
    print("=" * 80)
    
    # Initialize
    vector_db = initialize_rag()
    prompt = "What will next week look like?"
    
    # Run forecast once
    print("\n[STEP 1] Running G1 forecast...")
    forecast_result = run_g1_forecast()
    
    print(f"Forecast average: ₦{forecast_result['forecast_avg']:,.0f}")
    print(f"Training tail (7-day rolling mean): ₦{forecast_result['train_tail_rolling_mean']:,.0f}")
    
    # Scenario A: Production threshold (15%)
    print("\n" + "=" * 80)
    print("SCENARIO A: Production Threshold (15%)")
    print("=" * 80)
    anomaly_prod = detect_forecast_anomaly(forecast_result, threshold=0.15)
    
    print(f"Anomaly detected: {anomaly_prod['is_anomaly']}")
    print(f"Deviation: {anomaly_prod['deviation_pct'] * 100:.2f}%")
    print(f"Direction: {anomaly_prod['direction']}")
    print(f"RAG window applied: {anomaly_prod['anomaly_window']}")
    
    chunks_prod = retrieve_rag_chunks(
        prompt, 
        vector_db, 
        anomaly_window=anomaly_prod['anomaly_window'],
        k=4
    )
    
    print(f"\nChunks retrieved: {len(chunks_prod)}")
    for idx, chunk in enumerate(chunks_prod, 1):
        date = chunk.metadata.get("entry_date", "undated")
        print(f"  [{idx}] {date}: {chunk.page_content[:100]}...")
    
    # Scenario B: Demonstration threshold (5%)
    print("\n" + "=" * 80)
    print("SCENARIO B: Demonstration Threshold (5%)")
    print("=" * 80)
    anomaly_demo = detect_forecast_anomaly(forecast_result, threshold=0.05)
    
    print(f"Anomaly detected: {anomaly_demo['is_anomaly']}")
    print(f"Deviation: {anomaly_demo['deviation_pct'] * 100:.2f}%")
    print(f"Direction: {anomaly_demo['direction']}")
    print(f"RAG window applied: {anomaly_demo['anomaly_window']}")
    
    chunks_demo = retrieve_rag_chunks(
        prompt, 
        vector_db, 
        anomaly_window=anomaly_demo['anomaly_window'],
        k=4
    )
    
    print(f"\nChunks retrieved: {len(chunks_demo)}")
    for idx, chunk in enumerate(chunks_demo, 1):
        date = chunk.metadata.get("entry_date", "undated")
        print(f"  [{idx}] {date}: {chunk.page_content[:100]}...")
    
    # Contrast
    print("\n" + "=" * 80)
    print("RETRIEVAL CONTRAST")
    print("=" * 80)
    
    if anomaly_demo['is_anomaly'] and not anomaly_prod['is_anomaly']:
        print("✓ Demonstration threshold successfully triggered anomaly filtering")
        print(f"  Production run: {len(chunks_prod)} chunks from full ledger")
        print(f"  Demo run: {len(chunks_demo)} chunks from {anomaly_demo['anomaly_window']} window")
        
        # Show which chunks changed
        prod_dates = {c.metadata.get("entry_date") for c in chunks_prod}
        demo_dates = {c.metadata.get("entry_date") for c in chunks_demo}
        
        new_in_demo = demo_dates - prod_dates
        removed_in_demo = prod_dates - demo_dates
        
        if new_in_demo:
            print(f"\n  Newly retrieved in demo window: {new_in_demo}")
        if removed_in_demo:
            print(f"  Excluded from demo window: {removed_in_demo}")
    else:
        print("✗ Anomaly did not fire at 5% threshold")
        print(f"  Actual deviation: {anomaly_demo['deviation_pct'] * 100:.2f}%")
        print("  Consider lowering threshold further or testing during different period")
    
    print("\n" + "=" * 80)
    print("THESIS DOCUMENTATION")
    print("=" * 80)
    print("""
To document this in Section 4.5.3:

"To isolate and demonstrate the anomaly-triggered retrieval mechanism, 
this case study employs a 5% deviation threshold rather than the 
production default of 15%, allowing the anomaly to fire under the 
current forecast conditions. This demonstrates the Fusion Controller's 
ability to narrow RAG retrieval to a specific date window when unusual 
forecast behavior is detected."

Key finding: [INSERT CONTRAST HERE]
    """)

if __name__ == "__main__":
    demonstrate_anomaly_filtering()