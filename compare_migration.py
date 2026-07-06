# compare_migration.py

import os
import time
import json
from dotenv import load_dotenv
from anthropic import Anthropic
from groq import Groq
import pandas as pd

load_dotenv()

anthropic_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Test queries
TEST_QUERIES = [
    "Show me my sales chart",
    "How does December compare to July?",
    "Why were sales slow recently?",
    "What will next week look like?",
    "What should I stock for next week?",
]

SYSTEM_PROMPT = """You are Fusion, a business advisor built into a Nigerian retail shop owner's ledger app. 
The current year is 2026. 
WHO YOU ARE TALKING TO: a shop owner or trader who knows their business inside out but did not study statistics.
TONE: Plain, direct, respectful. Like a trusted accountant who talks like a person.
Keep response to 2-3 sentences max."""

def test_intent_classification():
    """Compare intent classification speed & accuracy"""
    print("\n" + "=" * 80)
    print("INTENT CLASSIFICATION COMPARISON")
    print("=" * 80)
    
    results = []
    
    for query in TEST_QUERIES:
        # Groq timing
        start = time.time()
        groq_resp = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Classify as: casual, quantitative, qualitative, hybrid, forecast, or recommendation. One word only."},
                {"role": "user", "content": query},
            ],
            model="llama-3.1-8b-instant",
            temperature=0,
        )
        groq_time = time.time() - start
        groq_label = groq_resp.choices[0].message.content.strip().lower()
        
        # Claude timing (FIXED: system string moved outside messages array)
        start = time.time()
        claude_resp = anthropic_client.messages.create(
            model="claude-haiku-4-5-20251001", 
            max_tokens=50,
            system="Classify as: casual, quantitative, qualitative, hybrid, forecast, or recommendation. One word only.",
            messages=[
                {"role": "user", "content": query},
            ],
        )
        claude_time = time.time() - start
        claude_label = claude_resp.content[0].text.strip().lower()
        
        print(f"\nQuery: {query}")
        print(f"  Groq (Llama 3.1 8B):    {groq_label:15} ({groq_time:.2f}s)")
        print(f"  Claude (Haiku):         {claude_label:15} ({claude_time:.2f}s)")
        print(f"  Speed delta:            {'+' if claude_time > groq_time else ''}{(claude_time - groq_time):.2f}s ({'slower' if claude_time > groq_time else 'faster'})")
        
        results.append({
            "query": query,
            "groq_label": groq_label,
            "claude_label": claude_label,
            "groq_time": groq_time,
            "claude_time": claude_time,
        })
    
    return results


def test_reasoning():
    """Compare main reasoning (G2) quality & latency"""
    print("\n" + "=" * 80)
    print("G2 REASONING COMPARISON (1 test query)")
    print("=" * 80)
    
    query = "Why were sales slow recently?"
    
    # Groq reasoning
    print(f"\nQuery: {query}\n")
    
    print("Groq (Llama 3.3 70B):")
    start = time.time()
    groq_resp = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.1,
    )
    groq_time = time.time() - start
    groq_text = groq_resp.choices[0].message.content
    
    print(f"  Time: {groq_time:.2f}s")
    print(f"  Response: {groq_text[:200]}...")
    
    # Claude reasoning
    print(f"\nClaude:")
    start = time.time()
    claude_resp = anthropic_client.messages.create(
        model="claude-sonnet-4-6",  # Updated model
        max_tokens=1500,
        temperature=0.1,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": query},
        ],
    )

    claude_time = time.time() - start
    claude_text = claude_resp.content[0].text
    
    print(f"  Time: {claude_time:.2f}s")
    print(f"  Response: {claude_text[:200]}...")
    
    print(f"\nSpeed delta: {'+' if claude_time > groq_time else ''}{(claude_time - groq_time):.2f}s ({'slower' if claude_time > groq_time else 'faster'})")
    
    return {
        "groq_time": groq_time,
        "claude_time": claude_time,
        "groq_output": groq_text,
        "claude_output": claude_text,
    }

def estimate_costs():
    """Rough cost comparison (USD per 1000 queries)"""
    print("\n" + "=" * 80)
    print("COST ESTIMATE (per 1000 queries)")
    print("=" * 80)
    
    # Pricing as of June 2026
    groq_intent_price = 0.10 / 1e6  # $0.10 per 1M tokens (Llama 3.1 8B)
    groq_reasoning_price = 0.30 / 1e6  # $0.30 per 1M tokens (Llama 3.3 70B)
    
    claude_intent_price = 0.80 / 1e6  # $0.80 per 1M tokens (Haiku input)
    claude_reasoning_price = 3.00 / 1e6  # $3.00 per 1M tokens (Sonnet input)
    
    avg_intent_tokens = 200  # Typical intent request
    avg_reasoning_tokens = 2000  # Typical reasoning request + response
    
    groq_cost = (avg_intent_tokens * groq_intent_price) + (avg_reasoning_tokens * groq_reasoning_price)
    claude_cost = (avg_intent_tokens * claude_intent_price) + (avg_reasoning_tokens * claude_reasoning_price)
    
    print(f"\nPer query:")
    print(f"  Groq (Llama):  ${groq_cost:.4f}")
    print(f"  Claude:        ${claude_cost:.4f}")
    print(f"  Delta:         {'+' if claude_cost > groq_cost else ''}{(claude_cost - groq_cost):.4f} ({'more' if claude_cost > groq_cost else 'less'} expensive)")
    
    print(f"\nPer 1000 queries:")
    print(f"  Groq (Llama):  ${groq_cost * 1000:.2f}")
    print(f"  Claude:        ${claude_cost * 1000:.2f}")

if __name__ == "__main__":
    print("\n🔄 CLAUDE MIGRATION COMPARISON\n")
    
    # Test intent classification
    intent_results = test_intent_classification()
    
    # Test reasoning
    reasoning_results = test_reasoning()
    
    # Estimate costs
    estimate_costs()
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"""
Intent classification:
  - Claude Haiku agreement: {sum(1 for r in intent_results if r['groq_label'] == r['claude_label'])}/{len(intent_results)} queries

Reasoning latency:
  - Groq: {reasoning_results['groq_time']:.2f}s
  - Claude: {reasoning_results['claude_time']:.2f}s
  - Delta: {'+' if reasoning_results['claude_time'] > reasoning_results['groq_time'] else ''}{(reasoning_results['claude_time'] - reasoning_results['groq_time']):.2f}s

Quality (subjective):
  - Review outputs above and assess reasoning quality
    """)