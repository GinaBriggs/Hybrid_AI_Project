# FUSION 1.0 — Hybrid AI Decision Fusion Engine

A decision-support system for Nigerian retail SMEs that pairs **time-series sales forecasting** with **retrieval-augmented generation (RAG)**, so that when sales move unexpectedly, the owner gets the forecast *and* the operational context that explains it.

Final-year project, BSc Computer Science, Pan-Atlantic University (2026).

---

## The problem

Small Nigerian retailers absorb frequent disruptions: price rises, flooding, delivery breakdowns, POS/bank failures and power outages. A forecast alone says *that* sales dropped, not *why*. The day-to-day explanation usually lives in unstructured notes (what the owner or staff wrote down that week). FUSION connects the two.

The contribution is the **integration** of the two layers, not either layer on its own.

## Architecture

```mermaid
flowchart LR
    Q[Owner's question] --> C{Fusion Controller<br/>intent routing}
    C -->|numbers / forecast| G1[G1: Forecasting<br/>SARIMAX + regressors, Prophet]
    C -->|explanation| G2[G2: RAG<br/>Cohere embeddings + FAISS]
    G1 -->|forecast deviates ≥ 15%<br/>from recent baseline| A[Anomaly window<br/>± 14 days]
    A -->|date-filtered retrieval| G2
    G1 --> L[Llama 3.3 70B via Groq<br/>cite sources or refuse]
    G2 --> L
    L --> R[Answer + chart + cited notes]
```

- **G1 — Forecasting.** Daily sales are modelled with SARIMAX using eight exogenous regressors (rain, POS outage, power outage, inflation spike, delivery disruption, semester, holiday, weekend), compared against Prophet, SARIMA and a naive 7-day rolling mean.
- **Fusion Controller.** Classifies each query (casual, quantitative, qualitative, hybrid, forecast, recommendation) and decides which layers to call. When the 7-day forecast deviates from the last 7 days of *training* data by 15% or more, it flags an anomaly and restricts retrieval to notes dated within 14 days of the forecast origin. The baseline uses training data only, so no future actuals leak in.
- **G2 — RAG.** 143 dated operational notes, split into 400-character chunks (50 overlap), each tagged with its entry date, embedded with Cohere `embed-english-v3.0` and stored in FAISS (top-4 retrieval). The generator is constrained to cite its sources and to refuse rather than invent.

## Data

The data is **synthetic but survey-calibrated**: 30 months of daily sales (Nov 2023 – Apr 2026, 912 days), a daily event-flag table, and 143 dated notes. Disruption frequencies and seasonality are calibrated against my own survey of 30 Nigerian SME owners. Every note's date exists in the event table, and on disruption days the note describes that disruption. The generator is seeded (`SEED=42`), so re-runs are identical.

Disruption categories from the survey: inflation/price hikes (56.7% of respondents), rain/flooding (43.3%), delivery breakdown (30.0%), POS/bank failure (20.0%), power outage (13.3%).

## Results

**Forecasting (G1).** Four models, evaluated with walk-forward cross-validation (7-day horizon, expanding window from 180 days, 7-day steps) and a final 30-day holdout never seen during cross-validation.

| Model | CV MAPE | Holdout MAPE |
|---|---|---|
| SARIMAX + regressors | 9.62% | **8.97%** |
| Prophet (same regressors) | **7.96%** | 10.94% |
| SARIMA | 13.69% | 15.45% |
| Naive 7-day rolling mean | 16.76% | 17.04% |

Prophet wins cross-validation and SARIMAX wins the holdout, so the two are competitive at this data scale. The consistent result is the regressor lift: both models with the eight survey-based regressors beat both models without them in both evaluations. SARIMAX is the live model in the app, chosen on the holdout.

**Retrieval and generation (G2)**, evaluated with RAGAS over 19 reference question-answer pairs. The judge model (`gpt-oss-120b`) is from a different model family than the generator (Llama 3.3 70B) to avoid self-preference. Reference answers were written from the dated corpus, never from retrieval output.

| Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|
| 0.76 | 0.70 | 0.60 | 0.43 |

*The `ragas_results.csv` in this repo is from an earlier run that was cut short by API rate limits, so several scores are blank. The figures above are from the final run reported in the thesis. Run `python ragas_eval.py` to regenerate the file.*

## What the evaluation found

1. **Boilerplate contamination.** Context precision first came out at **0.41**. Reading the retrieved chunks showed that a non-evidential header block was surfacing in the top-k for many unrelated queries. Stripping it before embedding raised precision to **0.60**.
2. **A correct refusal scored as a failure.** Q19 is a deliberate refusal test, and the system correctly refused. RAGAS answer relevancy penalised it because a refusal does not semantically resemble the question. Removing Q19 would lift relevancy by 0.04–0.06. I kept it, because the metric is penalising the behaviour the system was designed to have.

**Known limitation.** Context recall (0.43) is expected rather than a discovery: reference answers draw on the whole corpus, while retrieval is capped at k=4 to fit the prompt budget under Groq rate limits.

## Running it

Requires Python 3.11, a [Groq](https://console.groq.com) API key and a [Cohere](https://dashboard.cohere.com) API key.

```bash
conda create -n fusion python=3.11 -y
conda activate fusion
pip install -r requirements.txt

# API keys
echo "GROQ_API_KEY=your_key_here"   >> .env
echo "COHERE_API_KEY=your_key_here" >> .env

# Start the app (the forecasting leaderboards are already included)
streamlit run app.py
```

Other entry points:

| Command | What it does |
|---|---|
| `python evaluate_g1.py` | Re-runs walk-forward CV and the final-month holdout and rewrites both leaderboard CSVs (slow: 20–40 min) |
| `python ragas_eval.py` | Runs the RAGAS evaluation and writes `ragas_results.csv` |
| `python demo_anomaly_case_study.py` | Walks through one anomaly-triggered, date-filtered retrieval |
| `python data_generation.py` | Regenerates the synthetic dataset (seeded; writes to `data/`, while the app reads the copies in the repo root) |

## Repository map

| Path | Contents |
|---|---|
| `app.py` | Streamlit app: controller, G1 forecast, G2 retrieval, generation |
| `sales_data.csv`, `events.csv`, `Operational_Notes.txt` | The synthetic dataset |
| `evaluate_g1.py`, `g1_*_leaderboard.csv` | Offline forecasting evaluation and its results |
| `ragas_eval.py`, `ragas_results.csv` | RAG evaluation and its results |
| `robustness_check/` | Adapters that map public retail datasets (Corporación Favorita, Rossmann) onto FUSION's schema |

## Robustness check on real data

The same pipeline was run on real retail data from the Corporación Favorita dataset (Kaggle, one Ecuadorian store, 912 days), with its promotion and holiday flags mapped onto the regressor schema and the unmappable regressors set to zero. The system ran end to end: the controller routed queries correctly, SARIMAX fitted and forecast without error, and G2 gave grounded answers. Forecast error was higher than on the synthetic series, as expected for real demand data.

## Robustness check

The architecture was re-run on real retail data: 912 days from one Ecuadorian store in the Corporación Favorita dataset (Kaggle), mapped onto FUSION's schema with `robustness_check/dataset_adapter.py`. Promotions and holidays were mapped; the regressors with no equivalent (rain, POS, power, delivery, inflation) were set to zero. The controller, the SARIMAX forecast and the RAG layer all ran end to end. Forecast error was higher than on the synthetic series, as expected for noisier real demand.

## Limitations and next steps

- The 15% anomaly threshold was set by inspection, not calibrated against a false-positive rate. In the case-study run the forecast stayed inside the threshold, so the controller correctly did not filter, but the filtered/unfiltered contrast was not shown.
- The RAGAS reference set is small (19 pairs) and was written by me; a larger, independently written set would give firmer estimates.
- Next: calibrate the threshold on the validation set, and benchmark a fully local path (quantised Llama 3.1 8B via Ollama with local embeddings) against the same RAGAS reference set.

## Stack

Python · Streamlit · statsmodels (SARIMAX) · Prophet · LangChain · FAISS · Cohere `embed-english-v3.0` · Llama 3.3 70B and Llama 3.1 8B via Groq · RAGAS · Plotly
