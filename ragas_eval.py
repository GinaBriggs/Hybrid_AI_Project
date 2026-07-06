import sys
import langchain_google_vertexai
sys.modules['langchain_community.chat_models.vertexai'] = langchain_google_vertexai
from ragas.embeddings import LangchainEmbeddingsWrapper
import os
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from groq import Groq

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

load_dotenv()


# ==========================================
# 1. Build the same RAG store used in app.py
# ==========================================

def extract_entry_date(text):
    import re

    match = re.search(
        r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})\b",
        text,
        re.IGNORECASE
    )

    if not match:
        return None

    day, month, year = match.groups()
    parsed_date = pd.to_datetime(f"{day} {month} {year}", errors="coerce")

    if pd.isna(parsed_date):
        return None

    return str(parsed_date.date())


def build_vector_db():
    notes_path = "Operational_Notes.txt" if os.path.exists("Operational_Notes.txt") else "operational_notes.txt"

    loader = TextLoader(notes_path)
    docs = loader.load()

    # Same header strip as app.py initialize_rag()
    for doc in docs:
        doc.page_content = doc.page_content.split("=" * 72)[-1].strip()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50
    )

    splits = splitter.split_documents(docs)

    enriched_splits = []

    for doc in splits:
        entry_date = extract_entry_date(doc.page_content)

        enriched_splits.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "entry_date": entry_date,
                    "source": doc.metadata.get("source", notes_path)
                }
            )
        )

    embeddings = CohereEmbeddings(
        cohere_api_key=os.environ.get("COHERE_API_KEY"),
        model="embed-english-v3.0"
    )

    vector_db = FAISS.from_documents(enriched_splits, embeddings)

    return vector_db


# ==========================================
# 2. Same retrieval function
# ==========================================

def retrieve_contexts(vector_db, question, k=4):
    retrieved_docs = vector_db.similarity_search(question, k=k)
    return [doc.page_content for doc in retrieved_docs]


# ==========================================
# 3. Generate answer using Groq
# ==========================================

def generate_answer(question, contexts):
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    context_text = "\n\n".join(
        [f"[SOURCE {i + 1}]\n{ctx}" for i, ctx in enumerate(contexts)]
    )

    system_prompt = (
        "You are Fusion, a business intelligence assistant for a Lagos retail SME. "
        "Answer using only the retrieved operational notes below. "
        "\n\n"
        "RESPONSE RULES:\n"
        "1. Answer EITHER substantively OR with a refusal — never both in the same turn.\n"
        "2. If the retrieved notes contain evidence for the question, answer directly "
        "and confidently. Do not begin with hedging phrases like 'The notes do not "
        "provide enough evidence to determine all...' followed by an answer. Either "
        "you have evidence or you do not.\n"
        "3. If the retrieved notes do NOT contain evidence for the question, reply "
        "with exactly: 'The notes do not provide enough evidence.' and stop. Do not "
        "add anything else.\n"
        "4. Never refer to information 'from other sources', 'from external sources', "
        "or any source outside the retrieved context. The retrieved notes are your "
        "only allowed source.\n"
        "5. Be direct, factual, and concise. Cite dates from the notes where helpful.\n"
        "\n"
        "RETRIEVED CONTEXT:\n"
        f"{context_text}"
    )

    completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.1,
    )

    return completion.choices[0].message.content


# ==========================================
# 4. Evaluation questions + references
# ==========================================

EVAL_SET = [
    # ===== DISRUPTION TYPES (Q1-Q8) =====
    # Weighted roughly to survey cause-share: inflation 3, rain 2, delivery 1,
    # POS 1, power 1. Matches the relative importance respondents reported.

    {
        "question": "How is inflation affecting customer purchasing behaviour at the store?",
        "reference": (
            "Customers are buying smaller quantities and skipping non-essentials. "
            "One customer noted on 8 March 2024 that they now shop at three different "
            "places for the same basket. On 15 March 2024 the average ticket was 8% "
            "smaller than the previous week despite the same customer count. By "
            "9 May 2025 customers were complaining about prices all afternoon and a "
            "few walked out without buying."
        ),
    },
    {
        "question": "What strategies has the business used to respond to supplier price increases?",
        "reference": (
            "The business tried to negotiate longer credit terms with suppliers "
            "(declined for cooking oil on 13 March 2024), removed slow-moving premium "
            "SKUs from shelves (biscuits on 22 November 2025), considered absorbing "
            "cost on rice or stocking cheaper alternatives (9 May 2025), and switched "
            "stocked brands to cheaper alternatives when needed."
        ),
    },
    {
        "question": "What does the ledger record about wholesale price increases from suppliers?",
        "reference": (
            "Distributors emailed new price lists multiple times: up 6% on "
            "13 February 2025, up 8% on 6 May 2025, up 12% on 10 May 2025, and up 6% "
            "on 17 November 2025. Each was described as the third hike that quarter. "
            "Suppliers raised wholesale prices on bread (18 December 2023), baby "
            "products (27 November 2024), and frozen goods (15 February 2025)."
        ),
    },
    {
        "question": "What impact do heavy rain days have on store operations?",
        "reference": (
            "Heavy rain reduces foot traffic to almost nothing before 2pm. Storm "
            "warnings kept most shoppers home on 5 July 2024 and 25 July 2024, with "
            "only regulars coming through. Roof leaks during storms cost stock to "
            "water damage (29 May 2024 above the back stockroom, 6 June 2024 above "
            "the loading bay). Wet floors at the entrance require matting and warning "
            "signs, but footfall remains low even after."
        ),
    },
    {
        "question": "How does flooding on the access road affect the business?",
        "reference": (
            "Flooding on the access road prevents customers from the estate reaching "
            "the store. On 28 April 2024 and 25 June 2024, the delivery rider was "
            "also stuck — for four and five hours respectively. Rain has also "
            "prevented bulk delivery vans from reversing into the loading bay, with "
            "goods left on the kerb for two hours on 18 April 2024."
        ),
    },
    {
        "question": "What types of delivery and logistics disruptions are recorded in the operational ledger?",
        "reference": (
            "Multiple types are recorded: wholesalers' trucks stuck at checkpoints "
            "in Oshodi (12 February 2024, 11 October 2025), Mile 2 (25 July 2024), "
            "and Ikorodu road (19 August 2025); logistics partners cancelling "
            "deliveries leaving shelves bare (15 April 2024, 19 September 2025, "
            "22 October 2025); a restock truck delayed by a driver breakdown near "
            "Lagos-Ibadan expressway on 4 August 2024 with three SKUs sold out by "
            "midday; distributors short-shipping orders to half on 29 June 2024, "
            "14 November 2024, and 16 March 2026; suppliers citing fuel queues; and "
            "a cold-chain delivery delay on 18 August 2024 forcing cooking oil to be "
            "discarded on arrival."
        ),
    },
    {
        "question": "How have POS or bank network failures affected sales?",
        "reference": (
            "POS terminals have been down for entire afternoons due to bank network "
            "issues, with cash-only mode losing several large baskets on 13 January "
            "2024, 24 April 2024, 12 June 2024, and 8 July 2024. On 3 August 2024 "
            "and 24 May 2025, POS rejected transactions for two to three hours, "
            "forcing transfer-only payments which several customers could not or "
            "would not use."
        ),
    },
    {
        "question": "What does the ledger record about power outages and grid collapses?",
        "reference": (
            "Public power has been off for entire days requiring diesel generators "
            "with throttled AC and chillers to save fuel, with few customers staying "
            "long (7 January 2024, 7 June 2024). Grid collapses occurred mid-morning "
            "on 29 April 2024 and similar dates, with the cost of running the "
            "generator all day described as hurting the day's margin."
        ),
    },

    # ===== SURVEY FREE-TEXT THEMES (Q9-Q11) =====

    {
        "question": "What pattern is recorded around end-of-month payday periods?",
        "reference": (
            "End-of-month payday rushes consistently produce till queues from 5pm to "
            "7pm onwards. This pattern is recorded on 13 December 2023, 14 October "
            "2024, 27 October 2024, 29 October 2024, 14 April 2025, and 5 June 2025."
        ),
    },
    {
        "question": "What does the ledger record about December festive shopping?",
        "reference": (
            "Festive shopping began early in December 2023, with snacks hampers "
            "selling fast on 4 December 2023. On 27 December 2024, pre-festive stock "
            "for household cleaning arrived ahead of schedule and was fully stocked "
            "for the season."
        ),
    },
    {
        "question": "What changes in customer shopping behaviour have been recorded?",
        "reference": (
            "Customers have begun shopping at three different places for the same "
            "basket (recorded on 8 March 2024 and again on 24 November 2025). They "
            "are buying smaller quantities, skipping non-essentials, complaining "
            "about prices at the till, and on occasion walking out without buying. "
            "Basket sizes have shrunk 8% week-on-week even with stable customer "
            "counts (15 March 2024)."
        ),
    },

    # ===== OPERATIONAL CHANGES & GOOD-DAY EVENTS (Q12-Q16) =====

    {
        "question": "What changes have been made to the front display or store layout?",
        "reference": (
            "The front display was rearranged on 5 November 2023 to make frozen "
            "goods visible from the entrance, with the footfall pattern looking "
            "better afterwards. A similar rearrangement on 26 January 2025 made "
            "bread visible from the entrance."
        ),
    },
    {
        "question": "What do recent stocktakes report about inventory variance?",
        "reference": (
            "Three stocktakes are recorded — on 24 May 2024, 18 September 2024, and "
            "28 May 2025 — and each reported minimal inventory variance compared to "
            "the previous quarter."
        ),
    },
    {
        "question": "How have weekend promotions performed?",
        "reference": (
            "Multiple Strong Saturdays are recorded where promotions moved well and "
            "closed with full register. Dairy promotions on 18 February 2024, "
            "14 January 2026, and 19 February 2026 all closed strongly. A baby "
            "products promotion on 25 April 2024 also closed with full register."
        ),
    },
    {
        "question": "What does the ledger record about corporate or bulk orders?",
        "reference": (
            "A bulk corporate order for snacks was dispatched on time on 30 September "
            "2024 with a pleased customer. On 13 February 2025, a delivery missed the "
            "cut-off and the business had to apologise to two corporate customers who "
            "came to collect bulk detergent orders."
        ),
    },
    {
        "question": "Are there records of lease or landlord arrangements?",
        "reference": (
            "On 15 May 2024 the lease with the landlord was renegotiated with a "
            "slight increase, securing the back office for another two years."
        ),
    },

    # ===== DATE-SPECIFIC & COMPOUND QUERIES (Q17-Q18) =====

    {
        "question": "What disruptions occurred in early January 2024?",
        "reference": (
            "On 7 January 2024 public power was off all day, with the generator "
            "running but AC and chillers throttled to save fuel; few customers "
            "stayed long. On 13 January 2024 POS terminals were down most of the "
            "afternoon due to a bank network issue, with cash-only mode losing "
            "several large baskets."
        ),
    },
    {
        "question": "Were there days when multiple disruptions occurred at once or in close succession?",
        "reference": (
            "On 4 August 2024 the trading day was rained out and a restock truck "
            "broke down near Lagos-Ibadan expressway, with three SKUs sold out by "
            "midday. The next day, 5 August 2024, a supplier delivery was disrupted "
            "by fuel queues, leaving an inventory gap on fast-moving household "
            "cleaning lines. In late April 2024, a grid collapse on 29 April "
            "occurred in the same week as flooding-related access issues on 28 April."
        ),
    },

    # ===== REFUSAL TEST (Q19) =====
    # System SHOULD decline this. References must reflect that. RAGAS may score
    # this low on answer_relevancy if the system says "not enough evidence" — that
    # is a reportable finding, not a failure of the system.

    {
        "question": "What were the store's exact monthly profit margin percentages in 2025?",
        "reference": (
            "The operational ledger does not contain explicit monthly profit margin "
            "percentages. References to margins in the notes are qualitative — "
            "describing margins as squeezed during inflation episodes (18 December "
            "2023, 27 November 2024, 15 February 2025), or noting that the margin "
            "on noodles, snacks, cooking oil, and bread became thinner than two "
            "months earlier even after shelf-price increases (24, 28, 29 November "
            "2024 and 8 May 2025) — but no concrete percentage figures are recorded."
        ),
    },
]


# ==========================================
# 5. Build RAGAS dataset
# ==========================================

def build_ragas_dataset():
    vector_db = build_vector_db()

    rows = []

    for item in EVAL_SET:
        question = item["question"]
        reference = item["reference"]

        contexts = retrieve_contexts(vector_db, question, k=4)
        answer = generate_answer(question, contexts)

        rows.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": reference,
        })

    return Dataset.from_list(rows)


# ==========================================
# 6. Run RAGAS
# ==========================================

def run_ragas_evaluation():
    dataset = build_ragas_dataset()

    judge_llm = ChatGroq(
        groq_api_key=os.environ.get("GROQ_API_KEY"),
        model_name="openai/gpt-oss-120b",
        temperature=0
    )

    cohere_embeddings = CohereEmbeddings(
        cohere_api_key=os.environ.get("COHERE_API_KEY"),
        model="embed-english-v3.0"
    )
    judge_embeddings = LangchainEmbeddingsWrapper(cohere_embeddings)

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    result_df = result.to_pandas()

    print("\nRAGAS Evaluation Results:")
    print(result_df)

    result_df.to_csv("ragas_results.csv", index=False)
    print("\nSaved results to ragas_results.csv")


if __name__ == "__main__":
    run_ragas_evaluation()