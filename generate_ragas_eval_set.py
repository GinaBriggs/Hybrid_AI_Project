import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

HOLDOUT_NOTES_PATH = "operational_notes_eval_holdout.txt"
OUTPUT_PATH = "ragas_eval_set.json"


def load_holdout_notes():
    if not os.path.exists(HOLDOUT_NOTES_PATH):
        raise FileNotFoundError(
            f"{HOLDOUT_NOTES_PATH} not found. Create this file using a held-out portion of your operational notes."
        )

    with open(HOLDOUT_NOTES_PATH, "r", encoding="utf-8") as file:
        return file.read()


def generate_eval_set(holdout_notes, n_questions=10):
    prompt = f"""
You are creating an evaluation set for a Retrieval-Augmented Generation system.

The questions must be generated ONLY from the held-out operational notes below.
The goal is to test whether a RAG system can retrieve and answer grounded SME operational questions.

Rules:
1. Generate exactly {n_questions} question-answer pairs.
2. Questions must sound like real SME owner questions.
3. Questions must not mention exact note dates unless necessary.
4. Gold answers must be fully supported by the held-out notes.
5. Do not invent causes, numbers, or events.
6. Include a short evidence quote from the held-out notes for each item.
7. Return valid JSON only.

JSON format:
[
  {{
    "question": "...",
    "reference": "...",
    "evidence": "..."
  }}
]

HELD-OUT OPERATIONAL NOTES:
{holdout_notes}
"""

    completion = groq_client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You generate leakage-controlled RAG evaluation datasets. Return valid JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )

    raw_output = completion.choices[0].message.content.strip()

    # Clean possible code fences
    raw_output = raw_output.replace("```json", "").replace("```", "").strip()

    return json.loads(raw_output)


def main():
    holdout_notes = load_holdout_notes()
    eval_set = generate_eval_set(holdout_notes, n_questions=10)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(eval_set, file, indent=2, ensure_ascii=False)

    print(f"Saved leakage-controlled eval set to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()