
"""
Local AI Marketing Copilot.

Generates evidence-based marketing insights using
Ollama and Qwen without paid API services.

Author: Andrea Camila Baron Ruiz
"""

import json
import urllib.request
import urllib.error

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5:0.5b"


def load_evidence():
    """Load previously calculated statistical results."""

    evidence_path = OUTPUT_DIR / "ai_evidence.json"

    with evidence_path.open(
        "r", encoding="utf-8"
    ) as file:
        return json.load(file)


def prepare_platform_evidence(evidence):
    """Extract relevant marketing metrics."""

    records = []

    for row in evidence["ab_testing"]:

        records.append({
            "platform": row["platform"],
            "relative_lift_pct": round(
                row["relative_lift_pct"], 2
            ),
            "adjusted_p_value":
                row["adjusted_p_value"],
            "statistically_significant":
                row["statistically_significant"],
            "incremental_revenue": round(
                row["incremental_revenue"], 2
            ),
            "incremental_roas": round(
                row["incremental_roas"], 2
            )
        })

    return records


def ask_marketing_agent(question):
    """Generate an answer using the local LLM."""

    evidence = load_evidence()

    platform_evidence = prepare_platform_evidence(
        evidence
    )

    system_prompt = """
You are a marketing analytics assistant.

Use only the supplied synthetic experiment results.
Do not invent metrics.
Do not confuse revenue with profit.
Do not claim significance when it is absent.
Explain uncertainty.
Recommend further testing when appropriate.
Answer in concise professional English.
"""

    prompt = (
        "Marketing experiment evidence:\n"
        + json.dumps(platform_evidence, indent=2)
        + "\n\nBusiness question:\n"
        + question
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 2048,
            "num_predict": 200
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request, timeout=180
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        return result["message"]["content"]

    except (urllib.error.URLError, TimeoutError) as error:

        raise RuntimeError(
            "Unable to connect to Ollama. "
            "Verify that ollama serve is running."
        ) from error


def main():

    question = (
        "Which advertising platform has the highest "
        "observed incremental ROAS? Explain whether "
        "the evidence supports increasing its budget."
    )

    print("\nLOCAL AI MARKETING COPILOT")
    print("=" * 60)

    print(f"\nModel: {MODEL_NAME}")
    print(f"\nQuestion: {question}")

    answer = ask_marketing_agent(question)

    print("\nAI RESPONSE")
    print("-" * 60)
    print(answer)

    report_path = OUTPUT_DIR / "local_ai_report.md"

    report_path.write_text(
        "# Local AI Marketing Analysis\n\n"
        "Synthetic data. AI output requires review.\n\n"
        f"## Business Question\n{question}\n\n"
        f"## AI Response\n{answer}\n",
        encoding="utf-8"
    )

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
