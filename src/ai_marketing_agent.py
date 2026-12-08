
"""
AI-Powered Marketing Analytics Assistant.

Transforms statistical experiment results into
evidence-based executive marketing recommendations.

Author: Andrea Camila Baron Ruiz
"""

import os
import json
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
from openai import OpenAI


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"

load_dotenv(ROOT_DIR / ".env")


SYSTEM_PROMPT = """
You are a Senior Marketing Data Scientist.

Interpret the supplied statistical results and
generate actionable executive recommendations.

Rules:
1. Use only the supplied analytical evidence.
2. Never invent metrics or experimental results.
3. Distinguish statistical significance from
   business significance.
4. Explain uncertainty and methodological limitations.
5. Do not interpret non-significant results as
   proof of no treatment effect.
6. Distinguish randomized experiments from
   observational causal inference.
7. Do not equate incremental ROAS with profit.
8. Clearly state that the data is synthetic.
9. Recommend additional experiments when needed.

Structure the report as:

- Executive Summary
- Advertising Platform Performance
- Statistical Evidence
- Multivariate Experiment Findings
- Causal Inference Findings
- Budget Recommendations
- Methodological Limitations
- Recommended Next Experiments

Write in professional business English.
"""


def load_experimental_results():
    """Load structured statistical evidence."""

    files = {
        "ab_testing": "ab_test_results.csv",
        "multivariate_groups":
            "multivariate_group_results.csv",
        "multivariate_effects":
            "multivariate_effects.csv",
        "difference_in_differences":
            "causal_inference_results.csv",
        "propensity_score_matching":
            "psm_results.csv",
        "covariate_balance":
            "psm_covariate_balance.csv"
    }

    evidence = {}

    for name, filename in files.items():

        path = OUTPUT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing analytical output: {path}"
            )

        df = pd.read_csv(path)

        evidence[name] = json.loads(
            df.to_json(orient="records")
        )

    return evidence


def generate_ai_report(evidence):
    """Generate an executive report using an LLM."""

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL")

    if not api_key or not model:
        raise ValueError(
            "Configure OPENAI_API_KEY and "
            "OPENAI_MODEL before running live mode."
        )

    client = OpenAI(api_key=api_key)

    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=(
            "Analyze the following synthetic "
            "marketing experiment results:\n\n"
            + json.dumps(evidence, indent=2)
        )
    )

    return response.output_text


def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    evidence = load_experimental_results()

    evidence_path = (
        OUTPUT_DIR / "ai_evidence.json"
    )

    with evidence_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            evidence,
            file,
            indent=2,
            allow_nan=False
        )

    print("\nAI MARKETING ANALYST")
    print("=" * 60)

    print(
        f"Analytical datasets loaded: "
        f"{len(evidence)}"
    )

    print(
        f"Structured evidence exported to: "
        f"{evidence_path}"
    )

    if not os.getenv("OPENAI_API_KEY"):

        print("\nEVIDENCE PREPARATION MODE")
        print("Statistical evidence prepared successfully.")
        print("No API request was made.")
        print("Configure API credentials to enable AI reports.")

        return

    report = generate_ai_report(evidence)

    report_path = (
        OUTPUT_DIR / "ai_executive_report.md"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\nAI EXECUTIVE REPORT")
    print("=" * 60)

    print(report)

    print(
        f"\nReport exported to: {report_path}"
    )


if __name__ == "__main__":
    main()
