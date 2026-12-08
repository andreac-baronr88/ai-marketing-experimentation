
"""
Validated AI Marketing Copilot.

Combines local generative AI with deterministic
statistical evidence and recommendation guardrails.

Author: Andrea Camila Baron Ruiz
"""

import json
import urllib.request
import urllib.error

from src.ai_validation import (
    build_validated_insights,
    validate_ai_selection
)


MODEL_NAME = "qwen2.5:0.5b"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def request_ai_selection(evidence):

    prompt = (
        "Select the platform with the highest iROAS. "
        "Copy its recommendation exactly. "
        "Return only a JSON object with platform "
        "and recommendation fields.\n\n"
        + json.dumps(evidence)
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a marketing analytics "
                    "assistant. Use only the provided "
                    "evidence."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0,
            "num_ctx": 2048,
            "num_predict": 100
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

    with urllib.request.urlopen(
        request, timeout=180
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    return json.loads(
        result["message"]["content"]
    )


def generate_validated_recommendation():

    evidence = build_validated_insights()

    best_platform = evidence[0]

    fallback = {
        "platform": best_platform["platform"],
        "recommendation":
            best_platform["recommendation"]
    }

    ai_validated = False
    source = "Deterministic statistical fallback"

    try:

        selection = request_ai_selection(evidence)

        ai_validated = validate_ai_selection(
            selection,
            evidence
        )

        if ai_validated:
            source = "Validated local LLM selection"
        else:
            selection = fallback

    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
        ValueError
    ):
        selection = fallback

    return {
        "platform": selection["platform"],
        "recommendation":
            selection["recommendation"],
        "incremental_roas":
            best_platform["incremental_roas"],
        "relative_lift_pct":
            best_platform["relative_lift_pct"],
        "incremental_revenue":
            best_platform["incremental_revenue"],
        "adjusted_p_value":
            best_platform["adjusted_p_value"],
        "ai_validated": ai_validated,
        "source": source,
        "limitations": (
            "Synthetic experiment results. "
            "Incremental ROAS does not measure "
            "net profitability. Revenue uncertainty "
            "and contribution margins must be "
            "evaluated before reallocating budget."
        )
    }


def main():

    result = generate_validated_recommendation()

    print("\nVALIDATED AI MARKETING COPILOT")
    print("=" * 60)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
