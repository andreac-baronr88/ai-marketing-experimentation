
"""
AI Evaluation and Marketing Guardrails.

Validate structured AI recommendations against
statistical evidence and business decision rules.

Author: Andrea Camila Baron Ruiz
"""

import json
import math
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"


def load_validated_metrics():

    evidence_path = OUTPUT_DIR / "ai_evidence.json"

    with evidence_path.open(
        "r", encoding="utf-8"
    ) as file:
        evidence = json.load(file)

    records = []

    for row in evidence["ab_testing"]:

        roas = float(row["incremental_roas"])

        if not math.isfinite(roas):
            raise ValueError("Invalid iROAS value.")

        records.append({
            "platform": row["platform"],
            "incremental_roas": round(roas, 2),
            "relative_lift_pct": round(
                row["relative_lift_pct"], 2
            ),
            "incremental_revenue": round(
                row["incremental_revenue"], 2
            ),
            "adjusted_p_value":
                row["adjusted_p_value"],
            "statistically_significant":
                row["statistically_significant"],
            "srm_detected": row["srm_detected"]
        })

    return records


def determine_recommendation(row):

    if row["srm_detected"]:
        return "Investigate experiment quality"

    if not row["statistically_significant"]:
        return "Collect additional evidence"

    if row["incremental_roas"] < 1:
        return "Review campaign efficiency"

    return "Evaluate controlled scaling"


def build_validated_insights():

    metrics = load_validated_metrics()

    ranked = sorted(
        metrics,
        key=lambda row: row["incremental_roas"],
        reverse=True
    )

    for row in ranked:
        row["recommendation"] = (
            determine_recommendation(row)
        )

    return ranked


def validate_ai_selection(selection, evidence):

    expected = max(
        evidence,
        key=lambda row: row["incremental_roas"]
    )

    if not isinstance(selection, dict):
        return False

    platform = selection.get("platform")
    recommendation = selection.get("recommendation")

    return (
        platform == expected["platform"]
        and recommendation
        == determine_recommendation(expected)
    )


def main():

    evidence = build_validated_insights()

    print("\nAI MARKETING VALIDATION")
    print("=" * 60)

    for row in evidence:

        print(f"\nPlatform: {row['platform']}")

        print(
            f"Verified iROAS: "
            f"{row['incremental_roas']:.2f}x"
        )

        print(
            f"Verified conversion lift: "
            f"{row['relative_lift_pct']:.2f}%"
        )

        print(
            f"Recommendation: "
            f"{row['recommendation']}"
        )

    valid_example = {
        "platform": evidence[0]["platform"],
        "recommendation":
            evidence[0]["recommendation"]
    }

    invalid_example = {
        "platform": "Unknown platform",
        "recommendation": "Increase budget immediately"
    }

    assert validate_ai_selection(
        valid_example, evidence
    )

    assert not validate_ai_selection(
        invalid_example, evidence
    )

    output_path = (
        OUTPUT_DIR / "validated_ai_evidence.json"
    )

    output_path.write_text(
        json.dumps(
            evidence,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nValidation checks passed.")
    print(f"Validated evidence saved to: {output_path}")


if __name__ == "__main__":
    main()
