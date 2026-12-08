"""
Unit tests for AI validation and marketing guardrails.

Author: Andrea Camila Baron Ruiz
"""

from src.ai_validation import (
    determine_recommendation,
    validate_ai_selection
)


def create_evidence():

    return [
        {
            "platform": "Meta Ads",
            "incremental_roas": 1.37,
            "statistically_significant": True,
            "srm_detected": False
        },
        {
            "platform": "Google Ads",
            "incremental_roas": 1.05,
            "statistically_significant": True,
            "srm_detected": False
        },
        {
            "platform": "TikTok Ads",
            "incremental_roas": 0.52,
            "statistically_significant": False,
            "srm_detected": False
        }
    ]


def test_controlled_scaling_recommendation():

    row = create_evidence()[0]

    assert determine_recommendation(row) == (
        "Evaluate controlled scaling"
    )


def test_inconclusive_result():

    row = create_evidence()[2]

    assert determine_recommendation(row) == (
        "Collect additional evidence"
    )


def test_sample_ratio_mismatch():

    row = create_evidence()[0]
    row["srm_detected"] = True

    assert determine_recommendation(row) == (
        "Investigate experiment quality"
    )


def test_low_incremental_roas():

    row = create_evidence()[0]
    row["incremental_roas"] = 0.80

    assert determine_recommendation(row) == (
        "Review campaign efficiency"
    )


def test_valid_ai_selection():

    selection = {
        "platform": "Meta Ads",
        "recommendation":
            "Evaluate controlled scaling"
    }

    assert validate_ai_selection(
        selection, create_evidence()
    )


def test_invalid_platform_selection():

    selection = {
        "platform": "TikTok Ads",
        "recommendation":
            "Evaluate controlled scaling"
    }

    assert not validate_ai_selection(
        selection, create_evidence()
    )


def test_unsupported_recommendation():

    selection = {
        "platform": "Meta Ads",
        "recommendation":
            "Increase budget immediately"
    }

    assert not validate_ai_selection(
        selection, create_evidence()
    )


def test_invalid_response_format():

    assert not validate_ai_selection(
        "Invalid response",
        create_evidence()
    )
