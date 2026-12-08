
"""
Integration tests for the local AI marketing copilot.

Mocked LLM responses validate the decision pipeline
without requiring Ollama or paid API services.

Author: Andrea Camila Baron Ruiz
"""

from unittest.mock import patch

from urllib.error import URLError

from src.marketing_copilot import (
    generate_validated_recommendation
)


def test_valid_llm_response():

    selection = {
        "platform": "Meta Ads",
        "recommendation":
            "Evaluate controlled scaling"
    }

    with patch(
        "src.marketing_copilot.request_ai_selection",
        return_value=selection
    ):

        result = generate_validated_recommendation()

    assert result["ai_validated"] is True

    assert result["platform"] == "Meta Ads"

    assert result["source"] == (
        "Validated local LLM selection"
    )


def test_invalid_llm_response_uses_fallback():

    selection = {
        "platform": "TikTok Ads",
        "recommendation":
            "Increase budget immediately"
    }

    with patch(
        "src.marketing_copilot.request_ai_selection",
        return_value=selection
    ):

        result = generate_validated_recommendation()

    assert result["ai_validated"] is False

    assert result["platform"] == "Meta Ads"

    assert result["source"] == (
        "Deterministic statistical fallback"
    )


def test_unavailable_llm_uses_fallback():

    with patch(
        "src.marketing_copilot.request_ai_selection",
        side_effect=URLError("Server unavailable")
    ):

        result = generate_validated_recommendation()

    assert result["ai_validated"] is False

    assert result["platform"] == "Meta Ads"


def test_numerical_metrics_remain_grounded():

    selection = {
        "platform": "Meta Ads",
        "recommendation":
            "Evaluate controlled scaling",
        "incremental_roas": 999
    }

    with patch(
        "src.marketing_copilot.request_ai_selection",
        return_value=selection
    ):

        result = generate_validated_recommendation()

    assert result["incremental_roas"] == 1.37

    assert result["incremental_roas"] != 999


def test_methodological_limitations_included():

    with patch(
        "src.marketing_copilot.request_ai_selection",
        return_value={}
    ):

        result = generate_validated_recommendation()

    assert "Synthetic" in result["limitations"]

    assert "profitability" in result["limitations"]
