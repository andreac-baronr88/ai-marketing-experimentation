"""Unit tests for randomized marketing experiments."""

import numpy as np
import pandas as pd
import pytest

from src.ab_testing import analyze_platform


@pytest.fixture
def experiment_data():
    n = 1000

    control = pd.DataFrame({
        "platform": ["Meta Ads"] * n,
        "treatment": [0] * n,
        "converted": [1] * 100 + [0] * 900,
        "revenue": [50.0] * 100 + [0.0] * 900,
        "advertising_cost": [0.0] * n
    })

    treatment = pd.DataFrame({
        "platform": ["Meta Ads"] * n,
        "treatment": [1] * n,
        "converted": [1] * 150 + [0] * 850,
        "revenue": [50.0] * 150 + [0.0] * 850,
        "advertising_cost": [1.0] * n
    })

    return pd.concat(
        [control, treatment],
        ignore_index=True
    )


def test_conversion_rates(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["control_conversion_rate"] == pytest.approx(0.10)
    assert result["treatment_conversion_rate"] == pytest.approx(0.15)


def test_conversion_lift(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["absolute_lift_pp"] == pytest.approx(5.0)
    assert result["relative_lift_pct"] == pytest.approx(50.0)


def test_incremental_conversions(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["incremental_conversions"] == pytest.approx(50.0)


def test_incremental_revenue(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["incremental_revenue"] == pytest.approx(2500.0)


def test_incremental_roas(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["incremental_roas"] == pytest.approx(2.5)


def test_statistical_significance(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["p_value"] < 0.05


def test_confidence_interval(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert (
        result["ci_lower_pp"]
        < result["absolute_lift_pp"]
        < result["ci_upper_pp"]
    )


def test_balanced_randomization(experiment_data):
    result = analyze_platform(experiment_data, "Meta Ads")
    assert result["srm_p_value"] == pytest.approx(1.0)


def test_zero_ad_cost(experiment_data):
    experiment_data["advertising_cost"] = 0.0
    result = analyze_platform(experiment_data, "Meta Ads")
    assert np.isnan(result["incremental_roas"])
