
"""
Unit tests for marketing experiment design.

Author: Andrea Camila Baron Ruiz
"""

import pytest

from src.experiment_design import (
    calculate_sample_size,
    calculate_statistical_power
)


def test_required_sample_size():

    result = calculate_sample_size(
        baseline_rate=0.07,
        minimum_detectable_lift=0.20
    )

    assert result == 5681


def test_higher_power_requires_larger_sample():

    n80 = calculate_sample_size(
        0.07, 0.20, power=0.80
    )

    n90 = calculate_sample_size(
        0.07, 0.20, power=0.90
    )

    assert n90 > n80


def test_smaller_effect_requires_larger_sample():

    small_effect = calculate_sample_size(
        0.07, 0.10
    )

    large_effect = calculate_sample_size(
        0.07, 0.30
    )

    assert small_effect > large_effect


def test_power_increases_with_sample_size():

    low_power = calculate_statistical_power(
        0.07, 0.084, 1000
    )

    high_power = calculate_statistical_power(
        0.07, 0.084, 10000
    )

    assert high_power > low_power


def test_required_sample_achieves_target_power():

    sample = calculate_sample_size(
        0.07, 0.20
    )

    power = calculate_statistical_power(
        0.07, 0.084, sample
    )

    assert power >= 0.80


@pytest.mark.parametrize(
    "baseline,lift",
    [
        (0, 0.20),
        (-0.10, 0.20),
        (0.07, 0),
        (0.07, -0.20),
        (0.90, 0.50)
    ]
)
def test_invalid_experiment_inputs(baseline, lift):

    with pytest.raises(ValueError):

        calculate_sample_size(
            baseline, lift
        )
