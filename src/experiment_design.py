
"""
Marketing Experiment Design and Statistical Power.

Calculate sample size and statistical power for
randomized marketing experiments.

Author: Andrea Camila Baron Ruiz
"""

import math

from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def calculate_sample_size(
    baseline_rate,
    minimum_detectable_lift,
    alpha=0.05,
    power=0.80
):
    """
    Calculate required customers per experimental group.

    minimum_detectable_lift represents relative lift.
    """

    treatment_rate = baseline_rate * (
        1 + minimum_detectable_lift
    )

    if not 0 < baseline_rate < treatment_rate < 1:
        raise ValueError(
            "Invalid baseline or treatment conversion rate."
        )

    effect_size = proportion_effectsize(
        treatment_rate,
        baseline_rate
    )

    analysis = NormalIndPower()

    sample_size = analysis.solve_power(
        effect_size=effect_size,
        power=power,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided"
    )

    return math.ceil(sample_size)


def calculate_statistical_power(
    baseline_rate,
    treatment_rate,
    sample_size,
    alpha=0.05
):
    """Estimate power for a balanced experiment."""

    effect_size = abs(
        proportion_effectsize(
            treatment_rate,
            baseline_rate
        )
    )

    analysis = NormalIndPower()

    return analysis.power(
        effect_size=effect_size,
        nobs1=sample_size,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided"
    )


def main():

    baseline = 0.07
    target_lift = 0.20
    alpha = 0.05
    target_power = 0.80

    required_sample = calculate_sample_size(
        baseline_rate=baseline,
        minimum_detectable_lift=target_lift,
        alpha=alpha,
        power=target_power
    )

    treatment_rate = baseline * (1 + target_lift)

    print("\nMARKETING EXPERIMENT DESIGN")
    print("=" * 50)

    print(f"Baseline conversion: {baseline:.2%}")
    print(f"Target conversion: {treatment_rate:.2%}")
    print(f"Minimum relative lift: {target_lift:.2%}")
    print(f"Significance level: {alpha:.2%}")
    print(f"Target power: {target_power:.2%}")

    print(
        f"\nRequired customers per group: "
        f"{required_sample:,}"
    )

    print(
        f"Total required customers: "
        f"{required_sample * 2:,}"
    )

    print("\nPOWER SENSITIVITY ANALYSIS")
    print("-" * 50)

    for sample in [1000, 2500, 5000, 7500, 10000]:

        estimated_power = calculate_statistical_power(
            baseline_rate=baseline,
            treatment_rate=treatment_rate,
            sample_size=sample,
            alpha=alpha
        )

        print(
            f"Customers per group: {sample:>6,} "
            f"| Power: {estimated_power:.2%}"
        )


if __name__ == "__main__":
    main()

