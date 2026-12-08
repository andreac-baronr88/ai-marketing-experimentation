
"""
Marketing A/B Testing and Incrementality Analysis.

Evaluate randomized advertising experiments using
statistical inference and incremental business metrics.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import chisquare
from statsmodels.stats.proportion import (
    proportions_ztest,
    confint_proportions_2indep
)
from statsmodels.stats.multitest import multipletests


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT_DIR / "data" / "marketing_experiment.csv"
)

OUTPUT_DIR = ROOT_DIR / "outputs"

ALPHA = 0.05


def analyze_platform(df, platform):
    """Evaluate treatment versus control by platform."""

    data = df[df["platform"] == platform]

    control = data[data["treatment"] == 0]
    treatment = data[data["treatment"] == 1]

    n_control = len(control)
    n_treatment = len(treatment)

    conversions_control = control["converted"].sum()
    conversions_treatment = treatment["converted"].sum()

    rate_control = control["converted"].mean()
    rate_treatment = treatment["converted"].mean()

    # Absolute and relative treatment effects
    absolute_lift = rate_treatment - rate_control

    relative_lift = (
        absolute_lift / rate_control
        if rate_control > 0
        else np.nan
    )

    # Two-sided hypothesis test
    z_stat, p_value = proportions_ztest(
        count=[
            conversions_treatment,
            conversions_control
        ],
        nobs=[n_treatment, n_control],
        alternative="two-sided"
    )

    # Newcombe confidence interval for rate difference
    ci_lower, ci_upper = confint_proportions_2indep(
        count1=conversions_treatment,
        nobs1=n_treatment,
        count2=conversions_control,
        nobs2=n_control,
        method="newcomb",
        compare="diff",
        alpha=ALPHA
    )

    # Sample Ratio Mismatch check
    total_customers = n_control + n_treatment

    _, srm_p_value = chisquare(
        f_obs=[n_control, n_treatment],
        f_exp=[
            total_customers / 2,
            total_customers / 2
        ]
    )

    # Incremental conversions
    incremental_conversions = (
        absolute_lift * n_treatment
    )

    # Revenue per randomized customer
    revenue_control = control["revenue"].mean()
    revenue_treatment = treatment["revenue"].mean()

    incremental_revenue = (
        revenue_treatment - revenue_control
    ) * n_treatment

    # Incremental advertising cost
    incremental_cost = (
        treatment["advertising_cost"].mean()
        - control["advertising_cost"].mean()
    ) * n_treatment

    incremental_roas = (
        incremental_revenue / incremental_cost
        if incremental_cost > 0
        else np.nan
    )

    return {
        "platform": platform,
        "control_customers": n_control,
        "treatment_customers": n_treatment,
        "control_conversion_rate": rate_control,
        "treatment_conversion_rate": rate_treatment,
        "absolute_lift_pp": absolute_lift * 100,
        "relative_lift_pct": relative_lift * 100,
        "z_statistic": z_stat,
        "p_value": p_value,
        "ci_lower_pp": ci_lower * 100,
        "ci_upper_pp": ci_upper * 100,
        "srm_p_value": srm_p_value,
        "incremental_conversions": incremental_conversions,
        "incremental_revenue": incremental_revenue,
        "incremental_cost": incremental_cost,
        "incremental_roas": incremental_roas
    }


def main():

    df = pd.read_csv(DATA_PATH)

    if not df["customer_id"].is_unique:
        raise ValueError("Duplicate customer IDs detected.")

    results = pd.DataFrame([
        analyze_platform(df, platform)
        for platform in sorted(df["platform"].unique())
    ])

    # Control family-wise error across platform tests
    rejected, adjusted_p, _, _ = multipletests(
        results["p_value"],
        alpha=ALPHA,
        method="holm"
    )

    results["adjusted_p_value"] = adjusted_p
    results["statistically_significant"] = rejected

    results["srm_detected"] = (
        results["srm_p_value"] < 0.01
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "ab_test_results.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nMARKETING A/B TEST RESULTS")
    print("=" * 65)

    for _, row in results.iterrows():

        print(f"\nPlatform: {row['platform']}")

        print(
            f"Control conversion: "
            f"{row['control_conversion_rate']:.2%}"
        )

        print(
            f"Treatment conversion: "
            f"{row['treatment_conversion_rate']:.2%}"
        )

        print(
            f"Relative lift: "
            f"{row['relative_lift_pct']:.2f}%"
        )

        print(
            f"95% confidence interval: "
            f"[{row['ci_lower_pp']:.2f}, "
            f"{row['ci_upper_pp']:.2f}] pp"
        )

        print(
            f"Adjusted p-value: "
            f"{row['adjusted_p_value']:.6f}"
        )

        print(
            f"Statistically significant: "
            f"{row['statistically_significant']}"
        )

        print(
            f"Sample ratio mismatch: "
            f"{row['srm_detected']}"
        )

        print(
            f"Incremental conversions: "
            f"{row['incremental_conversions']:.2f}"
        )

        print(
            f"Incremental revenue: "
            f"${row['incremental_revenue']:,.2f}"
        )

        print(
            f"Incremental ROAS: "
            f"{row['incremental_roas']:.2f}x"
        )

        print("-" * 65)

    print(f"\nResults exported to: {output_path}")


if __name__ == "__main__":
    main()
