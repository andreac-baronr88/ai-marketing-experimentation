
"""
Multivariate Marketing Experimentation.

Implements a balanced 2x2 factorial experiment
to evaluate advertising creative, landing page
optimization, and interaction effects.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

RANDOM_SEED = 42
CUSTOMERS_PER_GROUP = 10000


def generate_factorial_experiment(
    customers_per_group=CUSTOMERS_PER_GROUP,
    seed=RANDOM_SEED
):
    """Generate a balanced randomized factorial experiment."""

    rng = np.random.default_rng(seed)

    assignments = np.repeat(
        np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ]),
        customers_per_group,
        axis=0
    )

    rng.shuffle(assignments)

    creative = assignments[:, 0]
    landing_page = assignments[:, 1]

    n_customers = len(assignments)

    # Simulated conversion probability
    baseline = 0.07

    creative_effect = 0.012
    landing_effect = 0.018
    interaction_effect = 0.015

    conversion_probability = np.clip(
        baseline
        + creative * creative_effect
        + landing_page * landing_effect
        + creative * landing_page * interaction_effect,
        0,
        1
    )

    converted = rng.binomial(
        1,
        conversion_probability
    )

    order_value = rng.lognormal(
        mean=4.2,
        sigma=0.45,
        size=n_customers
    )

    revenue = np.round(
        converted * order_value,
        2
    )

    df = pd.DataFrame({
        "customer_id": np.arange(
            1, n_customers + 1
        ),
        "creative": creative,
        "landing_page": landing_page,
        "converted": converted,
        "revenue": revenue
    })

    df["experiment_group"] = np.select(
        [
            (creative == 0) & (landing_page == 0),
            (creative == 0) & (landing_page == 1),
            (creative == 1) & (landing_page == 0),
            (creative == 1) & (landing_page == 1)
        ],
        [
            "A - Control",
            "B - Landing Page",
            "C - Ad Creative",
            "D - Combined"
        ],
        default="Unknown"
    )

    return df


def analyze_factorial_experiment(df):
    """Estimate main and interaction effects."""

    model = smf.ols(
        formula=(
            "converted ~ creative "
            "+ landing_page "
            "+ creative:landing_page"
        ),
        data=df
    ).fit(cov_type="HC3")

    confidence_intervals = model.conf_int()

    effects = pd.DataFrame({
        "coefficient": model.params,
        "effect_pp": model.params * 100,
        "standard_error": model.bse,
        "p_value": model.pvalues,
        "ci_lower_pp": confidence_intervals[0] * 100,
        "ci_upper_pp": confidence_intervals[1] * 100
    })

    effects["statistically_significant"] = (
        effects["p_value"] < 0.05
    )

    return model, effects


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_factorial_experiment()

    df.to_csv(
        DATA_DIR / "multivariate_experiment.csv",
        index=False
    )

    group_summary = df.groupby(
        "experiment_group"
    ).agg(
        customers=("customer_id", "count"),
        conversions=("converted", "sum"),
        conversion_rate=("converted", "mean"),
        total_revenue=("revenue", "sum")
    ).reset_index()

    baseline_rate = group_summary.loc[
        group_summary["experiment_group"] == "A - Control",
        "conversion_rate"
    ].iloc[0]

    group_summary["absolute_lift_pp"] = (
        group_summary["conversion_rate"]
        - baseline_rate
    ) * 100

    group_summary["relative_lift_pct"] = (
        group_summary["conversion_rate"]
        / baseline_rate - 1
    ) * 100

    model, effects = analyze_factorial_experiment(df)

    group_summary.to_csv(
        OUTPUT_DIR / "multivariate_group_results.csv",
        index=False
    )

    effects.to_csv(
        OUTPUT_DIR / "multivariate_effects.csv"
    )

    print("\nMULTIVARIATE MARKETING EXPERIMENT")
    print("=" * 70)

    print(f"Total customers: {len(df):,}")
    print("Experimental design: 2x2 factorial")

    print("\nGROUP PERFORMANCE")
    print("-" * 70)
    print(group_summary.round(4).to_string(index=False))

    print("\nMAIN AND INTERACTION EFFECTS")
    print("-" * 70)
    print(effects.round(6).to_string())

    print("\nREGRESSION SUMMARY")
    print(model.summary())

    print("\nResults exported successfully.")


if __name__ == "__main__":
    main()
