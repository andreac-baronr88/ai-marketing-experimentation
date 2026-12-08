
"""
Synthetic Marketing Experiment Data Generator.

Simulates randomized advertising experiments to measure
conversion lift, incremental revenue and marketing ROI.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42
N_CUSTOMERS = 30000

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def generate_marketing_data(
    n_customers=N_CUSTOMERS,
    seed=RANDOM_SEED
):
    rng = np.random.default_rng(seed)

    platforms = rng.choice(
        ["Google Ads", "Meta Ads", "TikTok Ads"],
        size=n_customers,
        p=[0.40, 0.35, 0.25]
    )

    segments = rng.choice(
        ["New", "Returning", "High Value"],
        size=n_customers,
        p=[0.60, 0.30, 0.10]
    )

    # Randomized treatment assignment
    treatment = rng.binomial(
        1, 0.50, size=n_customers
    )

    # Baseline conversion probability
    baseline = np.select(
        [
            segments == "New",
            segments == "Returning",
            segments == "High Value"
        ],
        [0.04, 0.09, 0.16]
    )

    # Simulated incremental treatment effects
    platform_effect = np.select(
        [
            platforms == "Google Ads",
            platforms == "Meta Ads",
            platforms == "TikTok Ads"
        ],
        [0.025, 0.018, 0.010]
    )

    conversion_probability = np.clip(
        baseline + treatment * platform_effect,
        0,
        1
    )

    converted = rng.binomial(
        1, conversion_probability
    )

    order_value = rng.lognormal(
        mean=4.2,
        sigma=0.45,
        size=n_customers
    )

    revenue = np.round(
        converted * order_value, 2
    )

    platform_cost = np.select(
        [
            platforms == "Google Ads",
            platforms == "Meta Ads",
            platforms == "TikTok Ads"
        ],
        [1.80, 1.25, 0.80]
    )

    advertising_cost = np.round(
        treatment
        * platform_cost
        * rng.uniform(0.8, 1.2, n_customers),
        2
    )

    experiment_date = (
        pd.Timestamp("2026-01-01")
        + pd.to_timedelta(
            rng.integers(0, 90, n_customers),
            unit="D"
        )
    )

    df = pd.DataFrame({
        "customer_id": np.arange(
            1, n_customers + 1
        ),
        "experiment_date": experiment_date,
        "platform": platforms,
        "customer_segment": segments,
        "treatment": treatment,
        "experiment_group": np.where(
            treatment == 1,
            "Treatment",
            "Control"
        ),
        "converted": converted,
        "revenue": revenue,
        "advertising_cost": advertising_cost
    })

    return df


def main():
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = generate_marketing_data()

    output_path = (
        DATA_DIR / "marketing_experiment.csv"
    )

    df.to_csv(output_path, index=False)

    summary = df.groupby(
        ["platform", "experiment_group"]
    ).agg(
        customers=("customer_id", "count"),
        conversion_rate=("converted", "mean"),
        total_revenue=("revenue", "sum"),
        total_cost=("advertising_cost", "sum")
    )

    print("Dataset generated successfully.")
    print(f"Total observations: {len(df):,}")
    print(f"Output: {output_path}")
    print(summary.round(4))


if __name__ == "__main__":
    main()
