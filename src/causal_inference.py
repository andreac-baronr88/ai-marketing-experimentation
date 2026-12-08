
"""
Marketing Causal Inference and Difference-in-Differences.

Evaluate the incremental impact of a marketing intervention
using a simulated regional quasi-experimental design.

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
N_REGIONS = 40
N_WEEKS = 24
INTERVENTION_WEEK = 12


def generate_regional_data(seed=RANDOM_SEED):
    """Generate a synthetic regional marketing panel."""

    rng = np.random.default_rng(seed)

    records = []

    for region in range(N_REGIONS):

        treated = int(region < N_REGIONS / 2)

        regional_baseline = rng.normal(
            5000, 600
        )

        for week in range(N_WEEKS):

            post = int(
                week >= INTERVENTION_WEEK
            )

            treatment_effect = (
                treated * post * 850
            )

            common_trend = week * 45

            seasonality = (
                200 * np.sin(week / 3)
            )

            noise = rng.normal(
                0, 300
            )

            revenue = (
                regional_baseline
                + common_trend
                + seasonality
                + treatment_effect
                + noise
            )

            records.append({
                "region_id": region,
                "week": week,
                "treated": treated,
                "post": post,
                "treated_post": treated * post,
                "revenue": round(revenue, 2)
            })

    return pd.DataFrame(records)


def estimate_did(df):
    """Estimate DiD with region and week fixed effects."""

    model = smf.ols(
        formula=(
            "revenue ~ treated_post "
            "+ C(region_id) + C(week)"
        ),
        data=df
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": df["region_id"]
        }
    )

    return model


def check_parallel_trends(df):
    """Assess differential trends before intervention."""

    pre_period = df[
        df["post"] == 0
    ].copy()

    model = smf.ols(
        formula=(
            "revenue ~ treated:week "
            "+ C(region_id) + C(week)"
        ),
        data=pre_period
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": pre_period["region_id"]
        }
    )

    return {
        "pre_trend_coefficient": float(
            model.params["treated:week"]
        ),
        "pre_trend_p_value": float(
            model.pvalues["treated:week"]
        )
    }


def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = generate_regional_data()

    df.to_csv(
        DATA_DIR / "regional_marketing_panel.csv",
        index=False
    )

    model = estimate_did(df)

    effect = float(
        model.params["treated_post"]
    )

    p_value = float(
        model.pvalues["treated_post"]
    )

    ci = model.conf_int().loc[
        "treated_post"
    ]

    trends = check_parallel_trends(df)

    treated_regions = df.loc[
        df["treated"] == 1,
        "region_id"
    ].nunique()

    post_weeks = df.loc[
        df["post"] == 1,
        "week"
    ].nunique()

    total_incremental_revenue = (
        effect
        * treated_regions
        * post_weeks
    )

    results = pd.DataFrame([{
        "method": "Difference-in-Differences",
        "regions": N_REGIONS,
        "weeks": N_WEEKS,
        "estimated_weekly_effect": effect,
        "p_value": p_value,
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "pre_trend_coefficient":
            trends["pre_trend_coefficient"],
        "pre_trend_p_value":
            trends["pre_trend_p_value"],
        "total_incremental_revenue":
            total_incremental_revenue
    }])

    results.to_csv(
        OUTPUT_DIR / "causal_inference_results.csv",
        index=False
    )

    print("\nMARKETING CAUSAL INFERENCE")
    print("=" * 60)

    print(f"Total observations: {len(df):,}")
    print(f"Regions: {N_REGIONS}")
    print(f"Weeks: {N_WEEKS}")

    print("\nDIFFERENCE-IN-DIFFERENCES RESULTS")
    print("-" * 60)

    print(
        f"Estimated weekly treatment effect: "
        f"${effect:,.2f}"
    )

    print(
        f"95% confidence interval: "
        f"[${ci.iloc[0]:,.2f}, "
        f"${ci.iloc[1]:,.2f}]"
    )

    print(f"P-value: {p_value:.8f}")

    print(
        f"Statistically significant: "
        f"{p_value < 0.05}"
    )

    print("\nPARALLEL TRENDS DIAGNOSTIC")
    print("-" * 60)

    print(
        f"Pre-trend coefficient: "
        f"{trends['pre_trend_coefficient']:.4f}"
    )

    print(
        f"Pre-trend p-value: "
        f"{trends['pre_trend_p_value']:.6f}"
    )

    print(
        "A non-significant pre-trend test does not "
        "prove the parallel trends assumption."
    )

    print("\nBUSINESS IMPACT")
    print("-" * 60)

    print(
        f"Estimated total incremental revenue: "
        f"${total_incremental_revenue:,.2f}"
    )

    print("\nResults exported successfully.")


if __name__ == "__main__":
    main()
