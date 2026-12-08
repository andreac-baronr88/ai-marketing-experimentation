
"""
Marketing Causal Inference with Propensity Score Matching.

Estimate promotional treatment effects in observational
marketing data and evaluate covariate balance.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

RANDOM_SEED = 42
N_CUSTOMERS = 15000

FEATURES = [
    "purchase_frequency",
    "historical_spend",
    "engagement_score",
    "customer_tenure"
]


def generate_observational_data():

    rng = np.random.default_rng(RANDOM_SEED)

    frequency = rng.poisson(5, N_CUSTOMERS)

    spend = rng.gamma(
        3, 40, N_CUSTOMERS
    )

    engagement = rng.beta(
        2, 3, N_CUSTOMERS
    )

    tenure = rng.integers(
        30, 1000, N_CUSTOMERS
    )

    # Non-random promotional targeting
    treatment_probability = expit(
        -2.2
        + 0.15 * frequency
        + 0.006 * spend
        + 1.4 * engagement
        + 0.0005 * tenure
    )

    treatment = rng.binomial(
        1, treatment_probability
    )

    # Known simulated treatment effect
    true_treatment_effect = 12.0

    revenue = (
        15
        + 2.5 * frequency
        + 0.15 * spend
        + 20 * engagement
        + 0.01 * tenure
        + true_treatment_effect * treatment
        + rng.normal(0, 10, N_CUSTOMERS)
    )

    return pd.DataFrame({
        "customer_id": np.arange(
            1, N_CUSTOMERS + 1
        ),
        "purchase_frequency": frequency,
        "historical_spend": spend,
        "engagement_score": engagement,
        "customer_tenure": tenure,
        "treatment": treatment,
        "revenue": revenue
    })


def estimate_propensity_scores(df):

    scaler = StandardScaler()

    X = scaler.fit_transform(df[FEATURES])
    y = df["treatment"]

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(X, y)

    result = df.copy()

    result["propensity_score"] = (
        model.predict_proba(X)[:, 1]
    )

    return result


def match_customers(df):

    treated = df[
        df["treatment"] == 1
    ].copy()

    control = df[
        df["treatment"] == 0
    ].copy()

    # Match on the logit of the propensity score
    for group in [treated, control]:

        score = group[
            "propensity_score"
        ].clip(1e-6, 1 - 1e-6)

        group["logit_score"] = np.log(
            score / (1 - score)
        )

    pooled_sd = np.sqrt(
        (
            treated["logit_score"].var()
            + control["logit_score"].var()
        ) / 2
    )

    caliper = 0.2 * pooled_sd

    neighbors = NearestNeighbors(
        n_neighbors=1
    )

    neighbors.fit(
        control[["logit_score"]]
    )

    distances, indices = neighbors.kneighbors(
        treated[["logit_score"]]
    )

    valid = distances.flatten() <= caliper

    matched_treated = treated.iloc[
        np.flatnonzero(valid)
    ].reset_index(drop=True)

    matched_control = control.iloc[
        indices.flatten()[valid]
    ].reset_index(drop=True)

    return matched_treated, matched_control


def standardized_mean_difference(
    treated, control, feature
):

    mean_difference = (
        treated[feature].mean()
        - control[feature].mean()
    )

    pooled_sd = np.sqrt(
        (
            treated[feature].var()
            + control[feature].var()
        ) / 2
    )

    if pooled_sd == 0:
        return np.nan

    return mean_difference / pooled_sd


def evaluate_balance(
    df, matched_treated, matched_control
):

    treated = df[df["treatment"] == 1]
    control = df[df["treatment"] == 0]

    records = []

    for feature in FEATURES:

        before = standardized_mean_difference(
            treated, control, feature
        )

        after = standardized_mean_difference(
            matched_treated,
            matched_control,
            feature
        )

        records.append({
            "feature": feature,
            "smd_before_matching": before,
            "smd_after_matching": after,
            "balanced_after_matching":
                abs(after) < 0.1
        })

    return pd.DataFrame(records)


def main():

    DATA_DIR.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = generate_observational_data()

    naive_effect = (
        df.loc[df["treatment"] == 1, "revenue"].mean()
        - df.loc[df["treatment"] == 0, "revenue"].mean()
    )

    scored = estimate_propensity_scores(df)

    matched_treated, matched_control = (
        match_customers(scored)
    )

    if len(matched_treated) == 0:
        raise ValueError("No valid matches found.")

    att = (
        matched_treated["revenue"]
        - matched_control["revenue"]
    ).mean()

    balance = evaluate_balance(
        scored,
        matched_treated,
        matched_control
    )

    results = pd.DataFrame([{
        "method": "Propensity Score Matching",
        "total_customers": len(df),
        "matched_pairs": len(matched_treated),
        "unique_matched_controls":
            matched_control["customer_id"].nunique(),
        "true_simulated_effect": 12.0,
        "naive_effect": naive_effect,
        "estimated_matched_att": att,
        "absolute_estimation_error":
            abs(att - 12.0)
    }])

    scored.to_csv(
        DATA_DIR / "observational_marketing_data.csv",
        index=False
    )

    results.to_csv(
        OUTPUT_DIR / "psm_results.csv",
        index=False
    )

    balance.to_csv(
        OUTPUT_DIR / "psm_covariate_balance.csv",
        index=False
    )

    print("\nPROPENSITY SCORE MATCHING")
    print("=" * 65)

    print(results.round(4).to_string(index=False))

    print("\nCOVARIATE BALANCE")
    print("-" * 65)

    print(balance.round(4).to_string(index=False))

    print("\nMETHODOLOGICAL LIMITATIONS")
    print("-" * 65)

    print("Matching uses replacement.")
    print("Unmatched treated customers are excluded.")
    print("Unobserved confounding may remain.")
    print("Balance does not establish causal identification.")
    print("Confidence intervals require appropriate inference.")

    print("\nResults exported successfully.")


if __name__ == "__main__":
    main()
