
"""
SQL Marketing Analytics and Cross-Validation.

Advanced marketing measurement using DuckDB,
SQL, data quality checks and statistical validation.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
OUTPUT_DIR = ROOT_DIR / "outputs"


def validate_data(con):
    """Validate experimental data quality."""

    quality = con.execute("""
        SELECT
            COUNT(*) AS total_rows,

            COUNT(DISTINCT customer_id)
                AS unique_customers,

            COUNT(*) FILTER (
                WHERE customer_id IS NULL
            ) AS missing_customer_ids,

            COUNT(*) FILTER (
                WHERE treatment IS NULL
                OR treatment NOT IN (0, 1)
            ) AS invalid_treatment,

            COUNT(*) FILTER (
                WHERE converted IS NULL
                OR converted NOT IN (0, 1)
            ) AS invalid_conversion,

            COUNT(*) FILTER (
                WHERE revenue IS NULL
                OR advertising_cost IS NULL
                OR revenue < 0
                OR advertising_cost < 0
                OR NOT isfinite(revenue)
                OR NOT isfinite(advertising_cost)
            ) AS invalid_financial_values,

            COUNT(*) FILTER (
                WHERE platform IS NULL
                OR platform NOT IN (
                    'Google Ads',
                    'Meta Ads',
                    'TikTok Ads'
                )
            ) AS invalid_platform

        FROM marketing_data
    """).df()

    row = quality.iloc[0]

    if row["total_rows"] == 0:
        raise ValueError("Empty marketing dataset.")

    if row["total_rows"] != row["unique_customers"]:
        raise ValueError("Duplicate or missing customer IDs.")

    checks = [
        "missing_customer_ids",
        "invalid_treatment",
        "invalid_conversion",
        "invalid_financial_values",
        "invalid_platform"
    ]

    for check in checks:

        if row[check] > 0:
            raise ValueError(
                f"Data quality check failed: {check}"
            )

    return quality


def calculate_segment_performance(con):
    """Analyze customer segments using window functions."""

    return con.execute("""
        WITH segment_metrics AS (

            SELECT
                platform,
                customer_segment,
                experiment_group,
                COUNT(*) AS customers,
                SUM(converted) AS conversions,
                AVG(converted) AS conversion_rate,
                SUM(revenue) AS total_revenue

            FROM marketing_data

            GROUP BY
                platform,
                customer_segment,
                experiment_group
        )

        SELECT
            *,

            DENSE_RANK() OVER (
                PARTITION BY
                    platform,
                    experiment_group
                ORDER BY conversion_rate DESC
            ) AS segment_rank

        FROM segment_metrics

        ORDER BY
            platform,
            experiment_group,
            segment_rank

    """).df()


def cross_validate_results(sql_results):
    """Compare SQL metrics against Python results."""

    python_results = pd.read_csv(
        OUTPUT_DIR / "ab_test_results.csv"
    )

    merged = sql_results.merge(
        python_results,
        on="platform",
        suffixes=("_sql", "_python"),
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError("Platform mismatch detected.")

    metrics = [
        "control_conversion_rate",
        "treatment_conversion_rate",
        "absolute_lift_pp",
        "relative_lift_pct",
        "incremental_conversions",
        "incremental_revenue",
        "incremental_cost",
        "incremental_roas"
    ]

    records = []

    for metric in metrics:

        sql_values = merged[f"{metric}_sql"]
        python_values = merged[f"{metric}_python"]

        passed = np.allclose(
            sql_values,
            python_values,
            rtol=1e-8,
            atol=1e-6,
            equal_nan=False
        )

        max_difference = (
            sql_values - python_values
        ).abs().max()

        records.append({
            "metric": metric,
            "max_absolute_difference": max_difference,
            "validation_passed": bool(passed)
        })

    return pd.DataFrame(records)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = pd.read_csv(
        DATA_DIR / "marketing_experiment.csv"
    )

    con = duckdb.connect(":memory:")

    try:

        con.register(
            "marketing_data",
            dataset
        )

        quality = validate_data(con)

        query = (
            SQL_DIR / "marketing_performance.sql"
        ).read_text(encoding="utf-8")

        performance = con.execute(query).df()

        segments = calculate_segment_performance(con)

        validation = cross_validate_results(
            performance
        )

        quality.to_csv(
            OUTPUT_DIR / "sql_data_quality.csv",
            index=False
        )

        performance.to_csv(
            OUTPUT_DIR / "sql_marketing_performance.csv",
            index=False
        )

        segments.to_csv(
            OUTPUT_DIR / "sql_segment_performance.csv",
            index=False
        )

        validation.to_csv(
            OUTPUT_DIR / "sql_python_validation.csv",
            index=False
        )

        print("\nSQL MARKETING ANALYTICS")
        print("=" * 65)

        print("\nDATA QUALITY")
        print(quality.to_string(index=False))

        print("\nCHANNEL PERFORMANCE")

        print(
            performance[[
                "platform",
                "relative_lift_pct",
                "incremental_revenue",
                "incremental_roas",
                "efficiency_rank"
            ]].round(4).to_string(index=False)
        )

        print("\nSQL VS PYTHON VALIDATION")
        print(validation.to_string(index=False))

        if not validation["validation_passed"].all():
            raise AssertionError(
                "SQL and Python results differ."
            )

        print("\nAll SQL validation checks passed.")
        print("Results exported successfully.")

    finally:

        con.close()


if __name__ == "__main__":
    main()
