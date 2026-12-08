
"""
Spark Marketing Analytics and Cross-Engine Validation.

Processes synthetic marketing experiment data using
PySpark and Spark SQL, and validates results against
Python and DuckDB.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
OUTPUT_DIR = ROOT_DIR / "outputs"


METRICS = [
    "control_conversion_rate",
    "treatment_conversion_rate",
    "absolute_lift_pp",
    "relative_lift_pct",
    "incremental_conversions",
    "incremental_revenue",
    "incremental_cost",
    "incremental_roas"
]


def create_spark_session():
    """Create a lightweight local Spark session."""

    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("MarketingIntelligence")
        .config("spark.driver.memory", "512m")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


def load_marketing_data(spark):
    """Load marketing data with an explicit schema."""

    schema = """
        customer_id LONG,
        experiment_date DATE,
        platform STRING,
        customer_segment STRING,
        treatment INT,
        experiment_group STRING,
        converted INT,
        revenue DOUBLE,
        advertising_cost DOUBLE
    """

    df = (
        spark.read
        .option("header", True)
        .option("mode", "FAILFAST")
        .schema(schema)
        .csv(str(DATA_DIR / "marketing_experiment.csv"))
    )

    return df


def validate_data(df):
    """Validate customer identifiers and experiment fields."""

    quality = df.agg(
        F.count("*").alias("total_rows"),

        F.countDistinct("customer_id").alias(
            "unique_customers"
        ),

        F.sum(
            F.when(
                F.col("customer_id").isNull(),
                1
            ).otherwise(0)
        ).alias("missing_customer_ids"),

        F.sum(
            F.when(
                F.col("treatment").isNull()
                | ~F.col("treatment").isin(0, 1),
                1
            ).otherwise(0)
        ).alias("invalid_treatment"),

        F.sum(
            F.when(
                F.col("converted").isNull()
                | ~F.col("converted").isin(0, 1),
                1
            ).otherwise(0)
        ).alias("invalid_conversion"),

        F.sum(
            F.when(
                F.col("revenue").isNull()
                | F.col("advertising_cost").isNull()
                | F.isnan("revenue")
                | F.isnan("advertising_cost")
                | (F.abs(F.col("revenue")) == float("inf"))
                | (F.abs(F.col("advertising_cost")) == float("inf"))
                | (F.col("revenue") < 0)
                | (F.col("advertising_cost") < 0),
                1
            ).otherwise(0)
        ).alias("invalid_financial_values"),

        F.sum(
            F.when(
                F.col("platform").isNull()
                | ~F.col("platform").isin(
                    "Google Ads",
                    "Meta Ads",
                    "TikTok Ads"
                ),
                1
            ).otherwise(0)
        ).alias("invalid_platform")

    ).first().asDict()

    if quality["total_rows"] == 0:
        raise ValueError("Empty marketing dataset.")

    if quality["total_rows"] != quality["unique_customers"]:
        raise ValueError("Duplicate or missing customer IDs.")

    checks = [
        "missing_customer_ids",
        "invalid_treatment",
        "invalid_conversion",
        "invalid_financial_values",
        "invalid_platform"
    ]

    for check in checks:

        if quality[check] != 0:
            raise ValueError(
                f"Data quality check failed: {check}"
            )

    return quality


def calculate_marketing_performance(spark, df):
    """Execute the existing analytical SQL in Spark."""

    df.createOrReplaceTempView("marketing_data")

    query = (
        SQL_DIR / "marketing_performance.sql"
    ).read_text(encoding="utf-8")

    result = spark.sql(query)

    return pd.DataFrame([
        row.asDict()
        for row in result.collect()
    ])


def cross_validate(spark_results):
    """Compare Spark metrics against Python and DuckDB."""

    reference_files = {
        "Python": "ab_test_results.csv",
        "DuckDB": "sql_marketing_performance.csv"
    }

    records = []

    for engine, filename in reference_files.items():

        reference = pd.read_csv(
            OUTPUT_DIR / filename
        )

        merged = spark_results.merge(
            reference,
            on="platform",
            how="outer",
            suffixes=("_spark", "_reference"),
            validate="one_to_one",
            indicator=True
        )

        if not merged["_merge"].eq("both").all():
            raise ValueError(
                f"Platform mismatch: {engine}"
            )

        for metric in METRICS:

            spark_values = merged[
                f"{metric}_spark"
            ]

            reference_values = merged[
                f"{metric}_reference"
            ]

            passed = np.allclose(
                spark_values,
                reference_values,
                rtol=1e-8,
                atol=1e-6,
                equal_nan=False
            )

            max_difference = (
                spark_values - reference_values
            ).abs().max()

            records.append({
                "reference_engine": engine,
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

    spark = create_spark_session()

    try:

        print("\nSPARK MARKETING ANALYTICS")
        print("=" * 65)

        print(f"Spark version: {spark.version}")

        df = load_marketing_data(spark)

        quality = validate_data(df)

        print("\nDATA QUALITY")

        for name, value in quality.items():
            print(f"{name}: {value}")

        performance = calculate_marketing_performance(
            spark,
            df
        )

        validation = cross_validate(performance)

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

        print("\nCROSS-ENGINE VALIDATION")

        print(
            validation.to_string(index=False)
        )

        if not validation["validation_passed"].all():
            raise AssertionError(
                "Cross-engine validation failed."
            )

        performance.to_csv(
            OUTPUT_DIR / "spark_marketing_performance.csv",
            index=False
        )

        validation.to_csv(
            OUTPUT_DIR / "spark_cross_validation.csv",
            index=False
        )

        pd.DataFrame([quality]).to_csv(
            OUTPUT_DIR / "spark_data_quality.csv",
            index=False
        )

        print(
            f"\nValidations passed: "
            f"{validation['validation_passed'].sum()}"
            f"/{len(validation)}"
        )

        print("All Spark validation checks passed.")
        print("Results exported successfully.")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
