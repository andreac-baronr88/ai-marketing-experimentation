
-- Marketing Experimentation and Incrementality
-- Author: Andrea Camila Baron Ruiz
-- Database engine: DuckDB

WITH experiment_summary AS (
    SELECT
        platform,
        treatment,
        COUNT(*) AS customers,
        SUM(converted) AS conversions,
        AVG(converted) AS conversion_rate,
        SUM(revenue) AS total_revenue,
        SUM(advertising_cost) AS total_cost,
        AVG(revenue) AS revenue_per_customer,
        AVG(advertising_cost) AS cost_per_customer
    FROM marketing_data
    GROUP BY platform, treatment
),

control_group AS (
    SELECT *
    FROM experiment_summary
    WHERE treatment = 0
),

treatment_group AS (
    SELECT *
    FROM experiment_summary
    WHERE treatment = 1
),

incrementality AS (
    SELECT
        t.platform,
        c.customers AS control_customers,
        t.customers AS treatment_customers,
        c.conversion_rate AS control_conversion_rate,
        t.conversion_rate AS treatment_conversion_rate,

        (
            t.conversion_rate - c.conversion_rate
        ) * 100 AS absolute_lift_pp,

        (
            t.conversion_rate
            / NULLIF(c.conversion_rate, 0) - 1
        ) * 100 AS relative_lift_pct,

        (
            t.conversion_rate - c.conversion_rate
        ) * t.customers AS incremental_conversions,

        (
            t.revenue_per_customer
            - c.revenue_per_customer
        ) * t.customers AS incremental_revenue,

        (
            t.cost_per_customer
            - c.cost_per_customer
        ) * t.customers AS incremental_cost

    FROM treatment_group AS t

    INNER JOIN control_group AS c
        ON t.platform = c.platform
),

marketing_metrics AS (
    SELECT
        *,
        incremental_revenue
        / NULLIF(incremental_cost, 0)
            AS incremental_roas,

        incremental_cost
        / NULLIF(incremental_conversions, 0)
            AS cost_per_incremental_conversion

    FROM incrementality
)

SELECT
    *,

    DENSE_RANK() OVER (
        ORDER BY incremental_roas DESC
    ) AS efficiency_rank,

    incremental_revenue
    / NULLIF(
        SUM(incremental_revenue) OVER (),
        0
    ) * 100 AS incremental_revenue_share_pct

FROM marketing_metrics

ORDER BY efficiency_rank;
