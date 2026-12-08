
"""
AI Marketing Intelligence Dashboard.

Interactive dashboard for marketing experimentation,
statistical inference, causal inference and AI insights.

Author: Andrea Camila Baron Ruiz
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.marketing_copilot import generate_validated_recommendation
from src.ai_validation import build_validated_insights


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"


st.set_page_config(
    page_title="AI Marketing Intelligence",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_results(filename):
    return pd.read_csv(OUTPUT_DIR / filename)


ab = load_results("ab_test_results.csv")

multivariate = load_results(
    "multivariate_group_results.csv"
)

effects = load_results(
    "multivariate_effects.csv"
)

did = load_results(
    "causal_inference_results.csv"
)

psm = load_results("psm_results.csv")

balance = load_results(
    "psm_covariate_balance.csv"
)


st.sidebar.title("Marketing Intelligence")

page = st.sidebar.radio(
    "Analysis",
    [
        "Executive Overview",
        "A/B Testing",
        "Multivariate Testing",
        "Causal Inference",
        "Propensity Score Matching",
        "AI Executive Insights"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Developed by Andrea Camila Baron Ruiz"
)

st.sidebar.caption(
    "Independent Data Science Portfolio"
)

st.sidebar.info(
    "All analyses use synthetic marketing data."
)


st.title("AI Marketing Intelligence")

st.caption(
    "Marketing Experimentation | Causal Inference "
    "| Statistical Modeling | Generative AI"
)


if page == "Executive Overview":

    st.header("Executive Overview")

    total_customers = (
        ab["control_customers"].sum()
        + ab["treatment_customers"].sum()
    )

    best_platform = ab.loc[
        ab["incremental_roas"].idxmax()
    ]

    combined = multivariate.loc[
        multivariate["experiment_group"]
        == "D - Combined"
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "A/B Test Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Highest Observed iROAS",
        f"{best_platform['incremental_roas']:.2f}x",
        best_platform["platform"]
    )

    col3.metric(
        "Combined Conversion Lift",
        f"{combined['relative_lift_pct']:.1f}%"
    )

    col4.metric(
        "DiD Incremental Revenue",
        f"${did['total_incremental_revenue'].iloc[0]:,.0f}"
    )

    st.subheader("Advertising Incremental ROAS")

    fig = px.bar(
        ab,
        x="platform",
        y="incremental_roas",
        color="platform",
        text_auto=".2f",
        template="plotly_white"
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        annotation_text="Revenue equals ad spend"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Statistical Evidence")

    st.dataframe(
        ab[[
            "platform",
            "relative_lift_pct",
            "adjusted_p_value",
            "statistically_significant",
            "incremental_revenue",
            "incremental_roas"
        ]].round(4),
        use_container_width=True
    )

    st.info(
        "Incremental ROAS is not net profitability. "
        "Budget decisions require additional evidence "
        "about margins and uncertainty."
    )


elif page == "A/B Testing":

    st.header("Randomized Marketing Experiments")

    platform = st.selectbox(
        "Advertising platform",
        ab["platform"].tolist()
    )

    selected = ab.loc[
        ab["platform"] == platform
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Control Conversion",
        f"{selected['control_conversion_rate']:.2%}"
    )

    c2.metric(
        "Treatment Conversion",
        f"{selected['treatment_conversion_rate']:.2%}"
    )

    c3.metric(
        "Relative Lift",
        f"{selected['relative_lift_pct']:.2f}%"
    )

    st.subheader("Conversion Treatment Effects")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ab["absolute_lift_pp"],
        y=ab["platform"],
        mode="markers",
        marker=dict(size=12),
        error_x=dict(
            type="data",
            symmetric=False,
            array=(
                ab["ci_upper_pp"]
                - ab["absolute_lift_pp"]
            ),
            arrayminus=(
                ab["absolute_lift_pp"]
                - ab["ci_lower_pp"]
            )
        )
    ))

    fig.add_vline(
        x=0,
        line_dash="dash"
    )

    fig.update_layout(
        xaxis_title="Conversion effect (percentage points)",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        ab.round(4),
        use_container_width=True
    )

    st.caption(
        "Individual 95% confidence intervals. "
        "P-values adjusted using Holm correction."
    )


elif page == "Multivariate Testing":

    st.header("2x2 Factorial Experiment")

    fig = px.bar(
        multivariate,
        x="experiment_group",
        y="conversion_rate",
        color="experiment_group",
        template="plotly_white"
    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Main and Interaction Effects")

    st.dataframe(
        effects.round(4),
        use_container_width=True
    )

    st.caption(
        "Linear probability model with robust HC3 "
        "standard errors. P-values are unadjusted."
    )


elif page == "Causal Inference":

    st.header("Difference-in-Differences")

    result = did.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Weekly Treatment Effect",
        f"${result['estimated_weekly_effect']:,.2f}"
    )

    c2.metric(
        "Incremental Revenue",
        f"${result['total_incremental_revenue']:,.2f}"
    )

    c3.metric(
        "Pre-trend P-value",
        f"{result['pre_trend_p_value']:.4f}"
    )

    st.dataframe(
        did.round(4),
        use_container_width=True
    )

    st.info(
        "A non-significant pre-trend test does not "
        "prove the parallel trends assumption."
    )


elif page == "Propensity Score Matching":

    st.header("Observational Marketing Analysis")

    result = psm.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Naive Effect",
        f"${result['naive_effect']:.2f}"
    )

    c2.metric(
        "Matched ATT",
        f"${result['estimated_matched_att']:.2f}"
    )

    c3.metric(
        "True Simulated Effect",
        f"${result['true_simulated_effect']:.2f}"
    )

    balance_long = balance.melt(
        id_vars="feature",
        value_vars=[
            "smd_before_matching",
            "smd_after_matching"
        ],
        var_name="stage",
        value_name="smd"
    )

    balance_long["absolute_smd"] = (
        balance_long["smd"].abs()
    )

    fig = px.bar(
        balance_long,
        x="absolute_smd",
        y="feature",
        color="stage",
        barmode="group",
        orientation="h",
        template="plotly_white"
    )

    fig.add_vline(
        x=0.1,
        line_dash="dash"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        balance.round(4),
        use_container_width=True
    )

    st.warning(
        "Matching addresses observed confounding only. "
        "Unobserved confounding may remain."
    )



elif page == "AI Executive Insights":

    st.header("AI Marketing Copilot")

    st.caption(
        "Local Generative AI | Ollama | Qwen2.5 "
        "| Statistical Guardrails"
    )

    st.info(
        "This assistant uses synthetic marketing data "
        "and verified statistical evidence. "
        "No paid API is required."
    )

    evidence = build_validated_insights()

    st.subheader("Verified Marketing Evidence")

    columns = st.columns(len(evidence))

    for column, row in zip(columns, evidence):

        column.metric(
            row["platform"],
            f"{row['incremental_roas']:.2f}x",
            help="Observed incremental ROAS"
        )

    st.divider()

    st.subheader("Business Question")

    st.markdown(
        "**Which advertising platform has the "
        "highest observed incremental ROAS, "
        "and what action should we consider?**"
    )

    if st.button(
        "Generate AI Recommendation",
        type="primary"
    ):

        with st.spinner(
            "Analyzing statistical evidence..."
        ):

            st.session_state["copilot_result"] = (
                generate_validated_recommendation()
            )

    if "copilot_result" in st.session_state:

        result = st.session_state["copilot_result"]

        if result["ai_validated"]:

            st.success(
                "Local AI selection passed "
                "statistical validation."
            )

        else:

            st.warning(
                "Using deterministic statistical "
                "fallback instead of an unverified "
                "AI response."
            )

        st.subheader("Executive Recommendation")

        st.markdown(
            f"### {result['platform']}"
        )

        st.write(
            result["recommendation"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Incremental ROAS",
            f"{result['incremental_roas']:.2f}x"
        )

        c2.metric(
            "Conversion Lift",
            f"{result['relative_lift_pct']:.2f}%"
        )

        c3.metric(
            "Incremental Revenue",
            f"${result['incremental_revenue']:,.2f}"
        )

        st.write(
            "Adjusted p-value:",
            f"{result['adjusted_p_value']:.6g}"
        )

        st.caption(
            f"Recommendation source: "
            f"{result['source']}"
        )

        st.warning(
            result["limitations"]
        )

        with st.expander(
            "View structured recommendation"
        ):

            st.json(result)

    st.divider()

    st.subheader("Responsible AI")

    st.markdown(
        """
        - Statistical calculations are performed in Python.
        - AI selections are checked against analytical evidence.
        - Invalid AI selections trigger a deterministic fallback.
        - Numerical metrics are not generated by the LLM.
        - Marketing recommendations require human review.
        """
    )
st.divider()

st.caption(
    "Andrea Camila Baron Ruiz | "
    "Marketing Data Science & Applied AI"
)
