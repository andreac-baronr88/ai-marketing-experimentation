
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
from src.experiment_design import (
    calculate_sample_size,
    calculate_statistical_power
)


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"


st.set_page_config(
    page_title="AI Marketing Intelligence",
    page_icon="📊",
    layout="wide"
)


# Dashboard visual styling
st.markdown(
    """
    <style>

    .stApp {
        background-color: #F5F7FB;
    }

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 3px 10px rgba(20, 36, 62, 0.05);
    }

    [data-testid="stMetricValue"] {
        color: #14243E;
        font-weight: 700;
        font-size: 32px;
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
        font-size: 14px;
    }

    [data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #E2E8F0;
    }

    h1, h2, h3 {
        color: #14243E;
    }

    [data-testid="stPlotlyChart"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 15px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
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
        "Experiment Design",
        "Budget Simulator",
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



    chart_data = ab.sort_values(
        "incremental_roas",
        ascending=True
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=chart_data["incremental_roas"],
        y=chart_data["platform"],
        orientation="h",
        marker_color=[
            "#94A3B8" if value < 1 else "#315F91"
            for value in chart_data["incremental_roas"]
        ],
        text=[
            f"{value:.2f}x"
            for value in chart_data["incremental_roas"]
        ],
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Incremental ROAS: %{x:.2f}x"
            "<extra></extra>"
        )
    ))

    fig.add_vline(
        x=1,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="Revenue equals ad spend",
        annotation_position="top left"
    )

    fig.update_layout(
        template="plotly_white",
        height=340,
        margin=dict(l=30, r=40, t=45, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            size=13,
            color="#14243E"
        ),
        xaxis_title="Incremental return on ad spend",
        yaxis_title=None,
        showlegend=False,
        bargap=0.45
    )

    fig.update_xaxes(
        range=[
            0,
            max(
                1.15,
                chart_data["incremental_roas"].max() * 1.25
            )
        ],
        gridcolor="#E2E8F0",
        ticksuffix="x"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.subheader("Statistical Evidence")


    evidence_table = ab[[
        "platform",
        "relative_lift_pct",
        "adjusted_p_value",
        "statistically_significant",
        "incremental_revenue",
        "incremental_roas"
    ]].copy()

    evidence_table = evidence_table.sort_values(
        "incremental_roas",
        ascending=False
    )

    evidence_table["relative_lift_pct"] = (
        evidence_table["relative_lift_pct"]
        .map(lambda x: f"{x:.2f}%")
    )

    evidence_table["adjusted_p_value"] = (
        evidence_table["adjusted_p_value"]
        .map(lambda x: f"{x:.4g}")
    )

    evidence_table["statistically_significant"] = (
        evidence_table["statistically_significant"]
        .map({
            True: "Significant",
            False: "Inconclusive"
        })
    )

    evidence_table["incremental_revenue"] = (
        evidence_table["incremental_revenue"]
        .map(lambda x: f"${x:,.2f}")
    )

    evidence_table["incremental_roas"] = (
        evidence_table["incremental_roas"]
        .map(lambda x: f"{x:.2f}x")
    )

    evidence_table = evidence_table.rename(
        columns={
            "platform": "Advertising Channel",
            "relative_lift_pct": "Conversion Lift",
            "adjusted_p_value": "Adjusted P-value",
            "statistically_significant": "Statistical Evidence",
            "incremental_revenue": "Incremental Revenue",
            "incremental_roas": "iROAS"
        }
    )

    st.dataframe(
        evidence_table,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Statistical significance is based on "
        "Holm-adjusted p-values at alpha = 0.05."
    )


    st.info(
        "Incremental ROAS is not net profitability. "
        "Budget decisions require additional evidence "
        "about margins and uncertainty."
    )

    st.subheader("Executive Business Recommendations")

    recommendations = build_validated_insights()

    for row in recommendations:

        with st.container(border=True):

            left, right = st.columns([3, 1])

            with left:

                st.markdown(f"### {row['platform']}")

                st.markdown(
                    f"**Recommended action:** "
                    f"{row['recommendation']}"
                )

                if row["srm_detected"]:

                    st.warning(
                        "Investigate experimental data "
                        "quality before making decisions."
                    )

                elif not row["statistically_significant"]:

                    st.write(
                        "The observed conversion lift is "
                        "statistically inconclusive. "
                        "Collect additional evidence "
                        "before changing investment."
                    )

                elif row["incremental_roas"] >= 1:

                    st.write(
                        "The experiment supports a "
                        "positive conversion effect. "
                        "Evaluate controlled scaling "
                        "after validating contribution "
                        "margins and revenue uncertainty."
                    )

                else:

                    st.write(
                        "Review campaign efficiency "
                        "and test alternative targeting "
                        "or creative strategies."
                    )

            with right:

                st.metric(
                    "Incremental ROAS",
                    f"{row['incremental_roas']:.2f}x"
                )

                st.caption(
                    f"Conversion lift: "
                    f"{row['relative_lift_pct']:.2f}%"
                )

    st.caption(
        "Recommendations are based on deterministic "
        "statistical rules applied to synthetic data. "
        "They are not final investment decisions."
    )




elif page == "Experiment Design":

    st.header("Experiment Design & Statistical Power")

    st.caption(
        "Plan statistically valid randomized "
        "marketing experiments before launch."
    )

    left, right = st.columns(2)

    with left:

        baseline = st.slider(
            "Baseline conversion rate (%)",
            min_value=1.0,
            max_value=20.0,
            value=7.0,
            step=0.5
        ) / 100

        relative_lift = st.slider(
            "Minimum detectable relative lift (%)",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        ) / 100

    with right:

        target_power = st.selectbox(
            "Target statistical power",
            [0.80, 0.90, 0.95],
            format_func=lambda x: f"{x:.0%}"
        )

        alpha = st.selectbox(
            "Significance level",
            [0.05, 0.01],
            format_func=lambda x: f"{x:.0%}"
        )

    treatment_rate = baseline * (
        1 + relative_lift
    )

    required_sample = calculate_sample_size(
        baseline_rate=baseline,
        minimum_detectable_lift=relative_lift,
        alpha=alpha,
        power=target_power
    )

    st.subheader("Recommended Experiment Size")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Baseline Conversion",
        f"{baseline:.2%}"
    )

    c2.metric(
        "Target Conversion",
        f"{treatment_rate:.2%}"
    )

    c3.metric(
        "Customers per Group",
        f"{required_sample:,}"
    )

    c4.metric(
        "Total Sample Size",
        f"{required_sample * 2:,}"
    )

    st.subheader("Statistical Power Sensitivity")

    sample_sizes = sorted(set(
        max(1, int(required_sample * factor / 20))
        for factor in range(1, 41)
    ) | {required_sample})

    power_values = [
        calculate_statistical_power(
            baseline_rate=baseline,
            treatment_rate=treatment_rate,
            sample_size=size,
            alpha=alpha
        )
        for size in sample_sizes
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sample_sizes,
        y=power_values,
        mode="lines",
        name="Estimated Power",
        line=dict(
            color="#315F91",
            width=3
        )
    ))

    fig.add_hline(
        y=target_power,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="Target Power"
    )

    fig.add_vline(
        x=required_sample,
        line_dash="dot",
        line_color="#D97706",
        annotation_text="Required Sample"
    )

    fig.update_layout(
        template="plotly_white",
        height=380,
        xaxis_title="Customers per Experimental Group",
        yaxis_title="Statistical Power",
        showlegend=False,
        margin=dict(l=40, r=30, t=50, b=40)
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05]
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.subheader("Business Interpretation")

    st.markdown(
        f"""
        To detect a relative conversion lift of
        **{relative_lift:.0%}**, from
        **{baseline:.2%}** to
        **{treatment_rate:.2%}**, the experiment
        requires approximately
        **{required_sample:,} customers per group**.

        This design targets
        **{target_power:.0%} statistical power**
        at a **{alpha:.0%} significance level**.
        """
    )

    st.info(
        "Assumptions: independent observations, "
        "balanced treatment allocation, a binary "
        "conversion outcome, and a two-sided test. "
        "Adjust the design for clustering, attrition "
        "or multiple comparisons when necessary."
    )


elif page == "Budget Simulator":

    st.header("Marketing Budget Simulator")

    st.caption(
        "Scenario-based advertising investment "
        "and incremental revenue analysis."
    )

    st.info(
        "Explore alternative budget allocations "
        "using observed experimental iROAS."
    )

    budget = st.slider(
        "Total Advertising Budget (USD)",
        min_value=10000,
        max_value=500000,
        value=100000,
        step=5000
    )

    margin = st.slider(
        "Contribution Margin (%)",
        min_value=20,
        max_value=100,
        value=70,
        step=5
    ) / 100

    st.subheader("Advertising Budget Allocation")

    google_pct = st.slider(
        "Google Ads (%)",
        min_value=0,
        max_value=100,
        value=35
    )

    remaining = 100 - google_pct

    if remaining > 0:

        meta_pct = st.slider(
            "Meta Ads (%)",
            min_value=0,
            max_value=remaining,
            value=min(50, remaining)
        )

    else:

        meta_pct = 0

    tiktok_pct = (
        100 - google_pct - meta_pct
    )

    st.metric(
        "TikTok Ads Allocation",
        f"{tiktok_pct}%"
    )

    allocations = pd.DataFrame({
        "platform": [
            "Google Ads",
            "Meta Ads",
            "TikTok Ads"
        ],
        "allocation_pct": [
            google_pct,
            meta_pct,
            tiktok_pct
        ]
    })

    scenario = allocations.merge(
        ab[[
            "platform",
            "incremental_roas",
            "statistically_significant",
            "srm_detected"
        ]],
        on="platform",
        how="left",
        validate="one_to_one"
    )

    scenario["allocated_budget"] = (
        budget
        * scenario["allocation_pct"]
        / 100
    )

    scenario["estimated_revenue"] = (
        scenario["allocated_budget"]
        * scenario["incremental_roas"]
    )

    scenario["estimated_contribution"] = (
        scenario["estimated_revenue"] * margin
        - scenario["allocated_budget"]
    )

    total_revenue = (
        scenario["estimated_revenue"].sum()
    )

    total_contribution = (
        scenario["estimated_contribution"].sum()
    )

    blended_roas = total_revenue / budget

    st.subheader("Scenario Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Advertising Investment",
        f"${budget:,.0f}"
    )

    c2.metric(
        "Estimated Incremental Revenue",
        f"${total_revenue:,.0f}"
    )

    c3.metric(
        "Blended iROAS",
        f"{blended_roas:.2f}x"
    )

    c4.metric(
        "Contribution After Ad Spend",
        f"${total_contribution:,.0f}"
    )

    st.subheader("Budget vs. Incremental Revenue")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=scenario["platform"],
        y=scenario["allocated_budget"],
        name="Allocated Budget",
        marker_color="#94A3B8"
    ))

    fig.add_trace(go.Bar(
        x=scenario["platform"],
        y=scenario["estimated_revenue"],
        name="Estimated Incremental Revenue",
        marker_color="#315F91"
    ))

    fig.update_layout(
        barmode="group",
        template="plotly_white",
        height=380,
        xaxis_title=None,
        yaxis_title="USD",
        legend=dict(
            orientation="h",
            y=1.12
        ),
        margin=dict(
            l=40,
            r=30,
            t=65,
            b=40
        )
    )

    fig.update_yaxes(
        tickprefix="$",
        tickformat=",.0f"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.subheader("Channel-Level Scenario")

    display_table = scenario.copy()

    display_table = display_table.rename(
        columns={
            "platform": "Channel",
            "allocation_pct": "Allocation (%)",
            "allocated_budget": "Budget",
            "estimated_revenue": "Estimated Revenue",
            "estimated_contribution": "Contribution",
            "incremental_roas": "iROAS",
            "statistically_significant": "Significant",
            "srm_detected": "SRM Detected"
        }
    )

    st.dataframe(
        display_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Budget": st.column_config.NumberColumn(
                format="$%.2f"
            ),
            "Estimated Revenue":
                st.column_config.NumberColumn(
                    format="$%.2f"
                ),
            "Contribution":
                st.column_config.NumberColumn(
                    format="$%.2f"
                ),
            "iROAS": st.column_config.NumberColumn(
                format="%.2f"
            )
        }
    )

    st.subheader("Decision Support")

    break_even_roas = 1 / margin

    st.write(
        f"At the selected contribution margin, "
        f"the break-even iROAS is "
        f"**{break_even_roas:.2f}x**."
    )

    uncertain = scenario.loc[
        (
            ~scenario["statistically_significant"]
            | scenario["srm_detected"]
        )
        & (scenario["allocated_budget"] > 0),
        "platform"
    ].tolist()

    if uncertain:

        st.warning(
            "Additional evidence is required for: "
            + ", ".join(uncertain)
        )

    if total_contribution < 0:

        st.warning(
            "The selected allocation produces a "
            "negative estimated contribution "
            "after advertising spend."
        )

    else:

        st.success(
            "The selected assumptions produce "
            "a non-negative estimated contribution "
            "after advertising spend."
        )

    st.info(
        "Methodological limitations: this scenario "
        "assumes constant incremental ROAS. "
        "It does not model advertising saturation, "
        "diminishing returns, channel interactions, "
        "or uncertainty in incremental revenue. "
        "Conversion significance does not establish "
        "revenue significance. "
        "Results use synthetic data and require "
        "human review."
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
        width="stretch"
    )

    st.dataframe(
        ab.round(4),
        width="stretch"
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
        width="stretch"
    )

    st.subheader("Main and Interaction Effects")

    st.dataframe(
        effects.round(4),
        width="stretch"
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

    st.subheader("Campaign Incrementality Analysis")

    regional_data = pd.read_csv(
        ROOT_DIR / "data" / "regional_marketing_panel.csv"
    )

    intervention_week = int(
        regional_data.loc[
            regional_data["post"] == 1,
            "week"
        ].min()
    )

    weekly = regional_data.groupby(
        ["week", "treated"]
    )["revenue"].mean().unstack()

    weekly = weekly.rename(
        columns={
            0: "Control",
            1: "Treatment"
        }
    ).reset_index()

    pre_period = weekly[
        weekly["week"] < intervention_week
    ]

    baseline_gap = (
        pre_period["Treatment"].mean()
        - pre_period["Control"].mean()
    )

    weekly["Counterfactual"] = (
        weekly["Control"] + baseline_gap
    )

    post_period = weekly[
        weekly["week"] >= intervention_week
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=weekly["week"],
        y=weekly["Control"],
        name="Control Group",
        mode="lines+markers",
        line=dict(
            color="#94A3B8",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=weekly["week"],
        y=weekly["Treatment"],
        name="Treatment Group",
        mode="lines+markers",
        line=dict(
            color="#315F91",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=post_period["week"],
        y=post_period["Counterfactual"],
        name="Estimated Counterfactual",
        mode="lines",
        line=dict(
            color="#D97706",
            width=2,
            dash="dash"
        )
    ))

    fig.add_vline(
        x=intervention_week,
        line_dash="dot",
        line_color="#64748B",
        annotation_text="Campaign Launch"
    )

    fig.update_layout(
        template="plotly_white",
        height=430,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            size=13,
            color="#14243E"
        ),
        xaxis_title="Experiment Week",
        yaxis_title="Average Weekly Revenue per Region",
        legend=dict(
            orientation="h",
            y=1.15,
            x=0
        ),
        margin=dict(
            l=40,
            r=30,
            t=70,
            b=40
        ),
        hovermode="x unified"
    )

    fig.update_yaxes(
        tickprefix="$",
        tickformat=",.0f",
        gridcolor="#E2E8F0"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.caption(
        "The counterfactual is estimated using the "
        "control group's observed revenue and the "
        "average pre-intervention difference between "
        "treatment and control groups."
    )

    st.subheader("Business Interpretation")

    st.markdown(
        f"""
        The estimated campaign effect is
        **${result['estimated_weekly_effect']:,.2f}
        per treated region per week**.

        Across the post-intervention period,
        the estimated incremental revenue is
        **${result['total_incremental_revenue']:,.2f}**.

        The causal interpretation depends on parallel
        trends, no anticipation, and the absence of
        differential concurrent interventions.
        """
    )

    st.warning(
        "Results are based on synthetic data. "
        "The counterfactual is an estimate, "
        "not an observed outcome."
    )


    st.dataframe(
        did.round(4),
        width="stretch"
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
        width="stretch"
    )

    st.dataframe(
        balance.round(4),
        width="stretch"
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
