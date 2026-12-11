
import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction_engine import CreditRiskPredictor

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
CSS_PATH = BASE_DIR / "assets" / "style.css"

st.set_page_config(
    page_title="CreditRisk AI",
    page_icon="📊",
    layout="wide"
)

if CSS_PATH.exists():
    st.markdown(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


@st.cache_resource
def load_predictor():
    return CreditRiskPredictor()


def hero(tag, title, subtitle):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-tag">{html.escape(tag)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def display_report(relative_path):
    path = REPORT_DIR / relative_path

    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Report not found: {path.name}")


def read_report(relative_path):
    path = REPORT_DIR / relative_path

    if path.exists():
        return pd.read_csv(path)

    st.warning(f"Report not found: {path.name}")
    return None


def style_chart(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        height=height,
        margin=dict(l=30, r=30, t=65, b=30)
    )

    return fig


def show_gauge(score, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": ".4f"},
        title={"text": "Default Model Score"},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": "#38BDF8"},
            "bgcolor": "#111E30",
            "borderwidth": 0,
            "steps": [
                {
                    "range": [0, threshold],
                    "color": "#14532D"
                },
                {
                    "range": [threshold, 1],
                    "color": "#7F1D1D"
                }
            ],
            "threshold": {
                "line": {
                    "color": "#F8FAFC",
                    "width": 4
                },
                "thickness": 0.85,
                "value": threshold
            }
        }
    ))

    st.plotly_chart(
        style_chart(fig, 330),
        config={"displayModeBar": False}
    )

    st.caption(
        "Green: below threshold. "
        "Red: at or above threshold. "
        "White marker: decision threshold. "
        "The score is not a calibrated probability."
    )


def show_model_comparison(comparison):

    fig = px.bar(
        comparison,
        x="Model",
        y="ROC AUC",
        color="Model",
        text="ROC AUC",
        title="Baseline Model Comparison - Validation ROC-AUC",
        color_discrete_sequence=[
            "#38BDF8",
            "#818CF8",
            "#22D3EE",
            "#64748B"
        ]
    )

    fig.update_traces(
        texttemplate="%{y:.4f}",
        textposition="outside"
    )

    fig.update_yaxes(
        range=[0, 1],
        title="ROC-AUC"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(style_chart(fig))


def show_shap_chart(explanation):

    chart_data = explanation.sort_values("SHAP_Value")

    colors = [
        "#F87171" if v > 0
        else "#38BDF8" if v < 0
        else "#94A3B8"
        for v in chart_data["SHAP_Value"]
    ]

    fig = go.Figure(go.Bar(
        x=chart_data["SHAP_Value"],
        y=chart_data["Feature"],
        orientation="h",
        marker_color=colors,
        customdata=chart_data[["Feature_Value"]].to_numpy(),
        hovertemplate=(
            "%{y}<br>"
            "Feature value: %{customdata[0]:.4f}<br>"
            "SHAP: %{x:.4f}<extra></extra>"
        )
    ))

    fig.add_vline(
        x=0,
        line_color="#94A3B8"
    )

    fig.update_layout(
        title="Top Five Prediction Contributors",
        xaxis_title="SHAP contribution (log-odds)"
    )

    st.plotly_chart(style_chart(fig, 350))

    st.caption(
        "Red increases the default score; "
        "blue decreases it. "
        "SHAP explains model behaviour, not causation."
    )


# Load Machine Learning Model

try:
    predictor = load_predictor()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

metadata = predictor.metadata
metrics = metadata.get("test_metrics", {})


# Sidebar Navigation

with st.sidebar:

    st.title("CreditRisk AI")

    st.caption("INTELLIGENT CREDIT ANALYTICS")

    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Prediction Engine",
            "Model Analytics",
            "Explainable AI",
            "Fairness Audit"
        ]
    )

    st.divider()

    st.subheader("Model Engine")

    st.success("Model loaded")

    st.write(metadata["model_name"])

    st.write(
        f"Decision threshold: {predictor.threshold:.4f}"
    )

    st.write(
        f"Input features: {len(predictor.feature_names)}"
    )

    st.divider()

    st.caption("Designed & Developed by Sanket Sawant")


# Overview Page

if page == "Overview":

    hero(
        "NEXT-GENERATION CREDIT INTELLIGENCE",
        "CreditRisk AI",
        "Intelligent financial analytics powered by "
        "Machine Learning and Explainable AI."
    )

    cols = st.columns(3)

    cols[0].metric(
        "Dataset Records",
        "30,000"
    )

    cols[1].metric(
        "Models Compared",
        "4"
    )

    cols[2].metric(
        "Input Features",
        len(predictor.feature_names)
    )

    st.subheader("Final Model Performance")

    if metrics:

        metric_specs = [
            ("Accuracy", "Accuracy", ".2%"),
            ("Precision", "Precision", ".2%"),
            ("Recall", "Recall", ".2%"),
            ("F1 Score", "F1 Score", ".4f"),
            ("ROC-AUC", "ROC AUC", ".4f"),
            (
                "Average Precision",
                "Average Precision",
                ".4f"
            )
        ]

        for offset in (0, 3):

            for col, (label, key, fmt) in zip(
                st.columns(3),
                metric_specs[offset:offset + 3]
            ):

                value = metrics.get(key)

                col.metric(
                    label,
                    format(value, fmt)
                    if value is not None
                    else "N/A"
                )

    else:

        st.warning(
            "Final test metrics are not available. "
            "Run final model testing first."
        )

    left, right = st.columns([3, 2])

    with left:

        comparison = read_report(
            "training/model_comparison.csv"
        )

        if comparison is not None:
            show_model_comparison(comparison)

    with right:

        fig = go.Figure(go.Pie(
            labels=[
                "Non-Default",
                "Default"
            ],
            values=[
                23364,
                6636
            ],
            hole=0.72,
            marker=dict(
                colors=[
                    "#38BDF8",
                    "#F87171"
                ]
            ),
            textinfo="percent"
        ))

        fig.update_layout(
            title="Dataset Distribution",
            legend=dict(
                orientation="h",
                y=-0.12
            )
        )

        fig.add_annotation(
            text="30,000",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=24)
        )

        st.plotly_chart(style_chart(fig))

    st.subheader("Project Verification")

    a, b = st.columns(2)

    a.metric(
        "Automated Tests Passed",
        "52/52"
    )

    b.metric(
        "Core Module Coverage",
        "99%"
    )

    st.caption(
        "Recorded results from feature engineering "
        "and prediction engine testing; "
        "not live test execution or whole-project coverage."
    )

    st.subheader("Project Workflow")

    st.info(
        "Data Collection → "
        "Preprocessing → "
        "EDA → "
        "Feature Engineering → "
        "Model Training → "
        "Optimization → "
        "Final Testing → "
        "Explainable Predictions"
    )

    st.caption(
        "Python · Pandas · NumPy · Scikit-learn · "
        "XGBoost · SHAP · Plotly · Streamlit"
    )


# Prediction Engine Page

elif page == "Prediction Engine":

    hero(
        "PREDICTION LAB",
        "Credit Default Prediction",
        "Explore the model using synthetic "
        "six-month financial histories."
    )

    with st.form("prediction_form"):

        credit_limit = st.number_input(
            "Credit Limit (NT$)",
            min_value=1,
            value=100000,
            step=1000
        )

        st.subheader("Six-Month Financial History")

        st.caption(
            "Month 1 is the most recent month. "
            "Positive repayment-status codes represent "
            "recorded delays. Non-positive codes follow "
            "the original dataset encoding."
        )

        repayment_defaults = [
            2, 2, 1, 0, 0, 0
        ]

        bill_defaults = [
            85000, 80000, 75000,
            70000, 65000, 60000
        ]

        payment_defaults = [
            1000, 1500, 2000,
            2000, 2500, 3000
        ]

        repayment_columns = [
            "PAY_0",
            "PAY_2",
            "PAY_3",
            "PAY_4",
            "PAY_5",
            "PAY_6"
        ]

        customer_data = {
            "LIMIT_BAL": credit_limit
        }

        for i in range(6):

            st.markdown(f"**Month {i + 1}**")

            c1, c2, c3 = st.columns(3)

            with c1:

                customer_data[
                    repayment_columns[i]
                ] = st.number_input(
                    "Repayment Status",
                    min_value=-2,
                    max_value=8,
                    value=repayment_defaults[i],
                    step=1,
                    key=f"status_{i}"
                )

            with c2:

                customer_data[
                    f"BILL_AMT{i + 1}"
                ] = st.number_input(
                    "Bill Amount (NT$)",
                    value=bill_defaults[i],
                    step=1000,
                    key=f"bill_{i}"
                )

            with c3:

                customer_data[
                    f"PAY_AMT{i + 1}"
                ] = st.number_input(
                    "Payment Amount (NT$)",
                    min_value=0,
                    value=payment_defaults[i],
                    step=500,
                    key=f"payment_{i}"
                )

        submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary"
        )

    if submitted:

        st.session_state.pop(
            "prediction_result",
            None
        )

        try:

            with st.spinner(
                "Analysing financial information..."
            ):

                result = predictor.predict(
                    customer_data
                )

                features = predictor.prepare_features(
                    customer_data
                ).iloc[0].to_dict()

                st.session_state[
                    "prediction_result"
                ] = {
                    "result": result,
                    "features": features
                }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    saved = st.session_state.get(
        "prediction_result"
    )

    if saved:

        result = saved["result"]
        engineered = saved["features"]

        st.divider()

        st.subheader("Latest Submitted Prediction")

        score = result["default_model_score"]

        a, b, c = st.columns(3)

        a.metric(
            "Predicted Class",
            result["prediction"]
        )

        b.metric(
            "Default Model Score",
            f"{score:.4f}"
        )

        c.metric(
            "Decision Threshold",
            f"{result['decision_threshold']:.4f}"
        )

        left, right = st.columns([3, 2])

        with left:

            show_gauge(
                score,
                result["decision_threshold"]
            )

        with right:

            st.subheader("Financial Summary")

            st.metric(
                "Recent Utilization",
                f"{engineered['RECENT_UTILIZATION']:.2%}"
            )

            st.metric(
                "Delayed Months",
                int(engineered["DELAYED_MONTHS"])
            )

            st.metric(
                "Maximum Delay",
                int(engineered["MAX_DELAY"])
            )

        if result["predicted_class"] == 1:

            st.warning(
                "The model classified this "
                "synthetic profile as Default."
            )

        else:

            st.success(
                "The model classified this "
                "synthetic profile as Non-Default."
            )

        st.subheader("SHAP Prediction Explanation")

        explanation = pd.DataFrame(
            result["top_contributors"]
        )

        show_shap_chart(explanation)

        st.dataframe(
            explanation.round(4),
            hide_index=True
        )

        st.info(
            "The score is not a calibrated probability "
            "or a loan eligibility decision."
        )


# Model Analytics Page

elif page == "Model Analytics":

    hero(
        "MODEL PERFORMANCE",
        "Model Analytics",
        "Compare baseline models, final test results "
        "and financial data patterns."
    )

    tab1, tab2, tab3 = st.tabs([
        "Model Comparison",
        "Final Testing",
        "Data Analysis"
    ])

    with tab1:

        comparison = read_report(
            "training/model_comparison.csv"
        )

        if comparison is not None:

            show_model_comparison(comparison)

            st.dataframe(
                comparison.round(4),
                hide_index=True
            )

        for report in [
            "model_performance_comparison",
            "roc_curve_comparison",
            "precision_recall_comparison"
        ]:

            display_report(
                f"evaluation/{report}.png"
            )

        st.subheader("Model Optimization")

        before_after = read_report(
            "optimization/before_after_comparison.csv"
        )

        if before_after is not None:

            st.dataframe(
                before_after.round(4),
                hide_index=True
            )

        display_report(
            "optimization/threshold_optimization.png"
        )

    with tab2:

        display_report(
            "final_testing/final_confusion_matrix.png"
        )

        a, b = st.columns(2)

        with a:

            display_report(
                "final_testing/final_roc_curve.png"
            )

        with b:

            display_report(
                "final_testing/final_precision_recall_curve.png"
            )

        display_report(
            "final_testing/validation_test_comparison.png"
        )

    with tab3:

        for report in [
            "target_distribution",
            "credit_limit_distribution",
            "credit_limit_vs_default",
            "repayment_vs_default",
            "correlation_heatmap",
            "monthly_financial_analysis"
        ]:

            display_report(
                f"eda/{report}.png"
            )


# Explainable AI Page

elif page == "Explainable AI":

    hero(
        "MODEL TRANSPARENCY",
        "Explainable AI",
        "Understand the financial features "
        "behind model predictions."
    )

    importance = read_report(
        "explainability/shap_feature_importance.csv"
    )

    if importance is not None:

        top = importance.nlargest(
            10,
            "Mean_Absolute_SHAP"
        ).sort_values(
            "Mean_Absolute_SHAP"
        )

        fig = px.bar(
            top,
            x="Mean_Absolute_SHAP",
            y="Feature",
            orientation="h",
            title="Top 10 Global Feature Contributions",
            color_discrete_sequence=[
                "#38BDF8"
            ]
        )

        fig.update_xaxes(
            title="Mean absolute SHAP value (log-odds)"
        )

        st.plotly_chart(
            style_chart(fig, 460)
        )

        st.dataframe(
            top.sort_values(
                "Mean_Absolute_SHAP",
                ascending=False
            ).round(6),
            hide_index=True
        )

    display_report(
        "explainability/shap_feature_importance.png"
    )

    st.subheader("SHAP Summary")

    display_report(
        "explainability/shap_summary_plot.png"
    )

    st.subheader("Individual Prediction Explanations")

    a, b = st.columns(2)

    with a:

        st.markdown(
            "**High Model Score Example**"
        )

        display_report(
            "explainability/high_score_waterfall.png"
        )

    with b:

        st.markdown(
            "**Low Model Score Example**"
        )

        display_report(
            "explainability/low_score_waterfall.png"
        )

    st.subheader("Feature Dependence Analysis")

    display_report(
        "explainability/shap_dependence_plot.png"
    )

    st.caption(
        "SHAP contributions are in raw model "
        "log-odds units and do not establish causation."
    )


# Fairness Audit Page

elif page == "Fairness Audit":

    hero(
        "RESPONSIBLE AI",
        "Demographic Fairness Audit",
        "Explore aggregate test performance "
        "across demographic groups."
    )

    summary = read_report(
        "fairness/fairness_summary.csv"
    )

    if summary is not None:

        gap_cols = [
            "Demographic_Parity_Difference",
            "Equal_Opportunity_Difference",
            "False_Positive_Rate_Difference"
        ]

        gaps = summary.melt(
            id_vars="Attribute",
            value_vars=gap_cols,
            var_name="Metric",
            value_name="Gap"
        )

        gaps["Gap"] *= 100

        gaps["Metric"] = gaps["Metric"].map({
            gap_cols[0]: "Demographic parity",
            gap_cols[1]: "Recall",
            gap_cols[2]: "False positive rate"
        })

        fig = px.bar(
            gaps,
            x="Attribute",
            y="Gap",
            color="Metric",
            barmode="group",
            title="Observed Group Performance Gaps",
            color_discrete_sequence=[
                "#38BDF8",
                "#818CF8",
                "#F59E0B"
            ]
        )

        fig.update_yaxes(
            title="Gap (percentage points)",
            rangemode="tozero"
        )

        st.plotly_chart(
            style_chart(fig, 430)
        )

        st.dataframe(
            summary.round(4),
            hide_index=True
        )

    group_metrics = read_report(
        "fairness/demographic_group_metrics.csv"
    )

    attribute = st.selectbox(
        "Demographic attribute",
        [
            "Gender",
            "Age_Group",
            "Education",
            "Marital_Status"
        ]
    )

    if group_metrics is not None:

        st.dataframe(
            group_metrics.loc[
                group_metrics["Attribute"] == attribute
            ].round(4),
            hide_index=True
        )

    display_report(
        f"fairness/{attribute.lower()}_comparison.png"
    )

    st.warning(
        "Observed differences require further investigation. "
        "Small groups have limited reliability. "
        "Excluding demographic inputs does not guarantee fairness."
    )


# Footer

st.divider()

st.caption(
    "© 2026 CreditRisk AI | Designed & Developed by Sanket Sawant"
)

st.caption(
    "Powered by Machine Learning & Explainable AI"
)

st.caption(
    "Educational demonstration only. "
    "Use synthetic financial inputs. "
    "Not intended for actual credit approval, "
    "loan eligibility or lending decisions."
)
