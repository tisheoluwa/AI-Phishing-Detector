"""
Dashboard functions for the AI Phishing Detection System.
"""

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from config import EVALUATION_DIR

from logger import (
    load_user_logs,
    load_all_logs,
    get_user_statistics,
    get_system_statistics,
)


# ==========================================================
# USER DASHBOARD
# ==========================================================

def show_user_dashboard(username):
    """
    Display the user's dashboard.
    """

    st.header("📈 User Dashboard")

    st.write(
        "Review your phishing detection history, prediction statistics, and confidence scores."
    )

    st.divider()

    df = load_user_logs(username)

    if df.empty:
        st.info(
            "No prediction history is available yet. Analyse an email or URL to begin building your history."
        )
        return

    stats = get_user_statistics(username)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        stats["Total Predictions"]
    )

    col2.metric(
        "Legitimate",
        stats["Legitimate"]
    )

    col3.metric(
        "Phishing",
        stats["Phishing"]
    )

    col4.metric(
        "Average Confidence",
        f"{stats['Average Confidence']:.2f}%"
    )

    st.divider()

    st.subheader("Prediction Overview")

    chart1, chart2 = st.columns(2)

    with chart1:

        pie = px.pie(
            df,
            names="Prediction",
            title="Prediction Distribution",
            color="Prediction",
            color_discrete_map={
                "Legitimate": "#2E7D32",
                "Phishing": "#C62828",
            },
        )

        pie.update_layout(
            legend_title_text="Prediction"
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

    with chart2:

        hist = px.histogram(
            df,
            x="Confidence",
            color="Prediction",
            nbins=20,
            title="Confidence Distribution",
            color_discrete_map={
                "Legitimate": "#2E7D32",
                "Phishing": "#C62828",
            },
        )

        hist.update_layout(
            xaxis_title="Confidence (%)",
            yaxis_title="Number of Predictions",
            legend_title="Prediction"
        )

        st.plotly_chart(
            hist,
            use_container_width=True
        )

    st.divider()

    st.subheader("Prediction History")

    search = st.text_input(
        "Search Prediction History",
        placeholder="Search by prediction, confidence, risk, username, or date..."
    )

    filtered = df

    if search:

        filtered = df[
            df.astype(str)
            .apply(
                lambda x: x.str.contains(
                    search,
                    case=False,
                    na=False
                )
            )
            .any(axis=1)
        ]

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.download_button(
        "📥 Download Prediction History (CSV)",
        filtered.to_csv(index=False),
        "user_logs.csv",
        "text/csv"
    )


# ==========================================================
# ADMIN DASHBOARD
# ==========================================================

def show_admin_dashboard():
    """
    Display administrator dashboard.
    """

    st.header("🛠 Administrator Dashboard")

    st.write(
        "View overall system activity, prediction statistics, user activity, and downloadable logs."
    )

    st.divider()

    df = load_all_logs()

    if df.empty:
        st.info(
            "No prediction logs are available. Predictions will appear here once users begin using the system."
        )
        return

    stats = get_system_statistics()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Users",
        stats["Users"]
    )

    c2.metric(
        "Predictions",
        stats["Total Predictions"]
    )

    c3.metric(
        "Legitimate",
        stats["Legitimate"]
    )

    c4.metric(
        "Phishing",
        stats["Phishing"]
    )

    c5.metric(
        "Average Confidence",
        f"{stats['Average Confidence']:.2f}%"
    )

    st.divider()

    st.subheader("System Overview")

    left, right = st.columns(2)

    with left:

        pie = px.pie(
            df,
            names="Prediction",
            title="Overall Predictions",
            color="Prediction",
            color_discrete_map={
                "Legitimate": "#2E7D32",
                "Phishing": "#C62828",
            },
        )

        pie.update_layout(
            legend_title="Prediction"
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

    with right:

        users = (
            df.groupby("Username")
            .size()
            .reset_index(name="Predictions")
        )

        bar = px.bar(
            users,
            x="Username",
            y="Predictions",
            title="Predictions by User",
            color="Predictions",
            color_continuous_scale="Blues",
        )

        bar.update_layout(
            xaxis_title="User",
            yaxis_title="Number of Predictions"
        )

        st.plotly_chart(
            bar,
            use_container_width=True
        )

    st.divider()

    st.subheader("Risk Distribution")

    risk = (
        df["Risk"]
        .value_counts()
        .reset_index()
    )

    risk.columns = ["Risk", "Count"]

    risk_chart = px.bar(
        risk,
        x="Risk",
        y="Count",
        color="Risk",
        title="Risk Distribution",
        color_discrete_map={
            "Low": "#2E7D32",
            "Medium": "#F9A825",
            "High": "#C62828",
        },
    )

    risk_chart.update_layout(
        xaxis_title="Risk Level",
        yaxis_title="Number of Predictions"
    )

    st.plotly_chart(
        risk_chart,
        use_container_width=True
    )

    st.divider()

    st.subheader("Prediction Logs")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.download_button(
        "📥 Download System Logs (CSV)",
        df.to_csv(index=False),
        "all_logs.csv",
        "text/csv"
    )


# ==========================================================
# MODEL EVALUATION
# ==========================================================

def show_model_evaluation():
    """
    Display evaluation metrics and charts.
    """

    st.header("📈 Model Evaluation")

    st.write(
        "Performance metrics and evaluation results for the fine-tuned DistilBERT phishing detection model."
    )

    st.divider()

    metrics_path = os.path.join(
        EVALUATION_DIR,
        "metrics.json"
    )

    if os.path.exists(metrics_path):

        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}"
        )

        c2.metric(
            "Precision",
            f"{metrics['Precision']:.2%}"
        )

        c3.metric(
            "Recall",
            f"{metrics['Recall']:.2%}"
        )

        c4.metric(
            "F1 Score",
            f"{metrics['F1 Score']:.2%}"
        )

    else:

        st.warning("metrics.json not found.")

    report = os.path.join(
        EVALUATION_DIR,
        "Classification_Report.txt"
    )

    if os.path.exists(report):

        st.divider()

        st.subheader("Classification Report")

        with open(report) as f:
            st.text(f.read())

    charts = [

        ("Confusion Matrix", "confusion_matrix.png"),

        ("ROC Curve", "roc_curve.png"),

        ("Precision-Recall Curve", "precision_recall_curve.png")

    ]

    for title, filename in charts:

        image = os.path.join(
            EVALUATION_DIR,
            filename
        )

        if os.path.exists(image):

            st.divider()

            st.subheader(title)

            st.image(
                image,
                use_container_width=True
            )

        else:

            st.warning(f"{filename} not found.")