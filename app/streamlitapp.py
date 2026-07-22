import streamlit as st
import pandas as pd
import os

from config import (
    APP_TITLE,
    APP_ICON,
    LAYOUT,
    ADMIN_PASSWORD
)

from predictor import (
    classify_text,
    classify_dataframe,
    prediction_summary
)

from logger import log_prediction

from dashboard import (
    show_user_dashboard,
    show_admin_dashboard,
    show_model_evaluation
)

def load_css():
    css_path = os.path.join(
        os.path.dirname(__file__),
        "assets",
        "styles.css"
    )

    with open(css_path) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# -------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=LAYOUT
)

load_css()

st.markdown("""
<div class="app-header">

<div class="app-title">
🛡️ AI Phishing Detection System
</div>

<div class="app-subtitle">
Detect phishing emails and malicious URLs using a fine-tuned DistilBERT model.
</div>

</div>
""",
unsafe_allow_html=True)

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------

with st.sidebar:

    username = st.text_input(
        "Username",
        placeholder="Enter your username"
    )

    if username:
        st.success(f"Welcome, {username}")
    else:
        st.info("Enter your username to begin.")

    st.divider()

    option = st.radio(
        "Navigation",
        [
            "🏠 Manual Input",
            "📄 Upload TXT",
            "📊 Upload CSV",
            "📈 User Dashboard",
            "🛠 Administrator Dashboard",
            "🧠 Model Evaluation"
        ],
        key="navigation"
    )

    st.divider()

    st.caption("MSc Project 2026")
    st.caption("The Application doesn't predict URL accurately yet")

    # ------------------------------------------
    # Manual Input
    # ------------------------------------------

if option == "🏠 Manual Input":

    st.header("🛡️ Manual Phishing Analysis")

    st.write(
        "Analyse a single email or URL using the fine-tuned DistilBERT phishing detection model."
    )

    st.divider()

    text = st.text_area(
        "Email or URL to analyse",
        height=220,
        placeholder="Paste an email or enter a URL for phishing analysis..."
    )

    if st.button("Predict"):

        if not username:
            st.warning("Please enter a username.")
            st.stop()

        if not text.strip():
            st.warning("Please enter text.")
            st.stop()

        with st.spinner("Analysing..."):
            result = classify_text(text)

        log_prediction(username, result)

        st.divider()
        st.subheader("🛡️ Prediction Result")

        col_left, col_right = st.columns([2, 1])

        with col_left:
            if result["Prediction"] == "Legitimate":
                st.success("✔ Legitimate Message")
            else:
                st.error("⚠ Phishing Detected")

            st.markdown("### Explanation")
            st.write(result["Explanation"])

        with col_right:
            st.metric("Confidence", f'{result["Confidence"]:.2f}%')
            st.metric("Risk Level", result["Risk"])

        st.progress(result["Confidence"] / 100)

        st.caption(
            f'The model classified this input as **{result["Prediction"]}** '
            f'with **{result["Confidence"]:.2f}% confidence**.'
        )

        st.markdown("### Prediction Probabilities")

        p1, p2 = st.columns(2)

        with p1:
            st.metric(
                "Legitimate",
                f'{result["Legitimate Probability"]:.2f}%'
            )

        with p2:
            st.metric(
                "Phishing",
                f'{result["Phishing Probability"]:.2f}%'
            )

# ------------------------------------------
# TXT Upload
# ------------------------------------------

elif option == "📄 Upload TXT":

    st.header("📄 TXT File Analysis")

    st.write(
        "Upload a plain text (.txt) file containing an email or URL for phishing analysis."
    )

    st.divider()

    uploaded = st.file_uploader(
        "Choose a TXT file",
        type=["txt"],
        help="Only plain text (.txt) files are supported."
    )

    if uploaded:

        text = uploaded.read().decode("utf-8")

        texts = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        st.subheader("File Preview")

        st.text_area(
            "Uploaded Content",
            value=text,
            height=200,
            disabled=True
        )

        if len(texts) > 0:

            st.divider()

            if st.button(
                "Run Batch Prediction",
                key="txt_batch"
            ):

                if not username:
                    st.warning("Please enter a username.")
                    st.stop()

                with st.spinner("Analysing uploaded file..."):

                    results = classify_dataframe(
                        pd.DataFrame({"text": texts})
                    )

                for _, row in results.iterrows():
                    log_prediction(username, row.to_dict())

                st.success("✅ File analysed successfully.")

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                summary = prediction_summary(results)

                st.divider()

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total", summary["Total"])
                c2.metric("Legitimate", summary["Legitimate"])
                c3.metric("Phishing", summary["Phishing"])
                c4.metric(
                    "Average Confidence",
                    f'{summary["Average Confidence"]:.2f}%'
                )

                st.download_button(
                    "Download Prediction Results (CSV)",
                    results.to_csv(index=False),
                    "prediction_results.csv",
                    "text/csv",
                    key="txt_download"
                )
# ------------------------------------------
# CSV Upload
# ------------------------------------------

elif option == "📊 Upload CSV":

    st.header("📊 CSV File Analysis")

    st.write(
        "Upload a CSV file containing emails, URLs, or messages for phishing analysis."
    )

    st.divider()

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="The CSV should contain a column with the email, URL, or message text."
    )

    if uploaded:

        df = pd.read_csv(uploaded)

        possible_columns = [
            "text",
            "message",
            "email",
            "content",
            "body",
            "url",
            "link"
        ]

        text_column = None

        lower_columns = {
            col.lower(): col
            for col in df.columns
        }

        for col in possible_columns:
            if col in lower_columns:
                text_column = lower_columns[col]
                break

        if text_column is None:

            st.error(
                "No suitable text column was found in the uploaded CSV."
            )

            st.info(
                "Accepted column names include: text, message, email, content, body, url, and link."
            )

            st.write("Columns found in your file:")

            st.write(list(df.columns))

            st.stop()

        st.success(
            f"Using '{text_column}' as the input column."
        )

        st.subheader("CSV Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        texts = (
            df[text_column]
            .fillna("")
            .astype(str)
            .tolist()
        )

        if len(texts) > 0:

            st.divider()

            if st.button(
                "Run Batch Prediction",
                key="csv_batch"
            ):

                if not username:
                    st.warning("Please enter a username.")
                    st.stop()

                with st.spinner("Analysing uploaded file..."):

                    results = classify_dataframe(
                        pd.DataFrame({"text": texts})
                    )

                for _, row in results.iterrows():
                    log_prediction(username, row.to_dict())

                st.success("✅ File analysed successfully.")

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                summary = prediction_summary(results)

                st.divider()

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total", summary["Total"])
                c2.metric("Legitimate", summary["Legitimate"])
                c3.metric("Phishing", summary["Phishing"])
                c4.metric(
                    "Average Confidence",
                    f'{summary["Average Confidence"]:.2f}%'
                )

                st.download_button(
                    "Download Prediction Results (CSV)",
                    results.to_csv(index=False),
                    "prediction_results.csv",
                    "text/csv",
                    key="csv_download"
                )

# -------------------------------------------------------
# USER DASHBOARD
# -------------------------------------------------------

elif option == "📈 User Dashboard":
     
     show_user_dashboard(username)

# -------------------------------------------------------
# ADMIN DASHBOARD
# -------------------------------------------------------

elif option == "🛠 Administrator Dashboard":

    st.header("Administrator Dashboard")

    password = st.text_input(
        "Administrator Password",
        type="password"
    )
# Load credentials from Streamlit Secrets
 
    ADMIN_PASSWORD = st.secrets["ADMIN_PASSWORD"]
    if password == ADMIN_PASSWORD:
        show_admin_dashboard()
    elif password:
        st.error("Incorrect password.")

# -------------------------------------------------------
# MODEL EVALUATION
# -------------------------------------------------------

elif option == "🧠 Model Evaluation":

    show_model_evaluation()

