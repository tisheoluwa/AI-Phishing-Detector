"""
Logging functions for the AI Phishing Detection System.
"""

import os
import pandas as pd
from datetime import datetime

from config import LOG_DIR


def _safe_username(username: str) -> str:
    """
    Convert username into a safe filename.
    """

    username = str(username).strip().lower()

    username = "".join(
        c if c.isalnum() or c in ("_", "-") else "_"
        for c in username
    )

    return username or "guest"


def get_user_log_file(username: str) -> str:
    """
    Return the user's log file path.
    """

    username = _safe_username(username)

    return os.path.join(LOG_DIR, f"{username}.csv")


def log_prediction(username: str, result: dict):
    """
    Save a prediction to the user's log file.
    """

    log_file = get_user_log_file(username)

    row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Username": username,
        "Text": result["Text"],
        "Prediction": result["Prediction"],
        "Confidence": result["Confidence"],
        "Legitimate Probability": result["Legitimate Probability"],
        "Phishing Probability": result["Phishing Probability"],
        "Risk": result["Risk"],
        "Explanation": result["Explanation"]
    }

    df = pd.DataFrame([row])

    if os.path.exists(log_file):
        df.to_csv(
            log_file,
            mode="a",
            header=False,
            index=False
        )
    else:
        df.to_csv(
            log_file,
            index=False
        )


def load_user_logs(username: str):
    """
    Load one user's prediction history.
    """

    log_file = get_user_log_file(username)

    if not os.path.exists(log_file):
        return pd.DataFrame()

    return pd.read_csv(log_file)


def load_all_logs():
    """
    Merge all user log files.
    """

    files = [
        os.path.join(LOG_DIR, f)
        for f in os.listdir(LOG_DIR)
        if f.endswith(".csv")
    ]

    if not files:
        return pd.DataFrame()

    dfs = []

    for file in files:
        try:
            dfs.append(pd.read_csv(file))
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame()

    return pd.concat(
        dfs,
        ignore_index=True
    )


def get_user_statistics(username: str):
    """
    Generate statistics for one user.
    """

    df = load_user_logs(username)

    if df.empty:
        return None

    return {
        "Total Predictions": len(df),
        "Legitimate": (df["Prediction"] == "Legitimate").sum(),
        "Phishing": (df["Prediction"] == "Phishing").sum(),
        "Average Confidence": round(
            df["Confidence"].mean(),
            2
        )
    }


def get_system_statistics():
    """
    Generate overall application statistics.
    """

    df = load_all_logs()

    if df.empty:
        return None

    return {
        "Users": df["Username"].nunique(),
        "Total Predictions": len(df),
        "Legitimate": (df["Prediction"] == "Legitimate").sum(),
        "Phishing": (df["Prediction"] == "Phishing").sum(),
        "Average Confidence": round(
            df["Confidence"].mean(),
            2
        )
    }


def clear_user_logs(username: str):
    """
    Delete a user's log file.
    """

    log_file = get_user_log_file(username)

    if os.path.exists(log_file):
        os.remove(log_file)


def clear_all_logs():
    """
    Delete every log file.
    """

    files = [
        os.path.join(LOG_DIR, f)
        for f in os.listdir(LOG_DIR)
        if f.endswith(".csv")
    ]

    for file in files:
        try:
            os.remove(file)
        except Exception:
            pass