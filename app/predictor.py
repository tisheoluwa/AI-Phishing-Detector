"""
Prediction functions for the AI Phishing Detection System.
"""

import torch
import pandas as pd

from model import load_model
from config import MAX_LENGTH, LABELS
from utils import (
    clean_text,
    calculate_risk,
    generate_explanation
)


tokenizer, model = load_model()


def classify_text(text: str):
    """
    Predict a single email or URL.
    """

    text = clean_text(text)

    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoding = {k: v.to(model.device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    prediction_id = torch.argmax(probabilities).item()

    prediction = LABELS[prediction_id]

    confidence = probabilities[prediction_id].item() * 100

    legitimate_probability = probabilities[0].item() * 100

    phishing_probability = probabilities[1].item() * 100

    risk = calculate_risk(confidence, prediction)

    explanation = generate_explanation(text, prediction)

    return {
        "Text": text,
        "Prediction": prediction,
        "Confidence": round(confidence, 2),
        "Legitimate Probability": round(legitimate_probability, 2),
        "Phishing Probability": round(phishing_probability, 2),
        "Risk": risk,
        "Explanation": explanation
    }


def classify_batch(texts):
    """
    Predict a list of emails or URLs.
    """

    results = []

    for text in texts:
        if str(text).strip():
            results.append(classify_text(text))

    return pd.DataFrame(results)


def classify_dataframe(df, column="text"):
    """
    Predict every row of a dataframe.
    """

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in uploaded CSV."
        )

    return classify_batch(df[column].tolist())


def prediction_summary(results_df):
    """
    Generate summary statistics.
    """

    total = len(results_df)

    phishing = (
        results_df["Prediction"] == "Phishing"
    ).sum()

    legitimate = (
        results_df["Prediction"] == "Legitimate"
    ).sum()

    average_confidence = round(
        results_df["Confidence"].mean(),
        2
    )

    return {
        "Total": total,
        "Legitimate": legitimate,
        "Phishing": phishing,
        "Average Confidence": average_confidence
    }