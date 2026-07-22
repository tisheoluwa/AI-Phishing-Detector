"""
Utility functions for the AI Phishing Detection System.
"""

import re

from config import (
    LOW_RISK,
    MEDIUM_RISK,
    PHISHING_KEYWORDS
)


def is_url(text: str) -> bool:
    """
    Check whether the input is a URL.
    """

    pattern = re.compile(
        r'^(https?:\/\/)?'
        r'(([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})'
        r'(\/\S*)?$'
    )

    return bool(pattern.match(text.strip()))


def clean_text(text: str) -> str:
    """
    Clean input text before prediction.
    """

    if text is None:
        return ""

    text = str(text)

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def calculate_risk(confidence: float, prediction: str) -> str:
    """
    Calculate risk level based on prediction confidence.
    """

    if prediction == "Legitimate":
        return "Low"

    if confidence < LOW_RISK:
        return "Low"

    if confidence < MEDIUM_RISK:
        return "Medium"

    return "High"


def generate_explanation(text: str, prediction: str) -> str:
    """
    Generate a simple explanation for the prediction.
    """

    text_lower = text.lower()

    found_keywords = [
        keyword
        for keyword in PHISHING_KEYWORDS
        if keyword in text_lower
    ]

    if prediction == "Legitimate":

        if found_keywords:
            return (
                "The message appears legitimate, although it contains "
                f"common phishing-related terms ({', '.join(found_keywords)}). "
                "The AI model determined that the overall context is safe."
            )

        return (
            "The message contains normal language patterns and does not "
            "exhibit significant phishing characteristics."
        )

    if found_keywords:
        return (
            "The message was classified as phishing because it contains "
            f"suspicious terms such as {', '.join(found_keywords)} "
            "commonly associated with phishing attacks."
        )

    return (
        "The AI model detected suspicious language patterns consistent "
        "with phishing messages."
    )


def get_risk_colour(risk: str) -> str:
    """
    Return the Streamlit colour associated with the risk level.
    """

    colours = {
        "Low": "green",
        "Medium": "orange",
        "High": "red"
    }

    return colours.get(risk, "blue")


def confidence_to_percent(confidence: float) -> float:
    """
    Round confidence score for display.
    """

    return round(float(confidence), 2)