"""
Configuration settings for the AI Phishing Detection System
"""

import os
import torch
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------------------------------------------------------------------
# Base Directories
# ---------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

MODEL_PATH = os.path.join(PROJECT_ROOT, "phishing_bert_model")

EVALUATION_DIR = os.path.join(PROJECT_ROOT, "Evaluation")

LOG_DIR = os.path.join(BASE_DIR, "logs")

ASSET_DIR = os.path.join(BASE_DIR, "assets")

# Create log directory if it doesn't exist
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Model Settings
# ---------------------------------------------------------------------

MODEL_NAME = "DistilBERT"

MAX_LENGTH = 512

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------
# Application Settings
# ---------------------------------------------------------------------

APP_TITLE = "AI Phishing Detection System"

APP_ICON = "🛡️"

LAYOUT = "wide"

# ---------------------------------------------------------------------
# Admin Settings
# ---------------------------------------------------------------------

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

# ---------------------------------------------------------------------
# Prediction Labels
# ---------------------------------------------------------------------

LABELS = {
    0: "Legitimate",
    1: "Phishing"
}

# ---------------------------------------------------------------------
# Risk Thresholds
# ---------------------------------------------------------------------

LOW_RISK = 60

MEDIUM_RISK = 85

HIGH_RISK = 100

# ---------------------------------------------------------------------
# Explanation Keywords
# ---------------------------------------------------------------------

PHISHING_KEYWORDS = [
    "verify",
    "click",
    "login",
    "password",
    "bank",
    "account",
    "update",
    "confirm",
    "limited",
    "suspended",
    "urgent",
    "security",
    "payment",
    "invoice",
    "gift",
    "crypto",
    "bitcoin",
    "wallet",
    "otp",
    "code"
]

# ---------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------

RISK_COLOURS = {
    "Low": "green",
    "Medium": "orange",
    "High": "red"
}