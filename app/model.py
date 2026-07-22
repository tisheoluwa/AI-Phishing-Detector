"""
Loads the fine-tuned DistilBERT phishing detection model.
"""

import torch
import streamlit as st

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

from config import MODEL_PATH, DEVICE


@st.cache_resource
def load_model():
    """
    Load the tokenizer and fine-tuned DistilBERT model.
    The model is cached so it is only loaded once.
    """

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def get_device():
    """
    Return the current torch device.
    """

    return DEVICE


def predict_logits(model, inputs):
    """
    Perform inference without gradient calculation.
    """

    with torch.no_grad():
        outputs = model(**inputs)

    return outputs.logits