import os
import json
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TextClassificationPipeline
)

# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

TEST_FILE = os.path.join(PROJECT_ROOT, "test.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "phishing_bert_model")
OUTPUT_DIR = BASE_DIR

# ==========================================================
# Load Dataset
# ==========================================================

print("Loading test dataset...")

df = pd.read_csv(TEST_FILE)

df = df.dropna(subset=["text_combined", "label"])
df = df.drop_duplicates()

df["label"] = df["label"].astype(int)

test_texts = df["text_combined"].astype(str).tolist()
test_labels = df["label"].tolist()

print(f"Loaded {len(test_texts)} test samples.")

# ==========================================================
# Load Model
# ==========================================================

print("Loading DistilBERT model...")

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)

model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)

device = 0 if torch.cuda.is_available() else -1

pipe = TextClassificationPipeline(
    model=model,
    tokenizer=tokenizer,
    device=device,
    top_k=None
)

# ==========================================================
# Prediction
# ==========================================================

print("Running predictions...")

predictions = pipe(
    test_texts,
    truncation=True,
    padding=True,
    max_length=512,
    batch_size=32
)

predicted_labels = []
predicted_probs = []

for pred in predictions:

    # Probability of the phishing class (LABEL_1)
    phishing_prob = 0.0

    for item in pred:
        if item["label"] == "LABEL_1":
            phishing_prob = item["score"]
            break

    predicted_probs.append(phishing_prob)

    if phishing_prob >= 0.5:
        predicted_labels.append(1)
    else:
        predicted_labels.append(0)
# ==========================================================
# Metrics
# ==========================================================

accuracy = accuracy_score(test_labels, predicted_labels)

precision = precision_score(test_labels, predicted_labels)

recall = recall_score(test_labels, predicted_labels)

f1 = f1_score(test_labels, predicted_labels)

print("\nClassification Report\n")

report = classification_report(
    test_labels,
    predicted_labels,
    digits=4
)

print(report)

print(f"Accuracy : {accuracy:.4f}")

# ==========================================================
# Save Classification Report
# ==========================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "Classification_Report.txt"
)

with open(report_file, "w") as f:

    f.write(report)

print("Classification report saved.")

# ==========================================================
# Save Metrics JSON
# ==========================================================

metrics = {

    "Accuracy": round(accuracy * 100, 2),

    "Precision": round(precision * 100, 2),

    "Recall": round(recall * 100, 2),

    "F1 Score": round(f1 * 100, 2)
}

metrics_file = os.path.join(
    OUTPUT_DIR,
    "metrics.json"
)

with open(metrics_file, "w") as f:

    json.dump(metrics, f, indent=4)

print("Metrics JSON saved.")

# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(
    test_labels,
    predicted_labels
)

plt.figure(figsize=(7,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=1,
    linecolor="white",
    cbar=True,
    xticklabels=["Legitimate","Phishing"],
    yticklabels=["Legitimate","Phishing"]
)

plt.title(
    f"Confusion Matrix\nAccuracy = {accuracy*100:.2f}%",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

cm_file = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    cm_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved.")

# ==========================================================
# ROC Curve
# ==========================================================

fpr, tpr, _ = roc_curve(
    test_labels,
    predicted_probs
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,6))

plt.plot(
    fpr,
    tpr,
    color="darkorange",
    linewidth=2,
    label=f"AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="navy"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "roc_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("ROC curve saved.")

# ==========================================================
# Precision–Recall Curve
# ==========================================================

precision_curve, recall_curve, _ = precision_recall_curve(
    test_labels,
    predicted_probs
)

plt.figure(figsize=(7,6))

plt.plot(
    recall_curve,
    precision_curve,
    color="green",
    linewidth=2
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "precision_recall_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Precision–Recall curve saved.")

# ==========================================================
# Save Sample Predictions
# ==========================================================

results = pd.DataFrame({
    "Email": test_texts,
    "Actual Label": test_labels,
    "Predicted Label": predicted_labels
})

results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "sample_predictions.csv"
    ),
    index=False
)

print("Sample predictions saved.")

# ==========================================================
# Summary
# ==========================================================

print("\nEvaluation Complete\n")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\nGenerated Files")

print("-------------------------")

print("Classification_Report.txt")
print("metrics.json")
print("confusion_matrix.png")
print("roc_curve.png")
print("precision_recall_curve.png")
print("sample_predictions.csv")