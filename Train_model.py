!pip install -q transformers datasets accelerate evaluate scikit-learn

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")
test_df = pd.read_csv("test.csv")

TEXT_COL = "text_combined"
LABEL_COL = "label"

train_texts = train_df[TEXT_COL].astype(str).tolist()
train_labels = train_df[LABEL_COL].tolist()

val_texts = val_df[TEXT_COL].astype(str).tolist()
val_labels = val_df[LABEL_COL].tolist()

test_texts = test_df[TEXT_COL].astype(str).tolist()
test_labels = test_df[LABEL_COL].tolist()

tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=512
)

val_encodings = tokenizer(
    val_texts,
    truncation=True,
    padding=True,
    max_length=512
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=512
)

class EmailDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):

        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }

        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)

train_dataset = EmailDataset(train_encodings, train_labels)
val_dataset = EmailDataset(val_encodings, val_labels)
test_dataset = EmailDataset(test_encodings, test_labels)

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

def compute_metrics(pred):

    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary"
    )

    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

training_args = TrainingArguments(

    output_dir="./results",

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="accuracy",

    num_train_epochs=2,

    learning_rate=2e-5,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    weight_decay=0.01,

    logging_steps=100,

    report_to="none",

    save_total_limit=1
)

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    compute_metrics=compute_metrics
)

trainer.train()

model.save_pretrained("phishing_bert_model")
tokenizer.save_pretrained("phishing_bert_model")

print("Model saved successfully.")

results = trainer.evaluate(test_dataset)

print(results)

predictions = trainer.predict(test_dataset)

predicted_labels = np.argmax(predictions.predictions, axis=1)

cm = confusion_matrix(test_labels, predicted_labels)

print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot(cmap="Blues")

plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

print(classification_report(test_labels, predicted_labels))

!zip -r phishing_bert_model.zip phishing_bert_model

from google.colab import files

files.download("phishing_bert_model.zip")
files.download("confusion_matrix.png")s