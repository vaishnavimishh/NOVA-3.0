
import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Configuration
DATA_PATH = "data/processed/nova_headlines.csv"
MODEL_PATH = "models/distilbert"
OUTPUT_DIR = Path("models/distilbert_cross_source")

MAX_LENGTH = 128
BATCH_SIZE = 8

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("\nNOVA DISTILBERT CROSS-SOURCE VALIDATION")
print("=" * 55)
print("Device:", device)

# Load dataset
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["title", "label", "source"]).copy()

df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

df["label_id"] = df["label"].map({
    "FAKE": 0,
    "REAL": 1
})

df = df.dropna(subset=["label_id"])
df["label_id"] = df["label_id"].astype(int)

print("\nSource distribution:")
print(df.groupby(["source", "label"]).size())

# Load trained model and tokenizer
print("\nLoading trained DistilBERT...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()


# Dataset class
class NewsDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["title"].tolist()
        self.labels = dataframe["label_id"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def evaluate_source(dataframe, source_name):

    dataset = NewsDataset(dataframe)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    actual = []
    predicted = []
    probabilities = []

    with torch.no_grad():

        for batch in loader:

            labels = batch.pop("labels")

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            actual.extend(labels.tolist())
            predicted.extend(preds.cpu().tolist())
            probabilities.extend(probs[:, 1].cpu().tolist())

    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "macro_f1": f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),
        "roc_auc": roc_auc_score(actual, probabilities)
    }

    print("\n" + "=" * 55)
    print("TEST SOURCE:", source_name)
    print("=" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(
        actual,
        predicted,
        target_names=["FAKE", "REAL"],
        zero_division=0
    ))

    matrix = confusion_matrix(actual, predicted)

    print("Confusion matrix:")
    print(matrix)

    return {
        "source": source_name,
        "records": len(actual),
        "metrics": metrics,
        "confusion_matrix": matrix.tolist()
    }


# Evaluate separately on each source
results = []

for source_name in ["GossipCop", "PolitiFact"]:

    source_df = df[df["source"] == source_name].copy()

    result = evaluate_source(source_df, source_name)

    results.append(result)


# Save results
with open(
    OUTPUT_DIR / "results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 55)
print("CROSS-SOURCE EVALUATION COMPLETED")
print("Results saved in:", OUTPUT_DIR)
print("=" * 55)
