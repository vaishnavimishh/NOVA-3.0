
import os

# Allow CPU fallback for MPS operations not yet supported
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "distilbert/distilbert-base-uncased"

DATA_PATH = "data/processed/nova_headlines.csv"
OUTPUT_DIR = Path("models/distilbert")

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("\nNOVA DISTILBERT TRAINING")
print("=" * 55)
print("Device:", device)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "label"]).copy()

df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

label_map = {
    "FAKE": 0,
    "REAL": 1
}

df["label_id"] = df["label"].map(label_map)
df = df.dropna(subset=["label_id"])

texts = df["title"].tolist()
labels = df["label_id"].astype(int).tolist()

print("\nDataset records:", len(texts))
print("FAKE:", labels.count(0))
print("REAL:", labels.count(1))


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.10,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print("\nData split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# --------------------------------------------------
# 4. TOKENIZER
# --------------------------------------------------

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class HeadlineDataset(Dataset):

    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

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

        item = {
            key: value.squeeze(0)
            for key, value in encoding.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


train_dataset = HeadlineDataset(X_train, y_train)
val_dataset = HeadlineDataset(X_val, y_val)
test_dataset = HeadlineDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# 5. LOAD CLASSIFICATION MODEL
# --------------------------------------------------

print("\nLoading DistilBERT classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "FAKE", 1: "REAL"},
    label2id={"FAKE": 0, "REAL": 1}
)

model.to(device)


# --------------------------------------------------
# 6. HANDLE CLASS IMBALANCE
# --------------------------------------------------

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=np.array(y_train)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

loss_function = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# --------------------------------------------------
# 7. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            labels_batch = batch.pop("labels")

            outputs = model(**batch)

            loss = loss_function(
                outputs.logits,
                labels_batch
            )

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            total_loss += loss.item()

            all_labels.extend(labels_batch.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(
                probabilities[:, 1].cpu().tolist()
            )

    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(
            all_labels, all_predictions
        ),
        "precision": precision_score(
            all_labels, all_predictions,
            zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions,
            zero_division=0
        ),
        "macro_f1": f1_score(
            all_labels, all_predictions,
            average="macro",
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            all_labels, all_probabilities
        )
    }

    return metrics


# --------------------------------------------------
# 8. TRAINING
# --------------------------------------------------

best_val_f1 = -1

print("\nStarting training...")

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels_batch = batch.pop("labels")

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = loss_function(
            outputs.logits,
            labels_batch
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += loss.item()

        if (step + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {step + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = total_train_loss / len(train_loader)

    val_metrics = evaluate_model(val_loader)

    print("\nEpoch:", epoch + 1)
    print("Training loss:", round(average_loss, 4))
    print("Validation loss:", round(val_metrics["loss"], 4))
    print("Validation accuracy:", round(val_metrics["accuracy"], 4))
    print("Validation macro F1:", round(val_metrics["macro_f1"], 4))

    if val_metrics["macro_f1"] > best_val_f1:

        best_val_f1 = val_metrics["macro_f1"]

        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Best model saved!")


# --------------------------------------------------
# 9. LOAD BEST MODEL AND TEST
# --------------------------------------------------

print("\nLoading best model for final testing...")

model = AutoModelForSequenceClassification.from_pretrained(
    OUTPUT_DIR
)

model.to(device)

test_metrics = evaluate_model(test_loader)

print("\nFINAL TEST RESULTS")
print("=" * 55)

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")


# Generate detailed classification report

model.eval()

actual = []
predicted = []
probabilities = []

with torch.no_grad():

    for batch in test_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels_batch = batch.pop("labels")

        outputs = model(**batch)

        probs = torch.softmax(outputs.logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        actual.extend(labels_batch.cpu().tolist())
        predicted.extend(preds.cpu().tolist())
        probabilities.extend(probs[:, 1].cpu().tolist())


report = classification_report(
    actual,
    predicted,
    target_names=["FAKE", "REAL"],
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(actual, predicted)

results = {
    "model": "DistilBERT",
    "base_model": MODEL_NAME,
    "device": str(device),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "test_records": len(actual),
    "metrics": test_metrics,
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

with open(
    OUTPUT_DIR / "metrics.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nClassification report:")
print(
    classification_report(
        actual,
        predicted,
        target_names=["FAKE", "REAL"],
        zero_division=0
    )
)

print("Confusion matrix:")
print(matrix)

print("\nNOVA DISTILBERT TRAINING COMPLETED")
print("Model saved in:", OUTPUT_DIR)
print("Metrics saved in:", OUTPUT_DIR / "metrics.json")
