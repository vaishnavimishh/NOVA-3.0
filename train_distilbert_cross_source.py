
import os
import json
import numpy as np
import pandas as pd
import torch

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

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm


# ==========================================
# NOVA STRICT CROSS-SOURCE DISTILBERT
# ==========================================

MODEL_NAME = "distilbert/distilbert-base-uncased"
DATA_PATH = "data/processed/nova_headlines.csv"
OUTPUT_DIR = "models/distilbert_strict_cross_source"

EPOCHS = 2
BATCH_SIZE = 8
MAX_LENGTH = 128
LEARNING_RATE = 2e-5

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nNOVA STRICT CROSS-SOURCE EXPERIMENT")
print("=" * 55)
print("Device:", device)


# ==========================================
# DATASET CLASS
# ==========================================

class HeadlineDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            str(self.texts[index]),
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


# ==========================================
# TRAIN AND EVALUATE ONE DIRECTION
# ==========================================

def run_experiment(train_source, test_source):

    print("\n" + "=" * 55)
    print(f"TRAIN: {train_source} -> TEST: {test_source}")
    print("=" * 55)

    train_df = df[df["source"] == train_source].copy()
    test_df = df[df["source"] == test_source].copy()

    label_map = {"FAKE": 0, "REAL": 1}

    train_df["label_id"] = train_df["label"].map(label_map)
    test_df["label_id"] = test_df["label"].map(label_map)

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    # Split ONLY the training source.
    # The test source remains completely untouched.

    train_part, val_part = train_test_split(
        train_df,
        test_size=0.10,
        random_state=42,
        stratify=train_df["label_id"]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = HeadlineDataset(
        train_part["title"].tolist(),
        train_part["label_id"].tolist(),
        tokenizer
    )

    val_dataset = HeadlineDataset(
        val_part["title"].tolist(),
        val_part["label_id"].tolist(),
        tokenizer
    )

    test_dataset = HeadlineDataset(
        test_df["title"].tolist(),
        test_df["label_id"].tolist(),
        tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    print("\nLoading fresh DistilBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_f1 = -1

    # ======================================
    # TRAINING
    # ======================================

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch in progress:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(loss=loss.item())

        average_loss = total_loss / len(train_loader)

        # Validation on training source only

        model.eval()
        val_predictions = []
        val_actual = []

        with torch.no_grad():

            for batch in val_loader:

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                predictions = torch.argmax(
                    outputs.logits,
                    dim=1
                )

                val_predictions.extend(
                    predictions.cpu().numpy()
                )

                val_actual.extend(
                    batch["labels"].numpy()
                )

        val_f1 = f1_score(
            val_actual,
            val_predictions,
            average="macro"
        )

        print(f"\nEpoch {epoch + 1}")
        print("Training loss:", round(average_loss, 4))
        print("Validation macro F1:", round(val_f1, 4))

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            model.save_pretrained(
                os.path.join(OUTPUT_DIR, train_source)
            )

            tokenizer.save_pretrained(
                os.path.join(OUTPUT_DIR, train_source)
            )

            print("Best model saved!")

    # ======================================
    # TEST ON UNSEEN SOURCE
    # ======================================

    print("\nTesting on completely unseen source...")

    best_model_path = os.path.join(
        OUTPUT_DIR,
        train_source
    )

    del model

    model = AutoModelForSequenceClassification.from_pretrained(
        best_model_path
    ).to(device)

    model.eval()

    predictions = []
    actual = []
    probabilities = []

    with torch.no_grad():

        for batch in tqdm(test_loader, desc="Testing"):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(
                outputs.logits,
                dim=1
            )

            preds = torch.argmax(
                probs,
                dim=1
            )

            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs[:, 1].cpu().numpy())
            actual.extend(batch["labels"].numpy())

    results = {
        "train_source": train_source,
        "test_source": test_source,
        "training_records": len(train_part),
        "validation_records": len(val_part),
        "testing_records": len(test_df),
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions)),
        "recall": float(recall_score(actual, predictions)),
        "macro_f1": float(
            f1_score(actual, predictions, average="macro")
        ),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "classification_report": classification_report(
            actual,
            predictions,
            target_names=["FAKE", "REAL"],
            output_dict=True
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predictions
        ).tolist()
    }

    print("\nFINAL UNSEEN-SOURCE RESULTS")
    print("=" * 55)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "macro_f1",
        "roc_auc"
    ]:
        print(metric + ":", round(results[metric], 4))

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predictions,
            target_names=["FAKE", "REAL"]
        )
    )

    print("Confusion matrix:")
    print(results["confusion_matrix"])

    return results


# ==========================================
# MAIN PROGRAM
# ==========================================

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "label", "source"])

all_results = {}

# Experiment A
all_results["GossipCop_to_PolitiFact"] = run_experiment(
    "GossipCop",
    "PolitiFact"
)

# Experiment B
all_results["PolitiFact_to_GossipCop"] = run_experiment(
    "PolitiFact",
    "GossipCop"
)

results_path = os.path.join(
    OUTPUT_DIR,
    "strict_cross_source_results.json"
)

with open(results_path, "w") as file:
    json.dump(all_results, file, indent=4)

print("\n" + "=" * 55)
print("NOVA STRICT CROSS-SOURCE EXPERIMENT COMPLETED")
print("Results saved to:", results_path)
print("=" * 55)
