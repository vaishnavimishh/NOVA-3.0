import os
import re
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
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
# NOVA 3.0 - STRICT CROSS-SOURCE V2
# ==========================================

MODEL_NAME = "distilbert/distilbert-base-uncased"
DATA_PATH = Path("data/processed/nova_headlines.csv")
OUTPUT_DIR = Path("models/distilbert_strict_cross_source_v2")

EPOCHS = 2
BATCH_SIZE = 8
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
RANDOM_SEED = 42

LABEL_MAP = {"FAKE": 0, "REAL": 1}
ID2LABEL = {0: "FAKE", 1: "REAL"}
LABEL2ID = {"FAKE": 0, "REAL": 1}

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def normalize_title(text):
    text = str(text).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


print("\nNOVA 3.0 - STRICT CROSS-SOURCE V2")
print("=" * 60)
print("Device:", device)
print("Seed:", RANDOM_SEED)
print("Epochs:", EPOCHS)


# ==========================================
# LOAD AND CLEAN DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = {"title", "label", "source"}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

df = df.dropna(subset=["title", "label", "source"]).copy()

df["title"] = df["title"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.upper()
df["source"] = df["source"].astype(str).str.strip()

df = df[df["title"] != ""].copy()
df = df[df["label"].isin(LABEL_MAP)].copy()
df = df[df["source"].isin(["GossipCop", "PolitiFact"])].copy()

df["label_id"] = df["label"].map(LABEL_MAP).astype(int)
df["normalized_title"] = df["title"].apply(normalize_title)

print("\nCLEAN DATASET")
print("Total records:", len(df))
print("\nSource and label distribution:")
print(df.groupby(["source", "label"]).size())


# ==========================================
# DATASET CLASS
# ==========================================

class HeadlineDataset(Dataset):

    def __init__(self, dataframe, tokenizer):
        self.texts = dataframe["title"].tolist()
        self.labels = dataframe["label_id"].tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = self.tokenizer(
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


# ==========================================
# EVALUATION HELPER
# ==========================================

def evaluate(model, loader):
    model.eval()

    actual = []
    predictions = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            actual.extend(batch["labels"].tolist())
            predictions.extend(preds.cpu().tolist())
            probabilities.extend(probs[:, 1].cpu().tolist())

    return actual, predictions, probabilities


# ==========================================
# ONE STRICT CROSS-SOURCE EXPERIMENT
# ==========================================

def run_experiment(train_source, test_source):

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 60)
    print(f"TRAIN: {train_source} -> TEST: {test_source}")
    print("=" * 60)

    train_df = df[df["source"] == train_source].copy()
    test_df = df[df["source"] == test_source].copy()

    # Remove repeated titles within each source.
    train_df = train_df.drop_duplicates(
        subset=["normalized_title"]
    ).copy()

    test_df = test_df.drop_duplicates(
        subset=["normalized_title"]
    ).copy()

    # Prevent exact normalized title overlap between
    # training and test sources.
    test_titles = set(test_df["normalized_title"])

    overlap_mask = train_df["normalized_title"].isin(test_titles)
    overlap_count = int(overlap_mask.sum())

    train_df = train_df[~overlap_mask].copy()

    print("Exact cross-source overlaps removed from training:",
          overlap_count)
    print("Training source records:", len(train_df))
    print("Unseen test source records:", len(test_df))

    if train_df["label_id"].nunique() != 2:
        raise ValueError(f"{train_source} does not contain both classes.")

    if test_df["label_id"].nunique() != 2:
        raise ValueError(f"{test_source} does not contain both classes.")

    # Split only the training source.
    train_part, val_part = train_test_split(
        train_df,
        test_size=0.10,
        random_state=RANDOM_SEED,
        stratify=train_df["label_id"]
    )

    print("Training records after split:", len(train_part))
    print("Validation records:", len(val_part))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = HeadlineDataset(train_part, tokenizer)
    val_dataset = HeadlineDataset(val_part, tokenizer)
    test_dataset = HeadlineDataset(test_df, tokenizer)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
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

    # Explicit class metadata.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_f1 = -1.0

    model_dir = OUTPUT_DIR / train_source

    # Do not accidentally reuse an old checkpoint.
    if model_dir.exists():
        shutil.rmtree(model_dir)

    # ======================================
    # TRAINING
    # ======================================

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"{train_source} Epoch {epoch + 1}/{EPOCHS}"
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
            progress.set_postfix(loss=round(loss.item(), 4))

        average_loss = total_loss / len(train_loader)

        val_actual, val_predictions, _ = evaluate(
            model,
            val_loader
        )

        val_f1 = f1_score(
            val_actual,
            val_predictions,
            average="macro",
            zero_division=0
        )

        print(f"\nEpoch {epoch + 1}")
        print("Training loss:", round(average_loss, 4))
        print("Validation macro F1:", round(val_f1, 4))

        # Save only the best validation checkpoint.
        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            model.config.id2label = ID2LABEL
            model.config.label2id = LABEL2ID

            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

            print("Best checkpoint saved.")

    # ======================================
    # TEST ON UNSEEN SOURCE
    # ======================================

    del model

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    best_model = AutoModelForSequenceClassification.from_pretrained(
        model_dir
    ).to(device)

    best_model.eval()

    actual, predictions, probabilities = evaluate(
        best_model,
        test_loader
    )

    metrics = {
        "accuracy": float(accuracy_score(actual, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(actual, predictions)
        ),
        "precision_real": float(
            precision_score(actual, predictions, pos_label=1,
                            zero_division=0)
        ),
        "recall_real": float(
            recall_score(actual, predictions, pos_label=1,
                         zero_division=0)
        ),
        "macro_f1": float(
            f1_score(actual, predictions, average="macro",
                     zero_division=0)
        ),
        "roc_auc_real": float(
            roc_auc_score(actual, probabilities)
        )
    }

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        output_dict=True,
        zero_division=0
    )

    print("\nFINAL UNSEEN-SOURCE RESULTS")
    print("-" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        zero_division=0
    ))

    print("Confusion matrix [FAKE, REAL]:")
    print(matrix)

    result = {
        "train_source": train_source,
        "test_source": test_source,
        "random_seed": RANDOM_SEED,
        "epochs": EPOCHS,
        "training_records": len(train_part),
        "validation_records": len(val_part),
        "test_records": len(test_df),
        "exact_cross_source_overlaps_removed": overlap_count,
        "best_validation_macro_f1": float(best_val_f1),
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_label_order": ["FAKE", "REAL"]
    }

    del best_model

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return result


# ==========================================
# RUN BOTH DIRECTIONS
# ==========================================

all_results = {}

all_results["GossipCop_to_PolitiFact"] = run_experiment(
    "GossipCop",
    "PolitiFact"
)

all_results["PolitiFact_to_GossipCop"] = run_experiment(
    "PolitiFact",
    "GossipCop"
)

results_path = OUTPUT_DIR / "strict_cross_source_results.json"

with open(results_path, "w") as file:
    json.dump(all_results, file, indent=4)

print("\n" + "=" * 60)
print("NOVA STRICT CROSS-SOURCE V2 COMPLETED")
print("Results saved to:", results_path)
print("Models saved to:", OUTPUT_DIR)
print("=" * 60)
