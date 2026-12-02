
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "models/distilbert"
DATA_PATH = "data/processed/nova_headlines.csv"
OUTPUT_DIR = Path("research/explainability")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nNOVA MODEL EXPLAINABILITY")
print("=" * 50)

# Load dataset
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["title", "label"]).copy()

label_map = {"FAKE": 0, "REAL": 1}
df["label_id"] = df["label"].map(label_map)
df = df.dropna(subset=["label_id"])
df["label_id"] = df["label_id"].astype(int)

# Recreate the original test split
from sklearn.model_selection import train_test_split

_, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label_id"]
)

print("Test records:", len(test_df))

# Load trained model and tokenizer
print("\nLoading trained DistilBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Model loaded on:", device)

# Predict in batches
predictions = []
probabilities = []

titles = test_df["title"].astype(str).tolist()

for start in range(0, len(titles), 16):
    batch_titles = titles[start:start + 16]

    inputs = tokenizer(
        batch_titles,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

    predictions.extend(
        torch.argmax(probs, dim=1).cpu().numpy()
    )

    probabilities.extend(
        probs.cpu().numpy()
    )

# Prepare results
results = test_df[["title", "label", "source"]].copy()

results["actual"] = results["label"]
results["predicted"] = [
    "REAL" if p == 1 else "FAKE"
    for p in predictions
]

probabilities = np.array(probabilities)

results["fake_probability"] = probabilities[:, 0]
results["real_probability"] = probabilities[:, 1]

results["confidence"] = probabilities.max(axis=1)
results["correct"] = (
    results["actual"] == results["predicted"]
)

# Save all predictions
results.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

# Save incorrect predictions
errors = results[~results["correct"]].copy()

errors.to_csv(
    OUTPUT_DIR / "misclassified_headlines.csv",
    index=False
)

# Save highly confident incorrect predictions
confident_errors = errors[
    errors["confidence"] >= 0.90
].copy()

confident_errors.to_csv(
    OUTPUT_DIR / "high_confidence_errors.csv",
    index=False
)

# Print evaluation
print("\nEXPLAINABILITY EXPERIMENT RESULTS")
print("=" * 50)

print("Accuracy:", round(results["correct"].mean(), 4))
print("Incorrect predictions:", len(errors))
print("High-confidence errors:", len(confident_errors))

print("\nClassification Report:")
print(
    classification_report(
        results["actual"],
        results["predicted"],
        labels=["FAKE", "REAL"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        results["actual"],
        results["predicted"],
        labels=["FAKE", "REAL"]
    )
)

# Save source-wise error analysis
source_errors = (
    results.groupby("source")
    .agg(
        total_records=("correct", "count"),
        correct_predictions=("correct", "sum"),
        accuracy=("correct", "mean")
    )
    .reset_index()
)

source_errors["error_count"] = (
    source_errors["total_records"]
    - source_errors["correct_predictions"]
)

source_errors.to_csv(
    OUTPUT_DIR / "source_error_analysis.csv",
    index=False
)

print("\nSource-wise accuracy:")
print(source_errors.to_string(index=False))

print("\nFiles saved in:", OUTPUT_DIR)
print("NOVA EXPLAINABILITY EXPERIMENT COMPLETED!")
