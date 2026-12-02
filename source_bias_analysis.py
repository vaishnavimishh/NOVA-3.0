
import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = Path("data/processed/nova_headlines.csv")
OUTPUT_DIR = Path("models/source_bias")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "source"])
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

X = df["title"]
y = df["source"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nNOVA SOURCE IDENTIFICATION EXPERIMENT")
print("=" * 50)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_acc = balanced_accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

print("\nSOURCE IDENTIFICATION RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced_acc, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification report:")
print(classification_report(y_test, predictions))

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["GossipCop", "PolitiFact"]
)

print("Confusion matrix:")
print(matrix)

results = {
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_acc),
    "macro_f1": float(macro_f1),
    "confusion_matrix": matrix.tolist()
}

with open(OUTPUT_DIR / "source_identification.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to:", OUTPUT_DIR)
