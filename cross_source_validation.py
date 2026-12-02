
import json
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = Path("data/processed/nova_headlines.csv")
OUTPUT_DIR = Path("models/cross_source")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "label", "source"])
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

df["target"] = df["label"].map({"FAKE": 0, "REAL": 1})

sources = ["GossipCop", "PolitiFact"]

experiments = [
    ("GossipCop", "PolitiFact"),
    ("PolitiFact", "GossipCop")
]

results = {}

for train_source, test_source in experiments:

    train_df = df[df["source"] == train_source]
    test_df = df[df["source"] == test_source]

    X_train = train_df["title"]
    y_train = train_df["target"]

    X_test = test_df["title"]
    y_test = test_df["target"]

    print("\n" + "=" * 60)
    print(f"TRAIN: {train_source} -> TEST: {test_source}")
    print("=" * 60)

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    results[f"{train_source}_to_{test_source}"] = {}

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    }

    for model_name, classifier in models.items():

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True
            )),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        scores = pipeline.decision_function(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        macro_f1 = f1_score(
            y_test, predictions, average="macro"
        )
        auc = roc_auc_score(y_test, scores)

        matrix = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        results[f"{train_source}_to_{test_source}"][
            model_name
        ] = {
            "accuracy": float(accuracy),
            "precision_real": float(precision),
            "recall_real": float(recall),
            "macro_f1": float(macro_f1),
            "roc_auc": float(auc),
            "confusion_matrix": matrix.tolist()
        }

        print(f"\nMODEL: {model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"ROC-AUC: {auc:.4f}")

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0
        ))

        print("Confusion matrix:")
        print(matrix)

with open(OUTPUT_DIR / "cross_source_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("CROSS-SOURCE VALIDATION COMPLETED")
print("Results saved to:", OUTPUT_DIR)
print("=" * 60)
