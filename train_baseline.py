
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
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
    confusion_matrix,
    classification_report
)

# Paths
DATA_PATH = Path("data/processed/nova_headlines.csv")
MODEL_DIR = Path("models/phase1_baseline")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "label"])
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

X = df["title"]
y = df["label"].map({"FAKE": 0, "REAL": 1})

print("\nNOVA PHASE 1: ML BASELINE")
print("=" * 50)
print("Total headlines:", len(df))
print("\nClass distribution:")
print(y.map({0: "FAKE", 1: "REAL"}).value_counts())

# Split before fitting TF-IDF
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Models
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

results = {}

for name, classifier in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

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

    # ROC-AUC using continuous decision scores
    scores = pipeline.decision_function(X_test)
    auc = roc_auc_score(y_test, scores)

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    results[name] = {
        "accuracy": float(accuracy),
        "precision_real": float(precision),
        "recall_real": float(recall),
        "macro_f1": float(macro_f1),
        "roc_auc": float(auc),
        "confusion_matrix": matrix.tolist()
    }

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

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

    filename = (
        "logistic_regression.joblib"
        if name == "Logistic Regression"
        else "linear_svm.joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / filename
    )

# Save experiment results
with open(MODEL_DIR / "metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 50)
print("NOVA BASELINE TRAINING COMPLETED")
print("Models saved in:", MODEL_DIR)
print("Metrics saved in: metrics.json")
print("=" * 50)
