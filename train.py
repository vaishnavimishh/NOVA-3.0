"""Train and compare NOVA traditional ML baselines.

Usage:
    python train.py
    python train.py --data data/news_dataset.csv

The current bundled dataset is a tiny, manually authored demo set. Metrics from
it are for pipeline verification only and must not be presented as real-world
fake-news detection performance.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=1,
            max_features=20000,
            sublinear_tf=True,
        )),
        ("classifier", classifier),
    ])


def evaluate(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    scores = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)
        classes = list(model.classes_)
        if "FAKE" in classes:
            scores = probabilities[:, classes.index("FAKE")]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X_test)
        classes = list(model.classes_)
        scores = raw if classes[-1] == "FAKE" else -raw

    labels = ["FAKE", "REAL"]
    result = {
        "name": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_fake": float(precision_score(y_test, predictions, pos_label="FAKE", zero_division=0)),
        "recall_fake": float(recall_score(y_test, predictions, pos_label="FAKE", zero_division=0)),
        "f1_fake": float(f1_score(y_test, predictions, pos_label="FAKE", zero_division=0)),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "classification_report": classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0),
    }
    if scores is not None and len(set(y_test)) == 2:
        result["roc_auc"] = float(roc_auc_score((y_test == "FAKE").astype(int), scores))
    else:
        result["roc_auc"] = None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/news_dataset.csv", help="CSV containing text and label columns")
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    data_path = (BASE / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    df = pd.read_csv(data_path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {sorted(required)}")

    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["text"].str.len() >= 15]
    df = df[df["label"].isin(["REAL", "FAKE"])]
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    if df["label"].nunique() != 2 or df["label"].value_counts().min() < 2:
        raise ValueError("Need at least two examples from each class (REAL and FAKE).")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=args.test_size,
        random_state=42, stratify=df["label"],
    )

    models = {
        "Logistic Regression": make_pipeline(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        )),
        "Linear SVM": make_pipeline(LinearSVC(
            class_weight="balanced", random_state=42
        )),
    }

    results = {}
    for key, model in models.items():
        model.fit(X_train, y_train)
        results[key] = evaluate(key, model, X_test, y_test)
        print(f"{key}: accuracy={results[key]['accuracy']:.3f}, F1(FAKE)={results[key]['f1_fake']:.3f}")

    # Keep Logistic Regression as the serving model for backward compatibility
    # with app.py's current predict_proba() and coefficient explanation logic.
    models_dir = BASE / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(models["Logistic Regression"], models_dir / "news_classifier.joblib")
    joblib.dump(models["Linear SVM"], models_dir / "linear_svm.joblib")

    metrics = {
        "project_version": "3.0-development",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "file": str(data_path.relative_to(BASE)) if data_path.is_relative_to(BASE) else data_path.name,
            "rows_after_cleaning": int(len(df)),
            "class_counts": {k: int(v) for k, v in df["label"].value_counts().to_dict().items()},
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "deduplicated": True,
        },
        "split": {"method": "stratified train/test split", "test_size": args.test_size, "random_state": 42},
        "models": results,
        "selected_serving_model": "Logistic Regression",
        "warning": (
            "The bundled dataset is a small manually authored demonstration set. "
            "These hold-out metrics only verify the training pipeline and do not "
            "measure real-world misinformation detection. Use a larger, independently "
            "sourced dataset and an untouched test set for meaningful evaluation."
        ),
    }
    (models_dir / "model_comparison.json").write_text(json.dumps(metrics, indent=2))
    # Keep the legacy metrics endpoint usable until the frontend is upgraded.
    lr = results["Logistic Regression"]
    legacy = {
        "accuracy": lr["accuracy"],
        "precision": lr["precision_fake"],
        "recall": lr["recall_fake"],
        "f1": lr["f1_fake"],
        "y_true": y_test.tolist(),
        "y_pred": models["Logistic Regression"].predict(X_test).tolist(),
    }
    (models_dir / "metrics.json").write_text(json.dumps(legacy, indent=2))
    print(f"\nSaved models and metrics in: {models_dir}")
    print("IMPORTANT: These results are not evidence of real-world performance.")


if __name__ == "__main__":
    main()
