
import pandas as pd
import json

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score

DATA_PATH = Path("data/processed/nova_headlines.csv")

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["title", "label", "source"])
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

df["target"] = df["label"].map({
    "FAKE": 0,
    "REAL": 1
})

print("\nNOVA DOMAIN SHIFT INVESTIGATION")
print("=" * 55)

# 1. Dataset and label distribution
print("\n1. Source and label distribution")
print(pd.crosstab(df["source"], df["label"]))

# 2. Majority class baseline
print("\n2. Majority class baseline")

for source in ["GossipCop", "PolitiFact"]:
    subset = df[df["source"] == source]
    majority_accuracy = subset["label"].value_counts(
        normalize=True
    ).max()

    print(
        f"{source}: {majority_accuracy:.4f} "
        "majority-class accuracy"
    )

# 3. Headline overlap across sources
print("\n3. Cross-source headline overlap")

def normalize(text):
    return " ".join(str(text).lower().split())

df["normalized"] = df["title"].apply(normalize)

gossip_titles = set(
    df[df["source"] == "GossipCop"]["normalized"]
)

politifact_titles = set(
    df[df["source"] == "PolitiFact"]["normalized"]
)

overlap = gossip_titles.intersection(politifact_titles)

print("Unique GossipCop headlines:", len(gossip_titles))
print("Unique PolitiFact headlines:", len(politifact_titles))
print("Exact cross-source overlap:", len(overlap))

# 4. Within-source validation
print("\n4. Within-source cross-validation")

results = {}

for source in ["GossipCop", "PolitiFact"]:

    subset = df[df["source"] == source]

    X = subset["title"]
    y = subset["target"]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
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

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro",
            "roc_auc": "roc_auc"
        },
        n_jobs=-1
    )

    results[source] = {
        metric: float(scores[f"test_{metric}"].mean())
        for metric in ["accuracy", "macro_f1", "roc_auc"]
    }

    print(f"\n{source}")
    print("Accuracy:", round(results[source]["accuracy"], 4))
    print("Macro F1:", round(results[source]["macro_f1"], 4))
    print("ROC-AUC:", round(results[source]["roc_auc"], 4))

# Save report
output = Path("models/domain_shift")
output.mkdir(parents=True, exist_ok=True)

with open(output / "investigation.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nInvestigation completed.")
print("Results saved in models/domain_shift/")
