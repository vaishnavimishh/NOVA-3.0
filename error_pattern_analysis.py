
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import re

print("\nNOVA ERROR PATTERN ANALYSIS")
print("=" * 55)

# Load model predictions
file_path = Path("research/explainability/all_predictions.csv")
df = pd.read_csv(file_path)

print("\nTotal predictions:", len(df))

# Identify incorrect predictions
errors = df[df["actual"] != df["predicted"]].copy()

# Separate the two error types
fake_as_real = errors[
    (errors["actual"] == "FAKE") &
    (errors["predicted"] == "REAL")
]

real_as_fake = errors[
    (errors["actual"] == "REAL") &
    (errors["predicted"] == "FAKE")
]

print("\n1. ERROR DISTRIBUTION")
print("-" * 40)
print("Total errors:", len(errors))
print("FAKE predicted as REAL:", len(fake_as_real))
print("REAL predicted as FAKE:", len(real_as_fake))

# Analyze error distribution by source
print("\n2. ERRORS BY SOURCE")
print("-" * 40)

source_errors = errors.groupby(
    ["source", "actual", "predicted"]
).size().reset_index(name="count")

print(source_errors.to_string(index=False))

# Compare headline lengths
df["headline_length"] = df["title"].fillna("").str.split().str.len()

# Update errors after creating headline_length
errors = df[df["actual"] != df["predicted"]].copy()

fake_as_real = errors[
    (errors["actual"] == "FAKE") &
    (errors["predicted"] == "REAL")
]

real_as_fake = errors[
    (errors["actual"] == "REAL") &
    (errors["predicted"] == "FAKE")
]

print("\n3. HEADLINE LENGTH ANALYSIS")
print("-" * 40)

print("Correct predictions - average words:",
      round(df[df["actual"] == df["predicted"]]["headline_length"].mean(), 2))

print("Incorrect predictions - average words:",
      round(errors["headline_length"].mean(), 2))

print("\n4. MOST COMMON WORDS IN EACH ERROR TYPE")
print("-" * 40)

def common_words(data, limit=15):
    text = " ".join(data["title"].fillna("").astype(str)).lower()
    words = re.findall(r"\b[a-z]{3,}\b", text)

    stop_words = {
        "the", "and", "for", "with", "that", "this",
        "from", "was", "were", "are", "has", "have",
        "had", "his", "her", "their", "they", "you",
        "but", "not", "about", "after", "before",
        "what", "when", "where", "who", "how", "why",
        "will", "into", "over", "under", "she", "him"
    }

    words = [word for word in words if word not in stop_words]

    return Counter(words).most_common(limit)


print("\nFAKE predicted as REAL:")
print(common_words(fake_as_real))

print("\nREAL predicted as FAKE:")
print(common_words(real_as_fake))

# Save results
output_dir = Path("research/error_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

errors.to_csv(
    output_dir / "all_errors.csv",
    index=False
)

source_errors.to_csv(
    output_dir / "source_error_patterns.csv",
    index=False
)

summary = pd.DataFrame({
    "measurement": [
        "Total predictions",
        "Total errors",
        "FAKE predicted as REAL",
        "REAL predicted as FAKE",
        "Average words in correct headlines",
        "Average words in incorrect headlines"
    ],
    "value": [
        len(df),
        len(errors),
        len(fake_as_real),
        len(real_as_fake),
        df[df["actual"] == df["predicted"]]["headline_length"].mean(),
        errors["headline_length"].mean()
    ]
})

summary.to_csv(
    output_dir / "error_analysis_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("ERROR PATTERN ANALYSIS COMPLETED!")
print("Results saved in:", output_dir)
