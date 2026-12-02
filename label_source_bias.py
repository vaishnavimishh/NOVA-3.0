
import pandas as pd
import json

from pathlib import Path
from scipy.stats import chi2_contingency

DATA_PATH = Path("data/processed/nova_headlines.csv")
OUTPUT_DIR = Path("models/source_bias")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\nNOVA LABEL-SOURCE BIAS ANALYSIS")
print("=" * 55)

# Source and label distribution
table = pd.crosstab(df["source"], df["label"])

print("\nSource-label distribution:")
print(table)

print("\nSource-wise percentages:")
print(table.div(table.sum(axis=1), axis=0) * 100)

# Chi-square test
chi2, p_value, dof, expected = chi2_contingency(table)

# Cramer's V
n = table.to_numpy().sum()
minimum_dimension = min(table.shape) - 1

cramers_v = (
    (chi2 / (n * minimum_dimension)) ** 0.5
)

print("\nCHI-SQUARE TEST")
print("Chi-square:", round(chi2, 4))
print("Degrees of freedom:", dof)
print("P-value:", p_value)

print("\nCRAMER'S V")
print(round(cramers_v, 4))

# Source-only majority baseline
correct = 0

for source in df["source"].unique():

    subset = df[df["source"] == source]

    majority_label = subset["label"].mode()[0]

    correct += (
        subset["label"] == majority_label
    ).sum()

source_baseline = correct / len(df)

print("\nSOURCE-ONLY BASELINE")
print("Accuracy:", round(source_baseline, 4))

results = {
    "chi_square": float(chi2),
    "p_value": float(p_value),
    "degrees_of_freedom": int(dof),
    "cramers_v": float(cramers_v),
    "source_only_accuracy": float(source_baseline)
}

with open(
    OUTPUT_DIR / "label_source_bias.json", "w"
) as f:
    json.dump(results, f, indent=4)

print("\nSaved results to:", OUTPUT_DIR)
