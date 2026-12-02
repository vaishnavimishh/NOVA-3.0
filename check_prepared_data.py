
import pandas as pd

df = pd.read_csv("data/processed/nova_headlines.csv")

print("\nNOVA PREPARED DATASET")
print("=" * 45)

print("Total records:", len(df))

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLabel percentages:")
print(
    (df["label"].value_counts(normalize=True) * 100).round(2)
)

print("\nSource and label distribution:")
print(pd.crosstab(df["source"], df["label"]))

print("\nMissing titles:", df["title"].isna().sum())

print("\nDuplicate titles:", df["title"].duplicated().sum())

print("\nSample records:")
print(df[["title", "label", "source"]].head(10).to_string(index=False))
