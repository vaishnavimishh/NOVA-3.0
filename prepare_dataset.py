
import pandas as pd
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

datasets = {
    "gossipcop_fake.csv": ("FAKE", "GossipCop"),
    "gossipcop_real.csv": ("REAL", "GossipCop"),
    "politifact_fake.csv": ("FAKE", "PolitiFact"),
    "politifact_real.csv": ("REAL", "PolitiFact")
}

frames = []

for filename, (label, source) in datasets.items():

    path = RAW_DIR / filename
    df = pd.read_csv(path)

    df["label"] = label
    df["source"] = source
    df["dataset_file"] = filename

    frames.append(df)

    print(f"Loaded {filename}: {len(df)} records")

# Combine all datasets
data = pd.concat(frames, ignore_index=True)

# Clean headlines
data["title"] = data["title"].fillna("").astype(str).str.strip()

def normalize_title(title):
    title = title.lower()
    title = re.sub(r"http\S+|www\.\S+", "", title)
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()

data["normalized_title"] = data["title"].apply(normalize_title)

# Remove empty headlines
data = data[data["normalized_title"] != ""].copy()

# Find headlines with conflicting labels
label_counts = data.groupby("normalized_title")["label"].nunique()
conflicting_titles = label_counts[label_counts > 1].index

conflicts = data[
    data["normalized_title"].isin(conflicting_titles)
].copy()

conflicts.to_csv(
    OUTPUT_DIR / "conflicting_headlines.csv",
    index=False
)

# Exclude conflicting headlines from the training dataset
clean_data = data[
    ~data["normalized_title"].isin(conflicting_titles)
].copy()

# Remove repeated normalized headlines
clean_data = clean_data.drop_duplicates(
    subset=["normalized_title"],
    keep="first"
)

# Keep useful columns
clean_data = clean_data[
    [
        "id",
        "title",
        "news_url",
        "tweet_ids",
        "label",
        "source",
        "dataset_file"
    ]
]

# Save prepared dataset
output_file = OUTPUT_DIR / "nova_headlines.csv"
clean_data.to_csv(output_file, index=False)

print("\n" + "=" * 50)
print("NOVA DATASET PREPARATION COMPLETE")
print("=" * 50)

print("Original records:", len(data))
print("Conflicting headlines:", len(conflicts))
print("Final records:", len(clean_data))
print("\nLabel distribution:")
print(clean_data["label"].value_counts())

print("\nSource distribution:")
print(clean_data["source"].value_counts())

print("\nSaved to:", output_file)
