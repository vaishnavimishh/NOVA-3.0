
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = [
    "gossipcop_fake.csv",
    "gossipcop_real.csv",
    "politifact_fake.csv",
    "politifact_real.csv"
]

for filename in files:
    path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print("DATASET:", filename)

    try:
        df = pd.read_csv(path)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate rows:", df.duplicated().sum())

        if "title" in df.columns:
            print("\nSample titles:")
            print(df["title"].head(3).to_string(index=False))

    except Exception as e:
        print("Error:", e)
