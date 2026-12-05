import pandas as pd
from pathlib import Path

files = ["telecom_demographics.csv", "telecom_usage.csv"]

data = {}

for filename in files:
    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {filename}")

    df = pd.read_csv(path)
    data[filename] = df

    print("\n" + "=" * 65)
    print(f"DATASET: {filename}")
    print("=" * 65)

    print("Shape:", df.shape)
    print("\nColumns and data types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate rows:", df.duplicated().sum())

    if "customer_id" in df.columns:
        print("Unique customer IDs:", df["customer_id"].nunique())
        print("Duplicate customer IDs:", df["customer_id"].duplicated().sum())

    if "churn" in df.columns:
        print("\nChurn distribution:")
        print(df["churn"].value_counts(dropna=False).to_string())
        print("\nChurn percentages:")
        print(
            (df["churn"].value_counts(normalize=True, dropna=False) * 100)
            .round(2).to_string()
        )

# Inspect merge compatibility
demographics = data[files[0]]
usage = data[files[1]]

print("\n" + "=" * 65)
print("MERGE AUDIT")
print("=" * 65)

if "customer_id" not in demographics.columns:
    raise ValueError("customer_id missing from demographics dataset")

if "customer_id" not in usage.columns:
    raise ValueError("customer_id missing from usage dataset")

print("Demographics customers:", demographics["customer_id"].nunique())
print("Usage customers:", usage["customer_id"].nunique())

print(
    "Customers in both datasets:",
    len(set(demographics["customer_id"].dropna()) &
        set(usage["customer_id"].dropna()))
)

print(
    "Demographics-only customers:",
    len(set(demographics["customer_id"].dropna()) -
        set(usage["customer_id"].dropna()))
)

print(
    "Usage-only customers:",
    len(set(usage["customer_id"].dropna()) -
        set(demographics["customer_id"].dropna()))
)

print("\nInspection completed.")
