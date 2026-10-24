from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSACTION_FILE = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"
IDENTITY_FILE = PROJECT_ROOT / "data" / "raw" / "train_identity.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

# Entity columns we found useful during our audit
ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
]

IDENTITY_COLUMNS = [
    "DeviceInfo",
]

# Basic transaction features
BASE_COLUMNS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
]

# Useful C/D/V features
EXTRA_COLUMNS = [
    "C1", "C2", "C3", "C4", "C5", "C6",
    "C7", "C8", "C9", "C10", "C11", "C12",
    "D1", "D2", "D3", "D4", "D5",
    "D6", "D7", "D8", "D9", "D10",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
]


# ============================================================
# LOAD
# ============================================================

print("=" * 60)
print("IEEE-CIS PREPROCESSING")
print("=" * 60)

print("\nLoading transaction data...")

df = pd.read_csv(
    TRANSACTION_FILE,
    usecols=BASE_COLUMNS + ENTITY_COLUMNS + EXTRA_COLUMNS
)

print(f"Transactions: {len(df):,}")

print("\nLoading identity data...")

identity = pd.read_csv(
    IDENTITY_FILE,
    usecols=["TransactionID"] + IDENTITY_COLUMNS
)

print(f"Identity records: {len(identity):,}")


# ============================================================
# MERGE
# ============================================================

print("\nJoining identity information...")

df = df.merge(
    identity,
    on="TransactionID",
    how="left"
)

print(f"Merged rows: {len(df):,}")


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

print("\nSorting chronologically...")

df = df.sort_values(
    "TransactionDT"
).reset_index(drop=True)


# ============================================================
# TEMPORAL FEATURES
# ============================================================

print("\nCreating temporal features...")

# Global time difference
df["time_gap"] = df["TransactionDT"].diff()

# Time since previous transaction using same card
df["card_time_gap"] = (
    df.groupby("card1")["TransactionDT"]
    .diff()
)

# Time since previous transaction using same device
df["device_time_gap"] = (
    df.groupby("DeviceInfo")["TransactionDT"]
    .diff()
)

# Time since previous transaction using same address
df["address_time_gap"] = (
    df.groupby("addr1")["TransactionDT"]
    .diff()
)

# Replace missing gaps
gap_columns = [
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
]

for col in gap_columns:
    df[col] = df[col].fillna(-1)


# ============================================================
# BURST FEATURES
# ============================================================

print("Creating burst features...")

# Number of previous transactions for same card
df["card_transaction_count"] = (
    df.groupby("card1")
    .cumcount()
)

# Number of previous transactions for same address
df["address_transaction_count"] = (
    df.groupby("addr1")
    .cumcount()
)

# Number of previous transactions for same device
df["device_transaction_count"] = (
    df.groupby("DeviceInfo")
    .cumcount()
)


# ============================================================
# MISSING IDENTITY INDICATOR
# ============================================================

df["has_device"] = (
    df["DeviceInfo"].notna()
).astype(int)


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

print("\nCreating chronological train/validation/test split...")

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

print(f"Train: {len(train_df):,}")
print(f"Validation: {len(val_df):,}")
print(f"Test: {len(test_df):,}")


# ============================================================
# SAVE
# ============================================================

print("\nSaving processed datasets...")

train_df.to_parquet(
    OUTPUT_DIR / "train.parquet",
    index=False
)

val_df.to_parquet(
    OUTPUT_DIR / "validation.parquet",
    index=False
)

test_df.to_parquet(
    OUTPUT_DIR / "test.parquet",
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = pd.DataFrame({
    "split": ["train", "validation", "test"],
    "rows": [
        len(train_df),
        len(val_df),
        len(test_df)
    ],
    "fraud": [
        train_df["isFraud"].sum(),
        val_df["isFraud"].sum(),
        test_df["isFraud"].sum()
    ]
})

summary["fraud_rate"] = (
    summary["fraud"] / summary["rows"]
)

summary.to_csv(
    OUTPUT_DIR / "split_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)

print("\nFiles created:")
print("  data/processed/train.parquet")
print("  data/processed/validation.parquet")
print("  data/processed/test.parquet")
print("  data/processed/split_summary.csv")

print("\nFraud distribution:")
print(summary)