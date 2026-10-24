import os
import pandas as pd
import numpy as np

PROJECT_ROOT = r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"

TRAIN_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "train.parquet"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "validation.parquet"
)

TEST_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "test.parquet"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("GNN GRAPH DIAGNOSTIC")
print("=" * 70)

train = pd.read_parquet(TRAIN_PATH)
val = pd.read_parquet(VAL_PATH)
test = pd.read_parquet(TEST_PATH)

train["_split"] = "train"
val["_split"] = "validation"
test["_split"] = "test"

df = pd.concat(
    [train, val, test],
    ignore_index=True
)

print(f"\nTotal transactions: {len(df):,}")

print(
    f"Fraud transactions: "
    f"{df['isFraud'].sum():,}"
)

print(
    f"Fraud rate: "
    f"{df['isFraud'].mean():.4%}"
)


# ============================================================
# ENTITY DIAGNOSTICS
# ============================================================

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo"
]

print("\n" + "=" * 70)
print("ENTITY STRUCTURE")
print("=" * 70)

for col in ENTITY_COLUMNS:

    if col not in df.columns:
        continue

    print(f"\n[{col}]")

    non_missing = df[col].notna().sum()
    unique = df[col].nunique(dropna=True)

    print(f"Non-missing: {non_missing:,}")
    print(f"Unique:     {unique:,}")

    # Number of transactions per entity
    counts = df[col].value_counts(dropna=True)

    print(
        f"Median transactions/entity: "
        f"{counts.median():.1f}"
    )

    print(
        f"Mean transactions/entity: "
        f"{counts.mean():.1f}"
    )

    print(
        f"Max transactions/entity: "
        f"{counts.max():,}"
    )


# ============================================================
# ENTITY FRAUD CONCENTRATION
# ============================================================

print("\n" + "=" * 70)
print("FRAUD CONCENTRATION BY ENTITY")
print("=" * 70)

for col in ENTITY_COLUMNS:

    if col not in df.columns:
        continue

    temp = df.dropna(subset=[col])

    grouped = temp.groupby(col).agg(
        transactions=("isFraud", "size"),
        fraud=("isFraud", "sum")
    )

    grouped["fraud_rate"] = (
        grouped["fraud"] /
        grouped["transactions"]
    )

    grouped = grouped[
        grouped["transactions"] >= 2
    ]

    print(f"\n[{col}]")

    print(
        f"Entities with >=2 transactions: "
        f"{len(grouped):,}"
    )

    print(
        f"Entities with at least 1 fraud: "
        f"{(grouped['fraud'] > 0).sum():,}"
    )

    print(
        f"Entities with >=2 frauds: "
        f"{(grouped['fraud'] >= 2).sum():,}"
    )

    print(
        f"Median entity fraud rate: "
        f"{grouped['fraud_rate'].median():.4f}"
    )

    print(
        f"Maximum entity fraud rate: "
        f"{grouped['fraud_rate'].max():.4f}"
    )


# ============================================================
# MIXED NEIGHBORHOODS
# ============================================================

print("\n" + "=" * 70)
print("MIXED FRAUD/LEGITIMATE NEIGHBORHOODS")
print("=" * 70)

for col in ENTITY_COLUMNS:

    if col not in df.columns:
        continue

    temp = df.dropna(subset=[col])

    grouped = temp.groupby(col).agg(
        transactions=("isFraud", "size"),
        fraud=("isFraud", "sum")
    )

    grouped["legitimate"] = (
        grouped["transactions"] -
        grouped["fraud"]
    )

    mixed = grouped[
        (grouped["fraud"] > 0) &
        (grouped["legitimate"] > 0)
    ]

    print(f"\n[{col}]")

    print(
        f"Mixed entities: {len(mixed):,}"
    )

    print(
        f"Percentage of multi-class entities: "
        f"{len(mixed) / max(len(grouped), 1):.2%}"
    )


# ============================================================
# TRAIN / VALIDATION / TEST ENTITY OVERLAP
# ============================================================

print("\n" + "=" * 70)
print("ENTITY OVERLAP ACROSS CHRONOLOGICAL SPLITS")
print("=" * 70)

for col in ENTITY_COLUMNS:

    if col not in df.columns:
        continue

    train_values = set(
        train[col].dropna().unique()
    )

    val_values = set(
        val[col].dropna().unique()
    )

    test_values = set(
        test[col].dropna().unique()
    )

    train_val = len(
        train_values & val_values
    )

    train_test = len(
        train_values & test_values
    )

    val_test = len(
        val_values & test_values
    )

    print(f"\n[{col}]")

    print(
        f"Train ∩ Validation: {train_val:,}"
    )

    print(
        f"Train ∩ Test:       {train_test:,}"
    )

    print(
        f"Validation ∩ Test:  {val_test:,}"
    )


# ============================================================
# TRANSACTIONS CONNECTED TO MULTIPLE ENTITIES
# ============================================================

print("\n" + "=" * 70)
print("TRANSACTION CONNECTIVITY")
print("=" * 70)

available_entities = [
    c for c in ENTITY_COLUMNS
    if c in df.columns
]

connection_count = (
    df[available_entities]
    .notna()
    .sum(axis=1)
)

print(
    f"Average entity connections/transaction: "
    f"{connection_count.mean():.2f}"
)

print(
    f"Transactions with 0 entities: "
    f"{(connection_count == 0).sum():,}"
)

print(
    f"Transactions with 1 entity: "
    f"{(connection_count == 1).sum():,}"
)

print(
    f"Transactions with 2 entities: "
    f"{(connection_count == 2).sum():,}"
)

print(
    f"Transactions with 3 entities: "
    f"{(connection_count == 3).sum():,}"
)

print(
    f"Transactions with 4 entities: "
    f"{(connection_count == 4).sum():,}"
)


# ============================================================
# FRAUD CONNECTIVITY
# ============================================================

fraud_mask = df["isFraud"] == 1

print("\n" + "=" * 70)
print("FRAUD TRANSACTION CONNECTIVITY")
print("=" * 70)

print(
    f"Average entities for legitimate: "
    f"{connection_count[~fraud_mask].mean():.2f}"
)

print(
    f"Average entities for fraud: "
    f"{connection_count[fraud_mask].mean():.2f}"
)


# ============================================================
# ENTITY SHARED BY FRAUD TRANSACTIONS
# ============================================================

print("\n" + "=" * 70)
print("FRAUD-TO-FRAUD ENTITY CONNECTIONS")
print("=" * 70)

for col in ENTITY_COLUMNS:

    if col not in df.columns:
        continue

    fraud_df = df[
        (df["isFraud"] == 1) &
        (df[col].notna())
    ]

    counts = fraud_df[col].value_counts()

    print(f"\n[{col}]")

    print(
        f"Fraud transactions with entity: "
        f"{len(fraud_df):,}"
    )

    print(
        f"Unique entities used by fraud: "
        f"{len(counts):,}"
    )

    print(
        f"Entities shared by >=2 fraud transactions: "
        f"{(counts >= 2).sum():,}"
    )

    print(
        f"Maximum fraud transactions sharing one entity: "
        f"{counts.max() if len(counts) else 0:,}"
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)