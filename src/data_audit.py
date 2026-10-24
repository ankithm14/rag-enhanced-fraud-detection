from pathlib import Path
import pandas as pd
import numpy as np
import json

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSACTION_PATH = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"
IDENTITY_PATH = PROJECT_ROOT / "data" / "raw" / "train_identity.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "audit"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000


# ============================================================
# HELPER
# ============================================================

def save_csv(data, filename):
    path = OUTPUT_DIR / filename
    data.to_csv(path, index=False)
    print(f"Saved: {path}")


# ============================================================
# 1. BASIC DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("1. DATASET INFORMATION")
print("=" * 70)

transaction_sample = pd.read_csv(
    TRANSACTION_PATH,
    nrows=5
)

transaction_columns = transaction_sample.columns.tolist()

identity_sample = pd.read_csv(
    IDENTITY_PATH,
    nrows=5
)

identity_columns = identity_sample.columns.tolist()

print(f"Transaction columns : {len(transaction_columns)}")
print(f"Identity columns    : {len(identity_columns)}")

# Count transaction rows without loading entire file
transaction_rows = 0

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=["TransactionID"],
    chunksize=CHUNK_SIZE
):
    transaction_rows += len(chunk)

identity_df = pd.read_csv(IDENTITY_PATH)

print(f"Transaction rows    : {transaction_rows}")
print(f"Identity rows       : {len(identity_df)}")


# ============================================================
# 2. TRANSACTION COLUMN TYPES
# ============================================================

print("\n" + "=" * 70)
print("2. COLUMN TYPES")
print("=" * 70)

dtype_df = pd.read_csv(
    TRANSACTION_PATH,
    nrows=10
)

column_summary = pd.DataFrame({
    "column": dtype_df.columns,
    "dtype": dtype_df.dtypes.astype(str).values,
    "sample_non_null": [
        dtype_df[col].notna().sum()
        for col in dtype_df.columns
    ]
})

save_csv(column_summary, "column_summary.csv")


# ============================================================
# 3. MISSING VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("3. MISSING VALUE ANALYSIS")
print("=" * 70)

missing_counts = pd.Series(
    0,
    index=transaction_columns,
    dtype="int64"
)

total_counts = pd.Series(
    0,
    index=transaction_columns,
    dtype="int64"
)

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    chunksize=CHUNK_SIZE
):

    missing_counts = missing_counts.add(
        chunk.isna().sum(),
        fill_value=0
    )

    total_counts = total_counts.add(
        len(chunk),
        fill_value=0
    )

missing_df = pd.DataFrame({
    "column": transaction_columns,
    "missing_count": missing_counts.values,
    "missing_percentage": (
        missing_counts.values / transaction_rows * 100
    )
})

missing_df = missing_df.sort_values(
    "missing_percentage",
    ascending=False
)

save_csv(missing_df, "transaction_missing_values.csv")

identity_missing = pd.DataFrame({
    "column": identity_df.columns,
    "missing_count": identity_df.isna().sum().values,
    "missing_percentage": (
        identity_df.isna().mean().values * 100
    )
}).sort_values(
    "missing_percentage",
    ascending=False
)

save_csv(identity_missing, "identity_missing_values.csv")


# ============================================================
# 4. FRAUD DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("4. FRAUD DISTRIBUTION")
print("=" * 70)

fraud_counts = {
    0: 0,
    1: 0
}

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=["isFraud"],
    chunksize=CHUNK_SIZE
):

    counts = chunk["isFraud"].value_counts()

    fraud_counts[0] += int(counts.get(0, 0))
    fraud_counts[1] += int(counts.get(1, 0))

fraud_df = pd.DataFrame({
    "class": ["Legitimate", "Fraud"],
    "label": [0, 1],
    "count": [
        fraud_counts[0],
        fraud_counts[1]
    ]
})

fraud_df["percentage"] = (
    fraud_df["count"] / transaction_rows * 100
)

save_csv(fraud_df, "fraud_distribution.csv")

print(fraud_df)


# ============================================================
# 5. NUMERICAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("5. NUMERICAL FEATURES")
print("=" * 70)

numeric_columns = [
    col for col in transaction_columns
    if col.startswith(("C", "D", "V"))
]

numeric_columns += [
    "TransactionDT",
    "TransactionAmt"
]

numeric_columns = [
    col for col in numeric_columns
    if col in transaction_columns
]

numeric_summary_parts = []

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=numeric_columns,
    chunksize=CHUNK_SIZE
):

    summary = chunk.describe().T

    numeric_summary_parts.append(summary)

numeric_summary = pd.concat(
    numeric_summary_parts
)

numeric_summary = numeric_summary[
    ~numeric_summary.index.duplicated()
]

save_csv(
    numeric_summary.reset_index().rename(
        columns={"index": "feature"}
    ),
    "numeric_summary.csv"
)


# ============================================================
# 6. CARD / DEVICE / EMAIL / ADDRESS REPETITION
# ============================================================

print("\n" + "=" * 70)
print("6. ENTITY REPETITION ANALYSIS")
print("=" * 70)

entity_columns = [
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain"
]

entity_columns = [
    col for col in entity_columns
    if col in transaction_columns
]

entity_unique = {}

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=entity_columns,
    chunksize=CHUNK_SIZE
):

    for col in entity_columns:

        if col not in entity_unique:
            entity_unique[col] = set()

        values = chunk[col].dropna().unique()

        entity_unique[col].update(values.tolist())


entity_summary = []

for col in entity_columns:

    total_unique = len(entity_unique[col])

    entity_summary.append({
        "feature": col,
        "unique_values": total_unique
    })

entity_summary = pd.DataFrame(entity_summary)

save_csv(entity_summary, "entity_card_email_address_summary.csv")


# ============================================================
# 7. IDENTITY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("7. IDENTITY ANALYSIS")
print("=" * 70)

identity_entity_columns = [
    "DeviceType",
    "DeviceInfo"
]

identity_entity_summary = []

for col in identity_entity_columns:

    if col in identity_df.columns:

        identity_entity_summary.append({
            "feature": col,
            "unique_values": identity_df[col].nunique(
                dropna=True
            ),
            "missing_percentage": (
                identity_df[col].isna().mean() * 100
            )
        })

identity_entity_summary = pd.DataFrame(
    identity_entity_summary
)

save_csv(
    identity_entity_summary,
    "identity_entity_summary.csv"
)


# ============================================================
# 8. IDENTITY JOIN COVERAGE
# ============================================================

print("\n" + "=" * 70)
print("8. TRANSACTION ↔ IDENTITY JOIN")
print("=" * 70)

identity_ids = set(
    identity_df["TransactionID"].dropna()
)

matched = 0

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=["TransactionID"],
    chunksize=CHUNK_SIZE
):

    matched += chunk["TransactionID"].isin(
        identity_ids
    ).sum()

join_summary = pd.DataFrame({
    "metric": [
        "transaction_rows",
        "identity_rows",
        "transactions_with_identity"
    ],
    "value": [
        transaction_rows,
        len(identity_df),
        matched
    ]
})

join_summary["percentage_of_transactions"] = [
    100,
    len(identity_df) / transaction_rows * 100,
    matched / transaction_rows * 100
]

save_csv(join_summary, "identity_join_summary.csv")

print(join_summary)


# ============================================================
# 9. TRANSACTION TIME ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("9. TEMPORAL ANALYSIS")
print("=" * 70)

time_stats = {
    "min_transaction_dt": None,
    "max_transaction_dt": None
}

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=["TransactionDT"],
    chunksize=CHUNK_SIZE
):

    current_min = chunk["TransactionDT"].min()
    current_max = chunk["TransactionDT"].max()

    if (
        time_stats["min_transaction_dt"] is None
        or current_min < time_stats["min_transaction_dt"]
    ):
        time_stats["min_transaction_dt"] = current_min

    if (
        time_stats["max_transaction_dt"] is None
        or current_max > time_stats["max_transaction_dt"]
    ):
        time_stats["max_transaction_dt"] = current_max

time_df = pd.DataFrame({
    "metric": [
        "minimum TransactionDT",
        "maximum TransactionDT"
    ],
    "value": [
        time_stats["min_transaction_dt"],
        time_stats["max_transaction_dt"]
    ]
})

save_csv(time_df, "temporal_summary.csv")


# ============================================================
# 10. DUPLICATE TRANSACTION IDs
# ============================================================

print("\n" + "=" * 70)
print("10. DUPLICATE CHECK")
print("=" * 70)

transaction_ids = set()
duplicate_ids = set()

for chunk in pd.read_csv(
    TRANSACTION_PATH,
    usecols=["TransactionID"],
    chunksize=CHUNK_SIZE
):

    for value in chunk["TransactionID"]:

        if value in transaction_ids:
            duplicate_ids.add(value)

        transaction_ids.add(value)

duplicate_summary = pd.DataFrame({
    "metric": [
        "unique_transaction_ids",
        "duplicate_transaction_ids"
    ],
    "value": [
        len(transaction_ids),
        len(duplicate_ids)
    ]
})

save_csv(
    duplicate_summary,
    "duplicate_summary.csv"
)

print(duplicate_summary)


# ============================================================
# 11. SAVE OVERALL DATASET SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("11. OVERALL SUMMARY")
print("=" * 70)

overall_summary = {
    "transaction_rows": transaction_rows,
    "transaction_columns": len(transaction_columns),
    "identity_rows": len(identity_df),
    "identity_columns": len(identity_columns),
    "fraud_cases": fraud_counts[1],
    "legitimate_cases": fraud_counts[0],
    "fraud_percentage": (
        fraud_counts[1] / transaction_rows * 100
    ),
    "transactions_with_identity": int(matched),
    "identity_coverage_percentage": (
        matched / transaction_rows * 100
    ),
    "duplicate_transaction_ids": len(duplicate_ids)
}

with open(
    OUTPUT_DIR / "overall_summary.json",
    "w"
) as f:

    json.dump(
        overall_summary,
        f,
        indent=4
    )

print("\nFINAL SUMMARY")
print(json.dumps(overall_summary, indent=4))

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

print(f"\nResults saved to:")
print(OUTPUT_DIR)