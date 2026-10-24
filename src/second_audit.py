from pathlib import Path
import pandas as pd
import json

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSACTION_FILE = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000


# -----------------------------
# Variables
# -----------------------------
total_rows = 0
min_time = None
max_time = None

fraud_count = 0
legit_count = 0

transaction_ids = set()

duplicate_rows = 0
duplicate_transaction_ids = set()


# -----------------------------
# Scan transaction file
# -----------------------------
print("Starting second-stage audit...")
print(f"Reading: {TRANSACTION_FILE}")

for chunk_no, chunk in enumerate(
    pd.read_csv(
        TRANSACTION_FILE,
        usecols=["TransactionID", "isFraud", "TransactionDT"],
        chunksize=CHUNK_SIZE
    ),
    start=1
):

    total_rows += len(chunk)

    # Fraud distribution
    fraud_count += int((chunk["isFraud"] == 1).sum())
    legit_count += int((chunk["isFraud"] == 0).sum())

    # Temporal range
    chunk_min = chunk["TransactionDT"].min()
    chunk_max = chunk["TransactionDT"].max()

    if min_time is None or chunk_min < min_time:
        min_time = chunk_min

    if max_time is None or chunk_max > max_time:
        max_time = chunk_max

    # Duplicate TransactionIDs
    for tid in chunk["TransactionID"]:
        if tid in transaction_ids:
            duplicate_rows += 1
            duplicate_transaction_ids.add(tid)
        else:
            transaction_ids.add(tid)

    print(f"Processed chunk {chunk_no} | Rows: {total_rows:,}")


# -----------------------------
# 1. Temporal summary
# -----------------------------
temporal_summary = pd.DataFrame({
    "metric": [
        "Total transactions",
        "Minimum TransactionDT",
        "Maximum TransactionDT",
        "TransactionDT range"
    ],
    "value": [
        total_rows,
        min_time,
        max_time,
        max_time - min_time
    ]
})

temporal_summary.to_csv(
    OUTPUT_DIR / "temporal_summary.csv",
    index=False
)


# -----------------------------
# 2. Duplicate summary
# -----------------------------
duplicate_summary = pd.DataFrame({
    "metric": [
        "Total rows",
        "Unique TransactionIDs",
        "Duplicate rows",
        "Number of duplicated TransactionIDs"
    ],
    "value": [
        total_rows,
        len(transaction_ids),
        duplicate_rows,
        len(duplicate_transaction_ids)
    ]
})

duplicate_summary.to_csv(
    OUTPUT_DIR / "duplicate_summary.csv",
    index=False
)


# -----------------------------
# 3. Overall summary
# -----------------------------
fraud_rate = fraud_count / total_rows

overall_summary = {
    "dataset": "IEEE-CIS Fraud Detection",
    "transaction_rows": total_rows,
    "fraud_transactions": fraud_count,
    "legitimate_transactions": legit_count,
    "fraud_rate": fraud_rate,
    "transaction_dt_min": int(min_time),
    "transaction_dt_max": int(max_time),
    "transaction_dt_range": int(max_time - min_time),
    "unique_transaction_ids": len(transaction_ids),
    "duplicate_transaction_rows": duplicate_rows,
    "duplicated_transaction_ids": len(duplicate_transaction_ids)
}

with open(
    OUTPUT_DIR / "overall_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(overall_summary, f, indent=4)


# -----------------------------
# Finished
# -----------------------------
print("\n" + "=" * 50)
print("SECOND-STAGE AUDIT COMPLETE")
print("=" * 50)

print(f"Total rows       : {total_rows:,}")
print(f"Fraud            : {fraud_count:,}")
print(f"Fraud rate       : {fraud_rate:.2%}")
print(f"Unique IDs       : {len(transaction_ids):,}")
print(f"Duplicate rows   : {duplicate_rows:,}")
print(f"Time range       : {min_time} → {max_time}")

print("\nFiles created:")
print("  temporal_summary.csv")
print("  duplicate_summary.csv")
print("  overall_summary.json")