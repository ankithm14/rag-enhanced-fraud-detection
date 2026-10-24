from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSACTION_FILE = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"
IDENTITY_FILE = PROJECT_ROOT / "data" / "raw" / "train_identity.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "graph_feasibility"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COLUMNS NEEDED
# ============================================================

transaction_cols = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
]

identity_cols = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("GRAPH FEASIBILITY ANALYSIS")
print("=" * 60)

print("\nLoading transaction data...")

transactions = pd.read_csv(
    TRANSACTION_FILE,
    usecols=transaction_cols
)

print(f"Transactions loaded: {len(transactions):,}")

print("\nLoading identity data...")

identity = pd.read_csv(
    IDENTITY_FILE,
    usecols=identity_cols
)

print(f"Identity records loaded: {len(identity):,}")


# ============================================================
# MERGE IDENTITY INFORMATION
# ============================================================

print("\nJoining transaction + identity data...")

df = transactions.merge(
    identity,
    on="TransactionID",
    how="left"
)

print(f"Final rows: {len(df):,}")


# ============================================================
# ENTITY DEFINITIONS
# ============================================================

entities = {
    "card1": "card1",
    "card2": "card2",
    "card3": "card3",
    "card4": "card4",
    "card5": "card5",
    "card6": "card6",
    "addr1": "addr1",
    "addr2": "addr2",
    "P_emaildomain": "P_emaildomain",
    "R_emaildomain": "R_emaildomain",
    "DeviceType": "DeviceType",
    "DeviceInfo": "DeviceInfo",
}


# ============================================================
# ENTITY-LEVEL ANALYSIS
# ============================================================

print("\nAnalyzing entity relationships...")

entity_results = []

for entity_name, column in entities.items():

    temp = df[[column, "isFraud"]].dropna(subset=[column])

    # Number of transactions connected to each entity
    grouped = temp.groupby(column)["isFraud"].agg(
        transaction_count="count",
        fraud_count="sum"
    )

    grouped["fraud_rate"] = (
        grouped["fraud_count"] /
        grouped["transaction_count"]
    )

    # How many entities are associated with multiple transactions?
    multi_transaction_entities = (
        grouped["transaction_count"] > 1
    ).sum()

    # Entities associated with at least one fraud
    fraud_connected_entities = (
        grouped["fraud_count"] > 0
    ).sum()

    # Entities associated with both fraud and legitimate transactions
    mixed_entities = (
        (grouped["fraud_count"] > 0) &
        (grouped["fraud_count"] < grouped["transaction_count"])
    ).sum()

    entity_results.append({
        "entity": entity_name,
        "unique_entities": len(grouped),
        "total_transactions_with_entity": len(temp),
        "avg_transactions_per_entity": grouped["transaction_count"].mean(),
        "max_transactions_per_entity": grouped["transaction_count"].max(),
        "entities_with_multiple_transactions": multi_transaction_entities,
        "entities_with_fraud": fraud_connected_entities,
        "entities_with_both_fraud_and_legitimate": mixed_entities,
        "max_fraud_transactions_for_one_entity": grouped["fraud_count"].max(),
    })

    print(
        f"{entity_name:18s} | "
        f"unique={len(grouped):8,} | "
        f"multi={multi_transaction_entities:8,} | "
        f"fraud-linked={fraud_connected_entities:8,}"
    )


entity_summary = pd.DataFrame(entity_results)

entity_summary.to_csv(
    OUTPUT_DIR / "entity_relationship_summary.csv",
    index=False
)


# ============================================================
# TOP ENTITY FRAUD CONCENTRATION
# ============================================================

print("\nCalculating high-risk entities...")

risk_results = []

for entity_name, column in entities.items():

    temp = df[[column, "isFraud"]].dropna(subset=[column])

    grouped = temp.groupby(column)["isFraud"].agg(
        transaction_count="count",
        fraud_count="sum"
    )

    grouped["fraud_rate"] = (
        grouped["fraud_count"] /
        grouped["transaction_count"]
    )

    # Only entities appearing at least 3 times
    grouped_filtered = grouped[
        grouped["transaction_count"] >= 3
    ].copy()

    risk_results.append({
        "entity": entity_name,
        "entities_with_3plus_transactions": len(grouped_filtered),
        "entities_with_3plus_and_fraud": int(
            (grouped_filtered["fraud_count"] > 0).sum()
        ),
        "highest_fraud_rate_entity": (
            grouped_filtered["fraud_rate"].max()
            if len(grouped_filtered) > 0 else 0
        ),
        "highest_fraud_count_entity": (
            grouped_filtered["fraud_count"].max()
            if len(grouped_filtered) > 0 else 0
        ),
    })


risk_summary = pd.DataFrame(risk_results)

risk_summary.to_csv(
    OUTPUT_DIR / "entity_risk_summary.csv",
    index=False
)


# ============================================================
# FRAUD SHARING ANALYSIS
# ============================================================

print("\nAnalyzing shared entities between fraud transactions...")

fraud_df = df[df["isFraud"] == 1]

sharing_results = []

for entity_name, column in entities.items():

    fraud_entities = fraud_df[column].dropna()

    # Number of unique entities used by fraud transactions
    unique_fraud_entities = fraud_entities.nunique()

    # Fraud entities appearing in multiple fraud transactions
    counts = fraud_entities.value_counts()

    repeated_fraud_entities = (
        counts[counts > 1].shape[0]
    )

    sharing_results.append({
        "entity": entity_name,
        "fraud_transactions": len(fraud_entities),
        "unique_entities_used_by_fraud": unique_fraud_entities,
        "entities_shared_by_multiple_fraud_transactions":
            repeated_fraud_entities,
        "max_fraud_transactions_sharing_one_entity":
            counts.max() if len(counts) else 0,
    })


sharing_summary = pd.DataFrame(sharing_results)

sharing_summary.to_csv(
    OUTPUT_DIR / "fraud_entity_sharing_summary.csv",
    index=False
)


# ============================================================
# TEMPORAL BURST ANALYSIS
# ============================================================

print("\nAnalyzing temporal transaction bursts...")

# Sort chronologically
df_sorted = df.sort_values("TransactionDT").copy()

# Overall transaction gaps
time_values = df_sorted["TransactionDT"].values

gaps = np.diff(time_values)

temporal_summary = {
    "min_transaction_dt": int(df_sorted["TransactionDT"].min()),
    "max_transaction_dt": int(df_sorted["TransactionDT"].max()),
    "time_range": int(
        df_sorted["TransactionDT"].max()
        - df_sorted["TransactionDT"].min()
    ),
    "median_global_transaction_gap": float(
        np.median(gaps)
    ),
    "mean_global_transaction_gap": float(
        np.mean(gaps)
    ),
    "transactions_with_gap_le_60": int(
        (gaps <= 60).sum()
    ),
    "transactions_with_gap_le_300": int(
        (gaps <= 300).sum()
    ),
    "transactions_with_gap_le_1800": int(
        (gaps <= 1800).sum()
    ),
}

pd.DataFrame(
    [temporal_summary]
).to_csv(
    OUTPUT_DIR / "temporal_burst_summary.csv",
    index=False
)


# ============================================================
# ENTITY TEMPORAL BURSTS
# ============================================================

print("\nAnalyzing temporal bursts for shared entities...")

burst_results = []

# Focus on the most meaningful relationship types
burst_entities = [
    "card1",
    "addr1",
    "P_emaildomain",
    "DeviceInfo"
]

for entity_name in burst_entities:

    temp = df[
        [entity_name, "TransactionDT", "isFraud"]
    ].dropna(
        subset=[entity_name]
    ).sort_values(
        [entity_name, "TransactionDT"]
    )

    # Time difference from previous transaction for same entity
    temp["time_gap"] = (
        temp.groupby(entity_name)["TransactionDT"]
        .diff()
    )

    # Transactions occurring within 5 minutes
    burst_5min = (
        temp["time_gap"] <= 300
    ).sum()

    # Transactions occurring within 30 minutes
    burst_30min = (
        temp["time_gap"] <= 1800
    ).sum()

    # Fraud transactions involved in bursts
    fraud_burst_5min = (
        (temp["isFraud"] == 1) &
        (temp["time_gap"] <= 300)
    ).sum()

    fraud_burst_30min = (
        (temp["isFraud"] == 1) &
        (temp["time_gap"] <= 1800)
    ).sum()

    burst_results.append({
        "entity": entity_name,
        "transactions_within_5min_of_previous":
            int(burst_5min),
        "transactions_within_30min_of_previous":
            int(burst_30min),
        "fraud_transactions_in_5min_bursts":
            int(fraud_burst_5min),
        "fraud_transactions_in_30min_bursts":
            int(fraud_burst_30min),
    })

    print(
        f"{entity_name:18s} | "
        f"5-min bursts={burst_5min:,} | "
        f"fraud 5-min bursts={fraud_burst_5min:,}"
    )


burst_entity_summary = pd.DataFrame(burst_results)

burst_entity_summary.to_csv(
    OUTPUT_DIR / "entity_temporal_burst_summary.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = {
    "total_transactions": int(len(df)),
    "fraud_transactions": int(df["isFraud"].sum()),
    "fraud_rate": float(df["isFraud"].mean()),
    "entities_analyzed": list(entities.keys()),
    "identity_joined_transactions": int(
        df["DeviceType"].notna().sum()
    ),
}

pd.Series(summary).to_json(
    OUTPUT_DIR / "graph_feasibility_summary.json",
    indent=4
)


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 60)
print("GRAPH FEASIBILITY ANALYSIS COMPLETE")
print("=" * 60)

print("\nFiles created:")
print("  entity_relationship_summary.csv")
print("  entity_risk_summary.csv")
print("  fraud_entity_sharing_summary.csv")
print("  temporal_burst_summary.csv")
print("  entity_temporal_burst_summary.csv")
print("  graph_feasibility_summary.json")

print("\nNext step:")
print("Upload these files for analysis.")