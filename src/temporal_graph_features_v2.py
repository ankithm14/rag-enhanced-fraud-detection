
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

ENTITY_COLUMNS = ["card1", "card2", "addr1", "DeviceInfo"]

FIVE_MINUTES = 300
THIRTY_MINUTES = 1800


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("TEMPORAL GRAPH FEATURES V2 — STRICTLY EARLIER HISTORY")
print("=" * 65)

splits = []

for name in ["train", "validation", "test"]:
    df = pd.read_parquet(DATA_DIR / f"{name}.parquet")
    df["_split"] = name
    splits.append(df)

df = pd.concat(splits, ignore_index=True)

if df["TransactionID"].duplicated().any():
    raise ValueError("Duplicate TransactionID detected")

if df["TransactionDT"].isna().any():
    raise ValueError("Missing TransactionDT detected")

# Sort chronologically; TransactionID is only a deterministic tie-breaker.
# Same-timestamp transactions will NOT count one another as history.
df = df.sort_values(
    ["TransactionDT", "TransactionID"],
    kind="mergesort"
).reset_index(drop=True)

print(f"Total transactions: {len(df):,}", flush=True)


# ============================================================
# STRICTLY EARLIER TEMPORAL FEATURES
# ============================================================

for entity_col in ENTITY_COLUMNS:

    print(f"\nProcessing {entity_col}...", flush=True)

    if entity_col not in df.columns:
        raise ValueError(f"Missing entity column: {entity_col}")

    valid = df[entity_col].notna()

    previous_count = np.zeros(len(df), dtype=np.float32)
    time_since_previous = np.full(
        len(df), -1, dtype=np.float32
    )
    recent_5min = np.zeros(len(df), dtype=np.int32)
    recent_30min = np.zeros(len(df), dtype=np.int32)

    valid_indices = np.flatnonzero(valid.to_numpy())

    temp = pd.DataFrame({
        "entity": df.loc[valid, entity_col].to_numpy(),
        "time": df.loc[valid, "TransactionDT"].to_numpy(),
        "position": valid_indices,
    })

    grouped = temp.groupby("entity", sort=False)

    for entity, group in grouped:
        times = group["time"].to_numpy()
        positions = group["position"].to_numpy()

        # All rows are sorted by time.
        # side="left" excludes transactions with the SAME timestamp.
        earlier = np.searchsorted(times, times, side="left")

        left_5 = np.searchsorted(
            times, times - FIVE_MINUTES, side="left"
        )
        left_30 = np.searchsorted(
            times, times - THIRTY_MINUTES, side="left"
        )

        previous_count[positions] = earlier
        recent_5min[positions] = earlier - left_5
        recent_30min[positions] = earlier - left_30

        # The latest timestamp strictly before the current one.
        has_history = earlier > 0
        if has_history.any():
            previous_times = times[earlier[has_history] - 1]
            time_since_previous[positions[has_history]] = (
                times[has_history] - previous_times
            )

    df[f"{entity_col}_previous_count"] = previous_count
    df[f"{entity_col}_time_since_previous"] = time_since_previous
    df[f"{entity_col}_previous_5min_count"] = recent_5min
    df[f"{entity_col}_previous_30min_count"] = recent_30min

    print(f"Completed {entity_col}", flush=True)


# ============================================================
# COMBINED RELATIONAL FEATURES
# ============================================================

previous_count_cols = [
    f"{c}_previous_count" for c in ENTITY_COLUMNS
]
burst_5_cols = [
    f"{c}_previous_5min_count" for c in ENTITY_COLUMNS
]
burst_30_cols = [
    f"{c}_previous_30min_count" for c in ENTITY_COLUMNS
]

df["historical_entity_count"] = (
    df[previous_count_cols].gt(0).sum(axis=1).astype("int8")
)

df["total_previous_entity_transactions"] = (
    df[previous_count_cols].sum(axis=1).astype("float32")
)

df["max_entity_5min_activity"] = (
    df[burst_5_cols].max(axis=1).astype("float32")
)

df["max_entity_30min_activity"] = (
    df[burst_30_cols].max(axis=1).astype("float32")
)

df["entities_active_previous_5min"] = (
    df[burst_5_cols].gt(0).sum(axis=1).astype("int8")
)

df["entities_active_previous_30min"] = (
    df[burst_30_cols].gt(0).sum(axis=1).astype("int8")
)


# ============================================================
# SAVE CORRECTED DATASETS
# ============================================================

print("\nSaving corrected datasets...", flush=True)

for name in ["train", "validation", "test"]:
    output = df.loc[df["_split"] == name].drop(
        columns=["_split"]
    )

    path = DATA_DIR / f"{name}_temporal_graph_v2.parquet"
    output.to_parquet(path, index=False)

    print(
        f"{name}: {len(output):,} rows -> {path.name}",
        flush=True,
    )

print("\nV2 generation complete.")
print("All history features use strictly earlier timestamps.")
