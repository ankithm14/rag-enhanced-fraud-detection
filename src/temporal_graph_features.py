import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "train.parquet"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "validation.parquet"
)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "test.parquet"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("TEMPORAL GRAPH FEATURE ENGINEERING")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading datasets...")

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

print(f"Train rows:      {len(train):,}")
print(f"Validation rows: {len(val):,}")
print(f"Test rows:       {len(test):,}")
print(f"Total rows:      {len(df):,}")


# ============================================================
# CHECK REQUIRED COLUMN
# ============================================================

if "TransactionDT" not in df.columns:
    raise ValueError(
        "TransactionDT column is missing."
    )

if "isFraud" not in df.columns:
    raise ValueError(
        "isFraud column is missing."
    )


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================
#
# TransactionDT is an anonymized time offset.
# We use it only for chronological ordering and time gaps.
# ============================================================

print("\nSorting transactions chronologically...")

df = df.sort_values(
    "TransactionDT",
    kind="mergesort"
).reset_index(
    drop=True
)


# ============================================================
# ENTITY COLUMNS
# ============================================================

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo"
]

ENTITY_COLUMNS = [
    col
    for col in ENTITY_COLUMNS
    if col in df.columns
]

print("\nEntities used:")

for col in ENTITY_COLUMNS:
    print(f"  - {col}")


# ============================================================
# TIME WINDOWS
# ============================================================

FIVE_MINUTES = 5 * 60
THIRTY_MINUTES = 30 * 60


# ============================================================
# PROCESS EACH ENTITY
# ============================================================

for entity_col in ENTITY_COLUMNS:

    print("\n" + "-" * 70)
    print(f"Processing: {entity_col}")
    print("-" * 70)


    # --------------------------------------------------------
    # ENTITY VALUES
    # --------------------------------------------------------

    values = df[entity_col]

    valid_mask = values.notna()

    valid_count = int(
        valid_mask.sum()
    )

    unique_count = int(
        values.nunique(
            dropna=True
        )
    )

    print(
        f"Non-missing values: {valid_count:,}"
    )

    print(
        f"Unique entities:    {unique_count:,}"
    )


    # --------------------------------------------------------
    # PREVIOUS TRANSACTION COUNT
    # --------------------------------------------------------
    #
    # Example:
    #
    # First occurrence:
    #     previous_count = 0
    #
    # Second occurrence:
    #     previous_count = 1
    #
    # Third occurrence:
    #     previous_count = 2
    #
    # This uses ONLY previous transactions.
    # --------------------------------------------------------

    previous_count = (
        df.groupby(
            entity_col,
            sort=False,
            dropna=False
        )
        .cumcount()
        .astype("float32")
    )

    # Missing entity = no historical relationship
    previous_count.loc[
        ~valid_mask
    ] = 0

    df[
        f"{entity_col}_previous_count"
    ] = previous_count


    # --------------------------------------------------------
    # PREVIOUS TRANSACTION TIME
    # --------------------------------------------------------

    previous_time = (
        df.groupby(
            entity_col,
            sort=False,
            dropna=False
        )["TransactionDT"]
        .shift(1)
    )


    # --------------------------------------------------------
    # TIME SINCE PREVIOUS TRANSACTION
    # --------------------------------------------------------

    time_since_previous = (
        df["TransactionDT"] -
        previous_time
    ).astype("float32")

    # No entity -> no relationship
    time_since_previous.loc[
        ~valid_mask
    ] = np.nan

    # First transaction for entity
    # gets -1 to indicate no previous transaction
    time_since_previous = (
        time_since_previous
        .fillna(-1)
    )

    df[
        f"{entity_col}_time_since_previous"
    ] = time_since_previous


    # --------------------------------------------------------
    # INITIALIZE BURST FEATURES
    # --------------------------------------------------------

    recent_5min = np.zeros(
        len(df),
        dtype=np.int32
    )

    recent_30min = np.zeros(
        len(df),
        dtype=np.int32
    )


    # --------------------------------------------------------
    # GET VALID ROWS
    # --------------------------------------------------------

    valid_indices = np.flatnonzero(
        valid_mask.to_numpy()
    )

    valid_entity_values = (
        values.iloc[
            valid_indices
        ]
        .to_numpy()
    )

    valid_times = (
        df["TransactionDT"]
        .iloc[
            valid_indices
        ]
        .to_numpy()
    )


    # --------------------------------------------------------
    # BUILD TEMPORARY VALID DATAFRAME
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # We reset the index here.
    #
    # This prevents the indexing bug encountered previously
    # with card2.
    # --------------------------------------------------------

    temp_valid = pd.DataFrame({
        "entity": valid_entity_values,
        "time": valid_times
    })

    temp_valid.reset_index(
        drop=True,
        inplace=True
    )


    # --------------------------------------------------------
    # GROUP BY ENTITY
    # --------------------------------------------------------

    grouped = temp_valid.groupby(
        "entity",
        sort=False
    )


    # --------------------------------------------------------
    # CALCULATE RECENT ACTIVITY
    # --------------------------------------------------------

    entity_number = 0

    total_entities = len(grouped)

    for entity, group in grouped:

        entity_number += 1

        if (
            entity_number % 1000 == 0
            or entity_number == total_entities
        ):
            print(
                f"  Entity progress: "
                f"{entity_number:,}/{total_entities:,}",
                end="\r"
            )


        # ----------------------------------------------------
        # LOCAL POSITIONS
        # ----------------------------------------------------

        local_positions = (
            group.index.to_numpy(
                dtype=np.int64
            )
        )


        # ----------------------------------------------------
        # TIMES
        # ----------------------------------------------------

        times = (
            group["time"]
            .to_numpy()
        )


        # ----------------------------------------------------
        # COUNT PREVIOUS TRANSACTIONS
        # WITHIN 5 MINUTES
        # ----------------------------------------------------

        left_5 = np.searchsorted(
            times,
            times - FIVE_MINUTES,
            side="left"
        )

        local_indices = np.arange(
            len(times)
        )

        count_5 = (
            local_indices -
            left_5
        )


        # ----------------------------------------------------
        # COUNT PREVIOUS TRANSACTIONS
        # WITHIN 30 MINUTES
        # ----------------------------------------------------

        left_30 = np.searchsorted(
            times,
            times - THIRTY_MINUTES,
            side="left"
        )

        count_30 = (
            local_indices -
            left_30
        )


        # ----------------------------------------------------
        # MAP BACK TO ORIGINAL DATAFRAME
        # ----------------------------------------------------

        original_positions = (
            valid_indices[
                local_positions
            ]
        )

        recent_5min[
            original_positions
        ] = count_5

        recent_30min[
            original_positions
        ] = count_30


    print()


    # --------------------------------------------------------
    # SAVE BURST FEATURES
    # --------------------------------------------------------

    df[
        f"{entity_col}_previous_5min_count"
    ] = recent_5min

    df[
        f"{entity_col}_previous_30min_count"
    ] = recent_30min


# ============================================================
# COMBINED RELATIONAL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("CREATING COMBINED RELATIONAL FEATURES")
print("=" * 70)


previous_count_columns = [
    f"{c}_previous_count"
    for c in ENTITY_COLUMNS
]

time_columns = [
    f"{c}_time_since_previous"
    for c in ENTITY_COLUMNS
]

burst_5_columns = [
    f"{c}_previous_5min_count"
    for c in ENTITY_COLUMNS
]

burst_30_columns = [
    f"{c}_previous_30min_count"
    for c in ENTITY_COLUMNS
]


# ============================================================
# NUMBER OF ENTITIES WITH HISTORY
# ============================================================

df[
    "historical_entity_count"
] = (
    df[
        previous_count_columns
    ]
    .gt(0)
    .sum(axis=1)
    .astype("int8")
)


# ============================================================
# TOTAL PREVIOUS ENTITY ACTIVITY
# ============================================================

df[
    "total_previous_entity_transactions"
] = (
    df[
        previous_count_columns
    ]
    .sum(axis=1)
    .astype("float32")
)


# ============================================================
# MAXIMUM 5-MINUTE ENTITY ACTIVITY
# ============================================================

df[
    "max_entity_5min_activity"
] = (
    df[
        burst_5_columns
    ]
    .max(axis=1)
    .astype("float32")
)


# ============================================================
# MAXIMUM 30-MINUTE ENTITY ACTIVITY
# ============================================================

df[
    "max_entity_30min_activity"
] = (
    df[
        burst_30_columns
    ]
    .max(axis=1)
    .astype("float32")
)


# ============================================================
# COUNT ENTITIES WITH RECENT ACTIVITY
# ============================================================

df[
    "entities_active_previous_5min"
] = (
    df[
        burst_5_columns
    ]
    .gt(0)
    .sum(axis=1)
    .astype("int8")
)


df[
    "entities_active_previous_30min"
] = (
    df[
        burst_30_columns
    ]
    .gt(0)
    .sum(axis=1)
    .astype("int8")
)


# ============================================================
# VERIFY NO LABEL-BASED FEATURES
# ============================================================

print("\nChecking for accidental fraud-derived features...")

fraud_features = []

for col in df.columns:

    if (
        "fraud" in col.lower()
        and col != "isFraud"
    ):
        fraud_features.append(col)


if fraud_features:

    print(
        "\nWARNING: Found fraud-derived columns:"
    )

    for col in fraud_features:
        print(
            f"  Removing: {col}"
        )

    df = df.drop(
        columns=fraud_features
    )

else:

    print(
        "No fraud-derived features found. ✓"
    )


# ============================================================
# FEATURE LIST
# ============================================================

new_features = (
    previous_count_columns
    + time_columns
    + burst_5_columns
    + burst_30_columns
    + [
        "historical_entity_count",
        "total_previous_entity_transactions",
        "max_entity_5min_activity",
        "max_entity_30min_activity",
        "entities_active_previous_5min",
        "entities_active_previous_30min"
    ]
)


# ============================================================
# FEATURE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE SUMMARY")
print("=" * 70)

for col in new_features:

    if col not in df.columns:
        continue

    series = df[col]

    print(
        f"{col:48s}"
        f" min={series.min():.2f}"
        f" median={series.median():.2f}"
        f" max={series.max():.2f}"
    )


# ============================================================
# RESTORE ORIGINAL SPLITS
# ============================================================

print("\nRestoring train/validation/test splits...")

train_out = df[
    df["_split"] == "train"
].copy()

val_out = df[
    df["_split"] == "validation"
].copy()

test_out = df[
    df["_split"] == "test"
].copy()


# Remove internal split column

train_out.drop(
    columns=["_split"],
    inplace=True
)

val_out.drop(
    columns=["_split"],
    inplace=True
)

test_out.drop(
    columns=["_split"],
    inplace=True
)


# ============================================================
# SAVE
# ============================================================

print("\nSaving datasets...")

train_output = os.path.join(
    OUTPUT_DIR,
    "train_temporal_graph.parquet"
)

val_output = os.path.join(
    OUTPUT_DIR,
    "validation_temporal_graph.parquet"
)

test_output = os.path.join(
    OUTPUT_DIR,
    "test_temporal_graph.parquet"
)


train_out.to_parquet(
    train_output,
    index=False
)

val_out.to_parquet(
    val_output,
    index=False
)

test_out.to_parquet(
    test_output,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("COMPLETE")
print("=" * 70)

print(
    f"\nTrain:      {train_out.shape}"
)

print(
    f"Validation: {val_out.shape}"
)

print(
    f"Test:       {test_out.shape}"
)

print("\nCreated temporal graph features:")

for feature in new_features:

    if feature in df.columns:
        print(
            f"  ✓ {feature}"
        )

print("\nFiles saved:")

print(
    f"  {train_output}"
)

print(
    f"  {val_output}"
)

print(
    f"  {test_output}"
)

print("\nNo fraud labels were used to create these features.")

print("\nDone.")