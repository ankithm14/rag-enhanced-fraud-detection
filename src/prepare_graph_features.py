
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(
    r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"
)

PROCESSED = ROOT / "data" / "processed"

SPLIT_FILES = {
    "train": PROCESSED / "train_temporal_graph_v2.parquet",
    "validation": PROCESSED / "validation_temporal_graph_v2.parquet",
    "test": PROCESSED / "test_temporal_graph_v2.parquet",
}


GRAPH_FILE = PROCESSED / "temporal_graph_k3.npz"
OUTPUT_DIR = PROCESSED / "graph_features"

ID_COLUMN = "TransactionID"
TIME_COLUMN = "TransactionDT"
TARGET_COLUMN = "isFraud"

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo",
]

# Explicit categorical columns.
# ProductCD is included even if stored as an integer or
# another non-object dtype.
FORCED_CATEGORICAL = {
    "ProductCD",
}

# Fraud-history features must not be included in this
# label-free feature matrix.
FORBIDDEN_FEATURES = {
    "previous_fraud_count",
    "previous_fraud_rate",
    "card_previous_fraud_count",
    "card_previous_fraud_rate",
    "device_previous_fraud_count",
    "device_previous_fraud_rate",
    "address_previous_fraud_count",
    "address_previous_fraud_rate",
}


TEMPORAL_FEATURE_NAMES = [
    "card1_previous_count",
    "card1_time_since_previous",
    "card1_previous_5min_count",
    "card1_previous_30min_count",
    "card2_previous_count",
    "card2_time_since_previous",
    "card2_previous_5min_count",
    "card2_previous_30min_count",
    "addr1_previous_count",
    "addr1_time_since_previous",
    "addr1_previous_5min_count",
    "addr1_previous_30min_count",
    "DeviceInfo_previous_count",
    "DeviceInfo_time_since_previous",
    "DeviceInfo_previous_5min_count",
    "DeviceInfo_previous_30min_count",
    "historical_entity_count",
    "total_previous_entity_transactions",
    "max_entity_5min_activity",
    "max_entity_30min_activity",
    "entities_active_previous_5min",
    "entities_active_previous_30min",
]


# ==================================================
# LOAD DATA
# ==================================================

def load_data():
    frames = []

    for split_name, file_path in SPLIT_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing split file: {file_path}"
            )

        df = pd.read_parquet(file_path)

        required_columns = [
            ID_COLUMN,
            TIME_COLUMN,
            TARGET_COLUMN,
            *ENTITY_COLUMNS,
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{file_path.name} is missing columns: {missing}"
            )

        df["_split"] = split_name
        frames.append(df)

        print(
            f"Loaded {split_name}: {len(df):,} rows"
        )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    if data[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate TransactionID found across splits."
        )

    if data[TIME_COLUMN].isna().any():
        raise ValueError(
            "Missing TransactionDT values found."
        )

    # Use exactly the same ordering as graph construction.
    data = data.sort_values(
        [TIME_COLUMN, ID_COLUMN],
        kind="mergesort",
    ).reset_index(drop=True)

    return data


# ==================================================
# VALIDATE GRAPH ALIGNMENT
# ==================================================

def validate_graph_alignment(data):

    if not GRAPH_FILE.exists():
        raise FileNotFoundError(
            f"Graph file not found: {GRAPH_FILE}"
        )

    with np.load(GRAPH_FILE) as graph:
        graph_ids = graph["node_ids"].copy()
        graph_times = graph["node_times"].copy()
        graph_splits = graph["node_split"].copy()
        graph_labels = graph["labels"].copy()

    data_ids = data[ID_COLUMN].to_numpy(
        dtype=np.int64
    )

    if len(data) != len(graph_ids):
        raise ValueError(
            "Feature rows and graph nodes have different sizes."
        )

    if not np.array_equal(data_ids, graph_ids):
        raise ValueError(
            "Transaction ordering does not match graph ordering."
        )

    if not np.array_equal(
        data[TIME_COLUMN].to_numpy(dtype=np.int64),
        graph_times,
    ):
        raise ValueError(
            "Transaction timestamps do not match graph nodes."
        )

    data_labels = data[TARGET_COLUMN].to_numpy(
        dtype=np.uint8
    )

    if not np.array_equal(data_labels, graph_labels):
        raise ValueError(
            "Target labels do not match graph labels."
        )

    expected_split_codes = {
        "train": 0,
        "validation": 1,
        "test": 2,
    }

    data_splits = (
        data["_split"]
        .map(expected_split_codes)
        .to_numpy(dtype=np.uint8)
    )

    if not np.array_equal(data_splits, graph_splits):
        raise ValueError(
            "Split assignments do not match graph nodes."
        )

    print("\nGraph node alignment verified.")

    return data_splits, data_labels


# ==================================================
# IDENTIFY FEATURES
# ==================================================

def identify_features(data):

    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
        "_split",
        *ENTITY_COLUMNS,
    }

    feature_columns = [
        col for col in data.columns
        if col not in excluded
        and col.lower() not in FORBIDDEN_FEATURES
        and "previous_fraud" not in col.lower()
    ]
    
    
    missing_temporal = [
        col for col in TEMPORAL_FEATURE_NAMES
        if col not in data.columns
    ]

    if missing_temporal:
        raise ValueError(
            f"Missing temporal features: {missing_temporal}"
        )

    included_temporal = [
        col for col in TEMPORAL_FEATURE_NAMES
        if col in feature_columns
    ]

    if len(included_temporal) != 22:
        raise ValueError(
            f"Expected 22 temporal features, "
            f"but found {len(included_temporal)}"
        )

    print(
        f"Temporal features included: "
        f"{len(included_temporal)}/22"
    )

    
    # ProductCD is explicitly categorical, regardless of dtype.
    categorical_columns = [
        col for col in feature_columns
        if (
            col in FORCED_CATEGORICAL
            or pd.api.types.is_object_dtype(data[col].dtype)
            or isinstance(
                data[col].dtype,
                pd.CategoricalDtype,
            )
            or pd.api.types.is_bool_dtype(data[col].dtype)
            or pd.api.types.is_string_dtype(data[col].dtype)
        )
    ]

    numeric_columns = [
        col for col in feature_columns
        if (
            col not in categorical_columns
            and pd.api.types.is_numeric_dtype(data[col].dtype)
        )
    ]

    unsupported = [
        col for col in feature_columns
        if (
            col not in categorical_columns
            and col not in numeric_columns
        )
    ]

    if unsupported:
        raise ValueError(
            "Unsupported feature columns: "
            f"{unsupported}"
        )

    if not numeric_columns and not categorical_columns:
        raise ValueError(
            "No usable features were found."
        )

    print(f"\nTotal selected features: {len(feature_columns)}")
    print(f"Numeric features: {len(numeric_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")

    print("\nCategorical columns:")
    print(categorical_columns)

    return feature_columns, numeric_columns, categorical_columns


# ==================================================
# NUMERIC PREPROCESSING
# ==================================================

def prepare_numeric_features(
    data,
    numeric_columns,
    train_mask,
):

    if not numeric_columns:
        return np.empty(
            (len(data), 0),
            dtype=np.float32,
        ), {}

    numeric_df = data[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Fit imputation values on training rows only.
    train_numeric = numeric_df.loc[train_mask]

    medians = train_numeric.median().fillna(0.0)

    numeric_df = numeric_df.fillna(medians)

    # Handle columns that remain entirely missing.
    numeric_df = numeric_df.fillna(0.0)

    # Fit scaling parameters on training rows only.
    means = numeric_df.loc[train_mask].mean()

    stds = numeric_df.loc[train_mask].std(
        ddof=0
    )

    means = means.fillna(0.0)

    stds = stds.replace(
        [0, np.inf, -np.inf],
        np.nan,
    ).fillna(1.0)

    scaled = (numeric_df - means) / stds

    scaled = scaled.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    x_numeric_values = scaled.to_numpy(
        dtype=np.float32
    )

    # Missingness indicators are based on the original
    # numeric data, before imputation.
    missing_indicators = (
        data[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .isna()
        .to_numpy(dtype=np.float32)
    )

    x_numeric = np.concatenate(
        [
            x_numeric_values,
            missing_indicators,
        ],
        axis=1,
    )

    metadata = {
        "columns": numeric_columns,
        "training_medians": {
            col: float(medians[col])
            for col in numeric_columns
        },
        "training_means": {
            col: float(means[col])
            for col in numeric_columns
        },
        "training_stds": {
            col: float(stds[col])
            for col in numeric_columns
        },
        "missing_indicator_columns": numeric_columns,
    }

    return x_numeric, metadata


# ==================================================
# CATEGORICAL PREPROCESSING
# ==================================================

def prepare_categorical_features(
    data,
    categorical_columns,
    train_mask,
):

    if not categorical_columns:
        return np.empty(
            (len(data), 0),
            dtype=np.int32,
        ), {}

    categorical_arrays = []
    category_metadata = {}

    for column in categorical_columns:

        # Normalize category values consistently.
        values = data[column].astype("string")

        train_values = (
            values.loc[train_mask]
            .dropna()
            .unique()
            .tolist()
        )

        # Stable mapping based only on training categories.
        categories = sorted(
            train_values,
            key=str,
        )

        category_to_id = {
            category: index + 2
            for index, category in enumerate(categories)
        }

        # 0 = missing
        # 1 = category unseen during training
        # 2 onward = categories seen during training
        encoded = (
            values.map(category_to_id)
            .fillna(1)
            .astype(np.int32)
        )

        encoded.loc[values.isna()] = 0

        categorical_arrays.append(
            encoded.to_numpy(dtype=np.int32)
        )

        category_metadata[column] = {
            "num_categories": len(categories) + 2,
            "missing_id": 0,
            "unseen_id": 1,
            "training_category_count": len(categories),
        }

        print(
            f"  Encoded {column}: "
            f"{len(categories)} training categories"
        )

    x_categorical = np.column_stack(
        categorical_arrays
    ).astype(np.int32)

    return x_categorical, category_metadata


# ==================================================
# SAVE FEATURES
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_data()

    node_splits, labels = validate_graph_alignment(
        data
    )

    (
        feature_columns,
        numeric_columns,
        categorical_columns,
    ) = identify_features(data)

    train_mask = node_splits == 0

    print("\nPreparing numeric features...")

    x_numeric, numeric_metadata = (
        prepare_numeric_features(
            data,
            numeric_columns,
            train_mask,
        )
    )

    print("\nPreparing categorical features...")

    x_categorical, category_metadata = (
        prepare_categorical_features(
            data,
            categorical_columns,
            train_mask,
        )
    )

    # Final integrity checks.
    if not np.isfinite(x_numeric).all():
        raise ValueError(
            "Numeric feature matrix contains NaN or infinity."
        )

    if x_categorical.size:
        if x_categorical.min() < 0:
            raise ValueError(
                "Categorical matrix contains negative IDs."
            )

    if x_numeric.shape[0] != len(data):
        raise ValueError(
            "Numeric feature row count does not match node count."
        )

    if x_categorical.shape[0] != len(data):
        raise ValueError(
            "Categorical feature row count does not match node count."
        )

    # Save feature matrices separately.
    np.save(
        OUTPUT_DIR / "x_numeric.npy",
        x_numeric,
    )

    np.save(
        OUTPUT_DIR / "x_categorical.npy",
        x_categorical,
    )

    np.save(
        OUTPUT_DIR / "node_ids.npy",
        data[ID_COLUMN].to_numpy(dtype=np.int64),
    )

    np.save(
        OUTPUT_DIR / "node_split.npy",
        node_splits,
    )

    np.save(
        OUTPUT_DIR / "labels.npy",
        labels,
    )

    metadata = {
        "node_count": int(len(data)),
        "feature_columns": feature_columns,
        "numeric_feature_columns": numeric_columns,
        "categorical_feature_columns": categorical_columns,
        "numeric_matrix_shape": list(x_numeric.shape),
        "categorical_matrix_shape": list(x_categorical.shape),
        "numeric_preprocessing": numeric_metadata,
        "categorical_metadata": category_metadata,
        "target_excluded_from_features": True,
        "transaction_id_excluded": True,
        "raw_entity_columns_excluded_from_features": ENTITY_COLUMNS,
        "categorical_mapping_fit_on_training_split": True,
        "numeric_imputation_and_scaling_fit_on_training_split": True,
    }

    with open(
        OUTPUT_DIR / "feature_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\n" + "=" * 55)
    print("FEATURE PREPARATION COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print(f"Total nodes: {len(data):,}")
    print(f"Numeric matrix shape: {x_numeric.shape}")
    print(f"Categorical matrix shape: {x_categorical.shape}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nSaved files:")
    print("  x_numeric.npy")
    print("  x_categorical.npy")
    print("  node_ids.npy")
    print("  node_split.npy")
    print("  labels.npy")
    print("  feature_metadata.json")


if __name__ == "__main__":
    main()
