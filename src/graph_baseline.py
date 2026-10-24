from pathlib import Path
import json

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "graph_baseline"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("MODEL C — HISTORICAL GRAPH-CONTEXT BASELINE")
print("=" * 60)

print("\nLoading processed datasets...")

train_original = pd.read_parquet(
    DATA_DIR / "train.parquet"
)

validation_original = pd.read_parquet(
    DATA_DIR / "validation.parquet"
)

test_original = pd.read_parquet(
    DATA_DIR / "test.parquet"
)

print(f"Train      : {len(train_original):,}")
print(f"Validation : {len(validation_original):,}")
print(f"Test       : {len(test_original):,}")


# ============================================================
# COMBINE CHRONOLOGICALLY
# ============================================================

print("\nCombining datasets...")

df = pd.concat(
    [
        train_original,
        validation_original,
        test_original
    ],
    ignore_index=True
)

df = df.sort_values(
    "TransactionDT"
).reset_index(drop=True)

print(f"Total transactions: {len(df):,}")


# ============================================================
# ENTITY RELATIONSHIPS
# ============================================================

ENTITY_COLUMNS = [
    "card1",
    "DeviceInfo",
    "addr1",
]


# ============================================================
# CREATE HISTORICAL GRAPH FEATURES
# ============================================================

print("\nCreating historical graph features...")

for entity in ENTITY_COLUMNS:

    print(f"Processing {entity}...")

    # --------------------------------------------------------
    # Number of PREVIOUS transactions using this entity
    # --------------------------------------------------------

    df[f"{entity}_previous_count"] = (
        df.groupby(
            entity,
            dropna=False
        )
        .cumcount()
        .astype("float32")
    )

    # --------------------------------------------------------
    # Cumulative fraud count
    # --------------------------------------------------------

    cumulative_fraud = (
        df.groupby(
            entity,
            dropna=False
        )["isFraud"]
        .cumsum()
    )

    # --------------------------------------------------------
    # Remove current transaction's fraud label
    # --------------------------------------------------------

    df[f"{entity}_previous_fraud_count"] = (
        cumulative_fraud
        - df["isFraud"]
    ).astype("float32")

    # --------------------------------------------------------
    # Convert explicitly to numeric
    # --------------------------------------------------------

    previous_count = pd.to_numeric(
        df[f"{entity}_previous_count"],
        errors="coerce"
    )

    previous_fraud_count = pd.to_numeric(
        df[f"{entity}_previous_fraud_count"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Historical fraud rate
    # --------------------------------------------------------

    rate = (
        previous_fraud_count
        /
        previous_count.replace(
            0,
            float("nan")
        )
    )

    # --------------------------------------------------------
    # Force final result to numeric
    # --------------------------------------------------------

    df[f"{entity}_previous_fraud_rate"] = (
        pd.to_numeric(
            rate,
            errors="coerce"
        )
        .fillna(0)
        .astype("float32")
    )


# ============================================================
# VERIFY GRAPH FEATURES
# ============================================================

print("\nChecking graph feature dtypes...")

GRAPH_FEATURES = [
    "card1_previous_count",
    "card1_previous_fraud_count",
    "card1_previous_fraud_rate",

    "DeviceInfo_previous_count",
    "DeviceInfo_previous_fraud_count",
    "DeviceInfo_previous_fraud_rate",

    "addr1_previous_count",
    "addr1_previous_fraud_count",
    "addr1_previous_fraud_rate",
]

print(
    df[GRAPH_FEATURES]
    .dtypes
)


# ============================================================
# RESTORE CHRONOLOGICAL SPLITS
# ============================================================

print("\nRestoring train/validation/test splits...")

n_train = len(train_original)

n_validation = len(validation_original)

train = df.iloc[
    :n_train
].copy()

validation = df.iloc[
    n_train:n_train + n_validation
].copy()

test = df.iloc[
    n_train + n_validation:
].copy()

print(f"Train      : {len(train):,}")
print(f"Validation : {len(validation):,}")
print(f"Test       : {len(test):,}")


# ============================================================
# TARGET
# ============================================================

TARGET = "isFraud"

y_train = train[TARGET]

y_val = validation[TARGET]

y_test = test[TARGET]


# ============================================================
# FEATURE SELECTION
# ============================================================

print("\nPreparing features...")

EXCLUDE_COLUMNS = [
    "isFraud",
    "TransactionID",
]

FEATURE_COLUMNS = [
    col
    for col in train.columns
    if col not in EXCLUDE_COLUMNS
]

X_train = train[
    FEATURE_COLUMNS
].copy()

X_val = validation[
    FEATURE_COLUMNS
].copy()

X_test = test[
    FEATURE_COLUMNS
].copy()

print(
    f"Total features: {len(FEATURE_COLUMNS)}"
)


# ============================================================
# CATEGORICAL FEATURES
# ============================================================

CATEGORICAL_COLUMNS = [
    "ProductCD",
    "card1",
    "card2",
    "addr1",
    "DeviceInfo",
]

print("\nPreparing categorical features...")

for col in CATEGORICAL_COLUMNS:

    if col not in X_train.columns:
        continue

    X_train[col] = (
        X_train[col]
        .astype("category")
    )

    X_val[col] = (
        X_val[col]
        .astype("category")
    )

    X_test[col] = (
        X_test[col]
        .astype("category")
    )

    # Use the same categories across all splits
    categories = (
        X_train[col]
        .cat.categories
    )

    X_val[col] = (
        X_val[col]
        .cat.set_categories(categories)
    )

    X_test[col] = (
        X_test[col]
        .cat.set_categories(categories)
    )


# ============================================================
# FORCE ALL NON-CATEGORICAL FEATURES TO NUMERIC
# ============================================================

print("\nConverting numerical features...")

for col in X_train.columns:

    if col in CATEGORICAL_COLUMNS:
        continue

    X_train[col] = pd.to_numeric(
        X_train[col],
        errors="coerce"
    )

    X_val[col] = pd.to_numeric(
        X_val[col],
        errors="coerce"
    )

    X_test[col] = pd.to_numeric(
        X_test[col],
        errors="coerce"
    )


# ============================================================
# HANDLE NaN / INF
# ============================================================

print("Cleaning missing and infinite values...")

for col in X_train.columns:

    if col in CATEGORICAL_COLUMNS:
        continue

    X_train[col] = (
        X_train[col]
        .replace(
            [float("inf"), float("-inf")],
            0
        )
        .fillna(0)
    )

    X_val[col] = (
        X_val[col]
        .replace(
            [float("inf"), float("-inf")],
            0
        )
        .fillna(0)
    )

    X_test[col] = (
        X_test[col]
        .replace(
            [float("inf"), float("-inf")],
            0
        )
        .fillna(0)
    )


# ============================================================
# FINAL DTYPE CHECK
# ============================================================

print("\nFinal feature dtype check...")

bad_columns = []

for col in X_train.columns:

    if col in CATEGORICAL_COLUMNS:
        continue

    if not (
        pd.api.types.is_numeric_dtype(
            X_train[col]
        )
    ):
        bad_columns.append(col)

if bad_columns:

    print(
        "\nERROR — Non-numeric columns found:"
    )

    for col in bad_columns:
        print(
            f"  {col}: "
            f"{X_train[col].dtype}"
        )

    raise ValueError(
        "Non-numeric feature columns remain."
    )

print("All numerical features are valid.")


# ============================================================
# CLASS IMBALANCE
# ============================================================

fraud_count = int(
    y_train.sum()
)

legitimate_count = (
    len(y_train)
    - fraud_count
)

scale_pos_weight = (
    legitimate_count
    /
    fraud_count
)

print("\nClass distribution:")

print(
    f"Fraud transactions : "
    f"{fraud_count:,}"
)

print(
    f"Legitimate         : "
    f"{legitimate_count:,}"
)

print(
    f"Scale pos weight   : "
    f"{scale_pos_weight:.2f}"
)


# ============================================================
# MODEL
# ============================================================

print("\nTraining Model C...")

model = LGBMClassifier(

    objective="binary",

    n_estimators=500,

    learning_rate=0.05,

    num_leaves=63,

    max_depth=-1,

    subsample=0.8,

    colsample_bytree=0.8,

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=-1,
)


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating test predictions...")

probability = (
    model
    .predict_proba(X_test)[:, 1]
)

prediction = (
    probability >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

print("\nCalculating metrics...")

roc_auc = roc_auc_score(
    y_test,
    probability
)

pr_auc = average_precision_score(
    y_test,
    probability
)

precision = precision_score(
    y_test,
    prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    prediction,
    zero_division=0
)


# ============================================================
# RESULTS
# ============================================================

metrics = {

    "model":
        "LightGBM Historical Graph Context",

    "features":
        int(len(FEATURE_COLUMNS)),

    "roc_auc":
        float(roc_auc),

    "pr_auc":
        float(pr_auc),

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1":
        float(f1),
}


# ============================================================
# SAVE METRICS
# ============================================================

with open(
    RESULTS_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions = pd.DataFrame({

    "TransactionID":
        test["TransactionID"].values,

    "actual":
        y_test.values,

    "fraud_probability":
        probability,

    "prediction":
        prediction,
})

predictions.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False
)


# ============================================================
# SAVE GRAPH FEATURES
# ============================================================

pd.DataFrame({

    "feature":
        GRAPH_FEATURES

}).to_csv(
    RESULTS_DIR / "graph_features_used.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)

print("MODEL C RESULTS")

print("=" * 60)

print(
    f"ROC-AUC  : "
    f"{roc_auc:.4f}"
)

print(
    f"PR-AUC   : "
    f"{pr_auc:.4f}"
)

print(
    f"Precision: "
    f"{precision:.4f}"
)

print(
    f"Recall   : "
    f"{recall:.4f}"
)

print(
    f"F1       : "
    f"{f1:.4f}"
)

print("\nSaved files:")

print(
    "  results/graph_baseline/metrics.json"
)

print(
    "  results/graph_baseline/predictions.csv"
)

print(
    "  results/graph_baseline/"
    "graph_features_used.csv"
)

print("\nModel C complete.")