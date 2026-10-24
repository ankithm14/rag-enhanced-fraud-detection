import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "train_temporal_graph.parquet"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "validation_temporal_graph.parquet"
)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "test_temporal_graph.parquet"
)

RESULT_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "temporal_relational_baseline.csv"
)


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("MODEL E0 - LABEL-FREE TEMPORAL-RELATIONAL LIGHTGBM")
print("=" * 70)

print("\nLoading data...")

train = pd.read_parquet(TRAIN_PATH)
val = pd.read_parquet(VAL_PATH)
test = pd.read_parquet(TEST_PATH)

print(f"Train:      {train.shape}")
print(f"Validation: {val.shape}")
print(f"Test:       {test.shape}")


# ============================================================
# TARGET
# ============================================================

TARGET = "isFraud"

y_train = train[TARGET].astype(int)
y_val = val[TARGET].astype(int)
y_test = test[TARGET].astype(int)


# ============================================================
# REMOVE TARGET / IDENTIFIERS
# ============================================================

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo"
]

REMOVE_COLUMNS = [
    TARGET,
    "TransactionID"
] + ENTITY_COLUMNS


feature_columns = [
    col
    for col in train.columns
    if col not in REMOVE_COLUMNS
]


# ============================================================
# REMOVE FRAUD-DERIVED FEATURES
# ============================================================

fraud_derived = []

for col in feature_columns:

    name = col.lower()

    if (
        "fraud_count" in name
        or "fraud_rate" in name
        or "previous_fraud" in name
        or "historical_fraud" in name
    ):
        fraud_derived.append(col)


if fraud_derived:

    print("\nRemoving fraud-derived columns:")

    for col in fraud_derived:
        print(f"  - {col}")

    feature_columns = [
        col
        for col in feature_columns
        if col not in fraud_derived
    ]


print(
    f"\nNumber of features: "
    f"{len(feature_columns)}"
)


# ============================================================
# PREPARE FEATURE MATRICES
# ============================================================

X_train = train[feature_columns].copy()
X_val = val[feature_columns].copy()
X_test = test[feature_columns].copy()


# ============================================================
# HANDLE CATEGORICAL / STRING COLUMNS
# ============================================================
#
# LightGBM requires numerical or categorical dtypes.
#
# We explicitly encode every object/string column using
# categories learned from train + validation + test.
#
# This includes ProductCD.
# ============================================================

print("\nChecking feature data types...")

categorical_columns = []

for col in feature_columns:

    if (
        X_train[col].dtype == "object"
        or X_train[col].dtype == "string"
        or X_train[col].dtype.name == "category"
    ):

        categorical_columns.append(col)


print(
    f"Categorical columns: "
    f"{len(categorical_columns)}"
)

for col in categorical_columns:

    print(
        f"  - {col}"
    )


# ============================================================
# ENCODE CATEGORICAL FEATURES
# ============================================================

for col in categorical_columns:

    combined = pd.concat(
        [
            X_train[col],
            X_val[col],
            X_test[col]
        ],
        axis=0,
        ignore_index=True
    )

    # Convert to string first so mixed object values
    # do not cause category problems.
    combined = combined.astype("string")

    categories = pd.Index(
        combined.dropna().unique()
    )

    category_map = {
        value: index
        for index, value in enumerate(categories)
    }

    X_train[col] = (
        X_train[col]
        .astype("string")
        .map(category_map)
        .fillna(-1)
        .astype("int32")
    )

    X_val[col] = (
        X_val[col]
        .astype("string")
        .map(category_map)
        .fillna(-1)
        .astype("int32")
    )

    X_test[col] = (
        X_test[col]
        .astype("string")
        .map(category_map)
        .fillna(-1)
        .astype("int32")
    )


# ============================================================
# VERIFY DATA TYPES
# ============================================================

bad_columns = []

for col in feature_columns:

    dtype = X_train[col].dtype

    if not (
        pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    ):
        bad_columns.append(
            (col, str(dtype))
        )


if bad_columns:

    print("\nERROR: Unsupported dtypes found:")

    for col, dtype in bad_columns:
        print(
            f"  {col}: {dtype}"
        )

    raise ValueError(
        "Unsupported pandas dtypes remain."
    )

else:

    print(
        "\nAll feature dtypes are valid. ✓"
    )


# ============================================================
# HANDLE INFINITE VALUES
# ============================================================

X_train = X_train.replace(
    [np.inf, -np.inf],
    np.nan
)

X_val = X_val.replace(
    [np.inf, -np.inf],
    np.nan
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# CLASS IMBALANCE
# ============================================================

fraud_count = int(
    y_train.sum()
)

legit_count = (
    len(y_train) -
    fraud_count
)

scale_pos_weight = (
    legit_count /
    fraud_count
)

print("\nClass distribution:")

print(
    f"Legitimate: {legit_count:,}"
)

print(
    f"Fraud:      {fraud_count:,}"
)

print(
    f"Scale pos weight: "
    f"{scale_pos_weight:.2f}"
)


# ============================================================
# LIGHTGBM
# ============================================================

model = lgb.LGBMClassifier(

    objective="binary",

    n_estimators=1000,

    learning_rate=0.03,

    num_leaves=63,

    max_depth=-1,

    min_child_samples=50,

    subsample=0.8,

    colsample_bytree=0.8,

    reg_alpha=0.1,

    reg_lambda=1.0,

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=-1
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

model.fit(

    X_train,
    y_train,

    eval_X=X_val,
    eval_y=y_val,

    eval_metric="average_precision",

    callbacks=[
        lgb.early_stopping(
            80,
            verbose=True
        )
    ]
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

val_prob = model.predict_proba(
    X_val
)[:, 1]

test_prob = model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities
):

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {

        "ROC_AUC":
            roc_auc_score(
                y_true,
                probabilities
            ),

        "PR_AUC":
            average_precision_score(
                y_true,
                probabilities
            ),

        "Precision":
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "F1":
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
    }


val_metrics = calculate_metrics(
    y_val,
    val_prob
)

test_metrics = calculate_metrics(
    y_test,
    test_prob
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)

for metric, value in val_metrics.items():

    print(
        f"{metric}: {value:.4f}"
    )


print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

for metric, value in test_metrics.items():

    print(
        f"{metric}: {value:.4f}"
    )


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    "Model A - Transaction-only:       PR-AUC = 0.4249"
)

print(
    "Model B - Temporal + Entity:      PR-AUC = 0.4291"
)

print(
    "Model C - Historical Fraud Graph: PR-AUC = 0.4555"
)

print(
    f"Model E0 - Label-free Temporal:   "
    f"PR-AUC = {test_metrics['PR_AUC']:.4f}"
)


# ============================================================
# IMPROVEMENT
# ============================================================

baseline_pr = 0.4249

improvement = (
    test_metrics["PR_AUC"] -
    baseline_pr
)

relative_improvement = (
    improvement /
    baseline_pr
) * 100

print(
    f"\nAbsolute PR-AUC improvement "
    f"over Model A: {improvement:.4f}"
)

print(
    f"Relative improvement: "
    f"{relative_improvement:.2f}%"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 FEATURES")
print("=" * 70)

importance = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        model.feature_importances_

})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

for _, row in importance.head(20).iterrows():

    print(
        f"{row['Feature']:45s}"
        f" {int(row['Importance'])}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    os.path.dirname(RESULT_PATH),
    exist_ok=True
)

result_row = {

    "Model":
        "Model E0 - Label-Free Temporal-Relational LightGBM",

    "ROC_AUC":
        test_metrics["ROC_AUC"],

    "PR_AUC":
        test_metrics["PR_AUC"],

    "Precision":
        test_metrics["Precision"],

    "Recall":
        test_metrics["Recall"],

    "F1":
        test_metrics["F1"]
}

pd.DataFrame(
    [result_row]
).to_csv(
    RESULT_PATH,
    index=False
)


print(
    f"\nResults saved to:\n{RESULT_PATH}"
)

print("\nDone.")