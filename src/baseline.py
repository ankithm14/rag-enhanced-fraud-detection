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
RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("MODEL A — TRANSACTION-ONLY BASELINE")
print("=" * 60)

print("\nLoading datasets...")

train = pd.read_parquet(DATA_DIR / "train.parquet")
validation = pd.read_parquet(DATA_DIR / "validation.parquet")
test = pd.read_parquet(DATA_DIR / "test.parquet")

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
# SELECT TRANSACTION-ONLY FEATURES
# ============================================================

# Explicitly exclude:
# - target
# - TransactionID
# - entity columns
# - temporal/context features

EXCLUDE_COLUMNS = [
    "isFraud",
    "TransactionID",

    # Entity information
    "card1",
    "card2",
    "addr1",
    "DeviceInfo",

    # Temporal/context information
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
    "card_transaction_count",
    "address_transaction_count",
    "device_transaction_count",
    "has_device",
]

FEATURE_COLUMNS = [
    col
    for col in train.columns
    if col not in EXCLUDE_COLUMNS
]


X_train = train[FEATURE_COLUMNS].copy()
X_val = validation[FEATURE_COLUMNS].copy()
X_test = test[FEATURE_COLUMNS].copy()


print(f"\nFeatures used: {len(FEATURE_COLUMNS)}")


# ============================================================
# HANDLE CATEGORICAL FEATURE
# ============================================================

# ProductCD is categorical.
# Convert it to pandas category so LightGBM handles it properly.

if "ProductCD" in X_train.columns:

    for df in [X_train, X_val, X_test]:

        df["ProductCD"] = df["ProductCD"].astype("category")

    # Ensure validation/test use the same categories
    categories = X_train["ProductCD"].cat.categories

    X_val["ProductCD"] = (
        X_val["ProductCD"]
        .cat.set_categories(categories)
    )

    X_test["ProductCD"] = (
        X_test["ProductCD"]
        .cat.set_categories(categories)
    )


# ============================================================
# CLASS IMBALANCE
# ============================================================

fraud_count = y_train.sum()
legitimate_count = len(y_train) - fraud_count

scale_pos_weight = legitimate_count / fraud_count

print(f"\nFraud transactions : {fraud_count:,}")
print(f"Legitimate         : {legitimate_count:,}")
print(f"Scale pos weight   : {scale_pos_weight:.2f}")


# ============================================================
# MODEL
# ============================================================

print("\nTraining LightGBM baseline...")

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


model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_val, y_val)
    ],

    callbacks=[]
)


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating test predictions...")

test_probability = model.predict_proba(X_test)[:, 1]

# Default threshold for classification
test_prediction = (
    test_probability >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    test_probability
)

pr_auc = average_precision_score(
    y_test,
    test_probability
)

precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)


metrics = {
    "model": "LightGBM Transaction-Only Baseline",
    "features": len(FEATURE_COLUMNS),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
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
    "TransactionID": test["TransactionID"],
    "actual": y_test.values,
    "fraud_probability": test_probability,
    "prediction": test_prediction,
})

predictions.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False
)


# ============================================================
# SAVE FEATURE LIST
# ============================================================

pd.DataFrame({
    "feature": FEATURE_COLUMNS
}).to_csv(
    RESULTS_DIR / "features_used.csv",
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("BASELINE RESULTS")
print("=" * 60)

print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1       : {f1:.4f}")

print("\nSaved:")
print("  results/baseline/metrics.json")
print("  results/baseline/predictions.csv")
print("  results/baseline/features_used.csv")

print("\nBaseline training complete.")