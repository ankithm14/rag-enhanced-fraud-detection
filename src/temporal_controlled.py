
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
RESULTS_DIR = PROJECT_ROOT / "results" / "temporal_controlled"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "isFraud"

# The 22 label-free temporal features
TEMPORAL_FEATURES = [
    "card1_previous_count",
    "card2_previous_count",
    "addr1_previous_count",
    "DeviceInfo_previous_count",

    "card1_time_since_previous",
    "card2_time_since_previous",
    "addr1_time_since_previous",
    "DeviceInfo_time_since_previous",

    "card1_previous_5min_count",
    "card2_previous_5min_count",
    "addr1_previous_5min_count",
    "DeviceInfo_previous_5min_count",

    "card1_previous_30min_count",
    "card2_previous_30min_count",
    "addr1_previous_30min_count",
    "DeviceInfo_previous_30min_count",

    "historical_entity_count",
    "total_previous_entity_transactions",
    "max_entity_5min_activity",
    "max_entity_30min_activity",
    "entities_active_previous_5min",
    "entities_active_previous_30min",
]

# Same exclusions as Model A
EXCLUDE_COLUMNS = [
    "isFraud",
    "TransactionID",
    "card1",
    "card2",
    "addr1",
    "DeviceInfo",
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
    "card_transaction_count",
    "address_transaction_count",
    "device_transaction_count",
    "has_device",
]


def load_split(split_name):
    """Load the original split and its temporal-feature counterpart."""

    base = pd.read_parquet(DATA_DIR / f"{split_name}.parquet")
    temporal = pd.read_parquet(
        DATA_DIR / f"{split_name}_temporal_graph.parquet"
    )

    if "TransactionID" not in temporal.columns:
        raise ValueError(
            f"TransactionID missing in {split_name}_temporal_graph.parquet"
        )

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(
            f"Duplicate TransactionID in {split_name} temporal data"
        )

    missing = [
        col for col in TEMPORAL_FEATURES
        if col not in temporal.columns
    ]

    if missing:
        raise ValueError(
            f"Missing temporal features in {split_name}: {missing}"
        )

    # Align temporal features to the original split by TransactionID.
    temporal_indexed = temporal.set_index("TransactionID")

    aligned = temporal_indexed[TEMPORAL_FEATURES].reindex(
        base["TransactionID"].values
    )

    if aligned.isna().all(axis=1).any():
        raise ValueError(
            f"Some transaction IDs could not be aligned for {split_name}"
        )

    aligned = aligned.reset_index(drop=True)

    # Preserve the original rows and labels; append only the 22 features.
    combined = pd.concat(
        [base.reset_index(drop=True), aligned],
        axis=1,
    )

    return combined


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("MODEL E1 — CONTROLLED LABEL-FREE TEMPORAL EXPERIMENT")
print("=" * 65)

train = load_split("train")
validation = load_split("validation")
test = load_split("test")

print(f"Train      : {len(train):,}")
print(f"Validation : {len(validation):,}")
print(f"Test       : {len(test):,}")

y_train = train[TARGET]
y_val = validation[TARGET]
y_test = test[TARGET]

# ============================================================
# FEATURE SELECTION
# ============================================================

# Start with the same transaction-only features as Model A.
BASE_FEATURES = [
    col for col in train.columns
    if col not in EXCLUDE_COLUMNS
    and col not in TEMPORAL_FEATURES
]

# Add only the 22 new label-free temporal features.
FEATURE_COLUMNS = BASE_FEATURES + TEMPORAL_FEATURES

X_train = train[FEATURE_COLUMNS].copy()
X_val = validation[FEATURE_COLUMNS].copy()
X_test = test[FEATURE_COLUMNS].copy()

print(f"\nOriginal baseline features : {len(BASE_FEATURES)}")
print(f"New temporal features      : {len(TEMPORAL_FEATURES)}")
print(f"Total features             : {len(FEATURE_COLUMNS)}")

# ============================================================
# HANDLE PRODUCTCD — SAME AS MODEL A
# ============================================================

if "ProductCD" in X_train.columns:
    for df in [X_train, X_val, X_test]:
        df["ProductCD"] = df["ProductCD"].astype("category")

    categories = X_train["ProductCD"].cat.categories

    X_val["ProductCD"] = X_val["ProductCD"].cat.set_categories(
        categories
    )
    X_test["ProductCD"] = X_test["ProductCD"].cat.set_categories(
        categories
    )

# ============================================================
# CLASS IMBALANCE — SAME AS MODEL A
# ============================================================

fraud_count = y_train.sum()
legitimate_count = len(y_train) - fraud_count
scale_pos_weight = legitimate_count / fraud_count

print(f"\nFraud transactions : {fraud_count:,}")
print(f"Legitimate         : {legitimate_count:,}")
print(f"Scale pos weight   : {scale_pos_weight:.2f}")

# ============================================================
# MODEL — SAME CONFIGURATION AS MODEL A
# ============================================================

print("\nTraining controlled LightGBM model...")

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

# Same training procedure as Model A.
# Validation is loaded and aligned, but not used for early stopping.
model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[],
)

# ============================================================
# TEST PREDICTIONS
# ============================================================

print("\nGenerating test predictions...")

test_probability = model.predict_proba(X_test)[:, 1]
test_prediction = (test_probability >= 0.5).astype(int)

# ============================================================
# METRICS
# ============================================================

metrics = {
    "model": "LightGBM Controlled Label-Free Temporal Experiment",
    "baseline_features": len(BASE_FEATURES),
    "temporal_features": len(TEMPORAL_FEATURES),
    "total_features": len(FEATURE_COLUMNS),
    "roc_auc": float(roc_auc_score(y_test, test_probability)),
    "pr_auc": float(average_precision_score(y_test, test_probability)),
    "precision": float(
        precision_score(y_test, test_prediction, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, test_prediction, zero_division=0)
    ),
    "f1": float(f1_score(y_test, test_prediction, zero_division=0)),
}

with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

predictions = pd.DataFrame({
    "TransactionID": test["TransactionID"],
    "actual": y_test.values,
    "fraud_probability": test_probability,
    "prediction": test_prediction,
})

predictions.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False,
)

pd.DataFrame({"feature": FEATURE_COLUMNS}).to_csv(
    RESULTS_DIR / "features_used.csv",
    index=False,
)

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 65)
print("MODEL E1 RESULTS")
print("=" * 65)

print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
print(f"PR-AUC   : {metrics['pr_auc']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"F1       : {metrics['f1']:.4f}")

print("\nSaved results to:")
print("  results/temporal_controlled/metrics.json")
print("  results/temporal_controlled/predictions.csv")
print("  results/temporal_controlled/features_used.csv")

print("\nE1 training complete.")
