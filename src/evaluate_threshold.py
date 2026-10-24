
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

TEMPORAL_FEATURES = [
    "card1_previous_count", "card2_previous_count",
    "addr1_previous_count", "DeviceInfo_previous_count",
    "card1_time_since_previous", "card2_time_since_previous",
    "addr1_time_since_previous", "DeviceInfo_time_since_previous",
    "card1_previous_5min_count", "card2_previous_5min_count",
    "addr1_previous_5min_count", "DeviceInfo_previous_5min_count",
    "card1_previous_30min_count", "card2_previous_30min_count",
    "addr1_previous_30min_count", "DeviceInfo_previous_30min_count",
    "historical_entity_count", "total_previous_entity_transactions",
    "max_entity_5min_activity", "max_entity_30min_activity",
    "entities_active_previous_5min", "entities_active_previous_30min",
]

EXCLUDE = [
    "isFraud", "TransactionID", "card1", "card2", "addr1",
    "DeviceInfo", "time_gap", "card_time_gap", "device_time_gap",
    "address_time_gap", "card_transaction_count",
    "address_transaction_count", "device_transaction_count", "has_device",
]


def load_split(name):
    base = pd.read_parquet(DATA / f"{name}.parquet")
    temporal = pd.read_parquet(DATA / f"{name}_temporal_graph.parquet")

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate TransactionID in {name} temporal file")

    temporal = temporal.set_index("TransactionID")
    aligned = temporal[TEMPORAL_FEATURES].reindex(base["TransactionID"])

    if aligned.isna().all(axis=1).any():
        raise ValueError(f"Could not align all rows for {name}")

    return pd.concat(
        [base.reset_index(drop=True), aligned.reset_index(drop=True)],
        axis=1,
    )


train = load_split("train")
val = load_split("validation")
test = load_split("test")

features = [
    c for c in train.columns
    if c not in EXCLUDE
]

# Fail early if any requested temporal features are missing.
missing = [c for c in TEMPORAL_FEATURES if c not in features]
if missing:
    raise ValueError(f"Missing features: {missing}")

X_train = train[features].copy()
X_val = val[features].copy()
X_test = test[features].copy()

y_train = train["isFraud"]
y_val = val["isFraud"]
y_test = test["isFraud"]

# Match E1's ProductCD handling.
if "ProductCD" in features:
    for frame in (X_train, X_val, X_test):
        frame["ProductCD"] = frame["ProductCD"].astype("category")

    categories = X_train["ProductCD"].cat.categories
    X_val["ProductCD"] = X_val["ProductCD"].cat.set_categories(categories)
    X_test["ProductCD"] = X_test["ProductCD"].cat.set_categories(categories)

weight = (len(y_train) - y_train.sum()) / y_train.sum()

model = LGBMClassifier(
    objective="binary",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=weight,
    random_state=42,
    n_jobs=-1,
)

print("Training E1...")
model.fit(X_train, y_train)

val_prob = model.predict_proba(X_val)[:, 1]

# Search thresholds using validation labels only.
thresholds = [i / 1000 for i in range(5, 501, 5)]
scores = []

for threshold in thresholds:
    pred = (val_prob >= threshold).astype(int)
    scores.append((
        f1_score(y_val, pred, zero_division=0),
        threshold,
        precision_score(y_val, pred, zero_division=0),
        recall_score(y_val, pred, zero_division=0),
    ))

best_f1, best_threshold, val_precision, val_recall = max(scores)

print("\nValidation threshold selection")
print(f"Best threshold : {best_threshold:.3f}")
print(f"Validation F1  : {best_f1:.4f}")
print(f"Validation P   : {val_precision:.4f}")
print(f"Validation R   : {val_recall:.4f}")

# Evaluate test set only after threshold selection is complete.
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\nFinal test results")
print(f"Threshold : {best_threshold:.3f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, test_prob):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, test_prob):.4f}")
print(f"Precision : {precision_score(y_test, test_pred, zero_division=0):.4f}")
print(f"Recall    : {recall_score(y_test, test_pred, zero_division=0):.4f}")
print(f"F1        : {f1_score(y_test, test_pred, zero_division=0):.4f}")
