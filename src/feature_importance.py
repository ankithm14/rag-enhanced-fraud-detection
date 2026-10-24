
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "results" / "temporal_controlled"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

EXCLUDE = [
    "isFraud", "TransactionID", "card1", "card2", "addr1",
    "DeviceInfo", "time_gap", "card_time_gap", "device_time_gap",
    "address_time_gap", "card_transaction_count",
    "address_transaction_count", "device_transaction_count", "has_device",
]


def load_split(name):
    base = pd.read_parquet(DATA / f"{name}.parquet")
    temporal = pd.read_parquet(
        DATA / f"{name}_temporal_graph.parquet"
    )

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate TransactionID in {name}")

    aligned = (
        temporal.set_index("TransactionID")[TEMPORAL_FEATURES]
        .reindex(base["TransactionID"])
    )

    if aligned.isna().all(axis=1).any():
        raise ValueError(f"Transaction alignment failed for {name}")

    return pd.concat(
        [base.reset_index(drop=True), aligned.reset_index(drop=True)],
        axis=1,
    )


train = load_split("train")
val = load_split("validation")

y_train = train["isFraud"]
y_val = val["isFraud"]

features = [c for c in train.columns if c not in EXCLUDE]

X_train = train[features].copy()
X_val = val[features].copy()

if "ProductCD" in features:
    X_train["ProductCD"] = X_train["ProductCD"].astype("category")
    X_val["ProductCD"] = X_val["ProductCD"].astype("category")
    X_val["ProductCD"] = X_val["ProductCD"].cat.set_categories(
        X_train["ProductCD"].cat.categories
    )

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

print("Training E1 on the training split...")
model.fit(X_train, y_train)

importance = pd.DataFrame({
    "feature": features,
    "gain_importance": model.booster_.feature_importance(
        importance_type="gain"
    ),
    "split_importance": model.booster_.feature_importance(
        importance_type="split"
    ),
})

importance["is_new_temporal_feature"] = (
    importance["feature"].isin(TEMPORAL_FEATURES)
)

importance = importance.sort_values(
    "gain_importance", ascending=False
)

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    index=False,
)

print("\nTop 25 features by gain importance:")
print(importance.head(25).to_string(index=False))

print("\nNew temporal features ranked by gain:")
print(
    importance[importance["is_new_temporal_feature"]]
    .sort_values("gain_importance", ascending=False)
    .to_string(index=False)
)

print(f"\nSaved: {OUTPUT / 'feature_importance.csv'}")
