
from pathlib import Path
import json

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "compare_30min_v2"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "isFraud"

# Four corrected 30-minute activity features
ACTIVITY_30MIN = [
    "card1_previous_30min_count",
    "card2_previous_30min_count",
    "addr1_previous_30min_count",
    "DeviceInfo_previous_30min_count",
]

# Same exclusions as the original transaction-only baseline
EXCLUDE = [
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


# ============================================================
# LOAD DATA
# ============================================================

def load_split(name):
    base_path = DATA / f"{name}.parquet"
    temporal_path = DATA / f"{name}_temporal_graph_v2.parquet"

    if not base_path.exists():
        raise FileNotFoundError(f"Missing file: {base_path}")

    if not temporal_path.exists():
        raise FileNotFoundError(f"Missing file: {temporal_path}")

    base = pd.read_parquet(base_path)
    temporal = pd.read_parquet(temporal_path)

    if base["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate IDs in original {name} split")

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate IDs in V2 {name} split")

    missing = [
        c for c in ACTIVITY_30MIN
        if c not in temporal.columns
    ]

    if missing:
        raise ValueError(f"Missing V2 temporal features: {missing}")

    # Align temporal features to original split by TransactionID.
    indexed = temporal.set_index("TransactionID")

    missing_ids = ~base["TransactionID"].isin(indexed.index)
    if missing_ids.any():
        raise ValueError(
            f"{missing_ids.sum()} transaction IDs missing in V2 {name}"
        )

    aligned = indexed[ACTIVITY_30MIN].reindex(
        base["TransactionID"].to_numpy()
    )

    if aligned.isna().all(axis=1).any():
        raise ValueError(f"Feature alignment failed for {name}")

    combined = pd.concat(
        [
            base.reset_index(drop=True),
            aligned.reset_index(drop=True),
        ],
        axis=1,
    )

    print(f"Loaded {name}: {len(combined):,} rows", flush=True)
    return combined


# ============================================================
# MODEL CONFIGURATION — SAME AS MODEL A
# ============================================================

def make_model(y_train):
    fraud_count = int(y_train.sum())
    legitimate_count = len(y_train) - fraud_count

    if fraud_count == 0:
        raise ValueError("No fraud examples found in training data")

    scale_pos_weight = legitimate_count / fraud_count

    return LGBMClassifier(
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
        verbosity=-1,
        force_col_wise=True,
    )


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(train, val, test, features):
    X_train = train[features].copy()
    X_val = val[features].copy()
    X_test = test[features].copy()

    # Match the original baseline's ProductCD treatment.
    if "ProductCD" in features:
        for frame in (X_train, X_val, X_test):
            frame["ProductCD"] = frame["ProductCD"].astype("category")

        categories = X_train["ProductCD"].cat.categories

        X_val["ProductCD"] = X_val["ProductCD"].cat.set_categories(
            categories
        )
        X_test["ProductCD"] = X_test["ProductCD"].cat.set_categories(
            categories
        )

    return X_train, X_val, X_test


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print("=" * 65)
    print("A0 vs A7 — CORRECTED V2 TEMPORAL FEATURES")
    print("=" * 65)

    train = load_split("train")
    val = load_split("validation")
    test = load_split("test")

    y_train = train[TARGET]
    y_val = val[TARGET]
    y_test = test[TARGET]

    # Original baseline features; exclude entity identifiers
    # and existing temporal/context features.
    baseline_features = [
        c for c in train.columns
        if c not in EXCLUDE and c not in ACTIVITY_30MIN
    ]

    experiments = {
        "A0_transaction_only": baseline_features,
        "A7_transaction_plus_30min": (
            baseline_features + ACTIVITY_30MIN
        ),
    }

    results = []
    fitted_models = {}

    for name, features in experiments.items():
        print(
            f"\nTraining {name} with {len(features)} features...",
            flush=True,
        )

        X_train, X_val, X_test = prepare_features(
            train, val, test, features
        )

        model = make_model(y_train)
        model.fit(X_train, y_train)

        val_probability = model.predict_proba(X_val)[:, 1]
        
                # Save validation predictions for threshold tuning.
        if name == "A7_transaction_plus_30min":
            pd.DataFrame({
                "TransactionID": val["TransactionID"].to_numpy(),
                "y_true": y_val.to_numpy(),
                "y_probability": val_probability,
            }).to_csv(
                OUT / "A7_validation_predictions.csv",
                index=False,
            )

        row = {
            "model": name,
            "feature_count": len(features),
            "validation_roc_auc": float(
                roc_auc_score(y_val, val_probability)
            ),
            "validation_pr_auc": float(
                average_precision_score(y_val, val_probability)
            ),
        }

        results.append(row)
        fitted_models[name] = (model, features)

        print(
            f"Validation ROC-AUC: {row['validation_roc_auc']:.4f}",
            flush=True,
        )
        print(
            f"Validation PR-AUC : {row['validation_pr_auc']:.4f}",
            flush=True,
        )

        # Save validation progress after each model.
        pd.DataFrame(results).to_csv(
            OUT / "validation_comparison.csv",
            index=False,
        )

    # Select using validation PR-AUC only.
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "validation_pr_auc",
        ascending=False,
    )

    results_df.to_csv(
        OUT / "validation_comparison.csv",
        index=False,
    )

    winner = results_df.iloc[0]["model"]

    print("\n" + "=" * 65)
    print("VALIDATION COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print(f"\nSelected model: {winner}")

    # Evaluate only the selected model on the test set.
    model, selected_features = fitted_models[winner]

    _, _, X_test = prepare_features(
        train, val, test, selected_features
    )

    test_probability = model.predict_proba(X_test)[:, 1]
    
        # Save test predictions for final evaluation.
    pd.DataFrame({
        "TransactionID": test["TransactionID"].to_numpy(),
        "y_true": y_test.to_numpy(),
        "y_probability": test_probability,
    }).to_csv(
        OUT / "selected_model_test_predictions.csv",
        index=False,
    )

    # Save the fitted selected model for future use.
    import joblib

    joblib.dump(
        {
            "model": model,
            "features": selected_features,
            "selected_model": winner,
        },
        OUT / "selected_model.joblib",
    )

    final_metrics = {
        "selected_model": winner,
        "selection_metric": "validation PR-AUC",
        "feature_count": len(selected_features),
        "test_roc_auc": float(
            roc_auc_score(y_test, test_probability)
        ),
        "test_pr_auc": float(
            average_precision_score(y_test, test_probability)
        ),
        "temporal_features": (
            ACTIVITY_30MIN
            if winner == "A7_transaction_plus_30min"
            else []
        ),
    }

    with open(
        OUT / "selected_model_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(final_metrics, f, indent=4)

    print("\n" + "=" * 65)
    print("SELECTED MODEL — TEST RESULTS")
    print("=" * 65)
    print(json.dumps(final_metrics, indent=4))

    print("\nSaved files:")
    print(OUT / "validation_comparison.csv")
    print(OUT / "selected_model_test_metrics.json")
    print(OUT / "A7_validation_predictions.csv")
    print(OUT / "selected_model_test_predictions.csv")
    print(OUT / "selected_model.joblib")


if __name__ == "__main__":
    main()
