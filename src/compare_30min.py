
from pathlib import Path
import json

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "compare_30min"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "isFraud"

ACTIVITY_30MIN = [
    "card1_previous_30min_count",
    "card2_previous_30min_count",
    "addr1_previous_30min_count",
    "DeviceInfo_previous_30min_count",
]

EXCLUDE = [
    "isFraud", "TransactionID",
    "card1", "card2", "addr1", "DeviceInfo",
    "time_gap", "card_time_gap", "device_time_gap",
    "address_time_gap", "card_transaction_count",
    "address_transaction_count", "device_transaction_count",
    "has_device",
]


def load_split(name):
    base = pd.read_parquet(DATA / f"{name}.parquet")
    temporal = pd.read_parquet(
        DATA / f"{name}_temporal_graph.parquet"
    )

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate transaction IDs in {name}")

    missing = [c for c in ACTIVITY_30MIN if c not in temporal.columns]
    if missing:
        raise ValueError(f"Missing 30-minute features: {missing}")

    temporal_indexed = temporal.set_index("TransactionID")
    aligned = temporal_indexed[ACTIVITY_30MIN].reindex(
        base["TransactionID"].to_numpy()
    )

    if aligned.isna().all(axis=1).any():
        raise ValueError(f"Transaction alignment failed for {name}")

    return pd.concat(
        [base.reset_index(drop=True), aligned.reset_index(drop=True)],
        axis=1,
    )


def make_model(y_train):
    fraud = int(y_train.sum())
    legitimate = len(y_train) - fraud

    return LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=legitimate / fraud,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
    )


def prepare_features(train, val, test, features):
    X_train = train[features].copy()
    X_val = val[features].copy()
    X_test = test[features].copy()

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


def main():
    print("Loading chronological splits...", flush=True)

    train = load_split("train")
    val = load_split("validation")
    test = load_split("test")

    y_train = train[TARGET]
    y_val = val[TARGET]
    y_test = test[TARGET]

    # Exactly the original Model A feature selection.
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
        print(f"\nTraining {name} ({len(features)} features)...", flush=True)

        X_train, X_val, X_test = prepare_features(
            train, val, test, features
        )

        model = make_model(y_train)
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]

        row = {
            "model": name,
            "feature_count": len(features),
            "validation_roc_auc": roc_auc_score(y_val, val_prob),
            "validation_pr_auc": average_precision_score(y_val, val_prob),
        }

        results.append(row)
        fitted_models[name] = (model, features)

        print(
            f"Validation ROC-AUC: {row['validation_roc_auc']:.4f} | "
            f"PR-AUC: {row['validation_pr_auc']:.4f}",
            flush=True,
        )

    # Select using validation PR-AUC only.
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT / "validation_comparison.csv", index=False)

    winner = results_df.sort_values(
        "validation_pr_auc", ascending=False
    ).iloc[0]["model"]

    print(f"\nSelected by validation PR-AUC: {winner}", flush=True)

    # Evaluate the selected model on test only after selection.
    model, features = fitted_models[winner]
    _, _, X_test = prepare_features(train, val, test, features)
    test_prob = model.predict_proba(X_test)[:, 1]

    final_metrics = {
        "selected_model": winner,
        "selection_metric": "validation PR-AUC",
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_pr_auc": float(average_precision_score(y_test, test_prob)),
        "feature_count": len(features),
    }

    with open(OUT / "selected_model_test_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=4)

    print("\nFinal selected-model test metrics:")
    print(json.dumps(final_metrics, indent=4))
    print(f"\nSaved results in: {OUT}", flush=True)


if __name__ == "__main__":
    main()
