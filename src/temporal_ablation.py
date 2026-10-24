
from pathlib import Path
import traceback

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "temporal_ablation"
OUT.mkdir(parents=True, exist_ok=True)

RESULT_FILE = OUT / "ablation_results.csv"
TARGET = "isFraud"

# ------------------------------------------------------------
# TEMPORAL FEATURE GROUPS
# ------------------------------------------------------------

GROUPS = {
    "previous_counts": [
        "card1_previous_count",
        "card2_previous_count",
        "addr1_previous_count",
        "DeviceInfo_previous_count",
    ],
    "time_since_previous": [
        "card1_time_since_previous",
        "card2_time_since_previous",
        "addr1_time_since_previous",
        "DeviceInfo_time_since_previous",
    ],
    "previous_5min_activity": [
        "card1_previous_5min_count",
        "card2_previous_5min_count",
        "addr1_previous_5min_count",
        "DeviceInfo_previous_5min_count",
    ],
    "previous_30min_activity": [
        "card1_previous_30min_count",
        "card2_previous_30min_count",
        "addr1_previous_30min_count",
        "DeviceInfo_previous_30min_count",
    ],
    "aggregate_activity": [
        "historical_entity_count",
        "total_previous_entity_transactions",
        "max_entity_5min_activity",
        "max_entity_30min_activity",
        "entities_active_previous_5min",
        "entities_active_previous_30min",
    ],
}

ALL_TEMPORAL = [
    feature
    for features in GROUPS.values()
    for feature in features
]

EXCLUDE = [
    "isFraud", "TransactionID",
    "card1", "card2", "addr1", "DeviceInfo",
    "time_gap", "card_time_gap", "device_time_gap",
    "address_time_gap", "card_transaction_count",
    "address_transaction_count", "device_transaction_count",
    "has_device",
]


# ------------------------------------------------------------
# LOAD AND ALIGN DATA
# ------------------------------------------------------------

def load_split(name):
    base_path = DATA / f"{name}.parquet"
    temporal_path = DATA / f"{name}_temporal_graph.parquet"

    if not base_path.exists():
        raise FileNotFoundError(f"Missing file: {base_path}")

    if not temporal_path.exists():
        raise FileNotFoundError(f"Missing file: {temporal_path}")

    base = pd.read_parquet(base_path)
    temporal = pd.read_parquet(temporal_path)

    if temporal["TransactionID"].duplicated().any():
        raise ValueError(f"Duplicate TransactionID in {temporal_path}")

    missing = [c for c in ALL_TEMPORAL if c not in temporal.columns]
    if missing:
        raise ValueError(f"Missing temporal columns: {missing}")

    temporal_indexed = temporal.set_index("TransactionID")

    missing_ids = ~base["TransactionID"].isin(temporal_indexed.index)
    if missing_ids.any():
        raise ValueError(
            f"{missing_ids.sum()} transaction IDs could not be matched "
            f"for {name}"
        )

    aligned = temporal_indexed[ALL_TEMPORAL].reindex(
        base["TransactionID"].to_numpy()
    )
    aligned = aligned.reset_index(drop=True)

    return pd.concat(
        [base.reset_index(drop=True), aligned],
        axis=1,
    )


# ------------------------------------------------------------
# EXPERIMENT RUNNER
# ------------------------------------------------------------

def main():
    print("=" * 65, flush=True)
    print("TEMPORAL FEATURE ABLATION EXPERIMENT", flush=True)
    print("=" * 65, flush=True)
    print(f"Results will be saved to:\n{RESULT_FILE}\n", flush=True)

    train = load_split("train")
    test = load_split("test")

    print(f"Training rows: {len(train):,}", flush=True)
    print(f"Test rows:     {len(test):,}", flush=True)

    y_train = train[TARGET]
    y_test = test[TARGET]

    base_features = [
        c for c in train.columns
        if c not in EXCLUDE and c not in ALL_TEMPORAL
    ]

    experiments = {
        "A0_baseline": [],
        "A1_all_temporal": ALL_TEMPORAL,
    }

    for group_name, columns in GROUPS.items():
        experiments[f"A_{group_name}"] = columns

    # Create the CSV immediately so the output file exists.
    columns = [
        "experiment", "base_features", "added_temporal_features",
        "total_features", "roc_auc", "pr_auc", "status",
    ]
    pd.DataFrame(columns=columns).to_csv(RESULT_FILE, index=False)

    fraud_count = int(y_train.sum())
    legitimate_count = len(y_train) - fraud_count
    weight = legitimate_count / fraud_count

    results = []

    for number, (name, extra_features) in enumerate(
        experiments.items(), start=1
    ):
        print(
            f"\n[{number}/{len(experiments)}] Starting {name}...",
            flush=True,
        )

        try:
            features = base_features + extra_features

            X_train = train[features].copy()
            X_test = test[features].copy()

            if "ProductCD" in features:
                X_train["ProductCD"] = X_train["ProductCD"].astype("category")
                X_test["ProductCD"] = X_test["ProductCD"].astype("category")

                categories = X_train["ProductCD"].cat.categories
                X_test["ProductCD"] = (
                    X_test["ProductCD"].cat.set_categories(categories)
                )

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
                verbosity=-1,
                force_col_wise=True,
            )

            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_test)[:, 1]

            row = {
                "experiment": name,
                "base_features": len(base_features),
                "added_temporal_features": len(extra_features),
                "total_features": len(features),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "pr_auc": average_precision_score(y_test, probabilities),
                "status": "SUCCESS",
            }

            results.append(row)

            # Save after EACH successful experiment.
            pd.DataFrame(results, columns=columns).to_csv(
                RESULT_FILE, index=False
            )

            print(
                f"Completed {name} | "
                f"ROC-AUC={row['roc_auc']:.4f} | "
                f"PR-AUC={row['pr_auc']:.4f}",
                flush=True,
            )
            print(f"Saved progress: {RESULT_FILE}", flush=True)

        except Exception as error:
            print(f"\nERROR in {name}: {error}", flush=True)
            traceback.print_exc()

            # Preserve completed experiments before stopping.
            if results:
                pd.DataFrame(results, columns=columns).to_csv(
                    RESULT_FILE, index=False
                )

            raise

    results_df = pd.DataFrame(results, columns=columns)
    baseline_pr = results_df.loc[
        results_df["experiment"] == "A0_baseline", "pr_auc"
    ].iloc[0]

    results_df["pr_auc_delta_vs_baseline"] = (
        results_df["pr_auc"] - baseline_pr
    )

    results_df = results_df.sort_values("pr_auc", ascending=False)
    results_df.to_csv(RESULT_FILE, index=False)

    print("\n" + "=" * 65, flush=True)
    print("FINAL RESULTS — RANKED BY PR-AUC", flush=True)
    print("=" * 65, flush=True)
    print(results_df.to_string(index=False), flush=True)
    print(f"\nFinished! Open this file:\n{RESULT_FILE}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(
            "\nThe experiment stopped because of an error. "
            "Check the error printed above.",
            flush=True,
        )
