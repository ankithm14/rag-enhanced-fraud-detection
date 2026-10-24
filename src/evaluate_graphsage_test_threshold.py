
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(
    r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"
)

RESULTS_DIR = ROOT / "results" / "graphsage_relation_weighted"

TEST_PREDICTIONS = RESULTS_DIR / "test_predictions.csv"
VALIDATION_SUMMARY = RESULTS_DIR / "validation_threshold_summary.json"

OUTPUT_JSON = RESULTS_DIR / "test_metrics_at_validation_threshold.json"
OUTPUT_CSV = RESULTS_DIR / "test_predictions_at_validation_threshold.csv"


def main():
    for path in [TEST_PREDICTIONS, VALIDATION_SUMMARY]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    test_df = pd.read_csv(TEST_PREDICTIONS)

    with open(VALIDATION_SUMMARY, "r", encoding="utf-8") as file:
        validation_summary = json.load(file)

    threshold = float(validation_summary["best_threshold"])

    y_true = test_df["actual_isFraud"].to_numpy(dtype=np.uint8)
    y_prob = test_df["fraud_probability"].to_numpy(dtype=float)
    y_pred = (y_prob >= threshold).astype(np.uint8)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results = {
        "threshold": threshold,
        "threshold_selected_on": "validation",
        "test_transactions": int(len(y_true)),
        "test_fraud_count": int(y_true.sum()),
        "predicted_fraud_count": int(y_pred.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
    }

    output_df = test_df.copy()
    output_df["predicted_isFraud_at_validation_threshold"] = y_pred
    output_df.to_csv(OUTPUT_CSV, index=False)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nTEST RESULTS AT VALIDATION-SELECTED THRESHOLD")
    print("=" * 55)

    for key, value in results.items():
        print(f"{key}: {value}")

    print(f"\nMetrics saved to: {OUTPUT_JSON}")
    print(f"Predictions saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
