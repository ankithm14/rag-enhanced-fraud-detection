
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "compare_30min_v2"

VAL_FILE = OUT / "A7_validation_predictions.csv"
TEST_FILE = OUT / "selected_model_test_predictions.csv"


def calculate_metrics(y_true, probability, threshold):
    prediction = (probability >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": precision_score(
            y_true, prediction, zero_division=0
        ),
        "recall": recall_score(
            y_true, prediction, zero_division=0
        ),
        "f1": f1_score(
            y_true, prediction, zero_division=0
        ),
        "predicted_fraud_count": int(prediction.sum()),
    }


def main():
    val = pd.read_csv(VAL_FILE)

    y_val = val["y_true"].to_numpy()
    p_val = val["y_probability"].to_numpy()

    if not np.isfinite(p_val).all():
        raise ValueError("Validation probabilities contain invalid values")

    # Threshold selection uses validation data only.
    thresholds = np.arange(0.01, 1.00, 0.01)

    rows = [
        calculate_metrics(y_val, p_val, t)
        for t in thresholds
    ]

    results = pd.DataFrame(rows)
    results.to_csv(
        OUT / "A7_validation_threshold_search.csv",
        index=False,
    )

    best = results.sort_values(
        ["f1", "precision"],
        ascending=[False, False],
    ).iloc[0]

    selected_threshold = float(best["threshold"])

    print("=" * 60)
    print("A7 VALIDATION THRESHOLD TUNING")
    print("=" * 60)
    print(f"Validation ROC-AUC: {roc_auc_score(y_val, p_val):.4f}")
    print(
        "Validation PR-AUC : "
        f"{average_precision_score(y_val, p_val):.4f}"
    )
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Validation precision: {best['precision']:.4f}")
    print(f"Validation recall: {best['recall']:.4f}")
    print(f"Validation F1: {best['f1']:.4f}")
    print(f"Predicted frauds: {int(best['predicted_fraud_count'])}")

    # Save the validation-selected threshold.
    pd.DataFrame([{
        "selection_metric": "validation F1",
        "threshold": selected_threshold,
        "validation_precision": best["precision"],
        "validation_recall": best["recall"],
        "validation_f1": best["f1"],
        "threshold_min": 0.01,
        "threshold_max": 0.99,
        "threshold_step": 0.01,
    }]).to_json(
        OUT / "A7_selected_threshold.json",
        orient="records",
        indent=4,
    )

    # Apply the fixed threshold to test exactly once.
    test = pd.read_csv(TEST_FILE)
    y_test = test["y_true"].to_numpy()
    p_test = test["y_probability"].to_numpy()

    test_metrics = calculate_metrics(
        y_test, p_test, selected_threshold
    )

    test_metrics.update({
        "threshold_selected_on": "validation",
        "test_roc_auc": float(roc_auc_score(y_test, p_test)),
        "test_pr_auc": float(average_precision_score(y_test, p_test)),
    })

    pd.DataFrame([test_metrics]).to_csv(
        OUT / "A7_test_metrics_at_validation_threshold.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("A7 TEST RESULTS AT VALIDATION-SELECTED THRESHOLD")
    print("=" * 60)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nSaved:")
    print(OUT / "A7_validation_threshold_search.csv")
    print(OUT / "A7_selected_threshold.json")
    print(OUT / "A7_test_metrics_at_validation_threshold.csv")


if __name__ == "__main__":
    main()
