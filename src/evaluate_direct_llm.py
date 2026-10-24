
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "llm_evaluation"
PRED_FILE = ROOT / "results" / "direct_llm" / "direct_llm_predictions.csv"
LABEL_FILE = DATA_DIR / "validation_sample_labels.csv"
OUT_DIR = ROOT / "results" / "direct_llm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(PRED_FILE)
labels = pd.read_csv(LABEL_FILE)

data = predictions.merge(
    labels,
    on="TransactionID",
    how="inner",
    validate="one_to_one",
)

if len(data) != len(labels):
    raise ValueError("Some labels and predictions did not match")

# Ground truth: 1 = fraud, 0 = legitimate.
y_true = data["isFraud"].astype(int)

# Uncertain predictions count as missed frauds when fraud is present.
# They do not count as positive fraud alerts.
y_pred = data["prediction"].map({
    "Fraud": 1,
    "Legitimate": 0,
    "Uncertain": 0,
})

if y_pred.isna().any():
    raise ValueError("Unexpected or missing prediction labels")

y_pred = y_pred.astype(int)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

metrics = {
    "transactions_evaluated": len(data),
    "actual_fraud_count": int(y_true.sum()),
    "predicted_fraud_count": int(y_pred.sum()),
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "recall": recall_score(y_true, y_pred, zero_division=0),
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "tn": int(cm[0, 0]),
    "fp": int(cm[0, 1]),
    "fn": int(cm[1, 0]),
    "tp": int(cm[1, 1]),
}

print("DIRECT LLM EVALUATION")
print("=" * 45)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Fraud"],
    zero_division=0,
))

pd.DataFrame([metrics]).to_csv(
    OUT_DIR / "metrics.csv",
    index=False,
)

print(f"Metrics saved to: {OUT_DIR / 'metrics.csv'}")
