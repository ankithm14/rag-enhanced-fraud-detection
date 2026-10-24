
import json
import time
from pathlib import Path

import pandas as pd
from ollama import chat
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
OUT_DIR = ROOT / "results" / "direct_llm"

INPUT_FILE = DATA_DIR / "validation_sample_100.parquet"
LABELS_FILE = DATA_DIR / "validation_sample_labels.csv"
OUTPUT_FILE = OUT_DIR / "direct_llm_pilot_20.csv"

MODEL = "qwen2.5:3b"
N_SAMPLES = 20

FEATURES = [
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    *[f"C{i}" for i in range(1, 13)],
    *[f"D{i}" for i in range(1, 11)],
    *[f"V{i}" for i in range(1, 21)],
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
    "card_transaction_count",
    "address_transaction_count",
    "device_transaction_count",
    "has_device",
]

SYSTEM_PROMPT = """
You are a financial transaction classification model.

Classify the transaction using only the supplied attributes.
Choose exactly one label: Fraud or Legitimate.
Do not output Uncertain.

Do not assume that unusual values or missing fields prove fraud.
Do not invent facts.
Give brief evidence using actual supplied field names and values.
State genuine limitations without listing available fields as missing.

Return one JSON object:
{
  "prediction": "Fraud",
  "risk_level": "High",
  "evidence": ["TransactionAmt=100"],
  "limitations": ["Some information is unavailable"]
}

prediction must be Fraud or Legitimate.
risk_level must be High, Medium, Low, or Unknown.
evidence and limitations must be lists of strings.
Return JSON only.
"""


def prepare_transaction(row):
    record = {}

    for col in FEATURES:
        if col not in row.index:
            continue

        value = row[col]

        if pd.isna(value):
            record[col] = "Missing"
        elif hasattr(value, "item"):
            record[col] = value.item()
        else:
            record[col] = value

    return record


def classify_transaction(transaction):
    response = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(transaction, default=str),
            },
        ],
        format="json",
        options={"temperature": 0},
    )

    result = json.loads(response.message.content)

    prediction = result.get("prediction")
    if prediction not in {"Fraud", "Legitimate"}:
        raise ValueError(f"Invalid prediction: {prediction!r}")

    risk = result.get("risk_level", "Unknown")
    if risk not in {"High", "Medium", "Low", "Unknown"}:
        risk = "Unknown"

    evidence = result.get("evidence", [])
    limitations = result.get("limitations", [])

    if not isinstance(evidence, list):
        evidence = []

    if not isinstance(limitations, list):
        limitations = []

    return {
        "prediction": prediction,
        "risk_level": risk,
        "evidence": evidence,
        "limitations": limitations,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_FILE)
    labels = pd.read_csv(LABELS_FILE)

    if "isFraud" in df.columns:
        raise ValueError("Labels must not be included in model inputs.")

    if df["TransactionID"].tolist() != labels["TransactionID"].tolist():
        raise ValueError("Input and label transaction order differs.")

    # Use the same first 20 rows for this diagnostic pilot.
    sample = df.head(N_SAMPLES).copy()
    sample_labels = labels.head(N_SAMPLES).copy()

    records = []

    for position, (_, row) in enumerate(sample.iterrows(), start=1):
        transaction = prepare_transaction(row)
        started = time.time()

        try:
            result = classify_transaction(transaction)
            error = None
        except Exception as exc:
            result = {
                "prediction": "Invalid",
                "risk_level": "Unknown",
                "evidence": [],
                "limitations": [],
            }
            error = str(exc)

        records.append({
            "TransactionID": int(row["TransactionID"]),
            "prediction": result["prediction"],
            "risk_level": result["risk_level"],
            "evidence": json.dumps(result["evidence"]),
            "limitations": json.dumps(result["limitations"]),
            "latency_seconds": round(time.time() - started, 3),
            "error": error,
        })

        # Preserve progress after every request.
        pd.DataFrame(records).to_csv(OUTPUT_FILE, index=False)

        print(
            f"Processed {position}/{len(sample)} | "
            f"Prediction: {result['prediction']} | "
            f"Latency: {records[-1]['latency_seconds']}s",
            flush=True,
        )

    predictions = pd.DataFrame(records)
    evaluated = predictions.merge(
        sample_labels[["TransactionID", "isFraud"]],
        on="TransactionID",
        validate="one_to_one",
    )

    # Exclude failed requests from the classification metrics.
    valid = evaluated[evaluated["prediction"].isin(
        ["Fraud", "Legitimate"]
    )].copy()

    if valid.empty:
        print("\nNo valid classifications were produced.")
        print("Check the error column in:", OUTPUT_FILE)
        return

    y_true = valid["isFraud"].astype(int)
    y_pred = valid["prediction"].map({
        "Legitimate": 0,
        "Fraud": 1,
    }).astype(int)

    print("\n--- PILOT EVALUATION ---")
    print(f"Transactions attempted: {len(evaluated)}")
    print(f"Valid classifications: {len(valid)}")
    print(f"Failed/invalid responses: {len(evaluated) - len(valid)}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(
        f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}"
    )
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    ))
    print(f"Mean latency: {valid['latency_seconds'].mean():.2f}s")
    print(f"\nPredictions saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
