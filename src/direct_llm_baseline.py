
import json
from pathlib import Path

import pandas as pd
from ollama import chat

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "llm_evaluation"

MODEL = "qwen2.5:3b"
INPUT_FILE = DATA_DIR / "validation_sample_100.parquet"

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
You are a transaction classification model for a research experiment.

Choose the most likely class from the supplied transaction attributes.
You must choose either Fraud or Legitimate. Do not output Uncertain.

Do not assume unusual values prove fraud.
Use the available attributes to make your best classification.
If evidence is weak, choose the class you consider more likely.

Return JSON only:
{
  "prediction": "Fraud",
  "risk_level": "Medium",
  "evidence": ["field=value"],
  "limitations": ["reason"]
}

prediction must be exactly Fraud or Legitimate.
risk_level must be High, Medium, Low, or Unknown.
evidence and limitations must be lists of strings.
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

    content = response.message.content

    print("\nRAW MODEL RESPONSE:")
    print(content)

    result = json.loads(content)

    allowed_predictions = {"Fraud", "Legitimate"}
    allowed_risks = {"High", "Medium", "Low", "Unknown"}

    prediction = result.get("prediction")
    risk_level = result.get("risk_level")

    if prediction not in allowed_predictions:
        prediction = "Uncertain"

    if risk_level not in allowed_risks:
        risk_level = "Unknown"

    evidence = result.get("evidence", [])
    limitations = result.get("limitations", [])

    if not isinstance(evidence, list):
        evidence = []

    if not isinstance(limitations, list):
        limitations = []

    return {
        "prediction": prediction,
        "risk_level": risk_level,
        "evidence": evidence,
        "limitations": limitations,
    }


if __name__ == "__main__":
    df = pd.read_parquet(INPUT_FILE)

    if "isFraud" in df.columns:
        raise ValueError("Labels must not be present in model inputs.")

    row = df.iloc[0]
    transaction = prepare_transaction(row)

    print("Testing one transaction.")
    print(f"Transaction ID: {row['TransactionID']}")
    print(f"Number of supplied features: {len(transaction)}")

    print("\nCHECKED INPUT VALUES:")
    for field in [
        "address_transaction_count",
        "card_transaction_count",
        "device_transaction_count",
        "has_device",
        "time_gap",
        "V18",
    ]:
        print(f"{field}: {transaction.get(field, 'FIELD NOT PROVIDED')}")

    result = classify_transaction(transaction)

    print("\nPARSED RESULT:")
    print(json.dumps(result, indent=2))
