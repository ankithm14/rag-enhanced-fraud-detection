
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "processed" / "llm_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_PER_CLASS = 50

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
)

# Sample each class reproducibly.
fraud = validation[validation["isFraud"] == 1].sample(
    n=N_PER_CLASS,
    random_state=SEED,
)

legitimate = validation[validation["isFraud"] == 0].sample(
    n=N_PER_CLASS,
    random_state=SEED,
)

sample = (
    pd.concat([fraud, legitimate])
    .sort_values(["TransactionDT", "TransactionID"])
    .reset_index(drop=True)
)

# Keep the ground-truth labels in a separate file.
labels = sample[["TransactionID", "isFraud"]].copy()

# Remove labels from the model-input file.
model_inputs = sample.drop(columns=["isFraud"]).copy()

input_path = OUTPUT_DIR / "validation_sample_100.parquet"
labels_path = OUTPUT_DIR / "validation_sample_labels.csv"

model_inputs.to_parquet(input_path, index=False)
labels.to_csv(labels_path, index=False)

print(f"Transactions: {len(sample)}")
print(f"Fraud: {int(labels['isFraud'].sum())}")
print(f"Legitimate: {int((labels['isFraud'] == 0).sum())}")
print(f"Input file: {input_path}")
print(f"Labels file: {labels_path}")
