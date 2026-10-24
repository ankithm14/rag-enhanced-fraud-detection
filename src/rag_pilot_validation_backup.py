
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import ollama

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train.parquet"

SAMPLE_PATH = (
    ROOT / "data" / "processed" / "llm_evaluation"
    / "validation_sample_representative_500.parquet"
)

OUTPUT_DIR = ROOT / "results" / "rag"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "qwen2.5:3b"
RANDOM_SEED = 42
RETRIEVAL_TRAIN_SIZE = 20_000
RETRIEVAL_K = 6

FEATURES = [
    "TransactionAmt",
    "ProductCD",
    "C1", "C2", "C3",
    "D1", "D2", "D3", "V18",
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
    "card_transaction_count",
    "address_transaction_count",
    "device_transaction_count",
    "has_device",
]


def log(message):
    print(message, flush=True)


# ============================================================
# DATA HELPERS
# ============================================================

def clean_value(value):
    if value is None or value is pd.NA:
        return "Missing"

    try:
        if pd.isna(value):
            return "Missing"
    except (TypeError, ValueError):
        pass

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        value = float(value)
        return value if np.isfinite(value) else "Missing"

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (int, float, str, bool)):
        return value

    return str(value)


def compact_record(row):
    if isinstance(row, pd.Series):
        row = row.to_dict()

    if not isinstance(row, dict):
        raise TypeError(
            f"Expected Series or dict, got {type(row).__name__}"
        )

    return {
        field: clean_value(row[field]) if field in row else "Missing"
        for field in FEATURES
    }


# ============================================================
# RETRIEVAL INDEX
# ============================================================

def create_retrieval_index(train):
    log("Preparing training data for retrieval...")

    if "isFraud" not in train.columns:
        raise ValueError("Training data must contain isFraud.")

    train = train.dropna(subset=["isFraud"]).copy()

    if len(train) > RETRIEVAL_TRAIN_SIZE:
        train = train.sample(
            n=RETRIEVAL_TRAIN_SIZE,
            random_state=RANDOM_SEED,
        )

    train = train.reset_index(drop=True)
    y_train = train["isFraud"].astype(int).to_numpy()

    feature_names = [
        col for col in FEATURES if col in train.columns
    ]

    if not feature_names:
        raise ValueError("No configured retrieval features were found.")

    X_train = train[feature_names].copy()

    categorical = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if "ProductCD" in feature_names and "ProductCD" not in categorical:
        categorical.append("ProductCD")

    numeric = [
        col for col in feature_names
        if col not in categorical
    ]

    for col in numeric:
        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        )

    for col in categorical:
        X_train[col] = X_train[col].map(
            lambda v: np.nan if pd.isna(v) else str(v)
        )

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    log(f"Numeric features: {len(numeric)}")
    log(f"Categorical features: {len(categorical)}")
    log("Fitting feature transformation...")

    X_encoded = preprocessor.fit_transform(X_train)

    log("Building nearest-neighbor index...")

    neighbor_index = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    neighbor_index.fit(X_encoded)

    log(f"Index ready: {len(train):,} training records.")

    return (
        train,
        y_train,
        feature_names,
        numeric,
        categorical,
        preprocessor,
        neighbor_index,
    )


def prepare_validation_features(
    validation, feature_names, numeric, categorical
):
    X = validation.reindex(columns=feature_names).copy()

    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in categorical:
        X[col] = X[col].map(
            lambda v: np.nan if pd.isna(v) else str(v)
        )

    return X


# ============================================================
# RETRIEVAL METHODS
# ============================================================

def retrieve_examples(
    query_features,
    query_index,
    train,
    y_train,
    preprocessor,
    neighbor_index,
    class_aware=False,
):
    query_vector = preprocessor.transform(
        query_features.iloc[[query_index]]
    )

    if not class_aware:
        _, indices = neighbor_index.kneighbors(
            query_vector,
            n_neighbors=min(RETRIEVAL_K, len(train)),
        )
        selected = indices[0].tolist()

    else:
        pool_size = min(50, len(train))

        _, indices = neighbor_index.kneighbors(
            query_vector,
            n_neighbors=pool_size,
        )

        nearest = indices[0].tolist()
        selected = []

        # Try to retrieve three examples from each class.
        for label in (0, 1):
            candidates = [
                idx for idx in nearest
                if y_train[idx] == label
            ]
            selected.extend(candidates[:3])

        # Supplement if the nearest pool lacks enough examples.
        for idx in nearest:
            if len(selected) >= RETRIEVAL_K:
                break
            if idx not in selected:
                selected.append(idx)

        selected = selected[:RETRIEVAL_K]

    return train.iloc[selected].copy()


# ============================================================
# LLM PROMPT
# ============================================================

def build_prompt(transaction, examples):
    history = []

    for _, example in examples.iterrows():
        history.append({
            "attributes": compact_record(example),
            "historical_label": (
                "Fraud"
                if int(example["isFraud"]) == 1
                else "Legitimate"
            ),
        })

    return (
        "You are a financial fraud detection assistant.\n"
        "Classify the current transaction as Fraud or Legitimate.\n"
        "Use historical examples as reference evidence, not proof.\n"
        "Do not invent values or unsupported explanations.\n"
        "Return only JSON with this structure:\n"
        '{"prediction":"Fraud or Legitimate",'
        '"evidence":["reason"],'
        '"limitations":["limitation"]}\n\n'
        "CURRENT TRANSACTION:\n"
        + json.dumps(compact_record(transaction), default=str)
        + "\n\nLABELLED HISTORICAL EXAMPLES:\n"
        + json.dumps(history, default=str)
        + "\n\nClassify the current transaction."
    )


def classify(transaction, examples):
    prompt = build_prompt(transaction, examples)
    start = time.time()

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )

    latency = time.time() - start
    content = response["message"]["content"]

    try:
        result = json.loads(content)
        prediction_text = str(
            result.get("prediction", "")
        ).strip().lower()

        if prediction_text not in {"fraud", "legitimate"}:
            raise ValueError(
                f"Unexpected prediction: {prediction_text!r}"
            )

        return {
            "prediction": 1 if prediction_text == "fraud" else 0,
            "evidence": json.dumps(result.get("evidence", [])),
            "limitations": json.dumps(result.get("limitations", [])),
            "latency_seconds": round(latency, 3),
            "error": "",
        }

    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return {
            "prediction": -1,
            "evidence": "",
            "limitations": "",
            "latency_seconds": round(latency, 3),
            "error": f"{exc}; response={content[:300]}",
        }


# ============================================================
# EVALUATION METRICS
# ============================================================

def evaluate(results, method_name):
    df = pd.DataFrame(results)

    if df.empty:
        log("No results available.")
        return

    valid = df["prediction"] != -1
    df = df.loc[valid]

    log(f"\n--- {method_name} ---")
    log(f"Valid predictions: {len(df)}")
    log(f"Invalid predictions: {int((~valid).sum())}")

    if df.empty:
        log("No valid predictions; metrics unavailable.")
        return

    actual = df["actual"].astype(int).to_numpy()
    predicted = df["prediction"].astype(int).to_numpy()

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    accuracy = float(np.mean(actual == predicted))

    log(f"Accuracy:  {accuracy:.4f}")
    log(f"Precision: {precision:.4f}")
    log(f"Recall:    {recall:.4f}")
    log(f"F1-score:  {f1:.4f}")
    log(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    if "latency_seconds" in df.columns:
        log(f"Mean latency: {df['latency_seconds'].mean():.2f}s")


# ============================================================
# RUN / RESUME EVALUATION
# ============================================================

def run_method(
    method_name,
    class_aware,
    validation,
    labels,
    X_validation,
    retrieval_train,
    y_train,
    preprocessor,
    neighbor_index,
):
    output_path = OUTPUT_DIR / f"{method_name}_validation500.csv"

    # Resume completed predictions if this same output already exists.
    results_by_index = {}

    if output_path.exists():
        try:
            old = pd.read_csv(output_path)

            if {
                "transaction_index", "prediction", "actual"
            }.issubset(old.columns):
                for _, row in old.iterrows():
                    idx = int(row["transaction_index"])

                    # Reuse only rows whose saved label matches this sample.
                    if (
                        0 <= idx < len(validation)
                        and int(row["actual"]) == int(labels[idx])
                        and int(row["prediction"]) in (-1, 0, 1)
                    ):
                        results_by_index[idx] = row.to_dict()

                if results_by_index:
                    log(
                        f"Resuming {method_name}: "
                        f"{len(results_by_index)} saved rows found."
                    )
        except Exception as exc:
            log(f"Could not resume previous results: {exc}")
            log("Starting a fresh evaluation for this method.")

    log(f"\nStarting {method_name}...")

    for i in range(len(validation)):
        if i in results_by_index:
            continue

        log(f"{method_name}: transaction {i + 1}/{len(validation)}")

        try:
            examples = retrieve_examples(
                query_features=X_validation,
                query_index=i,
                train=retrieval_train,
                y_train=y_train,
                preprocessor=preprocessor,
                neighbor_index=neighbor_index,
                class_aware=class_aware,
            )

            result = classify(
                X_validation.iloc[i],
                examples,
            )

            result["actual"] = int(labels[i])
            result["transaction_index"] = i

            if result["error"]:
                log(f"  Invalid model response: {result['error']}")
            else:
                actual_name = "Fraud" if labels[i] == 1 else "Legitimate"
                predicted_name = (
                    "Fraud" if result["prediction"] == 1
                    else "Legitimate"
                )

                log(
                    f"  Actual: {actual_name} | "
                    f"Predicted: {predicted_name} | "
                    f"{result['latency_seconds']:.2f}s"
                )

            results_by_index[i] = result

        except Exception as exc:
            log(f"  ERROR: {exc}")
            traceback.print_exc()

            results_by_index[i] = {
                "prediction": -1,
                "actual": int(labels[i]),
                "transaction_index": i,
                "evidence": "",
                "limitations": "",
                "latency_seconds": 0.0,
                "error": repr(exc),
            }

        # Save after each completed transaction.
        current_results = [
            results_by_index[idx]
            for idx in sorted(results_by_index)
        ]
        pd.DataFrame(current_results).to_csv(
            output_path, index=False
        )

    final_results = [
        results_by_index[idx]
        for idx in sorted(results_by_index)
    ]

    log(f"\nSaved results: {output_path}")
    evaluate(final_results, method_name)

    return final_results


# ============================================================
# MAIN
# ============================================================

def main():
    log("=" * 60)
    log("RAG FINANCIAL FRAUD DETECTION - VALIDATION 500")
    log("=" * 60)

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing training data: {TRAIN_PATH}")

    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(f"Missing validation sample: {SAMPLE_PATH}")

    log("\n[1/4] Loading datasets...")

    train = pd.read_parquet(TRAIN_PATH)
    validation = pd.read_parquet(SAMPLE_PATH)

    if "isFraud" not in validation.columns:
        raise ValueError(
            "The validation sample must contain its isFraud labels."
        )

    # Ground-truth labels come directly from the same Parquet rows.
    labels = validation["isFraud"].astype(int).to_numpy()

    log(f"Training rows available: {len(train):,}")
    log(f"Validation rows: {len(validation)}")
    log(f"Legitimate: {int((labels == 0).sum())}")
    log(f"Fraud: {int((labels == 1).sum())}")
    log(f"Fraud rate: {labels.mean() * 100:.2f}%")

    log("\n[2/4] Building retrieval index...")

    (
        retrieval_train,
        y_train,
        feature_names,
        numeric,
        categorical,
        preprocessor,
        neighbor_index,
    ) = create_retrieval_index(train)

    X_validation = prepare_validation_features(
        validation,
        feature_names,
        numeric,
        categorical,
    )

    log(f"\nChecking Ollama model: {MODEL}")
    ollama.show(MODEL)

    log("\n[3/4] Evaluating Standard RAG...")

    standard_results = run_method(
        method_name="standard_rag",
        class_aware=False,
        validation=validation,
        labels=labels,
        X_validation=X_validation,
        retrieval_train=retrieval_train,
        y_train=y_train,
        preprocessor=preprocessor,
        neighbor_index=neighbor_index,
    )

    log("\n[4/4] Evaluating Class-aware RAG...")

    class_aware_results = run_method(
        method_name="class_aware_rag",
        class_aware=True,
        validation=validation,
        labels=labels,
        X_validation=X_validation,
        retrieval_train=retrieval_train,
        y_train=y_train,
        preprocessor=preprocessor,
        neighbor_index=neighbor_index,
    )

    log("\n" + "=" * 60)
    log("VALIDATION EVALUATION COMPLETED")
    log("=" * 60)

    log(f"Standard RAG rows: {len(standard_results)}")
    log(f"Class-aware RAG rows: {len(class_aware_results)}")
    log(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log(
            "\nInterrupted. Completed predictions have been saved; "
            "rerun to resume."
        )
    except Exception as exc:
        log(f"\nFATAL ERROR: {exc}")
        traceback.print_exc()
