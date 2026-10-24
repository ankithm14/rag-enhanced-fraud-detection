
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"
)

PROCESSED = ROOT / "data" / "processed"
FEATURE_DIR = PROCESSED / "graph_features"
GRAPH_FILE = PROCESSED / "temporal_graph_k3.npz"

MODEL_DIR = ROOT / "models" / "graphsage_relation_weighted"
CHECKPOINT_PATH = MODEL_DIR / "best_graphsage.pt"

RESULTS_DIR = ROOT / "results" / "graphsage_relation_weighted"
PREDICTIONS_PATH = RESULTS_DIR / "validation_predictions.csv"
THRESHOLDS_PATH = RESULTS_DIR / "validation_threshold_search.csv"
SUMMARY_PATH = RESULTS_DIR / "validation_threshold_summary.json"

BATCH_SIZE = 512
NUM_NEIGHBORS = [5, 3]
NUM_RELATIONS = 4
RELATION_NAMES = ["card1", "card2", "addr1", "DeviceInfo"]

SEED = 42
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# SAME MODEL ARCHITECTURE AS TRAINING
# ============================================================

class RelationWeightedGraphSAGE(nn.Module):

    def __init__(
        self,
        numeric_channels,
        num_categories,
        category_embedding_dim=8,
        hidden_channels=64,
        dropout=0.3,
        num_relations=4,
    ):
        super().__init__()

        self.dropout = dropout
        self.num_relations = num_relations

        self.category_embedding = nn.Embedding(
            num_categories,
            category_embedding_dim,
            padding_idx=0,
        )

        input_channels = numeric_channels + category_embedding_dim

        self.conv1 = nn.ModuleList([
            SAGEConv(
                input_channels,
                hidden_channels,
                root_weight=False,
            )
            for _ in range(num_relations)
        ])

        self.self1 = nn.Linear(input_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        self.conv2 = nn.ModuleList([
            SAGEConv(
                hidden_channels,
                hidden_channels,
                root_weight=False,
            )
            for _ in range(num_relations)
        ])

        self.self2 = nn.Linear(hidden_channels, hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        self.relation_logits1 = nn.Parameter(
            torch.zeros(num_relations)
        )
        self.relation_logits2 = nn.Parameter(
            torch.zeros(num_relations)
        )

        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(
        self,
        x_numeric,
        x_categorical,
        edge_index,
        edge_type,
    ):
        category_embedding = self.category_embedding(
            x_categorical[:, 0]
        )

        x = torch.cat(
            [x_numeric, category_embedding],
            dim=1,
        )

        messages1 = []

        for relation_id, conv in enumerate(self.conv1):
            relation_edges = edge_index[
                :, edge_type == relation_id
            ]
            messages1.append(conv(x, relation_edges))

        weights1 = torch.softmax(self.relation_logits1, dim=0)

        aggregated1 = sum(
            weights1[i] * messages1[i]
            for i in range(self.num_relations)
        )

        h = F.relu(self.norm1(self.self1(x) + aggregated1))
        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training,
        )

        messages2 = []

        for relation_id, conv in enumerate(self.conv2):
            relation_edges = edge_index[
                :, edge_type == relation_id
            ]
            messages2.append(conv(h, relation_edges))

        weights2 = torch.softmax(self.relation_logits2, dim=0)

        aggregated2 = sum(
            weights2[i] * messages2[i]
            for i in range(self.num_relations)
        )

        h = F.relu(self.norm2(self.self2(h) + aggregated2))

        return self.classifier(h).squeeze(-1)


# ============================================================
# LOAD DATA AND VERIFY ALIGNMENT
# ============================================================

def load_data():
    required_files = [
        GRAPH_FILE,
        FEATURE_DIR / "x_numeric.npy",
        FEATURE_DIR / "x_categorical.npy",
        FEATURE_DIR / "node_split.npy",
        FEATURE_DIR / "labels.npy",
        FEATURE_DIR / "feature_metadata.json",
        CHECKPOINT_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    x_numeric = torch.from_numpy(
        np.load(FEATURE_DIR / "x_numeric.npy").astype(
            np.float32, copy=False
        )
    )

    x_categorical = torch.from_numpy(
        np.load(FEATURE_DIR / "x_categorical.npy").astype(
            np.int64, copy=False
        )
    )

    node_split_np = np.load(FEATURE_DIR / "node_split.npy")
    labels_np = np.load(FEATURE_DIR / "labels.npy")

    node_split = torch.from_numpy(
        node_split_np.astype(np.int64, copy=False)
    )

    labels = torch.from_numpy(
        labels_np.astype(np.float32, copy=False)
    )

    with open(
        FEATURE_DIR / "feature_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    with np.load(GRAPH_FILE) as graph:
        edge_index_np = graph["edge_index"].copy()
        edge_type_np = graph["edge_type"].copy()
        graph_ids = graph["node_ids"].copy()
        graph_labels = graph["labels"].copy()
        graph_splits = graph["node_split"].copy()
        graph_times = graph["node_times"].copy()

    if not np.array_equal(graph_labels, labels_np):
        raise ValueError("Graph labels do not match feature labels.")

    if not np.array_equal(graph_splits, node_split_np):
        raise ValueError("Graph split assignments do not match.")

    if len(graph_ids) != len(labels):
        raise ValueError("Graph node count does not match features.")

    if not np.all(
        graph_times[edge_index_np[0]]
        < graph_times[edge_index_np[1]]
    ):
        raise ValueError("Temporal edge direction check failed.")

    if edge_index_np.shape[1] != len(edge_type_np):
        raise ValueError("Edge index/type counts do not match.")

    num_categories = metadata[
        "categorical_metadata"
    ]["ProductCD"]["num_categories"]

    if int(x_categorical.max()) >= num_categories:
        raise ValueError("Category ID exceeds embedding vocabulary.")

    graph_data = Data(
        edge_index=torch.from_numpy(
            edge_index_np.astype(np.int64, copy=False)
        ),
        edge_type=torch.from_numpy(
            edge_type_np.astype(np.int64, copy=False)
        ),
        num_nodes=len(labels),
    )

    return (
        graph_data,
        x_numeric,
        x_categorical,
        labels,
        node_split,
        num_categories,
        graph_ids,
    )


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

def main():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    (
        graph_data,
        x_numeric,
        x_categorical,
        labels,
        node_split,
        num_categories,
        graph_ids,
    ) = load_data()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    config = checkpoint["config"]

    if config["num_neighbors"] != NUM_NEIGHBORS:
        raise ValueError("Checkpoint neighbor configuration mismatch.")

    if config["num_relations"] != NUM_RELATIONS:
        raise ValueError("Checkpoint relation count mismatch.")

    model = RelationWeightedGraphSAGE(
        numeric_channels=x_numeric.shape[1],
        num_categories=num_categories,
        category_embedding_dim=config["category_embedding_dim"],
        hidden_channels=config["hidden_channels"],
        dropout=config["dropout"],
        num_relations=config["num_relations"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    validation_mask = node_split == 1

    validation_loader = NeighborLoader(
        graph_data,
        input_nodes=validation_mask,
        num_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities = []
    all_targets = []
    all_ids = []

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(
        "Validation PR-AUC recorded at training: "
        f"{checkpoint['validation_pr_auc']:.6f}"
    )
    print(f"Validation transactions: {int(validation_mask.sum()):,}")

    with torch.inference_mode():
        for batch_number, batch in enumerate(
            validation_loader, start=1
        ):
            seed_count = batch.batch_size
            global_nodes = batch.n_id

            batch_numeric = x_numeric[global_nodes].to(DEVICE)
            batch_categorical = x_categorical[global_nodes].to(DEVICE)
            batch_edges = batch.edge_index.to(DEVICE)
            batch_edge_type = batch.edge_type.to(DEVICE)

            logits = model(
                batch_numeric,
                batch_categorical,
                batch_edges,
                batch_edge_type,
            )

            probabilities = torch.sigmoid(
                logits[:seed_count]
            ).cpu().numpy()

            seed_nodes = global_nodes[:seed_count].cpu().numpy()

            all_probabilities.append(probabilities)
            all_targets.append(labels[seed_nodes].numpy())
            all_ids.append(graph_ids[seed_nodes])

            if batch_number % 25 == 0:
                print(f"Processed validation batches: {batch_number}")

    y_prob = np.concatenate(all_probabilities)
    y_true = np.concatenate(all_targets)
    transaction_ids = np.concatenate(all_ids)

    if len(y_true) != int(validation_mask.sum()):
        raise RuntimeError("Validation prediction count mismatch.")

    if len(np.unique(transaction_ids)) != len(transaction_ids):
        raise RuntimeError("Duplicate transaction IDs found.")

    # Rank-based metrics do not depend on the classification threshold.
    validation_roc_auc = roc_auc_score(y_true, y_prob)
    validation_pr_auc = average_precision_score(y_true, y_prob)

    # Include thresholds from 0.01 to 0.99 plus the default 0.5.
    thresholds = np.unique(
        np.concatenate([
            np.arange(0.01, 1.00, 0.01),
            np.array([0.5]),
        ])
    )

    rows = []

    for threshold in thresholds:
        predictions = (y_prob >= threshold).astype(np.uint8)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        rows.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "predicted_fraud_count": int(predictions.sum()),
        })

    threshold_frame = pd.DataFrame(rows)

    # Choose the threshold by validation F1 only.
    best_row = threshold_frame.loc[
        threshold_frame["f1"].idxmax()
    ]

    prediction_frame = pd.DataFrame({
        "TransactionID": transaction_ids,
        "actual_isFraud": y_true.astype(np.uint8),
        "fraud_probability": y_prob,
    })

    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)
    threshold_frame.to_csv(THRESHOLDS_PATH, index=False)

    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_transactions": int(len(y_true)),
        "validation_fraud_count": int(y_true.sum()),
        "validation_fraud_rate": float(y_true.mean()),
        "validation_roc_auc": float(validation_roc_auc),
        "validation_pr_auc": float(validation_pr_auc),
        "threshold_selection_metric": "F1",
        "threshold_selection_split": "validation",
        "threshold_search_min": float(thresholds.min()),
        "threshold_search_max": float(thresholds.max()),
        "threshold_search_step": 0.01,
        "best_threshold": float(best_row["threshold"]),
        "best_validation_precision": float(best_row["precision"]),
        "best_validation_recall": float(best_row["recall"]),
        "best_validation_f1": float(best_row["f1"]),
        "predicted_fraud_count_at_best_threshold": int(
            best_row["predicted_fraud_count"]
        ),
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 55)
    print("VALIDATION THRESHOLD RESULTS")
    print("=" * 55)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nPredictions saved to: {PREDICTIONS_PATH}")
    print(f"Threshold search saved to: {THRESHOLDS_PATH}")
    print(f"Summary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
