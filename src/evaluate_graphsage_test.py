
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
METRICS_PATH = RESULTS_DIR / "test_metrics.json"
PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"

BATCH_SIZE = 512
NUM_NEIGHBORS = [5, 3]
HIDDEN_CHANNELS = 64
CATEGORY_EMBED_DIM = 8
DROPOUT = 0.3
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
# MODEL — SAME ARCHITECTURE AS TRAINING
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
            num_embeddings=num_categories,
            embedding_dim=category_embedding_dim,
            padding_idx=0,
        )

        input_channels = (
            numeric_channels + category_embedding_dim
        )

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
        category_ids = x_categorical[:, 0]
        category_embedding = self.category_embedding(category_ids)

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
# LOAD AND VALIDATE DATA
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
            raise FileNotFoundError(f"Required file missing: {path}")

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
        raise ValueError("Graph node count does not match feature count.")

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
# TEST EVALUATION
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

    test_mask = node_split == 2
    test_indices = torch.where(test_mask)[0]

    if len(test_indices) == 0:
        raise ValueError("No test transactions found.")

    test_loader = NeighborLoader(
        graph_data,
        input_nodes=test_mask,
        num_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    probabilities_all = []
    targets_all = []
    ids_all = []

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(
        "Best validation PR-AUC: "
        f"{checkpoint['validation_pr_auc']:.4f}"
    )
    print(f"Test transactions: {len(test_indices):,}")

    with torch.inference_mode():
        for batch_number, batch in enumerate(test_loader, start=1):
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
            targets = labels[seed_nodes].numpy()

            probabilities_all.append(probabilities)
            targets_all.append(targets)
            ids_all.append(graph_ids[seed_nodes])

            if batch_number % 25 == 0:
                print(
                    f"Processed test batches: {batch_number}"
                )

    y_prob = np.concatenate(probabilities_all)
    y_true = np.concatenate(targets_all)
    transaction_ids = np.concatenate(ids_all)

    if len(y_true) != len(test_indices):
        raise RuntimeError(
            "Prediction count does not match test transaction count."
        )

    if len(np.unique(transaction_ids)) != len(transaction_ids):
        raise RuntimeError("Duplicate transaction IDs in predictions.")

    predictions = (y_prob >= 0.5).astype(np.uint8)

    metrics = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_pr_auc": float(
            checkpoint["validation_pr_auc"]
        ),
        "test_transactions": int(len(y_true)),
        "test_fraud_count": int(y_true.sum()),
        "test_fraud_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "threshold": 0.5,
        "precision_at_0_5": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_at_0_5": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
    }

    prediction_frame = pd.DataFrame({
        "TransactionID": transaction_ids,
        "actual_isFraud": y_true.astype(np.uint8),
        "fraud_probability": y_prob,
        "predicted_isFraud_at_0_5": predictions,
    })

    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n" + "=" * 55)
    print("TEST EVALUATION RESULTS")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nMetrics saved to: {METRICS_PATH}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
