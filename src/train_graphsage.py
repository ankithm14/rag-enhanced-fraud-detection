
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

OUTPUT_DIR = ROOT / "models" / "graphsage_regularized"
RESULTS_DIR = ROOT / "results" / "graphsage_regularized"

SEED = 42

BATCH_SIZE = 512
NUM_NEIGHBORS = [5, 3]
HIDDEN_CHANNELS = 64
CATEGORY_EMBED_DIM = 8
DROPOUT = 0.5

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 15
PATIENCE = 4


NUM_RELATIONS = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOAD PREPARED DATA
# ============================================================

def load_data():

    required_files = [
        GRAPH_FILE,
        FEATURE_DIR / "x_numeric.npy",
        FEATURE_DIR / "x_categorical.npy",
        FEATURE_DIR / "node_split.npy",
        FEATURE_DIR / "labels.npy",
        FEATURE_DIR / "feature_metadata.json",
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load feature arrays.
    x_numeric_np = np.load(
        FEATURE_DIR / "x_numeric.npy"
    )

    x_categorical_np = np.load(
        FEATURE_DIR / "x_categorical.npy"
    )

    node_split_np = np.load(
        FEATURE_DIR / "node_split.npy"
    )

    labels_np = np.load(
        FEATURE_DIR / "labels.npy"
    )

    with open(
        FEATURE_DIR / "feature_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        feature_metadata = json.load(file)

    # Copy arrays into CPU tensors.
    x_numeric = torch.from_numpy(
        x_numeric_np.astype(np.float32, copy=False)
    )

    x_categorical = torch.from_numpy(
        x_categorical_np.astype(np.int64, copy=False)
    )

    labels = torch.from_numpy(
        labels_np.astype(np.float32, copy=False)
    )

    node_split = torch.from_numpy(
        node_split_np.astype(np.int64, copy=False)
    )

    # Load graph arrays.
    with np.load(GRAPH_FILE) as graph:
        edge_index_np = graph["edge_index"].copy()
        edge_type_np = graph["edge_type"].copy()
        graph_ids = graph["node_ids"].copy()
        graph_labels = graph["labels"].copy()
        graph_splits = graph["node_split"].copy()

    edge_index = torch.from_numpy(
        edge_index_np.astype(np.int64, copy=False)
    )

    edge_type = torch.from_numpy(
        edge_type_np.astype(np.int64, copy=False)
    )

    num_nodes = len(labels)

    # --------------------------------------------------------
    # Integrity checks
    # --------------------------------------------------------

    assert x_numeric.shape[0] == num_nodes
    assert x_categorical.shape[0] == num_nodes
    assert len(graph_ids) == num_nodes

    assert np.array_equal(
        graph_labels,
        labels_np,
    ), "Graph and feature labels differ."

    assert np.array_equal(
        graph_splits,
        node_split_np,
    ), "Graph and feature split assignments differ."

    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] == len(edge_type)

    assert edge_index.min() >= 0
    assert edge_index.max() < num_nodes

    # All edges must point from strictly earlier transactions
    # to later transactions.
    graph_times = np.load(
        GRAPH_FILE
    )["node_times"]

    assert np.all(
        graph_times[edge_index_np[0]]
        < graph_times[edge_index_np[1]]
    ), "Temporal direction check failed."

    # The four relation IDs correspond to the entity columns
    # used when constructing the graph.
    assert edge_type.min() >= 0
    assert edge_type.max() < NUM_RELATIONS

    if x_categorical.shape[1] != 1:
        raise ValueError(
            "This initial model expects one categorical "
            "feature: ProductCD."
        )

    category_info = feature_metadata[
        "categorical_metadata"
    ]["ProductCD"]

    num_categories = category_info["num_categories"]

    observed_max = int(x_categorical.max())

    if observed_max >= num_categories:
        raise ValueError(
            "ProductCD category ID exceeds embedding vocabulary."
        )

    print("\nData loaded and validated.")
    print(f"Nodes: {num_nodes:,}")
    print(f"Edges: {edge_index.shape[1]:,}")
    print(f"Numeric inputs: {x_numeric.shape[1]}")
    print(f"Categorical inputs: {x_categorical.shape[1]}")
    print(f"ProductCD vocabulary size: {num_categories}")

    print("\nSplit counts:")

    for split_code, split_name in [
        (0, "Train"),
        (1, "Validation"),
        (2, "Test"),
    ]:
        mask = node_split == split_code

        print(
            f"{split_name:10s}: "
            f"{int(mask.sum()):,} nodes, "
            f"{int(labels[mask].sum()):,} fraud"
        )

    # Node features and labels stay on CPU.
    # The NeighborLoader transfers only sampled subgraphs.
    graph_data = Data(
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=num_nodes,
    )

    return (
        graph_data,
        x_numeric,
        x_categorical,
        labels,
        node_split,
        num_categories,
    )


# ============================================================
# RELATION-AWARE GRAPHSAGE
# ============================================================

class RelationAwareGraphSAGE(nn.Module):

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

        # One message-passing layer for each entity relation.
        # root_weight=False means the self-feature transformation
        # is applied once separately, not once per relation.
        self.conv1 = nn.ModuleList([
            SAGEConv(
                input_channels,
                hidden_channels,
                root_weight=False,
            )
            for _ in range(num_relations)
        ])

        self.self1 = nn.Linear(
            input_channels,
            hidden_channels,
        )

        self.norm1 = nn.LayerNorm(hidden_channels)

        self.conv2 = nn.ModuleList([
            SAGEConv(
                hidden_channels,
                hidden_channels,
                root_weight=False,
            )
            for _ in range(num_relations)
        ])

        self.self2 = nn.Linear(
            hidden_channels,
            hidden_channels,
        )

        self.norm2 = nn.LayerNorm(hidden_channels)

        self.classifier = nn.Linear(
            hidden_channels,
            1,
        )

    def forward(
        self,
        x_numeric,
        x_categorical,
        edge_index,
        edge_type,
    ):

        category_ids = x_categorical[:, 0]

        category_embedding = self.category_embedding(
            category_ids
        )

        x = torch.cat(
            [
                x_numeric,
                category_embedding,
            ],
            dim=1,
        )

        # First message-passing layer.
        messages1 = []

        for relation_id, conv in enumerate(self.conv1):

            relation_mask = edge_type == relation_id

            relation_edges = edge_index[
                :, relation_mask
            ]

            relation_message = conv(
                x,
                relation_edges,
            )

            messages1.append(relation_message)

        aggregated1 = torch.stack(
            messages1,
            dim=0,
        ).sum(dim=0)

        h = self.self1(x) + aggregated1

        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training,
        )

        # Second message-passing layer.
        messages2 = []

        for relation_id, conv in enumerate(self.conv2):

            relation_mask = edge_type == relation_id

            relation_edges = edge_index[
                :, relation_mask
            ]

            relation_message = conv(
                h,
                relation_edges,
            )

            messages2.append(relation_message)

        aggregated2 = torch.stack(
            messages2,
            dim=0,
        ).sum(dim=0)

        h = self.self2(h) + aggregated2

        h = self.norm2(h)
        h = F.relu(h)

        logits = self.classifier(h).squeeze(-1)

        return logits


# ============================================================
# NEIGHBOR LOADERS
# ============================================================

def create_loader(
    graph_data,
    node_split,
    split_code,
    shuffle,
):

    input_nodes = node_split == split_code

    loader = NeighborLoader(
        graph_data,
        input_nodes=input_nodes,
        num_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
    )

    return loader


# ============================================================
# TRAINING AND EVALUATION
# ============================================================

def run_epoch(
    model,
    loader,
    x_numeric,
    x_categorical,
    labels,
    optimizer=None,
    positive_weight=None,
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    all_probabilities = []
    all_targets = []
    total_loss = 0.0
    total_examples = 0

    for batch in loader:

        # The first batch.batch_size nodes are the target seeds.
        seed_count = batch.batch_size

        global_nodes = batch.n_id

        batch_numeric = x_numeric[
            global_nodes
        ].to(DEVICE, non_blocking=True)

        batch_categorical = x_categorical[
            global_nodes
        ].to(DEVICE, non_blocking=True)

        batch_edges = batch.edge_index.to(
            DEVICE,
            non_blocking=True,
        )

        batch_edge_type = batch.edge_type.to(
            DEVICE,
            non_blocking=True,
        )

        # Labels are used only for the target seeds.
        seed_nodes = global_nodes[:seed_count]

        seed_labels = labels[
            seed_nodes
        ].to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            logits = model(
                batch_numeric,
                batch_categorical,
                batch_edges,
                batch_edge_type,
            )

            # Ignore sampled neighbor nodes in the loss.
            seed_logits = logits[:seed_count]

            loss = F.binary_cross_entropy_with_logits(
                seed_logits,
                seed_labels,
                pos_weight=positive_weight,
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        probabilities = torch.sigmoid(
            seed_logits
        ).detach().cpu().numpy()

        targets = seed_labels.detach().cpu().numpy()

        all_probabilities.append(probabilities)
        all_targets.append(targets)

        total_loss += loss.item() * seed_count
        total_examples += seed_count

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probabilities)

    average_loss = total_loss / max(total_examples, 1)

    roc_auc = roc_auc_score(y_true, y_prob)

    pr_auc = average_precision_score(
        y_true,
        y_prob,
    )

    predictions = (y_prob >= 0.5).astype(np.uint8)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    metrics = {
        "loss": float(average_loss),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision_at_0_5": float(precision),
        "recall_at_0_5": float(recall),
        "f1_at_0_5": float(f1),
    }

    return metrics


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(
            "GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    (
        graph_data,
        x_numeric,
        x_categorical,
        labels,
        node_split,
        num_categories,
    ) = load_data()

    train_loader = create_loader(
        graph_data,
        node_split,
        split_code=0,
        shuffle=True,
    )

    validation_loader = create_loader(
        graph_data,
        node_split,
        split_code=1,
        shuffle=False,
    )

    model = RelationAwareGraphSAGE(
        numeric_channels=x_numeric.shape[1],
        num_categories=num_categories,
        category_embedding_dim=CATEGORY_EMBED_DIM,
        hidden_channels=HIDDEN_CHANNELS,
        dropout=DROPOUT,
        num_relations=NUM_RELATIONS,
    ).to(DEVICE)

    train_mask = node_split == 0

    positive_count = int(
        labels[train_mask].sum().item()
    )

    negative_count = int(
        train_mask.sum().item()
    ) - positive_count

    positive_weight = torch.tensor(
        negative_count / positive_count,
        dtype=torch.float32,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("\nModel configuration:")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Sampled neighbors: {NUM_NEIGHBORS}")
    print(f"Hidden channels: {HIDDEN_CHANNELS}")
    print(f"Positive class weight: {positive_weight.item():.2f}")

    best_validation_pr_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        OUTPUT_DIR / "best_graphsage.pt"
    )

    for epoch in range(1, MAX_EPOCHS + 1):

        print(f"\n{'=' * 55}")
        print(f"Epoch {epoch}/{MAX_EPOCHS}")
        print("=" * 55)

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            x_numeric=x_numeric,
            x_categorical=x_categorical,
            labels=labels,
            optimizer=optimizer,
            positive_weight=positive_weight,
        )

        validation_metrics = run_epoch(
            model=model,
            loader=validation_loader,
            x_numeric=x_numeric,
            x_categorical=x_categorical,
            labels=labels,
        )

        print(
            "Train: "
            f"loss={train_metrics['loss']:.4f}, "
            f"ROC-AUC={train_metrics['roc_auc']:.4f}, "
            f"PR-AUC={train_metrics['pr_auc']:.4f}"
        )

        print(
            "Validation: "
            f"loss={validation_metrics['loss']:.4f}, "
            f"ROC-AUC={validation_metrics['roc_auc']:.4f}, "
            f"PR-AUC={validation_metrics['pr_auc']:.4f}, "
            f"F1@0.5={validation_metrics['f1_at_0_5']:.4f}"
        )

        history.append({
            "epoch": epoch,
            **{
                f"train_{key}": value
                for key, value in train_metrics.items()
            },
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        })

        current_pr_auc = validation_metrics["pr_auc"]

        if current_pr_auc > best_validation_pr_auc:

            best_validation_pr_auc = current_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_pr_auc": current_pr_auc,
                    "config": {
                        "batch_size": BATCH_SIZE,
                        "num_neighbors": NUM_NEIGHBORS,
                        "hidden_channels": HIDDEN_CHANNELS,
                        "category_embedding_dim": CATEGORY_EMBED_DIM,
                        "dropout": DROPOUT,
                        "num_relations": NUM_RELATIONS,
                    },
                },
                checkpoint_path,
            )

            print("Best checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    history_df = pd.DataFrame(history)

    history_path = (
        RESULTS_DIR / "training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False,
    )

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best epoch: {best_epoch}")
    print(
        f"Best validation PR-AUC: "
        f"{best_validation_pr_auc:.4f}"
    )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")

    print(
        "\nThe test set has NOT been evaluated. "
        "We will evaluate it only after choosing the model "
        "using validation performance."
    )


if __name__ == "__main__":
    main()
