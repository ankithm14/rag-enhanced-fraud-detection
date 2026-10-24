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

ROOT = Path(r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection")

PROCESSED = ROOT / "data" / "processed"
FEATURE_DIR = PROCESSED / "graph_features"
GRAPH_FILE = PROCESSED / "temporal_graph_k3.npz"

OUTPUT_DIR = ROOT / "models" / "graphsage_relation_weighted"
RESULTS_DIR = ROOT / "results" / "graphsage_relation_weighted"

SEED = 42

BATCH_SIZE = 512
NUM_NEIGHBORS = [5, 3]
HIDDEN_CHANNELS = 64
CATEGORY_EMBED_DIM = 8
DROPOUT = 0.3

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.00001
MAX_EPOCHS = 10
PATIENCE = 3

NUM_RELATIONS = 4
RELATION_NAMES = ["card1", "card2", "addr1", "DeviceInfo"]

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

    x_numeric_np = np.load(FEATURE_DIR / "x_numeric.npy")
    x_categorical_np = np.load(
        FEATURE_DIR / "x_categorical.npy"
    )
    node_split_np = np.load(FEATURE_DIR / "node_split.npy")
    labels_np = np.load(FEATURE_DIR / "labels.npy")

    with open(
        FEATURE_DIR / "feature_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        feature_metadata = json.load(file)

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

    with np.load(GRAPH_FILE) as graph:
        edge_index_np = graph["edge_index"].copy()
        edge_type_np = graph["edge_type"].copy()
        graph_ids = graph["node_ids"].copy()
        graph_labels = graph["labels"].copy()
        graph_splits = graph["node_split"].copy()
        graph_times = graph["node_times"].copy()

    edge_index = torch.from_numpy(
        edge_index_np.astype(np.int64, copy=False)
    )
    edge_type = torch.from_numpy(
        edge_type_np.astype(np.int64, copy=False)
    )

    num_nodes = len(labels)

    # Integrity checks
    assert x_numeric.shape[0] == num_nodes
    assert x_categorical.shape[0] == num_nodes
    assert len(graph_ids) == num_nodes

    assert np.array_equal(
        graph_labels, labels_np
    ), "Graph and feature labels differ."

    assert np.array_equal(
        graph_splits, node_split_np
    ), "Graph and feature split assignments differ."

    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] == len(edge_type)

    assert edge_index.min().item() >= 0
    assert edge_index.max().item() < num_nodes

    # All graph edges must point strictly forward in time.
    assert np.all(
        graph_times[edge_index_np[0]]
        < graph_times[edge_index_np[1]]
    ), "Temporal direction check failed."

    assert edge_type.min().item() >= 0
    assert edge_type.max().item() < NUM_RELATIONS

    if x_categorical.shape[1] != 1:
        raise ValueError(
            "Expected one categorical feature: ProductCD."
        )

    category_info = feature_metadata[
        "categorical_metadata"
    ]["ProductCD"]

    num_categories = category_info["num_categories"]

    if int(x_categorical.max().item()) >= num_categories:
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
        graph_times,
    )


# ============================================================
# RELATION-WEIGHTED GRAPHSAGE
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

        self.self1 = nn.Linear(
            input_channels, hidden_channels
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
            hidden_channels, hidden_channels
        )
        self.norm2 = nn.LayerNorm(hidden_channels)

        # Trainable relation weights for each layer.
        self.relation_logits1 = nn.Parameter(
            torch.zeros(num_relations)
        )
        self.relation_logits2 = nn.Parameter(
            torch.zeros(num_relations)
        )

        self.classifier = nn.Linear(
            hidden_channels, 1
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
            [x_numeric, category_embedding],
            dim=1,
        )

        # First message-passing layer.
        messages1 = []

        for relation_id, conv in enumerate(self.conv1):
            relation_mask = edge_type == relation_id
            relation_edges = edge_index[:, relation_mask]

            relation_message = conv(x, relation_edges)
            messages1.append(relation_message)

        relation_weights1 = torch.softmax(
            self.relation_logits1, dim=0
        )

        aggregated1 = sum(
            relation_weights1[i] * messages1[i]
            for i in range(self.num_relations)
        )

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
            relation_edges = edge_index[:, relation_mask]

            relation_message = conv(h, relation_edges)
            messages2.append(relation_message)

        relation_weights2 = torch.softmax(
            self.relation_logits2, dim=0
        )

        aggregated2 = sum(
            relation_weights2[i] * messages2[i]
            for i in range(self.num_relations)
        )

        h = self.self2(h) + aggregated2
        h = self.norm2(h)
        h = F.relu(h)

        return self.classifier(h).squeeze(-1)


# ============================================================
# NEIGHBOR LOADERS
# ============================================================

def create_loader(
    graph_data,
    node_split,
    split_code,
    shuffle,
):
    return NeighborLoader(
        graph_data,
        input_nodes=(node_split == split_code),
        num_neighbors=NUM_NEIGHBORS,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
    )


# ============================================================
# TRAINING, EVALUATION, AND SAMPLING DIAGNOSTIC
# ============================================================

def run_epoch(
    model,
    loader,
    x_numeric,
    x_categorical,
    labels,
    optimizer=None,
    positive_weight=None,
    diagnostic_times=None,
    run_sampling_diagnostic=False,
):
    training = optimizer is not None

    model.train() if training else model.eval()

    all_probabilities = []
    all_targets = []

    total_loss = 0.0
    total_examples = 0
    diagnostic_done = False

    for batch in loader:
        seed_count = batch.batch_size
        global_nodes = batch.n_id

        batch_numeric = x_numeric[
            global_nodes
        ].to(DEVICE, non_blocking=True)

        batch_categorical = x_categorical[
            global_nodes
        ].to(DEVICE, non_blocking=True)

        # Keep local edges on CPU temporarily for the diagnostic.
        batch_edges_cpu = batch.edge_index
        batch_edge_type_cpu = batch.edge_type

        # One-time diagnostic on the first validation batch.
        if (
            run_sampling_diagnostic
            and not diagnostic_done
        ):
            global_nodes_cpu = global_nodes.cpu()
            local_edges_cpu = batch_edges_cpu.cpu()

            global_source = global_nodes_cpu[
                local_edges_cpu[0]
            ].numpy()

            global_target = global_nodes_cpu[
                local_edges_cpu[1]
            ].numpy()

            source_times = diagnostic_times[global_source]
            target_times = diagnostic_times[global_target]

            chronological = bool(
                np.all(source_times < target_times)
            )

            print("\n--- Validation sampling diagnostic ---")
            print(f"Seed nodes: {seed_count:,}")
            print(f"Sampled nodes: {len(global_nodes_cpu):,}")
            print(f"Sampled edges: {local_edges_cpu.shape[1]:,}")
            print(
                "Edges pointing strictly forward in time:",
                chronological,
            )
            print(
                "Edges violating chronology:",
                int(np.sum(source_times >= target_times)),
            )
            print("--- End diagnostic ---\n")

            if not chronological:
                raise AssertionError(
                    "Sampled validation graph contains "
                    "an edge that violates time order."
                )

            diagnostic_done = True

        batch_edges = batch_edges_cpu.to(
            DEVICE, non_blocking=True
        )

        batch_edge_type = batch_edge_type_cpu.to(
            DEVICE, non_blocking=True
        )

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

            # Loss is calculated only on seed nodes.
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
    pr_auc = average_precision_score(y_true, y_prob)

    predictions = (y_prob >= 0.5).astype(np.uint8)

    return {
        "loss": float(average_loss),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision_at_0_5": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall_at_0_5": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1_at_0_5": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
    }


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
        graph_times,
    ) = load_data()

    train_loader = create_loader(
        graph_data, node_split, split_code=0, shuffle=True
    )

    validation_loader = create_loader(
        graph_data, node_split, split_code=1, shuffle=False
    )

    model = RelationWeightedGraphSAGE(
        numeric_channels=x_numeric.shape[1],
        num_categories=num_categories,
        category_embedding_dim=CATEGORY_EMBED_DIM,
        hidden_channels=HIDDEN_CHANNELS,
        dropout=DROPOUT,
        num_relations=NUM_RELATIONS,
    ).to(DEVICE)

    train_mask = node_split == 0

    positive_count = int(labels[train_mask].sum().item())
    negative_count = int(train_mask.sum().item()) - positive_count

    if positive_count == 0:
        raise ValueError("No positive examples in training split.")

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
    print(f"Dropout: {DROPOUT}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Positive class weight: {positive_weight.item():.2f}")
    print("Relation aggregation: learnable softmax weights")

    best_validation_pr_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = OUTPUT_DIR / "best_graphsage.pt"
    history_path = RESULTS_DIR / "training_history.csv"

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
            diagnostic_times=graph_times,
            run_sampling_diagnostic=(epoch == 1),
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
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "num_relations": NUM_RELATIONS,
                        "relation_weighting": (
                            "learnable_softmax_per_layer"
                        ),
                    },
                    "relation_weights_layer1": torch.softmax(
                        model.relation_logits1.detach(), dim=0
                    ).cpu().tolist(),
                    "relation_weights_layer2": torch.softmax(
                        model.relation_logits2.detach(), dim=0
                    ).cpu().tolist(),
                },
                checkpoint_path,
            )

            print("Best checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_validation_pr_auc:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")

    print("\nLearned relation weights at the best epoch:")

    for relation_name, weight1, weight2 in zip(
        RELATION_NAMES,
        checkpoint["relation_weights_layer1"],
        checkpoint["relation_weights_layer2"],
    ):
        print(
            f"{relation_name:12s} "
            f"layer 1={weight1:.4f}, "
            f"layer 2={weight2:.4f}"
        )

    print(
        "\nThe test set has NOT been evaluated. "
        "Model selection uses validation PR-AUC only."
    )


if __name__ == "__main__":
    main()
