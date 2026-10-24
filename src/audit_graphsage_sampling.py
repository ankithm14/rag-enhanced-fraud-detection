
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

ROOT = Path(r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection")

PROCESSED = ROOT / "data" / "processed"
GRAPH_FILE = PROCESSED / "temporal_graph_k3.npz"
FEATURE_DIR = PROCESSED / "graph_features"

BATCH_SIZE = 128
NUM_NEIGHBORS = [5, 3]


def main():
    print("Loading graph...")

    with np.load(GRAPH_FILE) as graph:
        edge_index = graph["edge_index"].copy()
        edge_type = graph["edge_type"].copy()
        node_times = graph["node_times"].copy()
        graph_splits = graph["node_split"].copy()

    feature_splits = np.load(
        FEATURE_DIR / "node_split.npy"
    )

    assert np.array_equal(
        graph_splits, feature_splits
    ), "Graph and feature split assignments differ."

    num_nodes = len(node_times)

    # Check original graph edge direction.
    source = edge_index[0]
    target = edge_index[1]

    assert np.all(
        node_times[source] < node_times[target]
    ), "Found an edge that is not strictly historical."

    print(f"Nodes: {num_nodes:,}")
    print(f"Edges: {edge_index.shape[1]:,}")
    print("Original graph temporal direction: PASS")

    graph_data = Data(
        edge_index=torch.from_numpy(
            edge_index.astype(np.int64, copy=False)
        ),
        edge_type=torch.from_numpy(
            edge_type.astype(np.int64, copy=False)
        ),
        num_nodes=num_nodes,
    )

    # Audit sampled incoming neighborhoods for validation
    # and test seed nodes.
    for split_code, split_name in [
        (1, "Validation"),
        (2, "Test"),
    ]:
        print(f"\nAuditing {split_name} neighborhoods...")

        seed_nodes = torch.from_numpy(
            np.flatnonzero(graph_splits == split_code)
        )

        loader = NeighborLoader(
            graph_data,
            input_nodes=seed_nodes,
            num_neighbors=NUM_NEIGHBORS,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        checked_seeds = 0
        checked_edges = 0
        bad_edges = 0
        cross_split_edges = 0

        for batch in loader:
            global_nodes = batch.n_id.cpu().numpy()
            local_edges = batch.edge_index.cpu().numpy()

            # Every sampled edge must still point forward in time.
            sampled_source = global_nodes[local_edges[0]]
            sampled_target = global_nodes[local_edges[1]]

            invalid_time = (
                node_times[sampled_source]
                >= node_times[sampled_target]
            )

            bad_edges += int(invalid_time.sum())
            checked_edges += len(sampled_source)

            # For validation/test seeds, incoming neighbors should
            # be from earlier transactions. Record split transitions.
            source_splits = graph_splits[sampled_source]
            target_splits = graph_splits[sampled_target]

            cross_split_edges += int(
                (source_splits != target_splits).sum()
            )

            checked_seeds += batch.batch_size

        print(f"Seed nodes checked: {checked_seeds:,}")
        print(f"Sampled edges checked: {checked_edges:,}")
        print(f"Edges violating time order: {bad_edges:,}")
        print(
            "Edges crossing split boundaries "
            f"(not automatically leakage): {cross_split_edges:,}"
        )

        if bad_edges:
            raise AssertionError(
                f"{split_name}: sampled graph contains "
                "non-historical edges."
            )

        print(f"{split_name} temporal edge check: PASS")

    print("\nAudit completed.")
    print(
        "Note: this checks edge chronology, not every detail "
        "of message-passing direction or feature availability."
    )


if __name__ == "__main__":
    main()
