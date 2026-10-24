
from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection")
PROCESSED = ROOT / "data" / "processed"

SPLIT_FILES = {
    "train": PROCESSED / "train.parquet",
    "validation": PROCESSED / "validation.parquet",
    "test": PROCESSED / "test.parquet",
}

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo",
]

TIME_COLUMN = "TransactionDT"
ID_COLUMN = "TransactionID"
TARGET_COLUMN = "isFraud"

# Start small; we can increase this after checking graph size.
K_PREVIOUS = 3

OUTPUT_FILE = PROCESSED / "temporal_graph_k3.npz"
METADATA_FILE = PROCESSED / "temporal_graph_k3_metadata.json"


# --------------------------------------------------
# Load chronological splits
# --------------------------------------------------

def load_splits():
    frames = []

    for split_name, file_path in SPLIT_FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing split file: {file_path}"
            )

        df = pd.read_parquet(file_path)

        required = [
            ID_COLUMN,
            TIME_COLUMN,
            TARGET_COLUMN,
            *ENTITY_COLUMNS,
        ]

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(
                f"{file_path.name} is missing columns: {missing}"
            )

        df = df[required].copy()
        df["_split"] = split_name
        frames.append(df)

        print(
            f"Loaded {split_name}: {len(df):,} transactions"
        )

    combined = pd.concat(frames, ignore_index=True)

    if combined[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate TransactionID found across splits.")

    if combined[TIME_COLUMN].isna().any():
        raise ValueError("Missing transaction timestamps found.")

    # Verify that the splits are chronologically separated.
    split_ranges = {}

    for split_name in SPLIT_FILES:
        part = combined.loc[combined["_split"] == split_name]

        split_ranges[split_name] = {
            "min_time": int(part[TIME_COLUMN].min()),
            "max_time": int(part[TIME_COLUMN].max()),
            "rows": int(len(part)),
        }

    if not (
        split_ranges["train"]["max_time"]
        < split_ranges["validation"]["min_time"]
        and split_ranges["validation"]["max_time"]
        < split_ranges["test"]["min_time"]
    ):
        raise ValueError(
            "The splits are not strictly chronological. "
            "Review the split boundaries before building the graph."
        )

    # Stable ordering: ties are ordered by TransactionID,
    # but tied timestamps are never treated as prior history.
    combined = combined.sort_values(
        [TIME_COLUMN, ID_COLUMN],
        kind="mergesort",
    ).reset_index(drop=True)

    combined["_node_id"] = np.arange(
        len(combined), dtype=np.int32
    )

    return combined, split_ranges


# --------------------------------------------------
# Build directed temporal edges
# --------------------------------------------------

def build_edges(df):
    all_times = df[TIME_COLUMN].to_numpy(dtype=np.int64)

    source_parts = []
    target_parts = []
    relation_parts = []

    relation_counts = {}

    for relation_id, column in enumerate(ENTITY_COLUMNS):
        print(f"\nBuilding edges for {column}...")

        edge_count = 0

        # Missing entity values do not create relationships.
        grouped = df.groupby(
            column,
            sort=False,
            dropna=True,
        ).indices

        for positions in grouped.values():
            positions = np.asarray(positions, dtype=np.int64)

            if len(positions) < 2:
                continue

            entity_times = all_times[positions]

            # For each transaction, locate the first position
            # with its timestamp. Only rows before this position
            # have strictly earlier timestamps.
            left = np.searchsorted(
                entity_times,
                entity_times,
                side="left",
            )

            for lag in range(1, K_PREVIOUS + 1):
                previous_local = left - lag
                valid = previous_local >= 0

                if not valid.any():
                    continue

                # Directed edge: historical transaction -> current.
                sources = positions[previous_local[valid]]
                targets = positions[valid]

                # Defensive check: no equal-time or future edges.
                assert np.all(
                    all_times[sources] < all_times[targets]
                ), f"Temporal leakage detected for {column}"

                source_parts.append(sources.astype(np.int32))
                target_parts.append(targets.astype(np.int32))

                relation_parts.append(
                    np.full(
                        len(sources),
                        relation_id,
                        dtype=np.uint8,
                    )
                )

                edge_count += len(sources)

        relation_counts[column] = int(edge_count)

        print(f"  Directed edges: {edge_count:,}")

    if source_parts:
        sources = np.concatenate(source_parts)
        targets = np.concatenate(target_parts)
        relation_types = np.concatenate(relation_parts)
    else:
        sources = np.array([], dtype=np.int32)
        targets = np.array([], dtype=np.int32)
        relation_types = np.array([], dtype=np.uint8)

    edge_index = np.stack([sources, targets], axis=0)

    # Final global check.
    assert np.all(all_times[sources] < all_times[targets])

    return edge_index, relation_types, relation_counts


# --------------------------------------------------
# Save graph and validation metadata
# --------------------------------------------------

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    df, split_ranges = load_splits()

    print(f"\nTotal transaction nodes: {len(df):,}")
    print(f"Previous transactions per entity: {K_PREVIOUS}")

    edge_index, edge_type, relation_counts = build_edges(df)

    node_split_map = {
        "train": 0,
        "validation": 1,
        "test": 2,
    }

    node_split = (
        df["_split"]
        .map(node_split_map)
        .to_numpy(dtype=np.uint8)
    )

    # Labels are stored separately from graph edges/features.
    # They must only be used as supervised targets during training.
    labels = df[TARGET_COLUMN].to_numpy(dtype=np.uint8)

    node_times = df[TIME_COLUMN].to_numpy(dtype=np.int64)
    node_ids = df[ID_COLUMN].to_numpy(dtype=np.int64)

    incoming_degree = np.bincount(
        edge_index[1],
        minlength=len(df),
    )

    np.savez_compressed(
        OUTPUT_FILE,
        edge_index=edge_index,
        edge_type=edge_type,
        node_ids=node_ids,
        node_times=node_times,
        node_split=node_split,
        labels=labels,
    )

    metadata = {
        "description": (
            "Directed temporal transaction graph. "
            "Edges point from strictly earlier transactions "
            "to later transactions sharing an entity."
        ),
        "k_previous": K_PREVIOUS,
        "entity_columns": ENTITY_COLUMNS,
        "relation_id_mapping": {
            column: i
            for i, column in enumerate(ENTITY_COLUMNS)
        },
        "node_count": int(len(df)),
        "edge_count": int(edge_index.shape[1]),
        "edge_counts_by_relation": relation_counts,
        "nodes_by_split": {
            name: int((node_split == code).sum())
            for name, code in node_split_map.items()
        },
        "fraud_counts_by_split": {
            name: int(
                labels[node_split == code].sum()
            )
            for name, code in node_split_map.items()
        },
        "nodes_with_no_incoming_edges": int(
            (incoming_degree == 0).sum()
        ),
        "split_time_ranges": split_ranges,
        "temporal_validation": (
            "Every edge was checked to ensure source time "
            "is strictly less than target time."
        ),
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n" + "=" * 50)
    print("TEMPORAL GRAPH BUILD COMPLETED")
    print("=" * 50)
    print(f"Nodes: {len(df):,}")
    print(f"Directed edges: {edge_index.shape[1]:,}")
    print(
        "Nodes with no incoming edges: "
        f"{metadata['nodes_with_no_incoming_edges']:,}"
    )
    print(f"Graph saved to: {OUTPUT_FILE}")
    print(f"Metadata saved to: {METADATA_FILE}")


if __name__ == "__main__":
    main()
