
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection")
GRAPH_FILE = ROOT / "data" / "processed" / "temporal_graph_k3.npz"

SPLIT_NAMES = {
    0: "train",
    1: "validation",
    2: "test",
}

graph = np.load(GRAPH_FILE)

edge_index = graph["edge_index"]
edge_type = graph["edge_type"]
times = graph["node_times"]
splits = graph["node_split"]
labels = graph["labels"]

src = edge_index[0].astype(np.int64)
dst = edge_index[1].astype(np.int64)

print("=" * 55)
print("TEMPORAL GRAPH AUDIT")
print("=" * 55)

print(f"Nodes: {len(times):,}")
print(f"Edges: {len(src):,}")

# 1. Basic integrity checks
assert edge_index.shape[0] == 2
assert len(src) == len(dst) == len(edge_type)
assert src.min() >= 0 and dst.min() >= 0
assert src.max() < len(times) and dst.max() < len(times)

print("\n[PASS] Edge indices and array dimensions are valid.")

# 2. Every edge must go strictly forward in time
assert np.all(times[src] < times[dst])

print("[PASS] Every edge goes from an earlier to a later transaction.")

# 3. A training node must never receive messages from
#    validation or test nodes.
assert np.all(splits[src] <= splits[dst])

print("[PASS] No validation/test node points into an earlier split.")

# 4. Report the split-to-split edge counts
print("\nEdge counts by source split -> target split:")

for source_split, source_name in SPLIT_NAMES.items():
    for target_split, target_name in SPLIT_NAMES.items():
        count = int(
            np.sum(
                (splits[src] == source_split)
                & (splits[dst] == target_split)
            )
        )

        if count:
            print(
                f"  {source_name:10s} -> "
                f"{target_name:10s}: {count:,}"
            )

# 5. Incoming-neighbor statistics per split
print("\nIncoming-neighbor statistics:")

in_degree = np.bincount(dst, minlength=len(times))

for split_code, split_name in SPLIT_NAMES.items():
    mask = splits == split_code
    degrees = in_degree[mask]

    print(
        f"  {split_name:10s}: "
        f"nodes={mask.sum():,}, "
        f"zero-incoming={(degrees == 0).sum():,}, "
        f"mean-incoming={degrees.mean():.2f}, "
        f"max-incoming={degrees.max()}"
    )

# 6. Fraud-label counts, for split verification only
print("\nFraud counts (labels are not used to build edges):")

for split_code, split_name in SPLIT_NAMES.items():
    mask = splits == split_code
    print(
        f"  {split_name:10s}: "
        f"fraud={int(labels[mask].sum()):,}, "
        f"total={int(mask.sum()):,}"
    )

# 7. Duplicate source-target pairs can occur because
#    two transactions may share multiple entity types.
unique_pairs = np.unique(
    np.stack([src, dst], axis=1),
    axis=0,
)

print("\nRelationship checks:")
print(f"  Unique source-target pairs: {len(unique_pairs):,}")
print(f"  Edges across all entity types: {len(src):,}")
print(
    "  Repeated pairs across entity types: "
    f"{len(src) - len(unique_pairs):,}"
)

print("\n" + "=" * 55)
print("GRAPH AUDIT COMPLETED SUCCESSFULLY")
print("=" * 55)
