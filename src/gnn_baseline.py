import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv


# ============================================================
# CONFIG
# ============================================================

SEED = 42

PROJECT_ROOT = r"D:\M.Tech (1st Sem)\LLM_Financial_Fraud_Detection"

TRAIN_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "train.parquet"
)
VAL_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "validation.parquet"
)
TEST_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "test.parquet"
)

RESULT_PATH = os.path.join(
    PROJECT_ROOT, "results", "gnn_baseline_results.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 1024
NUM_NEIGHBORS = [10, 5]

HIDDEN_DIM = 64
DROPOUT = 0.30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

EPOCHS = 10


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("MODEL D - LABEL-FREE GRAPH SAGE")
print("=" * 70)

print(f"\nDevice: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


print("\nLoading processed data...")

train_df = pd.read_parquet(TRAIN_PATH)
val_df = pd.read_parquet(VAL_PATH)
test_df = pd.read_parquet(TEST_PATH)

print(f"Train: {train_df.shape}")
print(f"Validation: {val_df.shape}")
print(f"Test: {test_df.shape}")


# ============================================================
# COMBINE DATA
# ============================================================

train_df["_split"] = "train"
val_df["_split"] = "validation"
test_df["_split"] = "test"

df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

print(f"\nCombined dataset: {df.shape}")


# ============================================================
# IMPORTANT:
# TRANSACTION NODES COME FIRST
# ============================================================

num_transactions = len(df)

print(f"Transaction nodes: {num_transactions}")


# ============================================================
# ENTITY COLUMNS
# ============================================================

ENTITY_COLUMNS = [
    "card1",
    "card2",
    "addr1",
    "DeviceInfo"
]


# Only use entity columns that actually exist
ENTITY_COLUMNS = [
    col for col in ENTITY_COLUMNS
    if col in df.columns
]

print("\nGraph entity columns:")
for col in ENTITY_COLUMNS:
    print(f"  - {col}")


# ============================================================
# TRANSACTION FEATURES
# ============================================================
#
# We deliberately REMOVE:
#
# - isFraud
# - entity identifiers
# - historical fraud features
# - temporal/context features
#
# This keeps Model D label-free.
# ============================================================

EXCLUDE_COLUMNS = {
    "isFraud",
    "_split",
    "TransactionID"
}

# Remove entity columns
EXCLUDE_COLUMNS.update(ENTITY_COLUMNS)


# Remove features created from historical labels/context
CONTEXT_KEYWORDS = [
    "fraud_count",
    "fraud_rate",
    "previous_fraud",
    "historical_fraud"
]

# Remove graph/context/time engineered features
CONTEXT_EXACT = [
    "time_gap",
    "card_time_gap",
    "device_time_gap",
    "address_time_gap",
    "card_transaction_count",
    "address_transaction_count",
    "device_transaction_count",
    "has_device"
]

EXCLUDE_COLUMNS.update(CONTEXT_EXACT)


feature_columns = []

for col in df.columns:

    if col in EXCLUDE_COLUMNS:
        continue

    if any(keyword in col.lower() for keyword in CONTEXT_KEYWORDS):
        continue

    # Only numeric transaction features
    if pd.api.types.is_numeric_dtype(df[col]):
        feature_columns.append(col)


print(f"\nNumber of transaction features: {len(feature_columns)}")

print("\nFirst 30 features:")
for col in feature_columns[:30]:
    print(f"  {col}")


# ============================================================
# FEATURE MATRIX
# ============================================================

print("\nPreparing feature matrix...")

X = df[feature_columns].copy()

# Convert everything to float32
X = X.astype(np.float32)

# Replace inf values
X = X.replace([np.inf, -np.inf], np.nan)


# ============================================================
# TRAIN-ONLY MEDIAN IMPUTATION
# ============================================================

train_mask_np = df["_split"].values == "train"

train_medians = X.loc[train_mask_np].median()

X = X.fillna(train_medians)

# Any completely empty column fallback
X = X.fillna(0)


# ============================================================
# TRAIN-ONLY STANDARDIZATION
# ============================================================

train_mean = X.loc[train_mask_np].mean()
train_std = X.loc[train_mask_np].std()

train_std = train_std.replace(0, 1)

X = (X - train_mean) / train_std

X = X.astype(np.float32)


# Convert to tensor
x_transaction = torch.tensor(
    X.values,
    dtype=torch.float32
)

print(f"Feature tensor: {x_transaction.shape}")


# ============================================================
# LABELS
# ============================================================

y_transaction = torch.tensor(
    df["isFraud"].values,
    dtype=torch.long
)


# ============================================================
# BUILD ENTITY NODES
# ============================================================

print("\nBuilding entity nodes and graph edges...")

edge_sources = []
edge_targets = []

entity_feature_rows = []

current_node_id = num_transactions


# ------------------------------------------------------------
# ENTITY ENCODING
# ------------------------------------------------------------

for entity_col in ENTITY_COLUMNS:

    print(f"\nProcessing {entity_col}...")

    # Convert missing values to a stable string
    values = df[entity_col].fillna("__MISSING__").astype(str)

    # We don't want all missing values to become one giant entity.
    #
    # Instead, missing entity values are excluded from graph
    # connections.
    valid_mask = values != "__MISSING__"

    valid_values = values[valid_mask]

    unique_values = valid_values.unique()

    print(f"Unique entities: {len(unique_values):,}")

    entity_to_node = {
        value: current_node_id + i
        for i, value in enumerate(unique_values)
    }

    # Reserve node IDs
    entity_start = current_node_id
    current_node_id += len(unique_values)

    # Create edges:
    #
    # Transaction <-> Entity
    #
    for transaction_idx, value in valid_values.items():

        entity_node = entity_to_node[value]

        # Transaction -> Entity
        edge_sources.append(transaction_idx)
        edge_targets.append(entity_node)

        # Entity -> Transaction
        edge_sources.append(entity_node)
        edge_targets.append(transaction_idx)


# ============================================================
# ENTITY NODE FEATURES
# ============================================================

num_entity_nodes = current_node_id - num_transactions

print(
    f"\nTotal entity nodes: {num_entity_nodes:,}"
)

feature_dim = x_transaction.shape[1]

# Entity nodes start with zero features.
#
# GraphSAGE will learn their representations by aggregating
# information from connected transaction nodes.

x_entity = torch.zeros(
    (num_entity_nodes, feature_dim),
    dtype=torch.float32
)


# ============================================================
# COMPLETE FEATURE MATRIX
# ============================================================

x = torch.cat(
    [x_transaction, x_entity],
    dim=0
)


# ============================================================
# EDGE INDEX
# ============================================================

edge_index = torch.tensor(
    [edge_sources, edge_targets],
    dtype=torch.long
)

print(
    f"Total graph nodes: {x.shape[0]:,}"
)

print(
    f"Total graph edges: {edge_index.shape[1]:,}"
)


# ============================================================
# SPLIT MASKS
# ============================================================

train_indices = np.where(
    df["_split"].values == "train"
)[0]

val_indices = np.where(
    df["_split"].values == "validation"
)[0]

test_indices = np.where(
    df["_split"].values == "test"
)[0]


train_idx = torch.tensor(
    train_indices,
    dtype=torch.long
)

val_idx = torch.tensor(
    val_indices,
    dtype=torch.long
)

test_idx = torch.tensor(
    test_indices,
    dtype=torch.long
)


# ============================================================
# GRAPH DATA
# ============================================================

data = Data(
    x=x,
    edge_index=edge_index,
    y=y_transaction
)

print("\nGraph object created.")


# ============================================================
# MODEL
# ============================================================

class GraphSAGE(torch.nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        dropout=0.3
    ):

        super().__init__()

        self.conv1 = SAGEConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = SAGEConv(
            hidden_dim,
            hidden_dim
        )

        self.classifier = torch.nn.Linear(
            hidden_dim,
            1
        )

        self.dropout = dropout


    def forward(self, x, edge_index):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        return self.classifier(x).view(-1)


# ============================================================
# MOVE GRAPH STRUCTURE TO CPU
# ============================================================

# NeighborLoader performs sampling and sends sampled batches
# to the GPU.

data.x = data.x.contiguous()
data.edge_index = data.edge_index.contiguous()


# ============================================================
# TRAIN LOADER
# ============================================================

train_loader = NeighborLoader(
    data,
    num_neighbors=NUM_NEIGHBORS,
    batch_size=BATCH_SIZE,
    input_nodes=train_idx,
    shuffle=True,
    num_workers=0
)


# ============================================================
# VALIDATION / TEST LOADERS
# ============================================================

val_loader = NeighborLoader(
    data,
    num_neighbors=NUM_NEIGHBORS,
    batch_size=BATCH_SIZE,
    input_nodes=val_idx,
    shuffle=False,
    num_workers=0
)

test_loader = NeighborLoader(
    data,
    num_neighbors=NUM_NEIGHBORS,
    batch_size=BATCH_SIZE,
    input_nodes=test_idx,
    shuffle=False,
    num_workers=0
)


# ============================================================
# MODEL INITIALIZATION
# ============================================================

model = GraphSAGE(
    input_dim=x.shape[1],
    hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT
).to(DEVICE)


# ============================================================
# CLASS IMBALANCE
# ============================================================

train_fraud = int(
    y_transaction[train_idx].sum()
)

train_total = len(train_idx)

train_legit = train_total - train_fraud

pos_weight = torch.tensor(
    [train_legit / train_fraud],
    dtype=torch.float32,
    device=DEVICE
)

print(
    f"\nTrain fraud: {train_fraud:,}"
)

print(
    f"Train legitimate: {train_legit:,}"
)

print(
    f"Positive class weight: {pos_weight.item():.2f}"
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

criterion = torch.nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ============================================================
# TRAIN FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_examples = 0

    for batch in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index
        )

        # NeighborLoader puts the input/batch nodes first.
        batch_size = batch.batch_size

        logits = logits[:batch_size]

        labels = batch.y[:batch_size].float()

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() * batch_size
        )

        total_examples += batch_size

    return total_loss / total_examples


# ============================================================
# EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def evaluate(loader):

    model.eval()

    all_probs = []
    all_labels = []

    for batch in loader:

        batch = batch.to(DEVICE)

        logits = model(
            batch.x,
            batch.edge_index
        )

        batch_size = batch.batch_size

        logits = logits[:batch_size]

        labels = batch.y[:batch_size]

        probs = torch.sigmoid(logits)

        all_probs.append(
            probs.cpu()
        )

        all_labels.append(
            labels.cpu()
        )


    probs = torch.cat(all_probs).numpy()

    labels = torch.cat(all_labels).numpy()

    predictions = (
        probs >= 0.5
    ).astype(int)


    roc_auc = roc_auc_score(
        labels,
        probs
    )

    pr_auc = average_precision_score(
        labels,
        probs
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    return {
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("TRAINING GRAPH SAGE")
print("=" * 70)


best_val_pr = 0.0
best_state = None


for epoch in range(1, EPOCHS + 1):

    loss = train_one_epoch()

    val_metrics = evaluate(
        val_loader
    )

    print(
        f"\nEpoch {epoch:02d}/{EPOCHS}"
    )

    print(
        f"Loss: {loss:.4f}"
    )

    print(
        f"Validation ROC-AUC: "
        f"{val_metrics['ROC_AUC']:.4f}"
    )

    print(
        f"Validation PR-AUC: "
        f"{val_metrics['PR_AUC']:.4f}"
    )

    print(
        f"Validation F1: "
        f"{val_metrics['F1']:.4f}"
    )


    if val_metrics["PR_AUC"] > best_val_pr:

        best_val_pr = val_metrics["PR_AUC"]

        best_state = {
            key: value.cpu().clone()
            for key, value in model.state_dict().items()
        }


# ============================================================
# LOAD BEST MODEL
# ============================================================

if best_state is not None:

    model.load_state_dict(
        best_state
    )


# ============================================================
# FINAL TEST
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

test_metrics = evaluate(
    test_loader
)

for metric, value in test_metrics.items():

    print(
        f"{metric}: {value:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    os.path.dirname(RESULT_PATH),
    exist_ok=True
)

results = pd.DataFrame([
    {
        "Model": "Model D - Label-Free GraphSAGE",
        **test_metrics
    }
])

results.to_csv(
    RESULT_PATH,
    index=False
)

print(
    f"\nResults saved to:\n{RESULT_PATH}"
)

print("\nDone.")