
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

splits = {}

for name in ["train", "validation", "test"]:
    df = pd.read_parquet(DATA / f"{name}.parquet")

    if "TransactionDT" not in df.columns:
        raise ValueError(f"TransactionDT missing in {name}")

    splits[name] = df

print("=" * 65)
print("TEMPORAL ORDER AND DUPLICATE-TIMESTAMP AUDIT")
print("=" * 65)

for name, df in splits.items():
    times = df["TransactionDT"]

    print(f"\n{name.upper()}")
    print(f"Rows: {len(df):,}")
    print(f"Minimum TransactionDT: {times.min()}")
    print(f"Maximum TransactionDT: {times.max()}")
    print(f"Unique timestamps: {times.nunique():,}")
    print(f"Rows with duplicated timestamps: {times.duplicated(keep=False).sum():,}")
    print(f"Missing timestamps: {times.isna().sum():,}")

print("\n" + "-" * 65)
print("SPLIT BOUNDARY CHECK")
print("-" * 65)

names = ["train", "validation", "test"]

for earlier, later in zip(names, names[1:]):
    max_earlier = splits[earlier]["TransactionDT"].max()
    min_later = splits[later]["TransactionDT"].min()

    print(f"{earlier} max: {max_earlier}")
    print(f"{later} min: {min_later}")

    if max_earlier <= min_later:
        print("Boundary: non-overlapping timestamp ranges")
    else:
        print("WARNING: timestamp ranges overlap")

print("\nAudit complete.")
