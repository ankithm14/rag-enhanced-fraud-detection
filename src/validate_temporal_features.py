
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

ENTITIES = ["card1", "card2", "addr1", "DeviceInfo"]
WINDOWS = {"5min": 300, "30min": 1800}

def main():
    print("=" * 65)
    print("TEMPORAL FEATURE VALIDATION")
    print("=" * 65)

    for split in ["train", "validation", "test"]:
        original = pd.read_parquet(DATA / f"{split}.parquet")
        temporal = pd.read_parquet(
            DATA / f"{split}_temporal_graph_v2.parquet"
        )

        print(f"\n{split.upper()}")

        if len(original) != len(temporal):
            raise ValueError(f"{split}: row count mismatch")

        if original["TransactionID"].tolist() != temporal["TransactionID"].tolist():
            raise ValueError(f"{split}: transaction order/IDs differ")

        if temporal["TransactionDT"].isna().any():
            raise ValueError(f"{split}: missing timestamps")

        for entity in ENTITIES:
            if entity not in original.columns:
                continue

            missing = original[entity].isna().to_numpy()

            feature_names = [
                f"{entity}_previous_count",
                f"{entity}_time_since_previous",
                f"{entity}_previous_5min_count",
                f"{entity}_previous_30min_count",
            ]

            for feature in feature_names:
                if feature not in temporal.columns:
                    raise ValueError(f"Missing feature: {feature}")

            # Missing identifiers should not create relationships.
            count = temporal[f"{entity}_previous_count"].to_numpy()
            since = temporal[f"{entity}_time_since_previous"].to_numpy()
            c5 = temporal[f"{entity}_previous_5min_count"].to_numpy()
            c30 = temporal[f"{entity}_previous_30min_count"].to_numpy()

            if not (
                np.all(count[missing] == 0)
                and np.all(c5[missing] == 0)
                and np.all(c30[missing] == 0)
                and np.all(since[missing] == -1)
            ):
                raise ValueError(
                    f"{split}/{entity}: missing entity handling failed"
                )

            if np.any(c5 < 0) or np.any(c30 < 0):
                raise ValueError(f"{split}/{entity}: negative activity count")

            if np.any(c5 > c30):
                raise ValueError(
                    f"{split}/{entity}: 5-minute count exceeds 30-minute count"
                )

            if np.any(c30 > count):
                raise ValueError(
                    f"{split}/{entity}: 30-minute count exceeds previous count"
                )

            print(
                f"  {entity}: missing handling and count inequalities PASS"
            )

        # Randomly sample non-missing entities and independently
        # recompute recent activity using strictly earlier timestamps.
        rng = np.random.default_rng(42)
        checked = 0

        for entity in ENTITIES:
            if entity not in original.columns:
                continue

            valid_positions = np.flatnonzero(
                original[entity].notna().to_numpy()
            )

            if len(valid_positions) == 0:
                continue

            sample = rng.choice(
                valid_positions,
                size=min(100, len(valid_positions)),
                replace=False,
            )

            for pos in sample:
                value = original.iloc[pos][entity]
                t = original.iloc[pos]["TransactionDT"]

                history = original.loc[
                    original[entity].eq(value)
                    & (original["TransactionDT"] < t),
                    "TransactionDT",
                ]

                expected5 = int(
                    ((history >= t - WINDOWS["5min"])).sum()
                )
                expected30 = int(
                    ((history >= t - WINDOWS["30min"])).sum()
                )

                row = temporal.iloc[pos]

                if row[f"{entity}_previous_5min_count"] != expected5:
                    raise ValueError(
                        f"{split}/{entity}: 5-minute mismatch at row {pos}"
                    )

                if row[f"{entity}_previous_30min_count"] != expected30:
                    raise ValueError(
                        f"{split}/{entity}: 30-minute mismatch at row {pos}"
                    )

                checked += 1

        print(f"  Independent sampled window checks: {checked} PASS")

    print("\nAll validation checks passed.")

if __name__ == "__main__":
    main()
