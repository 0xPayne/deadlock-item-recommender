# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Build Model 2's training and test records (run build_impact.py first).
One row per purchase with a full 2-minute window:

    inputs  the 343 columns of features.py: the item bought (id, slot, tier,
            cost, tags), your hero, owned items, heroes, each team's souls
            per slot and tag counts, the 19 numbers and the recent damage
    label   the purchase's 2-minute impact score

The inputs are mostly zeros, so only the non-zero values are saved (sparse).
Matches are split exactly like Model 1, so no test match trained either model.

Saves data/training/model_2_{train,test}.npz and model_2_columns.json (the
column names and each column's group, see features.py).

Example:
    uv run python src/model2/build_records.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from data_retrieval.common import DATA_DIR
from model1.build_records import split_matches
from model2.features import RECENT_COLUMNS, column_group, column_names, to_inputs

TRAINING_DIR = DATA_DIR / "training"
KEYS = ["match_id", "player_slot", "purchase_index"]
CHUNK_ROWS = 250_000  # encoded a chunk at a time to keep memory down


def parse_args():
    parser = argparse.ArgumentParser(description="Build Model 2's records.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    parser.add_argument("--impact", type=Path, default=DATA_DIR / "processed" / "impact.parquet")
    return parser.parse_args()


def build_split(rows, lookups):
    chunks = [to_inputs(rows.slice(start, CHUNK_ROWS), lookups)
              for start in range(0, rows.height, CHUNK_ROWS)]
    inputs = sparse.vstack(chunks, format="csr")
    return {"data": inputs.data, "indices": inputs.indices, "indptr": inputs.indptr,
            "shape": np.array(inputs.shape),
            "label": rows["impact"].to_numpy().astype(np.float32),
            "match_id": rows["match_id"].to_numpy()}


def main():
    args = parse_args()
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    purchases = pl.read_parquet(args.purchases)

    # Model 1's split, from all cleaned purchases with the same seed
    _, test_rows = split_matches(purchases, lookups["test_share"], lookups["seed"])
    is_test = pl.col("match_id").is_in(test_rows["match_id"].unique().implode())

    impact = pl.read_parquet(args.impact, columns=KEYS + ["impact"] + RECENT_COLUMNS)
    # Only purchases with a full window. Sorted, since joins don't keep the
    # order: outcomes.parquet has the same order, so labels line up by row
    rows = purchases.join(impact, on=KEYS).sort(KEYS)

    for name, split in [("train", rows.filter(~is_test)), ("test", rows.filter(is_test))]:
        arrays = build_split(split, lookups)
        np.savez(TRAINING_DIR / f"model_2_{name}.npz", **arrays)
        print(f"{name}: {split['match_id'].n_unique():,} matches, {split.height:,} purchases, "
              f"{len(arrays['data']) / split.height:.0f} non-zero inputs per row")

    names = column_names(lookups)
    columns = {"columns": names, "groups": [column_group(name) for name in names],
               "categorical": ["hero", "item"]}
    (TRAINING_DIR / "model_2_columns.json").write_text(json.dumps(columns, indent=1))
    print(f"Saved to {TRAINING_DIR}")


if __name__ == "__main__":
    main()
