# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Build Model 2's training and test records (run build_impact.py first).
One row per purchase with a full 2-minute window:

    inputs  your hero and the item bought (category codes), owned items,
            ally/enemy heroes and ally/enemy item counts (like Model 1),
            the 19 numbers (unscaled) and the recent damage taken / dealt
    label   the purchase's 2-minute impact score

The inputs are mostly zeros, so only the non-zero values are saved (sparse).
Matches are split exactly like Model 1, so no test match trained either model.

Saves data/training/model_2_{train,test}.npz and model_2_columns.json.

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
from model1.features import FLAG_COLUMNS, NUMBER_COLUMNS, encode, raw_numbers

TRAINING_DIR = DATA_DIR / "training"
KEYS = ["match_id", "player_slot", "purchase_index"]
RECENT_COLUMNS = ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
                  "recent_damage_dealt"]
CHUNK_ROWS = 250_000  # encoded a chunk at a time to keep memory down


def parse_args():
    parser = argparse.ArgumentParser(description="Build Model 2's records.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    parser.add_argument("--impact", type=Path, default=DATA_DIR / "processed" / "impact.parquet")
    return parser.parse_args()


def column_names(lookups):
    """A name for every input column, in order, e.g. "enemy_hero_ids_17"."""
    names = ["hero", "item"]
    for column, ids in FLAG_COLUMNS[1:]:  # FLAG_COLUMNS[0], the hero one-hot, is "hero"
        names += [f"{column}_{id_}" for id_ in lookups[ids]]
    return names + list(NUMBER_COLUMNS) + RECENT_COLUMNS


def to_inputs(rows, lookups):
    """The sparse input matrix for some purchases (columns: column_names)."""
    arrays = encode(rows, lookups)
    num_heroes = len(lookups["hero_ids"])
    hero = arrays["flags"][:, :num_heroes].argmax(axis=1)  # one-hot -> hero index
    parts = [hero[:, None], arrays["label"][:, None], arrays["flags"][:, num_heroes:],
             raw_numbers(rows), rows.select(RECENT_COLUMNS).to_numpy()]
    return sparse.hstack([sparse.csr_matrix(part).astype(np.float32) for part in parts],
                         format="csr")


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
    rows = purchases.join(impact, on=KEYS)  # only purchases with a full window

    for name, split in [("train", rows.filter(~is_test)), ("test", rows.filter(is_test))]:
        arrays = build_split(split, lookups)
        np.savez(TRAINING_DIR / f"model_2_{name}.npz", **arrays)
        print(f"{name}: {split['match_id'].n_unique():,} matches, {split.height:,} purchases, "
              f"{len(arrays['data']) / split.height:.0f} non-zero inputs per row")

    columns = {"columns": column_names(lookups), "categorical": ["hero", "item"]}
    (TRAINING_DIR / "model_2_columns.json").write_text(json.dumps(columns, indent=1))
    print(f"Saved to {TRAINING_DIR}")


if __name__ == "__main__":
    main()
