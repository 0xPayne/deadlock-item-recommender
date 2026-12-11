# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Build Model 1's training and test data from the cleaned purchases. Run
clean_purchases.py first.

Random matches are split 80% train, 20% test.

Saves data/training/model_1_train.npz, model_1_test.npz and lookups.json (the
order of the items and heroes, and how to scale the numbers).

Example:
    uv run python src/model1/build_records.py
"""
import json

import numpy as np
import polars as pl

from data_retrieval.common import DATA_DIR
from model1.clean_purchases import load_components
from model1.features import add_scaling, encode, make_lookups, raw_numbers

TEST_SHARE = 0.2
SEED = 0


def split_matches(purchases, test_share=TEST_SHARE, seed=SEED):
    """Split by match, so a match is never in both. Returns (train, test)."""
    match_ids = np.sort(purchases["match_id"].unique().to_numpy())
    shuffled = np.random.default_rng(seed).permutation(match_ids)
    test_ids = pl.Series(shuffled[:round(len(shuffled) * test_share)])
    is_test = pl.col("match_id").is_in(test_ids.implode())
    return purchases.filter(~is_test), purchases.filter(is_test)


def main():
    purchases = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet")
    lookups = make_lookups(purchases, load_components())
    train, test = split_matches(purchases)
    add_scaling(lookups, raw_numbers(train))
    lookups |= {"seed": SEED, "test_share": TEST_SHARE}

    out_dir = DATA_DIR / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("test", test)]:
        arrays = encode(rows, lookups)
        # Drop the few purchases of an item the model is never allowed to pick
        allowed = arrays["blocked"][np.arange(rows.height), arrays["label"]] == 0
        arrays = {key: array[allowed] for key, array in arrays.items()}
        np.savez(out_dir / f"model_1_{name}.npz", **arrays)
        print(f"{name}: {rows['match_id'].n_unique():,} matches, {allowed.sum():,} purchases "
              f"({(~allowed).sum()} dropped)")
    (out_dir / "lookups.json").write_text(json.dumps(lookups, indent=1))


if __name__ == "__main__":
    main()
