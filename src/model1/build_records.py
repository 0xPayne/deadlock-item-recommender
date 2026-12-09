"""Build the Model 1 training and test records from the cleaned purchases.

    1. Fix the item and hero orders (lookups) from the purchases.
    2. Split the matches at random: 80% train, 20% test. All purchases from
       a match stay in the same split.
    3. Encode every purchase (see features.encode). The number scaling is
       learned from the training rows only.
    4. Drop the few purchases of an item the player could never be
       recommended (a component of something they own), so the "blocked"
       mask can be used in training too.
    5. Save data/training/{train,test}.npz and data/training/lookups.json.

Run src/model1/features.py first to make data/processed/purchases.parquet.

Example:
    uv run python src/model1/build_records.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from model1.features import (DATA_DIR, ROOT_DIR, add_scaling, encode,
                             load_components, make_lookups, raw_numbers)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the Model 1 training and test records.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def split_matches(purchases, test_share, seed):
    """Shuffle the match ids and cut them into train and test."""
    match_ids = np.sort(purchases["match_id"].unique().to_numpy())
    shuffled = np.random.default_rng(seed).permutation(match_ids)
    num_test = round(len(shuffled) * test_share)
    test_ids = pl.Series(shuffled[:num_test])
    is_test = pl.col("match_id").is_in(test_ids.implode())
    return purchases.filter(~is_test), purchases.filter(is_test)


def drop_blocked_labels(arrays):
    """Remove rows where the item bought is blocked. Returns how many."""
    rows = np.arange(len(arrays["label"]))
    keep = arrays["blocked"][rows, arrays["label"]] == 0
    for key in arrays:
        arrays[key] = arrays[key][keep]
    return int((~keep).sum())


def check(train, test, lookups):
    """Quick checks that the records are what train.py expects."""
    overlap = np.intersect1d(np.unique(train["match_id"]),
                             np.unique(test["match_id"])).size
    missing = len(lookups["item_ids"]) - np.unique(train["label"]).size
    print("Checks:")
    print(f"  matches in both splits:        {overlap}")
    print(f"  items never bought in train:   {missing}")
    print(f"  NaN or inf in numbers:         "
          f"{int((~np.isfinite(train['numbers'])).sum() + (~np.isfinite(test['numbers'])).sum())}")
    print(f"  train numbers mean / std:      "
          f"{train['numbers'].mean():.3f} / {train['numbers'].std():.3f}")
    assert overlap == 0 and missing == 0


def show_row(arrays, row, lookups, purchases):
    """Turn one encoded row back into names, next to the original row."""
    names = dict(pl.read_csv(ROOT_DIR / "assets" / "items.csv")
                 .select("item_id", "name").iter_rows())
    heroes = dict(pl.read_csv(ROOT_DIR / "assets" / "heroes.csv")
                  .select("hero_id", "name").iter_rows())
    num_heroes, num_items = len(lookups["hero_ids"]), len(lookups["item_ids"])
    flags = arrays["flags"][row]
    hero = lookups["hero_ids"][int(flags[:num_heroes].argmax())]
    owned = np.flatnonzero(flags[num_heroes:num_heroes + num_items])

    print(f"Row {row} decoded:")
    print(f"  hero:   {heroes[hero]}")
    print(f"  owns:   {sorted(names[lookups['item_ids'][i]] for i in owned)}")
    print(f"  bought: {names[lookups['item_ids'][arrays['label'][row]]]}")
    print(f"  blocked items: {int(arrays['blocked'][row].sum())}")

    original = purchases.filter(
        pl.col("match_id") == arrays["match_id"][row],
        pl.col("hero_id") == hero,
        pl.col("item_id") == lookups["item_ids"][arrays["label"][row]])
    same = original.filter(pl.col("items").list.len() == len(owned)).height > 0
    print(f"  matches the original purchase: {same}")


def main():
    args = parse_args()
    purchases = pl.read_parquet(args.purchases)
    lookups = make_lookups(purchases, load_components())

    train_rows, test_rows = split_matches(purchases, args.test_share, args.seed)
    add_scaling(lookups, raw_numbers(train_rows))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, rows in [("train", train_rows), ("test", test_rows)]:
        arrays = encode(rows, lookups)
        dropped = drop_blocked_labels(arrays)
        np.savez(args.out_dir / f"{name}.npz", **arrays)
        splits[name] = arrays
        print(f"{name}: {rows['match_id'].n_unique():,} matches, "
              f"{len(arrays['label']):,} purchases "
              f"({dropped} dropped: bought item was blocked)")

    lookups["seed"] = args.seed
    lookups["test_share"] = args.test_share
    (args.out_dir / "lookups.json").write_text(json.dumps(lookups, indent=1))
    print(f"Saved to {args.out_dir}")

    check(splits["train"], splits["test"], lookups)
    show_row(splits["train"], 12345, lookups, purchases)


if __name__ == "__main__":
    main()
