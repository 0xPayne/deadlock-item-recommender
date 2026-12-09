# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Build Model 1's training and test records from the cleaned purchases
(run clean_purchases.py first). Matches are split at random, 80% train and
20% test, and the number scaling comes from the training rows only.
Purchases of a blocked item (a component of something the player owns) are
dropped.

Saves data/training/model_1_{train,test}.npz and lookups.json.

Example:
    uv run python src/model1/build_records.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR
from model1.clean_purchases import load_components
from model1.features import add_scaling, encode, make_lookups, raw_numbers


def parse_args():
    parser = argparse.ArgumentParser(description="Build Model 1's records.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def split_matches(purchases, test_share, seed):
    match_ids = np.sort(purchases["match_id"].unique().to_numpy())
    shuffled = np.random.default_rng(seed).permutation(match_ids)
    test_ids = pl.Series(shuffled[:round(len(shuffled) * test_share)])
    is_test = pl.col("match_id").is_in(test_ids.implode())
    return purchases.filter(~is_test), purchases.filter(is_test)


def drop_blocked_labels(arrays):
    """Remove rows where the item bought is blocked. Returns how many."""
    keep = arrays["blocked"][np.arange(len(arrays["label"])), arrays["label"]] == 0
    for key in arrays:
        arrays[key] = arrays[key][keep]
    return int((~keep).sum())


def check(train, test, lookups):
    overlap = np.intersect1d(train["match_id"], test["match_id"]).size
    missing = len(lookups["item_ids"]) - np.unique(train["label"]).size
    bad_numbers = sum(int((~np.isfinite(s["numbers"])).sum()) for s in (train, test))
    print(f"Checks: {overlap} matches in both splits, {missing} items never "
          f"bought in train, {bad_numbers} NaN/inf numbers, train numbers "
          f"mean {train['numbers'].mean():.3f} std {train['numbers'].std():.3f}")
    assert overlap == 0 and missing == 0


def show_row(arrays, row, lookups):
    """Print one encoded row as names, to eyeball against the data."""
    items = dict(pl.read_csv(ASSETS_DIR / "items.csv").select("item_id", "name").iter_rows())
    heroes = dict(pl.read_csv(ASSETS_DIR / "heroes.csv").select("hero_id", "name").iter_rows())
    num_heroes, num_items = len(lookups["hero_ids"]), len(lookups["item_ids"])
    flags = arrays["flags"][row]
    hero = lookups["hero_ids"][flags[:num_heroes].argmax()]
    owned = np.flatnonzero(flags[num_heroes:num_heroes + num_items])
    print(f"Row {row}: {heroes[hero]} owns "
          f"{sorted(items[lookups['item_ids'][i]] for i in owned)} and bought "
          f"{items[lookups['item_ids'][arrays['label'][row]]]}")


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
        np.savez(args.out_dir / f"model_1_{name}.npz", **arrays)
        splits[name] = arrays
        print(f"{name}: {rows['match_id'].n_unique():,} matches, "
              f"{len(arrays['label']):,} purchases ({dropped} blocked dropped)")

    lookups["seed"] = args.seed
    lookups["test_share"] = args.test_share
    (args.out_dir / "lookups.json").write_text(json.dumps(lookups, indent=1))
    print(f"Saved to {args.out_dir}")

    check(splits["train"], splits["test"], lookups)
    show_row(splits["train"], 12345, lookups)


if __name__ == "__main__":
    main()
