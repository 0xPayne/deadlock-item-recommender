# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Does Model 2's re-ranking help? On test purchases (never trained on),
where the item bought was one of Model 1's top 10: did purchases that
Model 2 ranked high among the 10 go better than expected, and ones it
ranked low go worse?

"Expected" is Model 2's average prediction over the 10 candidates, so the
situation itself (e.g. being far ahead) is taken out. Uses a sweep model
trained without the test matches, not the final model.

Example:
    uv run python src/model2/evaluate.py
"""
import argparse
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"  # see rerank.py: torch + LightGBM on Macs

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model1.build_records import split_matches
from model1.features import encode
from model1.model import load_model, recommend
from model2.build_records import KEYS, RECENT_COLUMNS, to_inputs

SWEEP_MODEL = ROOT_DIR / "results" / "model2" / "gbt_63leaves_lr0.05_seed0" / "model.txt"
NUM_CANDIDATES = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Check Model 2's re-ranking on test purchases.")
    parser.add_argument("--rows", type=int, default=30000, help="test purchases to check")
    parser.add_argument("--model", default=SWEEP_MODEL)
    return parser.parse_args()


def test_purchases(lookups, num_rows):
    purchases = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet")
    _, test = split_matches(purchases, lookups["test_share"], lookups["seed"])
    impact = pl.read_parquet(DATA_DIR / "processed" / "impact.parquet",
                             columns=KEYS + ["impact"] + RECENT_COLUMNS)
    return test.join(impact, on=KEYS).sample(num_rows, seed=0)


def model1_top(rows, lookups):
    """Model 1's top candidates for every row, as item indexes."""
    model, _ = load_model(ROOT_DIR / "results" / "final" / "model.pt")
    arrays = encode(rows, lookups)
    _, top = recommend(model, torch.from_numpy(arrays["flags"]),
                       torch.from_numpy(arrays["numbers"]),
                       torch.from_numpy(arrays["blocked"]).bool(), k=NUM_CANDIDATES)
    return top.numpy()


def model2_scores(rows, top, lookups, booster):
    """Model 2's predicted impact of every candidate, shape (rows, candidates)."""
    item_ids = np.array(lookups["item_ids"])
    copies = [rows.with_columns(item_id=pl.Series(item_ids[top[:, j]], dtype=pl.UInt32))
              for j in range(top.shape[1])]
    predictions = booster.predict(to_inputs(pl.concat(copies), lookups))
    return predictions.reshape(top.shape[1], len(rows)).T


def main():
    args = parse_args()
    lookups = json.loads((DATA_DIR / "training" / "lookups.json").read_text())
    booster = lgb.Booster(model_file=args.model)

    rows = test_purchases(lookups, args.rows)
    top = model1_top(rows, lookups)
    scores = model2_scores(rows, top, lookups, booster)

    # Keep purchases whose item bought was one of the candidates
    bought = np.array([lookups["item_ids"].index(item) for item in rows["item_id"]])
    found = top == bought[:, None]
    keep = found.any(axis=1)
    position = found.argmax(axis=1)[keep]
    scores = scores[keep]
    expected = scores.mean(axis=1)
    went_better = rows["impact"].to_numpy()[keep] - expected  # actual vs expected
    model2_rank = (scores > scores[np.arange(len(scores)), position][:, None]).sum(axis=1) + 1

    print(f"Test purchases: {len(rows):,}, item bought in Model 1's top {NUM_CANDIDATES}: "
          f"{keep.mean():.1%}")
    print("How the purchase actually went vs expected, by where Model 2 ranked the item bought:")
    for low, high in [(1, 3), (4, 7), (8, 10)]:
        group = (model2_rank >= low) & (model2_rank <= high)
        print(f"  Model 2 rank {low:>2}-{high:<2}: {went_better[group].mean():+.2f} impact "
              f"({group.sum():,} purchases)")
    model_gap = scores[np.arange(len(scores)), position] - expected
    print(f"Correlation between Model 2's gap and the actual gap: "
          f"{np.corrcoef(model_gap, went_better)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
