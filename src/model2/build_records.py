# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Build Model 2's training and test data, one row per purchase. Run
build_outcomes.py first.

Uses the same train/test matches as Model 1. Also saves Model 1's top 10 for
some test rows, which evaluate.py needs.

Saves data/training/model_2_train.npz and model_2_test.npz.

Example:
    uv run python src/model2/build_records.py
"""
import json

import numpy as np
import polars as pl
import torch
from scipy import sparse

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model1.build_records import split_matches
from model1.features import encode
from model1.model import load_model, recommend
from model2.build_outcomes import FORM_COLUMNS, PURCHASE
from model2.features import RECENT_COLUMNS, to_inputs

TRAINING_DIR = DATA_DIR / "training"
MODEL1 = ROOT_DIR / "results" / "mlp_1024-1024-512_lr0.0003_seed0" / \
    "model.pt"  # train matches only
SAMPLE_ROWS = 500_000
CHUNK_ROWS = 250_000  # encoded a chunk at a time to keep memory down


def make_records(rows, lookups):
    chunks = [to_inputs(chunk, lookups) for chunk in rows.iter_slices(CHUNK_ROWS)]
    inputs = sparse.vstack(chunks, format="csr")
    return {"data": inputs.data, "indices": inputs.indices, "indptr": inputs.indptr,
            "shape": inputs.shape,
            "form": rows.select(FORM_COLUMNS).to_numpy().astype(np.float32),
            **{name: rows[name].to_numpy() for name in ["attack", "defence", "won", "match_id"]}}


def model1_top10(rows, lookups):
    """Model 1's 10 best items for each row, as item indexes."""
    model, _ = load_model(MODEL1)
    top = []
    for chunk in rows.iter_slices(100_000):
        arrays = encode(chunk, lookups)
        _, items = recommend(model, torch.from_numpy(arrays["flags"]),
                             torch.from_numpy(arrays["numbers"]),
                             torch.from_numpy(arrays["blocked"]).bool(), k=10)
        top.append(items.numpy())
    return np.concatenate(top)


def main():
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    purchases = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet")
    outcomes = pl.read_parquet(DATA_DIR / "processed" / "outcomes.parquet",
                               columns=PURCHASE + FORM_COLUMNS + RECENT_COLUMNS
                               + ["attack", "defence"])

    for name, rows in zip(["train", "test"],
                          split_matches(purchases, lookups["test_share"], lookups["seed"])):
        rows = rows.join(outcomes, on=PURCHASE).sort(PURCHASE)
        records = make_records(rows, lookups)
        if name == "test":
            sample = np.random.default_rng(0).choice(rows.height, SAMPLE_ROWS, replace=False)
            records["sample"] = np.sort(sample)
            records["top10"] = model1_top10(rows[records["sample"]], lookups)
        np.savez(TRAINING_DIR / f"model_2_{name}.npz", **records)
        print(f"{name}: {rows['match_id'].n_unique():,} matches, {rows.height:,} purchases")


if __name__ == "__main__":
    main()
