# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Save Model 1's top 10 items for the test purchases that trial_items.py
compares on. trial_items.py runs this itself: it needs its own process,
since PyTorch and LightGBM clash on Macs (see rerank.py).

Example:
    uv run python src/model2/trial_top10.py
"""
import json

import numpy as np
import polars as pl
import torch

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model1.features import encode
from model1.model import load_model, recommend
from model2.build_records import KEYS
from model2.trial_baselines import TRIALS_DIR

MODEL1_RUN = "mlp_1024-1024-512_lr0.0003_seed0"  # never saw the test matches
ROWS = 500_000
BATCH = 100_000


def main():
    lookups = json.loads((DATA_DIR / "training" / "lookups.json").read_text())
    test_matches = np.unique(np.load(DATA_DIR / "training" / "model_2_test.npz")["match_id"])
    # The test records' order, then a random sample of their row numbers
    keys = (pl.scan_parquet(DATA_DIR / "processed" / "outcomes.parquet").select(KEYS)
            .filter(pl.col("match_id").is_in(test_matches)).collect())
    sample = np.sort(np.random.default_rng(0).choice(keys.height, ROWS, replace=False))
    rows = (keys[sample].lazy()
            .join(pl.scan_parquet(DATA_DIR / "processed" / "purchases.parquet"), on=KEYS,
                  how="left", maintain_order="left").collect())

    model, _ = load_model(ROOT_DIR / "results" / MODEL1_RUN / "model.pt")
    tops = []
    for start in range(0, ROWS, BATCH):
        arrays = encode(rows.slice(start, BATCH), lookups)
        _, top = recommend(model, torch.from_numpy(arrays["flags"]),
                           torch.from_numpy(arrays["numbers"]),
                           torch.from_numpy(arrays["blocked"]).bool(), k=10)
        tops.append(top.numpy())
    np.savez(TRIALS_DIR / "top10.npz", sample=sample, top=np.concatenate(tops))


if __name__ == "__main__":
    main()
