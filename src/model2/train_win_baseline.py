# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train the win baseline for evaluate.py: LightGBM predicting whether the
player's team wins, from the situation only (every column except the item's).
evaluate.py compares real results with it, so that buying an item while far
ahead doesn't count as the item winning the game. The website doesn't use it.

Stops on held-out TRAINING matches (the test matches stay untouched), then
trains again on all of them. Takes ~1 minute.

Saves results/model2/v2/win_baseline/model.txt.

Example:
    uv run python src/model2/train_win_baseline.py
"""
import json

import lightgbm as lgb
import numpy as np
import polars as pl

from data_retrieval.common import DATA_DIR
from model2.train import RESULTS_DIR, TRAINING_DIR, load_split
from model2.train_baseline import match_folds

SETTINGS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.1,
            "num_leaves": 31, "min_data_in_leaf": 2000, "bagging_fraction": 0.8,
            "bagging_freq": 1, "feature_fraction": 0.8, "seed": 0, "verbose": -1}


def wins(match_ids, hero_indexes, hero_ids):
    """1 if each row's team won, else 0 (a hero is only once in a match)."""
    results = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet",
                              columns=["match_id", "hero_id", "won"]).unique()
    rows = pl.DataFrame({"match_id": match_ids,
                         "hero_id": np.array(hero_ids, np.uint32)[hero_indexes]})
    return rows.join(results, on=["match_id", "hero_id"], how="left",
                     maintain_order="left")["won"].to_numpy().astype(np.float32)


def main():
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    situation = [i for i, group in enumerate(columns["groups"]) if group != "item"]

    inputs, _, match_ids = load_split("train")
    heroes = inputs[:, columns["columns"].index("hero")].toarray().ravel().astype(int)
    won = wins(match_ids, heroes, lookups["hero_ids"])
    inputs = inputs[:, situation]

    def dataset(rows, reference=None):
        return lgb.Dataset(inputs[rows], won[rows], reference=reference, categorical_feature=["hero"],
                           feature_name=[columns["columns"][i] for i in situation])

    held_out = match_folds(match_ids, 5, seed=0) == 0
    train = dataset(~held_out)
    trial = lgb.train(SETTINGS, train, 1000, valid_sets=[dataset(held_out, train)],
                      callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
    booster = lgb.train(SETTINGS, dataset(np.arange(len(won))), trial.best_iteration)

    run_dir = RESULTS_DIR / "win_baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(run_dir / "model.txt")
    print(f"Saved {trial.best_iteration} trees to {run_dir}")


if __name__ == "__main__":
    main()
