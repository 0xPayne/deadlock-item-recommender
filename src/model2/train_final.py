# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train the website's Model 2: the version that won trial_items.py, on the
training AND test matches (run trial_baselines.py first). It learns how much
better the next 2 minutes of fighting went than the baseline expected, from
the item and what a player would act on. Takes ~1 minute.

Saves results/model2/v3/model.txt.

Example:
    uv run python src/model2/train_final.py
"""
import json

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import ROOT_DIR
from model2.train import TRAINING_DIR, load_split
from model2.trial_baselines import load_outcomes
from model2.trial_items import choose_columns, item_settings, make_label

TREES = 392  # where the trial stopped improving
OUT_DIR = ROOT_DIR / "results" / "model2" / "v3"


def main():
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    used, groups = choose_columns("player", columns)
    labels = np.concatenate([make_label(rows, split, None, None, "form", "fights", 2)
                             for rows, split in zip(load_outcomes(), ["train", "test"])])
    inputs = sparse.vstack([load_split(split)[0][:, used] for split in ["train", "test"]],
                           format="csr")
    dataset = lgb.Dataset(inputs, labels, feature_name=[columns["columns"][i] for i in used],
                          categorical_feature=["hero", "item"])
    booster = lgb.train(item_settings(groups), dataset, TREES,
                        callbacks=[lambda env: env.iteration % 100 or print(env.iteration, "trees")])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(OUT_DIR / "model.txt")
    print(f"Trained on {len(labels):,} purchases, saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
