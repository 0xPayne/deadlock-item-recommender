# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train the baselines for trying new Model 2 labels (run build_outcomes.py
and build_records.py first). Each one predicts one part of what happens after
a purchase (attack or defence, over 2 or 4 minutes) from the situation only.
The item models (trial_items.py) then learn what is left over.

    plain  the same situation columns as the current baseline
    form   also how well the player is doing in this match (FORM_COLUMNS)

The training matches are split in two halves, with one model each. A training
row is predicted by the half that never saw it, a test row by the average of
both. Training stops on one half of the test matches ("choose"); R² is
measured on the other half ("confirm"), kept for the final comparison.

Saves data/training/trials/. Finished baselines are skipped, so it can be
stopped (Ctrl+C) and started again.

Example:
    uv run python src/model2/trial_baselines.py
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import sparse

from data_retrieval.common import DATA_DIR
from model2.build_outcomes import FORM_COLUMNS
from model2.train import TRAINING_DIR, load_split
from model2.train_baseline import match_folds

warnings.filterwarnings("ignore", module="lightgbm")

TRIALS_DIR = TRAINING_DIR / "trials"
MAX_TREES = 300
JOBS = {"form": ["attack_2", "defence_2", "attack_4", "defence_4", "won"],
        "plain": ["attack_2", "defence_2"]}
SETTINGS = {"learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 500, "max_bin": 63,
            "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.5,
            "seed": 0, "verbose": -1}


def load_outcomes():
    """outcomes.parquet plus who won, split into train and test rows. They are
    in the same order as the records."""
    won = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet",
                          columns=["match_id", "player_slot", "won"]).unique()
    rows = (pl.read_parquet(DATA_DIR / "processed" / "outcomes.parquet")
            .join(won, on=["match_id", "player_slot"], how="left", maintain_order="left"))
    _, _, test_matches = load_split("test")
    is_test = pl.col("match_id").is_in(np.unique(test_matches))
    return rows.filter(~is_test), rows.filter(is_test)


def situation_inputs(split, rows, with_form):
    """One split's inputs without the item, and the column names."""
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    situation = [i for i, group in enumerate(columns["groups"]) if group != "item"]
    inputs, _, match_ids = load_split(split)
    assert (rows["match_id"].to_numpy() == match_ids).all(), "rerun build_records.py"
    inputs, names = inputs[:, situation], [columns["columns"][i] for i in situation]
    if with_form:
        form = rows.select(FORM_COLUMNS).to_numpy().astype(np.float32)
        inputs = sparse.hstack([inputs, sparse.csr_matrix(form)], format="csr")
        names = names + FORM_COLUMNS
    return inputs, names


def progress(label, start):
    """Print the tree count and time every 50 trees."""
    def callback(env):
        if (env.iteration + 1) % 50 == 0:
            error = f", error {env.evaluation_result_list[0][2]:.4f}" if env.evaluation_result_list else ""
            print(f"    {label}: {env.iteration + 1} trees{error} "
                  f"({(time.time() - start) / 60:.1f} min)", flush=True)
    return callback


def set_target(dataset, labels):
    """Use the same rows with other labels. Rows without one don't count."""
    dataset.set_label(np.nan_to_num(labels))
    dataset.set_weight((~np.isnan(labels)).astype(np.float32))


def train_target(target, name, data, labels, test_labels, choose):
    """Train one baseline (a model per half) and save its predictions."""
    halves, stopping, train_inputs, test_inputs, half = data
    start = time.time()
    settings = SETTINGS | {"objective": "binary" if target == "won" else "regression"}
    set_target(stopping, test_labels[choose])
    train_predicted = np.zeros(len(labels), np.float32)
    test_predicted = np.zeros(len(test_labels), np.float32)
    for i, dataset in enumerate(halves):
        set_target(dataset, labels[half == i])
        booster = lgb.train(settings, dataset, MAX_TREES, valid_sets=[stopping],
                            callbacks=[progress(f"half {i + 1}/2", start),
                                       lgb.early_stopping(20, verbose=False)])
        train_predicted[half != i] = booster.predict(train_inputs[half != i])
        test_predicted += booster.predict(test_inputs) / 2

    check = ~choose & ~np.isnan(test_labels)
    error = np.mean((test_labels[check] - test_predicted[check]) ** 2)
    np.save(TRIALS_DIR / f"{name}_train.npy", train_predicted)
    np.save(TRIALS_DIR / f"{name}_test.npy", test_predicted)  # last: the sign it finished
    print(f"  {name}: R² {1 - error / np.var(test_labels[check]):.4f}, "
          f"{(time.time() - start) / 60:.1f} min", flush=True)


def main():
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, test_rows = load_outcomes()
    half = match_folds(train_rows["match_id"].to_numpy(), 2, seed=0)
    choose = match_folds(test_rows["match_id"].to_numpy(), 2, seed=0) == 0
    total = sum(len(targets) for targets in JOBS.values())

    number = 0
    for kind, targets in JOBS.items():
        left = [t for t in targets if not (TRIALS_DIR / f"{kind}_{t}_test.npy").exists()]
        number += len(targets) - len(left)
        if not left:
            continue
        print(f"Loading the {kind} inputs (~1 min)...", flush=True)
        train_inputs, names = situation_inputs("train", train_rows, kind == "form")
        test_inputs, _ = situation_inputs("test", test_rows, kind == "form")

        def dataset(inputs, reference=None):
            return lgb.Dataset(inputs, np.zeros(inputs.shape[0]), feature_name=names,
                               categorical_feature=["hero"], params=SETTINGS,
                               reference=reference).construct()

        first = dataset(train_inputs[half == 0])
        halves = [first, dataset(train_inputs[half == 1], first)]
        stopping = dataset(test_inputs[choose], first)
        for target in left:
            number += 1
            print(f"[{number}/{total}] {kind}_{target}", flush=True)
            labels, test_labels = (rows[target].cast(pl.Float32).to_numpy()
                                   for rows in (train_rows, test_rows))
            train_target(target, f"{kind}_{target}",
                         (halves, stopping, train_inputs, test_inputs, half),
                         labels, test_labels, choose)
    print("All baselines are done. Next: uv run python src/model2/trial_items.py")


if __name__ == "__main__":
    main()
