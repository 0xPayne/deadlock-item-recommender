# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Train Model 2: how much does an item help in the next 2 minutes?

1. The baselines guess how the 2 minutes will go without knowing the item,
   since a player who is far ahead does well whatever they buy.
2. The item model learns the rest: how much better or worse it really went.

Saves results/model2/v3/model.txt for the website,
and a version that never saw the test matches for evaluate.py.

Example:
    uv run python src/model2/train.py
"""
import json

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model2.build_outcomes import FORM_COLUMNS
from model2.features import column_group, column_names

TRAINING_DIR = DATA_DIR / "training"
MODEL_PATH = ROOT_DIR / "results" / "model2" / "v3" / "model.txt"

SETTINGS = {"num_leaves": 63, "max_bin": 63, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": 0, "verbose": -1}
BASELINE_SETTINGS = SETTINGS | {"learning_rate": 0.1, "min_data_in_leaf": 500,
                                "feature_fraction": 0.5}
ITEM_SETTINGS = SETTINGS | {"learning_rate": 0.05, "min_data_in_leaf": 1000,
                            "feature_fraction": 0.8, "objective": "regression"}
MAX_TREES = {"attack": 500, "defence": 300, "won": 300}
ITEM_TREES = 392  # where the test error stopped improving


def load_records(split):
    """One split's input matrix and its other arrays."""
    file = dict(np.load(TRAINING_DIR / f"model_2_{split}.npz"))
    inputs = sparse.csr_matrix((file.pop("data"), file.pop("indices"), file.pop("indptr")),
                               shape=file.pop("shape"))
    return inputs, file


def split_in_half(match_ids):
    """0 or 1 for each row; all rows of a match get the same."""
    matches = np.unique(match_ids)
    half = np.random.default_rng(0).permutation(len(matches)) % 2
    return half[np.searchsorted(matches, match_ids)]


def train_baselines(train, test, names):
    """Predict attack, defence and won from the situation. Returns what is
    left over (real - predicted) for the train and the test rows."""
    situation = [i for i, name in enumerate(names) if column_group(name) != "item"]
    inputs, test_inputs = (sparse.hstack([matrix[:, situation], sparse.csr_matrix(rows["form"])],
                                         format="csr") for matrix, rows in [train, test])
    half = split_in_half(train[1]["match_id"])
    # The other half is for evaluate.py
    stop_on = split_in_half(test[1]["match_id"]) == 0

    def dataset(matrix, reference=None):
        return lgb.Dataset(matrix, np.zeros(matrix.shape[0]), reference=reference,
                           feature_name=[names[i] for i in situation] + FORM_COLUMNS,
                           categorical_feature=["hero"], params=BASELINE_SETTINGS).construct()

    first = dataset(inputs[half == 0])
    halves = [first, dataset(inputs[half == 1], first)]
    stopping = dataset(test_inputs[stop_on], first)

    train_left, test_left = {}, {}
    for target, max_trees in MAX_TREES.items():
        labels, test_labels = (rows[target].astype(np.float32) for _, rows in [train, test])
        stopping.set_label(test_labels[stop_on])
        predicted, test_predicted = np.zeros_like(labels), np.zeros_like(test_labels)
        for i in range(2):
            halves[i].set_label(labels[half == i])
            objective = "binary" if target == "won" else "regression"
            model = lgb.train(BASELINE_SETTINGS | {"objective": objective}, halves[i], max_trees,
                              valid_sets=[stopping],
                              callbacks=[lgb.early_stopping(20, verbose=False)])
            predicted[half != i] = model.predict(inputs[half != i])
            test_predicted += model.predict(test_inputs) / 2
            print(f"{target} baseline {i + 1}/2: {model.best_iteration} trees", flush=True)
        train_left[target] = labels - predicted
        test_left[target] = test_labels - test_predicted
    return train_left, test_left


def train_item_model(inputs, labels, names):
    """Each branch of a tree combines the item with ONE group of inputs (e.g.
    your build), so every group's effect can be explained on its own."""
    used = [i for i, name in enumerate(names) if column_group(name)]
    groups = [column_group(names[i]) for i in used]
    item = [i for i, group in enumerate(groups) if group == "item"]
    allowed = [item + [i for i, other in enumerate(groups) if other == group]
               for group in dict.fromkeys(groups) if group != "item"]
    dataset = lgb.Dataset(inputs[:, used], labels, feature_name=[names[i] for i in used],
                          categorical_feature=["hero", "item"])
    return lgb.train(ITEM_SETTINGS | {"interaction_constraints": allowed}, dataset, ITEM_TREES)


def main():
    names = column_names(json.loads((TRAINING_DIR / "lookups.json").read_text()))
    train, test = load_records("train"), load_records("test")
    left, test_left = train_baselines(train, test, names)
    fights, test_fights = left["attack"] + \
        left["defence"], test_left["attack"] + test_left["defence"]
    np.savez(TRAINING_DIR / "model_2_leftovers.npz", fights=test_fights, won=test_left["won"])

    print("Item model for evaluate.py...", flush=True)
    train_item_model(train[0], fights, names).save_model(TRAINING_DIR / "model_2_eval.txt")

    print("Item model for the website...", flush=True)
    everything = sparse.vstack([train[0], test[0]], format="csr")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_item_model(everything, np.concatenate(
        [fights, test_fights]), names).save_model(MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
