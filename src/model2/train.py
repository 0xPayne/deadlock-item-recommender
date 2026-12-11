# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers
"""Train Model 2, which learns how much an item helps in the next 2 minutes."""
import json

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import ROOT_DIR, TRAINING_DIR
from model2.build_outcomes import FORM_COLUMNS
from model2.features import column_group, column_names

MODEL_PATH = ROOT_DIR / "results" / "model2" / "v3" / "model.txt"

SETTINGS = {"num_leaves": 63, "max_bin": 63, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": 0, "verbose": -1}
EXPECTED_SETTINGS = SETTINGS | {"learning_rate": 0.1, "min_data_in_leaf": 500,
                                "feature_fraction": 0.5}
ITEM_SETTINGS = SETTINGS | {"learning_rate": 0.05, "min_data_in_leaf": 1000,
                            "feature_fraction": 0.8, "objective": "regression"}
MAX_TREES = {"attack": 500, "defence": 300, "won": 300}
ITEM_TREES = 392  # where the error on half the test matches stopped improving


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


def situation_inputs(inputs, form, columns):
    """The inputs that describe the situation, without the item."""
    return sparse.hstack([inputs[:, columns], sparse.csr_matrix(form)], format="csr")


def make_dataset(inputs, names, reference=None):
    """A LightGBM dataset. Its labels are set later, so it can be used for every target."""
    no_labels = np.zeros(inputs.shape[0])
    dataset = lgb.Dataset(inputs, no_labels, reference=reference, feature_name=names,
                          categorical_feature=["hero"], params=EXPECTED_SETTINGS)
    return dataset.construct()


def train_expected_score_models(train, test, names):
    """Predict the results from the situation. Returns what is left over (real - predicted)."""
    train_inputs, train_rows = train
    test_inputs, test_rows = test
    situation = [i for i, name in enumerate(names) if column_group(name) != "item"]
    situation_names = [names[i] for i in situation] + FORM_COLUMNS
    train_inputs = situation_inputs(train_inputs, train_rows["form"], situation)
    test_inputs = situation_inputs(test_inputs, test_rows["form"], situation)

    # Each half is predicted by the model trained on the other half
    half = split_in_half(train_rows["match_id"])
    first = make_dataset(train_inputs[half == 0], situation_names)
    second = make_dataset(train_inputs[half == 1], situation_names, first)
    # Half the test matches, the rest are for evaluate.py
    stop_on = split_in_half(test_rows["match_id"]) == 0
    stopping = make_dataset(test_inputs[stop_on], situation_names, first)

    train_left, test_left = {}, {}
    for target, max_trees in MAX_TREES.items():
        settings = EXPECTED_SETTINGS | {"objective": "binary" if target == "won" else "regression"}
        labels = train_rows[target].astype(np.float32)
        test_labels = test_rows[target].astype(np.float32)
        stopping.set_label(test_labels[stop_on])

        predicted = np.zeros_like(labels)
        test_predicted = np.zeros_like(test_labels)
        for i, dataset in enumerate([first, second]):
            dataset.set_label(labels[half == i])
            model = lgb.train(settings, dataset, max_trees, valid_sets=[stopping],
                              callbacks=[lgb.early_stopping(20, verbose=False)])
            predicted[half != i] = model.predict(train_inputs[half != i])
            test_predicted += model.predict(test_inputs) / 2
            print(f"{target} expected-score model {i + 1}/2: {model.best_iteration} trees", flush=True)
        train_left[target] = labels - predicted
        test_left[target] = test_labels - test_predicted
    return train_left, test_left


def train_item_model(inputs, labels, names):
    """Train the item model, where each branch combines the item with one group of inputs."""
    used = [i for i, name in enumerate(names) if column_group(name)]
    groups = {}
    for position, i in enumerate(used):
        groups.setdefault(column_group(names[i]), []).append(position)
    item = groups.pop("item")
    allowed = [item + columns for columns in groups.values()]
    dataset = lgb.Dataset(inputs[:, used], labels, feature_name=[names[i] for i in used],
                          categorical_feature=["hero", "item"])
    return lgb.train(ITEM_SETTINGS | {"interaction_constraints": allowed}, dataset, ITEM_TREES)


def main():
    names = column_names(json.loads((TRAINING_DIR / "lookups.json").read_text()))
    train, test = load_records("train"), load_records("test")
    left, test_left = train_expected_score_models(train, test, names)
    fights = left["attack"] + left["defence"]
    test_fights = test_left["attack"] + test_left["defence"]
    np.savez(TRAINING_DIR / "model_2_leftovers.npz", fights=test_fights, won=test_left["won"])

    print("Item model for evaluate.py...", flush=True)
    model = train_item_model(train[0], fights, names)
    model.save_model(TRAINING_DIR / "model_2_eval.txt")

    print("Item model for the website...", flush=True)
    all_inputs = sparse.vstack([train[0], test[0]], format="csr")
    all_fights = np.concatenate([fights, test_fights])
    model = train_item_model(all_inputs, all_fights, names)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
