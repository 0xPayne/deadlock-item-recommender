# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers
"""Compare Model 1 with recommending popular items."""
import numpy as np
import torch

from data_retrieval.common import TRAINING_DIR, write_csv
from model1.model import RESULTS_DIR, TEST_MODEL, load_model, recommend
from model1.train import TEST_BATCH_SIZE, macro_f1

STAGES = 9  # 0-5 minutes, 5-10, ..., 40+


def hero_and_stage(data, lookups):
    """Each purchase's hero, and its hero + 5-minute stage, as group numbers."""
    hero = data["flags"][:, :len(lookups["hero_ids"])].argmax(axis=1)
    minutes = data["numbers"][:, 0] * lookups["number_std"][0] + lookups["number_mean"][0]
    stage = np.clip(minutes // 5, 0, STAGES - 1).astype(int)
    return hero, hero * STAGES + stage


def popular_top10(train_groups, train_bought, test_groups, blocked):
    """The 10 items bought most in each test purchase's group."""
    num_items = blocked.shape[1]
    counts = np.zeros((train_groups.max() + 1, num_items), int)
    np.add.at(counts, (train_groups, train_bought), 1)
    top = []
    for start in range(0, len(test_groups), TEST_BATCH_SIZE):
        batch = slice(start, start + TEST_BATCH_SIZE)
        scores = np.where(blocked[batch], -1, counts[test_groups[batch]])
        top.append(np.argsort(-scores, axis=1, kind="stable")[:, :10])
    return np.concatenate(top)


def model_top10(model, test):
    top = []
    for start in range(0, len(test["label"]), TEST_BATCH_SIZE):
        batch = slice(start, start + TEST_BATCH_SIZE)
        flags, numbers, blocked = (torch.from_numpy(test[key][batch])
                                   for key in ["flags", "numbers", "blocked"])
        top.append(recommend(model, flags, numbers, blocked.bool(), k=10).indices.numpy())
    return np.concatenate(top)


def main():
    model, lookups = load_model(TEST_MODEL)
    train = np.load(TRAINING_DIR / "model_1_train.npz")
    test = dict(np.load(TRAINING_DIR / "model_1_test.npz"))
    train_bought, bought = train["label"].astype(int), test["label"].astype(int)
    train_hero, train_hero_stage = hero_and_stage(train, lookups)
    hero, hero_stage = hero_and_stage(test, lookups)

    methods = {
        "popular for the hero":
            popular_top10(train_hero, train_bought, hero, test["blocked"]),
        "popular for the hero and time":
            popular_top10(train_hero_stage, train_bought, hero_stage, test["blocked"]),
        "Model 1": model_top10(model, test),
    }

    table = []
    for method, top in methods.items():
        correct = top == bought[:, None]
        row = {"method": method}
        for k in [1, 5, 10]:
            row[f"top{k}"] = round(correct[:, :k].any(axis=1).mean(), 4)
        f1 = macro_f1(torch.from_numpy(top[:, 0]), torch.from_numpy(bought), len(lookups["item_ids"]))
        row["macro_f1"] = round(f1, 4)
        table.append(row)
        print("  ".join(f"{key} {value}" for key, value in row.items()))
    write_csv(RESULTS_DIR / "popularity.csv", table)


if __name__ == "__main__":
    main()
