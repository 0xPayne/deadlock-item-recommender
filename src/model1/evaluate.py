# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Is Model 1 better than just recommending popular items?

On the test matches, checks how often the item the player bought is in the
top 1, 5 and 10 of:

    popular for the hero           what players of that hero buy most
    popular for the hero and time  the same, in that 5 minutes of the game
    Model 1                        a version that never saw the test matches

None of them recommend items the player can't buy.

Saves results/model1/popularity.csv.

Example:
    uv run python src/model1/evaluate.py
"""
import numpy as np
import torch

from data_retrieval.common import write_csv
from model1.model import load_model, recommend
from model1.train import RESULTS_DIR, TRAINING_DIR, macro_f1

RUN = "mlp_1024-1024-512_lr0.0003_seed0"
BATCH = 65536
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
    for start in range(0, len(test_groups), BATCH):
        rows = slice(start, start + BATCH)
        scores = np.where(blocked[rows], -1, counts[test_groups[rows]])
        top.append(np.argsort(-scores, axis=1, kind="stable")[:, :10])
    return np.concatenate(top)


def model_top10(model, test):
    top = []
    for start in range(0, len(test["label"]), BATCH):
        flags, numbers, blocked = (torch.from_numpy(test[key][start:start + BATCH])
                                   for key in ["flags", "numbers", "blocked"])
        top.append(recommend(model, flags, numbers, blocked.bool(), k=10).indices.numpy())
    return np.concatenate(top)


def main():
    model, lookups = load_model(RESULTS_DIR / RUN / "model.pt")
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
        "Model 1": model_top10(model, test)}

    table = []
    for method, top in methods.items():
        hits = top == bought[:, None]
        f1 = macro_f1(torch.from_numpy(top[:, 0]), torch.from_numpy(bought), len(lookups["item_ids"]))
        table.append({"method": method,
                      **{f"top{k}": round(hits[:, :k].any(axis=1).mean(), 4) for k in [1, 5, 10]},
                      "macro_f1": round(f1, 4)})
        print("  ".join(f"{key} {value}" for key, value in table[-1].items()))
    write_csv(RESULTS_DIR / "popularity.csv", table)


if __name__ == "__main__":
    main()
