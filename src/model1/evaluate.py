# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""How much better is Model 1 than just recommending popular items?

Compares, on the test matches, how often the item really bought is in the
top 1 / 5 / 10 of:
    popular for the hero            the items most bought on that hero
    popular for the hero and time   ... in the same 5 minutes of the game
    Model 1                         a sweep run that never saw the test
                                    matches (results/final trained on them)

The popular items are counted on the training matches. Like Model 1, they
skip items the player can't buy (already owned, or part of an owned item).

Saves results/popularity.csv.

Example:
    uv run python src/model1/evaluate.py
"""
import argparse

import numpy as np
import torch

from data_retrieval.common import ROOT_DIR, write_csv
from model1.model import load_model, recommend
from model1.train import TRAINING_DIR, macro_f1

RUN = "mlp_1024-1024-512_lr0.0003_seed0"
BATCH = 65536
STAGE_MINUTES = 5
NUM_STAGES = 9  # 0-5, 5-10, ..., 40+


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Model 1 with popular items.")
    parser.add_argument("--run", default=RUN, help="folder name in results/")
    return parser.parse_args()


def hero_and_stage(file, lookups):
    """Each row's hero index and 5-minute stage."""
    hero = file["flags"][:, :len(lookups["hero_ids"])].argmax(axis=1)  # one-hot comes first
    minutes = file["numbers"][:, 0] * lookups["number_std"][0] + lookups["number_mean"][0]
    return hero, np.clip(minutes // STAGE_MINUTES, 0, NUM_STAGES - 1).astype(int)


def count_bought(groups, items, num_groups, num_items):
    """counts[group, item] = how often the item was bought in that group."""
    return np.bincount(groups * num_items + items,
                       minlength=num_groups * num_items).reshape(num_groups, num_items)


def popular_top(counts, groups, blocked):
    """The 10 most bought items of each row's group, skipping blocked ones."""
    tops = []
    for start in range(0, len(groups), BATCH):
        rows = slice(start, start + BATCH)
        scores = np.where(blocked[rows], -1, counts[groups[rows]])
        tops.append(np.argsort(-scores, axis=1, kind="stable")[:, :10])
    return np.concatenate(tops)


def model_top(model, test):
    tops = []
    for start in range(0, len(test["label"]), BATCH):
        rows = slice(start, start + BATCH)
        _, top = recommend(model, torch.from_numpy(test["flags"][rows]),
                           torch.from_numpy(test["numbers"][rows]),
                           torch.from_numpy(test["blocked"][rows]).bool(), k=10)
        tops.append(top.numpy())
    return np.concatenate(tops)


def measure(name, top, bought, num_items):
    hits = top == bought[:, None]
    f1 = macro_f1(torch.from_numpy(top[:, 0]).long(), torch.from_numpy(bought).long(), num_items)
    return {"method": name, "top1": round(hits[:, 0].mean(), 4),
            "top5": round(hits[:, :5].any(axis=1).mean(), 4),
            "top10": round(hits.any(axis=1).mean(), 4), "macro_f1": round(f1, 4)}


def main():
    args = parse_args()
    model, lookups = load_model(ROOT_DIR / "results" / args.run / "model.pt")
    num_heroes, num_items = len(lookups["hero_ids"]), len(lookups["item_ids"])

    train = np.load(TRAINING_DIR / "model_1_train.npz")
    hero, stage = hero_and_stage(train, lookups)
    items = train["label"].astype(int)
    by_hero = count_bought(hero, items, num_heroes, num_items)
    by_hero_stage = count_bought(hero * NUM_STAGES + stage, items, num_heroes * NUM_STAGES, num_items)

    file = np.load(TRAINING_DIR / "model_1_test.npz")
    test = {key: file[key] for key in ["flags", "numbers", "label", "blocked"]}
    hero, stage = hero_and_stage(test, lookups)
    blocked, bought = test["blocked"].astype(bool), test["label"].astype(int)

    table = [measure(name, top, bought, num_items) for name, top in [
        ("popular for the hero", popular_top(by_hero, hero, blocked)),
        ("popular for the hero and time",
         popular_top(by_hero_stage, hero * NUM_STAGES + stage, blocked)),
        ("Model 1", model_top(model, test))]]

    print(f"Test purchases: {len(bought):,}\n\n{'':<32}{'top 1':<8}{'top 5':<8}{'top 10':<8}macro F1")
    for row in table:
        print(f"{row['method']:<32}{row['top1']:<8.1%}{row['top5']:<8.1%}{row['top10']:<8.1%}"
              f"{row['macro_f1']:.3f}")
    write_csv(ROOT_DIR / "results" / "popularity.csv", table)


if __name__ == "__main__":
    main()
