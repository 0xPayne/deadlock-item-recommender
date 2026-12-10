# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Try new labels and inputs for Model 2's item model and compare them with
the current one (run trial_baselines.py first).

Labels (what is left after the baseline), over 2 or 4 minutes:
    fights  attack + defence, without objectives and souls
    role    attack for damage items, defence for defensive items, a mix for
            items that do both (by their tags)
Inputs:
    all     every situation column
    player  only what a player would act on: damage being taken, the enemies'
            builds, healing, stuns and resists, your build, ahead / behind

Every version is judged on the same test purchases and the same results,
whatever it trained on. "choose" is for picking the winner, "confirm" for
the numbers to report. Finished versions are skipped. ~10-15 minutes.

Saves data/training/trials/items/<name>.txt and results/model2/trials.csv.

Example:
    uv run python src/model2/trial_items.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import sparse

from data_retrieval.common import ROOT_DIR, write_csv
from model2.common import compare, reorder
from model2.features import TAGS, item_table
from model2.train import RESULTS_DIR, TRAINING_DIR, grouped_constraints, load_split
from model2.train_baseline import match_folds
from model2.trial_baselines import TRIALS_DIR, load_outcomes

ITEMS_DIR = TRIALS_DIR / "items"
CURRENT = RESULTS_DIR / "gbt_63leaves_lr0.05_min1000_grouped_seed0" / "model.txt"
CHANGED_LISTS = 0.124  # every version's cutoff changes as many lists as today's
ATTACK_TAGS = ["gun_damage", "spirit_damage", "fire_rate_ammo", "resist_shred", "cooldown_duration"]
DEFENCE_TAGS = ["bullet_resist", "spirit_resist", "melee_resist", "health_shield",
                "healing_lifesteal", "cleanse"]

# (baseline kind, label, minutes, inputs)
VERSIONS = [("plain", "fights", 2, "all"),
            ("form", "fights", 2, "all"), ("form", "fights", 4, "all"),
            ("form", "role", 2, "all"), ("form", "role", 4, "all"),
            ("form", "fights", 2, "player"), ("form", "fights", 4, "player"),
            ("form", "role", 2, "player"), ("form", "role", 4, "player")]

# The "player" inputs. Each group is one thing a player could say, and a tree
# branch combines the item with one group only, so each group's SHAP value
# answers "how much does THIS make the item better here?"
PLAYER_GROUPS = {
    "damage_taken": ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
                     "recent_gun_share", "recent_spirit_share", "recent_melee_share"],
    "enemy_builds": ["enemy_souls_weapon", "enemy_souls_spirit", "enemy_souls_vitality"],
    "enemy_healing": ["enemy_healing_lifesteal"],
    "enemy_control": ["enemy_crowd_control"],
    "enemy_resists": ["enemy_bullet_resist", "enemy_spirit_resist", "enemy_health_shield"],
    "enemy_anti_heal": ["enemy_anti_heal"],
    "survival": ["health_share", "deaths"],
    "game_state": ["game_minutes", "net_worth_lead", "log_net_worth"],
    "your_hero": ["hero"],
}


def player_group(name):
    """The player group of a situation column, or None if it isn't used."""
    if name.startswith(("my_", "items_")):
        return "your_build"
    if name.startswith("enemy_hero_ids_"):
        return "enemy_heroes"
    return next((group for group, columns in PLAYER_GROUPS.items() if name in columns), None)


def choose_columns(kind, columns):
    """The column indexes a version uses, and each one's group."""
    if kind == "all":
        return list(range(len(columns["columns"]))), columns["groups"]
    groups = ["item" if group == "item" else player_group(name)
              for name, group in zip(columns["columns"], columns["groups"])]
    used = [i for i, group in enumerate(groups) if group]
    return used, [groups[i] for i in used]


def attack_share(item_ids):
    """Per item: 1 = only attack tags, 0 = only defence tags, 0.5 = even or neither."""
    tags = item_table(tuple(item_ids))[:, -len(TAGS):]
    attack = tags[:, [TAGS.index(tag) for tag in ATTACK_TAGS]].sum(axis=1)
    defence = tags[:, [TAGS.index(tag) for tag in DEFENCE_TAGS]].sum(axis=1)
    total = attack + defence
    return np.where(total > 0, attack / np.maximum(total, 1), 0.5)


def leftover(rows, split, kind, part):
    return (rows[part].cast(pl.Float32).to_numpy()
            - np.load(TRIALS_DIR / f"{kind}_{part}_{split}.npy"))


def make_label(rows, split, bought, shares, kind, label, minutes):
    attack = leftover(rows, split, kind, f"attack_{minutes}")
    defence = leftover(rows, split, kind, f"defence_{minutes}")
    if label == "fights":
        return attack + defence
    share = shares[bought]
    return 2 * (share * attack + (1 - share) * defence)


def item_settings(groups):
    return {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
            "min_data_in_leaf": 1000, "max_bin": 63, "bagging_fraction": 0.8,
            "bagging_freq": 1, "feature_fraction": 0.8, "seed": 0, "verbose": -1,
            "interaction_constraints": grouped_constraints(groups)}


def train_version(version, train, test, columns, choose):
    """Train one item model, stopping on the "choose" half."""
    (inputs, labels), (test_inputs, test_labels) = train, test
    used, groups = choose_columns(version[3], columns)
    names = [columns["columns"][i] for i in used]
    known = ~np.isnan(labels)
    stop_on = choose & ~np.isnan(test_labels)
    dataset = lgb.Dataset(inputs[:, used], np.nan_to_num(labels), weight=known.astype(np.float32),
                          feature_name=names, categorical_feature=["hero", "item"])
    return lgb.train(item_settings(groups), dataset, 1000,
                     valid_sets=[lgb.Dataset(test_inputs[stop_on][:, used], test_labels[stop_on],
                                             reference=dataset)],
                     callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(100)])


def score_candidates(booster, used, inputs, top, item_columns, table):
    """The model's score of all 10 candidates for every row: the same
    situation with the item's columns swapped."""
    order = np.argsort(np.r_[item_columns, [i for i in range(inputs.shape[1])
                                            if i not in item_columns]])
    situation = inputs[:, [i for i in range(inputs.shape[1]) if i not in item_columns]]
    scores = []
    for j in range(top.shape[1]):
        item = sparse.csr_matrix(np.column_stack([top[:, j], table[top[:, j]]]).astype(np.float32))
        swapped = sparse.hstack([item, situation], format="csr")[:, order]
        scores.append(booster.predict(swapped[:, used]))
    return np.stack(scores, axis=1)


def judge(name, scores, top, bought, results, matches, halves):
    """Two questions, for each half of the test matches:
    ranking  did items it ranked 1-3 go better than ones it ranked 8-10?
    moves    did items it moved up go better than the ones they passed?"""
    found = top == bought[:, None]
    in_list = found.any(axis=1)
    own = np.where(in_list, (scores * found).sum(axis=1), np.nan)
    rank = (scores > own[:, None]).sum(axis=1) + 1
    cutoff = np.quantile(np.diff(scores, axis=1).max(axis=1), 1 - CHANGED_LISTS)
    new_rank = np.argsort([reorder(10, lambda i, j: row[i] - row[j] >= cutoff)
                           for row in scores], axis=1)
    change = np.where(in_list, ((np.arange(10) - new_rank) * found).sum(axis=1), 0)

    row = {"version": name, "cutoff": round(float(cutoff), 3)}
    for half, keep in halves.items():
        ranking = [(keep & in_list & (rank <= 3), 1), (keep & in_list & (rank >= 8), -1)]
        moves = [(keep & (change > 0), 1), (keep & (change < 0), -1)]
        for question, groups in [("ranking", ranking), ("moves", moves)]:
            for result, values in results.items():
                value, margin = compare(values, groups, matches)
                row[f"{half}_{question}_{result}"] = round(float(value), 4)
                row[f"{half}_{question}_{result}_margin"] = round(float(margin), 4)
    return row


def print_table(table, half):
    print(f"\n=== {half} half: +- is the margin, smaller than it = can't tell from luck ===")
    for question, title in [("ranking", "ranked 1-3 minus ranked 8-10"),
                            ("moves", "moved up minus passed (the website's rule)")]:
        print(f"\n{title}\n{'':<24}{'win rate (points)':<20}{'fights, 2 min':<20}{'impact, 2 min'}")
        for row in table:
            cells = []
            for result, scale in [("win", 100), ("fights", 1), ("impact", 1)]:
                key = f"{half}_{question}_{result}"
                cells.append(f"{scale * row[key]:+.3f} +- {scale * row[key + '_margin']:.3f}")
            print(f"{row['version']:<24}" + "".join(f"{cell:<20}" for cell in cells))


def main():
    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    if not (TRIALS_DIR / "top10.npz").exists():
        print("Getting Model 1's top 10 (~1 min)...", flush=True)
        subprocess.run([sys.executable, Path(__file__).parent / "trial_top10.py"], check=True)

    print("Loading records...", flush=True)
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    item_ids = json.loads((TRAINING_DIR / "lookups.json").read_text())["item_ids"]
    train_rows, test_rows = load_outcomes()
    inputs, _, _ = load_split("train")
    test_inputs, test_impact, test_matches = load_split("test")
    item = columns["columns"].index("item")
    bought, test_bought = (matrix[:, item].toarray().ravel().astype(int)
                           for matrix in (inputs, test_inputs))
    shares = attack_share(item_ids)
    choose = match_folds(test_matches, 2, seed=0) == 0

    # 1. Train
    boosters = {"current": (lgb.Booster(model_file=CURRENT), "all")}
    for version in VERSIONS:
        kind, label, minutes, columns_used = version
        name = f"{label}_{minutes}min_{kind}_{columns_used}"
        path = ITEMS_DIR / f"{name}.txt"
        if not path.exists():
            print(f"[{len(boosters)}/{len(VERSIONS)}] {name}", flush=True)
            start = time.time()
            labels = make_label(train_rows, "train", bought, shares, kind, label, minutes)
            test_labels = make_label(test_rows, "test", test_bought, shares, kind, label, minutes)
            booster = train_version(version, (inputs, labels), (test_inputs, test_labels),
                                    columns, choose)
            booster.save_model(path, num_iteration=booster.best_iteration)
            print(f"  {booster.best_iteration} trees, {(time.time() - start) / 60:.1f} min")
        boosters[name] = (lgb.Booster(model_file=path), columns_used)
    del inputs

    # 2. Compare, on results no version was picked for
    file = np.load(TRIALS_DIR / "top10.npz")
    sample, top = file["sample"], file["top"]
    situation = [i for i, group in enumerate(columns["groups"]) if group != "item"]
    item_columns = [i for i, group in enumerate(columns["groups"]) if group == "item"]
    baseline = lgb.Booster(model_file=RESULTS_DIR / "baseline" / "model.txt")
    inputs, rows = test_inputs[sample], test_rows[sample]
    results = {
        "win": rows["won"].to_numpy() - np.load(TRIALS_DIR / "form_won_test.npy")[sample],
        "fights": (leftover(test_rows, "test", "form", "attack_2")
                   + leftover(test_rows, "test", "form", "defence_2"))[sample],
        "impact": test_impact[sample] - baseline.predict(inputs[:, situation])}
    matches = np.unique(test_matches[sample], return_inverse=True)[1]
    halves = {"choose": choose[sample], "confirm": ~choose[sample]}

    table = []
    for name, (booster, columns_used) in boosters.items():
        print(f"Comparing {name}...", flush=True)
        used, _ = choose_columns(columns_used, columns)
        scores = score_candidates(booster, used, inputs, top, item_columns,
                                  item_table(tuple(item_ids)))
        table.append(judge(name, scores, top, test_bought[sample], results, matches, halves))
    for half in halves:
        print_table(table, half)
    write_csv(ROOT_DIR / "results" / "model2" / "trials.csv", table)


if __name__ == "__main__":
    main()
