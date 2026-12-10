# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Check if Model 2 helps, using matches it never trained on. Run train.py first.

Compares how real purchases turned out:

    moves    items Model 2 moved up vs items it moved down
    ranking  items it ranked 1-3 vs 8-10
    top 1/5  items in our top 1 / 5 vs other items

If a difference is smaller than its +- margin, it could just be luck. Players
picked these items themselves, so this can't prove the item was the cause.

Takes about 4 minutes. Saves results/model2/v3/evaluation.json.

Example:
    uv run python src/model2/evaluate.py
"""
import json
from collections import Counter

import lightgbm as lgb
import numpy as np
from scipy import sparse

from model2.features import column_names, item_table
from model2.moves import STRONG_SIGNAL, decide_order
from model2.train import MODEL_PATH, TRAINING_DIR, load_records, split_in_half

BATCH = 4000


def with_items(inputs, items, table):
    """The same situations with other items: swaps the item's columns."""
    item = np.column_stack([items, table[items]]).astype(np.float32)
    after_item = 1 + item.shape[1]
    return sparse.hstack([inputs[:, :1], sparse.csr_matrix(item), inputs[:, after_item:]],
                         format="csr")


def rerank_all(model, inputs, top10, scores, lookups):
    """The website's order for every list, and how often it gives each reason."""
    item_ids, table = lookups["item_ids"], item_table(tuple(lookups["item_ids"]))
    columns = model.feature_name()
    used = [column_names(lookups).index(name) for name in columns]
    orders, reasons = np.tile(np.arange(10), (len(top10), 1)), Counter()

    # A list can only change if an item scores clearly higher than the one above it
    can_change = np.flatnonzero(np.diff(scores, axis=1).max(axis=1) >= STRONG_SIGNAL)
    for start in range(0, len(can_change), BATCH):
        rows = can_change[start:start + BATCH]
        candidates = with_items(inputs[np.repeat(rows, 10)], top10[rows].ravel(), table)
        values = candidates[:, used].toarray()
        shap = model.predict(values, pred_contrib=True)[:, :-1]
        for n, row in enumerate(rows):
            ten = slice(10 * n, 10 * n + 10)
            orders[row], moved = decide_order([item_ids[i] for i in top10[row]], scores[row],
                                              [dict(zip(columns, line))
                                               for line in shap[ten].tolist()],
                                              [dict(zip(columns, line)) for line in values[ten].tolist()])
            reasons.update(text.split(" your ")[0] for text, _ in moved.values())
    return orders, reasons


def compare(results, group, other, matches):
    """Average result of group minus other, and its +- margin: 2 standard
    errors, counted per match since purchases in a match aren't independent."""
    difference = results[group].mean() - results[other].mean()
    influence = np.zeros(len(results))
    influence[group] += (results[group] - results[group].mean()) / group.sum()
    influence[other] -= (results[other] - results[other].mean()) / other.sum()
    return difference, 2 * np.sqrt((np.bincount(matches, influence) ** 2).sum())


def main():
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    table = item_table(tuple(lookups["item_ids"]))
    inputs, test = load_records("test")
    leftovers = np.load(TRAINING_DIR / "model_2_leftovers.npz")

    # The half of the matches that train.py didn't use for early stopping
    unused = split_in_half(test["match_id"])[test["sample"]] == 1
    rows, top10 = test["sample"][unused], test["top10"][unused]
    inputs = inputs[rows]
    matches = np.unique(test["match_id"][rows], return_inverse=True)[1]
    fights, wins = leftovers["fights"][rows], 100 * leftovers["won"][rows]
    bought = inputs[:, 1].toarray().ravel().astype(int)

    model = lgb.Booster(model_file=TRAINING_DIR / "model_2_eval.txt")
    used = [column_names(lookups).index(name) for name in model.feature_name()]
    scores = np.column_stack([model.predict(with_items(inputs, top10[:, i], table)[:, used])
                              for i in range(10)])
    orders, reasons = rerank_all(model, inputs, top10, scores, lookups)

    # Where each model ranked the item bought (0 = first, 10 = not in the top 10)
    is_bought = top10 == bought[:, None]
    in_list = is_bought.any(axis=1)
    model1_rank = np.where(in_list, is_bought.argmax(axis=1), 10)
    new_rank = np.where(in_list, np.take_along_axis(is_bought, orders, axis=1).argmax(axis=1), 10)
    score_rank = np.where(
        in_list, (scores > (scores * is_bought).sum(axis=1)[:, None]).sum(axis=1), 10)

    summary = {"purchases": len(rows),
               "lists changed": float((orders != np.arange(10)).any(axis=1).mean()),
               "new first item": float((orders[:, 0] != 0).mean()),
               "bought item is first": float((new_rank == 0).mean()),
               "bought item in top 5": float((new_rank < 5).mean())}
    groups = {"moves: up vs passed": (new_rank < model1_rank, new_rank > model1_rank),
              "ranking: 1-3 vs 8-10": (score_rank < 3, (score_rank >= 7) & in_list),
              "Model 1 top 1 vs not": (model1_rank < 1, model1_rank >= 1),
              "Model 1 top 5 vs not": (model1_rank < 5, model1_rank >= 5),
              "reranked top 1 vs not": (new_rank < 1, new_rank >= 1),
              "reranked top 5 vs not": (new_rank < 5, new_rank >= 5)}
    for name, value in summary.items():
        print(f"{name:<24}{value:,.4g}")
    print(f"\n{'':<24}{'fights':<20}win rate (points)")
    for name, (group, other) in groups.items():
        fight, fight_margin = compare(fights, group, other, matches)
        win, win_margin = compare(wins, group, other, matches)
        print(f"{name:<24}{
              f'{fight:+.3f} +- {fight_margin:.3f}':<20}{win:+.2f} +- {win_margin:.2f}")
        summary[name] = {"fights": [float(fight), float(fight_margin)],
                         "win points": [float(win), float(win_margin)]}

    print("\nReasons:")
    summary["reasons"] = {}
    for text, count in reasons.most_common():
        summary["reasons"][text] = count / reasons.total()
        print(f"  {count / reasons.total():.1%} {text}")
    (MODEL_PATH.parent / "evaluation.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
