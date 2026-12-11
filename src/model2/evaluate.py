# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers
"""Check if Model 2 helps, using matches it never trained on."""
import json
from collections import Counter

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import TRAINING_DIR
from model2.features import column_names, item_table, to_dicts
from model2.moves import STRONG_SIGNAL, decide_order
from model2.train import MODEL_PATH, load_records, split_in_half

BATCH_SIZE = 4000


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
    orders = np.tile(np.arange(10), (len(top10), 1))
    reasons = Counter()

    # A list can only change if an item scores clearly higher than the one above it
    can_change = np.flatnonzero(np.diff(scores, axis=1).max(axis=1) >= STRONG_SIGNAL)
    for start in range(0, len(can_change), BATCH_SIZE):
        batch = can_change[start:start + BATCH_SIZE]
        candidates = with_items(inputs[np.repeat(batch, 10)], top10[batch].ravel(), table)
        values = candidates[:, used].toarray()
        shap = model.predict(values, pred_contrib=True)[:, :-1]
        for n, row in enumerate(batch):
            # Every list is 10 rows of the batch
            ten = slice(10 * n, 10 * n + 10)
            list_ids = [item_ids[i] for i in top10[row]]
            orders[row], moved = decide_order(list_ids, scores[row], to_dicts(columns, shap[ten]),
                                              to_dicts(columns, values[ten]))
            for sentence, _ in moved.values():
                reasons[sentence.split(" your ")[0]] += 1
    return orders, reasons


def bought_ranks(top10, bought, scores, orders):
    """Where each order ranked the item bought (0 = first, 10 = not in the list)."""
    is_bought = top10 == bought[:, None]
    in_list = is_bought.any(axis=1)
    bought_score = (scores * is_bought).sum(axis=1)[:, None]

    by_model1 = is_bought.argmax(axis=1)
    by_score = (scores > bought_score).sum(axis=1)
    reranked = np.take_along_axis(is_bought, orders, axis=1).argmax(axis=1)
    return [np.where(in_list, rank, 10) for rank in [by_model1, by_score, reranked]]


def compare(results, group, other, matches):
    """Average result of group minus other, and its margin of 2 standard errors."""
    difference = results[group].mean() - results[other].mean()
    # Added up per match, since purchases in a match aren't independent
    influence = np.zeros(len(results))
    influence[group] += (results[group] - results[group].mean()) / group.sum()
    influence[other] -= (results[other] - results[other].mean()) / other.sum()
    return difference, 2 * np.sqrt((np.bincount(matches, influence) ** 2).sum())


def compare_groups(fights, wins, matches, groups):
    """Print and return how much better the first group of each pair did."""
    print(f"\n{'':<24}{'fights':<20}win rate (points)")
    results = {}
    for name, (group, other) in groups.items():
        fight, fight_margin = compare(fights, group, other, matches)
        win, win_margin = compare(wins, group, other, matches)
        fight_text = f"{fight:+.3f} +- {fight_margin:.3f}"
        print(f"{name:<24}{fight_text:<20}{win:+.2f} +- {win_margin:.2f}")
        results[name] = {"fights": [float(fight), float(fight_margin)],
                         "win points": [float(win), float(win_margin)]}
    return results


def main():
    lookups = json.loads((TRAINING_DIR / "lookups.json").read_text())
    table = item_table(tuple(lookups["item_ids"]))
    inputs, test = load_records("test")
    leftovers = np.load(TRAINING_DIR / "model_2_leftovers.npz")

    # The half of the matches that train.py didn't use for early stopping
    unused = split_in_half(test["match_id"])[test["sample"]] == 1
    rows, top10 = test["sample"][unused], test["top10"][unused]
    inputs = inputs[rows]
    bought = inputs[:, 1].toarray().ravel().astype(int)
    _, matches = np.unique(test["match_id"][rows], return_inverse=True)
    fights, wins = leftovers["fights"][rows], 100 * leftovers["won"][rows]

    model = lgb.Booster(model_file=TRAINING_DIR / "model_2_eval.txt")
    used = [column_names(lookups).index(name) for name in model.feature_name()]
    scores = np.column_stack([model.predict(with_items(inputs, top10[:, i], table)[:, used])
                              for i in range(10)])
    orders, reasons = rerank_all(model, inputs, top10, scores, lookups)
    model1_rank, score_rank, new_rank = bought_ranks(top10, bought, scores, orders)

    summary = {"purchases": len(rows),
               "lists changed": float((orders != np.arange(10)).any(axis=1).mean()),
               "new first item": float((orders[:, 0] != 0).mean()),
               "bought item is first": float((new_rank == 0).mean()),
               "bought item in top 5": float((new_rank < 5).mean())}
    for name, value in summary.items():
        print(f"{name:<24}{value:,.4g}")

    summary |= compare_groups(fights, wins, matches, {
        "moves: up vs passed": (new_rank < model1_rank, new_rank > model1_rank),
        "ranking: 1-3 vs 8-10": (score_rank < 3, (score_rank >= 7) & (score_rank < 10)),
        "Model 1 top 1 vs not": (model1_rank < 1, model1_rank >= 1),
        "Model 1 top 5 vs not": (model1_rank < 5, model1_rank >= 5),
        "reranked top 1 vs not": (new_rank < 1, new_rank >= 1),
        "reranked top 5 vs not": (new_rank < 5, new_rank >= 5)})

    print("\nReasons:")
    summary["reasons"] = {reason: count / reasons.total() for reason, count in reasons.most_common()}
    for reason, share in summary["reasons"].items():
        print(f"  {share:.1%} {reason}")
    (MODEL_PATH.parent / "evaluation.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
