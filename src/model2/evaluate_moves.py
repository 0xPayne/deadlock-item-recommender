# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Compare the website's re-ranking with the previous Model 2 (v2), on the
"confirm" half of the test matches, which wasn't used to pick the new one
(run trial_items.py first). Takes ~4 minutes.

    moves       did items it moved up go better than the ones they passed?
    ranking     did items it scored 1-3 go better than ones it scored 8-10?
    difference  new minus previous, on the same purchases

Results are compared with what the situation alone predicts. Players chose
these items themselves, so this shows a link, not that the item caused it.
A result smaller than its +- margin can't be told apart from luck.

Saves results/model2/v3/comparison.json.

Example:
    uv run python src/model2/evaluate_moves.py
"""
import json
from collections import Counter

import lightgbm as lgb
import numpy as np
from scipy import sparse

from data_retrieval.common import ROOT_DIR
from model2.common import FARMING_ITEMS, STRONG_SIGNAL, compare, decide_order, reorder
from model2.features import item_table
from model2.train import RESULTS_DIR, TRAINING_DIR, load_split
from model2.train_baseline import match_folds
from model2.trial_baselines import TRIALS_DIR, load_outcomes
from model2.trial_items import CURRENT, ITEMS_DIR, choose_columns, leftover, score_candidates

NEW = ITEMS_DIR / "fights_2min_form_player.txt"
V2_CUTOFF = 0.4
BATCH = 4000


def new_orders(scores, inputs, top, columns, item_ids):
    """The website's order for every list that could change, and its reasons."""
    booster = lgb.Booster(model_file=NEW)
    used, _ = choose_columns("player", columns)
    names = [columns["columns"][i] for i in used]
    table = item_table(tuple(item_ids))
    first = columns["groups"].index("item")  # the item's columns are in one block
    last = first + columns["groups"].count("item")
    orders, reasons = np.tile(np.arange(10), (len(top), 1)), Counter()
    could_change = np.flatnonzero(np.diff(scores, axis=1).max(axis=1) >= STRONG_SIGNAL)
    for start in range(0, len(could_change), BATCH):
        rows = could_change[start:start + BATCH]
        items = top[rows].ravel()
        situation = inputs[np.repeat(rows, 10)]
        item = sparse.csr_matrix(np.column_stack([items, table[items]]).astype(np.float32))
        lines = sparse.hstack([situation[:, :first], item, situation[:, last:]],
                              format="csr")[:, used].toarray()
        shap = booster.predict(lines, pred_contrib=True)[:, :-1].reshape(len(rows), 10, -1)
        lines = lines.reshape(len(rows), 10, -1)
        for n, row in enumerate(rows):
            orders[row], why = decide_order(
                [item_ids[i] for i in top[row]], scores[row],
                [dict(zip(names, line)) for line in shap[n].tolist()],
                [dict(zip(names, line)) for line in lines[n].tolist()])
            reasons.update(text if "goes well" not in text else "It goes well with your ..."
                           for text, _ in why.values())
    return orders, reasons


def groups_of(scores, orders, top, bought):
    """The purchases to compare for "moves" and "ranking"."""
    found = top == bought[:, None]
    in_list = found.any(axis=1)
    change = np.where(in_list, ((np.arange(10) - np.argsort(orders, axis=1)) * found).sum(axis=1), 0)
    own = np.where(in_list, (scores * found).sum(axis=1), np.nan)
    rank = (scores > own[:, None]).sum(axis=1) + 1
    return {"moves": [(change > 0, 1), (change < 0, -1)],
            "ranking": [(in_list & (rank <= 3), 1), (in_list & (rank >= 8), -1)]}


def describe(orders, top, bought, item_ids):
    """How often lists change, and how often the item bought is near the top."""
    new_top = np.take_along_axis(top, orders, axis=1)
    hits = new_top == bought[:, None]
    farming = np.isin(np.array(item_ids)[top], list(FARMING_ITEMS))
    went_down = np.argsort(orders, axis=1) > np.arange(10)
    return {"lists_changed": (orders != np.arange(10)).any(axis=1).mean(),
            "new_first_item": (orders[:, 0] != 0).mean(),
            "bought_is_first": hits[:, 0].mean(), "bought_in_top_5": hits[:, :5].any(axis=1).mean(),
            "passed_items_that_are_farming": farming[went_down].mean()}


def main():
    columns = json.loads((TRAINING_DIR / "model_2_columns.json").read_text())
    item_ids = json.loads((TRAINING_DIR / "lookups.json").read_text())["item_ids"]
    _, test_rows = load_outcomes()
    inputs, impact, matches = load_split("test")
    file = np.load(TRIALS_DIR / "top10.npz")
    confirm = (match_folds(matches, 2, seed=0) == 1)[file["sample"]]
    sample, top = file["sample"][confirm], file["top"][confirm]

    baseline = lgb.Booster(model_file=RESULTS_DIR / "baseline" / "model.txt")
    situation = [i for i, group in enumerate(columns["groups"]) if group != "item"]
    item_columns = [i for i, group in enumerate(columns["groups"]) if group == "item"]
    fights = (leftover(test_rows, "test", "form", "attack_2")
              + leftover(test_rows, "test", "form", "defence_2"))
    inputs = inputs[sample]
    results = {
        "fights": fights[sample],
        "impact": impact[sample] - baseline.predict(inputs[:, situation]),
        "win_points": 100 * (test_rows["won"].to_numpy()
                             - np.load(TRIALS_DIR / "form_won_test.npy"))[sample]}
    matches = np.unique(matches[sample], return_inverse=True)[1]
    bought = inputs[:, columns["columns"].index("item")].toarray().ravel().astype(int)

    scores, orders, summary = {}, {}, {"purchases": len(sample)}
    for name, path, kind in [("previous", CURRENT, "all"), ("new", NEW, "player")]:
        scores[name] = score_candidates(lgb.Booster(model_file=path), choose_columns(kind, columns)[0],
                                        inputs, top, item_columns, item_table(tuple(item_ids)))
    orders["previous"] = np.array([reorder(10, lambda i, j: row[i] - row[j] >= V2_CUTOFF)
                                   for row in scores["previous"]])
    orders["new"], reasons = new_orders(scores["new"], inputs, top, columns, item_ids)

    groups = {name: groups_of(scores[name], orders[name], top, bought) for name in orders}
    for name in orders:
        summary[name] = {k: round(float(v), 4)
                         for k, v in describe(orders[name], top, bought, item_ids).items()}
        print(f"\n{name}: {summary[name]}")
    for question in ["moves", "ranking"]:
        print(f"\n{question}:")
        rows = {"previous": groups["previous"][question], "new": groups["new"][question]}
        rows["difference"] = rows["new"] + [(keep, -sign) for keep, sign in rows["previous"]]
        for name, pairs in rows.items():
            cells = {result: [round(float(x), 3) for x in compare(values, pairs, matches)]
                     for result, values in results.items()}
            summary[f"{question}_{name}"] = cells
            print(f"  {name:<12}" + "   ".join(f"{result} {value:+.3f} +- {margin:.3f}"
                                              for result, (value, margin) in cells.items()))
    total = sum(reasons.values())
    summary["reasons"] = {text: round(count / total, 3) for text, count in reasons.most_common()}
    print("\nReasons given:", *(f"\n  {share:.1%} {text}" for text, share in summary["reasons"].items()))
    out = ROOT_DIR / "results" / "model2" / "v3" / "comparison.json"
    out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
