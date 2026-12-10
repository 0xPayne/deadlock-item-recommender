# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Does Model 2 help, and do our recommendations go with better results?
Four checks on test matches, with sweep runs of both models that never
trained on them (not the final models). Run train_win_baseline.py first.

Results are compared with what the situation alone predicts (the baselines),
so buying while far ahead doesn't count as a good purchase. Still, players
chose these items themselves: this shows a link, not that the item caused it.

1. Re-ranking: when the item bought was in Model 1's top 10, did purchases
   Model 2 ranked high go better than the baseline expected, and ones it
   ranked low go worse?
2. Strong signals: how often the website's rule (rerank.reorder) changes
   Model 1's list, and whether the item bought is still near the top.
3. Outcomes: did purchases that matched our recommendations go better than
   those that didn't (2-minute impact and winning the match)?
4. Player sense: does an item's score rise when a player would want it, e.g.
   spirit resist when more of the recent damage was spirit? Shown for the
   model and for what really happened.

Every result has a +- margin (2 standard errors, counted per match, since
purchases in a match share its result): smaller than its margin means it
can't be told apart from luck.

Example:
    uv run python src/model2/evaluate.py
"""
import argparse
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"  # see rerank.py: torch + LightGBM on Macs

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from data_retrieval.common import DATA_DIR, ROOT_DIR
from model1.build_records import split_matches
from model1.features import encode
from model1.model import load_model, recommend
from model2.build_records import KEYS
from model2.features import RECENT_COLUMNS, column_group, column_names, to_inputs
from model2.rerank import STRONG_SIGNAL, reorder

V2_DIR = ROOT_DIR / "results" / "model2" / "v2"
SWEEP_RUN = "gbt_63leaves_lr0.05_min1000_grouped_seed0"
MODEL1_RUN = "mlp_1024-1024-512_lr0.0003_seed0"
NUM_CANDIDATES = 10

# (item tag, situation column, what a player expects when the column is high)
PLAYER_SENSE = [
    ("spirit_resist", "recent_spirit_share", "better"),
    ("bullet_resist", "recent_gun_share", "better"),
    ("melee_resist", "recent_melee_share", "better"),
    ("anti_heal", "enemy_healing_lifesteal", "better"),
    ("cleanse", "enemy_crowd_control", "better"),
    ("healing_lifesteal", "enemy_anti_heal", "worse"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Check Model 2 on test purchases.")
    parser.add_argument("--rows", type=int, default=300_000, help="test purchases to check")
    parser.add_argument("--run", default=SWEEP_RUN, help="folder name in results/model2/v2/")
    return parser.parse_args()


def test_purchases(lookups, num_rows):
    purchases = pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet")
    _, test = split_matches(purchases, lookups["test_share"], lookups["seed"])
    impact = pl.read_parquet(DATA_DIR / "processed" / "impact.parquet",
                             columns=KEYS + ["impact"] + RECENT_COLUMNS)
    # Sorted, since joins don't keep the order: the same sample every time
    return test.join(impact, on=KEYS).sort(KEYS).sample(num_rows, seed=0)


def model1_top(rows, lookups):
    """Model 1's top candidates for every row, as item indexes."""
    model, _ = load_model(ROOT_DIR / "results" / MODEL1_RUN / "model.pt")
    arrays = encode(rows, lookups)
    _, top = recommend(model, torch.from_numpy(arrays["flags"]),
                       torch.from_numpy(arrays["numbers"]),
                       torch.from_numpy(arrays["blocked"]).bool(), k=NUM_CANDIDATES)
    return top.numpy()


def candidate_scores(rows, top, lookups, booster, encode_rows=to_inputs):
    """Model 2's score of every candidate, shape (rows, candidates)."""
    item_ids = np.array(lookups["item_ids"])
    scores = [booster.predict(encode_rows(
                  rows.with_columns(item_id=pl.Series(item_ids[top[:, j]], dtype=pl.UInt32)),
                  lookups))
              for j in range(top.shape[1])]
    return np.stack(scores, axis=1)


def compare(values, groups, matches):
    """The groups' averages added up with their signs, and the +- margin.
    groups: (which rows, +1 or -1), e.g. [(bought_ours, 1), (bought_other, -1)]"""
    total, influence = 0, np.zeros(len(values))
    for rows, sign in groups:
        mean = values[rows].mean()
        total += sign * mean
        influence[rows] += sign * (values[rows] - mean) / rows.sum()
    return total, 2 * np.sqrt((np.bincount(matches, influence) ** 2).sum())


def outcome_text(groups, leftovers, matches):
    """e.g. "impact +0.205 +- 0.054 | win rate +1.38 +- 0.42 points"."""
    impact, impact_margin = compare(leftovers["impact"], groups, matches)
    win, win_margin = compare(leftovers["win"], groups, matches)
    return (f"impact {impact:+.3f} +- {impact_margin:.3f} | "
            f"win rate {100 * win:+.2f} +- {100 * win_margin:.2f} points")


def check_reranking(scores, top, bought, leftovers, matches):
    """leftovers: actual result - baseline, for each purchase."""
    found = top == bought[:, None]
    keep = found.any(axis=1)
    own = np.where(keep, (scores * found).sum(axis=1), np.nan)  # score of the item bought
    rank = (scores > own[:, None]).sum(axis=1) + 1

    print(f"Item bought in Model 1's top {NUM_CANDIDATES}: {keep.mean():.1%} of {len(keep):,}")
    print("\n1. Result vs the baseline, by where Model 2 ranked the item bought:")
    groups = [keep & (rank >= low) & (rank <= high) for low, high in [(1, 3), (4, 7), (8, 10)]]
    for name, group in zip(["rank 1-3", "rank 4-7", "rank 8-10"], groups):
        print(f"  {name:<14} {outcome_text([(group, 1)], leftovers, matches)}")
    print(f"  {'1-3 minus 8-10':<14} "
          f"{outcome_text([(groups[0], 1), (groups[2], -1)], leftovers, matches)}")


def check_strong_signals(top, new_top, bought):
    changed = new_top != top
    print(f"\n2. With a cutoff of {STRONG_SIGNAL}: {changed.any(axis=1).mean():.1%} of lists "
          f"change, {changed[:, 0].mean():.1%} get a new #1")
    for name, items in [("Model 1", top), ("after Model 2", new_top)]:
        hits = items == bought[:, None]
        print(f"  {name:<14} item bought is #1: {hits[:, 0].mean():.1%}, "
              f"in the top 5: {hits[:, :5].any(axis=1).mean():.1%}")


def check_outcomes(top, new_top, bought, leftovers, matches):
    print("\n3. Purchases that matched our recommendation minus those that didn't:")
    for name, items in [("Model 1", top), ("after Model 2", new_top)]:
        for k in [1, 5]:
            matched = (items[:, :k] == bought[:, None]).any(axis=1)
            text = outcome_text([(matched, 1), (~matched, -1)], leftovers, matches)
            print(f"  {name:<14} {'#1' if k == 1 else f'top {k}':<6} {text}")


def high_for_its_minute(values, minutes):
    """True where a value is above the median of its game minute (enemy item
    counts grow with time, so a plain split would just compare late and early)."""
    frame = pl.DataFrame({"value": values, "minute": minutes.astype(int)})
    return frame.select(pl.col("value") > pl.col("value").median().over("minute")).to_series().to_numpy()


def check_player_sense(inputs, names, predicted, leftover, matches):
    """How much more (or less) items with a tag gain when the column is high,
    compared with the other items in the same two kinds of situation."""
    column = {name: i for i, name in enumerate(names)}

    def values(name):
        return inputs[:, column[name]].toarray().ravel()

    minutes = values("game_minutes")
    print("\n4. Extra impact of items with a tag, when the situation calls for them:")
    print(f"{'item tag':<19}{'when high':<26}{'expected':<10}{'model':<9}what happened")
    for tag, situation, expected in PLAYER_SENSE:
        tagged = values(f"item_{tag}") > 0
        high = high_for_its_minute(values(situation), minutes)
        groups = [(tagged & high, 1), (tagged & ~high, -1), (~tagged & high, -1), (~tagged & ~high, 1)]

        model, _ = compare(predicted, groups, matches)
        actual, margin = compare(leftover, groups, matches)
        print(f"{tag:<19}{situation:<26}{expected:<10}{model:<+9.3f}{actual:+.3f} +- {margin:.3f}")


def main():
    args = parse_args()
    lookups = json.loads((DATA_DIR / "training" / "lookups.json").read_text())
    names = column_names(lookups)
    situation = [i for i, name in enumerate(names) if column_group(name) != "item"]
    booster = lgb.Booster(model_file=V2_DIR / args.run / "model.txt")
    baseline = lgb.Booster(model_file=V2_DIR / "baseline" / "model.txt")
    win_baseline = lgb.Booster(model_file=V2_DIR / "win_baseline" / "model.txt")

    rows = test_purchases(lookups, args.rows)
    matches = np.unique(rows["match_id"].to_numpy(), return_inverse=True)[1]
    inputs = to_inputs(rows, lookups)
    leftovers = {"impact": rows["impact"].to_numpy() - baseline.predict(inputs[:, situation]),
                 "win": rows["won"].to_numpy() - win_baseline.predict(inputs[:, situation])}
    bought = inputs[:, names.index("item")].toarray().ravel().astype(int)

    top = model1_top(rows, lookups)
    scores = candidate_scores(rows, top, lookups, booster)
    new_top = np.take_along_axis(top, np.array([reorder(row) for row in scores]), axis=1)
    check_reranking(scores, top, bought, leftovers, matches)
    check_strong_signals(top, new_top, bought)
    check_outcomes(top, new_top, bought, leftovers, matches)
    check_player_sense(inputs, names, booster.predict(inputs), leftovers["impact"], matches)


if __name__ == "__main__":
    main()
