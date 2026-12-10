# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Add real moments where Model 2 moves an item to the website's scenario
menu, mixed in with the others by game time. These are PICKED to show
re-ranking (it changes only about 4% of lists), unlike build_scenarios.py's
random ones, so they are marked "picked" in scenarios.json.

Goes through random moments of test matches, runs both models like the
website does, and keeps the ones where an item moves up into the 5 items
shown first. Then takes the clearest ones (biggest lead) of each reason.

Run build_scenarios.py first: this adds to assets/scenarios.json.

Example:
    uv run python src/web/build_rerank_examples.py
"""
import argparse
import json

import numpy as np
import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR
from web.app import ITEM_INFO, RECENT_DAMAGE_KEYS, SHORT_LIST, model_recommendations
from web.build_scenarios import PHASES, add_damage_numbers, make_scenario, website_ids

from model2.rerank import rerank

MIN_OWNED = 1  # skip the very first buy of a game


def parse_args():
    parser = argparse.ArgumentParser(description="Add re-ranking examples to the scenarios.")
    parser.add_argument("--matches", type=int, default=800, help="test matches to search")
    parser.add_argument("--per-match", type=int, default=6, help="moments to try per match")
    parser.add_argument("--per-reason", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show-all", action="store_true", help="only print what was found")
    return parser.parse_args()


def find_moments(args):
    """Random moments of random test matches that the website can show."""
    test_matches = np.unique(np.load(DATA_DIR / "training" / "model_2_test.npz")["match_id"])
    chosen = np.random.default_rng(args.seed).choice(test_matches, args.matches, replace=False)
    rows = (pl.scan_parquet(DATA_DIR / "parquet" / "purchases.parquet")
            .filter(pl.col("match_id").is_in(chosen)).collect()
            .sort("match_id", "game_time", "purchase_index"))
    hero_names, shop_items = website_ids()

    scenarios, kept = [], []
    for match_rows in rows.partition_by("match_id"):
        moments = match_rows.filter(pl.col("items").list.len() >= MIN_OWNED)
        for row in moments.sample(min(args.per_match, moments.height), seed=args.seed).iter_rows(named=True):
            scenario = make_scenario(row, match_rows, hero_names, shop_items)
            if scenario:
                scenarios.append(scenario)
                kept.append(row)
    add_damage_numbers(scenarios, kept, DATA_DIR / "parquet" / "damage.parquet")
    return scenarios


def situation_of(scenario):
    """The scenario as the dict both models read (like app.js's buildRequest)."""
    slots, numbers = scenario["slots"], scenario["numbers"]
    allies, enemies = slots[1:6], slots[6:]
    return numbers | {
        "hero_id": slots[0]["hero_id"], "items": slots[0]["items"],
        "ally_hero_ids": [slot["hero_id"] for slot in allies],
        "enemy_hero_ids": [slot["hero_id"] for slot in enemies],
        "ally_items": sum((slot["items"] for slot in allies), []),
        "enemy_items": sum((slot["items"] for slot in enemies), []),
        "game_time": numbers["game_minutes"] * 60, "max_health": 100}


def best_move(scenario):
    """The move into the first 5 items with the biggest lead, or None."""
    situation = situation_of(scenario)
    items = [rec["item_id"] for rec in model_recommendations(situation)]
    ranked, _ = rerank({**situation, **{key: float(situation[key]) for key in RECENT_DAMAGE_KEYS}}, items)
    moves = [rec for rec in ranked if rec["explanation"] and rec["rank"] <= SHORT_LIST]
    return max(moves, key=lambda rec: rec["lead"], default=None)


def phase_of(scenario):
    """The menu group the scenario belongs to: early, mid or late."""
    minutes = scenario["numbers"]["game_minutes"]
    return next(phase for phase, start, end in PHASES if end is None or minutes < end)


def main():
    args = parse_args()
    scenarios = find_moments(args)
    print(f"{len(scenarios):,} moments the website can show")
    found = [(move, scenario) for scenario in scenarios if (move := best_move(scenario))]
    found.sort(key=lambda pair: -pair[0]["lead"])
    print(f"{len(found)} of them move an item up into the top {SHORT_LIST}")

    picked, used = [], {}
    for move, scenario in found:
        # "It goes well with your <item>" counts as one reason
        reason = move["explanation"].split(" your ")[0]
        item = move["item_id"]
        if not args.show_all and (used.get(reason, 0) == args.per_reason or item in used):
            continue  # enough of this reason, or the item is already an example
        used[reason], used[item] = used.get(reason, 0) + 1, 1
        picked.append(scenario)
        print(f"  {scenario['label']}: {ITEM_INFO[item]['name']} {move['model1_rank']} -> "
              f"{move['rank']} (+{move['lead']}). {move['explanation']}")
    if args.show_all:
        return

    path = ASSETS_DIR / "scenarios.json"
    others = [s for s in json.loads(path.read_text()) if not s.get("picked")]
    examples = [{"id": f"picked-{i}", "phase": phase_of(scenario), "picked": True, **scenario}
                for i, scenario in enumerate(picked, 1)]
    mixed = sorted(others + examples, key=lambda s: s["numbers"]["game_minutes"])
    path.write_text(json.dumps(mixed, indent=1))
    print(f"Added {len(examples)} examples to {path}")


if __name__ == "__main__":
    main()
