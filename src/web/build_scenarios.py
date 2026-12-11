# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Pick real moments from our matches for the website's scenario menu: 30
random ones (10 each from the early, mid and late game), plus a few where
Model 2 moves an item up, to show re-ranking. Those are rare, so they are
marked "picked".

Takes about 3 minutes. Saves assets/scenarios.json.

Example:
    uv run python src/web/build_scenarios.py
"""
import json
from collections import Counter

import numpy as np
import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR
from model2.build_outcomes import add_recent_damage, hero_damage
from model2.features import RECENT_COLUMNS
from model2.rerank import rerank
from web.app import ITEM_INFO, SHORT_LIST, model_recommendations

PURCHASES = DATA_DIR / "parquet" / "purchases.parquet"
DAMAGE = DATA_DIR / "parquet" / "damage.parquet"

# Game phases in minutes: (name, from, to)
PHASES = [("early", 0, 10), ("mid", 10, 25), ("late", 25, 1000)]
PER_PHASE = 10
MAX_ITEMS = 16

# Re-ranking examples
MATCHES_TO_SEARCH = 800
MOMENTS_PER_MATCH = 6
PER_REASON = 3

# Columns that are copied into the scenario as they are
NUMBERS = ["souls", "net_worth", "level", "kills", "deaths", "assists", "last_hits", "denies",
           "health", "alive", "ability_1", "ability_2", "ability_3", "ability_4",
           "team_net_worth", "enemy_net_worth", "team_kills", "enemy_kills",
           "team_objectives_alive", "enemy_objectives_alive"]


def load_matches(match_ids):
    """Every purchase of these matches, in time order."""
    return (pl.scan_parquet(PURCHASES)
            .filter(pl.col("match_id").is_in(match_ids))
            .collect()
            .sort("match_id", "game_time", "purchase_index"))


def website_ids():
    """The heroes ({id: name}) and items the website can show."""
    heroes = pl.read_csv(ASSETS_DIR / "heroes.csv").filter(pl.col("playable"))
    items = pl.read_csv(ASSETS_DIR / "items.csv").filter(pl.col("shopable"))
    return dict(heroes.select("hero_id", "name").iter_rows()), set(items["item_id"])


def items_at(purchases, game_time):
    """What a player owned at game_time, from their own purchases."""
    later = purchases.filter(pl.col("game_time") > game_time)
    if later.height:
        return list(later["items"][0])
    last = purchases.row(-1, named=True)
    return list(last["items"]) + [last["item_id"]]


def make_scenario(row, match_rows, hero_names, shop_items):
    """The website's scenario for one purchase, or None if it can't show it.

    A purchase lists each team's items together, but the website shows them
    per player. So every player's items are looked up, and must add up to the
    team's list."""
    allies, enemies = row["ally_hero_ids"], row["enemy_hero_ids"]
    heroes = [row["hero_id"], *allies, *enemies]
    if len(allies) != 5 or len(enemies) != 6 or len(set(heroes)) != 12 or not set(heroes) <= set(hero_names):
        return None

    builds = [list(row["items"])]
    for hero in heroes[1:]:
        purchases = match_rows.filter(pl.col("hero_id") == hero)
        if not purchases.height:
            return None
        builds.append(items_at(purchases, row["game_time"]))

    if (Counter(sum(builds[1:6], [])) != Counter(row["ally_items"])
            or Counter(sum(builds[6:], [])) != Counter(row["enemy_items"])):
        return None
    if max(map(len, builds)) > MAX_ITEMS or not set(sum(builds, [row["item_id"]])) <= shop_items:
        return None

    minutes, seconds = divmod(round(row["game_time"]), 60)
    numbers = {"game_minutes": round(row["game_time"] / 60, 4), **{name: row[name] for name in NUMBERS}}
    numbers["health"] = round(100 * row["health"] / max(row["max_health"], 1))  # percent
    label = f"{minutes}:{seconds:02d} {hero_names[row['hero_id']]} ({row['net_worth']:,} net worth)"
    return {"match_id": row["match_id"], "label": label,
            "slots": [{"hero_id": hero, "items": build} for hero, build in zip(heroes, builds)],
            "numbers": numbers,
            "bought": row["item_id"]}  # what the player really bought


def add_damage_numbers(scenarios, rows):
    """Add the damage each player took and dealt in the last 2 minutes."""
    moments = pl.DataFrame([{key: row[key] for key in ["match_id", "player_slot", "game_time"]}
                            for row in rows])
    damage = hero_damage(pl.scan_parquet(DAMAGE).filter(
        pl.col("match_id").is_in(moments["match_id"].unique().implode())))
    recent = add_recent_damage(moments, damage).select(RECENT_COLUMNS)
    for scenario, numbers in zip(scenarios, recent.iter_rows(named=True)):
        scenario["numbers"].update(numbers)


def random_scenarios():
    """PER_PHASE random moments from each phase of the game."""
    hero_names, shop_items = website_ids()
    scenarios, rows = [], []
    for seed, (phase, start, end) in enumerate(PHASES):
        # Extra moments, since the website can't show all of them
        moments = (pl.scan_parquet(PURCHASES)
                   .filter(pl.col("game_time") >= start * 60, pl.col("game_time") < end * 60)
                   .select("match_id", "player_slot", "purchase_index").collect()
                   .sample(fraction=1.0, shuffle=True, seed=seed)
                   .unique("match_id", keep="first", maintain_order=True)
                   .head(PER_PHASE * 20))
        matches = load_matches(moments["match_id"].implode()).partition_by("match_id", as_dict=True)
        found = 0
        for match_id, player_slot, purchase_index in moments.iter_rows():
            match_rows = matches[(match_id,)]
            row = match_rows.row(by_predicate=(pl.col("player_slot") == player_slot)
                                 & (pl.col("purchase_index") == purchase_index), named=True)
            scenario = make_scenario(row, match_rows, hero_names, shop_items)
            if scenario:
                scenarios.append(scenario)
                rows.append(row)
                found += 1
            if found == PER_PHASE:
                break
    add_damage_numbers(scenarios, rows)
    return scenarios


def best_move(scenario):
    """The biggest move up into the first 5 items, or None."""
    slots, numbers = scenario["slots"], scenario["numbers"]
    allies, enemies = slots[1:6], slots[6:]
    situation = numbers | {
        "hero_id": slots[0]["hero_id"], "items": slots[0]["items"],
        "ally_hero_ids": [slot["hero_id"] for slot in allies],
        "enemy_hero_ids": [slot["hero_id"] for slot in enemies],
        "ally_items": sum((slot["items"] for slot in allies), []),
        "enemy_items": sum((slot["items"] for slot in enemies), []),
        "game_time": numbers["game_minutes"] * 60, "max_health": 100}
    ranked, _ = rerank(situation, [rec["item_id"] for rec in model_recommendations(situation)])
    moves = [rec for rec in ranked if rec["explanation"] and rec["rank"] <= SHORT_LIST]
    return max(moves, key=lambda rec: rec["lead"], default=None)


def rerank_scenarios():
    """Moments from test matches where Model 2 clearly moves an item up."""
    hero_names, shop_items = website_ids()
    test_matches = np.unique(np.load(DATA_DIR / "training" / "model_2_test.npz")["match_id"])
    search = np.random.default_rng(0).choice(test_matches, MATCHES_TO_SEARCH, replace=False)
    scenarios, rows = [], []
    for match_rows in load_matches(search).partition_by("match_id"):
        moments = match_rows.filter(pl.col("items").list.len() > 0)
        for row in moments.sample(min(MOMENTS_PER_MATCH, moments.height), seed=0).iter_rows(named=True):
            scenario = make_scenario(row, match_rows, hero_names, shop_items)
            if scenario:
                scenarios.append(scenario)
                rows.append(row)
    add_damage_numbers(scenarios, rows)

    moves = [(move, scenario) for scenario in scenarios if (move := best_move(scenario))]
    moves.sort(key=lambda pair: pair[0]["lead"], reverse=True)

    # The clearest moves, but not the same item twice or one reason too often
    picked, items, reasons = [], set(), Counter()
    for move, scenario in moves:
        reason = move["explanation"].split(" your ")[0]
        if move["item_id"] in items or reasons[reason] == PER_REASON:
            continue
        items.add(move["item_id"])
        reasons[reason] += 1
        picked.append(scenario)
        print(f"{scenario['label']}: {ITEM_INFO[move['item_id']]['name']} "
              f"{move['model1_rank']} -> {move['rank']}. {move['explanation']}")
    return picked


def main():
    output = []
    for picked, scenarios in [(False, random_scenarios()), (True, rerank_scenarios())]:
        count = Counter()
        for scenario in sorted(scenarios, key=lambda s: s["numbers"]["game_minutes"]):
            minutes = scenario["numbers"]["game_minutes"]
            phase = next(name for name, start, end in PHASES if minutes < end)
            group = "picked" if picked else phase
            count[group] += 1
            output.append({"id": f"{group}-{count[group]}", "phase": phase,
                           **({"picked": True} if picked else {}), **scenario})
    output.sort(key=lambda s: s["numbers"]["game_minutes"])
    (ASSETS_DIR / "scenarios.json").write_text(json.dumps(output, indent=1))
    print(f"Saved {len(output)} scenarios")


if __name__ == "__main__":
    main()
