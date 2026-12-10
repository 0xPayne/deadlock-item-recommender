# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Pick real purchase moments from data/purchases.parquet for the website's
scenario menu, the same number from the early, mid and late game, and save
them to assets/scenarios.json (small, so the site doesn't need the parquet).

A purchase row only has each team's items as one list, but the draft board
shows a build per player. Each other player's build is the items they owned
at that moment, taken from their own purchases in the same match; only moments
where those builds add up exactly to the row's ally_items / enemy_items, and
every hero and item is on the website, are kept.

Each scenario also gets the damage the player took (gun, spirit, melee) and
dealt to enemy heroes in the 2 minutes before the moment, worked out exactly
like Model 2's training data.

Example:
    uv run python src/web/build_scenarios.py --per-phase 10
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR
from model2.build_impact import DAMAGE_TYPES, PLAYER, WINDOW_S, add_window_sums, hero_damage

# Game phases by game time in minutes: (name, from, to)
PHASES = [("early", 0, 10), ("mid", 10, 25), ("late", 25, None)]
MAX_ITEMS = 16
CANDIDATES_PER_SCENARIO = 20  # sampled moments per scenario wanted


def parse_args():
    parser = argparse.ArgumentParser(description="Build the website's scenarios.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "parquet" / "purchases.parquet")
    parser.add_argument("--damage", type=Path, default=DATA_DIR / "parquet" / "damage.parquet")
    parser.add_argument("--out", type=Path, default=ASSETS_DIR / "scenarios.json")
    parser.add_argument("--per-phase", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def website_ids():
    """Hero and item ids the website can show (playable heroes, shop items)."""
    heroes = pl.read_csv(ASSETS_DIR / "heroes.csv")
    items = pl.read_csv(ASSETS_DIR / "items.csv")
    hero_names = dict(heroes.filter(pl.col("playable")).select("hero_id", "name").iter_rows())
    shop_items = set(items.filter(pl.col("shopable"))["item_id"].to_list())
    return hero_names, shop_items


def phase_filter(start, end):
    in_phase = pl.col("game_time") >= start * 60
    return in_phase if end is None else in_phase & (pl.col("game_time") < end * 60)


def sample_moments(purchases, args):
    """Random purchase moments per phase, at most one per match."""
    moments = []
    for i, (phase, start, end) in enumerate(PHASES):
        moments.append(purchases
                       .filter(phase_filter(start, end))
                       .select("match_id", "player_slot", "purchase_index")
                       .collect()
                       .sample(fraction=1.0, shuffle=True, seed=args.seed + i)
                       .unique("match_id", keep="first", maintain_order=True)
                       .head(args.per_phase * CANDIDATES_PER_SCENARIO)
                       .with_columns(phase=pl.lit(phase)))
    return pl.concat(moments)


def items_at(player_rows, game_time):
    """What a player owned at game_time: the items listed on their next
    purchase (owned just before it), or after their last one."""
    later = player_rows.filter(pl.col("game_time") > game_time)
    if later.height:
        return list(later["items"][0])
    last = player_rows.row(-1, named=True)
    return list(last["items"]) + [last["item_id"]]


def make_scenario(row, match_rows, hero_names, shop_items):
    """The website scenario for one purchase row, or None if it can't be
    shown exactly."""
    others = row["ally_hero_ids"] + row["enemy_hero_ids"]
    hero_ids = [row["hero_id"]] + others
    if len(row["ally_hero_ids"]) != 5 or len(row["enemy_hero_ids"]) != 6:
        return None
    if len(set(hero_ids)) != 12 or any(hero not in hero_names for hero in hero_ids):
        return None

    builds = [list(row["items"])]
    for hero in others:
        player_rows = match_rows.filter((pl.col("hero_id") == hero)
                                        & (pl.col("player_slot") != row["player_slot"]))
        if not player_rows.height:
            return None
        builds.append(items_at(player_rows, row["game_time"]))

    allies, enemies = builds[1:6], builds[6:]
    if Counter(sum(allies, [])) != Counter(row["ally_items"]):
        return None
    if Counter(sum(enemies, [])) != Counter(row["enemy_items"]):
        return None
    if any(len(build) > MAX_ITEMS or any(item not in shop_items for item in build)
           for build in builds) or row["item_id"] not in shop_items:
        return None

    minutes, seconds = divmod(round(row["game_time"]), 60)
    return {
        "match_id": row["match_id"],
        "label": f"{minutes}:{seconds:02d} {hero_names[row['hero_id']]}"
                 f" ({row['net_worth']:,} net worth)",
        "slots": [{"hero_id": hero, "items": build} for hero, build in zip(hero_ids, builds)],
        "numbers": {
            "game_minutes": round(row["game_time"] / 60, 4),
            "souls": row["souls"],
            "net_worth": row["net_worth"],
            "level": row["level"],
            "kills": row["kills"],
            "deaths": row["deaths"],
            "assists": row["assists"],
            "last_hits": row["last_hits"],
            "denies": row["denies"],
            "health": round(100 * row["health"] / max(row["max_health"], 1)),
            "alive": bool(row["alive"]),
            "ability_1": row["ability_1"],
            "ability_2": row["ability_2"],
            "ability_3": row["ability_3"],
            "ability_4": row["ability_4"],
            "team_net_worth": row["team_net_worth"],
            "enemy_net_worth": row["enemy_net_worth"],
            "team_kills": row["team_kills"],
            "enemy_kills": row["enemy_kills"],
            "team_objectives_alive": row["team_objectives_alive"],
            "enemy_objectives_alive": row["enemy_objectives_alive"],
        },
        "bought": row["item_id"],  # what the player really bought next
    }


def add_recent_damage(scenarios, rows, damage_path):
    """Add each moment's damage taken by type / dealt in the last 2 minutes."""
    moments = pl.DataFrame([{key: row[key] for key in ["match_id", "player_slot", "game_time"]}
                            for row in rows])
    in_matches = pl.col("match_id").is_in(moments["match_id"].unique().implode())
    damage = hero_damage(pl.scan_parquet(damage_path).filter(in_matches))
    columns = ["damage_dealt"] + [f"{kind}_taken" for kind in DAMAGE_TYPES]
    recent = add_window_sums(moments, damage, PLAYER, columns, -WINDOW_S, 0)
    for scenario, values in zip(scenarios, recent.iter_rows(named=True)):
        for kind in DAMAGE_TYPES:
            scenario["numbers"][f"recent_{kind}_taken"] = values[f"{kind}_taken"]
        scenario["numbers"]["recent_damage_dealt"] = values["damage_dealt"]


def main():
    args = parse_args()
    hero_names, shop_items = website_ids()
    purchases = pl.scan_parquet(args.purchases)

    moments = sample_moments(purchases, args)
    rows = (purchases
            .filter(pl.col("match_id").is_in(moments["match_id"].unique().implode()))
            .collect()
            .sort("match_id", "game_time", "purchase_index"))
    by_match = rows.partition_by("match_id", as_dict=True)

    scenarios = {phase: [] for phase, _, _ in PHASES}
    kept, kept_rows = [], []  # each scenario and its purchase row
    for moment in moments.iter_rows(named=True):
        found = scenarios[moment["phase"]]
        if len(found) == args.per_phase:
            continue
        match_rows = by_match[(moment["match_id"],)]
        row = match_rows.filter((pl.col("player_slot") == moment["player_slot"])
                                & (pl.col("purchase_index") == moment["purchase_index"])).row(0, named=True)
        scenario = make_scenario(row, match_rows, hero_names, shop_items)
        if scenario:
            found.append(scenario)
            kept.append(scenario)
            kept_rows.append(row)

    add_recent_damage(kept, kept_rows, args.damage)

    output = []
    for phase, _, _ in PHASES:
        found = sorted(scenarios[phase], key=lambda s: s["numbers"]["game_minutes"])
        for i, scenario in enumerate(found, 1):
            output.append({"id": f"{phase}-{i}", "phase": phase, **scenario})
        print(f"{phase}: {len(found)} scenarios")
        if len(found) < args.per_phase:
            print(f"  only found {len(found)}; try a different --seed")

    args.out.write_text(json.dumps(output, indent=1))
    print(f"Saved {len(output)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
