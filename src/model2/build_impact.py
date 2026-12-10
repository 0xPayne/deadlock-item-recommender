# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Work out each purchase's impact: what happened in the 2 minutes after it.

    impact = 1 x (kills + 0.5 x assists - deaths)
           + 3 x (objectives taken with the player's damage - objectives lost,
                  capped at +-3 so a base collapse doesn't outweigh everything)
           + 4 x (mid boss taken with the player's damage - mid boss lost)
           + 1 x damage trade (hero damage dealt - taken, scaled)
           + 2 x soul swing (team net worth lead change, scaled)

The damage trade and soul swing are divided by their spread at that game
minute, so late-game numbers don't dominate. Also saves the damage the player
took (by type) and dealt in the 2 minutes BEFORE the purchase, as inputs.
Purchases whose window runs past the end of the game are left out.

Example:
    uv run python src/model2/build_impact.py
"""
import argparse
from pathlib import Path

import polars as pl

from data_retrieval.common import DATA_DIR

WINDOW_S = 120
CLOCK_OFFSET_S = 79  # our game_time = the API's time - 78.7 s
WEIGHTS = {"fights": 1, "objectives": 3, "mid_boss": 4, "damage_trade": 1, "soul_swing": 2}
OBJECTIVES_CAP = 3

# Objective name in events -> its class name in the damage table
OBJECTIVE_CLASSES = {"guardian": "TrooperBoss", "walker": "Boss_Tier2",
                     "base_guardian": "BarrackBoss", "shrine": "Destroyable_Building",
                     "patron": "Boss_Tier3"}
MID_BOSS_CLASS = "MidBoss"
DAMAGE_TYPES = ["gun", "spirit", "melee"]

CHUNKS = 8  # matches are processed in 8 groups to keep memory down

PURCHASE = ["match_id", "player_slot", "purchase_index"]
PLAYER = ["match_id", "player_slot"]
TEAM = ["match_id", "team"]


def parse_args():
    parser = argparse.ArgumentParser(description="Work out each purchase's impact.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    parser.add_argument("--tables", type=Path, default=DATA_DIR / "parquet",
                        help="folder with events, damage and snapshots.parquet")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed" / "impact.parquet")
    return parser.parse_args()


def add_window_sums(rows, events, keys, columns, start, end):
    """Add to each row the sum of each events column over the events with the
    same keys and a time in (row time + start, row time + end].

    Works with running totals: total up to (time + end) minus total up to
    (time + start), each found with a backward as-of join."""
    events = events.with_columns(pl.col(key).cast(rows.schema[key]) for key in keys)
    running = (events
               .with_columns(pl.col("time").cast(pl.Float64))
               .group_by(*keys, "time").agg(pl.col(columns).sum())
               .sort("time")
               .with_columns(pl.col(columns).cum_sum().over(keys)))
    indexed = rows.with_row_index("row")

    def total_up_to(offset):
        at = (indexed
              .select("row", *keys, time=(pl.col("game_time") + offset).cast(pl.Float64))
              .sort("time"))
        return (at.join_asof(running, on="time", by=keys, check_sortedness=False)
                .sort("row")
                .select(pl.col(columns).fill_null(0)))

    after, before = total_up_to(end), total_up_to(start)
    return rows.with_columns((after[column] - before[column]).alias(column) for column in columns)


def fight_events(events):
    """One row per kill, assist and death, for the player it belongs to."""
    kills = events.filter(pl.col("event_type") == "hero_kill")
    return pl.concat([
        kills.select("match_id", "time", "player_slot", kills=pl.lit(1)),
        kills.explode("assister_slots").select(
            "match_id", "time", player_slot=pl.col("assister_slots"), assists=pl.lit(1)),
        kills.select("match_id", "time", player_slot=pl.col("target_slot"), deaths=pl.lit(1)),
    ], how="diagonal").drop_nulls("player_slot").fill_null(0)


def big_kills(events):
    """Objectives and mid boss kills: match, time, the team that got it, class."""
    objectives = (events
                  .filter(pl.col("event_type") == "objective_destroyed")
                  .select("match_id", "time", "team",
                          target=pl.col("objective").replace_strict(OBJECTIVE_CLASSES, default=None)))
    mid_boss = (events
                .filter(pl.col("event_type") == "mid_boss_killed")
                .select("match_id", "time", "team", target=pl.lit(MID_BOSS_CLASS)))
    return pl.concat([objectives, mid_boss]).drop_nulls()


def credited_big_kills(kills, players, damage):
    """For each objective / mid boss kill, the players on the team that got it
    who damaged that kind of target in the 2 minutes before it fell."""
    target_damage = (damage
                     .filter(pl.col("attacker_slot").is_not_null(),
                             pl.col("victim_type").is_in(list(OBJECTIVE_CLASSES.values())
                                                         + [MID_BOSS_CLASS]))
                     .select("match_id", player_slot=pl.col("attacker_slot"),
                             target=pl.col("victim_type"), time=pl.col("game_time"),
                             damage=pl.col("damage").cast(pl.Int64))
                     .collect(engine="streaming"))
    candidates = kills.join(players, on=TEAM).rename({"time": "game_time"})
    candidates = add_window_sums(candidates, target_damage, PLAYER + ["target"],
                                 ["damage"], -WINDOW_S, 0)
    return candidates.filter(pl.col("damage") > 0).select(
        "match_id", "player_slot", time="game_time",
        objectives_taken=(pl.col("target") != MID_BOSS_CLASS).cast(pl.Int32),
        mid_boss_taken=(pl.col("target") == MID_BOSS_CLASS).cast(pl.Int32))


def lost_big_kills(kills):
    """Each objective / mid boss kill as a loss for the other team."""
    return kills.select("match_id", "time", team=1 - pl.col("team"),
                        objectives_lost=(pl.col("target") != MID_BOSS_CLASS).cast(pl.Int32),
                        mid_boss_lost=(pl.col("target") == MID_BOSS_CLASS).cast(pl.Int32))


def hero_damage(damage):
    """Damage between heroes (not to themselves) per player per second:
    dealt, and taken in total and by type."""
    hits = (damage
            .filter(pl.col("attacker_slot").is_not_null(), pl.col("victim_slot").is_not_null(),
                    pl.col("attacker_slot") != pl.col("victim_slot"))
            .with_columns(pl.col("damage").cast(pl.Int64)))
    dealt = hits.group_by("match_id", player_slot=pl.col("attacker_slot"),
                          time=pl.col("game_time")).agg(damage_dealt=pl.col("damage").sum())
    taken = hits.group_by("match_id", player_slot=pl.col("victim_slot"),
                          time=pl.col("game_time")).agg(
        damage_taken=pl.col("damage").sum(),
        **{f"{kind}_taken": pl.col("damage").filter(pl.col("damage_type") == kind).sum()
           for kind in DAMAGE_TYPES})
    return pl.concat([dealt, taken], how="diagonal").fill_null(0).collect(engine="streaming")


def add_soul_swing(purchases, snapshots, window=WINDOW_S):
    """Change in the buyer's team net worth lead over the window."""
    team_0_lead = (snapshots
                   .unique(["match_id", "player_slot", "game_time"])  # the end is saved twice
                   .group_by("match_id", "game_time")
                   .agg(lead=(pl.col("net_worth") * (1 - 2 * pl.col("team").cast(pl.Int32))).sum())
                   .select("match_id", pl.col("game_time").cast(pl.Float64).alias("time"), "lead")
                   .sort("time")
                   .collect())
    indexed = purchases.with_row_index("row")

    def lead_at(offset):
        # Before the game starts both teams are even, so use the first snapshot
        at = indexed.select("row", "match_id",
                            time=(pl.col("game_time") + offset).clip(0).cast(pl.Float64)).sort("time")
        return at.join_asof(team_0_lead, on="time", by="match_id", check_sortedness=False).sort("row")["lead"]

    team_sign = 1 - 2 * purchases["team"].cast(pl.Int32)  # team 0: +1, team 1: -1
    return purchases.with_columns(soul_swing=(lead_at(window) - lead_at(0)) * team_sign)


def game_end_times():
    """When each game really ended, in our clock."""
    return (pl.read_csv(DATA_DIR / "match_ids.csv", columns=["match_id", "duration_s"])
            .select(pl.col("match_id").cast(pl.UInt64),
                    game_end=pl.col("duration_s") - CLOCK_OFFSET_S))


def scaled(column):
    """column divided by its spread among purchases at the same game minute."""
    minute = (pl.col("game_time") // 60).clip(0, 45)
    return pl.col(column) / pl.col(column).std().over(minute)


def measure_chunk(purchases, events, damage, snapshots):
    """Every impact part and recent-damage input for one group of matches."""
    players = purchases.select("match_id", "player_slot", "team").unique()

    # Fights, objectives and mid boss in the window after
    purchases = add_window_sums(purchases, fight_events(events), PLAYER,
                                ["kills", "assists", "deaths"], 0, WINDOW_S)
    kills = big_kills(events)
    purchases = add_window_sums(purchases, credited_big_kills(kills, players, damage),
                                PLAYER, ["objectives_taken", "mid_boss_taken"], 0, WINDOW_S)
    purchases = add_window_sums(purchases, lost_big_kills(kills), TEAM,
                                ["objectives_lost", "mid_boss_lost"], 0, WINDOW_S)

    # Hero damage: the window after (for the trade) and before (as inputs)
    hero = hero_damage(damage)
    after = add_window_sums(purchases, hero, PLAYER, ["damage_dealt", "damage_taken"],
                            0, WINDOW_S)
    before = add_window_sums(purchases, hero, PLAYER,
                             ["damage_dealt"] + [f"{kind}_taken" for kind in DAMAGE_TYPES],
                             -WINDOW_S, 0)
    purchases = purchases.with_columns(
        damage_trade=after["damage_dealt"] - after["damage_taken"],
        recent_damage_dealt=before["damage_dealt"],
        **{f"recent_{kind}_taken": before[f"{kind}_taken"] for kind in DAMAGE_TYPES})

    return add_soul_swing(purchases, snapshots)


def add_impact(purchases):
    return purchases.with_columns(
        fights=pl.col("kills") + 0.5 * pl.col("assists") - pl.col("deaths"),
        objectives=(pl.col("objectives_taken") - pl.col("objectives_lost"))
                   .clip(-OBJECTIVES_CAP, OBJECTIVES_CAP),
        mid_boss=pl.col("mid_boss_taken") - pl.col("mid_boss_lost"),
        damage_trade_scaled=scaled("damage_trade"),
        soul_swing_scaled=scaled("soul_swing"),
    ).with_columns(impact=WEIGHTS["fights"] * pl.col("fights")
                   + WEIGHTS["objectives"] * pl.col("objectives")
                   + WEIGHTS["mid_boss"] * pl.col("mid_boss")
                   + WEIGHTS["damage_trade"] * pl.col("damage_trade_scaled")
                   + WEIGHTS["soul_swing"] * pl.col("soul_swing_scaled"))


def main():
    args = parse_args()
    purchases = (pl.read_parquet(args.purchases, columns=PURCHASE + ["team", "game_time"])
                 .join(game_end_times(), on="match_id")
                 .filter(pl.col("game_time") + WINDOW_S <= pl.col("game_end"))
                 .drop("game_end"))
    events = pl.read_parquet(args.tables / "events.parquet").rename({"game_time": "time"})
    print(f"Purchases with a full 2-minute window: {purchases.height:,}")

    chunks = []
    for chunk in range(CHUNKS):
        in_chunk = pl.col("match_id") % CHUNKS == chunk
        chunks.append(measure_chunk(
            purchases.filter(in_chunk), events.filter(in_chunk),
            pl.scan_parquet(args.tables / "damage.parquet").filter(in_chunk),
            pl.scan_parquet(args.tables / "snapshots.parquet").filter(in_chunk)))
        print(f"  chunk {chunk + 1}/{CHUNKS} done", flush=True)
    purchases = add_impact(pl.concat(chunks))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    purchases.write_parquet(args.out)
    print(purchases.select("fights", "objectives", "mid_boss", "damage_trade_scaled",
                           "soul_swing_scaled", "impact").describe())
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
