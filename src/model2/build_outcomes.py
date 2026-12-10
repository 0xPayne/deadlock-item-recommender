# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Save what happened after each purchase as separate parts, over 2 and 4
minutes, so different labels can be tried (see labels.py):

    attack_2, attack_4     kills + 0.5 x assists + damage dealt (scaled)
    defence_2, defence_4   - deaths - damage taken (scaled)
    map_2, map_4           objectives, mid boss and soul swing, weighted
                           like build_impact.py

A part is empty if the game ended before its window did. Also saves how well
the player was doing in this match before the purchase (FORM_COLUMNS). Only
the baselines use those, so the website doesn't need them.

Saves data/processed/outcomes.parquet.

Example:
    uv run python src/model2/build_outcomes.py
"""
import polars as pl

from data_retrieval.common import DATA_DIR
from model2.build_impact import (CHUNKS, OBJECTIVES_CAP, PLAYER, PURCHASE, TEAM, WEIGHTS,
                                 add_soul_swing, add_window_sums, big_kills, credited_big_kills,
                                 fight_events, game_end_times, hero_damage, lost_big_kills, scaled)

WINDOWS = {2: 120, 4: 240}  # minutes -> seconds
PARTS = ["attack", "defence", "map"]
LOBBY_STATS = ["net_worth", "last_hits", "hero_damage", "objective_damage", "healing"]
FORM_COLUMNS = ([f"{stat}_vs_lobby" for stat in LOBBY_STATS]
                + ["souls_gained_vs_lobby", "recent_kills", "recent_assists", "recent_deaths",
                   "recent_soul_swing", "allies_alive", "enemies_alive", "average_badge"])


def add_parts(rows, minutes, fights, taken, lost, hero, snapshots):
    """The three parts of one window, not scaled yet."""
    end = WINDOWS[minutes]
    after = add_window_sums(rows, fights, PLAYER, ["kills", "assists", "deaths"], 0, end)
    after = add_window_sums(after, hero, PLAYER, ["damage_dealt", "damage_taken"], 0, end)
    after = add_window_sums(after, taken, PLAYER, ["objectives_taken", "mid_boss_taken"], 0, end)
    after = add_window_sums(after, lost, TEAM, ["objectives_lost", "mid_boss_lost"], 0, end)
    after = add_soul_swing(after, snapshots, end)
    objectives = (after["objectives_taken"] - after["objectives_lost"]).clip(-OBJECTIVES_CAP,
                                                                            OBJECTIVES_CAP)
    return rows.with_columns(
        (after["kills"] + 0.5 * after["assists"]).alias(f"fights_{minutes}"),
        after["deaths"].alias(f"deaths_{minutes}"),
        after["damage_dealt"].alias(f"dealt_{minutes}"),
        after["damage_taken"].alias(f"taken_{minutes}"),
        (WEIGHTS["objectives"] * objectives
         + WEIGHTS["mid_boss"] * (after["mid_boss_taken"] - after["mid_boss_lost"]))
        .alias(f"big_kills_{minutes}"),
        after["soul_swing"].alias(f"soul_swing_{minutes}"))


def add_form(rows, fights, snapshots):
    """How the player and both teams were doing just before the purchase."""
    frames = (snapshots
              .unique(["match_id", "player_slot", "game_time"])
              .select("match_id", "player_slot", "team", pl.col("game_time").cast(pl.Float64).alias("time"),
                      "alive", *LOBBY_STATS)
              .collect())
    moment = ["match_id", "time"]
    frames = frames.with_columns(
        *((pl.col(stat) / pl.col(stat).mean().over(moment).clip(1)).alias(f"{stat}_vs_lobby")
          for stat in LOBBY_STATS),
        lobby_net_worth=pl.col("net_worth").mean().over(moment),
        team_alive=pl.col("alive").sum().over(moment + ["team"]),
        all_alive=pl.col("alive").sum().over(moment)).sort("time")
    indexed = rows.with_row_index("row")

    def latest(offset):
        at = indexed.select("row", *PLAYER, time=(pl.col("game_time") + offset).clip(0)
                            .cast(pl.Float64)).sort("time")
        return at.join_asof(frames, on="time", by=PLAYER, check_sortedness=False).sort("row")

    now, before = latest(0), latest(-120)
    recent = add_window_sums(rows, fights, PLAYER, ["kills", "assists", "deaths"], -120, 0)
    gained = now["net_worth"] - before["net_worth"]
    lobby_gained = (now["lobby_net_worth"] - before["lobby_net_worth"]).clip(1)
    return rows.with_columns(
        *(now[f"{stat}_vs_lobby"] for stat in LOBBY_STATS),
        (gained / lobby_gained).clip(-5, 10).alias("souls_gained_vs_lobby"),
        *(recent[name].alias(f"recent_{name}") for name in ["kills", "assists", "deaths"]),
        now["team_alive"].alias("allies_alive"),
        (now["all_alive"] - now["team_alive"]).alias("enemies_alive"))


def add_recent_soul_swing(rows, snapshots):
    earlier = rows.select(*TEAM, game_time=pl.col("game_time") - 120)
    return rows.with_columns(
        add_soul_swing(earlier, snapshots, 120)["soul_swing"].alias("recent_soul_swing"))


def measure_chunk(rows, events, damage, snapshots):
    players = rows.select("match_id", "player_slot", "team").unique()
    fights, kills, hero = fight_events(events), big_kills(events), hero_damage(damage)
    taken, lost = credited_big_kills(kills, players, damage), lost_big_kills(kills)
    for minutes in WINDOWS:
        rows = add_parts(rows, minutes, fights, taken, lost, hero, snapshots)
    return add_recent_soul_swing(add_form(rows, fights, snapshots), snapshots)


def combine_parts(rows):
    """Scale the damage and souls by their spread at that game minute, add up
    the three parts, and empty them where the game ended too early."""
    parts = []
    for minutes, seconds in WINDOWS.items():
        full = pl.col("game_time") + seconds <= pl.col("game_end")
        values = {
            "attack": pl.col(f"fights_{minutes}") + scaled(f"dealt_{minutes}"),
            "defence": -pl.col(f"deaths_{minutes}") - scaled(f"taken_{minutes}"),
            "map": pl.col(f"big_kills_{minutes}")
                   + WEIGHTS["soul_swing"] * scaled(f"soul_swing_{minutes}")}
        parts += [pl.when(full).then(value).cast(pl.Float32).alias(f"{part}_{minutes}")
                  for part, value in values.items()]
    return rows.with_columns(parts)


def main():
    badges = (pl.read_csv(DATA_DIR / "match_ids.csv", columns=["match_id", "average_badge"])
              .with_columns(pl.col("match_id").cast(pl.UInt64)))
    purchases = (pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet",
                                 columns=PURCHASE + ["team", "game_time"])
                 .join(game_end_times(), on="match_id").join(badges, on="match_id")
                 .filter(pl.col("game_time") + WINDOWS[2] <= pl.col("game_end")))
    tables = DATA_DIR / "parquet"
    events = pl.read_parquet(tables / "events.parquet").rename({"game_time": "time"})

    chunks = []
    for chunk in range(CHUNKS):
        in_chunk = pl.col("match_id") % CHUNKS == chunk
        chunks.append(measure_chunk(purchases.filter(in_chunk), events.filter(in_chunk),
                                    pl.scan_parquet(tables / "damage.parquet").filter(in_chunk),
                                    pl.scan_parquet(tables / "snapshots.parquet").filter(in_chunk)))
        print(f"  chunk {chunk + 1}/{CHUNKS} done", flush=True)

    rows = combine_parts(pl.concat(chunks)).sort(PURCHASE)
    out = DATA_DIR / "processed" / "outcomes.parquet"
    rows.write_parquet(out)
    with pl.Config(tbl_cols=-1):
        print(rows.select(pl.col(f"{part}_{m}" for part in PARTS for m in WINDOWS)).describe())
        print(rows.select(FORM_COLUMNS).describe())
    print(f"Saved {rows.height:,} purchases to {out}")


if __name__ == "__main__":
    main()
