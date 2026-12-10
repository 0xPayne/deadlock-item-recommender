# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Score how the 2 minutes after each purchase went:

    attack   kills + half the assists + damage dealt
    defence  minus deaths and damage taken

Also saves the damage from the 2 minutes before, and how well the player was
doing in the match so far.

Saves data/processed/outcomes.parquet.

Example:
    uv run python src/model2/build_outcomes.py
"""
import polars as pl

from data_retrieval.common import DATA_DIR

WINDOW_S = 120
CLOCK_OFFSET_S = 79  # our game_time = the API's time - 78.7 s
CHUNKS = 8  # matches are processed in 8 groups to keep memory down

DAMAGE_TYPES = ["gun", "spirit", "melee"]
LOBBY_STATS = ["net_worth", "last_hits", "hero_damage", "objective_damage", "healing"]
FORM_COLUMNS = ([f"{stat}_vs_lobby" for stat in LOBBY_STATS]
                + ["souls_gained_vs_lobby", "recent_kills", "recent_assists", "recent_deaths",
                   "recent_soul_swing", "allies_alive", "enemies_alive", "average_badge"])

PLAYER = ["match_id", "player_slot"]
PURCHASE = PLAYER + ["purchase_index"]


def add_window_sums(rows, events, columns, start, end):
    """Add each player's sum of the events columns between start and end
    seconds from the row's game_time.

    Uses running totals: the total at the end minus the total at the start."""
    running = (events
               .with_columns(pl.col(key).cast(rows.schema[key]) for key in PLAYER)
               .with_columns(pl.col("time").cast(pl.Float64))
               .group_by(*PLAYER, "time").agg(pl.col(columns).sum())
               .sort("time")
               .with_columns(pl.col(columns).cum_sum().over(PLAYER)))

    before, after = latest(rows, running, start), latest(rows, running, end)
    return rows.with_columns((after[column].fill_null(0) - before[column].fill_null(0)).alias(column)
                             for column in columns)


def latest(rows, table, offset, keys=PLAYER):
    """Each row's last entry in table (sorted by time) up to game_time + offset."""
    times = (rows.with_row_index("row")
             .select("row", *keys, time=(pl.col("game_time") + offset).cast(pl.Float64))
             .sort("time"))
    return times.join_asof(table, on="time", by=keys, check_sortedness=False).sort("row")


def fight_events(events):
    """One row per kill, assist and death, for the player it belongs to."""
    kills = events.filter(pl.col("event_type") == "hero_kill")
    return pl.concat([
        kills.select("match_id", "time", "player_slot", kills=pl.lit(1)),
        kills.explode("assister_slots").select(
            "match_id", "time", player_slot=pl.col("assister_slots"), assists=pl.lit(1)),
        kills.select("match_id", "time", player_slot=pl.col("target_slot"), deaths=pl.lit(1)),
    ], how="diagonal").drop_nulls("player_slot").fill_null(0)


def hero_damage(damage):
    """Damage between heroes per player per second: dealt, taken, and taken by type."""
    hits = (damage
            .filter(pl.col("attacker_slot").is_not_null(), pl.col("victim_slot").is_not_null(),
                    pl.col("attacker_slot") != pl.col("victim_slot"))
            .with_columns(pl.col("damage").cast(pl.Int64)))
    dealt = (hits.group_by("match_id", player_slot="attacker_slot", time="game_time")
             .agg(damage_dealt=pl.col("damage").sum()))
    by_type = {f"{kind}_taken": pl.col("damage").filter(pl.col("damage_type") == kind).sum()
               for kind in DAMAGE_TYPES}
    taken = (hits.group_by("match_id", player_slot="victim_slot", time="game_time")
             .agg(damage_taken=pl.col("damage").sum(), **by_type))
    return pl.concat([dealt, taken], how="diagonal").fill_null(0).collect(engine="streaming")


def add_recent_damage(rows, damage):
    """Add the damage taken by type and dealt in the 2 minutes before."""
    columns = [f"{kind}_taken" for kind in DAMAGE_TYPES] + ["damage_dealt"]
    before = add_window_sums(rows, damage, columns, -WINDOW_S, 0)
    return rows.with_columns(
        *(before[f"{kind}_taken"].alias(f"recent_{kind}_taken") for kind in DAMAGE_TYPES),
        recent_damage_dealt=before["damage_dealt"])


def add_form(rows, fights, snapshots):
    """Add how the player and both teams were doing at the purchase."""
    moment = ["match_id", "time"]
    team_sign = 1 - 2 * pl.col("team").cast(pl.Int32)  # team 0: +1, team 1: -1
    lobby = (snapshots
             # The end is saved twice
             .unique(["match_id", "player_slot", "game_time"])
             .with_columns(time=pl.col("game_time").cast(pl.Float64))
             .select(*PLAYER, "time", *LOBBY_STATS,
                     *((pl.col(stat) / pl.col(stat).mean().over(moment).clip(1))
                       .alias(f"{stat}_vs_lobby") for stat in LOBBY_STATS),
                     lobby_net_worth=pl.col("net_worth").mean().over(moment),
                     team_lead=(pl.col("net_worth") * team_sign).sum().over(moment) * team_sign,
                     allies_alive=pl.col("alive").sum().over(moment + ["team"]),
                     all_alive=pl.col("alive").sum().over(moment))
             .sort("time").collect())
    # Before the game starts, use its first snapshot
    now = latest(rows.with_columns(pl.col("game_time").clip(0)), lobby, 0)
    before = latest(rows.with_columns((pl.col("game_time") - WINDOW_S).clip(0)), lobby, 0)

    recent = add_window_sums(rows, fights, ["kills", "assists", "deaths"], -WINDOW_S, 0)
    gained = now["net_worth"] - before["net_worth"]
    lobby_gained = (now["lobby_net_worth"] - before["lobby_net_worth"]).clip(1)
    return rows.with_columns(
        *(now[f"{stat}_vs_lobby"] for stat in LOBBY_STATS),
        *(recent[name].alias(f"recent_{name}") for name in ["kills", "assists", "deaths"]),
        souls_gained_vs_lobby=(gained / lobby_gained).clip(-5, 10),
        recent_soul_swing=now["team_lead"] - before["team_lead"],
        allies_alive=now["allies_alive"],
        enemies_alive=now["all_alive"] - now["allies_alive"])


def measure(rows, events, damage, snapshots):
    """Everything this script saves, for one group of matches."""
    fights, damage = fight_events(events), hero_damage(damage)
    rows = add_form(add_recent_damage(rows, damage), fights, snapshots)
    rows = add_window_sums(rows, fights, ["kills", "assists", "deaths"], 0, WINDOW_S)
    return add_window_sums(rows, damage, ["damage_dealt", "damage_taken"], 0, WINDOW_S)


def scaled(column):
    """column divided by its spread among purchases at the same game minute."""
    minute = (pl.col("game_time") // 60).clip(0, 45)
    return pl.col(column) / pl.col(column).std().over(minute)


def main():
    matches = pl.read_csv(DATA_DIR / "match_ids.csv").select(
        pl.col("match_id").cast(pl.UInt64), "average_badge",
        game_end=pl.col("duration_s") - CLOCK_OFFSET_S)
    purchases = (pl.read_parquet(DATA_DIR / "processed" / "purchases.parquet",
                                 columns=PURCHASE + ["team", "game_time"])
                 .join(matches, on="match_id")
                 .filter(pl.col("game_time") + WINDOW_S <= pl.col("game_end")))
    tables = DATA_DIR / "parquet"
    events = pl.read_parquet(tables / "events.parquet").rename({"game_time": "time"})

    chunks = []
    for chunk in range(CHUNKS):
        in_chunk = pl.col("match_id") % CHUNKS == chunk
        chunks.append(measure(purchases.filter(in_chunk), events.filter(in_chunk),
                              pl.scan_parquet(tables / "damage.parquet").filter(in_chunk),
                              pl.scan_parquet(tables / "snapshots.parquet").filter(in_chunk)))
        print(f"  chunk {chunk + 1}/{CHUNKS} done", flush=True)

    outcomes = pl.concat(chunks).with_columns(
        attack=(pl.col("kills") + 0.5 * pl.col("assists") +
                scaled("damage_dealt")).cast(pl.Float32),
        defence=(-pl.col("deaths") - scaled("damage_taken")).cast(pl.Float32)).sort(PURCHASE)
    outcomes.write_parquet(DATA_DIR / "processed" / "outcomes.parquet")
    print(f"Saved {outcomes.height:,} purchases")


if __name__ == "__main__":
    main()
